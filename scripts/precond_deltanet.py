"""Этап ПЗ: предобусловленная запись в готовой DeltaNet 340M без обучения.

  PYTHONPATH=src .venv/bin/python scripts/precond_deltanet.py check            # контроль = исходная модель; ядро = рекурсия
  PYTHONPATH=src .venv/bin/python scripts/precond_deltanet.py pilot-e          # калибровка E: точность контроля ≈ 50%
  PYTHONPATH=src .venv/bin/python scripts/precond_deltanet.py pilot-lam --E 5  # калибровка λ каждого варианта
  PYTHONPATH=src .venv/bin/python scripts/precond_deltanet.py run --E 5        # тест: 300 телефонных книг + 100 отрывков PG-19
  PYTHONPATH=src .venv/bin/python scripts/precond_deltanet.py report           # бутстреп и критерий

Калибровка — на своих текстах (телефонные книги: сид 1000 + E, 40 текстов), тест — сид 2026; отрывки PG-19 — сид 2027.
Калибровка пишет в `data/precond_deltanet/`, тест — в `results/precond_deltanet/` и строки в `results/experiments.csv`.
"""
import argparse
import csv
import datetime
import json
import time
from pathlib import Path

import numpy as np
import torch

from exactcache.data import book_passage, pg19_test
from exactcache.models import load_model
from exactcache.phone import encode, make_texts
from exactcache.precond import VARIANTS, precond_write, reference

ROOT = Path(__file__).resolve().parents[1]
RES, DATA = ROOT / "results/precond_deltanet", ROOT / "data/precond_deltanet"
MODEL, N_TOK, Q = "deltanet-340m", 2048, 20
N_CAL, N_TEST, TEST_SEED = 40, 300, 2026
N_PG, PG_SEED, PG_BIN = 100, 2027, 256
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
RUN = ("orig",) + VARIANTS     # orig — исходное ядро модели в bf16, для справки (в критерий не входит)
RULE = {"orig": "исходная модель (ядро bf16)", "delta": "дельта (контроль)", "diag": "диагональ", "dlr1": "диагональ + ранг 1", "full": "точная P⁻¹"}


def log(msg, path=None):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(line + "\n")


@torch.no_grad()
def logits_of(model, ids, variant, lam):
    x = torch.tensor(ids, device="cuda")[None]
    if variant in (None, "orig"):                                   # исходное ядро модели
        return model(x, use_cache=False).logits[0].float()
    with precond_write(model, variant, lam):
        return model(x, use_cache=False).logits[0].float()


def score(model, e, variant, lam):
    """Точность ответов в тексте телефонной книги и средние потери на следующем токене по всему тексту."""
    logits = logits_of(model, e["ids"], variant, lam)
    pred = logits.argmax(-1).cpu().numpy()
    ok = [all(pred[p - 1] == e["ids"][p] for p in a) for a in e["answers"]]
    ids = torch.tensor(e["ids"], device="cuda")
    loss = torch.nn.functional.cross_entropy(logits[:-1], ids[1:]).item()
    return float(np.mean(ok)), loss


def phone_texts(n, E, seed, tok):
    return [encode(t, tok, N_TOK) for t in make_texts(n, E, min(Q, E), seed)]


def pg_passages(n, seed, tok):
    """n отрывков PG-19 по N_TOK токенов: случайная книга, отрывок с начала абзаца в первой половине книги."""
    rng = np.random.default_rng(seed)
    books = [b for b in pg19_test() if len(b["text"]) >= 64_000]
    out = []
    while len(out) < n:
        b = books[int(rng.integers(len(books)))]
        _, p = book_passage(b["text"], 6 * N_TOK, rng)
        ids = tok(p)["input_ids"]
        if len(ids) >= N_TOK:
            out.append(np.array(ids[:N_TOK], dtype=np.int64))
    return out


def pg_losses(model, ids, variant, lam):
    """Потери на следующем токене по позициям 1..N_TOK−1: [N_TOK − 1]."""
    logits = logits_of(model, ids, variant, lam)
    x = torch.tensor(ids, device="cuda")
    return torch.nn.functional.cross_entropy(logits[:-1], x[1:], reduction="none").cpu().numpy()


def lam_of(variant):
    """λ варианта из калибровки (data/precond_deltanet/lam.json)."""
    if variant in ("orig", "delta"):
        return 1.0
    return json.loads((DATA / "lam.json").read_text())[variant]


def check(a):
    """1) Контроль (дельта через наш путь в fp32) против исходного ядра модели в bf16.
    2) На настоящих входах слоёв: блочное ядро против пошаговой рекурсии в fp64 для dlr1 и full."""
    model, tok = load_model(MODEL)
    e = phone_texts(1, 5, 999, tok)[0]
    ref = logits_of(model, e["ids"], None, 0)
    got = logits_of(model, e["ids"], "delta", 1.0)
    rel = ((got - ref).norm() / ref.norm()).item()
    same = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
    log(f"контроль против исходной модели: относительная ошибка логитов {rel:.2e}, совпадение argmax {same:.4f} "
        f"({len(e['ids'])} токенов)", DATA / "check.log")
    x = torch.tensor(e["ids"], device="cuda")[None]
    for variant in ("dlr1", "full"):
        sink = {}
        with torch.no_grad(), precond_write(model, variant, 0.1, sink):
            model(x, use_cache=False)
        for layer in (0, 11, 23):
            q, k, u, v, beta, scale, o = sink[layer]
            r = reference(q, k, u, v, beta, scale)
            err = ((o.double() - r).norm() / r.norm()).item()
            log(f"{variant}, λ = 0,1, слой {layer}: ядро против рекурсии fp64 {err:.1e}; "
                f"kᵀu − 1 не больше {((k * u).sum(-1) - 1).abs().max().item():.1e}; ‖u‖ до {u.norm(dim=-1).max().item():.1f}",
                DATA / "check.log")


def pilot_e(a):
    model, tok = load_model(MODEL)
    for E in a.grid:
        es = phone_texts(N_CAL, E, 1000 + E, tok)
        t0 = time.perf_counter()
        r = [score(model, e, "delta", 1.0) for e in es]
        log(f"E = {E}: точность контроля {np.mean([x[0] for x in r]):.3f}, потери {np.mean([x[1] for x in r]):.3f}, "
            f"длина {np.mean([len(e['ids']) for e in es]):.0f} токенов, {time.perf_counter() - t0:.0f} с", DATA / "pilot.log")


def pilot_lam(a):
    """λ каждого варианта — наибольшая точность на калибровочных текстах; при равенстве — больший λ (ближе к модели)."""
    model, tok = load_model(MODEL)
    es = phone_texts(N_CAL, a.E, 1000 + a.E, tok)
    r = [score(model, e, "delta", 1.0) for e in es]
    log(f"E = {a.E}, контроль: точность {np.mean([x[0] for x in r]):.3f}, потери {np.mean([x[1] for x in r]):.3f}",
        DATA / "pilot.log")
    best, rows = {}, []
    for variant in ("diag", "dlr1", "full"):
        for lam in LAMS:
            t0 = time.perf_counter()
            r = [score(model, e, variant, lam) for e in es]
            acc, loss = float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r]))
            rows.append(dict(variant=variant, lam=lam, acc=round(acc, 4), loss=round(loss, 4)))
            log(f"E = {a.E}, {variant}, λ = {lam:g}: точность {acc:.3f}, потери {loss:.3f}, {time.perf_counter() - t0:.0f} с",
                DATA / "pilot.log")
            if variant not in best or acc >= best[variant][1]:
                best[variant] = (lam, acc)
    with (DATA / "pilot_lam.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (DATA / "lam.json").write_text(json.dumps({v: lam for v, (lam, _) in best.items()}, indent=1))
    log(f"выбраны λ: {', '.join(f'{v} — {lam:g}' for v, (lam, _) in best.items())}", DATA / "pilot.log")


def run(a):
    model, tok = load_model(MODEL)
    RES.mkdir(parents=True, exist_ok=True)
    es = phone_texts(N_TEST, a.E, TEST_SEED, tok)
    pgs = pg_passages(N_PG, PG_SEED, tok)
    path_p, path_g = RES / "phone_per_text.csv", RES / "pg19_per_passage.csv"
    done = {r["variant"] for r in csv.DictReader(path_p.open())} if path_p.exists() else set()
    for variant in RUN:
        if variant in done:
            continue
        lam = lam_of(variant)
        t0 = time.perf_counter()
        rows = [dict(variant=variant, lam=lam, text=i, acc=acc, loss=round(loss, 5))
                for i, (acc, loss) in enumerate(score(model, e, variant, lam) for e in es)]
        nll = np.stack([pg_losses(model, ids, variant, lam) for ids in pgs])            # [N_PG, N_TOK − 1]
        bins = [(s, min(s + PG_BIN, N_TOK - 1)) for s in range(0, N_TOK - 1, PG_BIN)]
        grows = [dict(variant=variant, lam=lam, passage=i, mean=round(float(x.mean()), 5),
                      **{f"pos{s + 1}_{e_}": round(float(x[s:e_].mean()), 5) for s, e_ in bins}) for i, x in enumerate(nll)]
        for path, rr in ((path_p, rows), (path_g, grows)):
            new = not path.exists()
            with path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0]))
                if new:
                    w.writeheader()
                w.writerows(rr)
        acc = np.mean([r["acc"] for r in rows])
        pg = float(nll.mean())
        log(f"{variant}, λ = {lam:g}: точность {acc:.3f}, потери PG-19 {pg:.4f}, {time.perf_counter() - t0:.0f} с",
            RES / "run.log")
        with (ROOT / "results/experiments.csv").open("a", newline="") as f:
            csv.writer(f).writerow([datetime.date.today().isoformat(), f"pz-{variant}", "ПЗ", MODEL, "—",
                                    f"{RULE[variant]}, λ = {lam:g}" if variant in VARIANTS[1:] else RULE[variant], 0,
                                    "телефонные книги + PG-19", f"{acc:.4f}", f"{pg:.4f}", "",
                                    f"M1 = точность ответа, M2 = потери PG-19 на {N_TOK} токенах; без обучения, кэша нет; "
                                    f"E = {a.E}; {N_TEST} текстов, {N_PG} отрывков"])


def boot(x, reps=1000, seed=42, stat=np.mean):
    """Бутстреп по текстам: оценка и 95% ДИ статистики stat от вектора (или пары векторов — по строкам)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (reps, len(x)))
    b = np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def report(a):
    acc, pg = {}, {}
    for r in csv.DictReader((RES / "phone_per_text.csv").open()):
        acc.setdefault(r["variant"], {})[int(r["text"])] = float(r["acc"])
    for r in csv.DictReader((RES / "pg19_per_passage.csv").open()):
        pg.setdefault(r["variant"], {})[int(r["passage"])] = float(r["mean"])
    vec = lambda d, v: np.array([d[v][i] for i in sorted(d["delta"])])
    rel = lambda xy: xy[:, 0].mean() / xy[:, 1].mean() - 1                                # отношение средних − 1
    out = []
    for v, other in (("dlr1", "delta"), ("diag", "delta"), ("full", "delta"), ("dlr1", "diag")):
        d, lo, hi = boot(vec(acc, v) - vec(acc, other))
        item = "п. 1" if (v, other) == ("dlr1", "delta") else "отчёт"
        out.append(dict(comparison=f"{v} − {other}", metric="точность", item=item, value=round(d, 4), ci_lo=round(lo, 4),
                        ci_hi=round(hi, 4), passed=("да" if lo > 0 else "нет") if item != "отчёт" else ""))
        d, lo, hi = boot(np.stack([vec(pg, v), vec(pg, other)], 1), stat=rel)
        item = "п. 2" if (v, other) == ("dlr1", "delta") else "отчёт"
        out.append(dict(comparison=f"{v} / {other} − 1", metric="потери PG-19", item=item, value=round(d, 5),
                        ci_lo=round(lo, 5), ci_hi=round(hi, 5), passed=("да" if hi <= 0.01 else "нет") if item != "отчёт" else ""))
    with (RES / "criterion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for v in RUN:
        if v in acc:
            print(f"  {v:5s}: точность {np.mean(list(acc[v].values())):.3f}, потери PG-19 {np.mean(list(pg[v].values())):.4f}")
    for r in out:
        print(f"  {r['metric']:12s} {r['comparison']:16s} {r['value']:+.4f} [{r['ci_lo']:+.4f}; {r['ci_hi']:+.4f}] "
              f"{r['item']} {r['passed']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "pilot-e", "pilot-lam", "run", "report"))
    ap.add_argument("--E", type=int, default=5)
    ap.add_argument("--grid", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 10])
    a = ap.parse_args()
    {"check": check, "pilot-e": pilot_e, "pilot-lam": pilot_lam, "run": run, "report": report}[a.mode](a)
