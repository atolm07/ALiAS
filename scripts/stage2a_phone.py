"""Этап 2а: точный кэш в готовой GDN 1.3B без обучения на телефонных книгах.

  PYTHONPATH=src .venv/bin/python scripts/stage2a_phone.py check               # m = 0: логиты как у исходной модели
  PYTHONPATH=src .venv/bin/python scripts/stage2a_phone.py pilot-e             # калибровка: точность без кэша от E
  PYTHONPATH=src .venv/bin/python scripts/stage2a_phone.py pilot-eps --E 5     # калибровка: ε точного чтения у окна
  PYTHONPATH=src .venv/bin/python scripts/stage2a_phone.py pilot-read --E 5    # окно при трёх формах чтения
  PYTHONPATH=src .venv/bin/python scripts/stage2a_phone.py run --E 5           # 100 тестовых текстов, все варианты
  PYTHONPATH=src .venv/bin/python scripts/stage2a_phone.py report              # бутстреп и критерий

Калибровочные тексты — сид 1000 + E, тестовые — сид 2026. Пилот пишет в `data/stage2a/`, основной прогон —
в `results/stage2a/` и строки в `results/experiments.csv`.
"""
import argparse
import csv
import datetime
import time
from pathlib import Path

import numpy as np
import torch

from exactcache.models import load_model
from exactcache.phone import KINDS, encode, make_texts
from exactcache.retrofit import exact_cache

ROOT = Path(__file__).resolve().parents[1]
RES, DATA = ROOT / "results/stage2a", ROOT / "data/stage2a"
MODEL, N_TOK, Q, C = "gdn-1.3b", 2048, 20, 64
N_CAL, N_TEST, TEST_SEED = 20, 100, 2026
MS = (32, 64)
READ = "replay"          # чтение основного прогона: повтор в начале блока (замена после пилота)
RULE = {"none": "—", "window": "окно", "lola": "как LoLA", "hola": "П2 (как HOLA)", "ours": "И2, β‖r‖²"}


def log(msg, path=None):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(line + "\n")


@torch.no_grad()
def score(model, e, variant, m, eps=1e-2, read=READ, with_loss=False):
    """Точность ответов в одном тексте и доли слотов по видам токенов на вопросах (по слоям и головам).

    with_loss — третьим значением средние потери на следующем токене по всему тексту."""
    ids = torch.tensor(e["ids"], device="cuda")[None]
    stats = {} if variant != "none" and m > 0 else None
    with exact_cache(model, variant, m, eps, C, stats, read=read):
        logits = model(ids, use_cache=False).logits[0]
    pred = logits.argmax(-1).cpu().numpy()
    ok = [all(pred[p - 1] == e["ids"][p] for p in a) for a in e["answers"]]
    shares = None
    if stats:
        kind = e["kind"]
        q0 = int(np.argmax(kind == KINDS.index("quiz")))
        cnt = np.zeros(len(KINDS))
        for layer in stats.values():
            # кэш, решённый в конце блока b, читают позиции блока b + 1: берём те, что читают вопросы
            for snap in layer[max(q0 // C - 1, 0):len(layer) - 1]:
                pos = snap.numpy().ravel()
                cnt += np.bincount(kind[pos[pos >= 0]], minlength=len(KINDS))
        shares = (cnt / max(cnt.sum(), 1)).tolist()
    if with_loss:
        loss = torch.nn.functional.cross_entropy(logits[:-1].float(), ids[0, 1:]).item()
        return float(np.mean(ok)), shares, loss
    return float(np.mean(ok)), shares


def texts(n, E, seed, tok):
    out = []
    for t in make_texts(n, E, min(Q, E), seed):
        out.append(encode(t, tok, N_TOK))
    return out


def check(a):
    model, tok = load_model(MODEL)
    e = texts(1, 40, 1040, tok)[0]
    ids = torch.tensor(e["ids"], device="cuda")[None]
    with torch.no_grad():
        ref = model(ids, use_cache=False).logits.float()
        with exact_cache(model, "ours", 0):
            got = model(ids, use_cache=False).logits.float()
    rel = ((got - ref).norm() / ref.norm()).item()
    same = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
    log(f"m = 0 против исходной модели: относительная ошибка логитов {rel:.2e}, совпадение argmax {same:.4f}",
        DATA / "pilot.log")


def pilot_e(a):
    model, tok = load_model(MODEL)
    for E in a.grid:
        es = texts(N_CAL, E, 1000 + E, tok)
        t0 = time.perf_counter()
        acc = [score(model, e, "none", 0, 0)[0] for e in es]
        log(f"E = {E}: точность без кэша {np.mean(acc):.3f} (по текстам {min(acc):.2f}–{max(acc):.2f}), "
            f"длина {np.mean([len(e['ids']) for e in es]):.0f} токенов, {time.perf_counter() - t0:.0f} с", DATA / "pilot.log")


def pilot_eps(a):
    model, tok = load_model(MODEL)
    es = texts(N_CAL, a.E, 1000 + a.E, tok)
    for eps in (1e-3, 1e-2, 1e-1):
        for m in MS:
            t0 = time.perf_counter()
            acc = [score(model, e, "window", m, eps, read="exact")[0] for e in es]
            log(f"E = {a.E}, окно, m = {m}, ε = {eps:g}: точность {np.mean(acc):.3f}, {time.perf_counter() - t0:.0f} с",
                DATA / "pilot.log")


def pilot_read(a):
    """Окно при трёх формах чтения на калибровочных текстах: точность и потери на следующем токене."""
    model, tok = load_model(MODEL)
    es = texts(N_CAL, a.E, 1000 + a.E, tok)
    r = [score(model, e, "none", 0, with_loss=True) for e in es]
    log(f"E = {a.E}, без кэша: точность {np.mean([x[0] for x in r]):.3f}, потери {np.mean([x[2] for x in r]):.3f}",
        DATA / "pilot.log")
    for read in ("exact", "delta", "replay"):
        for m in MS:
            r = [score(model, e, "window", m, 1e-2, read=read, with_loss=True) for e in es]
            log(f"E = {a.E}, окно, m = {m}, чтение {read}: точность {np.mean([x[0] for x in r]):.3f}, "
                f"потери {np.mean([x[2] for x in r]):.3f}", DATA / "pilot.log")


def run(a):
    model, tok = load_model(MODEL)
    es = texts(N_TEST, a.E, TEST_SEED, tok)
    RES.mkdir(parents=True, exist_ok=True)
    path = RES / "per_text.csv"
    done = set()
    if path.exists():
        done = {(r["variant"], int(r["m"])) for r in csv.DictReader(path.open())}
    configs = [("none", 0)] + [(v, m) for m in MS for v in ("window", "lola", "hola", "ours")]
    for variant, m in configs:
        if (variant, m) in done:
            continue
        t0 = time.perf_counter()
        rows = []
        for i, e in enumerate(es):
            acc, sh = score(model, e, variant, m)
            rows.append(dict(variant=variant, m=m, text=i, acc=acc,
                             **{f"share_{k}": (round(s, 4) if sh else "") for k, s in zip(KINDS, sh or [0] * 4)}))
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        mean = np.mean([r["acc"] for r in rows])
        dshare = np.mean([r["share_directory"] for r in rows]) if variant != "none" else float("nan")
        log(f"{variant}, m = {m}: точность {mean:.3f}, доля слотов на справочнике {dshare:.3f}, "
            f"{time.perf_counter() - t0:.0f} с", RES / "run.log")
        with (ROOT / "results/experiments.csv").open("a", newline="") as f:
            csv.writer(f).writerow([datetime.date.today().isoformat(), f"s2a-{variant}-m{m}", "2а", MODEL, RULE[variant],
                                    "delta", m, "телефонные книги", f"{mean:.4f}",
                                    "" if variant == "none" else f"{dshare:.4f}", "",
                                    f"M1 = точность ответа, M2 = доля слотов на справочнике; E = {a.E}, "
                                    f"чтение — повтор в начале блока; {N_TEST} текстов"])


def boot(diff, reps=1000, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (reps, len(diff)))
    b = diff[idx].mean(1)
    return float(diff.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def report(a):
    rows = list(csv.DictReader((RES / "per_text.csv").open()))
    acc = {}
    for r in rows:
        acc.setdefault((r["variant"], int(r["m"])), {})[int(r["text"])] = float(r["acc"])
    texts_ = sorted(acc[("none", 0)])
    vec = lambda v, m: np.array([acc[(v, m)][i] for i in texts_])
    out = []
    for m in MS:
        for other in ("window", "lola", "hola", "none"):
            mo = 0 if other == "none" else m
            d, lo, hi = boot(vec("ours", m) - vec(other, mo))
            need = {"window": "п. 1", "lola": "п. 2"}.get(other, "отчёт")
            out.append(dict(m=m, comparison=f"наш − {other}", item=need, diff=round(d, 4), ci_lo=round(lo, 4),
                            ci_hi=round(hi, 4), passed=("да" if lo > 0 else "нет") if need != "отчёт" else ""))
    with (RES / "criterion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for (v, m), d in sorted(acc.items(), key=lambda x: (x[0][1], x[0][0])):
        sh = [float(r["share_directory"]) for r in rows if r["variant"] == v and int(r["m"]) == m and r["share_directory"]]
        print(f"  {v:7s} m = {m:2d}: точность {np.mean(list(d.values())):.3f}" + (f", слоты на справочнике {np.mean(sh):.3f}" if sh else ""))
    for r in out:
        print(f"  m = {r['m']}: {r['comparison']}: {r['diff']:+.4f} [{r['ci_lo']:+.4f}; {r['ci_hi']:+.4f}] {r['item']} {r['passed']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "pilot-e", "pilot-eps", "pilot-read", "run", "report"))
    ap.add_argument("--E", type=int, default=5)
    ap.add_argument("--eps", type=float, default=1e-2)
    ap.add_argument("--grid", type=int, nargs="+", default=[10, 20, 30, 40, 50, 60])
    a = ap.parse_args()
    {"check": check, "pilot-e": pilot_e, "pilot-eps": pilot_eps, "pilot-read": pilot_read, "run": run,
     "report": report}[a.mode](a)
