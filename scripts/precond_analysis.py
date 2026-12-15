"""Разбор этапа ПД (вне плана): почему дообучение с предобусловленной записью ничего не дало.

Новых обучений нет, строк в `results/experiments.csv` нет: только оценки готовых весов (исходные, после дообучения
с дельтой, после дообучения с dlr1n) тем же путём счёта, что на этапе ПД (веса fp32, autocast bf16, ядро fp32).

  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_analysis.py evals     # все счёты на видеокарте, ~10 минут
  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_analysis.py tables    # сводные таблицы из готовых файлов
  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_analysis.py heads     # статистика ключей и запись в одной голове

evals:
  before    — исходные веса на тестовых текстах этапов ПЗ и ПД (300 телефонных книг, 100 отрывков PG-19): «до дообучения»;
  weights   — насколько разошлись веса: исходные, после дельты, после dlr1n;
  landscape — потери PG-19 при разной силе записи λ на трёх наборах весов (20 отрывков, сид 2028 — не тестовые);
  layers    — сильная запись (λ = 1 и 0,3) только в одном слое исходной модели, остальные слои — дельта.
Сводки — `results/precond_finetune/analysis/`.
"""
import argparse
import csv
import math

import numpy as np
import torch

from exactcache.models import load_model
from exactcache.precond import precond_train

import precond_deltanet as PZ
import precond_finetune as PD

OUT = PD.RES / "analysis"
LAND_SEED, N_LAND, N_LAYER = 2028, 20, 12
UNIFORM = (10.0, 3.0, 1.0, 0.3, 0.1)
SCALES = (0.3, 0.1, 0.03)
OFF = math.log(1e6)                       # λ = 10⁶: запись неотличима от дельты


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def logits(model, ids, variant, log_lam):
    x = torch.tensor(ids, device="cuda")[None]
    with precond_train(model, variant, log_lam), torch.autocast("cuda", dtype=torch.bfloat16):
        return model(input_ids=x, use_cache=False).logits[0].float()


def pg_nll(model, variant, log_lam, passages):
    """Потери по позициям: [число отрывков, N_TOK − 1]."""
    out = []
    for ids in passages:
        lg = logits(model, ids, variant, log_lam)
        x = torch.tensor(ids, device="cuda")
        out.append(torch.nn.functional.cross_entropy(lg[:-1], x[1:], reduction="none").cpu().numpy())
    return np.stack(out)


def phone_acc(model, variant, log_lam, es):
    out = []
    for e in es:
        pred = logits(model, e["ids"], variant, log_lam).argmax(-1).cpu().numpy()
        out.append(float(np.mean([all(pred[p - 1] == e["ids"][p] for p in ans) for ans in e["answers"]])))
    return np.array(out)


def evals(a):
    model, tok = load_model(PD.MODEL, dtype=torch.float32)
    model.eval()
    L, H = len(model.model.layers), model.config.num_heads
    sd = {"orig": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    lam_ft = None
    for v in ("delta", "dlr1n"):
        st = torch.load(PD.DATA / v / "final.pt", map_location="cpu", weights_only=False)
        sd[v] = {k: t.float() for k, t in st["model"].items()}
        if v == "dlr1n":
            lam_ft = st["log_lam"].float().cuda()

    # --- до дообучения: исходные веса на тестовых текстах, тем же путём, что eval этапа ПД
    es = PZ.phone_texts(PZ.N_TEST, 2, PZ.TEST_SEED, tok)
    pgs = PZ.pg_passages(PZ.N_PG, PZ.PG_SEED, tok)
    acc = phone_acc(model, "delta", None, es)
    nll = pg_nll(model, "delta", None, pgs)
    write("before_phone.csv", [dict(text=i, acc=x) for i, x in enumerate(acc)])
    write("before_pg19.csv", [dict(passage=i, mean=round(float(r.mean()), 5)) for i, r in enumerate(nll)])
    PZ.log(f"до дообучения: точность {acc.mean():.4f}, потери PG-19 {nll.mean():.4f}", OUT / "log.txt")

    # --- расстояния между весами
    def dist(x, y, keys):
        return math.sqrt(sum(((sd[x][k] - sd[y][k]).double() ** 2).sum().item() for k in keys))

    def dot(keys):
        return sum(((sd["delta"][k] - sd["orig"][k]).double() * (sd["dlr1n"][k] - sd["orig"][k]).double()).sum().item()
                   for k in keys)

    groups = {"все веса": [k for k in sd["orig"] if sd["orig"][k].is_floating_point()]}
    for part in ("q_proj", "k_proj", "v_proj", "b_proj", "o_proj", "mlp", "embeddings"):
        groups[part] = [k for k in groups["все веса"] if part in k]
    rows = []
    for name, keys in groups.items():
        if not keys:
            continue
        n0 = math.sqrt(sum((sd["orig"][k].double() ** 2).sum().item() for k in keys))
        d0, n1, dn = dist("delta", "orig", keys), dist("dlr1n", "orig", keys), dist("dlr1n", "delta", keys)
        rows.append(dict(group=name, norm_orig=round(n0, 3), delta_minus_orig=round(d0, 4), dlr1n_minus_orig=round(n1, 4),
                         dlr1n_minus_delta=round(dn, 4), rel_step=round(d0 / n0, 5), rel_between=round(dn / d0, 4),
                         cos_updates=round(dot(keys) / (d0 * n1), 5)))
    write("weights.csv", rows)
    PZ.log("веса: " + "; ".join(f"{r['group']}: шаг {r['rel_step']:.2e} нормы, между вариантами {r['rel_between']:.3f} шага, "
                                f"cos {r['cos_updates']:.4f}" for r in rows[:1]), OUT / "log.txt")

    # --- λ после обучения
    lam = lam_ft.exp().cpu().numpy()
    write("lambda.csv", [dict(layer=l, head=h, lam=round(float(lam[l, h]), 4)) for l in range(L) for h in range(H)])

    # --- чувствительность к силе записи
    land = PZ.pg_passages(N_LAND, LAND_SEED, tok)
    rows = []

    def add(wname, mode, val, log_lam):
        nll = pg_nll(model, "delta" if log_lam is None else "dlr1n", log_lam, land)
        rows.append(dict(weights=wname, mode=mode, lam=val, loss=round(float(nll.mean()), 5),
                         first256=round(float(nll[:, :256].mean()), 5), last256=round(float(nll[:, -256:].mean()), 5)))
        PZ.log(f"landscape {wname} {mode} {val}: {rows[-1]['loss']:.4f}", OUT / "log.txt")

    for wname in ("orig", "delta", "dlr1n"):
        model.load_state_dict(sd[wname])
        add(wname, "дельта", "inf", None)
        for u in UNIFORM:
            add(wname, "одинаковый λ", u, torch.full((L, H), math.log(u), device="cuda"))
        if wname == "dlr1n":
            add(wname, "выученные λ × c", 1.0, lam_ft)
            for c in SCALES:
                add(wname, "выученные λ × c", c, lam_ft + math.log(c))
    write("landscape.csv", rows)

    # --- сильная запись в одном слое исходной модели
    model.load_state_dict(sd["orig"])
    sub = land[:N_LAYER]
    base = float(pg_nll(model, "delta", None, sub).mean())
    rows = []
    sets = [(f"{l}", [l]) for l in range(L)] + [("0–7", list(range(8))), ("8–15", list(range(8, 16))), ("16–23", list(range(16, 24)))]
    for name, ls in sets:
        row = dict(layers=name)
        for u in (1.0, 0.3):
            ll = torch.full((L, H), OFF, device="cuda")
            ll[ls] = math.log(u)
            row[f"rel_lam{u:g}"] = round(float(pg_nll(model, "dlr1n", ll, sub).mean()) / base - 1, 5)
        rows.append(row)
        PZ.log(f"слои {name}: " + ", ".join(f"{k} {100 * v:+.2f}%" for k, v in row.items() if k != "layers"), OUT / "log.txt")
    write("layers.csv", rows)


def heads(a):
    """Чем отличаются чувствительные слои: статистика ключей по головам и сильная запись в одной голове."""
    from exactcache.precond import precond_write
    model, tok = load_model(PD.MODEL, dtype=torch.float32)
    model.eval()
    L, H = len(model.model.layers), model.config.num_heads
    land = PZ.pg_passages(N_LAND, LAND_SEED, tok)[:N_LAYER]
    stat = {}
    for ids in land[:4]:
        sink = {}
        x = torch.tensor(ids, device="cuda")[None]
        with torch.no_grad(), precond_write(model, "delta", 1.0, sink), torch.autocast("cuda", dtype=torch.bfloat16):
            model(input_ids=x, use_cache=False)
        for j, layer in enumerate(sorted(sink)):
            q, k, u, v, beta, scale, o = sink[layer]
            q, k, beta = q[0, 256:], k[0, 256:], beta[0, 256:]                      # [T, H, d], после первых 256 токенов
            kc = k - k.mean(0, keepdim=True)
            cov = torch.einsum("thi,thj->hij", kc.double(), kc.double()) / k.shape[0]
            ev = torch.linalg.eigvalsh(cov).clamp(min=0)
            d = dict(common_k=(k.mean(0).norm(dim=-1) ** 2), common_q=(q.mean(0).norm(dim=-1) ** 2),
                     cos_qk_mean=torch.nn.functional.cosine_similarity(q.mean(0), k.mean(0), dim=-1),
                     beta=beta.mean(0), next_cos=(k[1:] * k[:-1]).sum(-1).mean(0),
                     deff_centered=(ev.sum(-1) ** 2 / (ev ** 2).sum(-1)).float())
            for name, val in d.items():
                stat.setdefault(name, torch.zeros(L, H, device="cuda"))[j] += val.float() / 4
    stat = {n: t.cpu().numpy() for n, t in stat.items()}
    base = float(pg_nll(model, "delta", None, land).mean())
    rows = []
    for l in a.layers:
        for h in range(H):
            ll = torch.full((L, H), OFF, device="cuda")
            ll[l, h] = math.log(0.3)
            rel = float(pg_nll(model, "dlr1n", ll, land).mean()) / base - 1
            rows.append(dict(layer=l, head=h, rel_lam0_3=round(rel, 5), **{n: round(float(t[l, h]), 4) for n, t in stat.items()}))
            PZ.log(f"слой {l}, голова {h}: {100 * rel:+.3f}%; " + ", ".join(f"{n} {t[l, h]:.3f}" for n, t in stat.items()), OUT / "log.txt")
    write("heads.csv", rows)
    write("key_stats.csv", [dict(layer=l, head=h, **{n: round(float(t[l, h]), 4) for n, t in stat.items()})
                            for l in range(L) for h in range(H)])
    for l in range(L):
        print(f"слой {l:2d}: " + ", ".join(f"{n} {np.median(t[l]):.3f} (до {t[l].max():.3f})" for n, t in stat.items()))


def tables(a):
    rd = lambda p: list(csv.DictReader(p.open()))
    acc0 = np.array([float(r["acc"]) for r in rd(OUT / "before_phone.csv")])
    pg0 = np.array([float(r["mean"]) for r in rd(OUT / "before_pg19.csv")])
    acc, pg, pos = {}, {}, {}
    for r in rd(PD.RES / "phone_per_text.csv"):
        acc.setdefault(r["variant"], {})[int(r["text"])] = float(r["acc"])
    for r in rd(PD.RES / "pg19_per_passage.csv"):
        pg.setdefault(r["variant"], {})[int(r["passage"])] = float(r["mean"])
        pos.setdefault(r["variant"], {})[int(r["passage"])] = [float(v) for k, v in r.items() if k.startswith("pos")]
    vec = lambda d, v: np.array([d[v][i] for i in sorted(d[v])])
    rel = lambda xy: xy[:, 0].mean() / xy[:, 1].mean() - 1
    ad, an, pd_, pn = vec(acc, "delta"), vec(acc, "dlr1n"), vec(pg, "delta"), vec(pg, "dlr1n")
    print("1. До и после дообучения (те же 300 книг и 100 отрывков, контроль с дельтой):")
    d, lo, hi = PZ.boot(ad - acc0)
    print(f"   точность: {acc0.mean():.3f} → {ad.mean():.3f}, разность {d:+.3f} [{lo:+.3f}; {hi:+.3f}]")
    d, lo, hi = PZ.boot(np.stack([pd_, pg0], 1), stat=rel)
    print(f"   потери PG-19: {pg0.mean():.4f} → {pd_.mean():.4f}, {100 * d:+.2f}% [{100 * lo:+.2f}; {100 * hi:+.2f}]")
    print("2. dlr1n против дельты после дообучения:")
    print(f"   телефонные книги: различаются {int((ad != an).sum())} текстов из {len(ad)} "
          f"(dlr1n лучше в {int((an > ad).sum())}, хуже в {int((an < ad).sum())}); доля текстов с точностью 0: "
          f"{(ad == 0).mean():.2f} и {(an == 0).mean():.2f}")
    pdm, pnm = np.array(vec(pos, "delta")), np.array(vec(pos, "dlr1n"))
    print("   потери PG-19 по позициям, dlr1n / дельта − 1: "
          + ", ".join(f"{100 * (pnm[:, j].mean() / pdm[:, j].mean() - 1):+.3f}%" for j in range(pdm.shape[1])))
    print(f"   по отрывкам: |разность потерь| медиана {np.median(np.abs(pn - pd_)):.5f}, максимум {np.abs(pn - pd_).max():.5f}")
    lam = {}
    for r in rd(OUT / "lambda.csv"):
        lam.setdefault(int(r["layer"]), []).append(float(r["lam"]))
    allv = np.array([x for v in lam.values() for x in v])
    print(f"3. λ после обучения (старт 3): медиана {np.median(allv):.2f}; ниже 2 — {int((allv < 2).sum())} голов, "
          f"ниже 1 — {int((allv < 1).sum())}, выше 6 — {int((allv > 6).sum())}, выше 10 — {int((allv > 10).sum())} из {len(allv)}")
    for l in sorted(lam):
        v = np.array(lam[l])
        print(f"   слой {l:2d}: медиана {np.median(v):5.2f}, от {v.min():5.2f} до {v.max():5.2f}")
    print("4. Веса:")
    for r in rd(OUT / "weights.csv"):
        print(f"   {r['group']:10s}: сдвиг от исходных {100 * float(r['rel_step']):.3f}% нормы; между вариантами "
              f"{100 * float(r['rel_between']):.1f}% этого сдвига; косинус сдвигов {float(r['cos_updates']):.4f}")
    print("5. Потери PG-19 при разной силе записи (20 отрывков), относительно дельты на тех же весах:")
    rows = rd(OUT / "landscape.csv")
    for w in ("orig", "delta", "dlr1n"):
        base = float(next(r["loss"] for r in rows if r["weights"] == w and r["mode"] == "дельта"))
        print(f"   веса {w:5s}: дельта {base:.4f}; " + "; ".join(
            f"{r['mode'][:9]} {r['lam']}: {100 * (float(r['loss']) / base - 1):+.2f}%"
            for r in rows if r["weights"] == w and r["mode"] != "дельта"))
    print("6. Сильная запись в одном слое исходной модели, потери относительно дельты:")
    for r in rd(OUT / "layers.csv"):
        print(f"   слои {r['layers']:6s}: λ = 1: {100 * float(r['rel_lam1']):+.3f}%, λ = 0,3: {100 * float(r['rel_lam0.3']):+.3f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("evals", "tables", "heads"))
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 6, 7])
    a = ap.parse_args()
    {"evals": evals, "tables": tables, "heads": heads}[a.mode](a)
