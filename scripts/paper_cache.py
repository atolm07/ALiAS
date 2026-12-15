"""Таблицы для статьи «кэш» (`papers/cache/`): перенос чисел из `data/` и сводки по готовым результатам.

Только процессор, новых прогонов нет:
  PYTHONPATH=src .venv/bin/python scripts/paper_cache.py      # → results/paper_cache/*.csv

Перенос из `data/` (в git этой папки нет):
  dump_check.csv     — проверка выгрузок готовых моделей: худшая относительная ошибка пересчёта выхода ядра
                       по выгрузке в fp64 и допуск (`data/dumps/<модель>/meta.json`, `scripts/stage1_dump.py`);
  retrofit_pilot.csv — пилот кэша в готовой GDN 1.3B на калибровочных текстах (`data/stage2a/pilot.log`, строки,
                       которые печатает `scripts/stage2a_phone.py`): совпадение с исходной моделью при m = 0,
                       выбор числа записей E, три формы чтения. Строки «[диагностика]», дописанные в журнал вручную,
                       и развёртка по ε точного чтения не переносятся.
Сводки по готовым таблицам `results/`:
  tail_shares.csv    — доля хвоста τ_m от размера кэша: медиана по головам средних по текстам
                       (`results/explore/cache_*.csv`, как на рисунке закона доли хвоста);
  leverage_load.csv  — средний рычаг, общая доля наборов И2 и И3 и выигрыш набора И3 над набором И2 (офлайн) по
                       нагрузке t/d_k у нагруженных голов GDN 340M, постановка A, 8 текстов
                       (`results/explore/leverage_gdn-340m.csv`);
  routing_block.csv  — маршрут раз в C шагов против пошагового И2: медиана по головам 1 − М1(вариант)/М1(И2)
                       (`results/explore/routing*_*.csv`);
  mqar_memory.csv    — MQAR: память слоя на генерации и порог N90, медиана по сидам (`results/stage4a/summary.csv`);
  mqar_cost.csv      — MQAR: цена добавочной пары в числах памяти — у кэша (слот d_k + d_v + 1 чисел, сдвиг порога —
                       медиана парных разностей из `results/stage4a/criterion.csv`) и у ключа (измерение — d_v чисел);
  mqar_probes.csv    — MQAR: вес нулевого слота и шлюз η на позициях запросов при выбранной скорости обучения
                       (`results/stage4a/runs/*.json`, `lr_choice-L1-st20000.json`);
  mqar_naive.csv     — MQAR: порог N90 грубой модели «пары кэша точны, остальные N − m — как у GDN при N − m парах»
                       по сидам (кривые GDN из `results/stage4a/summary.csv`, счёт как в `scripts/figures.py`).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paper_cache"
MODELS = ["gdn-340m", "gdn-1.3b", "gdn-340m-hybrid", "deltanet-340m", "qwen3.5-0.8b"]


def dump_check():
    rows = []
    for model in MODELS:
        meta = json.loads((ROOT / "data/dumps" / model / "meta.json").read_text())
        c = meta["check"]
        rows.append(dict(model=model, dtype=meta["dtype"].replace("torch.", ""), tol=c["tol"], worst_rel_err=c["worst"],
                         tokens=meta["n"], texts=len(meta["texts"]), layers=len(meta["layers"]), heads=meta["heads"],
                         d_k=meta["d_k"], d_v=meta["d_v"]))
    pd.DataFrame(rows).to_csv(OUT / "dump_check.csv", index=False)


TIME = r"^\[\d\d:\d\d:\d\d\] "
PILOT = [  # (вид строки, регулярное выражение, имена полей)
    ("logits_m0", TIME + r"m = 0 против исходной модели: относительная ошибка логитов ([\d.e+-]+), совпадение argmax ([\d.]+)$",
     ("rel_err", "argmax_match")),
    ("calib_E", TIME + r"E = (\d+): точность без кэша ([\d.]+) \(по текстам ([\d.]+)–([\d.]+)\), длина (\d+) токенов",
     ("E", "acc", "acc_min", "acc_max", "tokens")),
    ("read_none", TIME + r"E = (\d+), без кэша: точность ([\d.]+), потери ([\d.]+)$", ("E", "acc", "loss")),
    ("read_window", TIME + r"E = (\d+), окно, m = (\d+), чтение (\w+): точность ([\d.]+), потери ([\d.]+)$",
     ("E", "m", "read", "acc", "loss")),
]


def retrofit_pilot():
    rows = []
    for line in (ROOT / "data/stage2a/pilot.log").read_text().splitlines():
        for kind, pattern, names in PILOT:
            hit = re.match(pattern, line)
            if hit:
                rows.append(dict(kind=kind, **dict(zip(names, hit.groups()))))
                break
    d = pd.DataFrame(rows, columns=["kind", "E", "m", "read", "acc", "acc_min", "acc_max", "tokens", "loss", "rel_err",
                                    "argmax_match"])
    assert (d.kind == "logits_m0").sum() == 1 and (d.kind == "read_window").sum() == 6, "журнал пилота не тот"
    d.to_csv(OUT / "retrofit_pilot.csv", index=False)


def tail_shares():
    rows = []
    for model, n in (("gdn-340m", 2048), ("gdn-1.3b", 2048), ("gdn-340m-hybrid", 2048), ("deltanet-340m", 2048),
                     ("qwen3.5-0.8b", 8192)):
        path = ROOT / f"results/explore/cache_{model}.csv"
        if not path.exists():
            continue
        c = pd.read_csv(path)
        ms = [int(col[4:]) for col in c.columns if col.startswith("tau_")]
        tau = c.groupby(["layer", "head"])[[f"tau_{m}" for m in ms]].mean().median()
        heads = c.groupby(["layer", "head"]).ngroups
        rows += [dict(model=model, n=n, m=m, pair_share=m / n, tau=float(tau[f"tau_{m}"]), heads=heads) for m in ms]
    pd.DataFrame(rows).to_csv(OUT / "tail_shares.csv", index=False)


def leverage_load():
    L = pd.read_csv(ROOT / "results/explore/leverage_gdn-340m.csv")
    L = L[L.setting == "A"].assign(load=lambda x: (x.t / 256).round().astype(int))
    texts = L.text.nunique()
    h = L.groupby(["layer", "head", "load"]).agg(kappa=("kappa", "mean"), mean_h=("mean_h", "mean"),
                                                 overlap=("overlap", "mean"), gain3_2=("gain3_2", "mean")).reset_index()
    h = h[h.kappa >= 1]
    out = h.groupby("load").agg(heads=("mean_h", "size"), mean_h=("mean_h", "median"), overlap=("overlap", "median"),
                                gain3_2=("gain3_2", "median"))
    out.reset_index().assign(texts=texts).to_csv(OUT / "leverage_load.csv", index=False)


def routing_block():
    rows = []
    for model in ("gdn-340m", "deltanet-340m"):
        r = pd.concat([pd.read_csv(ROOT / f"results/explore/routing_{model}.csv"),
                       pd.read_csv(ROOT / f"results/explore/routing_extra_{model}.csv")]).drop_duplicates()
        for write in ("delta", "rls"):
            p = r[r.write == write].groupby(["layer", "head", "variant"]).M1.mean().unstack()
            for v in p.columns:
                if v != "I2":
                    rows.append(dict(model=model, write=write, variant=v, heads=len(p),
                                     gain_vs_I2_med=float(np.median(1 - p[v] / p["I2"]))))
    pd.DataFrame(rows).to_csv(OUT / "routing_block.csv", index=False)


def mqar_memory():
    s = pd.read_csv(ROOT / "results/stage4a/summary.csv")
    crit = pd.read_csv(ROOT / "results/stage4a/criterion.csv")
    g = s.groupby("config").agg(m=("m", "first"), d_k=("d_k", "first"), d_v=("d_v", "first"),
                                memory=("memory", "first"), N90_med=("N90", "median")).reset_index()
    base = float(g.loc[g.config == "gdn", "N90_med"].iloc[0])
    rows = []
    for m in (16, 32):                                       # кэш: прибавка порога на слот (сдвиг — медиана парных разностей)
        shift = float(crit[(crit.m == m) & crit.comparison.str.startswith("п. 1")]["median"].iloc[0])
        slot = 32 + 64 + 1
        rows.append(dict(kind="cache", config=f"ours{m}", extra_units=m, unit_numbers=slot, extra_pairs=shift,
                         pairs_per_unit=shift / m, numbers_per_pair=slot / (shift / m)))
    for cfg in ("gdn_eq16",):                                # ключ: прибавка порога на измерение (d_eq32 упёрся в верх сетки)
        r = g[g.config == cfg].iloc[0]
        dims, extra = int(r.d_k) - 32, float(r.N90_med) - base
        rows.append(dict(kind="key", config=cfg, extra_units=dims, unit_numbers=int(r.d_v), extra_pairs=extra,
                         pairs_per_unit=extra / dims, numbers_per_pair=int(r.d_v) / (extra / dims)))
    g.to_csv(OUT / "mqar_memory.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "mqar_cost.csv", index=False)


def mqar_probes():
    lr = json.loads((ROOT / "results/stage4a/lr_choice-L1-st20000.json").read_text())
    rows = []
    for path in sorted((ROOT / "results/stage4a/runs").glob("*.json")):
        d = json.loads(path.read_text())
        cfg = path.name.split("-L1-")[0]
        if not d.get("probe") or abs(d["lr"] - lr[cfg]) > 1e-12:
            continue
        for N, p in d["probe"].items():
            rows.append(dict(config=cfg, seed=d["seed"], lr=d["lr"], N=int(N), null_weight=p["null0"], eta=p.get("eta0")))
    pd.DataFrame(rows).to_csv(OUT / "mqar_probes.csv", index=False)


NS = list(range(8, 161, 8))      # сетка N теста MQAR


def _n90(acc, level=0.9):
    """Первое пересечение уровня сверху, линейная интерполяция (как в `scripts/stage4a_report.py`)."""
    for i in range(1, len(NS)):
        if acc[i - 1] >= level > acc[i]:
            return NS[i - 1] + (acc[i - 1] - level) / (acc[i - 1] - acc[i]) * (NS[i] - NS[i - 1])
    return float(NS[-1])


def mqar_naive():
    d = pd.read_csv(ROOT / "results/stage4a/summary.csv")
    rows = []
    for _, r in d[d.config == "gdn"].sort_values("seed").iterrows():
        acc = [r[f"acc_{n}"] for n in NS]
        for m in (16, 32):
            s = m // 8
            naive = [(m + (n - m) * acc[i - s]) / n if i >= s else 1.0 for i, n in enumerate(NS)]
            rows.append(dict(m=m, seed=int(r.seed), N90_gdn=_n90(acc), N90_naive=_n90(naive)))
    pd.DataFrame(rows).to_csv(OUT / "mqar_naive.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for make in (dump_check, retrofit_pilot, tail_shares, leverage_load, routing_block, mqar_memory, mqar_probes,
                 mqar_naive):
        make()
    print("готово:", ", ".join(sorted(p.name for p in OUT.glob("*.csv"))))
