"""Этап 1, шаг 3: диагностики по выгрузкам — первый сигнал до онлайн-моделирования.

Запуск: PYTHONPATH=src .venv/bin/python scripts/stage1_diag.py gdn-340m [gdn-1.3b ...]

По каждой голове, тексту и точке t = n/8, …, n (exactcache.diagnostics) пишет полную таблицу
в data/stage1/diag_<модель>.parquet, а сводку по моделям — в results/stage1/diag_summary.csv.

Сводка (определения зафиксированы до запуска):
    κ головы — среднее κ_t по 8 точкам и всем текстам; голова нагружена, если κ ≥ 1;
    по нагруженным головам — медианы по головам от медиан по текстам и точкам;
    early_stop — у каждой нагруженной головы медиана Спирмена ≥ 0,99 и доля общих пар в верхних 32 ≥ 0,95,
                 в постановках A и (a).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from exactcache.diagnostics import FIELDS, layer_diagnostics

ROOT = Path(__file__).resolve().parents[1]
M_TOP = 32


def diagnose(model: str) -> pd.DataFrame:
    d = ROOT / "data" / "dumps" / model
    meta = json.loads((d / "meta.json").read_text())
    n = meta["n"]
    points = [n * i // 8 for i in range(1, 9)]
    frames = []
    t0 = time.time()
    for layer in meta["layers"]:
        load = lambda x: np.load(d / f"L{layer:02d}.{x}.npy", mmap_mode="r")
        res = layer_diagnostics(load("k"), load("v"), load("log_alpha"), points, m=M_TOP)
        T, H, P = res["kappa"].shape
        idx = pd.MultiIndex.from_product([range(T), range(H), points], names=["text", "head", "t"])
        df = pd.DataFrame({f: res[f].numpy().reshape(-1) for f in FIELDS}, index=idx).reset_index()
        df.insert(0, "layer", layer)
        frames.append(df)
        print(f"  {model} слой {layer:2d}: {time.time() - t0:.0f} с", flush=True)
    df = pd.concat(frames, ignore_index=True)
    kinds = [t["kind"] for t in meta["texts"]]
    df.insert(3, "kind", [kinds[i] for i in df["text"]])
    df.insert(0, "model", model)
    df["d_k"] = meta["d_k"]
    return df


def summarize(df: pd.DataFrame) -> dict:
    dk = int(df["d_k"].iloc[0])
    per_head = df.groupby(["layer", "head"]).agg(
        kappa=("kappa", "mean"), deff=("deff", "median"), deff_w=("deff_w", "median"), mu=("mu", "median"),
        rho_A=("rho_A", "median"), top_A=("top_A", "median"), rho_a=("rho_a", "median"), top_a=("top_a", "median"),
        linr_A=("lin_A", "median"), base_A=("base_A", "median"), linr_a=("lin_a", "median"),
        base_a=("base_a", "median"))
    per_head["linr_A"] /= per_head["base_A"]
    per_head["linr_a"] /= per_head["base_a"]
    loaded = per_head[per_head["kappa"] >= 1]
    q = lambda s, p: float(np.quantile(s, p)) if len(s) else float("nan")
    early = bool(len(loaded)) and all(
        (loaded[f"rho_{s}"] >= 0.99).all() and (loaded[f"top_{s}"] >= 0.95).all() for s in "Aa")
    return dict(
        model=df["model"].iloc[0], heads=len(per_head), loaded=len(loaded),
        loaded_frac=len(loaded) / len(per_head),
        kappa_p10=q(per_head["kappa"], .1), kappa_med=q(per_head["kappa"], .5), kappa_p90=q(per_head["kappa"], .9),
        **{f"{c}_med": q(loaded[c], .5) for c in ("rho_A", "top_A", "rho_a", "top_a", "mu", "linr_A", "linr_a")},
        rho_A_p10=q(loaded["rho_A"], .1), top_A_p10=q(loaded["top_A"], .1),
        rho_a_p10=q(loaded["rho_a"], .1), top_a_p10=q(loaded["top_a"], .1),
        deff_frac_med=q(loaded["deff"] / dk, .5), deff_w_frac_med=q(loaded["deff_w"] / dk, .5),
        early_stop=early)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()
    out_dir = ROOT / "data" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    summ_path = ROOT / "results" / "stage1" / "diag_summary.csv"
    rows = pd.read_csv(summ_path).set_index("model").to_dict("index") if summ_path.exists() else {}
    for model in args.models:
        df = diagnose(model)
        df.to_parquet(out_dir / f"diag_{model}.parquet")
        s = summarize(df)
        rows[s.pop("model")] = s
        print(json.dumps({model: s}, ensure_ascii=False, indent=1), flush=True)
    pd.DataFrame.from_dict(rows, orient="index").rename_axis("model").round(4).to_csv(summ_path)


if __name__ == "__main__":
    main()
