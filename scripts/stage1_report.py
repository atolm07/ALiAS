"""Этап 1: главное сравнение И3 против И2 и вердикт по критерию.

Запуск: PYTHONPATH=src .venv/bin/python scripts/stage1_report.py gdn-340m [...]
Берёт κ голов из data/stage1/diag_<модель>.parquet и прогоны data/stage1/sim/<модель>/I{2,3}_<запись>_m32_A.npz.
М1 головы — среднее по текстам и 8 точкам; выигрыш головы — 1 − М1(И3)/М1(И2).
Критерий для правила записи: медиана выигрыша по нагруженным головам (κ ≥ 1) ≥ 10% и нагруженных
голов ≥ 1/4 всех. ДИ медианы — бутстреп по текстам (1000 повторов, сид 42; набор нагруженных голов
фиксирован). p — двусторонний бутстреп-p для «медиана = 0» (не меньше 1/повторов); texts_won — доля текстов,
на которых медиана выигрыша по нагруженным головам > 0. То же по всем головам — суффикс _all (головы, где М1 = 0/0, —
в (a) кэш держит всю их память, — не учитываются; их число — undefined).
Пишет results/stage1/core.csv; с --grid — то же сравнение во всех посчитанных ячейках сетки (m, постановка)
в results/stage1/gain_grid.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def head_kappa(model: str) -> np.ndarray:
    df = pd.read_parquet(ROOT / "data" / "stage1" / f"diag_{model}.parquet")
    k = df.groupby(["layer", "head"]).kappa.mean().unstack()        # [слои, головы]
    return k.to_numpy()


def boot_p(boot: np.ndarray, reps: int) -> float:
    """Двусторонний бутстреп-p для «статистика = 0» по перцентилям; не меньше 1/повторов."""
    return float(max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / reps))


def core(model: str, write: str, m: int = 32, setting: str = "A", reps: int = 1000) -> dict:
    d = ROOT / "data" / "stage1" / "sim" / model
    r2, r3 = (np.load(d / f"I{i}_{write}_m{m}_{setting}.npz") for i in (2, 3))
    a2, a3 = r2["M1"], r3["M1"]                                       # [L, T, H, P]
    kappa = head_kappa(model)                                         # [L, H]
    loaded = kappa >= 1
    per_text2, per_text3 = a2.mean(-1), a3.mean(-1)                   # [L, T, H]
    with np.errstate(invalid="ignore"):                               # в (a) у голов с короткой памятью М1 = 0/0
        gain = 1 - per_text3.mean(1) / per_text2.mean(1)              # [L, H]
    rng = np.random.default_rng(42)
    T = a2.shape[1]
    boot, boot_all = [], []
    for _ in range(reps):
        idx = rng.integers(0, T, T)
        with np.errstate(invalid="ignore"):
            g = 1 - per_text3[:, idx].mean(1) / per_text2[:, idx].mean(1)
        boot.append(np.nanmedian(g[loaded]) if loaded.any() else np.nan)
        boot_all.append(np.nanmedian(g))
    boot, boot_all = np.array(boot), np.array(boot_all)
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    lo_all, hi_all = np.quantile(boot_all, [0.025, 0.975])
    med = float(np.nanmedian(gain[loaded])) if loaded.any() else float("nan")
    frac = float(loaded.mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        text_gain = np.moveaxis(1 - per_text3 / per_text2, 1, 0)              # [T, L, H]
    return dict(model=model, write=write, m=m, setting=setting, heads=int(loaded.size), loaded=int(loaded.sum()),
                loaded_frac=round(frac, 4), gain_med_loaded=round(med, 4), ci_lo=round(float(lo), 4),
                ci_hi=round(float(hi), 4), p=boot_p(boot, reps) if loaded.any() else np.nan,
                texts_won=round(float((np.nanmedian(text_gain[:, loaded], 1) > 0).mean()), 4) if loaded.any() else np.nan,
                win_frac_loaded=round(float((gain[loaded] > 0).mean()), 4) if loaded.any() else np.nan,
                gain_med_all=round(float(np.nanmedian(gain)), 4), ci_lo_all=round(float(lo_all), 4),
                ci_hi_all=round(float(hi_all), 4), p_all=boot_p(boot_all, reps),
                texts_won_all=round(float((np.nanmedian(text_gain.reshape(T, -1), 1) > 0).mean()), 4),
                undefined=int(np.isnan(gain).sum()),
                flip_loaded=round(float(r3["flip"].mean(1)[loaded].mean()), 4) if loaded.any() else np.nan,
                M1_I2_loaded=round(float(per_text2.mean(1)[loaded].mean()), 4) if loaded.any() else np.nan,
                passed=bool(med >= 0.10 and frac >= 0.25))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()
    if args.grid:
        rows = [core(model, write, m, setting) for model in args.models for setting in ("A", "a")
                for m in (16, 32, 64) for write in ("delta", "rls")
                if all((ROOT / "data" / "stage1" / "sim" / model / f"I{i}_{write}_m{m}_{setting}.npz").exists()
                       for i in (2, 3))]
        df = pd.DataFrame(rows)
        df.to_csv(ROOT / "results" / "stage1" / "gain_grid.csv", index=False)
        print(df.to_string(index=False))
        return
    rows = [core(model, write) for model in args.models for write in ("delta", "rls")]
    df = pd.DataFrame(rows)
    path = ROOT / "results" / "stage1" / "core.csv"
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.set_index(["model", "write"]).index.isin(df.set_index(["model", "write"]).index)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
