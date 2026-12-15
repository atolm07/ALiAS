"""Сверка теории: офлайн-предсказания (scripts/audit_offline.py) против онлайн-прогонов этапа 1 (РМНК, m = 32, A).

В точке t = n онлайн-состояние РМНК — точный МНК по записанным парам, а М1 правила П0 равна ошибке lin
(проверено на 340M: совпадение до 1e-16), поэтому выигрыш кэша считаем как 1 − М1(И2)/lin.
    У2 (закон доли хвоста): выигрыш кэша ≈ τ_m(1 + excl_m) — то, что даёт набор из m пар с наибольшими
        невязками в исключающем режиме; без исключения было бы τ_m.
    У5 (поправки к выбору — второго порядка): выигрыш И3 над И2 против офлайн-зеркала lev_pred и разброса var_eta.
Пишет results/audit/laws.csv (по моделям) и печатает сводку.
Запуск: PYTHONPATH=src:scripts .venv/bin/python scripts/audit_report.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from stage1_report import head_kappa

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["gdn-340m", "gdn-1.3b", "gdn-340m-hybrid", "deltanet-340m", "qwen3.5-0.8b"]


def joined(model: str) -> pd.DataFrame:
    off = pd.read_csv(ROOT / "results" / "audit" / f"offline_{model}.csv")
    d = ROOT / "data" / "stage1" / "sim" / model
    i2, i3 = (np.load(d / f"I{i}_rls_m32_A.npz") for i in (2, 3))
    li = {l: i for i, l in enumerate(i2["layers"])}
    idx = (off.layer.map(li).to_numpy(), off.text.to_numpy(), off["head"].to_numpy())
    off["I2"], off["I3"] = i2["M1"][..., -1][idx], i3["M1"][..., -1][idx]
    off["gain_cache"] = 1 - off.I2 / off.lin
    off["pred_cache"] = off.tau_32 * (1 + off.excl_32)
    off["gain_lev"] = 1 - off.I3 / off.I2
    kap = head_kappa(model)
    off["loaded"] = kap[off.layer.map(li), off["head"]] >= 1
    lm = np.log([16, 32, 64])
    taus = np.log(off[["tau_16", "tau_32", "tau_64"]].to_numpy())
    off["tail_slope"] = ((taus - taus.mean(1, keepdims=True)) * (lm - lm.mean())).sum(1) / ((lm - lm.mean()) ** 2).sum()
    return off


def main():
    rows = []
    for model in MODELS:
        off = joined(model)
        per_head = off.groupby(["layer", "head"])[["gain_cache", "pred_cache", "tau_32", "gain_lev", "lev_pred",
                                                    "var_eta"]].mean()
        r = dict(model=model, windows=len(off),
                 lin_med=off.lin.median(), tau32_med=off.tau_32.median(), excl32_med=off.excl_32.median(),
                 gain_cache_med=off.gain_cache.median(), pred_cache_med=off.pred_cache.median(),
                 online_over_pred_med=(off.gain_cache / off.pred_cache).median(),
                 rho_cache_window=spearmanr(off.gain_cache, off.pred_cache)[0],
                 rho_cache_head=spearmanr(per_head.gain_cache, per_head.pred_cache)[0],
                 r2_cache_head=np.corrcoef(per_head.gain_cache, per_head.pred_cache)[0, 1] ** 2,
                 gain_lev_med=off.gain_lev.median(), lev_pred_med=off.lev_pred.median(),
                 rho_lev_head=spearmanr(per_head.gain_lev, per_head.lev_pred)[0],
                 rho_lev_var_head=spearmanr(per_head.gain_lev, per_head.var_eta)[0],
                 ov_xs_med=off.ov_xs.median(), tail_slope_med=off.tail_slope.median())
        for kind, g in off.groupby("kind"):
            r[f"tau32_{kind}"] = g.tau_32.median()
            r[f"gain_cache_{kind}"] = g.gain_cache.median()
            r[f"tail_slope_{kind}"] = g.tail_slope.median()
        rows.append(r)
        off.to_csv(ROOT / "results" / "audit" / f"joined_{model}.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "audit" / "laws.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.set_index("model").T.round(4).to_string())


if __name__ == "__main__":
    main()
