"""Поиск новых подходов: когда поправка на рычаг вообще может изменить выбор кэша. Разведка, не прогон этапа.

МНК по первым t парам окна (λ = 10⁻³), невязки e_j и рычаги h_j = k_jᵀP⁻¹k_j. Для состояния, в которое пара j
не записана, её невязка r_j = e_j/(1 − h_j), рычаг g_j = h_j/(1 − h_j), поэтому цены правил через e и h:
    П2: ‖e‖²,   И2: ‖r‖² = ‖e‖²/(1 − h)²,   И3: ‖r‖²/(1 + g) = ‖e‖²/(1 − h).
Средний рычаг равен DoF/t, поэтому без затухания он падает как d_k/t и цены И2 и И3 сходятся.
Постановки: A (без затухания) и b (затухающие веса: вес пары j в точке t — ρ_tj², ρ — из модели; это МНК
по строкам ρ·k, ρ·v, точность P = Σρ²kkᵀ + λI забывает вместе с состоянием).
По каждой голове, тексту и точке t:
    mean_h   — средний рычаг (с весами в b);
    h_top    — средний рычаг в 32 парах с наибольшей ценой И2;
    overlap  — доля общих пар в наборах из 32 пар по ценам И2 и И3;
    gain3_2  — выигрыш исключающего МНК от набора И3, делённый на выигрыш от набора И2, минус 1;
    gain3_0  — то же относительно набора П2 (по ‖e‖²).
Запуск: PYTHONPATH=src:scripts .venv/bin/python scripts/explore_leverage.py gdn-340m [...]
→ results/explore/leverage_<модель>.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from explore_cache import LAM, M, excl_gain
from explore_events import TEXTS
from stage1_report import head_kappa

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for model in args.models:
        d = ROOT / "data" / "dumps" / model
        meta = json.loads((d / "meta.json").read_text())
        layers, H, n = meta["layers"], meta["heads"], meta["n"]
        texts = TEXTS[meta["corpus"]]
        T = len(texts)
        kap = head_kappa(model)
        rows = []
        for li, layer in enumerate(layers):
            get = lambda name: torch.from_numpy(np.load(d / f"L{layer:02d}.{name}.npy", mmap_mode="r")[texts].copy())
            K = get("k").double().permute(0, 2, 1, 3).reshape(T * H, n, -1)
            V = get("v").double().permute(0, 2, 1, 3).reshape(T * H, n, -1)
            la = get("log_alpha").double().permute(0, 2, 1).reshape(T * H, n).cumsum(-1)
            for t in (n // 8, n // 4, n // 2, n):
                for setting in ("A", "b"):
                    rho = (la[:, t - 1:t] - la[:, :t]).exp().unsqueeze(-1) if setting == "b" else 1.0
                    Kt, Vt = K[:, :t] * rho, V[:, :t] * rho
                    P = Kt.transpose(1, 2) @ Kt + LAM * torch.eye(Kt.shape[-1], dtype=Kt.dtype)
                    L = torch.linalg.cholesky(P)
                    E = Vt - Kt @ torch.cholesky_solve(Kt.transpose(1, 2) @ Vt, L)
                    h = (torch.linalg.solve_triangular(L, Kt.transpose(1, 2), upper=False) ** 2).sum(1)   # [B, t]
                    e2 = (E * E).sum(-1)
                    sets = {name: c.topk(M, -1).indices for name, c in
                            (("P2", e2), ("I2", e2 / (1 - h) ** 2), ("I3", e2 / (1 - h)))}
                    gain = {name: excl_gain(Kt, E, L, C)[0] for name, C in sets.items()}
                    both = (sets["I2"].unsqueeze(2) == sets["I3"].unsqueeze(1)).any(2).double().mean(1)
                    neff = (rho ** 2).sum((1, 2)) if setting == "b" else torch.full((T * H,), float(t))
                    for i in range(T * H):
                        rows.append(dict(layer=layer, text=texts[i // H], head=i % H, t=t, setting=setting,
                                         kappa=float(kap[li, i % H]), load_t=float(neff[i]) / Kt.shape[-1],
                                         mean_h=float(h[i].sum() / neff[i]),
                                         h_top=float(h[i, sets["I2"][i]].mean()), overlap=float(both[i]),
                                         gain3_2=float(gain["I3"][i] / gain["I2"][i] - 1),
                                         gain3_0=float(gain["I3"][i] / gain["P2"][i] - 1)))
            print(f"  {model} слой {layer}", flush=True)
        df = pd.DataFrame(rows)
        out = ROOT / "results" / "explore"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"leverage_{model}.csv", index=False)
        pd.set_option("display.width", 200)
        cols = ["load_t", "mean_h", "h_top", "overlap", "gain3_2", "gain3_0"]
        print(f"{model}: все головы, медианы")
        print(df.groupby(["setting", "t"])[cols].median().round(4).to_string())
        ld = df[df.kappa >= 1]
        if len(ld) and len(ld) < len(df):
            print(f"{model}: головы с κ ≥ 1, медианы")
            print(ld.groupby(["setting", "t"])[cols].median().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
