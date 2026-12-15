"""Поиск новых подходов: правила записи между дельтой и РМНК на настоящих головах. Разведка, не прогон этапа.

Постановка A, кэша нет, метрика М1 в 8 точках t = n/8 … n (как у правила П0 этапа 1).
Все варианты — решатели одной системы блока (Д3 во внутреннем путеводителе по теории):
    шум пары λ_t = 1/β_t − 1 (β из модели), M = diag(λ) + K P0⁻¹ Kᵀ, S ← S + P0⁻¹ Kᵀ M⁻¹ (V − K S).
    delta       — блок из одной пары, P0 = I: ровно правило дельты модели;
    blockC      — «блочная дельта»: точный МНК внутри блока из C пар, P0 = I в начале каждого блока
                  (точность между блоками не хранится, лишнего состояния нет);
    blockC_wΩ   — то же, но точность переходит в следующий блок с весом Ω: P0 ← I + Ω (P − I); Ω = 1 — полный
                  взвешенный РМНК;
    diag        — диагональная точность в исходном базисе: P ≈ diag(1 + Σ k²/λ);
    step_kappa  — дельта со скалярным шагом β_t = 1/(1 + t/d_k) (шаг РМНК при изотропной точности, без затухания);
    avg, ema64, ema256 — состояние дельты, усреднённое по времени (равномерно или экспоненциально);
    lowrankR    — точность только в R главных направлениях ключей окна (базис — собственные векторы KᵀK всего
                  окна, то есть подсказка из будущего: это верхняя оценка для точности малого ранга),
                  в остальных направлениях — как у дельты: P ≈ I + U D Uᵀ (флаг --extra).
Эталоны берём из сетки этапа 1: П0 с дельтой (должна совпасть с delta) и П0 с РМНК (λ = 10⁻³, без весов).
Запуск: PYTHONPATH=src .venv/bin/python scripts/explore_write.py gdn-340m [deltanet-340m ...]
→ results/explore/write_<модель>.csv
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
TEXTS = {"short": [0, 4, 8, 12, 16, 20, 22, 27], "long": list(range(8))}
F64 = torch.float64


def load(model: str, texts: list[int]):
    d = ROOT / "data" / "dumps" / model
    meta = json.loads((d / "meta.json").read_text())

    def get(name):
        x = np.stack([np.load(d / f"L{l:02d}.{name}.npy", mmap_mode="r")[texts] for l in meta["layers"]])
        x = np.moveaxis(x, 3, 2)                                            # [L, T, H, n, ...]
        return torch.from_numpy(np.ascontiguousarray(x.reshape((-1,) + x.shape[3:])))
    return meta, get("k"), get("v"), get("beta")


def m1(S, K, V, t, step=96):
    """М1 в точке t: Σ_j<t ‖Sᵀk_j − v_j‖² / Σ ‖v_j‖². S: [B, d_k, d_v]."""
    out = torch.empty(S.shape[0], dtype=F64)
    for s in range(0, S.shape[0], step):
        k, v = K[s:s + step, :t].float(), V[s:s + step, :t].float()
        e = ((k @ S[s:s + step].float() - v) ** 2).sum((1, 2)).double()
        out[s:s + step] = e / (v * v).sum((1, 2)).double()
    return out


def run_blocks(K, V, beta, C, omega, points):
    B, n, dk = K.shape
    S = torch.zeros(B, dk, V.shape[-1], dtype=F64)
    eye = torch.eye(dk, dtype=F64)
    P = eye.repeat(B, 1, 1) if omega > 0 else None
    res = []
    for c0 in range(0, n, C):
        Kc, Vc = K[:, c0:c0 + C].double(), V[:, c0:c0 + C].double()
        lam = 1 / beta[:, c0:c0 + C].double().clamp(1e-3, 1 - 1e-3) - 1
        X = Kc if P is None else torch.cholesky_solve(Kc.transpose(1, 2), torch.linalg.cholesky(P)).transpose(1, 2)
        M = X @ Kc.transpose(1, 2) + torch.diag_embed(lam)
        Y = torch.cholesky_solve(Vc - Kc @ S, torch.linalg.cholesky(M))
        S = S + X.transpose(1, 2) @ Y
        if P is not None:
            P = P + Kc.transpose(1, 2) @ (Kc / lam.unsqueeze(-1))
            P = eye + omega * (P - eye)
        if c0 + C in points:
            res.append(m1(S, K, V, c0 + C))
    return torch.stack(res, -1)


def run_steps(K, V, beta, points, kind):
    """Пошаговые варианты в fp32: delta (+ усреднения), diag, step_kappa."""
    B, n, dk = K.shape
    S = torch.zeros(B, dk, V.shape[-1])
    avg = {"avg": S.clone(), "ema64": S.clone(), "ema256": S.clone()} if kind == "delta" else {}
    p = torch.ones(B, dk)
    res = {name: [] for name in ([kind] + list(avg))}
    for t in range(n):
        k, v, b = K[:, t].float(), V[:, t].float(), beta[:, t].float().clamp(1e-3, 1 - 1e-3)
        r = v - (k.unsqueeze(1) @ S).squeeze(1)
        if kind == "delta":
            gain = b.unsqueeze(-1) * k
        elif kind == "step_kappa":
            gain = k / (1 + t / dk)
        else:                                                              # diag
            lam = 1 / b - 1
            u = k / p
            gain = u / (lam + (u * k).sum(-1)).unsqueeze(-1)
            p = p + k * k / lam.unsqueeze(-1)
        S.baddbmm_(gain.unsqueeze(2), r.unsqueeze(1))
        if avg:
            avg["avg"].add_((S - avg["avg"]) / (t + 1))
            avg["ema64"].add_((S - avg["ema64"]) * max(1 / 64, 1 / (t + 1)))
            avg["ema256"].add_((S - avg["ema256"]) * max(1 / 256, 1 / (t + 1)))
        if t + 1 in points:
            res[kind].append(m1(S, K, V, t + 1))
            for name, A in avg.items():
                res[name].append(m1(A, K, V, t + 1))
    return {name: torch.stack(v, -1) for name, v in res.items()}


def run_lowrank(K, V, beta, r, points):
    B, n, dk = K.shape
    U = []
    for s in range(0, B, 64):
        k = K[s:s + 64].double()
        U.append(torch.linalg.eigh(k.transpose(1, 2) @ k).eigenvectors[..., -r:].float())
    U = torch.cat(U)                                                       # [B, d_k, r]
    S = torch.zeros(B, dk, V.shape[-1])
    D = torch.zeros(B, r, r, dtype=F64)
    eye = torch.eye(r, dtype=F64)
    res = []
    for t in range(n):
        k, v, b = K[:, t].float(), V[:, t].float(), beta[:, t].float().clamp(1e-3, 1 - 1e-3)
        lam = 1 / b - 1
        c = (U.transpose(1, 2) @ k.unsqueeze(-1)).squeeze(-1)             # [B, r]
        y = torch.linalg.solve(eye + D, D @ c.double().unsqueeze(-1)).squeeze(-1).float()
        u = k - (U @ y.unsqueeze(-1)).squeeze(-1)                         # P⁻¹k, P = I + U D Uᵀ
        gain = u / (lam + (u * k).sum(-1)).unsqueeze(-1)
        S.baddbmm_(gain.unsqueeze(2), (v - (k.unsqueeze(1) @ S).squeeze(1)).unsqueeze(1))
        D.baddbmm_((c / lam.unsqueeze(-1)).double().unsqueeze(2), c.double().unsqueeze(1))
        if t + 1 in points:
            res.append(m1(S, K, V, t + 1))
    return torch.stack(res, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--extra", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for model in args.models:
        meta0 = json.loads((ROOT / "data" / "dumps" / model / "meta.json").read_text())
        texts = TEXTS[meta0["corpus"]]
        meta, K, V, beta = load(model, texts)
        n, H, L = meta["n"], meta["heads"], len(meta["layers"])
        points = [n * i // 8 for i in range(1, 9)]
        out = {}
        t0 = time.time()
        for kind in (() if args.extra else ("delta", "step_kappa", "diag")):
            out.update(run_steps(K, V, beta, set(points), kind))
            print(f"  {model} {kind}: {time.time() - t0:.0f} с", flush=True)
        for r in ((1, 4, 16, 64) if args.extra else ()):
            out[f"lowrank{r}"] = run_lowrank(K, V, beta, r, set(points))
            print(f"  {model} lowrank{r}: {time.time() - t0:.0f} с", flush=True)
        for C, omega in (() if args.extra else ((4, 0), (16, 0), (64, 0), (256, 0), (64, 0.9), (64, 0.99), (64, 1.0))):
            name = f"block{C}" + (f"_w{omega:g}" if omega else "")
            out[name] = run_blocks(K, V, beta, C, omega, set(points))
            print(f"  {model} {name}: {time.time() - t0:.0f} с", flush=True)
        sim = ROOT / "data" / "stage1" / "sim" / model
        for name, write in (("grid_delta", "delta"), ("grid_rls", "rls")):
            ref = np.load(sim / f"P0_{write}_m32_A.npz")["M1"][:, texts]     # [L, T', H, точки]
            out[name] = torch.from_numpy(ref.reshape(-1, ref.shape[-1])).double()
        idx = pd.MultiIndex.from_product([meta["layers"], texts, range(H)], names=["layer", "text", "head"])
        df = pd.DataFrame({name: v.mean(-1).numpy() for name, v in out.items()}, index=idx).reset_index()
        for name, v in out.items():
            df[name + "_last"] = v[:, -1].numpy()
        path = ROOT / "results" / "explore" / f"write_{'extra_' if args.extra else ''}{model}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        names = list(out)
        head = df.groupby(["layer", "head"])[names].mean()
        gap = head["grid_delta"] - head["grid_rls"]
        rows = []
        for name in names:
            rows.append(dict(variant=name, M1_mean=df[name].mean(), M1_head_median=head[name].median(),
                             M1_last_mean=df[name + "_last"].mean(),
                             gap_closed_median=((head["grid_delta"] - head[name]) / gap).median(),
                             heads_better_than_delta=(head[name] < head["grid_delta"]).mean()))
        if "delta" in df:
            print(f"{model}: расхождение delta с сеткой {float((df.delta - df.grid_delta).abs().max()):.2e}")
        print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
