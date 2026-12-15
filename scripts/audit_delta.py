"""Сверка теории, проверка У4 на настоящих головах. Пилот на выборке голов, не прогон этапа.

Исключающий кэш на m пар, запись в состояние правилом дельты (β из модели). Сравниваем цены вытеснения:
    I2 — ‖r‖²;  I3 — ‖r‖²/(1 + kᵀP⁻¹k) (цена, выведенная для РМНК, как на этапе 1);
    I4 — точная цена записи для дельты (У4): насколько вырастет ошибка Σ‖Sᵀk_i − y_i‖² по записанным парам,
         (1 − β‖k‖²)²‖r‖² + 2β rᵀMk + β²‖r‖² kᵀGk,  G = Σ k_i k_iᵀ,  M = Σ e_i k_iᵀ,  e_i = Sᵀk_i − y_i;
и для сравнения те же I2, I3 с записью РМНК (там I3 и есть точная цена). Своя реализация, независимая от
exactcache.sim, в fp64 на процессоре: I2 и I3 с дельтой обязаны совпасть с прогонами этапа 1.
Запуск: PYTHONPATH=src .venv/bin/python scripts/audit_delta.py gdn-340m --setting A [--heads loaded|all]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
LAM = 1e-3
TIE = 1e-9
TEXTS = [0, 4, 8, 12, 16, 20, 22, 27]        # 3 книги, 3 модуля кода, 2 телефонные книги (corpus_short.json)


def run(K, V, beta, la, rule, write, m, setting, points):
    """K: [B, n, d_k], V: [B, n, d_v], beta, la: [B, n] (fp64). Возвращает М1 [B, число точек]."""
    B, n, dk = K.shape
    dv = V.shape[-1]
    b = torch.arange(B).unsqueeze(1)
    S = torch.zeros(B, dk, dv, dtype=K.dtype)
    G = torch.zeros(B, dk, dk, dtype=K.dtype)
    Cm = torch.zeros(B, dk, dv, dtype=K.dtype)                       # Σ k_i y_iᵀ по записанным (цели затухают)
    Pinv = torch.eye(dk, dtype=K.dtype).repeat(B, 1, 1) / LAM
    idx = torch.empty(B, 0, dtype=torch.long)                         # пары в кэше, от старых к новым
    rho = torch.empty(B, 0, dtype=K.dtype)
    out = []
    for t in range(n):
        if setting == "a":
            a = la[:, t].exp()
            S *= a.view(B, 1, 1)
            Cm *= a.view(B, 1, 1)
            rho = rho * a.unsqueeze(1)
        idx = torch.cat([idx, torch.full((B, 1), t)], 1)
        rho = torch.cat([rho, torch.ones(B, 1, dtype=K.dtype)], 1)
        if idx.shape[1] > m:
            Kc, bc = K[b, idx], beta[b, idx]
            Yc = V[b, idx] * rho.unsqueeze(-1)
            R = Yc - Kc @ S
            r2 = (R * R).sum(-1)
            if rule == "I2":
                cost = r2
            elif rule == "I3":
                cost = r2 / (1 + ((Kc @ Pinv) * Kc).sum(-1))
            else:                                                     # I4, только для дельты
                GK = Kc @ G
                Mk = GK @ S - Kc @ Cm                                 # строки (M k_j)ᵀ
                kk = (Kc * Kc).sum(-1)
                cost = (1 - bc * kk) ** 2 * r2 + 2 * bc * (R * Mk).sum(-1) + bc ** 2 * r2 * (GK * Kc).sum(-1)
            cmin = cost.min(-1, keepdim=True).values
            i = (cost <= cmin + TIE * cmin.abs()).double().argmax(-1)     # при ничьей — самый старый
            k, y, r, bb = Kc[b[:, 0], i], Yc[b[:, 0], i], R[b[:, 0], i], bc[b[:, 0], i]
            u = (Pinv @ k.unsqueeze(-1)).squeeze(-1)
            g = (u * k).sum(-1)
            if write == "delta":
                S += (bb.unsqueeze(1) * k).unsqueeze(-1) * r.unsqueeze(1)
            else:
                S += (u / (1 + g).unsqueeze(1)).unsqueeze(-1) * r.unsqueeze(1)
            Pinv -= u.unsqueeze(-1) * u.unsqueeze(1) / (1 + g).view(B, 1, 1)
            G += k.unsqueeze(-1) * k.unsqueeze(1)
            Cm += k.unsqueeze(-1) * y.unsqueeze(1)
            keep = torch.ones_like(idx, dtype=torch.bool)
            keep[b[:, 0], i] = False
            idx, rho = idx[keep].view(B, m), rho[keep].view(B, m)
        if t + 1 in points:
            T = t + 1
            Y = V[:, :T]
            if setting == "a":
                L = la[:, :T].cumsum(-1)
                Y = Y * (L[:, -1:] - L).exp().unsqueeze(-1)
            e = ((K[:, :T] @ S - Y) ** 2).sum(-1)
            e[b, idx] = 0
            out.append(e.sum(-1) / (Y * Y).sum((-1, -2)))
    return torch.stack(out, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--setting", default="A")
    ap.add_argument("--heads", default="loaded")
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--max-heads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(16)
    d = ROOT / "data" / "dumps" / args.model
    meta = json.loads((d / "meta.json").read_text())
    n = meta["n"]
    points = [n * i // 8 for i in range(1, 9)]
    diag = pd.read_parquet(ROOT / "data" / "stage1" / f"diag_{args.model}.parquet")
    kap = diag.groupby(["layer", "head"]).kappa.mean()
    pick = kap[kap >= 1] if args.heads == "loaded" else kap
    if len(pick) > args.max_heads:
        pick = pick.sample(args.max_heads, random_state=42)
    texts = [t for t in TEXTS if t < len(meta["texts"])]
    seqs = {key: [] for key in ("k", "v", "beta", "log_alpha")}
    rows_meta = []
    for (layer, head) in pick.index:
        for name in seqs:
            x = np.load(d / f"L{layer:02d}.{name}.npy", mmap_mode="r")[texts, :, head]
            seqs[name].append(torch.from_numpy(np.ascontiguousarray(x)).double())
        rows_meta += [(layer, head, tx, meta["texts"][tx]["kind"]) for tx in texts]
    K, V, beta, la = (torch.cat(seqs[x]) for x in ("k", "v", "beta", "log_alpha"))
    rows = []
    for write, rules in (("delta", ("I2", "I3", "I4")), ("rls", ("I2", "I3"))):
        for rule in rules:
            t0 = time.time()
            M1 = run(K, V, beta, la, rule, write, args.m, args.setting, points)
            print(f"{args.model} {args.setting} {write} {rule}: М1 {M1.mean():.4f}, {time.time() - t0:.0f} с", flush=True)
            for i, (layer, head, tx, kind) in enumerate(rows_meta):
                rows.append(dict(layer=layer, head=head, text=tx, kind=kind, write=write, rule=rule,
                                 **{f"p{j}": float(M1[i, j]) for j in range(len(points))}, M1=float(M1[i].mean())))
    out = ROOT / "results" / "audit" / f"delta_{args.model}_{args.setting}_{args.heads}_m{args.m}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
