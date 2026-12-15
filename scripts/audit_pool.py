"""Сверка теории, следствие закона доли хвоста для общего пула слотов. Пилот.

Для каждого слоя и текста: гребневой МНК по всем парам окна t = n у каждой головы, нормированные невязки
x_hj = ‖e_hj‖²/Σ_j‖y_hj‖² (М1 считается по головам с равным весом, поэтому это общая валюта).
Кэш на голову: каждая голова убирает свои m наибольших x. Общий пул на слой: H·m наибольших x среди всех голов.
Печатает среднюю по головам ошибку (пересекающийся режим, без поправки на исключение) в обеих постановках.
Запуск: PYTHONPATH=src .venv/bin/python scripts/audit_pool.py gdn-340m [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LAM, M = 1e-3, 32
torch.set_num_threads(16)
for model in sys.argv[1:]:
    d = ROOT / "data" / "dumps" / model
    meta = json.loads((d / "meta.json").read_text())
    res = {s: dict(none=[], head=[], pool=[], share=[]) for s in "Aa"}
    for layer in meta["layers"]:
        k = torch.from_numpy(np.load(d / f"L{layer:02d}.k.npy")).double()            # [T, n, H, d_k]
        v = torch.from_numpy(np.load(d / f"L{layer:02d}.v.npy")).double()
        la = torch.from_numpy(np.load(d / f"L{layer:02d}.log_alpha.npy")).double()   # [T, n, H]
        T, n, H, dk = k.shape
        K, V = k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)                            # [T, H, n, d]
        L = la.permute(0, 2, 1).cumsum(-1)
        P = K.transpose(-1, -2) @ K + LAM * torch.eye(dk, dtype=K.dtype)
        Lc = torch.linalg.cholesky(P)
        for s in "Aa":
            Y = V if s == "A" else V * (L[..., -1:] - L).exp().unsqueeze(-1)
            S = torch.cholesky_solve(K.transpose(-1, -2) @ Y, Lc)
            x = ((Y - K @ S) ** 2).sum(-1) / (Y * Y).sum((-1, -2)).unsqueeze(-1)       # [T, H, n]
            none = x.sum(-1)                                                          # М1 без кэша, [T, H]
            head = none - x.topk(M, -1).values.sum(-1)
            flat = x.reshape(T, H * n)
            top = flat.topk(H * M, -1).indices
            taken = torch.zeros_like(flat).scatter_(1, top, 1).reshape(T, H, n)
            pool = none - (x * taken).sum(-1)
            res[s]["none"].append(none.mean().item()); res[s]["head"].append(head.mean().item())
            res[s]["pool"].append(pool.mean().item())
            res[s]["share"].append(taken.sum(-1).reshape(-1).numpy())                # слотов у головы
    for s in "Aa":
        r = res[s]
        none, head, pool = np.mean(r["none"]), np.mean(r["head"]), np.mean(r["pool"])
        sh = np.concatenate(r["share"])
        print(f"{model} ({s}): М1 без кэша {none:.4f}; кэш {M} на голову {head:.4f} (−{1 - head / none:.1%}); "
              f"общий пул {pool:.4f} (−{1 - pool / none:.1%}); слотов у головы в пуле: медиана {np.median(sh):.0f}, "
              f"доля голов с 0 слотов {np.mean(sh == 0):.0%}, 90-й перц. {np.quantile(sh, .9):.0f}", flush=True)
