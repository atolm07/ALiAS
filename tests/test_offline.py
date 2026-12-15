"""Офлайн-ориентиры О1–О3 (exactcache.offline) против перебора всех кэшей на малых n."""
from itertools import combinations

import numpy as np
import torch

from exactcache.offline import window_offline

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAM = 1e-3


def ridge_rss(K, Y, rows):
    S = np.linalg.solve(K[rows].T @ K[rows] + LAM * np.eye(K.shape[1]), K[rows].T @ Y[rows])
    return ((K[rows] @ S - Y[rows]) ** 2).sum()


def test_offline_against_brute_force():
    rng = np.random.default_rng(42)
    B, t, dk, dv = 12, 11, 3, 2
    K = rng.standard_normal((B, t, dk)) * np.array([1, 0.5, 0.2])
    Y = rng.standard_normal((B, t, dv))
    ms = [1, 2, 3]
    got = window_offline(torch.tensor(K, device=DEV, dtype=torch.float32),
                         torch.tensor(Y, device=DEV, dtype=torch.float32), ms, lam=LAM)
    exact = 0
    for i in range(B):
        y2 = (Y[i] ** 2).sum()
        for m in ms:
            opt = min(ridge_rss(K[i], Y[i], [j for j in range(t) if j not in c]) for c in combinations(range(t), m))
            o1, o2, o3 = (got[f"{o}_{m}"][i].item() for o in ("O1", "O2", "O3"))
            assert opt / y2 <= o3 * (1 + 1e-5) + 1e-7          # С-шаги не лучше оптимума
            assert o3 <= o2 * (1 + 1e-9)                       # и не хуже жадного
            assert opt / y2 <= o1 * (1 + 1e-5) + 1e-7          # исключающий оптимум не хуже пересекающегося
            exact += abs(o3 - opt / y2) <= 1e-5 * opt / y2 + 1e-7
    assert exact >= 0.8 * B * len(ms), exact                   # на малых задачах О3 почти всегда точен
