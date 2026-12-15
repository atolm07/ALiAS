"""Ёмкость линейной ассоциативной памяти S ∈ R^{d×d}: численная иллюстрация для PDF.

Записываем n пар (k_j, v_j) со случайными единичными векторами и считаем среднюю
относительную ошибку извлечения ‖Sᵀk_j − v_j‖² / ‖v_j‖² тремя способами:
  hebb  — линейное внимание без нормировки: S = Σ k_j v_jᵀ;
  delta — правило дельты, один проход, β = 1: S ← S + k (v − Sᵀk)ᵀ;
  lstsq — лучшая линейная память (МНК): S = argmin Σ ‖Sᵀk_j − v_j‖².

Запуск: python tools/memory_capacity.py tools/data/capacity.csv
"""
import sys

import numpy as np

D = 64
TRIALS = 40
rng = np.random.default_rng(0)


def unit(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def errors(n: int) -> tuple[float, float, float]:
    out = np.zeros(3)
    for _ in range(TRIALS):
        k, v = unit(rng.standard_normal((n, D))), unit(rng.standard_normal((n, D)))
        s_hebb = k.T @ v
        s_delta = np.zeros((D, D))
        for kj, vj in zip(k, v):
            s_delta += np.outer(kj, vj - s_delta.T @ kj)
        s_ls = np.linalg.lstsq(k, v, rcond=None)[0]
        for i, s in enumerate((s_hebb, s_delta, s_ls)):
            out[i] += np.mean(np.sum((k @ s - v) ** 2, axis=1))
    return tuple(out / TRIALS)


rows = ["ratio,hebb,delta,lstsq,hebb_theory,lstsq_theory"]
for n in range(4, 4 * D + 1, 4):
    h, dl, ls = errors(n)
    rows.append(f"{n / D:.4f},{h:.5f},{dl:.5f},{ls:.5f},{(n - 1) / D:.5f},{max(0.0, 1 - D / n):.5f}")
with open(sys.argv[1], "w") as f:
    f.write("\n".join(rows) + "\n")
print("\n".join(rows[:: 8]))
