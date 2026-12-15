"""Проверки учебных тождеств из внутреннего путеводителя по теории, которых нет в других проверках.

Остальные формулы путеводителя проверены в check_sec*.py, check_audit_theory.py и check_directions.py;
путеводитель ссылается на них.
    1. Шерман — Моррисон и Вудбери.
    2. Степени свободы гребневого МНК: tr H = Σ σ²/(σ² + λ); рычаги лежат в [0, 1).
    3. Невязка без пары и рычаг: r_j = e_j/(1 − h_j), h_j = g_j/(1 + g_j), где g_j считается без пары j.
    4. Разложение Холецкого: множитель ведущего блока — ведущий блок множителя.
    5. Шаг дельты — шаг градиента; при β = 1 и единичном ключе после записи Sᵀk = v (проекция Качмажа).
    6. Ёмкость: запись суммой ошибается на (n − 1)/d, лучшая линейная память — на 1 − d/n (моделирование).
    7. Эффективная размерность (Σσ²)²/Σσ⁴ лежит в [1, rank K].
    8. Знаковый тест: 8 из 8 текстов — p = 0,0078; 15 из 16 голов — p < 0,001.
    9. Принцип второго порядка: если отбирать m наибольших по x(1 + η) вместо x, потеря растёт как Var(η).
Запуск: .venv/bin/python checks/check_guide.py (или pytest).
"""
from math import comb

import numpy as np

rng = np.random.default_rng(42)


def unit(n, d):
    K = rng.standard_normal((n, d))
    return K / np.linalg.norm(K, axis=1, keepdims=True)


def check_sherman_morrison_woodbury():
    d, c = 7, 3
    G = rng.standard_normal((d, d))
    A = G @ G.T + np.eye(d)
    u, U = rng.standard_normal(d), rng.standard_normal((d, c))
    Ai = np.linalg.inv(A)
    sm = Ai - np.outer(Ai @ u, u @ Ai) / (1 + u @ Ai @ u)
    assert np.allclose(sm, np.linalg.inv(A + np.outer(u, u)))
    wb = Ai - Ai @ U @ np.linalg.inv(np.eye(c) + U.T @ Ai @ U) @ U.T @ Ai
    assert np.allclose(wb, np.linalg.inv(A + U @ U.T))


def check_ridge_degrees_of_freedom():
    n, d, lam = 30, 8, 0.5
    K = rng.standard_normal((n, d)) * np.linspace(3, 0.1, d)
    H = K @ np.linalg.solve(K.T @ K + lam * np.eye(d), K.T)
    s = np.linalg.svd(K, compute_uv=False)
    assert np.isclose(np.trace(H), (s ** 2 / (s ** 2 + lam)).sum())
    h = np.diag(H)
    assert (h >= 0).all() and (h < 1).all()


def check_leave_one_out_residual():
    n, d, dv, lam = 25, 6, 3, 1e-2
    K, V = unit(n, d), rng.standard_normal((n, dv))
    P = K.T @ K + lam * np.eye(d)
    S = np.linalg.solve(P, K.T @ V)
    E, h = V - K @ S, np.einsum("id,de,ie->i", K, np.linalg.inv(P), K)
    for j in (0, 7, 19):
        keep = np.arange(n) != j
        Pj = K[keep].T @ K[keep] + lam * np.eye(d)
        Sj = np.linalg.solve(Pj, K[keep].T @ V[keep])
        r, g = V[j] - Sj.T @ K[j], K[j] @ np.linalg.solve(Pj, K[j])
        assert np.allclose(r, E[j] / (1 - h[j]))
        assert np.isclose(h[j], g / (1 + g))


def check_cholesky_leading_blocks():
    C = 9
    G = rng.standard_normal((C, C))
    M = G @ G.T + np.eye(C)
    L = np.linalg.cholesky(M)
    for t in (1, 4, 8):
        assert np.allclose(np.linalg.cholesky(M[:t, :t]), L[:t, :t])


def check_delta_step_is_gradient_and_projection():
    d, dv = 6, 4
    S, k, v = rng.standard_normal((d, dv)), unit(1, d)[0], rng.standard_normal(dv)
    loss = lambda S: 0.5 * ((S.T @ k - v) ** 2).sum()
    grad = np.outer(k, S.T @ k - v)
    E = rng.standard_normal((d, dv)) * 1e-6
    assert np.isclose(loss(S + E) - loss(S), (grad * E).sum(), rtol=1e-4)
    beta = 0.3
    assert np.allclose(S + beta * np.outer(k, v - S.T @ k), S - beta * grad)
    S1 = S + np.outer(k, v - S.T @ k)                      # β = 1, ‖k‖ = 1
    assert np.allclose(S1.T @ k, v)


def check_capacity_curves():
    d, reps = 32, 200
    for n in (16, 64, 128):
        sum_err, ls_err = [], []
        for _ in range(reps):
            K, V = unit(n, d), unit(n, d)
            sum_err.append(((K @ (K.T @ V) - V) ** 2).sum(1).mean())
            S = np.linalg.lstsq(K, V, rcond=None)[0]
            ls_err.append(((K @ S - V) ** 2).sum(1).mean())
        assert abs(np.mean(sum_err) - (n - 1) / d) < 0.05 * (n - 1) / d
        assert abs(np.mean(ls_err) - max(0.0, 1 - d / n)) < 0.02


def check_effective_dimension_bounds():
    for spec in (np.ones(10), np.exp(-np.arange(10)), np.r_[np.ones(3), np.zeros(7)]):
        K = rng.standard_normal((50, 10)) * spec
        s2 = np.linalg.svd(K, compute_uv=False) ** 2
        deff = s2.sum() ** 2 / (s2 ** 2).sum()
        assert 1 - 1e-12 <= deff <= np.linalg.matrix_rank(K) + 1e-9


def check_sign_test():
    p = lambda k, n: min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)
    assert np.isclose(p(8, 8), 0.0078125) and p(15, 16) < 0.001 and np.isclose(p(5, 8), 0.7265625)


def check_second_order_selection_loss():
    n, m, reps = 2000, 32, 4000
    x = rng.exponential(size=(reps, n))
    best = np.sort(x, 1)[:, -m:].sum(1)

    def loss(sigma):
        s = x * (1 + sigma * rng.standard_normal((reps, n)))
        idx = np.argpartition(-s, m, axis=1)[:, :m]
        return (best - np.take_along_axis(x, idx, 1).sum(1)).mean()

    ratio = loss(0.04) / loss(0.02)
    assert 3.0 < ratio < 5.0, ratio                        # второй порядок: удвоение разброса — потеря ×4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("check_"):
            fn()
            print("ok", name)
