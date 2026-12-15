"""Численные проверки формул сверки теории, до того как они попадут в документ.

    У1. Выигрыш исключающего кэша над пересекающимся при одном и том же наборе C:
        J_incl(C) − J_excl(C) = tr(E_Cᵀ H_CC (I − H_CC)⁻¹ E_C) ≥ 0 и его границы через собственные числа H_CC.
    У2. Запас любого кэша: J_all − top_m/(1 − Λ_m) ≤ E_excl(m) ≤ E_incl(m) = J_all − top_m (перебор всех кэшей).
    У3. Один шаг онлайн-РМНК: И2 проигрывает И3 не больше доли g/(1 + g) цены шага.
    У4. Точная цена вытеснения для любого линейного правила записи S' = S + a rᵀ; для РМНК она равна
        ‖r‖²/(1 + g) (это И3), для дельты — новая цена с помехами и смещением; для кластера одинаковых
        ключей — N(‖s' − ȳ‖² − ‖s − ȳ‖²) плюс собственная ошибка пары.
Здесь J — гребневая цель Σ‖Sᵀk_i − y_i‖² + λ‖S‖²_F, e_i — невязки подгонки по всем парам, H = K P⁻¹ Kᵀ,
P = KᵀK + λI. Запуск: python checks/check_audit_theory.py (pytest собирает функции check_*).
"""
from itertools import combinations

import numpy as np

LAM = 1e-3


def compare(name, got, want, atol=1e-9, rtol=1e-9):
    got, want = np.asarray(got, float), np.asarray(want, float)
    err = float(np.max(np.abs(got - want)))
    print(f"  {name:66s} расхождение {err:.1e}")
    assert np.allclose(got, want, atol=atol, rtol=rtol), name


def ridge(K, Y, lam=LAM):
    """Решение и значение гребневой цели J = Σ‖Sᵀk − y‖² + λ‖S‖²."""
    S = np.linalg.solve(K.T @ K + lam * np.eye(K.shape[1]), K.T @ Y)
    return S, float(((K @ S - Y) ** 2).sum() + lam * (S ** 2).sum())


def problem(seed, n=14, d=4, dv=3, anis=0.0):
    rng = np.random.default_rng(seed)
    K = rng.standard_normal((n, d)) * np.arange(1, d + 1) ** -anis
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    Y = rng.standard_normal((n, dv)) * rng.uniform(0.3, 2, (n, 1))
    S, J = ridge(K, Y)
    H = K @ np.linalg.solve(K.T @ K + LAM * np.eye(d), K.T)
    return rng, K, Y, S, J, H, Y - K @ S


def excl_gain(H, E, C):
    """tr(E_Cᵀ H_CC (I − H_CC)⁻¹ E_C)."""
    HC = H[np.ix_(C, C)]
    return float(np.trace(E[C].T @ HC @ np.linalg.solve(np.eye(len(C)) - HC, E[C])))


def check_exclusivity_gain_identity():
    """У1: J_incl(C) − J_excl(C) = tr(E_Cᵀ H_CC (I − H_CC)⁻¹ E_C), и оно между λ_min/(1−λ_min)‖E_C‖² и λ_max/(1−λ_max)‖E_C‖²."""
    for seed in range(5):
        rng, K, Y, S, J, H, E = problem(seed, anis=seed / 2)
        for m in (1, 3, 5):
            C = sorted(rng.choice(len(K), m, replace=False))
            rest = [i for i in range(len(K)) if i not in C]
            J_incl = J - float((E[C] ** 2).sum())                    # состояние по всем парам, кэш читается точно
            J_excl = ridge(K[rest], Y[rest])[1]                       # состояние только по парам вне кэша
            gain = excl_gain(H, E, C)
            compare(f"сид {seed}, m = {m}: J_incl − J_excl", J_incl - J_excl, gain)
            lam = np.linalg.eigvalsh(H[np.ix_(C, C)])
            e2 = float((E[C] ** 2).sum())
            assert lam[0] / (1 - lam[0]) * e2 - 1e-12 <= gain <= lam[-1] / (1 - lam[-1]) * e2 + 1e-12


def check_cache_headroom_bounds():
    """У2: перебор всех C: E_incl(m) = J − top_m‖e‖²; J − top_m/(1 − Λ_m) ≤ E_excl(m) ≤ E_incl(m), Λ_m ≤ сумма m наибольших h."""
    for seed in range(4):
        _, K, Y, S, J, H, E = problem(seed, n=11, d=3, anis=seed / 2)
        e2, h = (E ** 2).sum(1), np.diag(H)
        for m in (1, 2, 3):
            subsets = list(combinations(range(len(K)), m))
            E_excl = min(ridge(np.delete(K, C, 0), np.delete(Y, C, 0))[1] for C in subsets)
            E_incl = min(J - e2[list(C)].sum() for C in subsets)
            top = np.sort(e2)[::-1][:m].sum()
            Lam = max(np.linalg.eigvalsh(H[np.ix_(C, C)])[-1] for C in subsets)
            compare(f"сид {seed}, m = {m}: E_incl = J − top_m", E_incl, J - top)
            assert J - top / (1 - Lam) - 1e-12 <= E_excl <= E_incl + 1e-12
            assert Lam <= np.sort(h)[::-1][:m].sum() + 1e-12
            print(f"    m = {m}: доля хвоста τ = {top / J:.3f}, Λ_m = {Lam:.3f}, "
                  f"выигрыш исключающего над пересекающимся {(E_incl - E_excl) / top:.3f} ≤ {Lam / (1 - Lam):.3f}")


def check_one_step_leverage_regret():
    """У3: c = ‖r‖²/(1+g); a = argmin ‖r‖² (И2), b = argmin c (И3): c_a − c_b ≤ c_a·g_b/(1 + g_b)."""
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(20000):
        r2 = rng.exponential(1, 9) * rng.uniform(0.5, 2)
        g = rng.exponential(rng.choice([0.01, 0.3, 3]), 9)
        c = r2 / (1 + g)
        a, b = r2.argmin(), c.argmin()
        assert c[a] - c[b] <= c[a] * g[b] / (1 + g[b]) + 1e-12
        worst = max(worst, (c[a] - c[b]) / c[a] / (g[b] / (1 + g[b]) + 1e-300))
    print(f"  худшее отношение потери к границе g_b/(1 + g_b): {worst:.3f} (должно быть ≤ 1)")


def write_cost(S, Kw, Yw, k, y, a, lam=0.0):
    """Цена записи пары (k, y) правилом S' = S + a rᵀ по формуле У4 (+ поправка гребня, если lam > 0)."""
    r = y - S.T @ k
    G, M = Kw.T @ Kw, (Kw @ S - Yw).T @ Kw                           # Σ k kᵀ и Σ e kᵀ по записанным
    cost = (1 - k @ a) ** 2 * (r @ r) + 2 * r @ M @ a + (r @ r) * (a @ G @ a)
    return cost + lam * (2 * a @ S @ r + (a @ a) * (r @ r))


def total(S, Kw, Yw, lam=0.0):
    return float(((Kw @ S - Yw) ** 2).sum() + lam * (S ** 2).sum())


def check_write_consistent_cost():
    """У4: формула цены против прямого пересчёта ошибки; для РМНК (состояние — гребневой МНК) она равна ‖r‖²/(1+g)."""
    rng = np.random.default_rng(2)
    n, d, dv = 30, 6, 4
    for trial in range(5):
        Kw = rng.standard_normal((n, d)) * np.arange(1, d + 1) ** -0.8
        Kw /= np.linalg.norm(Kw, axis=1, keepdims=True)
        Yw = rng.standard_normal((n, dv))
        k = rng.standard_normal(d)
        k /= np.linalg.norm(k)
        y = rng.standard_normal(dv)
        S = rng.standard_normal((d, dv))                              # произвольное состояние (как у дельты)
        beta = rng.uniform(0.05, 1)
        r = y - S.T @ k
        S2 = S + beta * np.outer(k, r)
        direct = total(S2, np.vstack([Kw, k]), np.vstack([Yw, y])) - total(S, Kw, Yw)
        compare(f"дельта, опыт {trial}: формула = прямой пересчёт", write_cost(S, Kw, Yw, k, y, beta * k), direct)
        # РМНК: S — гребневой МНК по записанным, a = P⁻¹k/(1 + g)
        P = Kw.T @ Kw + LAM * np.eye(d)
        S = np.linalg.solve(P, Kw.T @ Yw)
        g = k @ np.linalg.solve(P, k)
        r = y - S.T @ k
        a = np.linalg.solve(P, k) / (1 + g)
        direct = total(S + np.outer(a, r), np.vstack([Kw, k]), np.vstack([Yw, y]), LAM) - total(S, Kw, Yw, LAM)
        compare(f"РМНК, опыт {trial}: формула = ‖r‖²/(1 + g)", write_cost(S, Kw, Yw, k, y, a, LAM), (r @ r) / (1 + g))
        compare(f"РМНК, опыт {trial}: прямой пересчёт = ‖r‖²/(1 + g)", direct, (r @ r) / (1 + g))


def check_cluster_form():
    """У4 для кластера одинаковых ключей: цена дельты = ‖y − s'‖² + N(‖s' − ȳ‖² − ‖s − ȳ‖²), s = Sᵀu."""
    rng = np.random.default_rng(3)
    d, dv, N = 5, 3, 17
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    Kw, Yw = np.tile(u, (N, 1)), rng.standard_normal((N, dv)) + 2
    S, y, beta = rng.standard_normal((d, dv)), rng.standard_normal(dv), 0.6
    s = S.T @ u
    s2 = s + beta * (y - s)
    ybar = Yw.mean(0)
    want = ((y - s2) ** 2).sum() + N * (((s2 - ybar) ** 2).sum() - ((s - ybar) ** 2).sum())
    compare("кластер: цена дельты через сдвиг к среднему", write_cost(S, Kw, Yw, u, y, beta * u), want)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("check_"):
            print(name)
            f()
