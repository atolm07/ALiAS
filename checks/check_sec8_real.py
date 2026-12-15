"""Численные проверки раздела 8 PDF (теория этапа 1).

РМНК при затухании в постановках (a) и (b), цены пар во взвешенном МНК (с гребнем и без),
эффективная нагрузка головы, теорема 2′, эффективная размерность ключей игрушки.
Запуск: python checks/check_sec8_real.py  (pytest собирает функции check_* как тесты).
"""
from itertools import combinations

import numpy as np


def compare(name, got, want, atol=1e-10, rtol=1e-10):
    got, want = np.asarray(got, float), np.asarray(want, float)
    err = float(np.max(np.abs(got - want)))
    print(f"  {name:62s} расхождение {err:.1e}")
    assert np.allclose(got, want, atol=atol, rtol=rtol), name


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def decay_inputs(seed=0, n=40, d=8):
    rng = np.random.default_rng(seed)
    return unit(rng.standard_normal((n, d))), rng.standard_normal((n, d)), rng.uniform(.8, 1, n)


def check_rls_decayed_targets():
    """(a) S_t = α_tS_{t−1} + P_t⁻¹k_t(v_t − α_tS_{t−1}ᵀk_t)ᵀ, P_t = P_{t−1} + k_tk_tᵀ, P_0 = λI —
    после каждого шага это (K_{≤t}ᵀK_{≤t} + λI)⁻¹K_{≤t}ᵀD_ρV_{≤t}, ρ_tj = α_{j+1}⋯α_t."""
    K, V, a = decay_inputs()
    n, d, lam = *K.shape, 1e-2
    S, P, worst = np.zeros((d, d)), lam * np.eye(d), 0.0
    for t in range(n):
        P = P + np.outer(K[t], K[t])
        S = a[t] * S + np.outer(np.linalg.solve(P, K[t]), V[t] - a[t] * S.T @ K[t])
        g = np.cumprod(a[:t + 1])
        rho = g[t] / g
        Sb = np.linalg.solve(K[:t + 1].T @ K[:t + 1] + lam * np.eye(d), K[:t + 1].T @ (rho[:, None] * V[:t + 1]))
        worst = max(worst, np.abs(S - Sb).max())
    compare("(a) РМНК = гребневой МНК с целями D_ρV, все шаги", worst, 0.0)


def check_rls_decayed_weights():
    """(b) P_t = α_t²P_{t−1} + k_tk_tᵀ, S_t = S_{t−1} + P_{t−1}⁻¹k_tr_tᵀ/(α_t² + g_t), формула для P_t⁻¹ —
    после каждого шага это взвешенный МНК с весами ρ_tj² и гребнем λγ_t², γ_t = α_1⋯α_t."""
    K, V, a = decay_inputs()
    n, d, lam = *K.shape, 1e-2
    S, Pinv, P, worst, worst_P = np.zeros((d, d)), np.eye(d) / lam, lam * np.eye(d), 0.0, 0.0
    for t in range(n):
        k = K[t]
        g, r = k @ Pinv @ k, V[t] - S.T @ k
        S = S + np.outer(Pinv @ k, r) / (a[t] ** 2 + g)
        Pinv = (Pinv - np.outer(Pinv @ k, Pinv @ k) / (a[t] ** 2 + g)) / a[t] ** 2
        P = a[t] ** 2 * P + np.outer(k, k)
        gam = np.cumprod(a[:t + 1])
        w = (gam[t] / gam) ** 2
        Kt, Vt = K[:t + 1], V[:t + 1]
        Sw = np.linalg.solve(Kt.T @ (w[:, None] * Kt) + lam * gam[t] ** 2 * np.eye(d), Kt.T @ (w[:, None] * Vt))
        worst = max(worst, np.abs(S - Sw).max())
        worst_P = max(worst_P, np.abs(Pinv - np.linalg.inv(P)).max() / np.abs(Pinv).max())
    compare("(b) РМНК с забыванием = взвешенный МНК, гребень λγ², все шаги", worst, 0.0)
    compare("(b) рекурсия для P_t⁻¹ (отн.)", worst_P, 0.0)


def weighted_costs(lam):
    """Цены удаления и добавления пары во взвешенном МНК (с гребнем λ‖S‖²_F при lam > 0)."""
    rng = np.random.default_rng(3 if lam else 0)
    n, d = (25, 6) if lam else (30, 8)
    K, Y = rng.standard_normal((n, d)), rng.standard_normal((n, d))
    w = rng.uniform(.2, 2, n) if lam else rng.uniform(.1, 2, n)

    def J(Kx, Yx, wx):
        P = Kx.T @ (wx[:, None] * Kx) + lam * np.eye(d)
        S = np.linalg.solve(P, Kx.T @ (wx[:, None] * Yx))
        R = Yx - Kx @ S
        return float((wx * (R ** 2).sum(1)).sum() + lam * (S ** 2).sum()), S, P

    J0, S, P = J(K, Y, w)
    Pi = np.linalg.inv(P)
    tag = f"гребень λ = {lam}" if lam else "без гребня"
    for j in (4, 7):
        r, h = Y[j] - S.T @ K[j], w[j] * K[j] @ Pi @ K[j]
        keep = np.arange(n) != j
        compare(f"удаление пары {j}: −ω‖r‖²/(1 − h), {tag}", J(K[keep], Y[keep], w[keep])[0] - J0,
                -w[j] * (r @ r) / (1 - h))
    kn, yn, wn = rng.standard_normal(d), rng.standard_normal(d), 0.7
    rn, g = yn - S.T @ kn, kn @ Pi @ kn
    compare(f"добавление пары: +ω‖r‖²/(1 + ωg), {tag}",
            J(np.vstack([K, kn]), np.vstack([Y, yn]), np.append(w, wn))[0] - J0, wn * (rn @ rn) / (1 + wn * g))


def check_weighted_costs():
    """Раздел 8, взвешенный МНК: ΔL = −ω_j‖r_j‖²/(1 − h_j), h_j = ω_jk_jᵀP_Ω⁻¹k_j; ΔL = +ω‖r‖²/(1 + ωg)."""
    weighted_costs(lam=0.0)


def check_weighted_costs_ridge():
    """Те же цены точны и с регуляризатором λ‖S‖²_F (как в РМНК)."""
    weighted_costs(lam=0.5)


def check_effective_load():
    """Запись суммой с затуханием: E‖S_tᵀk_t − v_t‖² = (n_eff − 1)/d, n_eff = Σρ²;
    при постоянном α = 0,97 n_eff → 1/(1 − α²) ≈ 17. Метод Монте-Карло, допуск — 4 стандартные ошибки."""
    rng = np.random.default_rng(42)
    d, alpha, n, reps = 64, 0.97, 600, 2000
    rho = alpha ** np.arange(n)[::-1]
    errs = np.empty(reps)
    for i in range(reps):
        K, V = unit(rng.standard_normal((n, d))), unit(rng.standard_normal((n, d)))
        S = (K * rho[:, None]).T @ V
        errs[i] = np.sum((S.T @ K[-1] - V[-1]) ** 2)
    n_eff = (rho ** 2).sum()
    se = errs.std(ddof=1) / np.sqrt(reps)
    print(f"  n_eff = {n_eff:.2f}, 1/(1 − α²) = {1 / (1 - alpha ** 2):.2f}; "
          f"ошибка {errs.mean():.4f} ± {se:.4f} против (n_eff − 1)/d = {(n_eff - 1) / d:.4f}")
    compare("n_eff → 1/(1 − α²)", n_eff, 1 / (1 - alpha ** 2), rtol=1e-6)
    assert abs(errs.mean() - (n_eff - 1) / d) < 4 * se


def check_low_rank_capacity():
    """Теорема 2′: ключи ранга r, кэш m. Перебором всех кэшей: E_excl = 0 при n = r + m и > 0 при n = r + m + 1;
    E_incl = 0 при n = max(r, m) и > 0 при n = max(r, m) + 1."""
    rng = np.random.default_rng(0)
    d, r, m = 16, 6, 4
    B = np.linalg.qr(rng.standard_normal((d, r)))[0]

    def excl(K, V):
        best = np.inf
        for C in combinations(range(len(K)), m):
            rest = [i for i in range(len(K)) if i not in C]
            Kr, Vr = K[rest], V[rest]
            best = min(best, np.sum(((np.eye(len(rest)) - Kr @ np.linalg.pinv(Kr)) @ Vr) ** 2))
        return best

    def incl(K, V):
        R = (np.eye(len(K)) - K @ np.linalg.pinv(K)) @ V
        return np.sort(np.sum(R ** 2, 1))[: len(K) - m].sum()  # кэш забирает m худших строк

    vals = {}
    for n in (r + m, r + m + 1):
        K, V = rng.standard_normal((n, r)) @ B.T, rng.standard_normal((n, d))
        vals["excl", n] = excl(K, V)
    for n in (max(r, m), max(r, m) + 1):
        K, V = rng.standard_normal((n, r)) @ B.T, rng.standard_normal((n, d))
        vals["incl", n] = incl(K, V)
    print("  " + ", ".join(f"E_{k}(n={n}) = {v:.1e}" for (k, n), v in vals.items()))
    assert vals["excl", r + m] < 1e-20 and vals["excl", r + m + 1] > 1e-3
    assert vals["incl", max(r, m)] < 1e-20 and vals["incl", max(r, m) + 1] > 1e-3


def check_effective_dimension_toy_keys():
    """d_eff = (Σσ²)²/Σσ⁴: ≈ 8 для анизотропных ключей игрушки (масштабы i^{−0,7}, d = 64), ≈ d для изотропных."""
    rng = np.random.default_rng(0)
    d = 64
    out = {}
    for name, s in (("анизотропные", np.arange(1, d + 1) ** -0.7), ("изотропные", np.ones(d))):
        K = unit(rng.standard_normal((20000, d)) * s)
        ev = np.linalg.eigvalsh(K.T @ K / len(K))
        out[name] = ev.sum() ** 2 / (ev ** 2).sum()
    print("  d_eff: " + ", ".join(f"{k} {v:.2f}" for k, v in out.items()))
    assert 7.5 < out["анизотропные"] < 8.5 and out["изотропные"] > 62


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("check_"):
            print(name)
            fn()
