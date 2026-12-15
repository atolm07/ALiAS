"""Численные проверки разделов 2 и 4 PDF: линейное внимание и Gated DeltaNet в матричной форме, РМНК.

Каждая проверка сравнивает матричную формулу документа с пошаговой рекурсией.
Запуск: python checks/check_sec2_4_matrix.py  (pytest собирает функции check_* как тесты).
"""
import numpy as np


def compare(name, got, want, atol=1e-10, rtol=1e-10):
    got, want = np.asarray(got, float), np.asarray(want, float)
    err = float(np.max(np.abs(got - want)))
    print(f"  {name:62s} расхождение {err:.1e}")
    assert np.allclose(got, want, atol=atol, rtol=rtol), name


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def check_linear_attention_parallel():
    """Раздел 2: Z = (QKᵀ ⊙ M)V и S_n = KᵀV — то же, что рекурсия S_t = S_{t−1} + k_t v_tᵀ, z_t = S_tᵀq_t."""
    rng = np.random.default_rng(0)
    n, d = 12, 5
    Q, K, V = (rng.standard_normal((n, d)) for _ in range(3))
    S, Z = np.zeros((d, d)), []
    for t in range(n):
        S = S + np.outer(K[t], V[t])
        Z.append(S.T @ Q[t])
    M = np.tril(np.ones((n, n)))
    compare("Z = (QKᵀ ⊙ M)V", (Q @ K.T * M) @ V, np.array(Z))
    compare("S_n = KᵀV", K.T @ V, S)


def gated_delta_recurrent(Q, K, V, b, a, S0):
    """S_t = α_t(I − β_t k_t k_tᵀ)S_{t−1} + β_t k_t v_tᵀ,  z_tᵀ = q_tᵀ S_t."""
    d = K.shape[1]
    S, Z = S0.copy(), []
    for t in range(len(K)):
        S = a[t] * (np.eye(d) - b[t] * np.outer(K[t], K[t])) @ S + b[t] * np.outer(K[t], V[t])
        Z.append(Q[t] @ S)
    return np.array(Z), S


def gated_delta_block(Q, K, V, b, a, S0, delta=True):
    """Блочная форма раздела 4: T, U, Z, S_n.
    delta=False — без поправки дельты: нет KKᵀ ⊙ Γ ⊙ M⁻ внутри T и слагаемого −D_γKS_0 внутри U."""
    n = len(K)
    g = np.cumprod(a)
    G = g[:, None] / g[None, :]                                   # Γ_tj = γ_t/γ_j
    M, Mm = np.tril(np.ones((n, n))), np.tril(np.ones((n, n)), -1)
    B = np.diag(b)
    C = K @ K.T * G * Mm if delta else np.zeros((n, n))
    T = np.linalg.solve(np.eye(n) + B @ C, B)
    U = T @ (V - np.diag(g) @ K @ S0) if delta else T @ V
    Z = np.diag(g) @ Q @ S0 + (Q @ K.T * G * M) @ U
    Sn = g[-1] * S0 + K.T @ np.diag(g[-1] / g) @ U
    return Z, Sn, T, U


def check_gated_delta_block():
    """Раздел 4: блочная форма Gated DeltaNet совпадает с пошаговой рекурсией (с начальным состоянием)."""
    rng = np.random.default_rng(0)
    n, d = 12, 5
    K = unit(rng.standard_normal((n, d)))
    V, Q, S0 = rng.standard_normal((n, d)), rng.standard_normal((n, d)), rng.standard_normal((d, d))
    b, a = rng.uniform(.2, 1, n), rng.uniform(.7, 1, n)
    Zr, Sr = gated_delta_recurrent(Q, K, V, b, a, S0)
    Z, Sn, T, _ = gated_delta_block(Q, K, V, b, a, S0)
    compare("Z = D_γQS_0 + (QKᵀ ⊙ Γ ⊙ M)U", Z, Zr)
    compare("S_n = γ_nS_0 + Kᵀdiag(γ_n/γ_j)U", Sn, Sr)
    # другая запись того же шага: S_t = α_tS_{t−1} + β_tk_t(v_t − α_tS_{t−1}ᵀk_t)ᵀ
    S = S0.copy()
    for t in range(n):
        S = a[t] * S + b[t] * np.outer(K[t], V[t] - a[t] * S.T @ K[t])
    compare("S_t = α_tS_{t−1} + β_tk_t(v_t − α_tS_{t−1}ᵀk_t)ᵀ", S, Sr)


def check_block_reduces_to_linear_attention():
    """Раздел 4: поправка дельты сидит в двух местах — KKᵀ ⊙ Γ ⊙ M⁻ внутри T и −D_γKS_0 внутри U.
    Без неё T = B, U = BV, и блочная форма даёт сумму с затуханием S_t = α_tS_{t−1} + β_tk_tv_tᵀ;
    при B = I, α ≡ 1 — блочную форму линейного внимания Z = QS_0 + (QKᵀ ⊙ M)V, S_n = S_0 + KᵀV.
    В PDF v3 было «при β ≡ 0 и α ≡ 1 получаем U = V» — неверно: при B = 0 выходит T = 0, U = 0,
    то есть запись в память выключена. Исправлено в v3.1."""
    rng = np.random.default_rng(0)
    n, d = 12, 5
    Q, K, V = (rng.standard_normal((n, d)) for _ in range(3))
    S0 = rng.standard_normal((d, d))
    b, a = rng.uniform(.2, 1, n), rng.uniform(.7, 1, n)
    Z, Sn, T, U = gated_delta_block(Q, K, V, b, a, S0, delta=False)
    S, Zr = S0.copy(), []
    for t in range(n):                                          # сумма с затуханием, без поправки дельты
        S = a[t] * S + b[t] * np.outer(K[t], V[t])
        Zr.append(S.T @ Q[t])
    compare("без поправки дельты: T = B", T, np.diag(b))
    compare("без поправки дельты: U = BV", U, b[:, None] * V)
    compare("Z = сумма с затуханием", Z, np.array(Zr))
    compare("S_n = сумма с затуханием", Sn, S)
    one, M = np.ones(n), np.tril(np.ones((n, n)))
    Z1, Sn1, _, _ = gated_delta_block(Q, K, V, one, one, S0, delta=False)
    compare("B = I, α ≡ 1: Z = QS_0 + (QKᵀ ⊙ M)V", Z1, Q @ S0 + (Q @ K.T * M) @ V)
    compare("B = I, α ≡ 1: S_n = S_0 + KᵀV", Sn1, S0 + K.T @ V)
    _, _, T0, U0 = gated_delta_block(Q, K, V, np.zeros(n), one, S0)
    compare("а при β ≡ 0: T = 0 и U = 0 (запись выключена)", np.c_[T0, U0], np.zeros((n, n + d)))


def check_rls_equals_batch_ridge():
    """Раздел 4: РМНК с Шерманом–Моррисоном даёт после каждого шага (K_{≤t}ᵀK_{≤t} + λI)⁻¹K_{≤t}ᵀV_{≤t};
    шаг можно записать как S_{t−1} + P_{t−1}⁻¹k r/(1 + g) и как S_{t−1} + P_t⁻¹k r."""
    rng = np.random.default_rng(0)
    n, d, lam = 12, 5, 1e-3
    K = unit(rng.standard_normal((n, d)))
    V = rng.standard_normal((n, d))
    Pi, S, worst, worst_form = np.eye(d) / lam, np.zeros((d, d)), 0.0, 0.0
    for t in range(n):
        k = K[t]
        g, r = k @ Pi @ k, V[t] - S.T @ k
        Pi_new = Pi - np.outer(Pi @ k, Pi @ k) / (1 + g)
        S_new = S + np.outer(Pi @ k, r) / (1 + g)
        worst_form = max(worst_form, np.abs(S_new - (S + np.outer(Pi_new @ k, r))).max())
        S, Pi = S_new, Pi_new
        Sb = np.linalg.solve(K[:t + 1].T @ K[:t + 1] + lam * np.eye(d), K[:t + 1].T @ V[:t + 1])
        worst = max(worst, np.abs(S - Sb).max() / max(1.0, np.abs(Sb).max()))
    compare("РМНК = гребневой МНК после каждого шага (отн.)", worst, 0.0, atol=1e-8)
    compare("P_{t−1}⁻¹k/(1 + g) = P_t⁻¹k", worst_form, 0.0, atol=1e-8)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("check_"):
            print(name)
            fn()
