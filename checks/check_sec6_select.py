"""Численные проверки раздела 6 PDF: цены удаления и добавления пары, рычаги, удаление блока.

Запуск: python checks/check_sec6_select.py  (pytest собирает функции check_* как тесты).
"""
import numpy as np


def compare(name, got, want, atol=1e-10, rtol=1e-10):
    got, want = np.asarray(got, float), np.asarray(want, float)
    err = float(np.max(np.abs(got - want)))
    print(f"  {name:62s} расхождение {err:.1e}")
    assert np.allclose(got, want, atol=atol, rtol=rtol), name


def rss(K, V):
    S = np.linalg.lstsq(K, V, rcond=None)[0]
    return float(((K @ S - V) ** 2).sum()), S


def setup(seed=0, n=12, d=5):
    rng = np.random.default_rng(seed)
    K, V = rng.standard_normal((n, d)), rng.standard_normal((n, d))
    R0, S = rss(K, V)
    Pinv = np.linalg.inv(K.T @ K)
    H = K @ Pinv @ K.T                                            # матрица шляпы Π_A
    return rng, K, V, R0, S, Pinv, H


def check_delete_one():
    """ΔRSS = −‖r_j‖²/(1 − h_j) при удалении пары j; h_j ∈ [0, 1)."""
    _, K, V, R0, S, _, H = setup()
    for j in (0, 3, 7):
        r, h = V[j] - S.T @ K[j], H[j, j]
        assert 0 <= h < 1
        R1, _ = rss(np.delete(K, j, 0), np.delete(V, j, 0))
        compare(f"удаление пары {j}", R1 - R0, -(r @ r) / (1 - h))


def check_add_one():
    """ΔRSS = +‖r‖²/(1 + g), g = kᵀP_A⁻¹k; после записи невязка новой пары равна r/(1 + g)."""
    rng, K, V, R0, S, Pinv, _ = setup()
    kn, vn = rng.standard_normal(K.shape[1]), rng.standard_normal(V.shape[1])
    rn, gn = vn - S.T @ kn, kn @ Pinv @ kn
    R2, S2 = rss(np.vstack([K, kn]), np.vstack([V, vn]))
    compare("добавление пары", R2 - R0, (rn @ rn) / (1 + gn))
    compare("невязка записанной пары = r/(1 + g)", vn - S2.T @ kn, rn / (1 + gn))


def check_residuals_and_trace():
    """R = (I − Π)V — невязки МНК; tr Π = rank K (сумма рычагов)."""
    _, K, V, _, S, _, H = setup()
    compare("R = (I − Π)V", (np.eye(len(K)) - H) @ V, V - K @ S)
    compare("tr Π = rank K", np.trace(H), np.linalg.matrix_rank(K))


def check_vector_costs():
    """Цены сразу для всех пар: c^del = (R⊙R)1/(1 − diag Π), c^add = (R_B⊙R_B)1/(1 + ((K_BP⁻¹)⊙K_B)1)."""
    rng, K, V, R0, S, Pinv, H = setup()
    R = V - K @ S
    c_del = (R * R).sum(1) / (1 - np.diag(H))
    direct = [R0 - rss(np.delete(K, j, 0), np.delete(V, j, 0))[0] for j in range(len(K))]
    compare("c^del против переподгонки", c_del, direct)
    KB, VB = rng.standard_normal((4, K.shape[1])), rng.standard_normal((4, V.shape[1]))
    RB = VB - KB @ S
    g = ((KB @ Pinv) * KB).sum(1)
    compare("((K_BP⁻¹)⊙K_B)1 = diag(K_BP⁻¹K_Bᵀ)", g, np.diag(KB @ Pinv @ KB.T))
    c_add = (RB * RB).sum(1) / (1 + g)
    direct = [rss(np.vstack([K, KB[i]]), np.vstack([V, VB[i]]))[0] - R0 for i in range(4)]
    compare("c^add против переподгонки", c_add, direct)


def check_delete_block():
    """Удаление блока D: ΔRSS = −tr(R_Dᵀ(I − Π_DD)⁻¹R_D)."""
    rng = np.random.default_rng(1)
    n, d = 20, 6
    K, V = rng.standard_normal((n, d)), rng.standard_normal((n, d))
    R0, S = rss(K, V)
    R, H = V - K @ S, K @ np.linalg.inv(K.T @ K) @ K.T
    D = [2, 5, 11]
    keep = [i for i in range(n) if i not in D]
    R1, _ = rss(K[keep], V[keep])
    compare("удаление блока из 3 пар", R1 - R0,
            -np.trace(R[D].T @ np.linalg.inv(np.eye(len(D)) - H[np.ix_(D, D)]) @ R[D]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("check_"):
            print(name)
            fn()
