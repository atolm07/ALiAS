"""Численные проверки формул раздела 12 PDF (план, этап 2): чтение кэша через «виртуальную консолидацию».

Запуск: python checks/check_sec12_plan.py  (pytest собирает функции check_* как тесты).
"""
import numpy as np


def compare(name, got, want, atol=1e-10, rtol=1e-10):
    got, want = np.asarray(got, float), np.asarray(want, float)
    err = float(np.max(np.abs(got - want)))
    print(f"  {name:62s} расхождение {err:.1e}")
    assert np.allclose(got, want, atol=atol, rtol=rtol), name


def check_virtual_consolidation():
    """z = Sᵀq + (Y_C − K_CS)ᵀ(K_CK_Cᵀ + εI)⁻¹K_Cq. При ε → 0 это чтение из S' = S + ΔS, где
    ΔS = K_Cᵀ(K_CK_Cᵀ)⁻¹(Y_C − K_CS) — поправка наименьшей нормы с S'ᵀk_j = y_j для j ∈ C."""
    rng = np.random.default_rng(0)
    m, d = 5, 8
    KC = rng.standard_normal((m, d))
    KC /= np.linalg.norm(KC, axis=1, keepdims=True)
    YC, S = rng.standard_normal((m, d)), rng.standard_normal((d, d))
    dS = KC.T @ np.linalg.solve(KC @ KC.T, YC - KC @ S)
    compare("чтение ключей кэша точное: K_C(S + ΔS) = Y_C", KC @ (S + dS), YC)
    compare("ΔS = K_C⁺(Y_C − K_CS) — наименьшая норма", dS, np.linalg.pinv(KC) @ (YC - KC @ S))
    q = rng.standard_normal(d)
    z = lambda q, eps: S.T @ q + (YC - KC @ S).T @ np.linalg.solve(KC @ KC.T + eps * np.eye(m), KC @ q)
    compare("z(q) при ε = 0 — чтение из S + ΔS", z(q, 0.0), (S + dS).T @ q)
    compare("z(k_j) при ε = 1e-9 ≈ y_j", np.array([z(k, 1e-9) for k in KC]), YC, atol=1e-6)


def check_stage4a_equal_memory_and_weighted_cost():
    """Этап 4а. (1) Равная память: GDN с d_k' = d_k + m(d_k + d_v + 1)/d_v занимает столько же, сколько
    состояние d_k × d_v плюс m слотов (k, v, β), и d_k' ≥ d_k + m; размеры сетки 56 и 80 не превышают
    память слоя с кэшем. (2) Цена И2 во взвешенном МНК: после замены K → Ω^{1/2}K, Y → Ω^{1/2}Y невязка
    пары j равна √ω_j·r_j, поэтому её квадрат — ω_j‖r_j‖² (у слоя ω = β)."""
    dk, dv = 32, 64
    for m, dk_grid in ((16, 56), (32, 80)):
        dk_eq = dk + m * (dk + dv + 1) / dv
        compare(f"память: d_k'·d_v = d_k·d_v + m(d_k + d_v + 1), m = {m}", dk_eq * dv, dk * dv + m * (dk + dv + 1))
        assert dk_eq >= dk + m and dk_grid <= dk_eq and dk_grid * dv <= dk * dv + m * (dk + dv + 1)
    rng = np.random.default_rng(0)
    n, d = 12, 4
    K, Y, S = rng.standard_normal((n, d)), rng.standard_normal((n, d)), rng.standard_normal((d, d))
    w = rng.uniform(0.05, 1.0, n)
    Rw = np.sqrt(w)[:, None] * Y - (np.sqrt(w)[:, None] * K) @ S
    compare("‖строка невязки взвешенных данных‖² = ω_j‖y_j − Sᵀk_j‖²", (Rw ** 2).sum(1), w * ((Y - K @ S) ** 2).sum(1))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("check_"):
            print(name)
            fn()
