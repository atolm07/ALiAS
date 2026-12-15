"""Численные проверки формул о предобусловленной записи (путеводитель, часть VII, Д12–Д19; Д20 — этап ЯМ), до того как они попадут в
документ. Разведка 9 декабря 2026, скрипт на выгрузках — scripts/explore_precond.py.

    Д12. Запись u = P⁻¹k/(kᵀP⁻¹k) — наименьшие помехи uᵀPu на прошлых ключах при условии kᵀu = 1; поправка на текущем
         ключе как у дельты; РМНК — это точная предобусловленная запись с силой β_t = g_t/(1 + g_t).
    Д13. Линейное преобразование ключей: МНК к нему инвариантен; для дельты ключи Ak с чтением по Aq равносильны
         предобусловливателю M = AᵀA (и с затуханием).
    Д14. Дельта и анизотропия: стирание вдоль общей составляющей (1 − β(kᵀμ)²); среднее LMS E[S_t − S*] = (I − βΣ)^t(S_0 − S*);
         помехи дельты и точной записи отличаются не больше чем в (κ + 1)²/(4κ) раз (неравенство Канторовича).
    Д15. «Диагональ + ранг 1 по среднему ключу»: Σw kkᵀ = C_w + s₁s₁ᵀ/W, диагональ приближения точная, формула
         Шермана–Моррисона; затухающие суммы.
    Д16. «Диагональ + ранг r»: формула Вудбери; для закреплённого U матрица B = Uᵀ(Σkkᵀ)U — накопленная сумма r×r.
    Д17. Блочная форма записи с разными ключами чтения (k) и записи (u), с затуханием, против пошаговой.
    Д18. Шаг от нагрузки s = βg/(1 + βg): взвешенный РМНК, рычаг новой пары, нормированная форма для любого M,
         повтор одного ключа — правило среднего.
    Д19. Точный взвешенный РМНК одним разложением Холецкого матрицы Грама: ключи записи и шаг 1 − λ/L_tt².
    Д20. Забывание в оценке нагрузки: РМНК с забыванием P_t = γP_{t−1} + βkkᵀ, шаг той же формы; дешёвые правила с
         суммами Σγ^{t−i}(·) против явного построения; на повторе ключа шаг не уходит в ноль.
Запуск: python checks/check_precond.py (pytest собирает функции check_*).
"""
import numpy as np

LAM = 1e-2


def compare(name, got, want, atol=1e-9, rtol=1e-9):
    got, want = np.asarray(got, float), np.asarray(want, float)
    err = float(np.max(np.abs(got - want)))
    print(f"  {name:70s} расхождение {err:.1e}")
    assert np.allclose(got, want, atol=atol, rtol=rtol), name


def unit_rows(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def aniso_keys(rng, n, d, common=0.8):
    """Анизотропные единичные ключи с общей составляющей, как у настоящих голов."""
    mu = unit_rows(rng.standard_normal(d))
    return unit_rows(rng.standard_normal((n, d)) * np.arange(1, d + 1) ** -1.0 + common * mu), mu


def check_d12_min_interference():
    """u* = P⁻¹k/(kᵀP⁻¹k): kᵀu* = 1, u*ᵀPu* = 1/(kᵀP⁻¹k) ≤ uᵀPu для любого допустимого u; поправка на k — β r."""
    rng = np.random.default_rng(0)
    for seed in range(5):
        r_ = np.random.default_rng(seed)
        K, _ = aniso_keys(r_, 12, 6)
        P = LAM * np.eye(6) + K[:-1].T @ K[:-1]                    # ковариация прошлых ключей
        k = K[-1]
        pk = np.linalg.solve(P, k)
        u = pk / (k @ pk)
        compare(f"сид {seed}: kᵀu* = 1", k @ u, 1.0)
        compare(f"сид {seed}: u*ᵀPu* = 1/(kᵀP⁻¹k)", u @ P @ u, 1 / (k @ pk))
        compare(f"сид {seed}: uᵀPu = Σ(k_iᵀu)² + λ‖u‖²", u @ P @ u, ((K[:-1] @ u) ** 2).sum() + LAM * u @ u)
        for _ in range(200):                                       # любой другой допустимый u не лучше
            delta = rng.standard_normal(6)
            delta -= (k @ delta) / (k @ k) * k
            w = u + delta
            assert w @ P @ w >= u @ P @ u - 1e-12
        S = r_.standard_normal((6, 3))
        v = r_.standard_normal(3)
        beta = 0.4
        r = v - S.T @ k
        S2 = S + beta * np.outer(u, r)
        compare(f"сид {seed}: после записи S'ᵀk = Sᵀk + βr", S2.T @ k, S.T @ k + beta * r)
        compare(f"сид {seed}: сдвиг чтения на прошлом ключе = β(k_iᵀu)r", S2.T @ K[0] - S.T @ K[0],
                beta * (K[0] @ u) * r)


def check_d12_rls_is_precond():
    """РМНК: S_t = S_{t−1} + P_{t−1}⁻¹k rᵀ/(1 + g) совпадает с точной записью u = P⁻¹k/g при β_t = g_t/(1 + g_t)."""
    rng = np.random.default_rng(1)
    K, _ = aniso_keys(rng, 40, 8)
    V = rng.standard_normal((40, 4))
    S_rls, S_pre = np.zeros((8, 4)), np.zeros((8, 4))
    Pinv = np.eye(8) / LAM
    for k, v in zip(K, V):
        g = k @ Pinv @ k
        S_rls = S_rls + np.outer(Pinv @ k, v - S_rls.T @ k) / (1 + g)
        u = Pinv @ k / g
        S_pre = S_pre + (g / (1 + g)) * np.outer(u, v - S_pre.T @ k)
        Pinv = Pinv - np.outer(Pinv @ k, Pinv @ k) / (1 + g)
    compare("РМНК = точная запись с β = g/(1+g)", S_pre, S_rls)
    S_ridge = np.linalg.solve(LAM * np.eye(8) + K.T @ K, K.T @ V)
    compare("и это гребневое решение по всем парам", S_rls, S_ridge, atol=1e-8)


def check_d13_linear_transform():
    """МНК: ключи K Aᵀ, запросы A q — то же чтение. Дельта с затуханием: ключи A k, чтение по A q ≡ запись S += β M k rᵀ, M = AᵀA."""
    rng = np.random.default_rng(2)
    n, d, dv = 30, 8, 4
    K, _ = aniso_keys(rng, n, d)
    V = rng.standard_normal((n, dv))
    Qr = rng.standard_normal((10, d))
    A = np.eye(d) + 0.3 * rng.standard_normal((d, d))
    S = np.linalg.lstsq(K, V, rcond=None)[0]
    S2 = np.linalg.lstsq(K @ A.T, V, rcond=None)[0]
    compare("МНК: чтение по запросам не меняется", (Qr @ A.T) @ S2, Qr @ S, atol=1e-10)
    M = A.T @ A
    beta, alpha = rng.uniform(0.05, 0.3, n), rng.uniform(0.9, 1.0, n)
    Sp, So = np.zeros((d, dv)), np.zeros((d, dv))
    for t in range(n):
        kp = A @ K[t]
        Sp = alpha[t] * Sp
        Sp = Sp + beta[t] * np.outer(kp, V[t] - Sp.T @ kp)
        So = alpha[t] * So
        So = So + beta[t] * M @ np.outer(K[t], V[t] - So.T @ K[t])
    compare("дельта: ключи Ak, чтение по Aq ≡ предобусловливатель AᵀA", (Qr @ A.T) @ Sp, Qr @ So, atol=1e-10)


def check_d14_delta_anisotropy():
    """Стирание вдоль общей составляющей, среднее LMS и граница Канторовича для помех."""
    rng = np.random.default_rng(3)
    d = 6
    mu = unit_rows(rng.standard_normal(d))
    w = rng.standard_normal(4)
    k = unit_rows(rng.standard_normal(d) + mu)
    beta = 0.5
    S = np.outer(mu, w)
    compare("μᵀ(I − βkkᵀ)μwᵀ = (1 − β(kᵀμ)²)wᵀ", mu @ (np.eye(d) - beta * np.outer(k, k)) @ S,
            (1 - beta * (k @ mu) ** 2) * w)
    # среднее LMS: ключи н.о.р. с ковариацией Σ, цели без шума v = S*ᵀk
    d2, t_max, reps = 4, 8, 400_000
    Lc = np.diag([1.0, 0.5, 0.2, 0.05]) ** 0.5
    Sig = Lc @ Lc.T
    Sstar = rng.standard_normal((d2, 2))
    Kr = rng.standard_normal((reps, t_max, d2)) @ Lc.T
    E = np.repeat(-Sstar[None], reps, 0)                           # S_0 − S* при S_0 = 0
    for t in range(t_max):
        kk = Kr[:, t]
        E = E - beta * kk[:, :, None] * (kk[:, None, :] @ E)
    want = np.linalg.matrix_power(np.eye(d2) - beta * Sig, t_max) @ (-Sstar)
    se = E.std(0) / np.sqrt(reps)
    err = np.abs(E.mean(0) - want).max()
    print(f"  среднее LMS: E[S_t − S*] = (I − βΣ)^t(S_0 − S*), отклонение {err:.1e} при 5 ст. ошибках {5 * se.max():.1e}")
    assert err < 5 * se.max()
    # Канторович: (kᵀPk)(kᵀP⁻¹k) ∈ [1, (κ+1)²/(4κ)] для единичного k
    worst = 0.0
    for s in range(2000):
        r_ = np.random.default_rng(100 + s)
        Kp, _ = aniso_keys(r_, 20, d)
        P = LAM * np.eye(d) + Kp.T @ Kp
        k = unit_rows(r_.standard_normal(d))
        ev = np.linalg.eigvalsh(P)
        kappa = ev[-1] / ev[0]
        ratio = (k @ P @ k) * (k @ np.linalg.solve(P, k))
        bound = (kappa + 1) ** 2 / (4 * kappa)
        assert 1 - 1e-12 <= ratio <= bound * (1 + 1e-12)
        worst = max(worst, ratio / bound)
    print(f"  Канторович: отношение помех дельты и точной записи ≤ (κ+1)²/(4κ); худшее отношение к границе {worst:.3f}")


def check_d15_mean_rank1():
    """Σw kkᵀ = C_w + s₁s₁ᵀ/W; диагональ приближения точная; формула Шермана–Моррисона; затухающие суммы."""
    rng = np.random.default_rng(4)
    n, d = 25, 7
    K, _ = aniso_keys(rng, n, d)
    alpha = rng.uniform(0.85, 1.0, n)
    s1, s2, W = np.zeros(d), np.zeros(d), 0.0
    for t in range(n):                                             # затухающие суммы, как у GDN
        s1, s2, W = alpha[t] * s1 + K[t], alpha[t] * s2 + K[t] ** 2, alpha[t] * W + 1
    wts = np.array([np.prod(alpha[i + 1:]) for i in range(n)])     # w_i = α_{i+1}···α_n
    compare("затухающие суммы: s₁ = Σ w_i k_i", s1, (wts[:, None] * K).sum(0))
    compare("затухающие суммы: W = Σ w_i", W, wts.sum())
    P = (wts[:, None, None] * K[:, :, None] * K[:, None, :]).sum(0)
    kbar = s1 / W
    C = (wts[:, None, None] * (K - kbar)[:, :, None] * (K - kbar)[:, None, :]).sum(0)
    compare("Σw kkᵀ = C_w + s₁s₁ᵀ/W", P, C + np.outer(s1, s1) / W)
    Dc = LAM + s2 - s1 ** 2 / W
    A = np.diag(Dc) + np.outer(s1, s1) / W
    compare("диагональ приближения = диагональ λI + Σw kkᵀ", np.diag(A), np.diag(LAM * np.eye(d) + P))
    k = unit_rows(rng.standard_normal(d))
    a = s1 / np.sqrt(W)
    dk, da = k / Dc, a / Dc
    mk = dk - da * (a @ dk) / (1 + a @ da)
    compare("Шерман–Моррисон: (D + aaᵀ)⁻¹k", mk, np.linalg.solve(A, k))
    assert np.all(s2 - s1 ** 2 / W >= -1e-12)                      # центрированная диагональ неотрицательна
    c = W * (kbar / Dc) @ k / (1 + W * (kbar / Dc) @ kbar)         # без входа смещения среднее вычитается с долей c < 1
    compare("то же через среднее: (D + aaᵀ)⁻¹k = D⁻¹(k − c·k̄)", mk, (k - c * kbar) / Dc)
    # связь с квазидиагональной редукцией метрики (Ollivier, arXiv 1303.0818): Ã = diag(A) + v vᵀ/A₀₀ − diag(v vᵀ/A₀₀),
    # v — строка смещения; для A = Σw [1; k][1; k]ᵀ блок весов Ã — наше приближение при λ = 0
    Ke = np.concatenate([np.ones((n, 1)), K], axis=1)
    Ae = (wts[:, None, None] * Ke[:, :, None] * Ke[:, None, :]).sum(0)
    vv = np.outer(Ae[0], Ae[0]) / Ae[0, 0]
    At = np.diag(np.diag(Ae)) + vv - np.diag(np.diag(vv))
    compare("квазидиагональная редукция: блок весов = diag(s₂ − s₁²/W) + s₁s₁ᵀ/W", At[1:, 1:], A - LAM * np.eye(d))
    ke = np.concatenate([[1.0], k])                                # со входом смещения среднее вычитается целиком
    compare("со входом смещения: веса Ã⁻¹[1; k] = D₀⁻¹(k − k̄)", np.linalg.solve(At, ke)[1:], (k - kbar) / (s2 - s1 ** 2 / W))


def check_d16_lowrank():
    """Вудбери для D + UBUᵀ; при закреплённом U матрица B = Uᵀ(Σkkᵀ)U — накопленная сумма произведений Uᵀk."""
    rng = np.random.default_rng(5)
    n, d, r = 40, 10, 3
    K, _ = aniso_keys(rng, n, d)
    P = K.T @ K
    U = np.linalg.qr(rng.standard_normal((d, r)))[0]               # закреплённые ортонормированные направления
    B = np.zeros((r, r))
    for k in K:
        B += np.outer(U.T @ k, U.T @ k)
    compare("B = Σ(Uᵀk)(Uᵀk)ᵀ = UᵀPU", B, U.T @ P @ U)
    L = U @ B @ U.T
    D = LAM + np.clip(np.diag(P) - np.diag(L), 0, None)
    Am = np.diag(D) + L
    k = unit_rows(rng.standard_normal(d))
    dk, DU = k / D, U / D[:, None]
    y = np.linalg.solve(np.linalg.inv(B) + U.T @ DU, U.T @ dk)
    compare("Вудбери: (D + UBUᵀ)⁻¹k", dk - DU @ y, np.linalg.solve(Am, k))
    neg = int((np.diag(P) - np.diag(L) < 0).sum())
    print(f"  закреплённые U: отрицательных элементов diag(P − UBUᵀ) {neg} из {d} — там обрезка нулём, диагональ неточна")
    w, E = np.linalg.eigh(P)                                       # главные направления: B диагональна
    Ue = E[:, -r:]
    compare("для главных направлений UᵀPU = diag(r наибольших собственных чисел)", Ue.T @ P @ Ue, np.diag(w[-r:]))
    Le = Ue @ np.diag(w[-r:]) @ Ue.T
    assert np.all(np.diag(P - Le) >= -1e-12)                       # P − Le ⪰ 0: обрезка не нужна
    compare("для главных направлений диагональ приближения точная", np.diag(LAM + np.diag(P - Le) + Le),
            LAM + np.diag(P))


def check_d17_block_asym():
    """Блок C шагов: S ← αS, r = v − Sᵀk, S ← S + βurᵀ, o = Sᵀq против
    R = (I + tril₋₁(Γ⊙KWᵀ)diag β)⁻¹(V − diag γ K S₀), S_C = γ_C S₀ + Wᵀdiag(βγ_C/γ)R, O = diag γ Q S₀ + tril(Γ⊙QWᵀ)diag β R."""
    rng = np.random.default_rng(6)
    C, d, dv = 16, 8, 5
    K, _ = aniso_keys(rng, C, d)
    Q = rng.standard_normal((C, d))
    V = rng.standard_normal((C, dv))
    Wr = rng.standard_normal((C, d))                               # ключи записи u_t — любые
    beta, alpha = rng.uniform(0.1, 0.9, C), rng.uniform(0.8, 1.0, C)
    S0 = rng.standard_normal((d, dv))
    S, O = S0.copy(), np.zeros((C, dv))
    for t in range(C):
        S = alpha[t] * S
        r = V[t] - S.T @ K[t]
        S = S + beta[t] * np.outer(Wr[t], r)
        O[t] = S.T @ Q[t]
    gam = np.cumprod(alpha)
    G = gam[:, None] / gam[None, :]
    R = np.linalg.solve(np.eye(C) + np.tril(G * (K @ Wr.T), -1) @ np.diag(beta), V - gam[:, None] * (K @ S0))
    SC = gam[-1] * S0 + Wr.T @ ((beta * gam[-1] / gam)[:, None] * R)
    OC = gam[:, None] * (Q @ S0) + np.tril(G * (Q @ Wr.T)) @ (beta[:, None] * R)
    compare("блочная форма: состояние в конце блока", SC, S, atol=1e-10)
    compare("блочная форма: выходы блока", OC, O, atol=1e-10)
    # при u = k и без затухания — обычная блочная форма DeltaNet: T = (I + tril₋₁(diag β KKᵀ))⁻¹ diag β
    R0 = np.linalg.solve(np.eye(C) + np.tril(K @ K.T, -1) @ np.diag(beta), V - K @ S0)
    T = np.linalg.solve(np.eye(C) + np.tril(np.diag(beta) @ K @ K.T, -1), np.diag(beta))
    compare("при u = k, α = 1: diag β R = T(V − K S₀)", beta[:, None] * R0, T @ (V - K @ S0), atol=1e-10)


def check_d18_load_step():
    """Д18. Шаг s = βg/(1 + βg), g = kᵀP_{t−1}⁻¹k: это взвешенный рычаг β kᵀP_t⁻¹k новой пары; невязка на её ключе после
    записи — r/(1 + βg). Для любого M: s·u = βMk/(1 + β kᵀMk). Повтор одного ключа: шаг 1/(λ + t), чтение — сумма значений
    на (λ + n), с весами — взвешенное среднее; «диагональ + ранг 1» на повторе точна, диагональ завышает g; дельта —
    экспоненциальное сглаживание."""
    rng = np.random.default_rng(11)
    n, d, dv = 30, 8, 5
    K, _ = aniso_keys(rng, n + 1, d)
    w = rng.uniform(0.05, 0.95, n + 1)
    P0 = LAM * np.eye(d) + (K[:n] * w[:n, None]).T @ K[:n]
    k, b = K[n], w[n]
    pk = np.linalg.solve(P0, k)
    g = k @ pk
    s = b * g / (1 + b * g)
    P1 = P0 + b * np.outer(k, k)
    compare("шаг — взвешенный рычаг новой пары: βg/(1 + βg) = β kᵀP_t⁻¹k", s, b * k @ np.linalg.solve(P1, k))
    S0, v = rng.standard_normal((d, dv)), rng.standard_normal(dv)
    r = v - S0.T @ k
    S1 = S0 + s * np.outer(pk / g, r)
    compare("невязка на ключе пары после записи: r/(1 + βg)", v - S1.T @ k, r / (1 + b * g))
    for name, M in (("диагональ", np.diag(1 / np.diag(P0))), ("случайная положительно определённая", np.cov(rng.standard_normal((d, 40))))):
        mk = M @ k
        gm = k @ mk
        compare(f"нормированная форма, M — {name}: s·u = βMk/(1 + β kᵀMk)", b * gm / (1 + b * gm) * mk / gm, b * mk / (1 + b * gm))

    lam, m = 0.5, 12                                         # повтор одного ключа
    k = unit_rows(rng.standard_normal(d))
    V = rng.standard_normal((m, dv))
    for name, beta in (("β = 1", np.ones(m)), ("разные β", rng.uniform(0.1, 0.9, m))):
        S, P = np.zeros((d, dv)), lam * np.eye(d)
        steps, g_dlr1, g_diag, g_true = [], [], [], []
        for t in range(m):
            pk = np.linalg.solve(P, k)
            g = k @ pk
            steps.append(beta[t] * g / (1 + beta[t] * g))
            S = S + steps[-1] * np.outer(pk / g, V[t] - S.T @ k)
            c = beta[:t].sum()                               # суммы Д15 с весами β по прошлым записям
            s1, s2 = c * k, c * k * k
            D = lam + np.maximum(s2 - s1 * s1 / max(c, 1e-12), 0)
            a = s1 / np.sqrt(max(c, 1e-12))
            mk = k / D - a / D * (a @ (k / D)) / (1 + a @ (a / D))
            g_true.append(g), g_dlr1.append(k @ mk), g_diag.append(np.sum(k * k / (lam + s2)))
            P = P + beta[t] * np.outer(k, k)
        cum = np.cumsum(beta)
        compare(f"повтор ключа, {name}: g = 1/(λ + Σβ прошлых)", g_true, 1 / (lam + cum - beta))
        compare(f"повтор ключа, {name}: шаг β/(λ + Σβ с текущей), при β = 1 это 1/(λ + t)", steps, beta / (lam + cum))
        compare(f"повтор ключа, {name}: чтение — Σβv/(λ + Σβ)", S.T @ k, (beta[:, None] * V).sum(0) / (lam + cum[-1]))
        compare(f"повтор ключа, {name}: «диагональ + ранг 1» даёт точное g", g_dlr1, g_true)
        assert all(x > y + 1e-6 for x, y in zip(g_diag[1:], g_true[1:])), "диагональ на повторе ключа должна завышать g"
    bd, z = 0.3, np.zeros(dv)                                # дельта с постоянной силой на том же ключе
    S = np.zeros((d, dv))
    for t in range(m):
        S = S + bd * np.outer(k, V[t] - S.T @ k)
        z = (1 - bd) * z + bd * V[t]
    compare("дельта на повторе ключа: экспоненциальное сглаживание с весом β", S.T @ k, z)


def check_load_step_rls_cholesky():
    """Д18 и Д19. Шаг от нагрузки и точный взвешенный РМНК одним разложением (этап ПМ).
    Взвешенный РМНК: P_t = λI + Σ_{i≤t} β_i k_i k_iᵀ, S_t = P_t⁻¹ Σ β_i k_i v_iᵀ. Он же — запись
    S_t = S_{t−1} + s_t u_t r_tᵀ с u_t = P_{t−1}⁻¹k_t/g_t, g_t = k_tᵀP_{t−1}⁻¹k_t и шагом s_t = β_t g_t/(1 + β_t g_t).
    Через матрицу Грама: G = λI + K̃K̃ᵀ = LLᵀ, K̃ = diag(√β)K, W = L⁻¹K̃; тогда u_t = w_t/(k_tᵀw_t), s_t = 1 − λ/L_tt²."""
    rng = np.random.default_rng(7)
    n, d, dv = 40, 8, 5
    K, _ = aniso_keys(rng, n, d)
    V = rng.standard_normal((n, dv))
    beta = rng.uniform(0.05, 0.95, n)
    Kt = np.sqrt(beta)[:, None] * K
    L = np.linalg.cholesky(LAM * np.eye(n) + Kt @ Kt.T)
    W = np.linalg.solve(L, Kt)
    U_chol = W / np.sum(K * W, axis=1, keepdims=True)
    s_chol = 1 - LAM / np.diag(L) ** 2
    P, R, S = LAM * np.eye(d), np.zeros((d, dv)), np.zeros((d, dv))
    U, s, W_want = np.zeros((n, d)), np.zeros(n), np.zeros((n, d))
    for t in range(n):
        pk = np.linalg.solve(P, K[t])
        g = K[t] @ pk
        U[t], s[t] = pk / g, beta[t] * g / (1 + beta[t] * g)
        W_want[t] = np.sqrt(beta[t]) * LAM * pk / L[t, t]
        S = S + s[t] * np.outer(U[t], V[t] - S.T @ K[t])
        P = P + beta[t] * np.outer(K[t], K[t])
        R = R + beta[t] * np.outer(K[t], V[t])
        if t in (0, 9, n - 1):
            compare(f"запись с шагом от нагрузки = взвешенный гребневый МНК, t = {t + 1}", S, np.linalg.solve(P, R), atol=1e-9)
    compare("ключи записи через разложение Холецкого", U_chol, U, atol=1e-9)
    compare("шаг 1 − λ/L_tt² = βg/(1 + βg)", s_chol, s, atol=1e-10)
    compare("строки W = L⁻¹K̃: w_t = √β_t λ P_{t−1}⁻¹k_t / L_tt", W, W_want, atol=1e-9)
    compare("диагональ разложения: L_tt² = λ(1 + β_t g_t)", np.diag(L) ** 2, LAM * (1 + s / (1 - s)), atol=1e-10)
    compare("I − K̃ᵀ(λI + K̃K̃ᵀ)⁻¹K̃ = λ(λI + K̃ᵀK̃)⁻¹", np.eye(d) - Kt.T @ np.linalg.solve(LAM * np.eye(n) + Kt @ Kt.T, Kt),
            LAM * np.linalg.inv(LAM * np.eye(d) + Kt.T @ Kt), atol=1e-9)
    k2 = K[0] @ K[0]
    compare("первый шаг: пустая память, s = β‖k‖²/(λ + β‖k‖²)", s[0], beta[0] * k2 / (LAM + beta[0] * k2))


def check_d20_forgetting():
    """Д20. Забывание в оценке нагрузки. Точный РМНК с забыванием: P_t = γP_{t−1} + β_t k_t k_tᵀ, P_0 = λI, решает
    min_S Σ_{i≤t} γ^{t−i} β_i ‖v_i − Sᵀk_i‖² + λγ^t ‖S‖²; запись той же формы, что Д18, с точностью, затухшей к моменту
    записи: P̃ = γP_{t−1}, g̃ = kᵀP̃⁻¹k, u = P̃⁻¹k/g̃, s = βg̃/(1 + βg̃) (то же, что βg/(γ + βg) с g = kᵀP_{t−1}⁻¹k).
    Дешёвые правила с забыванием: суммы Σ_{i<t} γ^{t−i}(·), начальная точность λ постоянна. Повтор ключа: шаг стремится
    к β(1 − γ)/(λ(1 − γ) + β) > 0, при λ → 0 — к 1 − γ (экспоненциальное сглаживание), а без забывания — к нулю."""
    import sys
    from pathlib import Path
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))             # при запуске файла без pytest
    from exactcache.precond import decayed_sum, write_rule
    rng = np.random.default_rng(13)
    n, d, dv, gam = 40, 6, 4, 0.9
    K, _ = aniso_keys(rng, n, d)
    V = rng.standard_normal((n, dv))
    beta = rng.uniform(0.05, 0.95, n)
    S, P = np.zeros((d, dv)), LAM * np.eye(d)
    for t in range(n):
        Pt = gam * P                                         # точность, затухшая к моменту записи
        pk = np.linalg.solve(Pt, K[t])
        g = K[t] @ pk
        s = beta[t] * g / (1 + beta[t] * g)
        g0 = K[t] @ np.linalg.solve(P, K[t])
        S = S + s * np.outer(pk / g, V[t] - S.T @ K[t])
        P = Pt + beta[t] * np.outer(K[t], K[t])
        if t in (0, 7, n - 1):
            w = gam ** (t - np.arange(t + 1)) * beta[: t + 1]
            A = LAM * gam ** (t + 1) * np.eye(d) + (K[: t + 1] * w[:, None]).T @ K[: t + 1]
            compare(f"РМНК с забыванием: точность P_t — взвешенная сумма, t = {t + 1}", P, A)
            compare(f"РМНК с забыванием: запись с шагом βg̃/(1 + βg̃) — оптимум, t = {t + 1}", S,
                    np.linalg.solve(A, (K[: t + 1] * w[:, None]).T @ V[: t + 1]))
            compare(f"шаг: βg̃/(1 + βg̃) = βg/(γ + βg), t = {t + 1}", s, beta[t] * g0 / (gam + beta[t] * g0))

    F64 = torch.float64                                      # дешёвые правила: реализация против явного построения
    H = 2
    gm = torch.tensor([0.9, 0.5], dtype=F64)
    lam = torch.tensor([LAM, 0.7], dtype=F64)
    Kt = torch.tensor(np.stack([K, aniso_keys(rng, n, d)[0]], 1), dtype=F64).unsqueeze(0)          # [1, T, H, d]
    Bt = torch.tensor(np.stack([beta, rng.uniform(0.05, 0.95, n)], 1), dtype=F64).unsqueeze(0)     # [1, T, H]
    x = Bt.unsqueeze(-1) * Kt * Kt
    a, want = torch.zeros(1, H, d, dtype=F64), []
    for t in range(n):
        want.append(a.clone())
        a = gm.view(1, H, 1) * (a + x[:, t])
    compare("сумма с забыванием против рекурсии a_t = γ(a_{t−1} + x_{t−1})", decayed_sum(x, gm, chunk=16).numpy(),
            torch.stack(want, 1).numpy())
    for rule in ("diag_s", "dlr1_s"):
        u, st = write_rule(Kt, Bt, rule, lam, decay=gm)
        U_want, s_want = np.zeros((n, H, d)), np.zeros((n, H))
        for h in range(H):
            k_, b_, g_, l_ = Kt[0, :, h].numpy(), Bt[0, :, h].numpy(), gm[h].item(), lam[h].item()
            for t in range(n):
                w = g_ ** (t - np.arange(t)) * b_[:t]        # γ^{t−i} β_i, i < t
                s2, s1, c = (k_[:t] ** 2 * w[:, None]).sum(0), (k_[:t] * w[:, None]).sum(0), max(w.sum(), 1e-6)
                if rule == "diag_s":
                    Ph = np.diag(l_ + s2)
                else:
                    Ph = l_ * np.eye(d) + np.diag(np.maximum(s2 - s1 * s1 / c, 0)) + np.outer(s1, s1) / c
                mk = np.linalg.solve(Ph, k_[t])
                g = k_[t] @ mk
                U_want[t, h], s_want[t, h] = mk / g, b_[t] * g / (1 + b_[t] * g)
        compare(f"{rule} с забыванием: ключ записи против явного обращения", u[0].numpy(), U_want)
        compare(f"{rule} с забыванием: шаг против явного построения", st[0].numpy(), s_want)
        u1, s1_ = write_rule(Kt, Bt, rule, lam, decay=torch.ones(H, dtype=F64))
        u0, s0_ = write_rule(Kt, Bt, rule, lam)
        compare(f"{rule}: γ = 1 — правило без забывания", np.concatenate([u1.numpy().ravel(), s1_.numpy().ravel()]),
                np.concatenate([u0.numpy().ravel(), s0_.numpy().ravel()]))

    m, b0 = 400, 0.6                                         # повтор одного единичного ключа с постоянной β
    k1 = torch.tensor(unit_rows(rng.standard_normal(d)), dtype=F64).expand(1, m, 1, d)
    bb = torch.full((1, m, 1), b0, dtype=F64)
    for g_, l_ in ((0.9, 0.5), (0.5, 0.5), (0.9, 1e-4)):     # при малом λ шаг близок к 1 − γ
        for rule in ("diag_s", "dlr1_s"):
            _, st = write_rule(k1, bb, rule, torch.tensor([l_], dtype=F64), decay=torch.tensor([g_], dtype=F64))
            if rule == "dlr1_s":
                compare(f"повтор ключа, γ = {g_}, λ = {l_:g}: шаг → β(1 − γ)/(λ(1 − γ) + β)", st[0, -1, 0].item(),
                        b0 * (1 - g_) / (l_ * (1 - g_) + b0), atol=1e-8)
            else:
                assert st[0, -1, 0].item() >= b0 * (1 - g_) / (l_ * (1 - g_) + b0) - 1e-12   # диагональ завышает g
    _, st = write_rule(k1, bb, "dlr1_s", torch.tensor([0.5], dtype=F64))
    compare("повтор ключа без забывания: шаг β/(λ + tβ) → 0", st[0, -1, 0].item(), b0 / (0.5 + m * b0))
    kk = k1[0, 0, 0].numpy() ** 2                            # диагональ на повторе плотного ключа пишет сильнее
    for g_, l_ in ((0.9, 0.5), (0.5, 0.5), (0.9, 1e-6)):
        _, st = write_rule(k1, bb, "diag_s", torch.tensor([l_], dtype=F64), decay=torch.tensor([g_], dtype=F64))
        g_inf = (kk / (l_ + b0 * g_ / (1 - g_) * kk)).sum()  # нагрузка координаты j в пределе — βγ/(1 − γ)·k_j²
        compare(f"повтор ключа, диагональ, γ = {g_}, λ = {l_:g}: шаг → βg/(1 + βg), g = Σ k_j²/(λ + βγ k_j²/(1 − γ))",
                st[0, -1, 0].item(), b0 * g_inf / (1 + b0 * g_inf), atol=1e-8)
        if l_ < 1e-3:                                        # при λ → 0 предел зависит только от числа координат
            compare(f"повтор ключа, диагональ, γ = {g_}, λ → 0: шаг → d(1 − γ)/(γ + d(1 − γ))", st[0, -1, 0].item(),
                    d * (1 - g_) / (g_ + d * (1 - g_)), atol=1e-3)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("check_"):
            print(name)
            f()
    print("все проверки пройдены")
