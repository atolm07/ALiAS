"""Проверки формул поиска новых подходов (7 декабря 2026; Д1–Д11 во внутреннем путеводителе по теории).

Д1  чтение с невязками (дефляция запроса) и МНК по дефлированным данным;
Д2  блочный точный РМНК через одно разложение Холецкого; цена И3 — квадрат нормированной инновации;
Д3  ядро DeltaNet — одна нижнетреугольная половина симметричной системы блочного МНК;
Д4  событие «вместо токена блока записана пара из кэша» — поправка ранга 2 к псевдозначениям;
Д5  число входов в кэш при перестановочных ценах — m·Σ 1/t;
Д6  усреднённое состояние читается теми же членами ранга 1 с весами (t − i + 1)/t;
Д7  вытеснение при чтении с невязками: выход меняется на (wᵀq′ − a_e)·r_e;
Д8  маршрутизация блока целиком в пространстве Грама (без векторов размерности d);
Д9  блочный РМНК в корневой форме: QR вместо обращения P, в fp32 точнее нормальных уравнений;
Д10 цены П2, И2, И3 через невязки и рычаги МНК по всем парам; средний рычаг равен DoF/n (и с весами);
Д11 блочный РМНК с обратным корнем T (T Tᵀ = P⁻¹): обновление T₁ = T₀ − W(L + I)⁻¹X, только произведения
    матриц и операции C×C; в fp32 на многих блоках подряд точнее рекурсии для P⁻¹.
Запуск: .venv/bin/python checks/check_directions.py (или pytest).
"""
import numpy as np

rng = np.random.default_rng(42)


def unit(n, d):
    K = rng.standard_normal((n, d))
    return K / np.linalg.norm(K, axis=1, keepdims=True)


# ---------------------------------------------------------------- Д1
def check_residual_read_is_deflated_regression():
    n, d, dv, m, lam = 40, 12, 5, 6, 1e-3
    K, V = unit(n, d), rng.standard_normal((n, dv))
    C = rng.choice(n, m, replace=False)
    KC, VC = K[C], V[C]
    # мягкое внимание к кэшу с нулевым слотом: строки A неотрицательны, сумма ≤ 1
    logits = 6.0 * K @ KC.T
    A = np.exp(logits) / (np.exp(logits).sum(1, keepdims=True) + np.exp(3.0))
    S = rng.standard_normal((d, dv))
    f1 = K @ S + A @ (VC - KC @ S)                         # состояние + внимание по невязкам пар кэша
    f2 = (K - A @ KC) @ S + A @ VC                         # то же: состояние читается дефлированным запросом
    assert np.allclose(f1, f2)
    Kd, Vd = K - A @ KC, V - A @ VC
    err = lambda S: ((K @ S + A @ (VC - KC @ S) - V) ** 2).sum()
    assert np.isclose(err(S), ((Kd @ S - Vd) ** 2).sum())
    Sopt = np.linalg.solve(Kd.T @ Kd + lam * np.eye(d), Kd.T @ Vd)
    J = lambda S: err(S) + lam * (S ** 2).sum()
    for _ in range(20):
        assert J(Sopt) <= J(Sopt + 1e-3 * rng.standard_normal(S.shape)) + 1e-12
    # острое внимание: строки пар кэша — единичные, у остальных нули → исключающий МНК
    A0 = np.zeros((n, m))
    A0[C, np.arange(m)] = 1
    Kd0, Vd0 = K - A0 @ KC, V - A0 @ VC
    S0 = np.linalg.solve(Kd0.T @ Kd0 + lam * np.eye(d), Kd0.T @ Vd0)
    rest = np.setdiff1d(np.arange(n), C)
    Sx = np.linalg.solve(K[rest].T @ K[rest] + lam * np.eye(d), K[rest].T @ V[rest])
    assert np.allclose(S0, Sx)
    # чтение суммой при исключающем состоянии: на паре кэша ошибка — прогноз состояния S_exclᵀk_j,
    # он равен y_j − (I − H_CC)⁻¹e_C (e — невязки гребневого МНК по всем парам)
    P = K.T @ K + lam * np.eye(d)
    Sall = np.linalg.solve(P, K.T @ V)
    E = V - K @ Sall
    H = K @ np.linalg.solve(P, K.T)
    loo = np.linalg.solve(np.eye(m) - H[np.ix_(C, C)], E[C])
    assert np.allclose(KC @ Sx, VC - loo)


# ---------------------------------------------------------------- Д2
def rls_steps(P0, S0, K, V, Q, alpha=None, mode="A"):
    """Пошаговый РМНК. Возвращает состояния после записи, выходы z_t = S_tᵀq_t, цены ‖r‖²/(1+g), 1+g."""
    Pinv, S = np.linalg.inv(P0), S0.copy()
    states, Z, cost, den = [], [], [], []
    for t in range(len(K)):
        k, v = K[t], V[t]
        a = 1.0 if alpha is None else alpha[t]
        if mode == "a":                                   # затухающие цели: S ← αS, P не затухает
            S = a * S
        if mode == "b":                                   # затухающие веса: P ← α²P
            Pinv = Pinv / a ** 2
        u = Pinv @ k
        g = k @ u
        r = v - S.T @ k
        cost.append(r @ r / (1 + g))
        den.append(1 + g)
        S = S + np.outer(u, r) / (1 + g)
        Pinv = Pinv - np.outer(u, u) / (1 + g)
        states.append(S.copy())
        Z.append(S.T @ Q[t])
    return np.array(states), np.array(Z), np.array(cost), np.array(den), np.linalg.inv(Pinv)


def chunk_rls(P0, S0, K, V):
    """Блочная форма: M = I + K P0⁻¹ Kᵀ = L Lᵀ, E = L⁻¹(V − K S0), W = P0⁻¹ Kᵀ L⁻ᵀ; S_t = S0 + W[:, :t] E[:t]."""
    X = np.linalg.solve(P0, K.T).T                         # K P0⁻¹
    L = np.linalg.cholesky(np.eye(len(K)) + X @ K.T)
    E = np.linalg.solve(L, V - K @ S0)
    W = np.linalg.solve(L, X).T                            # P0⁻¹ Kᵀ L⁻ᵀ, столбец i — «выбеленный ключ»
    return L, E, W


def check_chunk_rls_innovations():
    d, dv, C = 10, 4, 16
    K0 = unit(30, d)
    P0 = K0.T @ K0 + 1e-2 * np.eye(d)
    S0 = rng.standard_normal((d, dv))
    K, V, Q = unit(C, d), rng.standard_normal((C, dv)), unit(C, d)
    states, Z, cost, den, Pend = rls_steps(P0, S0, K, V, Q)
    L, E, W = chunk_rls(P0, S0, K, V)
    assert np.allclose((E ** 2).sum(1), cost)              # цена И3 = квадрат нормированной инновации
    assert np.allclose(np.diag(L) ** 2, den)               # L_tt² = 1 + g_t
    for t in range(C):
        assert np.allclose(states[t], S0 + W[:, :t + 1] @ E[:t + 1])
    Zb = Q @ S0 + np.tril(Q @ W) @ E                       # выход блока: та же форма, что у дельты
    assert np.allclose(Zb, Z)
    assert np.allclose(Pend, P0 + K.T @ K)
    # цена И3 для пары кэша (k_e, y_e) перед каждым шагом блока — накопленными суммами
    ke, ye = unit(1, d)[0], rng.standard_normal(dv)
    a = np.linalg.solve(L, K @ np.linalg.solve(P0, ke))
    g0 = ke @ np.linalg.solve(P0, ke)
    Pinv, S = np.linalg.inv(P0), S0.copy()
    for t in range(C):
        g_blk = g0 - (a[:t] ** 2).sum()
        pred_blk = S0.T @ ke + E[:t].T @ (W[:, :t].T @ ke)
        assert np.isclose(g_blk, ke @ Pinv @ ke) and np.allclose(pred_blk, S.T @ ke)
        u = Pinv @ K[t]
        g = K[t] @ u
        S = S + np.outer(u, V[t] - S.T @ K[t]) / (1 + g)
        Pinv = Pinv - np.outer(u, u) / (1 + g)
    # затухание (a): S_t = γ_t · [формула A со значениями v_j/γ_j]
    alpha = rng.uniform(0.8, 1.0, C)
    gam = np.cumprod(alpha)
    st_a, *_ = rls_steps(P0, S0, K, V, Q, alpha, "a")
    L, E, W = chunk_rls(P0, S0, K, V / gam[:, None])
    for t in range(C):
        assert np.allclose(st_a[t], gam[t] * (S0 + W[:, :t + 1] @ E[:t + 1]))
    # затухание (b): формула A для строк k_j/γ_j, v_j/γ_j
    st_b, *_ = rls_steps(P0, S0, K, V, Q, alpha, "b")
    L, E, W = chunk_rls(P0, S0, K / gam[:, None], V / gam[:, None])
    for t in range(C):
        assert np.allclose(st_b[t], S0 + W[:, :t + 1] @ E[:t + 1])


# ---------------------------------------------------------------- Д3
def check_delta_is_half_of_symmetric_system():
    d, dv, C = 9, 3, 14
    K, V = unit(C, d), rng.standard_normal((C, dv))
    beta = rng.uniform(0.2, 0.95, C)
    S0 = rng.standard_normal((d, dv))
    # правило дельты по шагам
    S, U = S0.copy(), []
    for t in range(C):
        u = beta[t] * (V[t] - S.T @ K[t])
        S = S + np.outer(K[t], u)
        U.append(u)
    U = np.array(U)
    A = np.tril(K @ K.T, -1)
    Binv = np.diag(1 / beta)
    assert np.allclose(np.linalg.solve(Binv + A, V - K @ S0), U)        # DeltaNet: (B⁻¹ + A) U = V − K S0
    # блочный МНК с единичной начальной точностью и шумом пары λ_t = 1/β_t − 1: матрица B⁻¹ + A + Aᵀ
    lam = 1 / beta - 1
    M = np.diag(lam) + K @ K.T
    assert np.allclose(M, Binv + A + A.T)
    Sblk = S0 + K.T @ np.linalg.solve(M, V - K @ S0)
    # это минимум ‖S − S0‖² + Σ ‖Sᵀk_t − v_t‖²/λ_t
    Sref = np.linalg.solve(np.eye(d) + K.T @ (K / lam[:, None]), S0 + K.T @ (V / lam[:, None]))
    assert np.allclose(Sblk, Sref)
    # блок из одной пары — ровно шаг дельты
    S1 = S0 + np.outer(K[0], V[0] - S0.T @ K[0]) / (lam[0] + 1)
    assert np.allclose(S1, S0 + beta[0] * np.outer(K[0], V[0] - S0.T @ K[0]))


# ---------------------------------------------------------------- Д4
def delta_writes(S0, keys, targets, beta, alpha):
    """Gated DeltaNet по списку записей: S ← αS, u = β(y − Sᵀκ), S ← S + κuᵀ. Возвращает U и состояния до записи."""
    S, U, before = S0.copy(), [], []
    for t in range(len(keys)):
        S = alpha[t] * S
        before.append(S.copy())
        u = beta[t] * (targets[t] - S.T @ keys[t])
        S = S + np.outer(keys[t], u)
        U.append(u)
    return np.array(U), before


def check_event_rank2_correction():
    d, dv, C = 8, 3, 12
    K, V = unit(C, d), rng.standard_normal((C, dv))
    beta, alpha = rng.uniform(0.3, 0.9, C), rng.uniform(0.85, 1.0, C)
    S0 = rng.standard_normal((d, dv))
    gam = np.cumprod(alpha)
    Gam = gam[:, None] / gam[None, :]
    U, _ = delta_writes(S0, K, V, beta, alpha)
    A = np.tril(Gam * (K @ K.T), -1)
    G = np.linalg.inv(np.diag(1 / beta) + A)
    assert np.allclose(G @ (V - gam[:, None] * (K @ S0)), U)

    def event(U, keys, ts, ke, ye, be):
        """Запись ts заменена парой (ke, ye, be). Строки < ts не меняются, строки > ts — поправка ранга 2."""
        pred = gam[ts] * (S0.T @ ke) + sum(Gam[ts, j] * (ke @ keys[j]) * U[j] for j in range(ts))
        u_new = be * (ye - pred)
        tail = slice(ts + 1, C)
        c_new = Gam[tail, ts] * (keys[tail] @ ke)
        c_old = Gam[tail, ts] * (keys[tail] @ keys[ts])
        Gt = G[tail, tail]                                   # хвостовой блок исходной G — событие его не меняет
        U2 = U.copy()
        U2[ts] = u_new
        U2[tail] += -np.outer(Gt @ c_new, u_new) + np.outer(Gt @ c_old, U[ts])
        return U2

    keys, targets, b = K.copy(), V.copy(), beta.copy()
    for ts in (3, 7):                                        # два события подряд, G одна и та же
        ke, ye, be = unit(1, d)[0], rng.standard_normal(dv), rng.uniform(0.3, 0.9)
        U = event(U, keys, ts, ke, ye, be)
        keys[ts], targets[ts], b[ts] = ke, ye, be
        Uref, before = delta_writes(S0, keys, targets, b, alpha)
        assert np.allclose(U, Uref)
    # невязка пары кэша (k_j, цель y_j) перед записью шага t — по тем же псевдозначениям
    kj, yj = unit(1, d)[0], rng.standard_normal(dv)
    for t in range(C):
        pred = gam[t] * (S0.T @ kj) + sum(Gam[t, i] * (kj @ keys[i]) * U[i] for i in range(t))
        assert np.allclose(yj - pred, yj - before[t].T @ kj)


# ---------------------------------------------------------------- Д5
def check_record_events():
    n, m, reps = 400, 8, 4000
    x = rng.standard_normal((reps, n))
    # пара t входит в кэш, если её цена — среди m наибольших в префиксе
    cnt = 0
    for t in range(m, n):
        cnt += (x[:, t] > np.partition(x[:, :t], t - m, axis=1)[:, t - m]).sum()
    expected = m * sum(1 / t for t in range(m + 1, n + 1))
    assert abs(cnt / reps - expected) < 0.05 * expected


# ---------------------------------------------------------------- Д6
def check_averaged_read_weights():
    d, dv, n = 7, 3, 15
    K, V, q = unit(n, d), rng.standard_normal((n, dv)), unit(1, d)[0]
    beta = rng.uniform(0.3, 0.9, n)
    S, U, states = np.zeros((d, dv)), [], []
    for t in range(n):
        u = beta[t] * (V[t] - S.T @ K[t])
        S = S + np.outer(K[t], u)
        U.append(u)
        states.append(S.copy())
    U = np.array(U)
    for t in (4, n - 1):
        Sbar = np.mean(states[:t + 1], axis=0)
        w = (t + 1 - np.arange(t + 1)) / (t + 1)             # запись i участвует в t − i + 1 состояниях из t + 1
        assert np.allclose(Sbar.T @ q, ((K[:t + 1] @ q) * w) @ U[:t + 1])


# ---------------------------------------------------------------- Д7
def check_eviction_under_residual_read():
    d, dv, m = 9, 4, 5
    S = rng.standard_normal((d, dv))
    KC, VC = unit(m, d), rng.standard_normal((m, dv))
    K0 = unit(30, d)
    P = K0.T @ K0 + 1e-2 * np.eye(d)
    e = 2
    rest = [j for j in range(m) if j != e]
    re = VC[e] - S.T @ KC[e]
    u = np.linalg.solve(P, KC[e])
    for w in (0.4 * KC[e], u / (1 + KC[e] @ u)):          # запись дельтой и РМНК
        for _ in range(5):
            q, a = unit(1, d)[0], rng.uniform(0, 0.3, m)   # веса внимания к слотам (остальные слоты не меняются)
            f = S.T @ q + a @ (VC - KC @ S)
            S1 = S + np.outer(w, re)                       # пара e дописана в состояние и убрана из кэша
            f1 = S1.T @ q + a[rest] @ (VC[rest] - KC[rest] @ S1)
            qd = q - KC[rest].T @ a[rest]                  # дефлированный запрос
            assert np.allclose(f1 - f, (w @ qd - a[e]) * re)


# ---------------------------------------------------------------- Д8
def check_gram_space_routing():
    d, dv, N, m = 12, 5, 14, 4
    K, V = unit(N, d), rng.standard_normal((N, dv))
    beta = rng.uniform(0.2, 0.9, N)
    S0 = rng.standard_normal((d, dv))
    K0 = unit(20, d)
    P0 = K0.T @ K0 + 1e-2 * np.eye(d)
    for mode in ("delta", "rls"):
        # явная рекурсия: N − m раз вытесняем и пишем кандидата с наименьшей ценой
        S, Pinv, alive, order = S0.copy(), np.linalg.inv(P0), list(range(N)), []
        for _ in range(N - m):
            R = V - K @ S
            g = np.einsum("ij,jk,ik->i", K, Pinv, K)
            cost = (R ** 2).sum(1) / (1 + g) if mode == "rls" else (R ** 2).sum(1)
            j = min(alive, key=lambda i: cost[i])
            if mode == "delta":
                S = S + beta[j] * np.outer(K[j], R[j])
            else:
                u = Pinv @ K[j]
                S = S + np.outer(u, R[j]) / (1 + g[j])
                Pinv = Pinv - np.outer(u, u) / (1 + g[j])
            alive.remove(j)
            order.append(j)
        # то же по трём матрицам N×N: Грам ключей, Грам невязок, рычаги
        G, R = K @ K.T, V - K @ S0
        Nr, H = R @ R.T, K @ np.linalg.solve(P0, K.T)
        alive, order2 = list(range(N)), []
        for _ in range(N - m):
            cost = np.diag(Nr) / (1 + np.diag(H)) if mode == "rls" else np.diag(Nr)
            j = min(alive, key=lambda i: cost[i])
            c = beta[j] * G[:, j] if mode == "delta" else H[:, j] / (1 + H[j, j])
            T = np.eye(N)
            T[:, j] -= c                                   # r_i ← r_i − c_i r_j
            Nr = T @ Nr @ T.T
            if mode == "rls":
                H = H - np.outer(H[:, j], H[j]) / (1 + H[j, j])
            alive.remove(j)
            order2.append(j)
        assert order == order2
        R = V - K @ S
        assert np.allclose(Nr, R @ R.T)


# ---------------------------------------------------------------- Д9
def check_square_root_chunk_rls():
    d, dv, C, n0 = 24, 4, 12, 400
    spec = np.exp(-np.arange(d) / 2.0)                     # резко убывающий спектр ключей, как у настоящих голов
    K0 = unit(n0, d) * spec
    K0 /= np.linalg.norm(K0, axis=1, keepdims=True)
    K = unit(C, d) * spec
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    V, Q = rng.standard_normal((C, dv)), unit(C, d)
    S0 = rng.standard_normal((d, dv))
    lam = 1e-3
    P0 = K0.T @ K0 + lam * np.eye(d)
    L, E, W = chunk_rls(P0, S0, K, V)
    Zref = Q @ S0 + np.tril(Q @ W) @ E

    def via_qr(dt):
        R0 = np.linalg.qr(np.vstack([K0, np.sqrt(lam) * np.eye(d)]).astype(dt), mode="r")   # R0ᵀR0 = P0
        X = np.linalg.solve(R0.T, K.astype(dt).T).T                                         # K R0⁻¹
        Lq = np.linalg.cholesky(np.eye(C, dtype=dt) + X @ X.T)
        Eq = np.linalg.solve(Lq, (V - K @ S0).astype(dt))
        Wq = np.linalg.solve(R0, np.linalg.solve(Lq, X).T)                                   # R0⁻¹ Xᵀ L⁻ᵀ
        R1 = np.linalg.qr(np.vstack([R0, K.astype(dt)]), mode="r")                           # точность после блока
        return Q.astype(dt) @ S0.astype(dt) + np.tril(Q.astype(dt) @ Wq) @ Eq, R1

    Z64, R1 = via_qr(np.float64)
    assert np.allclose(Z64, Zref)
    assert np.allclose(R1.T @ R1, P0 + K.T @ K)
    assert np.isclose(np.linalg.cond(R1) ** 2, np.linalg.cond(P0 + K.T @ K), rtol=1e-6)
    # fp32: корневая форма против нормальных уравнений (P0 собрана и разложена в fp32)
    Z32, _ = via_qr(np.float32)
    P32 = (K0.astype(np.float32).T @ K0.astype(np.float32) + np.float32(lam) * np.eye(d, dtype=np.float32))
    X = np.linalg.solve(P32, K.astype(np.float32).T).T
    Ln = np.linalg.cholesky(np.eye(C, dtype=np.float32) + X @ K.astype(np.float32).T)
    Zn = (Q @ S0).astype(np.float32) + np.tril(Q.astype(np.float32) @ np.linalg.solve(Ln, X).T) @ np.linalg.solve(
        Ln, (V - K @ S0).astype(np.float32))
    err = lambda Z: np.abs(Z - Zref).max() / np.abs(Zref).max()
    assert err(Z32) < 1e-3 and err(Z32) < err(Zn)


# ---------------------------------------------------------------- Д10
def check_costs_via_inclusive_fit():
    n, d, dv, lam = 30, 8, 3, 1e-2
    K, V = unit(n, d), rng.standard_normal((n, dv))
    for w in (np.ones(n), rng.uniform(0.05, 1.0, n)):      # без весов и с весами ρ² (постановка b)
        Kw, Vw = K * np.sqrt(w)[:, None], V * np.sqrt(w)[:, None]
        P = Kw.T @ Kw + lam * np.eye(d)
        e2 = (((V - K @ np.linalg.solve(P, Kw.T @ Vw)) ** 2).sum(1)) * w
        h = np.einsum("ij,ij->i", Kw @ np.linalg.inv(P), Kw)
        assert np.isclose(h.sum(), np.trace(np.linalg.solve(P, Kw.T @ Kw)))          # Σh = DoF
        for j in (0, 7, 19):
            rest = np.arange(n) != j
            Pj = Kw[rest].T @ Kw[rest] + lam * np.eye(d)
            r = Vw[j] - Kw[j] @ np.linalg.solve(Pj, Kw[rest].T @ Vw[rest])           # невязка пары вне состояния
            g = Kw[j] @ np.linalg.solve(Pj, Kw[j])
            assert np.isclose(g, h[j] / (1 - h[j]))
            assert np.isclose(r @ r, e2[j] / (1 - h[j]) ** 2)                        # цена И2
            assert np.isclose(r @ r / (1 + g), e2[j] / (1 - h[j]))                   # цена И3


# ---------------------------------------------------------------- Д11
def inv_root_block(T0, S0, K, V, Q, dt):
    """Блок РМНК по обратному корню T0 (T0 T0ᵀ = P0⁻¹, T0 не обязан быть треугольным)."""
    X = K @ T0
    L = np.linalg.cholesky(np.eye(len(K), dtype=dt) + X @ X.T)
    E = np.linalg.solve(L, V - K @ S0)
    W = T0 @ np.linalg.solve(L, X).T                       # P0⁻¹ Kᵀ L⁻ᵀ
    T1 = T0 - W @ np.linalg.solve(L + np.eye(len(K), dtype=dt), X)
    return Q @ S0 + np.tril(Q @ W) @ E, S0 + W @ E, T1


def check_inverse_root_chunk_rls():
    d, dv, C, blocks, lam = 24, 4, 12, 32, 1e-3
    spec = np.exp(-np.arange(d) / 2.0)

    def keys(n):
        K = unit(n, d) * spec
        return K / np.linalg.norm(K, axis=1, keepdims=True)

    K, Q = keys(C * blocks), keys(C * blocks)
    V = rng.standard_normal((C * blocks, dv))
    # один блок: выход, состояние и корень совпадают с Д2
    G = rng.standard_normal((d, d))
    P0 = G @ G.T / d + lam * np.eye(d)
    T0 = np.linalg.cholesky(np.linalg.inv(P0)) @ np.linalg.qr(rng.standard_normal((d, d)))[0]   # произвольный корень
    S0 = rng.standard_normal((d, dv))
    L, E, W = chunk_rls(P0, S0, K[:C], V[:C])
    Z, S1, T1 = inv_root_block(T0, S0, K[:C], V[:C], Q[:C], np.float64)
    assert np.allclose(Z, Q[:C] @ S0 + np.tril(Q[:C] @ W) @ E) and np.allclose(S1, S0 + W @ E)
    assert np.allclose(T1 @ T1.T, np.linalg.inv(P0 + K[:C].T @ K[:C]))

    # много блоков подряд с P0 = λI: fp64 — эталон; fp32 — обратный корень против рекурсии для P⁻¹ (Вудбери)
    def run(dt, root):
        S, T, Pinv, Z = np.zeros((d, dv), dt), np.eye(d, dtype=dt) / np.sqrt(dt(lam)), np.eye(d, dtype=dt) / dt(lam), []
        for b in range(blocks):
            k, v, q = (x[b * C:(b + 1) * C].astype(dt) for x in (K, V, Q))
            if root:
                z, S, T = inv_root_block(T, S, k, v, q, dt)
            else:
                X = k @ Pinv
                Lb = np.linalg.cholesky(np.eye(C, dtype=dt) + X @ k.T)
                Y, Eb = np.linalg.solve(Lb, X), np.linalg.solve(Lb, v - k @ S)
                z, S, Pinv = q @ S + np.tril(q @ Y.T) @ Eb, S + Y.T @ Eb, Pinv - Y.T @ Y
            Z.append(z)
        return np.vstack(Z), S, (T @ T.T if root else Pinv)

    Zref, Sref, Pref = run(np.float64, True)
    Zc, Sc, Pc = run(np.float64, False)
    assert np.allclose(Zref, Zc) and np.allclose(Sref, Sc)
    assert np.allclose(Pref, np.linalg.inv(K.T @ K + lam * np.eye(d)))
    err = lambda A, B: np.abs(A - B).max() / np.abs(B).max()
    Zr, Sr, Pr = run(np.float32, True)
    assert err(Zr, Zref) < 1e-3 and err(Pr, Pref) < 1e-3
    try:
        Zn, Sn, Pn = run(np.float32, False)
        worse = not np.isfinite(Zn).all() or err(Zn, Zref) > err(Zr, Zref)
    except np.linalg.LinAlgError:                          # P⁻¹ в fp32 потеряла положительную определённость
        worse = True
    assert worse


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("check_"):
            fn()
            print("ok", name)
