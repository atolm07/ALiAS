"""Численные проверки формул внутреннего документа «Анизотропия ключей» и статьи об анизотропии, до того как они попадут в документ.
Правило записи Д12–Д20 и его тождества проверены в check_precond.py; здесь — только новые формулы. Числа, которые документ
цитирует «по проверке», печатаются здесь (сид 42).

    Ан1.  Условие kᵀu = 1: после записи невязка на текущем ключе (1 − s)·r; u не зависит от масштаба M; без условия минимум
          помех — u = 0; ‖u‖ ≥ 1 при ‖k‖ = 1; пример k = (1, 0), k₁ = (0,6, 0,8).
    Ан2.  Шаг Д18 при постоянной β зависит только от λ/β (точная M и диагональ).
    Ан3.  Запись с постоянной M — нормированная дельта (NLMS) на ключах M^{1/2}k: S = M^{1/2}S̃, запросы M^{1/2}q.
    Ан4.  Конец шкалы не чувствителен к форме: для гауссовых ключей риск МНК в норме R равен σ²·d/(n − d − 1) при любой
          ковариации; развязка при κ = 1: проекционный шаг без шума даёт E‖e_n‖² = (1 − 1/d)ⁿ‖e₀‖², МНК точен после d пар.
    Ан5.  Логарифмические доли пути перемножаются; пересчёт таблицы выгрузок (путеводитель, раздел «Что показали выгрузки»)
          в логарифмические и линейные доли.
    Ан6.  Общая составляющая: спектр a²μμᵀ + I/d, κ = 1 + pd/(1 − p); форма LeCun, Kanter, Solla: Nm² + v и v;
          для единичных ключей ‖k̄‖² ≤ μ̂ᵀRμ̂ ≤ λ₁(R); помеха дельты от старой пары E(k_iᵀk)² ≈ p² + (2p(1 − p) + (1 − p)²)/d.
    Ан7.  Осевость ‖diag C‖²_F/‖C‖²_F после случайного поворота: в среднем (d_eff + 2)/(d + 2).
    Ан8.  Диагональ (Якоби): точна на осевой форме; даёт корреляционную матрицу; доля пути ≤ ln κ(D)/ln κ(R); на повороте
          около нуля; на сильных направлениях в случайном базисе вредит; корень диагонали на осях даёт ровно половину пути.
    Ан9.  Вход смещения без центрирования: κ = λ₊²/v (N = 16, m² = v: 322 вместо 17); центрирование снимает выброс;
          «диагональ + ранг 1 по среднему» точна, если центрированная часть диагональна.
    Ан10. Ранг r: точное снятие r направлений даёт κ' = (λ_{r+1} + μ)/(λ_min + μ); доли ln(r + 1)/ln d (степенной спектр),
          r/(d − 1) (геометрический), ступенька при r = r₀ (равные сильные направления).
    Ан11. Диагональ остатка + ранг r по точным главным направлениям: остаток P − UBUᵀ = Σ_{j>r} λ_j v_j v_jᵀ ⪰ 0;
          у закреплённых направлений (B = UᵀPU) P − UBUᵀ = (I − Π)P(I − Π) + (I − Π)PΠ + ΠP(I − Π), перекрёстные члены
          уводят диагональ ниже нуля; Frequent Directions: 0 ⪯ AᵀA − BᵀB,
          ‖AᵀA − BᵀB‖₂ ≤ (‖A‖²_F − ‖B‖²_F)/ℓ ≤ ‖A − A_k‖²_F/(ℓ − k), диагональ остатка не меньше λ.
    Ан12. Повороты на окнах AR: AR(1) — разброс ((1+ρ)/(1−ρ))², после ДПФ с нормировкой мощности (1+ρ)/(1−ρ), после ДКП
          1 + ρ; нормировка мощности в ДПФ — это циркулянт T. Chan; вещественный базис Фурье с общей мощностью пары
          даёт то же, что комплексное ДПФ; AR(2) с полюсами 0,8 и 0,7.
    Ан13. Окно последних K примеров (APA, шаг 1, δ → 0): после записи невязки на всех K ключах окна нулевые; K = 1 — NLMS.
    Ан14. Два блока: блочный Якоби даёт κ = (1 + γ)/(1 − γ), γ — норма связи блоков; доли блоков на формах проекта.
    Ан15. Рычаг: сумма рычагов — гребневые степени свободы; для гауссовых ключей при λ = 0 рычаг не зависит от ковариации;
          у единичных ключей разброс рычагов от формы зависит.
    Ан16. Шаг от нагрузки на свежих ключах: с диагональю g ≈ 1/(λ + (t − 1)/d) ≈ d/t; точная E g = d/(n − d − 1) по n
          прошлым гауссовым ключам.
    Ан17. Повтор ключа с равной энергией на m координатах: диагональ занижает накопленную точность вдоль ключа в m раз;
          для произвольной P неравенства g_diag ≥ g_точн нет.
    Ан18. Множитель усиления μ в шаге μβg/(1 + μβg) равносилен множителю накопленной точности 1/μ при λ/μ.
    Ан19. Изменение ошибки старых пар при записи ΔS = u·wᵀ: −2wᵀg + ‖w‖²q; у МНК при λ = 0 g = 0, при λ > 0 g = λSᵀu;
          q + λ‖u‖² = uᵀPu (связь с Д12).
    Ан20. Двойственная запись гребневого решения S = Kᵀα: новая пара меняет коэффициенты старых, Δα_i = −c_i·rᵀ/σ,
          σ = λ(1 + g); в сумме шаг РМНК P⁻¹k·rᵀ/(1 + g).
    Ан21. Эталон u = R⁻¹k/(kᵀR⁻¹k) при почти вырожденной R (κ около 10⁸): на ключах той же формы, что R, он лучше дельты;
          в модели текста, где почти пустые направления заняты редкими ключами, а R — второй момент всего текста вместе
          с парами, запись по редкому ключу уходит в почти пустые направления, и за один проход эталон хуже дельты;
          с R + 10⁻²·λ_max·I он лучше дельты.
    Ан22. Скорость записи с постоянной M задает спектр N_M = E[k̃k̃ᵀ/‖k̃‖²], k̃ = M^{1/2}k, а не M^{1/2}RM^{1/2}: при
          независимых ключах без шума E[S̃_t − S̃*] = (I − βN_M)^t(S̃_0 − S̃*); tr N_M = 1; при постоянной нагрузке kᵀMk
          N_M = M^{1/2}RM^{1/2}/tr(MR); у эталона M = R⁻¹ с редкими ключами в своем подпространстве κ(N_M) ≫ 1,
          хотя κ(M^{1/2}RM^{1/2}) = 1.
Запуск: python checks/check_anisotropy.py (pytest собирает функции check_*).
"""
import numpy as np

SEED = 42


def compare(name, got, want, atol=1e-9, rtol=1e-9):
    got, want = np.asarray(got, float), np.asarray(want, float)
    err = float(np.max(np.abs(got - want)))
    print(f"  {name:78s} расхождение {err:.1e}")
    assert np.allclose(got, want, atol=atol, rtol=rtol), name


def report(name, value):
    print(f"  {name:78s} {value}")


def unit_rows(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def haar(rng, d):
    """Случайный поворот (равномерно по ортогональной группе)."""
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    return Q * np.sign(np.diag(R))


def kappa(A):
    w = np.linalg.eigvalsh((A + A.T) / 2)
    return w[-1] / w[0]


def precond_kappa(P, Minv):
    """κ(M^{1/2} P M^{1/2}) для M = Minv⁻¹; через множитель Холецкого Minv = LLᵀ: спектр L⁻¹PL⁻ᵀ."""
    L = np.linalg.cholesky(Minv)
    X = np.linalg.solve(L, np.linalg.solve(L, P).T).T
    return kappa(X)


def jacobi(A):
    s = 1 / np.sqrt(np.diag(A))
    return A * np.outer(s, s)


def share(k0, k1):
    """Доля пути по числу обусловленности: ln(κ₀/κ₁)/ln κ₀ (0 — ничего, 1 — κ₁ = 1)."""
    return np.log(k0 / k1) / np.log(k0)


def geometric(d, kap):
    return kap ** (-np.arange(d) / (d - 1))


def toeplitz(r):
    i = np.arange(len(r))
    return r[np.abs(i[:, None] - i[None, :])]


def dft_unitary(N):
    return np.fft.fft(np.eye(N), axis=0) / np.sqrt(N)          # F[k, n] = e^{−2πikn/N}/√N


def dct2_matrix(N):
    n = np.arange(N)
    C = np.cos(np.pi * (2 * n[None, :] + 1) * n[:, None] / (2 * N)) * np.sqrt(2 / N)
    C[0] /= np.sqrt(2)
    return C


def power_normalized_kappa(W, T):
    """κ после преобразования W (строки — базис) и нормировки мощности: diag(WTWᴴ)^{−1/2}·WTWᴴ·diag(WTWᴴ)^{−1/2}."""
    A = W @ T @ W.conj().T
    p = np.real(np.diag(A))
    A = A / np.sqrt(np.outer(p, p))
    w = np.linalg.eigvalsh((A + A.conj().T) / 2)
    return w[-1] / w[0]


def write_rule(K, V, lam, beta=1.0, structure="exact", step="load", mu=1.0, prec_mult=1.0):
    """Запись Д18 с множителем усиления μ и множителем накопленной точности (как у Kalman Delta Networks):
    P = λI + prec_mult·Σ_{i<t} β·k_ik_iᵀ (или её диагональ), u = Mk/g, s = μβg/(1 + μβg) или s = β."""
    d, dv = K.shape[1], V.shape[1]
    S = np.zeros((d, dv))
    G = np.zeros((d, d))
    for k, v in zip(K, V):
        P = lam * np.eye(d) + prec_mult * beta * G
        M = np.linalg.inv(P) if structure == "exact" else np.diag(1 / np.diag(P))
        g = k @ M @ k
        u = M @ k / g
        s = mu * beta * g / (1 + mu * beta * g) if step == "load" else beta
        S = S + s * np.outer(u, v - S.T @ k)
        G = G + np.outer(k, k)
    return S


# ---------------------------------------------------------------- раздел 2: запись и условие kᵀu = 1
def check_an01_unit_condition():
    """kᵀu = 1: невязка на k после записи (1 − s)r; u(cM) = u(M); без условия inf uᵀPu = 0; пример k = (1, 0), k₁ = (0,6, 0,8)."""
    rng = np.random.default_rng(SEED)
    d, dv, lam = 6, 4, 0.1
    K = unit_rows(rng.standard_normal((10, d)))
    k, v = K[-1], rng.standard_normal(dv)
    S = 0.3 * rng.standard_normal((d, dv))
    P = lam * np.eye(d) + K[:-1].T @ K[:-1]
    A = rng.standard_normal((d, d))
    for name, M in (("точная", np.linalg.inv(P)), ("диагональ", np.diag(1 / np.diag(P))), ("случайная", A @ A.T + np.eye(d))):
        g = k @ M @ k
        u = M @ k / g
        compare(f"{name}: kᵀu = 1", k @ u, 1.0)
        assert np.linalg.norm(u) >= 1 - 1e-12                      # Коши–Буняковский: 1 = kᵀu ≤ ‖u‖ при ‖k‖ = 1
        report(f"{name}: ‖u‖ ≥ 1", f"{np.linalg.norm(u):.3f}")
        for c in (0.01, 7.0):
            compare(f"{name}: u не зависит от масштаба M (c = {c})", (c * M) @ k / (k @ (c * M) @ k), u)
        r = v - S.T @ k
        for s in (0.3, 1.0, g / (1 + g)):
            S1 = S + s * np.outer(u, r)
            compare(f"{name}: после записи невязка на k равна (1 − s)r, s = {s:.3f}", v - S1.T @ k, (1 - s) * r)
    w = rng.standard_normal(d)
    compare("без условия: (cu)ᵀP(cu) = c²·uᵀPu → 0 при c → 0", (0.01 * w) @ P @ (0.01 * w), 1e-4 * (w @ P @ w))
    k, k1 = np.array([1.0, 0.0]), np.array([0.6, 0.8])
    compare("пример: помеха дельты на k₁ равна k₁ᵀk = 0,6", k1 @ k, 0.6)
    P0 = 1e-12 * np.eye(2) + np.outer(k1, k1)
    u0 = np.linalg.solve(P0, k)
    u0 = u0 / (k @ u0)
    compare("пример, λ → 0: u* = (1, −0,75)", u0, [1.0, -0.75], atol=1e-6)
    compare("пример, λ → 0: помеха k₁ᵀu* = 0", k1 @ u0, 0.0, atol=1e-6)
    compare("пример, λ → 0: ‖u*‖ = 1,25", np.linalg.norm(u0), 1.25, atol=1e-6)
    P1 = 0.1 * np.eye(2) + np.outer(k1, k1)
    u1 = np.linalg.solve(P1, k)
    u1 = u1 / (k @ u1)
    compare("пример, λ = 0,1: u* = (1, −0,48/0,74)", u1, [1.0, -0.48 / 0.74])
    compare("пример, λ = 0,1: помеха k₁ᵀu* = 0,6 − 0,8·0,48/0,74", k1 @ u1, 0.6 - 0.8 * 0.48 / 0.74)
    compare("пример, λ = 0,1: u*ᵀPu* = 0,11/0,74 против kᵀPk = 0,46 у дельты", [u1 @ P1 @ u1, k @ P1 @ k], [0.11 / 0.74, 0.46])


def check_an02_lambda_over_beta():
    """Д18 с постоянной β: состояние зависит только от λ/β (точная M и диагональ)."""
    rng = np.random.default_rng(SEED)
    K = unit_rows(rng.standard_normal((40, 8)) * np.arange(1, 9) ** -0.7 + 0.5)
    V = rng.standard_normal((40, 5))
    for structure in ("exact", "diag"):
        ref = write_rule(K, V, lam=0.5, beta=1.0, structure=structure)
        for lam, beta in ((0.05, 0.1), (5.0, 10.0)):
            compare(f"{structure}: λ = {lam}, β = {beta} — то же, что λ = 0,5, β = 1", write_rule(K, V, lam, beta, structure), ref)


# ---------------------------------------------------------------- раздел 3: две части выигрыша РМНК
def check_an03_whitened_nlms():
    """Запись u = Mk/(kᵀMk) с постоянными M и β — NLMS на ключах k̃ = M^{1/2}k: S = M^{1/2}S̃, чтение по M^{1/2}q."""
    rng = np.random.default_rng(SEED)
    d, dv, n, beta = 8, 5, 40, 0.7
    A = rng.standard_normal((d, d))
    M = A @ A.T + 0.5 * np.eye(d)
    w, Q = np.linalg.eigh(M)
    Mh = Q @ np.diag(np.sqrt(w)) @ Q.T
    K = unit_rows(rng.standard_normal((n, d)))
    V = rng.standard_normal((n, dv))
    S, St = np.zeros((d, dv)), np.zeros((d, dv))
    worst = 0.0
    for k, v in zip(K, V):
        r = v - S.T @ k
        S = S + beta * np.outer(M @ k, r) / (k @ M @ k)
        kt = Mh @ k
        rt = v - St.T @ kt
        worst = max(worst, np.max(np.abs(rt - r)))
        St = St + beta * np.outer(kt, rt) / (kt @ kt)
    compare("невязки двух записей совпадают на всех 40 шагах", worst, 0.0, atol=1e-10)
    compare("S = M^{1/2}S̃", S, Mh @ St, atol=1e-10)
    q = rng.standard_normal(d)
    compare("чтение Sᵀq = S̃ᵀ(M^{1/2}q)", S.T @ q, St.T @ (Mh @ q), atol=1e-10)


def check_an04_rls_end_of_scale():
    """Риск МНК в норме R не зависит от ковариации гауссовых ключей: σ²·tr(R(XᵀX)⁻¹), E = σ²d/(n − d − 1);
    развязка при κ = 1: проекционный шаг без шума — E‖e_n‖² = (1 − 1/d)ⁿ‖e₀‖², МНК точен после d пар."""
    rng = np.random.default_rng(SEED)
    d, n, sigma2 = 8, 40, 0.1
    A = rng.standard_normal((d, d)) @ np.diag(geometric(d, 30.0))
    Sigma = A @ A.T
    vals, worst = [], 0.0
    for _ in range(4000):
        Z = rng.standard_normal((n, d))
        X = Z @ A.T                                                # ключи с ковариацией Σ = AAᵀ
        t_aniso = np.trace(Sigma @ np.linalg.inv(X.T @ X))
        t_iso = np.trace(np.linalg.inv(Z.T @ Z))
        vals.append(t_aniso)
        worst = max(worst, abs(t_aniso / t_iso - 1))
    compare("tr(Σ(XᵀX)⁻¹) при X = ZAᵀ равно tr((ZᵀZ)⁻¹): наибольшее отн. расхождение по 4000 выборкам", worst, 0.0, atol=1e-9)
    compare("E tr(Σ(XᵀX)⁻¹) = d/(n − d − 1) (Монте-Карло, 4000 выборок)", np.mean(vals), d / (n - d - 1), rtol=0.02)
    X = rng.standard_normal((n, d)) @ A.T                          # риск по шуму при фиксированных ключах
    w_true = rng.standard_normal(d)
    H = np.linalg.inv(X.T @ X) @ X.T
    E = rng.standard_normal((20000, n)) * np.sqrt(sigma2)
    D = E @ H.T                                                    # ŵ − w по 20000 реализациям шума
    compare("E_шум (ŵ − w)ᵀΣ(ŵ − w) = σ²·tr(Σ(XᵀX)⁻¹) (Монте-Карло)", np.mean(np.einsum("ij,jk,ik->i", D, Sigma, D)),
            sigma2 * np.trace(Sigma @ np.linalg.inv(X.T @ X)), rtol=0.03)
    d, n, reps = 16, 32, 4000
    e0 = unit_rows(rng.standard_normal(d))
    out = []
    for _ in range(reps):
        e = e0.copy()
        for k in unit_rows(rng.standard_normal((n, d))):
            e = e - k * (k @ e)                                    # NLMS с β = 1 без шума: e ← (I − kkᵀ)e
        out.append(e @ e)
    compare(f"NLMS β = 1, изотропные ключи: E‖e_n‖² = (1 − 1/d)ⁿ = {(1 - 1 / d) ** n:.4f} (d = 16, n = 32)", np.mean(out),
            (1 - 1 / d) ** n, rtol=0.06)
    report("для сравнения e^{−n/d}", f"{np.exp(-n / d):.4f}")
    K = unit_rows(rng.standard_normal((d, d)))
    W = rng.standard_normal((d, 3))
    S = np.linalg.solve(1e-14 * np.eye(d) + K.T @ K, K.T @ (K @ W))
    compare("МНК (λ → 0) без шума после d пар восстанавливает правило точно", S, W, atol=1e-6)


def check_an05_shares():
    """f(X → РМНК) = f(X → R)·f(R → РМНК); пересчёт таблицы выгрузок (выигрыш над дельтой по М1) в доли."""
    rng = np.random.default_rng(SEED)
    for _ in range(5):
        r_rls, r_ideal, r_x, r_delta = np.sort(rng.uniform(0.01, 1.0, 4))
        f = lambda a, b: np.log(r_delta / a) / np.log(r_delta / b)
        compare("логарифмические доли перемножаются", f(r_x, r_rls), f(r_x, r_ideal) * f(r_ideal, r_rls))
    # выигрыш над дельтой по М1, %: диагональ, + ранг 1, eig16, точная, РМНК (путеводитель, «Что показали выгрузки»)
    table = {"GDN 340M": (13.6, 17.7, 25.5, 37.3, 59.4), "GDN 1.3B": (7.6, 10.5, 13.6, 24.3, 48.0),
             "гибрид": (16.0, 21.1, 26.5, 39.5, 60.8), "DeltaNet 340M": (15.1, 19.5, 23.3, 25.8, 48.3),
             "Qwen3.5 0.8B": (6.8, 14.7, 18.9, 20.0, 47.7)}
    L = lambda x: np.log(1 / (1 - x / 100))                       # ln(риск дельты / риск правила)
    logs = {m: [L(x) for x in row] for m, row in table.items()}
    diag = [v[0] / v[3] for v in logs.values()]
    r1 = [v[1] / v[3] for v in logs.values()]
    e16 = [v[2] / v[3] for v in logs.values()]
    ex = [v[3] / v[4] for v in logs.values()]
    report("лог. доля пути «дельта → точное направление»: диагональ", f"{min(diag):.3f}…{max(diag):.3f}")
    report("то же: диагональ + ранг 1", f"{min(r1):.3f}…{max(r1):.3f}")
    report("то же: eig16", f"{min(e16):.3f}…{max(e16):.3f}")
    report("лог. доля пути «дельта → РМНК» у точного направления", f"{min(ex):.3f}…{max(ex):.3f}")
    compare("диапазоны долей: 0,28–0,55; 0,40–0,73; 0,53–0,94; 0,34–0,54",
            np.round([min(diag), max(diag), min(r1), max(r1), min(e16), max(e16), min(ex), max(ex)], 2),
            [0.28, 0.55, 0.40, 0.73, 0.53, 0.94, 0.34, 0.54])
    lin = {m: (row[1] - row[0]) / (row[3] - row[0]) for m, row in table.items()}
    report("линейная доля пути «диагональ → точная» у ранга 1",
           ", ".join(f"{m} {100 * x:.0f}%" for m, x in lin.items()))
    compare("линейные доли ранга 1: GDN 17–22%, DeltaNet 41%, Qwen 60%",
            np.round([100 * lin["GDN 340M"], 100 * lin["DeltaNet 340M"], 100 * lin["Qwen3.5 0.8B"]]), [17, 41, 60])


# ---------------------------------------------------------------- раздел 4: формы и диагностики
def check_an06_mean_form():
    """x = aμ + ξ, ξ ~ N(0, I/d): R = a²μμᵀ + I/d, κ = 1 + a²d = 1 + pd/(1 − p); R = m²11ᵀ + vI: Nm² + v и v;
    единичные ключи: ‖k̄‖² ≤ μ̂ᵀRμ̂ ≤ λ₁(R)."""
    rng = np.random.default_rng(SEED)
    d = 32
    mu = unit_rows(rng.standard_normal(d))
    for p in (0.3, 0.6, 0.9):
        a2 = p / (1 - p)
        R = a2 * np.outer(mu, mu) + np.eye(d) / d
        w = np.linalg.eigvalsh(R)
        compare(f"p = {p}: собственные числа a² + 1/d и 1/d", [w[-1], w[0], w[-2]], [a2 + 1 / d, 1 / d, 1 / d])
        compare(f"p = {p}: κ = 1 + pd/(1 − p) = {1 + p * d / (1 - p):.1f}", w[-1] / w[0], 1 + p * d / (1 - p))
        compare(f"p = {p}: доля энергии вдоль μ равна p", a2 / (a2 + 1), p)
    N, m, v = 16, 0.7, 0.3
    R = m ** 2 * np.ones((N, N)) + v * np.eye(N)
    w, U = np.linalg.eigh(R)
    compare("LeCun, Kanter, Solla: λ_max = Nm² + v, остальные v", np.r_[w[-1], w[:-1]], np.r_[N * m ** 2 + v, np.full(N - 1, v)])
    compare("собственный вектор λ_max ∝ (1, …, 1)", np.abs(U[:, -1]), np.full(N, 1 / np.sqrt(N)))
    for name, X in (("общая составляющая 0,3", 0.65 * mu + rng.standard_normal((2000, d)) / np.sqrt(d)),
                    ("оси κ = 100", rng.standard_normal((2000, d)) * np.sqrt(geometric(d, 100.0)) + 0.1),
                    ("смесь", rng.standard_normal((2000, 6)) @ haar(rng, d)[:, :6].T * 3 + rng.standard_normal((2000, d)) + 0.3)):
        K = unit_rows(X)
        kbar = K.mean(0)
        R = K.T @ K / len(K)
        mh = kbar / np.linalg.norm(kbar)
        lo, mid, hi = kbar @ kbar, mh @ R @ mh, np.linalg.eigvalsh(R)[-1]
        assert lo <= mid + 1e-12 and mid <= hi + 1e-12, name
        report(f"{name}: ‖k̄‖² ≤ μ̂ᵀRμ̂ ≤ λ₁", f"{lo:.3f} ≤ {mid:.3f} ≤ {hi:.3f}")
    # помеха дельты от одной старой пары: для единичных ключей формы B E(k_iᵀk)² ≈ p² + (2p(1 − p) + (1 − p)²)/d
    for p in (0.0, 0.3, 0.6, 0.9):
        X = np.sqrt(p / (1 - p)) * mu + rng.standard_normal((100000, d)) / np.sqrt(d)
        K = unit_rows(X)
        c2 = np.mean(np.sum(K[::2] * K[1::2], axis=1) ** 2)
        pred = p ** 2 + (2 * p * (1 - p) + (1 - p) ** 2) / d
        compare(f"p = {p}: E(k_iᵀk)² ≈ p² + (2p(1 − p) + (1 − p)²)/d = {pred:.3f}", c2, pred, rtol=0.06)


def check_an07_axiality():
    """E ‖diag(QΛQᵀ)‖²_F/‖Λ‖²_F = (d_eff + 2)/(d + 2) для случайного поворота Q, d_eff = (Σλ)²/Σλ²."""
    rng = np.random.default_rng(SEED)
    d = 32
    for name, lam in (("геометрический, κ = 100", geometric(d, 100.0)), ("ранг 1", np.r_[1.0, np.zeros(d - 1)]),
                      ("4 сильных направления, κ = 30", np.r_[np.full(4, 30.0), np.ones(d - 4)])):
        ax = []
        for _ in range(2000):
            Q = haar(rng, d)
            ax.append(np.sum(np.diag(Q @ np.diag(lam) @ Q.T) ** 2) / np.sum(lam ** 2))
        deff = lam.sum() ** 2 / np.sum(lam ** 2)
        se = np.std(ax) / np.sqrt(len(ax))                         # допуск — 4 стандартные ошибки Монте-Карло
        compare(f"{name}: средняя осевость = (d_eff + 2)/(d + 2) = {(deff + 2) / (d + 2):.3f}, d_eff = {deff:.1f}",
                np.mean(ax), (deff + 2) / (d + 2), atol=4 * se, rtol=0)
    compare("диагональная матрица: осевость 1", np.sum(geometric(d, 100.0) ** 2) / np.sum(geometric(d, 100.0) ** 2), 1.0)


# ---------------------------------------------------------------- раздел 5: структуры
def check_an08_diagonal():
    """Якоби: точна на осях; даёт корреляционную матрицу; доля ≤ ln κ(D)/ln κ(R); поворот — около нуля; пики — вред;
    корень диагонали (как у Adam) на осях — ровно половина пути."""
    rng = np.random.default_rng(SEED)
    d = 32
    s = rng.permutation(geometric(d, 100.0))
    compare("оси: Якоби даёт κ = 1", kappa(jacobi(np.diag(s))), 1.0)
    compare("оси: корень диагонали даёт κ = √κ, доля 0,5", share(100.0, kappa(np.diag(s ** 0.5))), 0.5)
    viol, diag_err = 0.0, 0.0
    for _ in range(20):
        B = rng.standard_normal((d, d)) * rng.uniform(0.1, 3.0, d)
        R = B.T @ B + 0.1 * np.eye(d)
        Dg = np.diag(R)
        C = jacobi(R)
        diag_err = max(diag_err, np.max(np.abs(np.diag(C) - 1)))
        viol = max(viol, share(kappa(R), kappa(C)) - np.log(Dg.max() / Dg.min()) / np.log(kappa(R)))
    compare("Якоби = корреляционная матрица (единичная диагональ), 20 случайных матриц", diag_err, 0.0)
    compare("доля Якоби ≤ ln κ(D)/ln κ(R): наибольшее превышение на 20 матрицах", max(viol, 0.0), 0.0, atol=1e-12)
    lam = geometric(d, 100.0)
    sh, inc = [], 0
    for _ in range(500):
        Q = haar(rng, d)
        R = Q @ np.diag(lam) @ Q.T
        k0, k1 = kappa(R), kappa(jacobi(R))
        sh.append(share(k0, k1))
        inc += k1 > k0
    report("поворот κ = 100, d = 32, 500 поворотов: медиана доли Якоби, квартили",
           f"{np.median(sh):.3f} [{np.percentile(sh, 25):.3f}; {np.percentile(sh, 75):.3f}]; κ растёт в {100 * inc / 500:.0f}%")
    assert abs(np.median(sh)) < 0.05
    for r0, kap in ((4, 30.0), (4, 100.0), (2, 100.0)):
        sh, rat, inc = [], [], 0
        for _ in range(500):
            U = haar(rng, d)[:, :r0]
            R = np.eye(d) + (kap - 1) * U @ U.T
            k0, k1 = kappa(R), kappa(jacobi(R))
            sh.append(share(k0, k1))
            rat.append(k1 / k0)
            inc += k1 > k0
        report(f"{r0} сильных направления, κ = {kap:g}: κ растёт в доле реализаций, медиана роста, доля пути",
               f"{inc / 500:.2f}, ×{np.median(rat):.2f}, {np.median(sh):.2f} [{min(sh):.2f}; {max(sh):.2f}]")
        assert inc / 500 > 0.95 and np.median(sh) < -0.1


def check_an09_mean_and_centering():
    """Вход смещения: κ([1; x]) = λ₊²/v; при N = 16, m² = v — 322 вместо 17; центрирование: κ = 1;
    «диагональ + ранг 1 по среднему» точна, если центрированная часть диагональна."""
    rng = np.random.default_rng(SEED)
    for N, m, v in ((16, 1.0, 1.0), (16, 0.5, 2.0), (40, 0.2, 0.05), (5, 1.5, 3.0)):
        Rt = np.zeros((N + 1, N + 1))
        Rt[0, 0], Rt[0, 1:], Rt[1:, 0] = 1.0, m, m
        Rt[1:, 1:] = m ** 2 * np.ones((N, N)) + v * np.eye(N)
        T = 1 + N * m ** 2 + v
        lp = (T + np.sqrt(T ** 2 - 4 * v)) / 2
        compare(f"N = {N}, m = {m}, v = {v}: κ со входом смещения = λ₊²/v", kappa(Rt), lp ** 2 / v, rtol=1e-8)
        compare(f"N = {N}, m = {m}, v = {v}: без смещения κ = 1 + Nm²/v", kappa(m ** 2 * np.ones((N, N)) + v * np.eye(N)),
                1 + N * m ** 2 / v, rtol=1e-8)
    compare("N = 16, m² = v: 17 → 322", [1 + 16, kappa(np.block([[np.ones((1, 1)), np.ones((1, 16))],
                                                              [np.ones((16, 1)), np.ones((16, 16)) + np.eye(16)]]))],
            [17, (18 + np.sqrt(18 ** 2 - 4)) ** 2 / 4], rtol=1e-8)
    report("то же, округлённо", f"{(18 + np.sqrt(320)) ** 2 / 4:.1f}")
    compare("центрирование: ковариация vI, κ = 1", kappa(0.7 * np.eye(16)), 1.0)
    d, sh = 32, [[], [], []]
    for _ in range(200):
        c = rng.permutation(geometric(d, 10.0))                    # оси κ = 10 + среднее с половиной энергии
        mu = haar(rng, d)[:, 0]
        a2 = c.sum()                                               # p = a²/(a² + tr C) = 0,5
        P = np.diag(c) + a2 * np.outer(mu, mu)
        k0 = kappa(P)
        sh[0].append(share(k0, kappa(jacobi(P))))
        sh[1].append(share(k0, precond_kappa(P, c.mean() * np.eye(d) + a2 * np.outer(mu, mu))))
        sh[2].append(share(k0, precond_kappa(P, np.diag(c) + a2 * np.outer(mu, mu))))
    report("оси κ = 10 + среднее (50% энергии), d = 32: доли Якоби / скаляр + ранг 1 / Д15",
           " / ".join(f"{np.median(x):.2f}" for x in sh))
    compare("Д15 на «оси + среднее»: доля 1 (κ = 1)", np.min(sh[2]), 1.0, atol=1e-8)


def check_an10_rank_r():
    """Снятие r главных направлений: κ' = (λ_{r+1} + μ)/(λ_min + μ); доли ln(r + 1)/ln d, r/(d − 1), ступенька при r₀."""
    rng = np.random.default_rng(SEED)
    d = 32

    def deflate(P, r, mu=0.0):
        w, U = np.linalg.eigh(P + mu * np.eye(d))
        Ur, Lr = U[:, -r:], w[-r:]
        M = w[-r - 1] * Ur @ np.diag(1 / Lr) @ Ur.T + (np.eye(d) - Ur @ Ur.T)   # M = λ_{r+1}·UΛ⁻¹Uᵀ + (I − UUᵀ)
        return precond_kappa(P + mu * np.eye(d), np.linalg.inv(M))

    Q = haar(rng, d)
    lam = np.sort(rng.uniform(0.01, 5.0, d))[::-1]
    P = Q @ np.diag(lam) @ Q.T
    for r, mu in ((1, 0.0), (4, 0.0), (8, 0.3)):
        compare(f"r = {r}, μ = {mu}: κ' = (λ_(r+1) + μ)/(λ_min + μ)", deflate(P, r, mu), (lam[r] + mu) / (lam[-1] + mu), rtol=1e-8)
    for alpha in (0.5, 1.0, 2.0):
        lam = np.arange(1, d + 1) ** -alpha
        P = Q @ np.diag(lam) @ Q.T
        for r in (1, 4, 8):
            compare(f"степенной спектр α = {alpha}, r = {r}: доля ln(r + 1)/ln d", share(kappa(P), deflate(P, r)),
                    np.log(r + 1) / np.log(d), rtol=1e-8)
    for kap in (10.0, 100.0):
        P = Q @ np.diag(geometric(d, kap)) @ Q.T
        for r in (1, 4, 8):
            compare(f"геометрический спектр κ = {kap:g}, r = {r}: доля r/(d − 1)", share(kappa(P), deflate(P, r)), r / (d - 1),
                    rtol=1e-8)
    U = Q[:, :4]
    P = np.eye(d) + 29 * U @ U.T
    compare("4 равных сильных направления: доли при r = 1…5 — 0, 0, 0, 1, 1",
            [share(kappa(P), deflate(P, r)) for r in (1, 2, 3, 4, 5)], [0, 0, 0, 1, 1], atol=1e-8)


def check_an11_residual_diag_and_fd():
    """Диагональ остатка + ранг r по точным главным направлениям: остаток ⪰ 0, доли на пиках и на «оси + пики»;
    закреплённые направления: остаток = (I − Π)P(I − Π) + перекрёстные члены, диагональ бывает отрицательной;
    Frequent Directions: 0 ⪯ AᵀA − BᵀB, ‖AᵀA − BᵀB‖₂ ≤ (‖A‖²_F − ‖B‖²_F)/ℓ ≤ ‖A − A_k‖²_F/(ℓ − k); диагональ остатка ≥ λ."""
    rng = np.random.default_rng(SEED)
    d = 32

    def dres_rank(P, r, lam=1e-3):
        w, V = np.linalg.eigh(P)
        Ur, Lr = V[:, -r:], w[-r:]
        res = P - Ur @ np.diag(Lr) @ Ur.T
        assert np.min(np.diag(res)) > -1e-10                     # остаток ⪰ 0, его диагональ неотрицательна
        return lam * np.eye(d) + np.diag(np.diag(res)) + Ur @ np.diag(Lr) @ Ur.T

    for kap in (30.0, 100.0):
        sh = []
        for _ in range(200):
            U = haar(rng, d)[:, :4]
            P = np.eye(d) + (kap - 1) * U @ U.T
            sh.append(share(kappa(P), precond_kappa(P, dres_rank(P, 4))))
        report(f"4 сильных направления, κ = {kap:g}: диагональ остатка + ранг 4, медиана доли [мин]",
               f"{np.median(sh):.2f} [{min(sh):.2f}]")
        assert np.median(sh) > 0.85
    sh = [[], [], []]
    for _ in range(200):
        c = rng.permutation(geometric(d, 10.0))
        U = haar(rng, d)[:, :2]
        P = np.diag(c) + 10 * c.mean() * U @ U.T                   # оси κ = 10 + 2 направления, в 10 раз сильнее среднего
        k0 = kappa(P)
        w, V = np.linalg.eigh(P)
        Ur, Lr = V[:, -2:], w[-2:]
        sh[0].append(share(k0, kappa(jacobi(P))))
        sh[1].append(share(k0, precond_kappa(P, dres_rank(P, 2))))
        sh[2].append(share(k0, precond_kappa(P, np.mean(w[:-2]) * np.eye(d) + Ur @ np.diag(Lr) @ Ur.T)))
    report("оси κ = 10 + 2 направления: доли Якоби / диагональ остатка + ранг 2 / скаляр + ранг 2",
           " / ".join(f"{np.median(x):.2f}" for x in sh))
    assert np.median(sh[1]) > np.median(sh[2]) > np.median(sh[0])
    # главные и закреплённые направления (вопрос самопроверки путеводителя к Д16): у главных остаток — сумма оставшихся
    # собственных компонент, у закреплённых (B = UᵀPU) к неотрицательной части добавляются перекрёстные члены
    rg = np.random.default_rng(SEED)                                      # свой генератор: числа FD ниже не меняются
    r = 4
    X = unit_rows(rg.standard_normal((200, d)) * np.sqrt(geometric(d, 30.0)))
    P = X.T @ X
    w, V = np.linalg.eigh(P)
    Ur = V[:, -r:]
    compare("главные направления: P − UBUᵀ = Σ_{j>r} λ_j v_j v_jᵀ ⪰ 0", P - Ur @ np.diag(w[-r:]) @ Ur.T,
            V[:, :-r] @ np.diag(w[:-r]) @ V[:, :-r].T, atol=1e-10)
    I = np.eye(d)
    U = haar(rg, d)[:, :r]
    Pi = U @ U.T
    compare("закреплённые: P − UBUᵀ = (I − Π)P(I − Π) + (I − Π)PΠ + ΠP(I − Π), Π = UUᵀ",
            P - U @ (U.T @ P @ U) @ U.T, (I - Pi) @ P @ (I - Pi) + (I - Pi) @ P @ Pi + Pi @ P @ (I - Pi), atol=1e-10)
    neg = []
    for _ in range(200):
        U = haar(rg, d)[:, :r]
        Pi = U @ U.T
        assert np.min(np.diag((I - Pi) @ P @ (I - Pi))) > -1e-10          # неотрицательная часть
        neg.append(int(np.sum(np.diag(P - U @ (U.T @ P @ U) @ U.T) < 0)))  # перекрёстные члены уводят ниже нуля
    report(f"закреплённые случайные направления, r = {r}: отрицательных элементов диагонали остатка из {d}, медиана [макс]",
           f"{np.median(neg):.0f} [{max(neg)}]")
    assert np.median(neg) > 0
    # Frequent Directions (вариант со сжатием на σ_ℓ² при каждой вставке)
    n, ell, lam = 400, 8, 0.1
    U = haar(rng, d)[:, :3]
    A = rng.standard_normal((n, 3)) * [6.0, 4.0, 3.0] @ U.T + rng.standard_normal((n, d))
    A = unit_rows(A)
    B = np.zeros((ell, d))
    for a in A:
        B[-1] = a
        _, s, Vt = np.linalg.svd(B, full_matrices=False)
        B = np.sqrt(np.maximum(s ** 2 - s[-1] ** 2, 0.0))[:, None] * Vt
    E = A.T @ A - B.T @ B
    compare("FD: AᵀA − BᵀB ⪰ 0 (наименьшее собственное число ≥ 0)", min(np.linalg.eigvalsh(E)[0], 0.0), 0.0, atol=1e-9)
    sv = np.linalg.svd(A, compute_uv=False)
    gap = np.sum(A ** 2) - np.sum(B ** 2)
    nrm = np.linalg.eigvalsh(E)[-1]
    for kk in (0, 2, 3, 4):
        assert nrm <= gap / ell + 1e-9 and gap / ell <= np.sum(sv[kk:] ** 2) / (ell - kk) + 1e-9
    report("FD, ℓ = 8: ‖AᵀA − BᵀB‖₂, (‖A‖²_F − ‖B‖²_F)/ℓ, ‖A − A_3‖²_F/(ℓ − 3)",
           f"{nrm:.2f} ≤ {gap / ell:.2f} ≤ {np.sum(sv[3:] ** 2) / (ell - 3):.2f}")
    r = 4
    _, s, Vt = np.linalg.svd(B, full_matrices=False)
    Br = s[:r, None] * Vt[:r]
    D = lam + np.diag(A.T @ A) - np.diag(Br.T @ Br)
    compare("FD: диагональ остатка λ + diag(AᵀA − B_rᵀB_r) не меньше λ", min(D.min() - lam, 0.0), 0.0, atol=1e-9)


def check_an12_rotations_ar():
    """AR(1): κ → ((1+ρ)/(1−ρ))², после ДПФ с нормировкой мощности → (1+ρ)/(1−ρ), после ДКП → 1 + ρ; нормировка мощности
    в базисе ДПФ = предобусловливание циркулянтом T. Chan; вещественный базис Фурье с общей мощностью пары = ДПФ."""
    N = 1024
    F = dft_unitary(N)
    C = dct2_matrix(N)
    for rho in (0.5, 0.9):
        T = toeplitz(rho ** np.arange(N))
        compare(f"AR(1), ρ = {rho}, N = {N}: κ → ((1+ρ)/(1−ρ))² = {((1 + rho) / (1 - rho)) ** 2:g}", kappa(T),
                ((1 + rho) / (1 - rho)) ** 2, rtol=0.02)
        compare(f"AR(1), ρ = {rho}: ДПФ с нормировкой мощности → (1+ρ)/(1−ρ) = {(1 + rho) / (1 - rho):g}",
                power_normalized_kappa(F, T), (1 + rho) / (1 - rho), rtol=0.02)
        compare(f"AR(1), ρ = {rho}: ДКП с нормировкой мощности → 1 + ρ = {1 + rho:g}", power_normalized_kappa(C, T), 1 + rho,
                rtol=0.02)
    for rho in (0.5, 0.9, 0.99):
        k0 = ((1 + rho) / (1 - rho)) ** 2
        compare(f"ρ = {rho}: доля ДПФ в пределе ровно 0,5", share(k0, (1 + rho) / (1 - rho)), 0.5)
        compare(f"ρ = {rho}: доля ДКП в пределе 1 − ln(1+ρ)/(2 ln((1+ρ)/(1−ρ))) = "
                f"{1 - np.log(1 + rho) / (2 * np.log((1 + rho) / (1 - rho))):.3f}", share(k0, 1 + rho),
                1 - np.log(1 + rho) / (2 * np.log((1 + rho) / (1 - rho))))
    n = 64
    T = toeplitz(0.8 ** np.arange(n) * np.cos(0.4 * np.arange(n)))   # любая симметричная тёплицева
    j = np.arange(1, n)
    c = np.r_[T[0, 0], ((n - j) * T[0, j] + j * T[0, n - j]) / n]  # циркулянт T. Chan
    Cc = np.array([[c[(q - p) % n] for q in range(n)] for p in range(n)])
    Fn = dft_unitary(n)
    compare("циркулянт T. Chan = Fᴴ·diag(F T Fᴴ)·F", Cc, np.real(Fn.conj().T @ np.diag(np.diag(Fn @ T @ Fn.conj().T)) @ Fn),
            atol=1e-12)
    Wr = [np.full(n, 1 / np.sqrt(n))]
    for k in range(1, n // 2):
        Wr += [np.sqrt(2 / n) * np.cos(2 * np.pi * k * np.arange(n) / n), np.sqrt(2 / n) * np.sin(2 * np.pi * k * np.arange(n) / n)]
    Wr.append((-1.0) ** np.arange(n) / np.sqrt(n))
    Wr = np.array(Wr)
    A = Wr @ T @ Wr.T
    p = np.diag(A).copy()
    for i in range(1, n - 1, 2):
        p[i] = p[i + 1] = (A[i, i] + A[i + 1, i + 1]) / 2           # общая мощность пары cos/sin
    An = A / np.sqrt(np.outer(p, p))
    compare("вещественный базис Фурье с общей мощностью пары: κ как у комплексного ДПФ", kappa(An),
            power_normalized_kappa(Fn, T), rtol=1e-9)
    r = np.zeros(N)
    r[0], r[1] = 1.0, 1.5 / 1.56                                   # AR(2): x_t = 1,5x_{t−1} − 0,56x_{t−2} + e_t (полюса 0,8 и 0,7)
    for k in range(2, N):
        r[k] = 1.5 * r[k - 1] - 0.56 * r[k - 2]
    T = toeplitz(r)
    kT, kF, kC = kappa(T), power_normalized_kappa(F, T), power_normalized_kappa(C, T)
    report(f"AR(2), полюса 0,8 и 0,7, N = {N}: κ, после ДПФ, после ДКП (пределы 2601, 99, 2,91)",
           f"{kT:.0f}, {kF:.1f}, {kC:.3f}")
    compare("AR(2): κ → max S/min S = (3,06/0,06)² = 2601", kT, (3.06 / 0.06) ** 2, rtol=0.01)
    compare("AR(2): ДКП → 2,91 (медленная сходимость по N)", kC, 2.91, rtol=0.01)
    assert 90 < kF < 99


def check_an13_apa_window():
    """APA: S ← S + μ·Wᵀ(WWᵀ + δI)⁻¹(V_W − WS); при μ = 1, δ → 0 невязки на всех K ключах окна нулевые; K = 1 — NLMS."""
    rng = np.random.default_rng(SEED)
    d, dv = 16, 6
    S = rng.standard_normal((d, dv))
    for K_ in (1, 2, 4, 8):
        W = unit_rows(rng.standard_normal((K_, d)) + 0.5)
        Vw = rng.standard_normal((K_, dv))
        E = Vw - W @ S
        for mu in (1.0, 0.4):
            S1 = S + mu * W.T @ np.linalg.solve(W @ W.T + 1e-13 * np.eye(K_), E)
            compare(f"K = {K_}, шаг {mu}: невязки на ключах окна (1 − шаг)·E", Vw - W @ S1, (1 - mu) * E, atol=1e-7)
    k, v = W[0], Vw[0]
    compare("K = 1: APA = NLMS", S + np.outer(k, v - S.T @ k) / (k @ k), S + W[:1].T @ np.linalg.solve(W[:1] @ W[:1].T, (v - S.T @ k)[None]))


def check_an14_block_jacobi():
    """Два блока: спектр блочного Якоби 1 ± σ_i(X) и 1, X = A₁₁^{−1/2}A₁₂A₂₂^{−1/2}, κ = (1 + γ)/(1 − γ), γ = ‖X‖₂."""
    rng = np.random.default_rng(SEED)
    d = 32

    def isqrt(A):
        w, U = np.linalg.eigh(A)
        return U @ np.diag(w ** -0.5) @ U.T

    def bj(P, b):
        B = np.zeros_like(P)
        B[:b, :b], B[b:, b:] = P[:b, :b], P[b:, b:]
        return B

    for b in (12, 16):
        G = rng.standard_normal((d, d))
        A = G @ G.T + 0.3 * np.eye(d)
        X = isqrt(A[:b, :b]) @ A[:b, b:] @ isqrt(A[b:, b:])
        gam = np.linalg.svd(X, compute_uv=False)[0]
        compare(f"блоки {b} + {d - b}: κ(блочный Якоби) = (1 + γ)/(1 − γ)", precond_kappa(A, bj(A, b)), (1 + gam) / (1 - gam),
                rtol=1e-8)
    forms = (("общая составляющая 0,6", lambda: (lambda m: np.eye(d) / d + 1.5 * np.outer(m, m))(haar(rng, d)[:, 0])),
             ("4 направления κ = 30", lambda: (lambda U: np.eye(d) + 29 * U @ U.T)(haar(rng, d)[:, :4])),
             ("поворот κ = 100", lambda: (lambda Q: Q @ np.diag(geometric(d, 100.0)) @ Q.T)(haar(rng, d))))
    for name, make in forms:
        sh = []
        for _ in range(200):
            P = make()
            sh.append(share(kappa(P), precond_kappa(P, bj(P, 16))))
        report(f"два блока по 16 (272 числа), {name}: медиана доли [мин; макс]", f"{np.median(sh):.2f} [{min(sh):.2f}; {max(sh):.2f}]")


# ---------------------------------------------------------------- раздел 6: шаг от нагрузки и анизотропия
def check_an15_leverage():
    """Σ рычагов = Σσ²/(σ² + λ); для гауссовых ключей при λ = 0 рычаг g(Az; ZAᵀ) = g(z; Z);
    у единичных ключей разброс рычагов от формы зависит."""
    rng = np.random.default_rng(SEED)
    d, t, lam = 32, 320, 0.5
    K = unit_rows(rng.standard_normal((t, d)) * np.sqrt(geometric(d, 100.0)))
    P = lam * np.eye(d) + K.T @ K
    h = np.einsum("ij,ij->i", K, np.linalg.solve(P, K.T).T)
    sv = np.linalg.svd(K, compute_uv=False)
    compare("сумма рычагов = гребневые степени свободы Σσ²/(σ² + λ)", h.sum(), np.sum(sv ** 2 / (sv ** 2 + lam)))
    g_last = K[-1] @ np.linalg.solve(lam * np.eye(d) + K[:-1].T @ K[:-1], K[-1])
    compare("рычаг пары в МНК, включающем её: h = g/(1 + g), g — по прошлым парам", h[-1], g_last / (1 + g_last))
    A = rng.standard_normal((d, d)) @ np.diag(geometric(d, 100.0) ** 0.5)
    for _ in range(5):
        Z = rng.standard_normal((t, d))
        z = rng.standard_normal(d)
        X, x = Z @ A.T, A @ z
        compare("гауссовы ключи, λ = 0: рычаг не меняется от замены k → Ak", x @ np.linalg.solve(X.T @ X, x),
                z @ np.linalg.solve(Z.T @ Z, z), rtol=1e-8)

    def lever_stats(sample, reps=300):
        g = []
        for _ in range(reps):
            K = sample(t)
            g.append(K[-1] @ np.linalg.solve(K[:-1].T @ K[:-1], K[-1]))
        g = np.array(g)
        return t * g.mean(), g.std() / g.mean()

    mu = np.r_[1.0, np.zeros(d - 1)]
    forms = (("гауссовы, изотропные", lambda n: rng.standard_normal((n, d))),
             ("гауссовы, оси κ = 100", lambda n: rng.standard_normal((n, d)) * np.sqrt(geometric(d, 100.0))),
             ("единичные, изотропные", lambda n: unit_rows(rng.standard_normal((n, d)))),
             ("единичные, оси κ = 100", lambda n: unit_rows(rng.standard_normal((n, d)) * np.sqrt(geometric(d, 100.0)))),
             ("единичные, общая составляющая 0,6", lambda n: unit_rows(np.sqrt(1.5) * mu + rng.standard_normal((n, d)) / np.sqrt(d))))
    cv = {}
    for name, f in forms:
        m, cv[name] = lever_stats(f)
        report(f"t = 10d: t·E g и коэффициент вариации g, {name}", f"{m:.1f} (d·t/(t − d − 2) = {d * t / (t - d - 2):.1f}), {cv[name]:.3f}")
        assert abs(m / (d * t / (t - d - 2)) - 1) < 0.05
    assert cv["единичные, изотропные"] < 0.12 and min(cv["единичные, оси κ = 100"], cv["единичные, общая составляющая 0,6"]) > 0.2


def check_an16_fresh_keys_g():
    """Свежие изотропные единичные ключи: g_diag = Σk_j²/(λ + Σ_{i<t}k_ij²) ≈ 1/(λ + (t − 1)/d) ≈ d/t;
    точная: E kᵀ(Σ_{i≤n}k_ik_iᵀ)⁻¹k = d/(n − d − 1) для k_i ~ N(0, I/d)."""
    rng = np.random.default_rng(SEED)
    d, lam, reps = 32, 1.0, 400
    for t in (64, 128, 320):
        K = unit_rows(rng.standard_normal((reps, t, d)))
        D = lam + np.sum(K[:, :-1] ** 2, axis=1)
        g = np.sum(K[:, -1] ** 2 / D, axis=1)
        compare(f"t = {t}: E g_diag ≈ 1/(λ + (t − 1)/d) = {1 / (lam + (t - 1) / d):.4f}", g.mean(), 1 / (lam + (t - 1) / d),
                rtol=0.05)
    d, n = 16, 127
    g = []
    for _ in range(3000):
        K = rng.standard_normal((n + 1, d)) / np.sqrt(d)
        g.append(K[-1] @ np.linalg.solve(K[:-1].T @ K[:-1], K[-1]))
    compare(f"гауссовы ключи, n = {n}, d = {d}: E g = d/(n − d − 1) = {d / (n - d - 1):.4f}", np.mean(g), d / (n - d - 1), rtol=0.03)


def check_an17_repeated_dense_key():
    """Ключ с равной энергией на m координатах, записан c раз: точное g = 1/(λ + c), диагональное 1/(λ + c/m);
    множитель накопленной точности m (как у Kalman Delta Networks) делает диагональное g точным на этом ключе."""
    d, lam, c = 32, 0.5, 7
    for m in (1, 4, 32):
        k = np.zeros(d)
        k[:m] = 1 / np.sqrt(m)
        P = lam * np.eye(d) + c * np.outer(k, k)
        compare(f"m = {m}: точное g = 1/(λ + c)", k @ np.linalg.solve(P, k), 1 / (lam + c))
        compare(f"m = {m}: диагональ g = 1/(λ + c/m)", np.sum(k ** 2 / np.diag(P)), 1 / (lam + c / m))
        Pm = lam * np.eye(d) + m * c * np.outer(k, k)
        compare(f"m = {m}: с множителем точности m диагональ даёт 1/(λ + c)", np.sum(k ** 2 / np.diag(Pm)), 1 / (lam + c))
    # для произвольной P неравенства g_diag ≥ g_точн нет: P = [[1, ρ], [ρ, 1]], ρ < 0, k = (1, 1)/√2
    P, k = np.array([[1.0, -0.5], [-0.5, 1.0]]), np.array([1.0, 1.0]) / np.sqrt(2)
    g_diag, g_exact = np.sum(k ** 2 / np.diag(P)), k @ np.linalg.solve(P, k)
    assert g_diag < g_exact
    report("произвольная P: g_diag < g_точн бывает (ρ = −0,5)", f"{g_diag:.3f} < {g_exact:.3f}")


def check_an18_gain_multiplier():
    """Шаг μβg/(1 + μβg) при λ — то же правило, что шаг βg'/(1 + βg') с накопленной точностью (1/μ)·Σβkkᵀ и λ/μ."""
    rng = np.random.default_rng(SEED)
    K = unit_rows(rng.standard_normal((50, 8)) * np.arange(1, 9) ** -0.5 + 0.3)
    V = rng.standard_normal((50, 4))
    for structure in ("exact", "diag"):
        for mu in (0.25, 16.0, 256.0):
            compare(f"{structure}: μ = {mu:g} ≡ множитель точности 1/μ при λ/μ",
                    write_rule(K, V, lam=0.3, beta=0.8, structure=structure, mu=mu),
                    write_rule(K, V, lam=0.3 / mu, beta=0.8, structure=structure, prec_mult=1 / mu), atol=1e-10)


# ---------------------------------------------------------------- раздел 7: ошибка старых пар
def check_an19_old_pairs():
    """ΔS = uwᵀ меняет Σ‖e_i‖² на −2wᵀg + ‖w‖²q, g = Σ(k_iᵀu)e_i, q = Σ(k_iᵀu)²; у МНК λ = 0: g = 0; λ > 0: g = λSᵀu."""
    rng = np.random.default_rng(SEED)
    n, d, dv = 40, 12, 5
    K = unit_rows(rng.standard_normal((n, d)))
    V = rng.standard_normal((n, dv))
    for name, S in (("случайное S", rng.standard_normal((d, dv))),
                    ("МНК, λ = 0", np.linalg.solve(K.T @ K, K.T @ V)),
                    ("гребневое, λ = 0,3", np.linalg.solve(0.3 * np.eye(d) + K.T @ K, K.T @ V))):
        u, w = rng.standard_normal(d), rng.standard_normal(dv)
        E = V - K @ S
        g, q = E.T @ (K @ u), np.sum((K @ u) ** 2)
        E1 = V - K @ (S + np.outer(u, w))
        compare(f"{name}: Δ = −2wᵀg + ‖w‖²q", np.sum(E1 ** 2) - np.sum(E ** 2), -2 * w @ g + (w @ w) * q, rtol=1e-10)
        if name.startswith("МНК"):
            compare("МНК, λ = 0: g = 0, ошибка старых пар только растёт", g, np.zeros(dv), atol=1e-10)
        if name.startswith("гребневое"):
            compare("гребневое: g = λSᵀu", g, 0.3 * S.T @ u)
            compare("q + λ‖u‖² = uᵀPu — величина, которую минимизирует Д12", q + 0.3 * u @ u,
                    u @ (0.3 * np.eye(d) + K.T @ K) @ u)


def check_an20_dual_coefficients():
    """Гребневое решение в двойственной записи: S = Kᵀα, α = (G + λI)⁻¹V, G = KKᵀ. Запись пары (k, v) меняет
    коэффициенты всех старых пар: Δα_i = −c_i·rᵀ/σ, c = (G + λI)⁻¹Kk, σ = λ + kᵀk − (Kk)ᵀc = λ(1 + g), r = v − Sᵀk;
    коэффициент новой пары rᵀ/σ; в сумме ΔS = P⁻¹k·rᵀ/(1 + g) — шаг РМНК. Дельта старые коэффициенты не трогает."""
    rng = np.random.default_rng(SEED)
    n, d, dv, lam = 30, 12, 5, 0.3
    K = unit_rows(rng.standard_normal((n, d)))
    V = rng.standard_normal((n, dv))
    k, v = unit_rows(rng.standard_normal(d)), rng.standard_normal(dv)
    G = K @ K.T
    alpha = np.linalg.solve(G + lam * np.eye(n), V)
    S = K.T @ alpha
    K1, V1 = np.vstack([K, k]), np.vstack([V, v])
    alpha1 = np.linalg.solve(K1 @ K1.T + lam * np.eye(n + 1), V1)
    P = lam * np.eye(d) + K.T @ K
    g = k @ np.linalg.solve(P, k)
    r = v - S.T @ k
    c = np.linalg.solve(G + lam * np.eye(n), K @ k)
    sigma = lam + k @ k - (K @ k) @ c
    compare("σ = λ + kᵀk − (Kk)ᵀc = λ(1 + g)", sigma, lam * (1 + g))
    compare("коэффициент новой пары rᵀ/σ", alpha1[-1], r / sigma)
    compare("старые пары: Δα_i = −c_i·rᵀ/σ", alpha1[:-1] - alpha, -np.outer(c, r) / sigma)
    compare("в сумме ΔS = P⁻¹k·rᵀ/(1 + g) — шаг РМНК", K1.T @ alpha1 - S, np.outer(np.linalg.solve(P, k), r) / (1 + g))


# ---------------------------------------------------------------- раздел 8 и 10.2: эталон при почти вырожденной R
def icl_one_pass(K, Y, Minv, betas):
    """Один проход записи с постоянным шагом β по батчу последовательностей: u = k (дельта, Minv = None) или
    u = Mk/(kᵀMk). K: (B, n, d), Y: (B, n, d_v), Minv: (B, d, d). Возвращает S: (число β, B, d, d_v)."""
    B, n, d = K.shape
    S = np.zeros((len(betas), B, d, Y.shape[2]))
    for t in range(n):
        k = K[:, t]
        u = k
        if Minv is not None:
            Mk = np.einsum("bij,bj->bi", Minv, k)
            u = Mk / np.einsum("bi,bi->b", k, Mk)[:, None]
        r = Y[None, :, t] - np.einsum("sbij,bi->sbj", S, k)
        S += np.asarray(betas)[:, None, None, None] * u[None, :, :, None] * r[:, :, None, :]
    return S


def icl_risk(S, A, Rq):
    """Доля невыученного tr((S − A)ᵀRq(S − A))/tr(AᵀRqA), средняя по последовательностям, — для каждого β."""
    E = S - A[None]
    num = np.einsum("sbij,bik,sbkj->sb", E, Rq, E)
    den = np.einsum("bij,bik,bkj->b", A, Rq, A)
    return (num / den[None]).mean(axis=1)


def check_an21_singular_reference():
    """Эталон «истинная ковариация» u = R⁻¹k/(kᵀR⁻¹k) с постоянным шагом β при почти вырожденной R. Регрессия в контексте
    как в РК-А: d = 32, d_v = 64, единичные ключи, n = 320 пар, A ~ N(0, 1), σ² = 0,01; β каждого правила — лучшая на сетке
    (по тем же последовательностям); риск — в норме второго момента запросов.
    1) Ключи той же формы, что R (гауссовы, спектр 1…10⁻⁸ в случайном базисе, R — по 4096 другим ключам той же формы):
       эталон лучше дельты — сама по себе почти вырожденная R ему не мешает.
    2) Модель текста: R — второй момент всех T = 512 ключей текста вместе с парами (как Ro этапа РК-А); 16 направлений со
       спектром 1…10⁻², остальные 16 почти пусты: в них только редкие ключи (5% позиций, амплитуда 10⁻²) и фон 10⁻⁸ по
       координате; пары — первые 320 ключей, запросы — 64 из последних 128. В среднем по тексту kᵀR⁻¹k = d, у редкого
       ключа — в разы больше, и почти всё даёт слабая половина спектра R: запись по такому ключу уходит в почти пустое
       направление. Эталон хуже дельты, хотя на запросах без редкой составляющей лучше её; с R + 10⁻²·λ_max·I — лучше
       дельты на всех запросах."""
    rng = np.random.default_rng(SEED)
    d, dv, n, sig2 = 32, 64, 320, 0.01
    betas = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0])

    def rules(R):
        lmax = np.linalg.eigvalsh(R)[:, -1]
        return {"дельта": None, "эталон": np.linalg.inv(R),
                "R + 10⁻²·λ_max·I": np.linalg.inv(R + 1e-2 * lmax[:, None, None] * np.eye(d))}

    # 1) ключи той же формы, что R
    B = 32
    K, Y, A, R = [], [], [], []
    for _ in range(B):
        L = haar(rng, d) * np.sqrt(np.geomspace(1, 1e-8, d))         # Q·diag(√s)
        X = unit_rows(rng.standard_normal((n + 4096, d)) @ L.T)
        a = rng.standard_normal((d, dv))
        K.append(X[:n]); A.append(a); R.append(X[n:].T @ X[n:] / 4096)
        Y.append(X[:n] @ a + np.sqrt(sig2) * rng.standard_normal((n, dv)))
    K, Y, A, R = map(np.array, (K, Y, A, R))
    w = np.linalg.eigvalsh(R)
    best = {name: icl_risk(icl_one_pass(K, Y, M, betas), A, R).min() for name, M in rules(R).items()}
    report("ключи той же формы, что R: медиана κ(R)", f"{np.median(w[:, -1] / w[:, 0]):.1e}")
    report("  риск: дельта / эталон / R + 10⁻²·λ_max·I", " / ".join(f"{v:.4f}" for v in best.values()))
    assert best["эталон"] < best["дельта"] and best["R + 10⁻²·λ_max·I"] < best["дельта"]

    # 2) модель текста: почти пустые направления заняты редкими ключами
    B, T, nq, ds = 48, 512, 64, 16
    K, Y, A, R, Rq, Rq0, rare, g_text = [], [], [], [], [], [], [], []
    for _ in range(B):
        Q = haar(rng, d)
        Us, Uw = Q[:, :ds], Q[:, ds:]
        X = rng.standard_normal((T, ds)) * np.sqrt(np.geomspace(1, 1e-2, ds)) @ Us.T
        ev = rng.random(T) < 0.05
        j = rng.integers(0, d - ds, T)
        X[ev] += 1e-2 * rng.standard_normal(ev.sum())[:, None] * Uw[:, j[ev]].T
        X = unit_rows(X + 1e-4 * rng.standard_normal((T, d)))       # фон: дисперсия 10⁻⁸ по координате
        Ro = X.T @ X / T
        g_text.append(np.mean(np.sum(X * np.linalg.solve(Ro, X.T).T, axis=1)))
        qi = rng.choice(np.arange(T - 128, T), nq, replace=False)
        Xq, m = X[qi], ~ev[qi]
        a = rng.standard_normal((d, dv))
        K.append(X[:n]); A.append(a); R.append(Ro); rare.append(ev[:n])
        Rq.append(Xq.T @ Xq / nq); Rq0.append(Xq[m].T @ Xq[m] / m.sum())
        Y.append(X[:n] @ a + np.sqrt(sig2) * rng.standard_normal((n, dv)))
    K, Y, A, R, Rq, Rq0, rare = map(np.array, (K, Y, A, R, Rq, Rq0, rare))
    w, V = np.linalg.eigh(R)
    compare("модель текста: среднее kᵀR⁻¹k по всем ключам текста = tr(R⁻¹R) = d", np.mean(g_text), d, rtol=1e-6)
    c2 = np.einsum("bti,bij->btj", K, V) ** 2 / w[:, None, :]          # вклады собственных направлений в kᵀR⁻¹k
    g, weak = c2.sum(-1), c2[:, :, : d // 2].sum(-1) / c2.sum(-1)
    report("модель текста: медиана κ(R)", f"{np.median(w[:, -1] / w[:, 0]):.1e}")
    report("  kᵀR⁻¹k по парам, медиана: обычные / редкие ключи", f"{np.median(g[~rare]):.0f} / {np.median(g[rare]):.0f}")
    report("  доля слабой половины спектра в kᵀR⁻¹k: обычные / редкие",
           f"{np.median(weak[~rare]):.2f} / {np.median(weak[rare]):.2f}")
    res = {}
    for name, M in rules(R).items():
        S = icl_one_pass(K, Y, M, betas)
        rk = icl_risk(S, A, Rq)
        i = int(np.argmin(rk))
        res[name] = (rk[i], icl_risk(S, A, Rq0)[i], betas[i])
    report("  риск на всех запросах: дельта / эталон / R + 10⁻²·λ_max·I", " / ".join(f"{v[0]:.4f}" for v in res.values()))
    report("  риск на запросах без редкой составляющей", " / ".join(f"{v[1]:.4f}" for v in res.values()))
    report("  выбранные β", " / ".join(f"{v[2]:g}" for v in res.values()))
    assert 1e7 < np.median(w[:, -1] / w[:, 0]) < 1e9
    assert np.median(g[rare]) > 5 * np.median(g[~rare])
    assert np.median(weak[rare]) > 0.8 and np.median(weak[~rare]) < 0.4
    d0, r0, rr = res["дельта"], res["эталон"], res["R + 10⁻²·λ_max·I"]
    assert r0[0] > 1.2 * d0[0]                    # эталон хуже дельты на всех запросах
    assert r0[1] < d0[1]                          # но лучше на запросах без редкой составляющей
    assert rr[0] < 0.5 * d0[0] and rr[1] < 0.5 * d0[1]


def check_an22_nlms_mean_rate():
    """Скорость записи с постоянной M: среднее NLMS на ключах k̃ = M^{1/2}k идет по (I − βN_M)^t, N_M = E[k̃k̃ᵀ/‖k̃‖²].
    N_M совпадает с M^{1/2}RM^{1/2}/tr(MR) только при постоянной нагрузке kᵀMk."""
    rng = np.random.default_rng(SEED)
    d, beta, t_steps = 6, 0.5, 8

    def sqrtm(X, power=0.5):
        w, Q = np.linalg.eigh(X)
        return Q @ np.diag(w ** power) @ Q.T

    def n_matrix(K, M):
        Kt = K @ sqrtm(M)
        return np.einsum("ni,nj->ij", Kt, Kt / np.sum(Kt ** 2, 1, keepdims=True)) / len(K)

    # 1) Редкие ключи в своем подпространстве: 90% ключей в первых трех координатах, 10% — в последних трех
    #    (дисперсия «чужих» координат 10⁻³).
    eps = 1e-3

    def sample(n):
        rare = rng.random(n) < 0.1
        scale = np.where(rare[:, None], [np.sqrt(eps)] * 3 + [1.0] * 3, [np.sqrt(10.0)] * 3 + [np.sqrt(eps)] * 3)
        return rng.standard_normal((n, d)) * scale
    R = np.diag([0.9 * 10 + 0.1 * eps] * 3 + [0.9 * eps + 0.1 * 1.0] * 3)        # E[kkᵀ] смеси, точно
    M = np.linalg.inv(R)                                                       # эталон
    N = n_matrix(sample(400_000), M)
    C = sqrtm(M) @ R @ sqrtm(M)
    kC, kN = np.linalg.cond(C), np.linalg.cond(N)
    report("эталон M = R⁻¹: κ(M^{1/2}RM^{1/2}) / κ(N_M)", f"{kC:.3f} / {kN:.1f}")
    report("  собственные числа N_M", " ".join(f"{v:.3f}" for v in np.linalg.eigvalsh(N)))
    compare("tr N_M = 1", np.trace(N), 1.0, atol=1e-9)
    assert abs(kC - 1) < 1e-9 and 7.3 < kN < 7.7          # статья об анизотропии, приложение А: κ(N_M) = 7,5

    # 2) Среднее NLMS без шума при независимых ключах: E[e_t] = (I − βN_M)^t e_0 (оценка по 40 000 повторам).
    trials, dv = 40_000, 3
    E0 = rng.standard_normal((d, dv))
    Mh = sqrtm(M)
    E = np.repeat(E0[None], trials, 0)
    for _ in range(t_steps):
        Kt = sample(trials) @ Mh
        u = Kt / np.sum(Kt ** 2, 1, keepdims=True)
        E = E - beta * np.einsum("bi,bj,bjv->biv", Kt, u, E)
    want = np.linalg.matrix_power(np.eye(d) - beta * N, t_steps) @ E0
    rel = np.linalg.norm(E.mean(0) - want) / np.linalg.norm(want)
    report("среднее за 8 шагов против (I − βN_M)^t e₀: относительное расхождение", f"{rel:.3f}")
    assert rel < 0.03
    wrong = np.linalg.matrix_power(np.eye(d) - beta * C / np.trace(M @ R), t_steps) @ E0
    rel_wrong = np.linalg.norm(E.mean(0) - wrong) / np.linalg.norm(wrong)
    report("  то же против (I − β·M^{1/2}RM^{1/2}/tr(MR))^t e₀", f"{rel_wrong:.3f}")
    assert rel_wrong > 5 * rel

    # 3) Постоянная нагрузка: z = ±√(tr C)·u_i с вероятностью λ_i/tr C, k = M^{-1/2}z; тогда kᵀMk = tr C и N_M = C/tr C.
    A = rng.standard_normal((d, d))
    M2, R2 = A @ A.T + 0.3 * np.eye(d), np.diag(np.geomspace(1.0, 30.0, d))
    C2 = sqrtm(M2) @ R2 @ sqrtm(M2)
    lam, U = np.linalg.eigh(C2)
    idx = rng.choice(d, size=200_000, p=lam / lam.sum())
    Z = U[:, idx].T * np.sqrt(lam.sum()) * rng.choice([-1.0, 1.0], size=(200_000, 1))
    K2 = Z @ sqrtm(M2, -0.5)
    loads = np.einsum("ni,ij,nj->n", K2, M2, K2)
    compare("постоянная нагрузка: kᵀMk = tr(MR)", np.ptp(loads), 0.0, atol=1e-8)
    compare("  N_M = M^{1/2}RM^{1/2}/tr(MR) (по 200 000 ключей)", n_matrix(K2, M2), C2 / np.trace(M2 @ R2), atol=5e-3)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("check_"):
            print(name)
            f()
    print("все проверки пройдены")
