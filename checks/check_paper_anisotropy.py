"""Проверки статьи «анизотропия ключей и правило записи» (papers/anisotropy).

Утверждения, которых нет в других файлах checks/:
  Н1 — пересчёт порога «0,7 по шкале эталона» в долю пути до РМНК (раздел о настоящих ключах);
  Н3 — память структур в таблице структур и в таблице MQAR;
  Н5 — при постоянной β важно только λ' = λ/β: диагональ, Д15 и точная P⁻¹;
  Н7 — формулы приложения «Реализация» против пошаговой рекурсии в fp64: несимметричная WY-форма,
       направление Д15 по формуле Шермана — Моррисона, блочный РМНК (Холецкий; множитель T; матрица Грама с нуля);
  Н8 — шаг от нагрузки с диагональю (раздел 4.3): свежие изотропные ключи и повтор плотного ключа.
Сверка с таблицами:
  check_derived — числа results/paper_anisotropy/derived.csv против исходных таблиц;
  check_numbers — числа текста статьи против сводок results/ (округление «половина вверх»).
Всё на процессоре, сид 42. Запуск: .venv/bin/python -m pytest checks/check_paper_anisotropy.py
"""
import csv
import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers/anisotropy"
RES = ROOT / "results"
SEED = 42


# ====================================================================== общие помощники
def rd(x, nd):
    """Округление «как в тексте»: половина вверх по десятичной записи числа; десятичная запятая."""
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace(".", ",")


def sg(x, nd):
    """Со знаком: +0,005, −0,00 для малого отрицательного."""
    x = float(x)
    return ("-" if x < 0 else "+") + rd(abs(x), nd)


def sig3(x):
    """Три значащие цифры, от 100 — целое (таблица замера)."""
    x = float(x)
    return rd(x, 0 if x >= 100 else 1 if x >= 10 else 2 if x >= 1 else 3)


def num(s):
    return float(s.strip().rstrip("%").replace(",", ".").replace("−", "-"))


def tex(name):
    """Текст файла статьи без комментариев и разметки чисел: {,} → «,», ~ → пробел, $ убраны."""
    if not (PAPER / name).exists():
        pytest.skip("исходники статьи не публикуются; сверка с текстом — только в рабочей копии")
    t = (PAPER / name).read_text(encoding="utf-8")
    t = re.sub(r"(?<!\\)%.*", "", t)
    for a, b in (("{,}", ","), ("~", " "), ("\\%", "%"), ("$", ""), ("---", "–"), ("--", "–"), ("—", "–"), ("\\,", " "),
                 ("\\quad", " "), ("\\\\", " "), ("ё", "е"), ("Ё", "Е")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t)


def rows(path):
    with open(RES / path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def md_rows(text, first, ncells=None):
    """Строки markdown-таблиц с первой ячейкой first (и числом ячеек ncells, если задано)."""
    out = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == first and (ncells is None or len(cells) == ncells):
            out.append(cells)
    return out


def find_key(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def derived():
    return {r["key"]: float(r["value"]) for r in rows("paper_anisotropy/derived.csv")}


def close(a, b, rel=1e-9, abs_=1e-12):
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


# ====================================================================== Н1: порог шкалы РМНК
FAMILIES = ("common-0.6", "axes-100", "strong-4-30")


def check_n1_threshold_rescaling():
    D = derived()
    thr = [D[f"threshold_07_{f}"] for f in FAMILIES]
    for f, t in zip(FAMILIES, thr):
        assert close(t, 0.7 * D[f"truecov_frls_{f}"])
    assert [rd(t, 2) for t in thr] == ["0,29", "0,38", "0,32"]
    assert rd(max(thr), 2) == "0,38"                      # взят верхний край
    lo, hi = 0.31, 0.38                                    # записанный до запуска диапазон «примерно 0,31–0,38»
    assert lo - 0.02 <= min(thr) and rd(max(thr), 2) == rd(hi, 2)


# ====================================================================== Н3: память структур
def memory(struct, d, dv=64, r=4, K=4):
    return {"diag": d, "dlr1": 2 * d + 1, "groups": (r + 1) * d + r, "dct": d, "dft": d // 2 + 1,
            "apa": K * (d + dv), "exact": d * (d + 1) // 2}[struct]


def check_n3_memory_formulas():
    t = tex("sections/02_rule.tex")
    labels = {"diag": "диагональ &", "dlr1": "Д15: диагональ + ранг 1 по среднему &",
              "groups": "диагональ остатка + ранг r=4 на ходу &", "dct": "ДКП + диагональ &",
              "dft": "ДПФ + диагональ &", "apa": "окно K=4 (APA) &", "exact": "точная P^{-1}, РМНК &"}
    # столбец «формула» таблицы структур: запись в статье и та же формула в числах (r = 4, K = 4, d_v = 64)
    formula = {"diag": ("d_k", lambda d: d), "dlr1": ("2d_k+1", lambda d: 2 * d + 1),
               "groups": ("(r+1)d_k+r", lambda d: (4 + 1) * d + 4), "dct": ("d_k", lambda d: d),
               "dft": ("d_k/2+1", lambda d: d // 2 + 1), "apa": ("K(d_k+d_v)", lambda d: 4 * (d + 64)),
               "exact": ("d_k(d_k+1)/2", lambda d: d * (d + 1) // 2)}
    for s, lab in labels.items():
        f_tex, f_num = formula[s]
        assert all(f_num(d) == memory(s, d) for d in (16, 32, 64, 128, 256)), s
        assert f"{lab} {f_tex} & {memory(s, 32)} & {memory(s, 128)}" in t, s
    # MQAR: состояние d_k·d_v = 32·64 плюс память структуры
    mem = {r["config"]: int(r["memory"]) for r in rows("precond_mqar2/summary.csv")}
    assert mem["delta"] == 32 * 64
    assert mem["diag_s"] == 32 * 64 + memory("diag", 32)
    assert mem["dlr1_s"] == 32 * 64 + memory("dlr1", 32)
    mem1 = {r["rule"]: int(r["memory"]) for r in rows("precond_mqar/summary.csv")}
    assert mem1["rls"] == 32 * 64 + memory("exact", 32)
    assert memory("dlr1", 128) == 257                       # слой на ключах DeltaNet


# ====================================================================== Н5: важно только λ/β
def run_rule(K, V, beta, lam, mu, struct):
    d = K.shape[1]
    S = np.zeros((d, V.shape[1]))
    a, b, w, P = np.zeros(d), np.zeros(d), 0.0, lam * np.eye(d)
    for k, v in zip(K, V):
        if struct == "diag":
            Minv = np.diag(lam + b)
        elif struct == "dlr1":
            Minv = lam * np.eye(d) + (np.diag(b - a * a / w) + np.outer(a, a) / w if w > 0 else 0)
        else:
            Minv = P
        Mk = np.linalg.solve(Minv, k)
        g = k @ Mk
        s = mu * beta * g / (1 + mu * beta * g)
        S = S + s * np.outer(Mk / g, v - S.T @ k)
        a, b, w, P = a + beta * k, b + beta * k * k, w + beta, P + beta * np.outer(k, k)
    return S


def check_n5_lambda_over_beta():
    g = np.random.default_rng(SEED)
    K = g.standard_normal((40, 8)) * np.linspace(0.3, 2.0, 8) + 0.8
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    V = g.standard_normal((40, 3))
    for struct in ("diag", "dlr1", "exact"):
        for mu in (1.0, 4.0):
            S1 = run_rule(K, V, 0.3, 0.03, mu, struct)      # λ' = 0,1
            S2 = run_rule(K, V, 0.9, 0.09, mu, struct)      # λ' = 0,1
            S3 = run_rule(K, V, 0.9, 0.03, mu, struct)      # λ' другое
            assert np.allclose(S1, S2, rtol=1e-10, atol=1e-12), struct
            assert not np.allclose(S1, S3, rtol=1e-6, atol=1e-8), struct


# ====================================================================== Н7: формулы приложения «Реализация»
def rls_steps(K, V, beta, Q, S0, P0inv):
    """Взвешенный РМНК по шагам: S ← S + s·u·rᵀ, u = P⁻¹k/g, s = βg/(1+βg)."""
    S, Pi, Ss, Z, U, St = S0.copy(), P0inv.copy(), [], [], [], []
    for k, v, b, q in zip(K, V, beta, Q):
        g = k @ Pi @ k
        U.append(Pi @ k / g)
        St.append(b * g / (1 + b * g))
        S = S + St[-1] * np.outer(U[-1], v - S.T @ k)
        Pi = Pi - b * np.outer(Pi @ k, Pi @ k) / (1 + b * g)
        Ss.append(S.copy())
        Z.append(q @ S)
    return np.array(Ss), np.array(Z), Pi, np.array(U), np.array(St)


def check_n7_asym_wy_block():
    g = np.random.default_rng(SEED)
    C, d, dv = 16, 6, 3
    K, Q, U = (g.standard_normal((C, d)) for _ in range(3))
    U *= 0.3
    V, S0 = g.standard_normal((C, dv)), g.standard_normal((d, dv))
    S, Z = S0.copy(), []
    for k, u, v, q in zip(K, U, V, Q):
        S = S + np.outer(u, v - S.T @ k)
        Z.append(q @ S)
    R = np.linalg.solve(np.eye(C) + np.tril(K @ U.T, -1), V - K @ S0)
    assert np.allclose(S0 + U.T @ R, S, atol=1e-10)
    assert np.allclose(Q @ S0 + np.tril(Q @ U.T) @ R, np.array(Z), atol=1e-10)


def check_n7_dlr1_sherman_morrison():
    g = np.random.default_rng(SEED)
    d = 10
    K = g.standard_normal((30, d)) + 1.5
    beta = g.uniform(0.2, 1.0, 30)
    a, b, w = (beta[:, None] * K).sum(0), (beta[:, None] * K * K).sum(0), beta.sum()
    lam, k = 0.05, g.standard_normal(d)
    direct = np.linalg.solve(lam * np.eye(d) + np.diag(b - a * a / w) + np.outer(a, a) / w, k)
    D = lam + b - a * a / w
    sm = k / D - (a / D) * (a @ (k / D)) / (w + a @ (a / D))
    assert np.allclose(direct, sm, rtol=1e-10)


def check_n7_block_rls():
    g = np.random.default_rng(SEED)
    C, d, dv, lam = 12, 5, 3, 0.1
    K, Q = g.standard_normal((2 * C, d)), g.standard_normal((2 * C, d))
    V = g.standard_normal((2 * C, dv))
    beta = g.uniform(0.3, 1.0, 2 * C)
    # первый блок по шагам даёт S₀ и P₀⁻¹ второго блока
    Ss, Z, Pi, _, _ = rls_steps(K, V, beta, Q, np.zeros((d, dv)), np.eye(d) / lam)
    S0, P0inv = Ss[C - 1], rls_steps(K[:C], V[:C], beta[:C], Q[:C], np.zeros((d, dv)), np.eye(d) / lam)[2]
    k2, v2, q2, b2 = K[C:], V[C:], Q[C:], beta[C:]
    Kt, Vt = np.sqrt(b2)[:, None] * k2, np.sqrt(b2)[:, None] * v2
    # блок через Холецкого
    L = np.linalg.cholesky(np.eye(C) + Kt @ P0inv @ Kt.T)
    E = np.linalg.solve(L, Vt - Kt @ S0)
    W = P0inv @ Kt.T @ np.linalg.inv(L).T
    for t in range(1, C + 1):
        assert np.allclose(S0 + W[:, :t] @ E[:t], Ss[C + t - 1], atol=1e-10)
    assert np.allclose(q2 @ S0 + np.tril(q2 @ W) @ E, Z[C:], atol=1e-10)
    assert np.allclose(P0inv - W @ W.T, Pi, atol=1e-10)
    # множитель T, T Tᵀ = P⁻¹
    T0 = np.linalg.cholesky(P0inv)
    X = Kt @ T0
    L2 = np.linalg.cholesky(np.eye(C) + X @ X.T)
    W2 = T0 @ np.linalg.solve(L2, X).T
    T1 = T0 - W2 @ np.linalg.solve(L2 + np.eye(C), X)
    assert np.allclose(W2, W, atol=1e-10)
    assert np.allclose(T1 @ T1.T, Pi, atol=1e-10)


def check_n7_gram_cholesky_from_scratch():
    g = np.random.default_rng(SEED)
    C, d, lam = 10, 6, 0.2
    K, V, Q = g.standard_normal((C, d)), g.standard_normal((C, 2)), g.standard_normal((C, d))
    beta = g.uniform(0.3, 1.0, C)
    _, _, _, U, St = rls_steps(K, V, beta, Q, np.zeros((d, 2)), np.eye(d) / lam)
    Kt = np.sqrt(beta)[:, None] * K
    L = np.linalg.cholesky(lam * np.eye(C) + Kt @ Kt.T)
    H = np.linalg.solve(L, Kt)
    for t in range(C):
        u = H[t] / (K[t] @ H[t])
        assert np.allclose(u, U[t], rtol=1e-9, atol=1e-11)
        assert math.isclose(1 - lam / L[t, t] ** 2, St[t], rel_tol=1e-9)


# ====================================================================== Н8: шаг от нагрузки с диагональю (раздел 4.3)
def check_n8_fresh_keys_step():
    """Свежие изотропные единичные ключи: s_t ≈ μd_k/(μd_k + λ'd_k + t − 1); расхождение ≤ 0,05, с t = d_k — ≤ 4%."""
    g = np.random.default_rng(SEED)
    d, T, R = 32, 2000, 200
    t = np.arange(1, T + 1)
    for beta, lam, mu in ((1.0, 1e-3, 1.0), (0.5, 0.02, 4.0), (0.8, 0.1, 16.0)):
        K = g.standard_normal((R, T, d))
        K /= np.linalg.norm(K, axis=2, keepdims=True)
        D = lam + beta * np.concatenate([np.zeros((R, 1, d)), np.cumsum(K**2, 1)[:, :-1]], 1)
        bg = beta * (K**2 / D).sum(2)
        s = (mu * bg / (1 + mu * bg)).mean(0)
        f = mu * d / (mu * d + lam / beta * d + t - 1)
        assert np.all(np.abs(s - f) < 0.05)                          # с первых токенов
        assert np.all(np.abs(s[d - 1:] / f[d - 1:] - 1) < 0.04)      # с t = d_k


def check_n8_repeated_dense_key_step():
    """Плотный ключ на m координатах, c записей: точная нагрузка μ/(μ+λ'+c), диагональ μm/(μm+λ'm+c)."""
    d = 32
    for beta, lam, mu, m, c in ((1.0, 1e-3, 1.0, 32, 10), (0.5, 0.02, 2.0, 8, 50), (0.9, 0.3, 0.25, 16, 3)):
        lp, k = lam / beta, np.zeros(d)
        k[:m] = 1 / np.sqrt(m)
        bgd = beta * (k**2 / (lam + beta * c * k**2)).sum()
        bgf = beta * k @ np.linalg.solve(lam * np.eye(d) + beta * c * np.outer(k, k), k)
        assert math.isclose(mu * bgd / (1 + mu * bgd), mu * m / (mu * m + lp * m + c), rel_tol=1e-12)
        assert math.isclose(mu * bgf / (1 + mu * bgf), mu / (mu + lp + c), rel_tol=1e-12)


# ====================================================================== производные числа
def check_derived():
    D = derived()
    B = {(int(r["B"]), r["device"], r["task"]): float(r["ms"]) for r in rows("explore/bench_split.csv")}
    for n in (16, 768):
        q = lambda a, b: B[(n, "cuda", a)] / B[(n, "cuda", b)]
        assert close(D[f"bench_rls_over_delta_B{n}"], q("rls_chunk", "delta_chunk"), rel=1e-6)
        assert close(D[f"bench_qr_over_rls_B{n}"], q("rls_chunk_qr", "rls_chunk"), rel=1e-6)
        assert close(D[f"bench_cg10_over_rls_B{n}"], q("cg10", "rls_chunk"), rel=1e-6)
    for model in ("deltanet-340m", "qwen3.5-0.8b", "gdn-340m"):
        H = [r for r in rows(f"icl_regression/real_{model}_heads.csv") if r["order"] == "исходный порядок"]
        assert len(H) == D[f"keys_{model}_heads"]
        for col, key in (("mean_share", "mean_share"), ("axial", "axial"), ("conc1", "conc1"), ("conc4", "conc4"),
                         ("kappa", "kappa")):
            assert close(float(np.median([float(r[col]) for r in H])), D[f"keys_{model}_{key}"], rel=1e-9), (model, col)
    m2 = rows("precond_mqar2/summary.csv")
    for cfg, key in (("delta", "mqar2_delta_n90_median"), ("diag_s", "mqar2_diag_s_n90_median"),
                     ("dlr1_s", "mqar2_dlr1_s_n90_median")):
        assert close(float(np.median([float(r["N90"]) for r in m2 if r["config"] == cfg])), D[key], rel=1e-9)
    lm = {r["metric"]: int(r["tokens"]) for r in rows("lm_small/criterion.csv") if r["rule"] == "diag_s"}
    assert close(lm["повторы с редкой парой (М1)"] / lm["все токены (М2)"], D["lm_rare_tokens_share"], rel=1e-3)


# ====================================================================== числа текста
class Need:
    """Собирает строки, которых нет в тексте; падает один раз со списком всех расхождений."""

    def __init__(self):
        self.n, self.bad, self.cache = 0, [], {}

    def __call__(self, name, s):
        if name not in self.cache:
            self.cache[name] = tex(name)
        self.n += 1
        s = s.replace("—", "–").replace("ё", "е").replace("Ё", "Е")   # тире в статье короткое, буквы «ё» в ней нет
        if s not in self.cache[name]:
            self.bad.append(f"{name}: нет «{s}»")


def numbers_trained_real(need):
    """Опыт на ключах DeltaNet (раздел 6.4) и его строки в аннотациях."""
    S = "sections/06d_trained_real.tex"
    C = rows("icl_trained_real_log/criterion.csv")
    for c in C:
        need(S, f"{rd(c['ratio'], 3)} [{rd(c['ratio_lo'], 3)}; {rd(c['ratio_hi'], 3)}]")
        need(S, f"{rd(c['share'], 3)} [{rd(c['share_lo'], 3)}; {rd(c['share_hi'], 3)}]")
        need(S, f"{rd(100 * float(c['heads_better']), 0)}%")
        need(S, f"{rd(c['risk_delta'], 4)} / {rd(c['risk_dlr1'], 4)}")
        need(S, rd(c["room"], 2))
    ratios, shares = [float(c["ratio"]) for c in C], [float(c["share"]) for c in C]
    need(S, f"медиана отношения {rd(min(ratios), 3)}–{rd(max(ratios), 3)}")
    hb = sorted(int(rd(100 * float(c["heads_better"]), 0)) for c in C)
    need(S, f"выигрыш у {hb[0]}–{hb[-1]}% голов")
    need(S, f"доля пути {rd(np.median(shares), 3)} при пороге")
    need(S, f"Риск РМНК {rd(C[0]['risk_rls'], 4)}")
    need("sections/00_abstract_ru.tex", f"медиана по головам {rd(np.median(ratios), 2)}")
    need("sections/00_abstract_en.tex", f"median over heads {rd(np.median(ratios), 2).replace(',', '.')}")
    # опорные значения без обучения (первый запуск)
    ref = json.loads((RES / "icl_trained_real/reference.json").read_text(encoding="utf-8"))
    tm, s0, ns = find_key(ref, "test_mean"), find_key(ref, "s0"), find_key(ref, "need_share")
    need(S, f"(\\beta=0,5) {rd(tm['delta'], 4)}")
    need(S, f"Д15 — {rd(tm['dlr1'], 4)}")
    need(S, f"s^0={rd(s0, 3)}")
    need(S, f"s^0/2={rd(ns, 3)}")
    need(S, f"средний риск {rd(C[0]['risk_dlr1'], 4)} против {rd(tm['dlr1'], 4)}")
    md = (RES / "icl_trained_real_log/summary.md").read_text(encoding="utf-8")
    assert "медиана по головам 0,235" in md
    need(S, "Д15 / дельта 0,235")
    first, log = md_rows(md, "средний квадрат"), md_rows(md, "ln MSE")
    # первый запуск упомянут в разделе одной фразой, его К1 — в приложении с протоколами
    need("appendix/e_protocols.tex", f"остановлен на К1 ({rd(np.median([num(x[4]) for x in first]), 2)} при пределе 1,2)")
    need(S, " & ".join(x[4] for x in log))
    drops = [num(c[5]) for c in md_rows(md, "РК-В", 6) if c[5].endswith("%")]
    need(S, f"{rd(min(drops), 2)}–{rd(max(drops), 2)}%")
    learned = md_rows(md, "Д15", 9)
    for c in learned:
        need(S, f"{c[6]}; {c[3]}")
    need(S, f"\\lambda'\\approx{rd(np.median([num(c[6]) for c in learned]), 3)} и \\mu\\approx"
            f"{rd(np.median([num(c[3]) for c in learned]), 1)}")
    extra = [c for c in md_rows(md, "42", 5) + md_rows(md, "43", 5) + md_rows(md, "44", 5)]
    nd2, shuf = [num(c[1]) for c in extra], [num(c[3].split(" ")[0]) for c in extra]
    need(S, f"при n/d_k=2 — {rd(min(nd2), 3)}–{rd(max(nd2), 3)}")
    need(S, f"вперемешку отношение {rd(min(shuf), 3)}–{rd(max(shuf), 3)}")
    rho = {c[0]: c[1] for c in (md_rows(md, "концентрация в 4 направлениях") + md_rows(md, "концентрация в 1 направлении")
                                + md_rows(md, "доля общей составляющей"))}
    need(S, f"ранговая корреляция {rho['концентрация в 4 направлениях']}")
    need(S, f"в одном ({rho['концентрация в 1 направлении']})")
    need(S, f"составляющей ({rho['доля общей составляющей']})")
    mix = rows("icl_trained_real_log/mix.csv")
    med = lambda fam, col: rd(np.median([float(r[col]) for r in mix if r["family"] == fam]), 3)
    fams = ("axes-100", "common-0.6", "strong-4-30")
    need(S, "Д15 / дельта & " + " & ".join(med(f, "ratio") for f in fams))
    need(S, "доля пути до РМНК & " + " & ".join(med(f, "share") for f in fams))
    lr = json.loads((RES / "icl_trained_real_log/lr_choice.json").read_text(encoding="utf-8"))
    assert lr["real/delta"]["lr"] == 0.003 and lr["real/dlr1"]["lr"] == 0.001
    assert lr["real/dlr1"]["val"]["0.0003"] > lr["real/dlr1"]["val"]["0.001"]
    need(S, "Д15, 10^{-3}, на нижнем краю сетки")


def numbers_implementation(need):
    A = "appendix/c_implementation.tex"
    B = {(int(r["B"]), r["device"], r["task"]): float(r["ms"]) for r in rows("explore/bench_split.csv")}
    for task in ("delta_chunk", "rls_chunk", "rls_chunk_qr", "cg10", "cg30"):
        need(A, " & ".join(sig3(B[(n, dev, task)]) for n in (16, 768) for dev in ("cuda", "cpu")))
    q = lambda a, b, n: rd(B[(n, "cuda", a)] / B[(n, "cuda", b)], 1)
    need(A, f"в {q('rls_chunk', 'delta_chunk', 16)} раза при B=16 и в {q('rls_chunk', 'delta_chunk', 768)} раза при B=768")
    need(A, f"в {q('rls_chunk_qr', 'rls_chunk', 16)} и {q('rls_chunk_qr', 'rls_chunk', 768)} раза")
    need(A, f"в {q('cg10', 'rls_chunk', 16)} и {q('cg10', 'rls_chunk', 768)} раза")
    acc = rows("paper_anisotropy/block_rls_accuracy.csv")[0]
    need(A, f"{acc['sequences']} последовательностей по {acc['tokens']} токенов ({acc['blocks']} chunks подряд), d_k={acc['d']}")
    need(A, f"выход {rd(float(acc['err_output']) / 1e-5, 1)}\\cdot10^{{-5}}, состояние "
            f"{rd(float(acc['err_state']) / 1e-5, 1)}\\cdot10^{{-5}}, P^{{-1}} — {rd(float(acc['err_pinv']) / 1e-6, 1)}\\cdot10^{{-6}}")

    def k3(path):
        R = rows(path)
        grads = [float(r[c]) for r in R for c in ("q", "k", "v", "β", "log λ", "log μ") if r[c] not in ("nan", "")]
        return rd(max(float(r["выход"]) for r in R) / 1e-3, 1), rd(max(grads) / 1e-3, 1)
    o, g = k3("icl_trained_v2/k3.csv")
    need(A, f"не больше чем на {o}\\cdot10^{{-3}}, градиенты — на {g}\\cdot10^{{-3}}")
    o, g = k3("icl_trained_real/k3.csv")
    need(A, f"d_k=128 — {o}\\cdot10^{{-3}} и {g}\\cdot10^{{-3}}")


def numbers_reference_and_real(need):
    G, B6 = "appendix/d_tables.tex", "sections/06b_real.tex"
    for r in rows("paper_anisotropy/reference_summary.csv"):
        room = f"{rd(r['room_median'], 2)} [{rd(r['room_lo'], 2)}; {rd(r['room_hi'], 2)}]"
        need(G, f"{room} & {rd(100 * float(r['heads_room_gt1']), 0)}% & {rd(r['risk_delta_median'], 4)} / "
                f"{rd(r['risk_reference_median'], 4)} & {rd(r['beta_delta_median'], 1)} / {rd(r['beta_reference_median'], 1)}")
        need(G, f"у {r['beta_on_edge_heads']} голов")
        need(B6, room)
    share = {(r["model"], r["order"]): r for r in rows("paper_anisotropy/real_share.csv")}
    for (model, order), r in share.items():
        need(B6, f"{rd(r['share_median'], 2)} [{rd(r['share_lo'], 2)}; {rd(r['share_hi'], 2)}]")
    orig = {m: r for (m, o), r in share.items() if o == "исходный порядок"}
    models = ("deltanet-340m", "qwen3.5-0.8b", "gdn-340m")
    need(B6, " & ".join(f"{rd(100 * float(orig[m]['heads_ge_038']), 0)}%" for m in models))
    need(B6, "geqslant0,7 & " + " & ".join(f"{rd(100 * float(orig[m]['heads_ge_07']), 0)}%" for m in models))
    best = {m: [r[f"best_n{n}_s0.01"] for r in rows(f"icl_regression/real_{m}_heads.csv") if r["order"] == "исходный порядок"]
            for m, n in (("deltanet-340m", 10), ("qwen3.5-0.8b", 10), ("gdn-340m", 6))}
    need(B6, "подбор выбрал Д15 & " + " & ".join(f"{rd(100 * best[m].count('dlr1') / len(best[m]), 0)}%" for m in models))
    need(B6, f"медиана запаса — {rd(orig['deltanet-340m']['delta_over_rls_median'], 1)} у DeltaNet, "
             f"{rd(orig['qwen3.5-0.8b']['delta_over_rls_median'], 1)} у Qwen и {rd(orig['gdn-340m']['delta_over_rls_median'], 1)} у GDN")
    struct = [("диагональ", "diag"), ("Д15", "dlr1"), ("диагональ остатка + ранг 4 на ходу", "stream4"),
              ("диагональ + ранг 4, оракул", "oracle4"), ("диагональ + ранг 8, Frequent Directions", "fd8"),
              ("ДКП + диагональ", "dct"), ("окно K=4", "apa4"), ("РМНК", "rls")]
    nds = {"deltanet-340m": 10, "qwen3.5-0.8b": 10, "gdn-340m": 6}
    H = {m: [r for r in rows(f"icl_regression/real_{m}_heads.csv") if r["order"] == "исходный порядок"] for m in models}
    for lab, s in struct:
        cells = []
        for m in models:
            ratio = np.nanmedian([float(r[f"ratio_{s}_n{nds[m]}_s0.01"]) for r in H[m]])
            fr = np.nanmedian([float(r[f"frls_{s}_n{nds[m]}_s0.01"]) for r in H[m]])
            cells.append(f"{rd(ratio, 3)} / {'1' if s == 'rls' else rd(fr, 2)}")
        need(B6, f"{lab} & " + " & ".join(cells))
    D = derived()
    need(B6, "эталон проходит " + "; ".join(rd(D[f"truecov_frls_{f}"], 2) for f in FAMILIES[:2])
         + f" и {rd(D['truecov_frls_' + FAMILIES[2]], 2)} пути до РМНК")
    need(B6, "пересчёт даёт " + "; ".join(rd(D[f"threshold_07_{f}"], 2) for f in FAMILIES[:2])
         + f" и {rd(D['threshold_07_' + FAMILIES[2]], 2)}")
    need("sections/03_two_parts.tex",
         f"от {rd(D['truecov_frls_min_n10'], 2)} до {rd(D['truecov_frls_max_n10'], 2)} пути до РМНК при n/d_k=10 "
         f"(медиана {rd(D['truecov_frls_median_n10'], 2)}), от {rd(D['truecov_frls_min_n4'], 2)} до "
         f"{rd(D['truecov_frls_max_n4'], 2)} при n/d_k=4 (медиана {rd(D['truecov_frls_median_n4'], 2)}) и от "
         f"{rd(D['truecov_frls_min_n2'], 2)} до {rd(D['truecov_frls_max_n2'], 2)} при n/d_k=2")
    ru, en = "sections/00_abstract_ru.tex", "sections/00_abstract_en.tex"
    need(ru, rd(orig["deltanet-340m"]["share_median"], 2))
    need(en, rd(orig["deltanet-340m"]["share_median"], 2).replace(",", "."))


def numbers_keys(need):
    K, G = "sections/05_keys.tex", "appendix/d_tables.tex"
    labels = {"deltanet-340m": "DeltaNet 340M (128, 192)", "qwen3.5-0.8b": "Qwen3.5-0.8B (128, 288)",
              "gdn-340m": "GDN 340M (256, 96)"}
    for model, lab in labels.items():
        H = [r for r in rows(f"icl_regression/real_{model}_heads.csv") if r["order"] == "исходный порядок"]
        med = lambda c: float(np.median([float(r[c]) for r in H]))
        kap = med("kappa")
        e = int(math.floor(math.log10(kap)))
        n5 = sum(float(r["mean_share"]) > 0.5 for r in H)
        n9 = sum(float(r["mean_share"]) > 0.9 for r in H)
        need(K, f"{lab} & {rd(med('mean_share'), 2)} & {rd(med('axial'), 2)} & {rd(med('conc1'), 2)} & "
                f"{rd(med('conc4'), 2)} & {rd(kap / 10 ** e, 1)}\\cdot10^{{{e}}} & {n5} & {n9}")
    D = derived()
    need(K, f"у {int(D['deltanet_common_q_gt07'])} головы DeltaNet из 192")
    need(K, f"медиана {rd(D['deltanet_common_q_median'], 2)}")
    names = {"deltanet-340m": "DeltaNet 340M", "qwen3.5-0.8b": "Qwen3.5-0.8B", "gdn-340m": "GDN 340M"}
    for r in rows("explore/step_dumps.csv"):
        cells = []
        for col in ("diag", "dlr1", "full", "dlr1_s", "rls"):
            s = r[col].replace("%", "").replace(".", ",")
            need(G, s)
            cells.append(s.split(" ")[0].lstrip("+") + "%")
        order = [cells[0], cells[1], cells[2], cells[4], cells[3]]       # диагональ, Д15, направление, РМНК, Д15 + шаг
        need(K, f"{names[r['model']]} & " + " & ".join(order) + f" & {r['dlr1_s_share_of_rls'].replace('.', ',')}")


def numbers_mqar(need):
    E, G = "sections/06e_mqar.tex", "appendix/d_tables.tex"
    for path, key, tfile, configs in (("precond_mqar2/summary.csv", "config", E, ("delta", "diag_s", "dlr1_s")),
                                      ("precond_mqar/summary.csv", "rule", G, ("delta", "dlr1", "diag_s", "dlr1_s", "rls"))):
        R = rows(path)
        for cfg in configs:
            sel = sorted((r for r in R if r[key] == cfg), key=lambda r: int(r["seed"]))
            assert len(sel) == 3, (path, cfg)
            v = [float(r["N90"]) for r in sel]
            need(tfile, f"{sel[0]['memory']} & {' / '.join(rd(x, 1) for x in v)} & {rd(np.median(v), 1)}")
    c2 = rows("precond_mqar2/criterion.csv")
    main = c2[0]
    need(E, "разности " + ", ".join(sg(num(x), 1) for x in main["diffs"].split()))
    need(E, f"p={rd(main['sign_p'], 3)}")
    need(E, f"+{rd(100 * float(main['median_rel']), 0)}%")
    need(E, f"на {rd(main['median'], 1)} пары больше дельты")
    need(E, f"Одна диагональ с шагом даёт {sg(c2[1]['median'], 1)}")
    c1 = rows("precond_mqar/criterion.csv")
    need(E, f"({sg(c1[0]['median'], 1)})")
    need(E, "(" + ", ".join(sg(c1[1][f"seed{s}"], 1) for s in (42, 43, 44)) + " в первом счёте)")
    need(E, f"на {rd(c1[4]['median'], 1)} больше дельты и на {rd(c1[5]['median'], 1)} больше Д15 с шагом")
    D = derived()
    need(E, f"{rd(D['mqar2_delta_n90_median'], 1)} вместо {rd(D['mqar_delta_n90_median'], 1)}")


def numbers_language(need):
    F = "sections/06f_language.tex"
    pz = {r["comparison"]: r for r in rows("precond_deltanet/criterion.csv")}
    for rule in ("dlr1", "diag", "full"):
        a, l = pz[f"{rule} − delta"], pz[f"{rule} / delta − 1"]
        need(F, f"{sg(a['value'], 3)} [{sg(a['ci_lo'], 3)}; {sg(a['ci_hi'], 3)}] & {sg(100 * float(l['value']), 1)}% "
                f"[{sg(100 * float(l['ci_lo']), 1)}; {sg(100 * float(l['ci_hi']), 1)}]")
    pd_ = {r["metric"]: r for r in rows("precond_finetune/criterion.csv")}
    a, l = pd_["точность"], pd_["потери PG-19"]
    need(F, f"{sg(a['value'], 3)} [{sg(a['ci_lo'], 3)}; {sg(a['ci_hi'], 3)}] & {sg(100 * float(l['value']), 2)}% "
            f"[{sg(100 * float(l['ci_lo']), 2)}; {sg(100 * float(l['ci_hi']), 2)}]")
    lm = {(r["rule"], r["metric"]): r for r in rows("lm_small/criterion.csv")}
    for rule in ("diag_s", "diag_sf", "dlr1_sf"):
        m1, m2 = lm[(rule, "повторы с редкой парой (М1)")], lm[(rule, "все токены (М2)")]
        cell = lambda r: (f"{sg(100 * float(r['rel_diff']), 2)}% [{sg(100 * float(r['ci_lo']), 2)}; "
                          f"{sg(100 * float(r['ci_hi']), 2)}]")
        need(F, f"{cell(m1)} & {cell(m2)}")
    D = derived()
    need("sections/08_discussion.tex", f"{rd(100 * D['lm_rare_tokens_share'], 2)}% токенов")


def numbers_trained_synth(need):
    T, D = "sections/06c_trained.tex", derived()
    g = {f: rd(D[f"trained_gain_{f}"], 1) for f in ("axes-100", "strong-4-30", "common-0.6")}
    s = {f: rd(D[f"trained_share_{f}"], 2) for f in ("axes-100", "strong-4-30", "common-0.6")}
    need(T, f"в {g['axes-100']} раза на осях, в {g['strong-4-30']} раза на 4 направлениях и в {g['common-0.6']} раза")
    need(T, f"{s['axes-100']}; {s['strong-4-30']} и {s['common-0.6']} пути до РМНК")
    lo, hi = min(D[f"trained_gain_{f}"] for f in g), max(D[f"trained_gain_{f}"] for f in g)
    need("sections/00_abstract_ru.tex", f"{rd(lo, 1)}–{rd(hi, 1)} раза")
    need("sections/00_abstract_en.tex", f"{rd(lo, 1)}–{rd(hi, 1)} times".replace(",", "."))
    need("sections/09_conclusion.tex", f"{rd(lo, 1)}–{rd(hi, 1)} раза")


def check_numbers():
    need = Need()
    for part in (numbers_trained_real, numbers_implementation, numbers_reference_and_real, numbers_keys, numbers_mqar,
                 numbers_language, numbers_trained_synth):
        part(need)
    assert not need.bad, f"{len(need.bad)} из {need.n} чисел не найдены:\n" + "\n".join(need.bad)
    assert need.n >= 100
