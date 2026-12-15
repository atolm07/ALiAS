"""Проверки статьи «кэш» (`papers/cache/`): утверждения, добавленные при оформлении, и сверка чисел.

Утверждения — против полного перебора наборов кэша и прямого счёта в fp64 (numpy):
  check_theorem2_thresholds              — теорема 2: пороги d + m и max(d, m);
  check_theorem2_weights_and_rank        — замечание о весах и ранге: те же пороги, r + m и max(r, m);
  check_delta_inclusive_holds_m_plus_1   — замечание о дельте с β = 1: пересекающийся кэш держит m + 1 пару;
  check_tail_law_bounds                  — закон доли хвоста: τ_m, τ_m(1 + ε(C₁)) ≤ выигрыш ≤ τ_m/(1 − Λ_m);
  check_mean_leverage_is_dof_over_t      — средний рычаг равен DoF/t;
  check_gdn_is_rls_with_scalar_precision — GDN как РМНК для затухающих целей с P⁻¹ → βI.
Числа — check_numbers: каждое число из списков ниже пересчитывается из таблиц `results/` (и констант скриптов)
и сравнивается с литералом в тексте статьи; таблицы сверяются целиком, ячейка за ячейкой.

  .venv/bin/python -m pytest papers/checks -q
"""
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "papers/cache"
RES = ROOT / "results"
LAM = 1e-3
MODELS = ["gdn-340m", "gdn-1.3b", "gdn-340m-hybrid", "deltanet-340m", "qwen3.5-0.8b"]


# ---------------------------------------------------------------------------------------------------------
# Утверждения
# ---------------------------------------------------------------------------------------------------------

def lsq_err(K, V):
    """Остаток МНК ‖(I − Π)V‖²_F (минимум по S ошибки Σ‖Sᵀk_j − v_j‖²); пустой набор — 0."""
    if len(K) == 0:
        return 0.0
    S = np.linalg.lstsq(K, V, rcond=None)[0]
    return float(((K @ S - V) ** 2).sum())


def e_excl(K, V, m):
    """E_excl(m): перебор всех наборов кэша размера min(m, n), состояние — МНК по парам вне кэша."""
    n = len(K)
    return min(lsq_err(np.delete(K, list(C), 0), np.delete(V, list(C), 0)) for C in combinations(range(n), min(m, n)))


def e_incl(K, V, m):
    """E_incl(m): состояние — МНК по всем парам, перебор всех наборов кэша размера min(m, n)."""
    S = np.linalg.lstsq(K, V, rcond=None)[0]
    r2 = ((K @ S - V) ** 2).sum(1)
    n = len(K)
    return min(float(np.delete(r2, list(C)).sum()) for C in combinations(range(n), min(m, n)))


ZERO = 1e-20                     # «ноль» для доли ошибки ‖·‖²/‖V‖² в fp64


def check_theorem2_thresholds():
    """Теорема 2: E_excl(m) = 0 ⇔ n ≤ d + m; E_incl(m) = 0 ⇔ n ≤ max(d, m) (случайные K, V)."""
    rng = np.random.default_rng(42)
    for d, m in ((3, 2), (2, 4), (4, 1), (3, 3)):
        for n in range(1, d + m + 3):
            for _ in range(3):
                K, V = rng.standard_normal((n, d)), rng.standard_normal((n, 2))
                scale = float((V ** 2).sum())
                ex, inc = e_excl(K, V, m) / scale, e_incl(K, V, m) / scale
                assert (ex < ZERO) == (n <= d + m), f"исключающий: d = {d}, m = {m}, n = {n}, доля ошибки {ex:.3g}"
                assert (inc < ZERO) == (n <= max(d, m)), f"пересекающийся: d = {d}, m = {m}, n = {n}, {inc:.3g}"


def check_theorem2_weights_and_rank():
    """Замечание: при весах ω_j > 0 пороги прежние; ключи ранга r < d в общем положении — r + m и max(r, m)."""
    rng = np.random.default_rng(43)
    for d, r, m in ((4, 2, 2), (5, 3, 1), (4, 1, 3), (3, 3, 2)):
        for n in range(1, r + m + 3):
            K = rng.standard_normal((n, r)) @ rng.standard_normal((r, d))
            V = rng.standard_normal((n, 2))
            w = np.sqrt(rng.uniform(0.1, 3.0, n))[:, None]              # взвешенный МНК = МНК по строкам √ω k, √ω v
            Kw, Vw = K * w, V * w
            scale = float((Vw ** 2).sum())
            assert (e_excl(Kw, Vw, m) / scale < ZERO) == (n <= r + m), (d, r, m, n)
            assert (e_incl(Kw, Vw, m) / scale < ZERO) == (n <= max(r, m)), (d, r, m, n)


def delta_write(K, V, beta=1.0):
    """Один проход правила дельты: S ← S + β k (v − Sᵀk)ᵀ."""
    S = np.zeros((K.shape[1], V.shape[1]))
    for k, v in zip(K, V):
        S += beta * np.outer(k, v - S.T @ k)
    return S


def check_delta_inclusive_holds_m_plus_1():
    """Замечание о дельте: при β = 1 и единичных ключах S_nᵀk_n = v_n, поэтому пересекающийся кэш из первых m пар
    с таким состоянием держит n = m + 1 пару без ошибки при любом d. МНК-состояние с лучшим кэшем при m ≥ d этого не
    может (теорема 2(б)), а при n = m + 2 не может и дельта: какую бы пару из первых m + 1 ни оставить вне кэша,
    её ошибка ненулевая."""
    rng = np.random.default_rng(44)
    for d, m in ((1, 3), (2, 2), (2, 5), (4, 4), (4, 6), (8, 3)):
        for n in (m + 1, m + 2):
            K = rng.standard_normal((n, d))
            K /= np.linalg.norm(K, axis=1, keepdims=True)
            V = rng.standard_normal((n, 3))
            scale = float((V ** 2).sum())
            err = ((K @ delta_write(K, V) - V) ** 2).sum(1) / scale     # ошибка чтения каждой пары из состояния
            assert err[-1] < ZERO, "последняя пара читается из состояния точно"
            if n == m + 1:
                if m >= d:
                    assert e_incl(K, V, m) / scale > 1e-12, "МНК-состояние держит только max(d, m) = m пар"
            else:
                assert err[:-1].min() > 1e-12, "при n = m + 2 одна из первых m + 1 пар читается с ошибкой"


def ridge(K, V, lam=LAM):
    """Гребневой МНК: решение, значение цели (с λ‖S‖²) и матрица P."""
    P = K.T @ K + lam * np.eye(K.shape[1])
    S = np.linalg.solve(P, K.T @ V)
    return S, float(((K @ S - V) ** 2).sum() + lam * (S ** 2).sum()), P


def check_tail_law_bounds():
    """Закон доли хвоста, перебором всех наборов из m пар (гребневой МНК, λ = 1e-3, n = 10, d = 3):
    (1) выигрыш лучшего пересекающегося кэша равен τ_m;
    (2) выигрыш лучшего исключающего — между τ_m(1 + ε(C₁)) и τ_m/(1 − Λ_m), Λ_m ≤ сумма m наибольших h;
    (3) состояния с кэшем (возмущённые гребневые и дельта) не превосходят лучший исключающий."""
    rng = np.random.default_rng(45)
    n, d = 10, 3
    for trial in range(6):
        K = rng.standard_normal((n, d)) * np.array([1.0, 0.5, 0.2]) ** (trial % 2)
        V = rng.standard_normal((n, 2)) + 3 * rng.standard_normal((n, 2)) * (rng.random((n, 1)) < 0.2)
        S, J, P = ridge(K, V)
        e2 = ((K @ S - V) ** 2).sum(1)
        H = K @ np.linalg.solve(P, K.T)
        h = np.diag(H)
        Kn = K / np.linalg.norm(K, axis=1, keepdims=True)
        for m in (1, 2, 3):
            subsets = list(combinations(range(n), m))
            gain_incl = max(e2[list(C)].sum() for C in subsets) / J
            J_excl = {C: ridge(np.delete(K, C, 0), np.delete(V, C, 0))[1] for C in subsets}
            gain_excl = (J - min(J_excl.values())) / J
            C1 = tuple(sorted(np.argsort(-e2)[:m]))
            tau = e2[list(C1)].sum() / J
            eps = ((J - e2[list(C1)].sum()) - J_excl[C1]) / e2[list(C1)].sum()
            Lam = max(np.linalg.eigvalsh(H[np.ix_(C, C)])[-1] for C in subsets)
            assert abs(gain_incl - tau) < 1e-12
            assert tau * (1 + eps) <= gain_excl + 1e-12 and eps >= 0
            assert gain_excl <= tau / (1 - Lam) + 1e-12
            assert Lam <= np.sort(h)[::-1][:m].sum() + 1e-12
            states = [S + 0.3 * rng.standard_normal(S.shape) for _ in range(30)]
            states.append(delta_write(Kn, V / np.linalg.norm(K, axis=1, keepdims=True)))   # та же задача, ключи нормированы
            for S2 in states:
                C = list(subsets[rng.integers(len(subsets))])
                rest = np.setdiff1d(np.arange(n), C)
                J2 = float(((K[rest] @ S2 - V[rest]) ** 2).sum() + LAM * (S2 ** 2).sum())
                assert (J - J2) / J <= gain_excl + 1e-12


def check_mean_leverage_is_dof_over_t():
    """Средний рычаг: Σ_j h_j = tr H = Σσ²/(σ² + λ) ≤ min(t, d); для единичных ключей при t ≥ 2d средний рычаг
    отличается от d/t = 1/ν меньше чем на 2%."""
    rng = np.random.default_rng(46)
    d = 16
    for t in (4, 16, 32, 64, 128):
        K = rng.standard_normal((t, d))
        K /= np.linalg.norm(K, axis=1, keepdims=True)
        P = K.T @ K + LAM * np.eye(d)
        h = np.einsum("ij,ji->i", K, np.linalg.solve(P, K.T))
        sig2 = np.linalg.svd(K, compute_uv=False) ** 2
        dof = float((sig2 / (sig2 + LAM)).sum())
        assert abs(h.sum() - dof) < 1e-9 and dof <= min(t, d) + 1e-12
        if t >= 2 * d:
            assert abs(h.mean() - d / t) < 0.02 * d / t, (t, h.mean(), d / t)


def check_gdn_is_rls_with_scalar_precision():
    """Рекурсия РМНК (a) S_t = α_tS_{t−1} + P_t⁻¹k_t(v_t − α_tS_{t−1}ᵀk_t)ᵀ, P_t = λI + Σkkᵀ, — точное гребневое решение
    для целей ρ_tj v_j; с заменой P_t⁻¹ → β_tI та же рекурсия — ровно запись GDN α_t(I − β_tk_tk_tᵀ)S_{t−1} + β_tk_tv_tᵀ."""
    rng = np.random.default_rng(47)
    T, d, dv = 40, 4, 3
    K = rng.standard_normal((T, d))
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    V = rng.standard_normal((T, dv))
    alpha, beta = rng.uniform(0.6, 1.0, T), rng.uniform(0.05, 1.0, T)
    S_rls, S_scalar, S_gdn, P = np.zeros((d, dv)), np.zeros((d, dv)), np.zeros((d, dv)), LAM * np.eye(d)
    for t in range(T):
        k, v, a, b = K[t], V[t], alpha[t], beta[t]
        P = P + np.outer(k, k)
        S_rls = a * S_rls + np.outer(np.linalg.solve(P, k), v - a * S_rls.T @ k)
        S_scalar = a * S_scalar + b * np.outer(k, v - a * S_scalar.T @ k)
        S_gdn = a * (np.eye(d) - b * np.outer(k, k)) @ S_gdn + b * np.outer(k, v)
        rho = np.array([np.prod(alpha[j + 1:t + 1]) for j in range(t + 1)])
        S_batch = np.linalg.solve(P, K[:t + 1].T @ (rho[:, None] * V[:t + 1]))
        assert np.allclose(S_rls, S_batch, rtol=0, atol=1e-9)
        assert np.allclose(S_scalar, S_gdn, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------
# Числа статьи
# ---------------------------------------------------------------------------------------------------------

def norm(s):
    """Текст LaTeX → строка для поиска чисел: без комментариев, «{,}» → «,», 3,4\\cdot10^{-3} → 3,4e-3."""
    s = re.sub(r"(?m)(?<!\\)%.*$", "", s)
    s = s.replace("{,}", ",").replace("\\%", "%").replace("\\,", "").replace("~", " ")
    s = re.sub(r"(\d+(?:,\d+)?)\\cdot\s*10\^\{(-?\d+)\}", r"\1e\2", s)
    s = re.sub(r"(?<![\d,])10\^\{(-?\d+)\}", r"1e\1", s)
    s = s.replace("\\geqslant", " ≥ ").replace("\\leqslant", " ≤ ")
    s = re.sub(r"[{}]", " ", s).replace("$", "")
    return re.sub(r"\s+", " ", s)


def text(name):
    if not (TEX / name).exists():
        pytest.skip("исходники статьи не публикуются; сверка с текстом — только в рабочей копии")
    return norm((TEX / name).read_text(encoding="utf-8"))


NUM = re.compile(r"(?<![\w.,^])[-+]?\d+(?:,\d+)?(?:e-?\d+)?(?![\d])")


def f(x, nd, sign=False):
    """Число по-русски: nd знаков после запятой, со знаком «+» для положительных, если sign."""
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",")


def fe(x, nd):
    """Запись с порядком: 3,4e-3."""
    m, e = f"{x:.{nd}e}".split("e")
    return f"{m.replace('.', ',')}e{int(e)}"


def z(s):
    """Ноль без знака: «−0,0» и «+0,0» → «0,0»."""
    return s.lstrip("+-") if re.fullmatch(r"[-+]?0(,0+)?", s) else s


def rng_(lo, hi):
    return f"{lo}--{hi}"


def table(name, label, skip, which=0):
    """Числа таблицы по строкам: тело `which`-го tabular после \\label{label}, без первых `skip` ячеек строки."""
    if not (TEX / name).exists():
        pytest.skip("исходники статьи не публикуются; сверка с текстом — только в рабочей копии")
    raw = (TEX / name).read_text(encoding="utf-8")
    at = raw.index(f"\\label{{{label}}}")
    for _ in range(which + 1):
        start = raw.index("\\midrule", at)
        end = raw.index("\\bottomrule", start)
        at = end + 1
    body = raw[start:end]
    out = []
    for row in body.split("\\\\"):
        row = re.sub(r"\\c?midrule(\([^)]*\))?(\{[^}]*\})?", "", row).strip()
        if not row:
            continue
        cells = row.split("&")[skip:]
        out.append(NUM.findall(norm(" & ".join(cells)).replace("--", " – ")))
    return out


def load():
    """Все таблицы, из которых берутся числа статьи."""
    rd = lambda p: pd.read_csv(RES / p)
    D = dict(
        dump=rd("paper_cache/dump_check.csv").set_index("model"),
        diag=rd("stage1/diag_summary.csv").set_index("model"),
        laws=rd("audit/laws.csv").set_index("model"),
        core=rd("stage1/core.csv"),
        gains=rd("stage1/rule_gains.csv"),
        lever=rd("stage1/lever_by_point.csv"),
        lev=rd("paper_cache/leverage_load.csv").set_index("load"),
        tail=rd("paper_cache/tail_shares.csv"),
        pilot=rd("audit/pilot_ci.csv"),
        toy=rd("toy_gpu/cache_rules.csv").set_index("ratio"),
        summ=rd("stage4a/summary.csv"),
        crit4=rd("stage4a/criterion.csv"),
        mem=rd("paper_cache/mqar_memory.csv").set_index("config"),
        cost=rd("paper_cache/mqar_cost.csv").set_index("config"),
        naive=rd("paper_cache/mqar_naive.csv"),
        probes=rd("paper_cache/mqar_probes.csv"),
        per_text=rd("stage2a/per_text.csv"),
        crit2=rd("stage2a/criterion.csv"),
        tokens=rd("stage2a/token_shares.csv").set_index("kind"),
        oracle=rd("explore/stage2a_oracle.csv").set_index("m"),
        rpilot=rd("paper_cache/retrofit_pilot.csv"),
        routing=rd("paper_cache/routing_block.csv"),
        bench=rd("explore/bench_split.csv"),
        lr=json.loads((RES / "stage4a/lr_choice-L1-st20000.json").read_text()),
        corpus=json.loads((RES / "stage1/corpus_short.json").read_text()),
        corpus_long=json.loads((RES / "stage1/corpus_long.json").read_text()),
    )
    return D


def gain(D, model, write, rule, base="P0", m=32):
    g = D["gains"]
    return float(g[(g.model == model) & (g.write == write) & (g.rule == rule) & (g.base == base) & (g.m == m)]
                 .gain_med_all.iloc[0])


def n90(D, config, seed):
    s = D["summ"]
    return float(s[(s.config == config) & (s.seed == seed)].N90.iloc[0])


def crit4(D, m, prefix):
    c = D["crit4"]
    return c[(c.m == m) & c.comparison.str.startswith(prefix)].iloc[0]


def acc2a(D, variant, m):
    p = D["per_text"]
    sel = (p.variant == variant) & ((p.m == m) if variant != "none" else True)
    return float(p[sel].acc.mean())


def literals(D):
    """(файл, литерал, пересчитанное значение): в файле есть литерал, и он равен пересчёту."""
    L = []
    add = lambda name, *pairs: L.extend((name, lit, val) for lit, val in pairs)

    dump, laws, core = D["dump"], D["laws"], D["core"]
    heads = int((dump.layers * dump.heads).sum())
    r2 = laws.r2_cache_head * 100
    lev_abs = (core.gain_med_loaded.abs() < 0.01)
    shift16 = float(crit4(D, 16, "п. 1")["median"])
    shift32 = float(crit4(D, 32, "п. 1")["median"])
    c4 = D["crit4"]

    def crit_med(m, needle):
        return float(c4[(c4.m == m) & c4.comparison.str.contains(needle, regex=False)]["median"].iloc[0])

    gsum_hola = {m: crit_med(m, "N90(сумма) − N90(«как HOLA»)") for m in (16, 32)}
    seeds_cols = ["seed42", "seed43", "seed44"]
    assert (c4[c4.comparison.str.contains("N90(сумма) − N90(«как HOLA»)", regex=False)][seeds_cols] > 0).all().all(), \
        "сумма со шлюзом выше «как HOLA» во всех шести парах сидов"
    ours_hola = {m: crit_med(m, "N90(наш) − N90(«как HOLA»)") for m in (16, 32)}
    ours_eq = {m: crit_med(m, "N90(GDN той же памяти) − N90(наш)") for m in (16, 32)}
    abstract_ru = [(f"{heads}", heads), (rng_(f(r2.min(), 0), f(r2.max(), 0)), None),
                   (f"{int(lev_abs.sum())} из {len(lev_abs)}", None),
                   (f"{f(shift32 / 32, 1)}m--{f(shift16 / 16, 1)}m", None),
                   (f"{f(gsum_hola[16], 1)} и {f(gsum_hola[32], 1)}", None)]
    for name in ("main.tex", "sections/01_intro.tex"):
        add(name, *[(lit, lit) for lit, _ in abstract_ru if name == "main.tex" or " из " not in lit])
    en = lambda s: s.replace(",", ".")
    add("main.tex", (f"{heads} heads", f"{heads} heads"),
        (en(rng_(f(r2.min(), 0), f(r2.max(), 0))), en(rng_(f(r2.min(), 0), f(r2.max(), 0)))),
        (f"{int(lev_abs.sum())} of {len(lev_abs)}", f"{int(lev_abs.sum())} of {len(lev_abs)}"),
        (en(f"{f(shift32 / 32, 1)}m--{f(shift16 / 16, 1)}m"), en(f"{f(shift32 / 32, 1)}m--{f(shift16 / 16, 1)}m")),
        (en(f"{f(gsum_hola[16], 1)} and {f(gsum_hola[32], 1)}"), en(f"{f(gsum_hola[16], 1)} and {f(gsum_hola[32], 1)}")))

    # раздел 3: игрушка (d = 64, m = 16: n = d + m — отношение 1,25, n = d + 2m — 1,5, n = d — 1)
    toy = D["toy"]
    src = (ROOT / "tools/cache_rules.py").read_text(encoding="utf-8")
    d_, m_, trials = map(int, re.search(r"^D, M, TRIALS = (\d+), (\d+), (\d+)", src, re.M).groups())
    add("sections/03_theory.tex", ("0,139", f(toy.loc[(d_ + m_) / d_, "incl_opt"], 3)),
        ("0,131", f(toy.loc[(d_ + 2 * m_) / d_, "excl_opt"], 3)), ("0,324", f(toy.loc[1.0, "excl"], 3)),
        ("0,601", f(toy.loc[1.0, "none"], 3)), ("0,517", f(toy.loc[1.0, "hola"], 3)),
        ("d=64", f"d={d_}"), ("m=16", f"m={m_}"), ("30 повторов", f"{trials} повторов"))

    # раздел 4
    kinds = [c["kind"] for c in D["corpus"]]
    g340 = dump.loc["gdn-340m"]
    dn = dump.loc["deltanet-340m"]
    add("sections/04_pretrained.tex",
        (f"{heads} головы", f"{heads} головы"),
        ("32 текста по 2048 токенов", f"{len(kinds)} текста по {int(g340.tokens)} токенов"),
        ("12 отрывков", f"{kinds.count('book')} отрывков"), ("10 файлов", f"{kinds.count('code')} файлов"),
        ("10 телефонных книг", f"{kinds.count('phone')} телефонных книг"),
        ("8 текстов по 8192 токена", f"{len(D['corpus_long'])} текстов по {int(dump.loc['qwen3.5-0.8b'].tokens)} токена"),
        ("3,4e-3", fe(g340.worst_rel_err, 1)), ("5e-3", fe(g340.tol, 0)),
        ("1,6e-2", fe(dn.worst_rel_err, 1)), ("2e-2", fe(dn.tol, 0)))
    oop = laws.online_over_pred_med
    tau32, gc, ex = laws.tau32_med * 100, laws.gain_cache_med * 100, laws.excl32_med
    big = ["gdn-340m", "gdn-1.3b", "gdn-340m-hybrid"]
    small = ["deltanet-340m", "qwen3.5-0.8b"]
    slope = laws.tail_slope_med
    tail = D["tail"].set_index(["model", "m"]).tau
    add("sections/04_pretrained.tex",
        ("86--97", rng_(f(r2.min(), 0), f(r2.max(), 0))),
        ("от 0,91 до 0,99", f"от {f(oop.min(), 2)} до {f(oop.max(), 2)}"),
        ("от 3,4% до 6,6%", f"от {f(tau32.min(), 1)}% до {f(tau32.max(), 1)}%"),
        ("от 3,6% до 7,3%", f"от {f(gc.min(), 1)}% до {f(gc.max(), 1)}%"),
        ("0,26--0,28", rng_(f(ex[big].min(), 2), f(ex[big].max(), 2))),
        ("0,07--0,08", rng_(f(ex[small].min(), 2), f(ex[small].max(), 2))),
        ("0,82", f(slope.drop("qwen3.5-0.8b").min(), 2)), ("0,84", f(slope.drop("qwen3.5-0.8b").max(), 2)),
        ("0,73", f(slope["qwen3.5-0.8b"], 2)),
        ("m=512 из 2048", f"m={512} из {int(D['tail'].n.iloc[0])}"),
        ("52%", f"{f(100 * tail['gdn-340m', 512], 0)}%"), ("52%", f"{f(100 * tail['deltanet-340m', 512], 0)}%"),
        ("4,8%", f"{f(100 * laws.loc['gdn-340m', 'tau32_book'], 1)}%"),
        ("6,5%", f"{f(100 * laws.loc['gdn-340m', 'tau32_code'], 1)}%"),
        ("8,4%", f"{f(100 * laws.loc['gdn-340m', 'tau32_phone'], 1)}%"))
    best = {w: [max(gain(D, mo, w, r) for r in ("P1", "P2", "I1", "I2", "I3")) * 100 for mo in MODELS]
            for w in ("delta", "rls")}
    p1 = [gain(D, mo, w, "P1") * 100 for mo in MODELS for w in ("delta", "rls")]
    i1 = [gain(D, mo, w, "I1") * 100 for mo in MODELS for w in ("delta", "rls")]
    excl_rls = [gain(D, mo, "rls", "I2", "P2") * 100 for mo in MODELS]
    still_worse = [(mo, w) for mo in MODELS for w in ("delta", "rls") if gain(D, mo, w, "I1") >= gain(D, mo, w, "I2")]
    assert still_worse == [("qwen3.5-0.8b", "delta")], f"И1 не хуже И2 только у Qwen с дельтой: {still_worse}"
    assert sum(core.loaded_frac.drop_duplicates() < 0.25) == 3, "у трёх моделей из пяти нагружено меньше четверти голов"
    ratio = [float(core[(core.model == mo) & (core.write == "delta")].M1_I2_loaded.iloc[0]
                   / core[(core.model == mo) & (core.write == "rls")].M1_I2_loaded.iloc[0]) for mo in MODELS]
    flips = core.set_index(["model", "write"]).flip_loaded * 100
    gdn_flips = flips.drop(["deltanet-340m", "qwen3.5-0.8b"], level=0)
    other_flips = flips.loc[["deltanet-340m", "qwen3.5-0.8b"]]
    add("sections/04_pretrained.tex",
        ("0,6--3,8", rng_(f(min(p1), 1), f(max(p1), 1))),
        ("6,6--13,3", rng_(f(min(best["rls"]), 1), f(max(best["rls"]), 1))),
        ("3,0--9,9", rng_(f(min(best["delta"]), 1), f(max(best["delta"]), 1))),
        ("1,6--5,5", rng_(f(min(i1), 1), f(max(i1), 1))),
        ("6,6, 11,8 и 20,3", ", ".join(f(gain(D, "gdn-340m", "rls", "I2", m=m) * 100, 1) for m in (16, 32))
         + f" и {f(gain(D, 'gdn-340m', 'rls', 'I2', m=64) * 100, 1)}"),
        ("2,8--7,4", rng_(f(min(excl_rls), 1), f(max(excl_rls), 1))),
        ("-2,29", f(gain(D, "qwen3.5-0.8b", "delta", "I2", "P2") * 100, 2)),
        ("+2,85", f(gain(D, "deltanet-340m", "delta", "I2", "P2") * 100, 2, True)),
        ("2,0--3,7", rng_(f(min(ratio), 1), f(max(ratio), 1))),
        ("+3,38", f(core[(core.model == "gdn-340m-hybrid") & (core.write == "rls")].gain_med_loaded.iloc[0] * 100, 2, True)),
        (f"{int(lev_abs.sum())} из 10", f"{int(lev_abs.sum())} из {len(lev_abs)}"),
        ("21--26", rng_(f(gdn_flips.min(), 0), f(gdn_flips.max(), 0))),
        ("3--8", rng_(f(other_flips.min(), 0), f(other_flips.max(), 0))))
    lv = D["lever"]
    lv = lv[lv.model == "gdn-340m"].set_index(["write", "load"])
    lev, laws_lev = D["lev"], laws
    add("sections/04_pretrained.tex",
        ("+26,6", f(lv.loc[("rls", 1.0), "gain_med"] * 100, 1, True)),
        ("25,0", f(lv.loc[("rls", 1.0), "ci_lo"] * 100, 1)), ("27,9", f(lv.loc[("rls", 1.0), "ci_hi"] * 100, 1)),
        ("0,0035", f(lv.loc[("rls", 1.0), "M1_I2"], 4)),
        ("+3,1", f(lv.loc[("rls", 2.0), "gain_med"] * 100, 1, True)),
        ("+0,11", f(lv.loc[("rls", 8.0), "gain_med"] * 100, 2, True)),
        ("=0,20", "=" + f(lv.loc[("rls", 8.0), "M1_I2"], 2)),
        ("-5,4", f(lv.loc[("delta", 1.0), "gain_med"] * 100, 1)),
        ("0,85, 0,49, 0,25 и 0,12", ", ".join(f(lev.loc[k, "mean_h"], 2) for k in (1, 2, 4)) + f" и {f(lev.loc[8, 'mean_h'], 2)}"),
        ("(8 текстов", f"({int(lev.texts.iloc[0])} текстов"),
        ("16,5, 10,0, 5,6 и 1,9", ", ".join(f(lev.loc[k, "gain3_2"] * 100, 1) for k in (1, 2, 4)) + f" и {f(lev.loc[8, 'gain3_2'] * 100, 1)}"),
        ("0,00--0,13", rng_(z(f(laws_lev.lev_pred_med.min() * 100, 2)), f(laws_lev.lev_pred_med.max() * 100, 2))),
        ("0,00--0,14", rng_(z(f(laws_lev.gain_lev_med.min() * 100, 2)), f(laws_lev.gain_lev_med.max() * 100, 2))))
    pl = D["pilot"].set_index(["model", "setting", "write", "rule"])
    i4 = [pl.loc[("deltanet-340m", "A", "delta", "I4"), "gain_med"], pl.loc[("gdn-340m", "a", "delta", "I4"), "gain_med"]]
    i3 = [pl.loc[(mo, s, "delta", "I3"), "gain_med"] * 100 for mo, s in (("gdn-340m", "A"), ("deltanet-340m", "A"),
                                                                        ("gdn-340m", "a"))]
    dnr = pl.loc[("deltanet-340m", "A", "rls", "I3")]
    dni4 = pl.loc[("deltanet-340m", "A", "delta", "I4")]
    add("sections/04_pretrained.tex",
        ("4--4,5", rng_(f(min(i4) * 100, 0), f(max(i4) * 100, 1))),
        ("-1,06", f(min(i3), 2)), ("+0,08", f(max(i3), 2, True)),
        ("0,3555", f(dnr.M1_base, 4)),
        ("с 0,7823 до 0,7386", f"с {f(dni4.M1_base, 4)} до {f(dni4.M1_new, 4)}"),
        ("16 головах", f"{int(dni4.heads)} головах"))

    # раздел 5
    mem, cost, nv, pr = D["mem"], D["cost"], D["naive"], D["probes"]
    seeds = (42, 43, 44)
    sh = {m: [n90(D, f"ours{m}", s) - n90(D, "gdn", s) for s in seeds] for m in (16, 32)}
    naive = nv.groupby("m").N90_naive.median()
    gsum_ours = {m: float(crit4(D, m, "п. 2")["median"]) for m in (16, 32)}
    eta = lambda c: pr[pr.config.isin(c)].eta
    null = pr[pr.config.isin(["ours16", "ours32"])].null_weight
    add("sections/05_mqar.tex",
        ("d_k=32", f"d_k={int(mem.loc['gdn', 'd_k'])}"), ("d_v=64", f"d_v={int(mem.loc['gdn', 'd_v'])}"),
        ("56 при m=16 и 80", f"{int(mem.loc['gdn_eq16', 'd_k'])} при m=16 и {int(mem.loc['gdn_eq32', 'd_k'])}"),
        ("d_kd_v=2048", f"d_kd_v={int(mem.loc['gdn', 'memory'])}"),
        ("d_k+d_v+1=97", f"d_k+d_v+1={int(cost.loc['ours16', 'unit_numbers'])}"),
        ("28,8, 21,8 и 31,5", ", ".join(f(x, 1) for x in sh[16][:2]) + f" и {f(sh[16][2], 1)}"),
        ("47,7, 39,9 и 48,3", ", ".join(f(x, 1) for x in sh[32][:2]) + f" и {f(sh[32][2], 1)}"),
        ("Медианы 28,8 и 47,7", f"Медианы {f(shift16, 1)} и {f(shift32, 1)}"),
        ("1,8m и 1,5m", f"{f(shift16 / 16, 1)}m и {f(shift32 / 32, 1)}m"),
        ("-2,7 и -2,0", f"{f(gsum_ours[16], 1)} и {f(gsum_ours[32], 1)}"),
        ("64,9, около 2d_k", f"{f(mem.loc['gdn', 'N90_med'], 1)}, около 2d_k"),
        ("+10,5 и +12,5", f"{f(gsum_hola[16], 1, True)} и {f(gsum_hola[32], 1, True)}"),
        ("8,7 и 10,4", f"{f(ours_hola[16], 1)} и {f(ours_hola[32], 1)}"),
        ("93,6 и 111,0 против 84,7 и 104,1", f"{f(mem.loc['ours16', 'N90_med'], 1)} и {f(mem.loc['ours32', 'N90_med'], 1)} "
         f"против {f(naive[16], 1)} и {f(naive[32], 1)}"),
        ("121,6 при d_k=56", f"{f(mem.loc['gdn_eq16', 'N90_med'], 1)} при d_k={int(mem.loc['gdn_eq16', 'd_k'])}"),
        ("27,4 и не меньше 49,0", f"{f(ours_eq[16], 1)} и не меньше {f(ours_eq[32], 1)}"),
        ("1,8 пары при m=16 и 1,5", f"{f(cost.loc['ours16', 'pairs_per_unit'], 1)} пары при m=16 и "
         f"{f(cost.loc['ours32', 'pairs_per_unit'], 1)}"),
        ("54 и 65 чисел", f"{f(cost.loc['ours16', 'numbers_per_pair'], 0)} и {f(cost.loc['ours32', 'numbers_per_pair'], 0)} чисел"),
        ("(64 числа) прибавляет 2,4 пары, 27 чисел", f"({int(cost.loc['gdn_eq16', 'unit_numbers'])} числа) прибавляет "
         f"{f(cost.loc['gdn_eq16', 'pairs_per_unit'], 1)} пары, {f(cost.loc['gdn_eq16', 'numbers_per_pair'], 0)} чисел"),
        ("97/64\\approx1,5", f"97/64\\approx{f(97 / 64, 1)}"),
        ("0,62--0,96", rng_(f(null.min(), 2), f(null.max(), 2))),
        ("0,14--0,22", rng_(f(eta(["gsum16", "gsum32"]).min(), 2), f(eta(["gsum16", "gsum32"]).max(), 2))),
        ("0,19--0,81", rng_(f(eta(["hola16", "hola32"]).min(), 2), f(eta(["hola16", "hola32"]).max(), 2))))

    # раздел 6
    rp = D["rpilot"]
    src2a = (ROOT / "scripts/stage2a_phone.py").read_text(encoding="utf-8")
    n_cal, n_test, test_seed = map(int, re.search(r"^N_CAL, N_TEST, TEST_SEED = (\d+), (\d+), (\d+)", src2a, re.M).groups())
    g13 = dump.loc["gdn-1.3b"]
    calib = rp[rp.kind == "calib_E"].astype({"E": int}).set_index("E")
    E = int(rp[rp.kind == "read_none"].E.iloc[0])
    rw = rp[rp.kind == "read_window"].astype({"m": int}).set_index(["read", "m"])
    none = rp[rp.kind == "read_none"].iloc[0]
    lg = rp[rp.kind == "logits_m0"].iloc[0]
    acc = {(v, m): acc2a(D, v, m) for v in ("window", "lola", "hola", "ours") for m in (32, 64)}
    a0 = acc2a(D, "none", 0)
    drop = lambda v: [100 * (a0 - acc[v, m]) for m in (32, 64)]
    nowin = drop("ours") + drop("hola")
    oh = [100 * (acc["ours", m] - acc["hola", m]) for m in (32, 64)]
    pt = D["per_text"]
    share = pt[pt.variant == "ours"].groupby("m")[["share_directory", "share_prose"]].mean() * 100
    tok = D["tokens"]
    orc = D["oracle"]
    add("sections/06_retrofit.tex",
        ("24 слоя по 8 голов, d_k=d_v=256", f"{int(g13.layers)} слоя по {int(g13.heads)} голов, "
         f"d_k=d_v={int(g13.d_k)}"),
        (f"E={E}, текст около 560 токенов", f"E={E}, текст около {int(calib.loc[E, 'tokens'])} токенов"),
        ("100 тестовых текстов (сид 2026) и 20 калибровочных", f"{n_test} тестовых текстов (сид {test_seed}) и {n_cal} калибровочных"),
        ("с 2,473 до 5,096 и 5,757", f"с {f(none.loss, 3)} до {f(rw.loc[('exact', 32), 'loss'], 3)} и "
         f"{f(rw.loc[('exact', 64), 'loss'], 3)}"),
        ("0,010 и 0", f"{f(rw.loc[('delta', 32), 'acc'], 3)} и {f(rw.loc[('delta', 64), 'acc'], 0)}"),
        ("0,390 и 0,480 против 0,530", f"{f(rw.loc[('replay', 32), 'acc'], 3)} и {f(rw.loc[('replay', 64), 'acc'], 3)} "
         f"против {f(none.acc, 3)}"),
        ("8,04e-5", fe(lg.rel_err, 2)),
        (f"E={E} (0,530)", f"E={E} ({f(calib.loc[E, 'acc'], 3)})"),
        ("E ≥ 10 точность ниже 10%", f"E ≥ {min(e for e in calib.index if calib.loc[e, 'acc'] < 0.1)} точность ниже 10%"),
        ("7--8", rng_(f(min(drop("window")), 0), f(max(drop("window")), 0))),
        ("22--24", rng_(f(min(drop("lola")), 0), f(max(drop("lola")), 0))),
        ("26--32", rng_(f(min(nowin), 0), f(max(nowin), 0))),
        ("3--4", rng_(f(min(oh), 0), f(max(oh), 0))),
        ("17,7%", f"{f(100 * tok.loc['directory', 'share'], 1)}%"),
        ("11,2% и 12,0%", f"{f(share.loc[32, 'share_directory'], 1)}% и {f(share.loc[64, 'share_directory'], 1)}%"),
        ("77--78%", rng_(f(share.share_prose.min(), 0), f(share.share_prose.max(), 0)) + "%"),
        ("0,21 при m=32 и 0,20 при m=64", f"{f(orc.loc[32, 'acc'], 2)} при m=32 и {f(orc.loc[64, 'acc'], 2)} при m=64"))
    # E выбран правилом «точность без кэша ближе всего к 50%»
    assert E == int((calib.acc - 0.5).abs().idxmin()), "правило выбора E"

    # приложение Г: маршрут и время
    r = D["routing"]
    rv = r.set_index(["model", "write", "variant"]).gain_vs_I2_med * 100
    b = D["bench"]
    ms = lambda dev, task: float(b[(b.B == 768) & (b.device == dev) & (b.task == task)].ms.iloc[0])
    rand = [rv[mo, w, "random"] for mo in ("gdn-340m", "deltanet-340m") for w in ("delta", "rls")]
    add("sections/D_routing.tex",
        ("у GDN 340M -- 12, у DeltaNet -- 24 головы", f"у GDN 340M -- {int(r[r.model == 'gdn-340m'].heads.iloc[0])}, "
         f"у DeltaNet -- {int(r[r.model == 'deltanet-340m'].heads.iloc[0])} головы"),
        ("теряет 0,3%", f"теряет {f(-rv['gdn-340m', 'rls', 'block64'], 1)}%"),
        ("теряет 0,3%", f"теряет {f(-rv['deltanet-340m', 'rls', 'block64'], 1)}%"),
        ("3--10%", rng_(f(-max(rand), 0), f(-min(rand), 0)) + "%"),
        ("2,77 мс", f"{f(ms('cuda', 'block_route'), 2)} мс"), ("10,19 мс", f"{f(ms('cuda', 'delta_chunk'), 2)} мс"),
        ("73,85 мс", f"{f(ms('cuda', 'routing'), 2)} мс"),
        ("52,2, 167,4 и 1057,5 мс", f"{f(ms('cpu', 'block_route'), 1)}, {f(ms('cpu', 'delta_chunk'), 1)} и "
         f"{f(ms('cpu', 'routing'), 1)} мс"),
        ("в 7 раз", f"в {f(ms('cuda', 'routing') / ms('cuda', 'delta_chunk'), 0)} раз"))
    assert 0.2 < ms("cuda", "block_route") / ms("cuda", "delta_chunk") < 0.3, "«около четверти»"
    return L


def tables(D):
    """(файл, метка, пропуск ячеек, номер tabular, ожидаемые числа по строкам)."""
    T = []
    dump, diag, laws, core = D["dump"], D["diag"], D["laws"], D["core"]

    nu_digits = dict(zip(MODELS, (3, 3, 3, 1, 2)))
    rows = []
    for mo in MODELS:
        L = laws.loc[mo]
        rows.append([str(int(dump.loc[mo, "d_k"])), str(int(diag.loc[mo, "heads"])), str(int(diag.loc[mo, "loaded"])),
                     f(diag.loc[mo, "kappa_med"], nu_digits[mo]), f(L.tau32_med, 3), f(L.excl32_med, 3),
                     f(L.gain_cache_med, 3), f(L.pred_cache_med, 3), f(L.r2_cache_head, 2)])
    T.append(("sections/04_pretrained.tex", "tab:models", 1, 0, rows))

    frac_digits = dict(zip(MODELS, (1, 0, 1, 0, 0)))
    rows = []
    for mo in MODELS:
        c = core[core.model == mo].set_index("write")
        row = [str(int(c.loc["delta", "loaded"])), str(int(c.loc["delta", "heads"])),
               f(100 * c.loc["delta", "loaded_frac"], frac_digits[mo])]
        for w in ("delta", "rls"):
            row += [f(100 * c.loc[w, k], 2, True) for k in ("gain_med_loaded", "ci_lo", "ci_hi")]
        row += [f(c.loc["delta", "flip_loaded"], 2), f(c.loc["rls", "flip_loaded"], 2)]
        rows.append(row)
    T.append(("sections/04_pretrained.tex", "tab:lever", 1, 0, rows))

    pl = D["pilot"].set_index(["model", "setting", "write", "rule"])
    rows = []
    for key, pd_ in ((("deltanet-340m", "A", "delta", "I4"), 3), (("gdn-340m", "a", "delta", "I4"), 3),
                     (("gdn-340m", "A", "delta", "I4"), 2)):
        p = pl.loc[key]
        rows.append([f(100 * p.gain_med, 2, True), f(100 * p.ci_lo, 2, True), f(100 * p.ci_hi, 2, True),
                     str(int(round(p.heads_won * p.heads))), str(int(p.heads)), str(int(p.texts_won)), str(int(p.texts)),
                     f(p.sign_p, pd_), f(p.M1_base, 4), f(p.M1_new, 4)])
    T.append(("sections/04_pretrained.tex", "tab:pilot", 1, 0, rows))

    mem = D["mem"]
    nv = D["naive"].groupby("m").N90_naive.median()
    n90s = lambda c: "160" if mem.loc[c, "N90_med"] >= 160 else f(mem.loc[c, "N90_med"], 1)
    rows = [[str(int(mem.loc["gdn", "memory"])), n90s("gdn")] * 2]
    for v in ("ours", "gsum", "hola"):
        rows.append([str(int(mem.loc[f"{v}16", "memory"])), n90s(f"{v}16"), str(int(mem.loc[f"{v}32", "memory"])),
                     n90s(f"{v}32")])
    rows.append([str(int(mem.loc["gdn_eq16", "memory"])), n90s("gdn_eq16"), str(int(mem.loc["gdn_eq32", "memory"])),
                 n90s("gdn_eq32")])
    rows.append([n90s("attn"), n90s("attn")])
    rows.append([f(nv[16], 1), f(nv[32], 1)])
    T.append(("sections/05_mqar.tex", "tab:mqar", 1, 0, rows))

    a0 = acc2a(D, "none", 0)
    rows = [[f(a0, 3), f(a0, 3)]]
    for v in ("window", "lola", "hola", "ours"):
        rows.append([f(acc2a(D, v, m), 3) for m in (32, 64)])
    c2 = D["crit2"]
    for other in ("window", "lola", "hola", "none"):
        row = []
        for m in (32, 64):
            c = c2[(c2.m == m) & (c2.comparison == f"наш − {other}")].iloc[0]
            row += [f(c["diff"], 3, True), f(c.ci_lo, 3, True), f(c.ci_hi, 3, True)]
        rows.append(row)
    assert (c2[c2["item"].str.startswith("п.")].passed == "нет").all(), "оба пункта критерия не выполнены"
    T.append(("sections/06_retrofit.tex", "tab:retrofit", 1, 0, rows))

    rv = D["routing"].set_index(["model", "write", "variant"]).gain_vs_I2_med * 100
    rows = [[z(f(rv[mo, w, v], 1, True)) for mo in ("gdn-340m", "deltanet-340m") for w in ("delta", "rls")]
            for v in ("P0", "P2", "arrival", "block16", "block64", "block256", "random")]
    T.append(("sections/D_routing.tex", "tab:routing", 1, 0, rows))

    rows = []
    for w in ("delta", "rls"):
        for rule in ("P1", "P2", "I1", "I2", "I3"):
            rows.append([f(100 * gain(D, mo, w, rule), 1) for mo in MODELS])
    for w in ("delta", "rls"):
        for m in (16, 64):
            rows.append([f(100 * gain(D, mo, w, "I2", m=m), 1) for mo in MODELS])
    T.append(("sections/E_tables.tex", "tab:full-rules", 2, 0, rows))

    rows = []
    for mo in MODELS:
        c = core[core.model == mo].set_index("write").M1_I2_loaded
        rows.append([f(c["delta"], 4), f(c["rls"], 4), f(c["delta"] / c["rls"], 2)])
    T.append(("sections/E_tables.tex", "tab:full-core", 1, 0, rows))

    lr = D["lr"]
    lrs = lambda x: re.sub(r"e([-+])0*(\d)", lambda mt: "e" + ("-" if mt.group(1) == "-" else "") + mt.group(2),
                           f"{x:.0e}").replace(".", ",")
    rows = []
    for cfg in ("gdn", "ours16", "ours32", "gsum16", "gsum32", "hola16", "hola32", "gdn_eq16", "gdn_eq32", "attn"):
        rows.append([lrs(lr[cfg])] + ["160" if n90(D, cfg, s) >= 160 else f(n90(D, cfg, s), 2) for s in (42, 43, 44)])
    T.append(("sections/E_tables.tex", "tab:mqar-seeds", 1, 0, rows))

    rp = D["rpilot"]
    cal = rp[rp.kind == "calib_E"].astype({"E": int}).set_index("E").sort_index()
    rows = [[str(e), f(r.acc, 3), f(r.acc_min, 2), f(r.acc_max, 2), str(int(r.tokens))] for e, r in cal.iterrows()
            if e <= 8 or e in (10, 20)]
    T.append(("sections/E_tables.tex", "tab:retrofit-pilot", 0, 0, rows))
    none = rp[rp.kind == "read_none"].iloc[0]
    rw = rp[rp.kind == "read_window"].astype({"m": int}).set_index(["read", "m"])
    rows = [[f(none.acc, 3), f(none.loss, 3)]]
    for read in ("exact", "delta", "replay"):
        for m in (32, 64):
            rows.append([str(m), f(rw.loc[(read, m), "acc"], 3), f(rw.loc[(read, m), "loss"], 3)])
    T.append(("sections/E_tables.tex", "tab:retrofit-pilot", 1, 1, rows))
    return T


def count_numbers(D):
    return len(literals(D)) + sum(len(r) for *_, rows in tables(D) for r in rows)


def check_numbers():
    """Каждое число статьи из списков `literals` и `tables` совпадает с пересчётом из `results/`."""
    D = load()
    bad = []
    cache = {}
    for name, lit, val in literals(D):
        s = cache.setdefault(name, text(name))
        if lit != val:
            bad.append(f"{name}: в тексте «{lit}», пересчёт даёт «{val}»")
        elif not re.search(r"(?<![\d,.])" + re.escape(lit) + r"(?!\d|,\d)", s):
            bad.append(f"{name}: литерала «{lit}» нет в тексте")
    for name, label, skip, which, rows in tables(D):
        got = table(name, label, skip, which)
        if got != rows:
            for i in range(max(len(got), len(rows))):
                g = got[i] if i < len(got) else None
                e = rows[i] if i < len(rows) else None
                if g != e:
                    bad.append(f"{name}, {label}, строка {i + 1}: в тексте {g}, пересчёт {e}")
    n = count_numbers(D)
    repro = text("sections/G_repro.tex")
    if f"число сверяемых записей -- {n}." not in repro:
        bad.append(f"G_repro.tex: число сверяемых чисел — {n}")
    assert not bad, "\n".join(bad)
