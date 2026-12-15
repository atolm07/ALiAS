"""Регрессия в контексте без обучения (этап РК-А): форма анизотропии ключей × дешёвое правило записи.

Одна последовательность — одна задача: ключи x_i ∈ R^d единичной длины, значения y_i = Aᵀx_i + ε_i, A ∈ R^{d×d_v} с
элементами N(0, 1), ε_i ~ N(0, σ²I). Состояние S ∈ R^{d×d_v} (в начале 0) пишется правилом

    r_t = y_t − S_{t−1}ᵀk_t,   S_t = S_{t−1} + s_t u_t r_tᵀ   (k_t = x_t),

риск — доля невыученного tr((S − A)ᵀR(S − A)) / tr(AᵀRA), R = E[xxᵀ].

Правила записи. P_t = λI + Σ_{i<t} β k_i k_iᵀ, M ≈ P_t⁻¹, g = kᵀMk. Значимо только λ' = λ/β: направление Mk/g от β не
зависит, а шаг от нагрузки μβg/(1 + μβg) = μh/(1 + μh), где h = kᵀM'k и M' ≈ (λ'I + Σ_{i<t} k_i k_iᵀ)⁻¹. Поэтому ниже P и g
всюду в единицах β, а сетки — по β (постоянный шаг), λ' и μ. Клетки «направление × шаг»:
    dir  — u = Mk/g, шаг β («только направление»);
    step — u = k, шаг μg/(1 + μg) («только шаг»);
    full — u = Mk/g, шаг μg/(1 + μg) («полное правило»; при μ = 1 и точной M — РМНК с регуляризацией λ').
Дельта — u = k, шаг β. Ориентир «истинная ковариация» — u = R⁻¹k/(kᵀR⁻¹k), шаг β. Окно APA из K последних пар:
S_t = S_{t−1} + β X_t (X_tᵀX_t + δI)⁻¹ (Y_t − X_tᵀS_{t−1}), X_t = [k_t, …, k_{t−K+1}].

Структуры M (STRUCTS): exact — точная P⁻¹; diag — диагональ; dlr1 — диагональ + ранг 1 по среднему (Д15); dct, dft —
диагональ мощности в базисе ДКП-II и в вещественном базисе Фурье (у пары cos/sin общая мощность); {oracle, sample, groups,
fd}{r} — диагональ остатка + ранг r (Д16). Направления ранговой части: главные истинной R (оракул), главные накопленной P
(точные выборочные), средние по группам (онлайн k-средних), Frequent Directions (отброшенная масса уходит в диагональ).
Диагональ остатка — диагональ (Σkkᵀ − ранговая часть), она считается точно по Σk².

Счёт. u_t и s_t зависят только от ключей, поэтому считаются заранее в fp64, а сама запись идёт в ядре Triton (`scan`):
состояние лежит в регистрах, шаги идут подряд. Значения — два блока столбцов: y = Aᵀx без шума и шум единичной дисперсии;
один проход даёт риск при любом σ: S = S_A + σ S_ε. Снимки состояния после n = нагрузка·d пар дают все нагрузки сразу.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:                                   # без Triton работает только эталонная рекурсия `scan_reference`
    triton = None

F64 = torch.float64
D_KEY, D_VAL = 32, 64
NOISES = (0.01, 0.1)                                  # σ²
LOADS = (2, 4, 10)                                    # n/d
N_REF = 4096                                          # ключей для R на синтетике
N_QUERY, QUERY_TAIL = 256, 512                        # настоящие ключи: запросы — из последних 512 токенов
N_TUNE, N_TEST, GEN_BLOCK = 512, 2048, 256
SEED, BOOT = 42, 1000
GOOD_ROOM = 1.5                                       # ячейка годится для критерия при запасе не меньше 1,5

# Сетки подбора — фиксированы в коде до счёта на тестовых последовательностях.
BETAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6)
LAMS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)      # λ' = λ/β
MUS = (0.25, 1.0, 4.0, 16.0, 64.0, 256.0)
DELTAS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
WINDOWS = (2, 4, 8)
RANKS = (1, 2, 4, 8)
METHODS = ("oracle", "sample", "groups", "fd")
STRUCTS = ("exact", "diag", "dlr1", "dct", "dft") + tuple(f"{m}{r}" for m in METHODS for r in RANKS)
FULL_2X2 = ("exact", "diag", "dlr1", "dct", "groups4", "fd4")      # полные 2×2; у остальных — клетки dir и full

FAMILIES = {                                          # имя → (вид, параметр)
    "iso": ("iso", None),
    "common-0.3": ("common", 0.3), "common-0.6": ("common", 0.6), "common-0.9": ("common", 0.9),
    "axes-10": ("axes", 10.0), "axes-100": ("axes", 100.0),
    "strong-2-30": ("strong", (2, 30.0)), "strong-2-100": ("strong", (2, 100.0)),
    "strong-4-30": ("strong", (4, 30.0)), "strong-4-100": ("strong", (4, 100.0)),
    "rot-10": ("rot", 10.0), "rot-100": ("rot", 100.0),
    "mix": ("mix", None),
    "ar1-0.9": ("ar1", 0.9), "ar1-0.99": ("ar1", 0.99), "ar2-real": ("ar2r", None), "ar2-narrow": ("ar2n", None),
}
FAMILY_RU = {
    "iso": "изотропное", "common-0.3": "общая составляющая 0,3", "common-0.6": "общая составляющая 0,6",
    "common-0.9": "общая составляющая 0,9", "axes-10": "по осям κ = 10", "axes-100": "по осям κ = 100",
    "strong-2-30": "2 направления κ = 30", "strong-2-100": "2 направления κ = 100",
    "strong-4-30": "4 направления κ = 30", "strong-4-100": "4 направления κ = 100",
    "rot-10": "поворот κ = 10", "rot-100": "поворот κ = 100", "mix": "смесь",
    "ar1-0.9": "окна AR(1) ρ = 0,9", "ar1-0.99": "окна AR(1) ρ = 0,99", "ar2-real": "окна AR(2), вещественные корни",
    "ar2-narrow": "окна AR(2), узкополосный",
}
METHOD_RU = {"oracle": "оракул", "sample": "точные выборочные", "groups": "средние по группам", "fd": "Frequent Directions"}
CELL_RU = {"—": "—", "dir": "только направление", "step": "только шаг", "full": "полное"}


def rule_ru(rule: str) -> str:
    """Русское имя правила или структуры."""
    fixed = {"delta": "дельта", "truecov": "истинная ковариация", "rls": "РМНК", "exact": "точная P",
             "diag": "диагональ", "dlr1": "диагональ + ранг 1 по среднему", "dct": "ДКП + диагональ",
             "dft": "ДПФ + диагональ", "stream4": "диагональ + ранг 4 на ходу"}
    if rule in fixed:
        return fixed[rule]
    if rule.startswith("apa"):
        return f"окно K = {rule[3:]}"
    m = rule.rstrip("0123456789")
    return f"диагональ + ранг {rule[len(m):]}, {METHOD_RU[m]}"


def memory(rule: str, d: int, dv: int = D_VAL) -> float:
    """Память правила сверх состояния d×d_v, чисел (у ориентира «истинная ковариация» — NaN: он знает R)."""
    if rule == "delta":
        return 0
    if rule == "truecov":
        return math.nan
    if rule in ("exact", "rls"):
        return d * (d + 1) // 2
    if rule in ("diag", "dct"):
        return d
    if rule == "dft":
        return d // 2 + 1
    if rule == "dlr1":
        return 2 * d + 1
    if rule.startswith("apa"):
        return int(rule[3:]) * (d + dv)
    m = rule.rstrip("0123456789")
    r = int(rule[len(m):])
    return {"oracle": (r + 1) * d + r * (r + 1) // 2, "sample": d * (d + 1) // 2,
            "groups": (r + 1) * d + r, "fd": (r + 1) * d}[m]


# ---------------------------------------------------------------------------------------------------------------------
# Конфигурации правил
# ---------------------------------------------------------------------------------------------------------------------

class Cfg(NamedTuple):
    rule: str                     # delta, truecov, имя структуры или apaK
    cell: str                     # «—», dir, step, full
    lam: float | None = None      # λ' = λ/β
    beta: float | None = None
    mu: float | None = None
    delta: float | None = None


def cells_of(struct: str) -> tuple[str, ...]:
    return ("dir", "step", "full") if struct in FULL_2X2 else ("dir", "full")


def units(real: bool = False) -> list[str]:
    """Узлы счёта: base (дельта и истинная ковариация), структуры M, окна APA. На настоящих ключах нет `sample`:
    собственные векторы накопленной P при d = 128–256 на каждом шаге не по силам (≈ 10⁷ разложений)."""
    return (["base"] + [s for s in STRUCTS if not (real and s.startswith("sample"))]
            + [f"apa{k}" for k in WINDOWS])


def unit_configs(unit: str) -> list[Cfg]:
    if unit == "base":
        return [Cfg("delta", "—", beta=b) for b in BETAS] + [Cfg("truecov", "—", beta=b) for b in BETAS]
    if unit.startswith("apa"):
        return [Cfg(unit, "—", beta=b, delta=dl) for dl in DELTAS for b in BETAS]
    out = [Cfg(unit, "dir", lam=lm, beta=b) for lm in LAMS for b in BETAS]
    if "step" in cells_of(unit):
        out += [Cfg(unit, "step", lam=lm, mu=m) for lm in LAMS for m in MUS]
    return out + [Cfg(unit, "full", lam=lm, mu=m) for lm in LAMS for m in MUS]


def rule_cells(real: bool = False) -> list[tuple[str, str]]:
    """Все пары (правило, клетка), для которых подбираются гиперпараметры; rls — клетка full точной P при μ = 1."""
    out = [("delta", "—"), ("truecov", "—"), ("rls", "—")]
    for s in STRUCTS:
        if not (real and s.startswith("sample")):
            out += [(s, c) for c in cells_of(s)]
    return out + [(f"apa{k}", "—") for k in WINDOWS]


def cfg_rule_cells(c: Cfg) -> list[tuple[str, str]]:
    """В каких парах (правило, клетка) участвует конфигурация."""
    out = [(c.rule, c.cell)]
    if c.rule == "exact" and c.cell == "full" and c.mu == 1.0:
        out.append(("rls", "—"))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Семейства ключей
# ---------------------------------------------------------------------------------------------------------------------

def unit_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def _haar(n: int, d: int, gen, device) -> torch.Tensor:
    """n случайных поворотов d×d (мера Хаара)."""
    q, r = torch.linalg.qr(torch.randn(n, d, d, generator=gen, device=device, dtype=F64))
    return q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)


def _gauss_params(kind: str, par, n: int, d: int, gen, device):
    """x = L z + m, z ~ N(0, I): L [n, d, d], m [n, d] — свои у каждой последовательности."""
    eye = torch.eye(d, dtype=F64, device=device).expand(n, d, d)
    zero = torch.zeros(n, d, dtype=F64, device=device)
    if kind == "iso":
        return eye, zero
    if kind == "common":                              # a·μ + ξ, ξ ~ N(0, I/d), a² = p/(1 − p)
        mu = unit_rows(torch.randn(n, d, generator=gen, device=device, dtype=F64))
        return eye / math.sqrt(d), math.sqrt(par / (1 - par)) * mu
    if kind == "strong":                              # N(0, I + (κ − 1) Σ uuᵀ)
        r0, kap = par
        u = _haar(n, d, gen, device)[:, :, :r0]
        return torch.linalg.cholesky(eye + (kap - 1) * u @ u.transpose(1, 2)), zero
    kap = 10.0 if kind == "mix" else par
    s = torch.logspace(0, -math.log10(kap), d, dtype=F64, device=device)       # от 1 до 1/κ
    perm = torch.argsort(torch.rand(n, d, generator=gen, device=device), dim=1)
    sp = s[perm]
    if kind == "axes":
        return torch.diag_embed(sp.sqrt()), zero
    if kind == "rot":
        return _haar(n, d, gen, device) @ torch.diag_embed(sp.sqrt()), zero
    if kind == "mix":                                 # оси κ = 10 + 4 направления (10 × среднее по осям) + среднее 50%
        u = _haar(n, d, gen, device)[:, :, :4]
        c = torch.diag_embed(sp) + 10 * s.mean() * u @ u.transpose(1, 2)
        mu = unit_rows(torch.randn(n, d, generator=gen, device=device, dtype=F64))
        a = torch.diagonal(c, dim1=-2, dim2=-1).sum(-1).sqrt()
        return torch.linalg.cholesky(c), a[:, None] * mu
    raise ValueError(kind)


def _ar_coefs(kind: str, par, n: int, gen, device):
    """Коэффициенты z_t = a1 z_{t−1} + a2 z_{t−2} + e_t, свои у каждой последовательности."""
    rnd = lambda: torch.rand(n, generator=gen, device=device, dtype=F64)
    if kind == "ar1":
        return torch.full((n,), par, dtype=F64, device=device), torch.zeros(n, dtype=F64, device=device)
    if kind == "ar2r":                                # вещественные корни из U(0,5; 0,95)
        r1, r2 = 0.5 + 0.45 * rnd(), 0.5 + 0.45 * rnd()
        return r1 + r2, -r1 * r2
    if kind == "ar2n":                                # корни 0,95·e^{±iθ}, θ ~ U(0,3; 2,8)
        th = 0.3 + 2.5 * rnd()
        return 2 * 0.95 * torch.cos(th), torch.full((n,), -0.95 ** 2, dtype=F64, device=device)
    raise ValueError(kind)


def _ar_series(a1: torch.Tensor, a2: torch.Tensor, length: int, gen) -> torch.Tensor:
    """Стационарный ряд AR(2) с первого значения: (z_{−1}, z_0) из стационарного распределения. → [..., length]."""
    g0 = (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1 ** 2))
    g1 = a1 * g0 / (1 - a2)
    e = torch.randn(*a1.shape, length + 1, generator=gen, device=a1.device, dtype=F64)
    z0 = g0.sqrt() * e[..., 0]
    prev2 = g1 / g0 * z0 + (g0 - g1 ** 2 / g0).sqrt() * e[..., 1]
    out, prev = [z0], z0
    for t in range(1, length):
        z = a1 * prev + a2 * prev2 + e[..., t + 1]
        out.append(z)
        prev2, prev = prev, z
    return torch.stack(out, -1)


def make_data(X: torch.Tensor, R: torch.Tensor, Ro: torch.Tensor, A: torch.Tensor, Z: torch.Tensor, **extra) -> dict:
    """Последовательности: X — ключи пар [B, n, d], R — для риска, Ro — для ориентира и оракула, A [B, d, d_v],
    Z — шум единичной дисперсии [B, n, d_v]. Значения V = [XA | Z]."""
    return {"X": X, "R": R, "Ro": Ro, "A": A, "V": torch.cat([X @ A, Z], -1), **extra}


def synth_block(fam: str, block: int, d: int = D_KEY, T: int | None = None, n: int = GEN_BLOCK, n_ref: int = N_REF,
                device="cuda") -> dict:
    """Блок из n последовательностей семейства. Генератор свой у каждого (семейства, блока), сид от 42: блоки 0–1 —
    подбор (512), 2–9 — отчёт (2048)."""
    T = T or LOADS[-1] * d
    fi = list(FAMILIES).index(fam)
    gen = torch.Generator(device=device).manual_seed(SEED * 1_000_003 + fi * 10_007 + block)
    kind, par = FAMILIES[fam]
    if kind.startswith("ar"):
        a1, a2 = _ar_coefs(kind, par, n, gen, device)
        X = _ar_series(a1, a2, T + d - 1, gen).unfold(1, d, 1)                  # скользящие окна одного ряда
        Xr = _ar_series(a1[:, None].expand(n, n_ref), a2[:, None].expand(n, n_ref), d, gen)   # независимые окна
    else:
        L, m = _gauss_params(kind, par, n, d, gen, device)
        X = torch.randn(n, T, d, generator=gen, device=device, dtype=F64) @ L.transpose(1, 2) + m[:, None]
        Xr = torch.randn(n, n_ref, d, generator=gen, device=device, dtype=F64) @ L.transpose(1, 2) + m[:, None]
    X, Xr = unit_rows(X), unit_rows(Xr)
    R = Xr.transpose(1, 2) @ Xr / n_ref
    A = torch.randn(n, d, D_VAL, generator=gen, device=device, dtype=F64)
    Z = torch.randn(n, T, D_VAL, generator=gen, device=device, dtype=F64)
    return make_data(X, R, R, A, Z, diag=key_diagnostics(Xr))


def key_diagnostics(K: torch.Tensor) -> dict[str, np.ndarray]:
    """Диагностики формы по ключам [B, n, d] единичной длины: доля общей составляющей ‖k̄‖², осевость
    ‖diag C‖²_F/‖C‖²_F (C — ковариация), концентрация в 1 и 4 главных направлениях C, κ второго момента R — по его
    ненулевой части спектра (собственные числа выше 10⁻¹⁰·λ_max)."""
    m = K.mean(1)
    Kc = K - m[:, None]
    C = Kc.transpose(1, 2) @ Kc / K.shape[1]
    ev = torch.linalg.eigvalsh(C).flip(-1)
    evr = torch.linalg.eigvalsh(K.transpose(1, 2) @ K / K.shape[1])
    out = {"mean_share": (m * m).sum(-1),
           "axial": (torch.diagonal(C, dim1=-2, dim2=-1) ** 2).sum(-1) / (C ** 2).sum((-2, -1)),
           "conc1": ev[:, 0] / ev.sum(-1), "conc4": ev[:, :4].sum(-1) / ev.sum(-1),
           "kappa": evr[:, -1] / torch.where(evr > 1e-10 * evr[:, -1:], evr, torch.inf).min(-1).values}
    return {k: v.cpu().numpy() for k, v in out.items()}


def real_block(k_layer, heads, texts, n_pairs: int, seed: int, shuffle: bool = False, device="cuda") -> dict:
    """Настоящие ключи слоя (выгрузка [тексты, токены, головы, d], fp16): последовательности (голова, текст) в порядке
    «голова, затем текст». Пары — первые n_pairs ключей текста (shuffle: те же ключи и тот же шум в случайном порядке),
    запросы для риска — N_QUERY случайных из последних QUERY_TAIL токенов, Ro — второй момент ключей головы по всему
    тексту. A и шум — от сида, головы и текста (одни и те же с перемешиванием и без, при любой группировке голов)."""
    T_text, d = k_layer.shape[1], k_layer.shape[3]
    assert n_pairs <= T_text - QUERY_TAIL
    qpos = [T_text - QUERY_TAIL + np.random.default_rng(SEED + t).choice(QUERY_TAIL, N_QUERY, replace=False)
            for t in texts]
    perms = [np.random.default_rng(SEED + 1000 + t).permutation(n_pairs) for t in texts]
    X, R, Ro, diag = [], [], [], []
    for h in heads:
        kh = unit_rows(torch.from_numpy(np.ascontiguousarray(k_layer[texts, :, h])).to(device, F64))  # [n_t, T, d]
        Ro.append(kh.transpose(1, 2) @ kh / T_text)
        q = torch.stack([kh[i, p] for i, p in enumerate(qpos)])
        R.append(q.transpose(1, 2) @ q / N_QUERY)
        x = kh[:, :n_pairs]
        if shuffle:
            x = torch.stack([x[i, p] for i, p in enumerate(perms)])
        X.append(x)
        diag.append(key_diagnostics(kh))
    A, Z = [], []
    for h in heads:                                       # свой генератор у каждой (головы, текста)
        for t in texts:
            gen = torch.Generator(device=device).manual_seed(seed + 7919 * h + 104_729 * t)
            A.append(torch.randn(d, D_VAL, generator=gen, device=device, dtype=F64))
            z = torch.randn(n_pairs, D_VAL, generator=gen, device=device, dtype=F64)
            Z.append(z[perms[texts.index(t)]] if shuffle else z)
    A, Z = torch.stack(A), torch.stack(Z)
    diag = {k: np.concatenate([dd[k] for dd in diag]) for k in diag[0]}
    return make_data(torch.cat(X), torch.cat(R), torch.cat(Ro), A, Z, diag=diag)


# ---------------------------------------------------------------------------------------------------------------------
# Структуры M: Mk для всех шагов (M ≈ P_t⁻¹ по ключам до t, P в единицах β)
# ---------------------------------------------------------------------------------------------------------------------

def _past(x: torch.Tensor) -> torch.Tensor:
    """Σ_{i<t} x_i по оси 1."""
    return torch.cumsum(x, 1) - x


def dct_basis(d: int, device="cpu") -> torch.Tensor:
    """Ортонормированный базис ДКП-II: столбцы — базисные векторы."""
    n = torch.arange(d, dtype=F64, device=device)
    B = torch.cos(math.pi * (2 * n[:, None] + 1) * n[None, :] / (2 * d)) * math.sqrt(2 / d)
    B[:, 0] /= math.sqrt(2)
    return B


def dft_basis(d: int, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Вещественный ортонормированный базис Фурье (d чётное): постоянная, пары cos/sin частот 1…d/2−1, частота d/2.
    Второй выход — номер частоты у каждого столбца (у пары общая мощность)."""
    n = torch.arange(d, dtype=F64, device=device)
    cols, freq = [torch.full((d,), 1 / math.sqrt(d), dtype=F64, device=device)], [0]
    for f in range(1, d // 2):
        cols += [math.sqrt(2 / d) * torch.cos(2 * math.pi * f * n / d), math.sqrt(2 / d) * torch.sin(2 * math.pi * f * n / d)]
        freq += [f, f]
    cols.append(torch.cos(math.pi * n) / math.sqrt(d))
    freq.append(d // 2)
    return torch.stack(cols, 1), torch.tensor(freq, device=device)


def woodbury(k: torch.Tensor, s2: torch.Tensor, F: torch.Tensor, lams) -> torch.Tensor:
    """(D + F Fᵀ)⁻¹k для всех λ' сразу при D = λ' + max(s2 − diag(F Fᵀ), 0) — диагональ остатка после вычета ранговой
    части F Fᵀ. k, s2: [B, t, d]; F: [B, t, d, r]; lams: [NL] → [NL, B, t, d]. Формула Вудбери:
    (D + FFᵀ)⁻¹ = D⁻¹ − D⁻¹F (I + FᵀD⁻¹F)⁻¹ FᵀD⁻¹; матрица I + FᵀD⁻¹F симметрична и ≥ I (разложение Холецкого).
    FᵀD⁻¹F собирается одним умножением [NL, d] × [d, r²] на каждый (последовательность, шаг): мелкие пакетные умножения
    r×d на d×r в fp64 на видеокарте очень медленные."""
    lam = torch.as_tensor(lams, dtype=k.dtype, device=k.device).view(-1, 1, 1, 1)
    r = F.shape[-1]
    iD = 1 / (lam + (s2 - (F * F).sum(-1)).clamp(min=0))                 # [NL, B, t, d]; деление в fp64 — один раз
    Dk = k * iD
    iDp, Dkp = iD.permute(1, 2, 0, 3), Dk.permute(1, 2, 0, 3)             # [B, t, NL, d]
    M = (iDp @ (F.unsqueeze(-1) * F.unsqueeze(-2)).flatten(-2)).unflatten(-1, (r, r))
    M = M + torch.eye(r, dtype=k.dtype, device=k.device)
    w = torch.cholesky_solve((Dkp @ F).unsqueeze(-1), torch.linalg.cholesky_ex(M)[0]).squeeze(-1)   # [B, t, NL, r]
    return Dk - ((w @ F.transpose(-1, -2)) * iDp).permute(2, 0, 1, 3)


def _lam(lams, X: torch.Tensor, extra_dims: int) -> torch.Tensor:
    return torch.tensor(lams, dtype=X.dtype, device=X.device).view(-1, *([1] * extra_dims))


def _psd_factor(C: torch.Tensor) -> torch.Tensor:
    """F с F Fᵀ = C для симметричных неотрицательных C [..., r, r] (через собственные числа, отрицательные шумы — в 0)."""
    e, Q = torch.linalg.eigh(C)
    return Q * e.clamp(min=0).sqrt().unsqueeze(-2)


def _exact_chunks(X: torch.Tensor, lams, chunk: int = 64):
    """P_t⁻¹k_t точно, кусками по времени: (t0, [NL, B, c, d]). Внутри куска с началом в t0 (P0 = P_{t0}):
    A = K P0⁻¹, I + K P0⁻¹ Kᵀ = L Lᵀ, W = L⁻¹A, тогда P_t⁻¹k_t = a_t − Σ_{i<t} L_ti W_i, а P_{t0+c}⁻¹ = P0⁻¹ − WᵀW."""
    B, T, d = X.shape
    Pinv = (torch.eye(d, dtype=X.dtype, device=X.device) / _lam(lams, X, 3)).expand(len(lams), B, d, d).clone()
    for t0 in range(0, T, chunk):
        Kc = X[None, :, t0:t0 + chunk]
        A = Kc @ Pinv
        c = A.shape[2]
        L = torch.linalg.cholesky_ex(A @ Kc.transpose(-1, -2) + torch.eye(c, dtype=X.dtype, device=X.device))[0]
        W = torch.linalg.solve_triangular(L, A, upper=False)
        yield t0, A - torch.tril(L, -1) @ W
        Pinv = Pinv - W.transpose(-1, -2) @ W
        Pinv = 0.5 * (Pinv + Pinv.transpose(-1, -2))


def _sample_eig(X: torch.Tensor, rmax: int, chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Старшие rmax собственных чисел и векторов Σ_{i<t} k_i k_iᵀ для всех t: ([B, T, rmax], [B, T, d, rmax])."""
    B, T, d = X.shape
    ev = X.new_empty(B, T, rmax)
    vec = X.new_empty(B, T, d, rmax)
    per = max(1, chunk // T)
    for b0 in range(0, B, per):
        x = X[b0:b0 + per]
        G = _past(x.unsqueeze(-1) * x.unsqueeze(-2)).reshape(-1, d, d)
        e, v = [], []
        for i in range(0, G.shape[0], chunk):
            ei, vi = torch.linalg.eigh(G[i:i + chunk])
            e.append(ei[:, -rmax:])
            v.append(vi[:, :, -rmax:])
        ev[b0:b0 + per] = torch.cat(e).view(x.shape[0], T, rmax)
        vec[b0:b0 + per] = torch.cat(v).view(x.shape[0], T, d, rmax)
    return ev, vec


def _track_chunks(X: torch.Tensor, r: int, kind: str, tc: int):
    """Потоковые направления, кусками по времени: (t0, F [B, c, d, r]) — множитель ранговой части F Fᵀ по ключам до t.
    groups — онлайн k-средних с точностью до знака (k и −k дают одну kkᵀ): ключ относится к ближайшему из r центров
    по min(‖k − c‖, ‖k + c‖), центр — бегущее среднее группы (ключ повёрнут знаком к центру), ранговая часть Σ n_j c_j c_jᵀ;
    первые r ключей открывают r групп. fd — Frequent Directions с r строками: новый ключ дописывается к наброску, из
    r + 1 квадратов сингулярных чисел вычитается наименьший, остаются r строк; ранговая часть BᵀB, отброшенная масса
    уходит в диагональ остатка."""
    B, T, d = X.shape
    if kind == "groups":
        cen, cnt = X.new_zeros(B, r, d), X.new_zeros(B, r)
        eye = torch.eye(r, dtype=X.dtype, device=X.device)
    else:
        sk = X.new_zeros(B, r, d)
    for t0 in range(0, T, tc):
        F = X.new_empty(B, min(tc, T - t0), d, r)
        for t in range(t0, t0 + F.shape[1]):
            k = X[:, t]
            if kind == "groups":
                F[:, t - t0] = (cen * cnt.sqrt().unsqueeze(-1)).transpose(1, 2)
                if t < r:                                                   # первые r ключей открывают группы
                    oh = eye[t].expand(B, r)
                    ks = k.unsqueeze(1)
                else:
                    dots = (cen @ k.unsqueeze(-1)).squeeze(-1)                  # [B, r]
                    j = ((cen * cen).sum(-1) - 2 * dots.abs()).argmin(-1)
                    oh = eye[j]                                                 # [B, r]: своя группа
                    ks = torch.where((dots * oh).sum(-1, keepdim=True) < 0, -k, k).unsqueeze(1)
                cnt = cnt + oh
                cen = cen + oh.unsqueeze(-1) * (ks - cen) / cnt.clamp(min=1).unsqueeze(-1)
            else:
                F[:, t - t0] = sk.transpose(1, 2)
                ext = torch.cat([sk, k[:, None]], 1)                            # [B, r + 1, d]
                e, W = torch.linalg.eigh(ext @ ext.transpose(1, 2))              # по возрастанию
                coef = (e - e[:, :1]).clamp(min=0).sqrt() / e.clamp(min=1e-300).sqrt()
                sk = ((W * coef[:, None, :]).transpose(1, 2) @ ext)[:, 1:]
        yield t0, F


def mk_chunks(data: dict, struct: str, lams, cache: dict | None = None, budget: float = 3e7):
    """Mk_t структуры M для всех λ' кусками по времени: (t0, [len(lams), B, c, d]) в fp64; M ≈ P_t⁻¹ по ключам до t."""
    X = data["X"]
    B, T, d = X.shape
    lam = _lam(lams, X, 3)
    if struct == "exact":
        yield from _exact_chunks(X, lams)
        return
    m = struct.rstrip("0123456789")
    r = int(struct[len(m):]) if m != struct else 1
    tc = max(1, int(budget // (B * d * max(r * r, len(lams) * r))))
    s2 = _past(X * X)
    if struct == "dlr1":                                         # Д15: точная диагональ и среднее направление
        s1 = _past(X)
        cnt = torch.arange(T, dtype=X.dtype, device=X.device).view(1, T, 1).clamp(min=1)
    if struct in ("dct", "dft"):
        if struct == "dct":
            Bm, freq = dct_basis(d, X.device), None
        else:
            Bm, freq = dft_basis(d, X.device)
        cf = X @ Bm
        pw = _past(cf * cf)
        if freq is not None:                                     # средняя мощность пары cos/sin
            nf = int(freq.max()) + 1
            tot = pw.new_zeros(B, T, nf).index_add_(-1, freq, pw)
            pw = (tot / torch.bincount(freq, minlength=nf).to(pw.dtype))[..., freq]
    if m == "oracle":                                            # главные направления Ro, масса по ним накапливается
        U = torch.linalg.eigh(data["Ro"])[1][..., -r:]
        p = X @ U
        C = _past(p.unsqueeze(-1) * p.unsqueeze(-2))
    if m == "sample":
        cache = {} if cache is None else cache
        if "eig" not in cache:
            cache["eig"] = _sample_eig(X, max(RANKS))
        ev, vec = cache["eig"]
    if m in ("groups", "fd"):
        for t0, F in _track_chunks(X, r, m, tc):
            sl = slice(t0, t0 + F.shape[1])
            yield t0, woodbury(X[:, sl], s2[:, sl], F, lams)
        return
    for t0 in range(0, T, tc):
        sl = slice(t0, t0 + tc)
        x, q2 = X[None, :, sl], s2[None, :, sl]
        if struct == "diag":
            yield t0, x / (lam + q2)
        elif struct == "dlr1":
            c = cnt[:, sl]
            a = s1[None, :, sl] / c.sqrt()
            Dc = lam + (q2 - s1[None, :, sl] ** 2 / c).clamp(min=0)
            dk, da = x / Dc, a / Dc
            yield t0, dk - da * ((a * dk).sum(-1, keepdim=True) / (1 + (a * da).sum(-1, keepdim=True)))
        elif struct in ("dct", "dft"):
            yield t0, (cf[None, :, sl] / (lam + pw[None, :, sl])) @ Bm.T
        elif m == "oracle":
            yield t0, woodbury(X[:, sl], s2[:, sl], U[:, None] @ _psd_factor(C[:, sl]), lams)
        elif m == "sample":
            F = vec[:, sl, :, -r:] * ev[:, sl, -r:].clamp(min=0).sqrt().unsqueeze(-2)
            yield t0, woodbury(X[:, sl], s2[:, sl], F, lams)
        else:
            raise ValueError(struct)


def structure_mk(data: dict, struct: str, lams, cache: dict | None = None) -> torch.Tensor:
    """Mk_t для структуры M и всех λ': [len(lams), B, T, d] (fp64)."""
    X = data["X"]
    out = X.new_empty(len(lams), *X.shape)
    for t0, mk in mk_chunks(data, struct, lams, cache):
        out[:, :, t0:t0 + mk.shape[2]] = mk
    return out


def structure_dirs(data: dict, struct: str, lams, slots: dict, out: torch.Tensor, cache: dict | None = None):
    """Нагрузки g = kᵀMk для всех λ' ([len(lams), B, T], fp64) и направления Mk/g в буфер out[slots[λ'], :, :, 0]
    (только для λ' из slots; тип буфера — любой). Mk для всех λ' и всех шагов сразу не хранится."""
    X = data["X"]
    B, T, d = X.shape
    g = X.new_empty(len(lams), B, T)
    li = [(i, slots[lm]) for i, lm in enumerate(lams) if lm in slots]
    src = torch.tensor([i for i, _ in li], device=X.device, dtype=torch.long)
    dst = torch.tensor([j for _, j in li], device=X.device, dtype=torch.long)
    for t0, mk in mk_chunks(data, struct, lams, cache):
        sl = slice(t0, t0 + mk.shape[2])
        gc = (mk * X[None, :, sl]).sum(-1)
        g[:, :, sl] = gc
        if li:
            out[dst, :, sl, 0] = (mk[src] / gc[src].unsqueeze(-1)).to(out.dtype)
    return g


def truecov_dirs(X: torch.Tensor, Ro: torch.Tensor, rtol: float = 1e-10) -> torch.Tensor:
    """u = Ro⁺k / (kᵀRo⁺k), Ro⁺ — псевдообратная (собственные числа ниже rtol·λ_max отброшены). При полном ранге — Ro⁻¹;
    псевдообратная нужна, когда у всех ключей головы есть тождественно нулевые координаты (так бывает у Qwen3.5)."""
    ev, V = torch.linalg.eigh(Ro)
    inv = torch.where(ev > rtol * ev[:, -1:], 1 / ev.clamp(min=1e-300), torch.zeros_like(ev))
    u = ((X @ V) * inv[:, None]) @ V.transpose(1, 2)
    return u / (u * X).sum(-1, keepdim=True)


def apa_dirs(X: torch.Tensor, K: int, delta: float) -> torch.Tensor:
    """Строки X_t(X_tᵀX_t + δI)⁻¹ для окна X_t = [k_t, k_{t−1}, …, k_{t−K+1}] (ключей до начала нет): [B, T, K, d]."""
    B, T, d = X.shape
    Xw = torch.stack([torch.cat([X.new_zeros(B, j, d), X[:, :T - j]], 1) for j in range(K)], 2)   # [B, T, K, d]
    G = Xw @ Xw.transpose(-1, -2) + delta * torch.eye(K, dtype=X.dtype, device=X.device)
    return torch.linalg.solve(G, Xw)


def build_inputs(data: dict, unit: str, cfgs: list[Cfg], dtype=torch.float32, cache: dict | None = None):
    """Направления и шаги для конфигураций узла: (dirs [ND, B, T, KW, d], steps [NS, B, T], номер направления и шага
    у каждой конфигурации). Всё считается в fp64 и пишется в буферы типа dtype."""
    X = data["X"]
    B, T, d = X.shape
    dev = X.device
    if unit == "base":
        dkeys = list(dict.fromkeys(c.rule for c in cfgs))
        dirs = torch.empty(len(dkeys), B, T, 1, d, dtype=dtype, device=dev)
        for i, rk in enumerate(dkeys):
            dirs[i, :, :, 0] = X if rk == "delta" else truecov_dirs(X, data["Ro"])
        dpos = {rk: i for i, rk in enumerate(dkeys)}
        iu = [dpos[c.rule] for c in cfgs]
        skeys = [("b", c.beta) for c in cfgs]
    elif unit.startswith("apa"):
        K = int(unit[3:])
        dkeys = list(dict.fromkeys(c.delta for c in cfgs))
        dirs = torch.empty(len(dkeys), B, T, K, d, dtype=dtype, device=dev)
        per = max(1, int(2.5e7 // (T * K * d)))
        for i, dl in enumerate(dkeys):
            for b0 in range(0, B, per):
                dirs[i, b0:b0 + per] = apa_dirs(X[b0:b0 + per], K, dl)
        dpos = {dl: i for i, dl in enumerate(dkeys)}
        iu = [dpos[c.delta] for c in cfgs]
        skeys = [("b", c.beta) for c in cfgs]
    else:
        lams = sorted({c.lam for c in cfgs})
        dir_lams = sorted({c.lam for c in cfgs if c.cell != "step"})
        need_k = any(c.cell == "step" for c in cfgs)
        slots = {lm: i + need_k for i, lm in enumerate(dir_lams)}
        dirs = torch.empty(len(dir_lams) + need_k, B, T, 1, d, dtype=dtype, device=dev)
        if need_k:
            dirs[0, :, :, 0] = X
        g = structure_dirs(data, unit, lams, slots, dirs, cache)
        gi = {lm: i for i, lm in enumerate(lams)}
        iu = [0 if c.cell == "step" else slots[c.lam] for c in cfgs]
        skeys = [("b", c.beta) if c.cell == "dir" else ("m", c.lam, c.mu) for c in cfgs]
    sk = list(dict.fromkeys(skeys))
    steps = torch.empty(len(sk), B, T, dtype=dtype, device=dev)
    for i, key in enumerate(sk):
        if key[0] == "b":
            steps[i] = key[1]
        else:
            gg = g[gi[key[1]]]
            steps[i] = key[2] * gg / (1 + key[2] * gg)
    spos = {key: i for i, key in enumerate(sk)}
    return (dirs, steps, torch.tensor(iu, dtype=torch.int32, device=dev),
            torch.tensor([spos[key] for key in skeys], dtype=torch.int32, device=dev))


# ---------------------------------------------------------------------------------------------------------------------
# Запись: ядро Triton и эталонная рекурсия
# ---------------------------------------------------------------------------------------------------------------------

if triton is not None:
    @triton.jit
    def _scan_kernel(K, V, U, ST, CU, CS, SNAP, OUT, nB,
                     sKb, sKt, sVb, sVt, sUi, sUb, sUt, sUj, sSi, sSb, sOc, sOb, sOs, sOd,
                     D: tl.constexpr, BW: tl.constexpr, KW: tl.constexpr, NSNAP: tl.constexpr):
        """Программа — (конфигурация, последовательность, блок столбцов значений); состояние [D, BW] в регистрах.
        S_t = S_{t−1} + s_t Σ_j u_{t,j} (v_{t−j} − S_{t−1}ᵀk_{t−j})ᵀ; после шагов SNAP[i] состояние пишется в OUT."""
        pid = tl.program_id(0)
        pw = tl.program_id(1)
        c = (pid // nB).to(tl.int64)
        b = (pid % nB).to(tl.int64)
        iu = tl.load(CU + c).to(tl.int64)
        isx = tl.load(CS + c).to(tl.int64)
        od = tl.arange(0, D)
        ow = pw * BW + tl.arange(0, BW)
        S = tl.zeros((D, BW), dtype=OUT.dtype.element_ty)
        kb = K + b * sKb
        vb = V + b * sVb
        ub = U + iu * sUi + b * sUb
        sb = ST + isx * sSi + b * sSb
        t0 = 0
        for si in tl.static_range(NSNAP):
            t1 = tl.load(SNAP + si)
            for t in range(t0, t1):
                st = tl.load(sb + t)
                if KW == 1:
                    k = tl.load(kb + t * sKt + od)
                    v = tl.load(vb + t * sVt + ow)
                    u = tl.load(ub + t * sUt + od)
                    r = v - tl.sum(S * k[:, None], axis=0)
                    S += (st * u)[:, None] * r[None, :]
                else:
                    upd = tl.zeros((D, BW), dtype=OUT.dtype.element_ty)
                    for j in tl.static_range(KW):
                        tj = tl.maximum(t - j, 0)
                        k = tl.load(kb + tj * sKt + od)
                        v = tl.load(vb + tj * sVt + ow)
                        u = tl.load(ub + t * sUt + j * sUj + od)
                        r = v - tl.sum(S * k[:, None], axis=0)
                        upd += u[:, None] * r[None, :]
                    S += st * upd
            tl.store(OUT + c * sOc + b * sOb + si * sOs + od[:, None] * sOd + ow[None, :], S)
            t0 = t1


def scan(K: torch.Tensor, V: torch.Tensor, U: torch.Tensor, ST: torch.Tensor, cu: torch.Tensor, cs: torch.Tensor,
         snaps) -> torch.Tensor:
    """Состояния после шагов snaps для конфигураций (cu[c] — номер направлений, cs[c] — номер шагов):
    K [B, T, d], V [B, T, W], U [ND, B, T, KW, d], ST [NS, B, T] → [C, B, len(snaps), d, W]. Тип — как у K."""
    B, T, d = K.shape
    W = V.shape[-1]
    assert K.stride(2) == 1 and V.stride(2) == 1 and U.stride(4) == 1 and ST.stride(2) == 1
    assert d & (d - 1) == 0 and max(snaps) <= T and list(snaps) == sorted(snaps)
    bw = max(16, min(W, 4096 // d))
    out = torch.empty(cu.numel(), B, len(snaps), d, W, device=K.device, dtype=K.dtype)
    sn = torch.tensor(list(snaps), device=K.device, dtype=torch.int32)
    _scan_kernel[(cu.numel() * B, W // bw)](
        K, V, U, ST, cu, cs, sn, out, B, K.stride(0), K.stride(1), V.stride(0), V.stride(1),
        U.stride(0), U.stride(1), U.stride(2), U.stride(3), ST.stride(0), ST.stride(1),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        D=d, BW=bw, KW=U.shape[3], NSNAP=len(snaps), num_warps=4)
    return out


def scan_reference(K, V, U, ST, cu, cs, snaps) -> torch.Tensor:
    """То же пошагово на torch (эталон для ядра)."""
    B, T, d = K.shape
    out = K.new_empty(cu.numel(), B, len(snaps), d, V.shape[-1])
    for c in range(cu.numel()):
        S = K.new_zeros(B, d, V.shape[-1])
        u_all, s_all = U[int(cu[c])], ST[int(cs[c])]
        si = 0
        for t in range(max(snaps)):
            upd = torch.zeros_like(S)
            for j in range(U.shape[3]):
                tj = max(t - j, 0)
                r = V[:, tj] - torch.einsum("bdw,bd->bw", S, K[:, tj])
                upd += u_all[:, t, j, :, None] * r[:, None, :]
            S = S + s_all[:, t, None, None] * upd
            if t + 1 == snaps[si]:
                out[c, :, si] = S
                si += 1
    return out


def risks_from_states(states: torch.Tensor, A: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Риск tr((S − A)ᵀR(S − A)) / tr(AᵀRA) при S = S_A + σ S_ε для всех σ² из NOISES.
    states [C, B, NS, d, 2·d_v] (первые d_v столбцов — S_A, остальные — S_ε) → [C, B, NS, len(NOISES)]."""
    dv = A.shape[-1]
    A, R = A.to(states.dtype), R.to(states.dtype)
    E = states[..., :dv] - A[None, :, None]
    N = states[..., dv:]
    RE, RN = R[None, :, None] @ E, R[None, :, None] @ N
    a, b, c = (E * RE).sum((-2, -1)), (E * RN).sum((-2, -1)), (N * RN).sum((-2, -1))
    den = (A * (R @ A)).sum((-2, -1))[None, :, None]
    return torch.stack([(a + 2 * math.sqrt(s2) * b + s2 * c) / den for s2 in NOISES], -1)


def evaluate(data: dict, unit: str, cfgs_by_group: dict, slices: dict, snaps, dtype=torch.float32,
             cache: dict | None = None, out_budget: int = 2 ** 28, keep: bool = False) -> dict:
    """Риски конфигураций узла по группам последовательностей: {группа: [C_g, n_g, len(snaps), len(NOISES)]} (fp64, CPU).
    Группа — непрерывный отрезок последовательностей slices[группа] = (начало, конец) со своим списком конфигураций.
    Окна APA считаются по одному δ за раз, чтобы направления помещались в память. keep: входы узла остаются в
    cache[("prep", узел, dtype)] и берутся оттуда при следующем вызове, если покрывают все конфигурации."""
    allc = list(dict.fromkeys(c for cs in cfgs_by_group.values() for c in cs))
    key = ("prep", unit, dtype)
    prep = cache.get(key) if cache is not None else None
    if prep is not None and all(c in prep[4] for c in allc):
        parts = [None]
    elif unit.startswith("apa"):
        parts = [[c for c in allc if c.delta == dl] for dl in dict.fromkeys(c.delta for c in allc)]
    else:
        parts = [allc]
    res = {g: torch.empty(len(cs), slices[g][1] - slices[g][0], len(snaps), len(NOISES), dtype=F64)
           for g, cs in cfgs_by_group.items()}
    K = data["X"].to(dtype)
    V = data["V"].to(dtype)
    for part in parts:
        if part is None:
            dirs, steps, iu, is_, pos = prep
        else:
            dirs, steps, iu, is_ = build_inputs(data, unit, part, dtype, cache)
            pos = {c: i for i, c in enumerate(part)}
            if keep and cache is not None and len(parts) == 1:
                cache[key] = (dirs, steps, iu, is_, pos)
        for g, cs in cfgs_by_group.items():
            rows = [i for i, c in enumerate(cs) if c in pos]
            if not rows:
                continue
            s0, s1 = slices[g]
            sel = torch.tensor([pos[cs[i]] for i in rows], device=K.device)
            per = (s1 - s0) * len(snaps) * K.shape[2] * V.shape[2] * K.element_size()
            chunk = max(1, out_budget // per)
            for c0 in range(0, len(rows), chunk):
                idx = sel[c0:c0 + chunk]
                st = scan(K[s0:s1], V[s0:s1], dirs[:, s0:s1], steps[:, s0:s1], iu[idx], is_[idx], snaps)
                r = risks_from_states(st, data["A"][s0:s1], data["R"][s0:s1]).to(F64).cpu()
                res[g][rows[c0:c0 + chunk]] = r
                del st
        del dirs, steps
    return res


# ---------------------------------------------------------------------------------------------------------------------
# Доли и бутстреп
# ---------------------------------------------------------------------------------------------------------------------

def share(r_delta, r_rule, r_ref):
    """Доля пути от дельты до ориентира по средним рискам: ln(δ/правило) / ln(δ/ориентир)."""
    return np.log(r_delta / r_rule) / np.log(r_delta / r_ref)


def boot_weights(n: int, n_boot: int = BOOT, seed: int = SEED) -> np.ndarray:
    """Веса бутстреп-средних [n_boot, n]: строка — частоты повторной выборки, делённые на n."""
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    w = np.zeros((n_boot, n))
    np.add.at(w, (np.arange(n_boot)[:, None], idx), 1.0)
    return w / n


def ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)
