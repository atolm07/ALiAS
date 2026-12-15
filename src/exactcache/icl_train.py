"""Этап РК-Б: регрессия в контексте, однослойный слой с правилом записи, обученный с нуля.

Задача — как на этапе РК-А (`exactcache.icl`), ячейка n/d = 10, σ² = 0,01: в последовательности 320 пар, x_i ∈ R^32
единичной длины из семейства (форма своя у каждой последовательности), y_i = Aᵀx_i + ε_i, у A ∈ R^{32×64} элементы
N(0, 1), ε_i ~ N(0, σ²I). На пару — два токена: вопрос [x_i; 0; 1] (на нём слой предсказывает y_i), затем пример
[x_i; y_i; 0]; последовательность — 640 токенов по 97 чисел.

Модель — устройство `exactcache.mqar.MQARNet`: вход → (RMSNorm → смеситель, RMSNorm → MLP, остаточные связи) → RMSNorm →
выход; один слой, одна голова, d_k = 32, d_v = 64, d_model = 128. Вход — линейный слой из 97 чисел, выход — линейный
слой в 64 числа на вопросах. Смеситель — `WriteMixer` без коротких свёрток (ядро `AsymDeltaFn`, fp32), правило записи —
`icl_write`. Точность памяти P_t = λI + Σ_{i<t} β_i k_i k_iᵀ, M ≈ P_t⁻¹, нагрузка g = k_tᵀMk_t:
    delta   — u = k, шаг β;
    diag    — M = diag(λ + Σβk²)⁻¹ (`precond.write_rule`, diag_s), u = Mk/g, шаг μβg/(1 + μβg);
    dlr1    — Д15: точная диагональ и среднее направление по взвешенным суммам (dlr1_s), тот же шаг;
    groups4 — диагональ остатка + ранг 4 по средним групп: онлайн k-средних с точностью до знака, как в РК-А
              (`icl._track_chunks`), счётчики и центры групп — с весами β; тот же шаг;
    rls     — точный взвешенный РМНК (ориентир), шаг βg/(1 + βg).
λ (кроме дельты) и μ (diag, dlr1, groups4) — обучаемые параметры головы, старт 1. Направления и шаги зависят только от
ключей и β, поэтому считаются отдельным проходом до ядра, в fp64.

Перезапуск этапа (включается флагом, по умолчанию — поведение первого запуска):
    маска записи (`write`, `ICLNet(mask_questions=True)`) — на вопросах β = 0 у всех правил: вопросы не пишутся и в суммы
    структур и РМНК не входят, группы ранга 4 открывают только примеры; флаг остаётся во входе;
    флаг в шлюзе (`ICLNet(flag_gate=True)`, побочная проверка) — β = σ(wᵀh + b + c·флаг), c обучается, старт −8,
    параметры шлюза без затухания весов.

Этап РК-В: тот же слой на настоящих ключах DeltaNet 340M, d = 128, 512 пар (n/d = 4).
Размерность x в токене — параметр `d_x` (`ICLNet`, `ICLMixer`), по умолчанию 32, как в РК-Б; токен — [x; y; флаг]
из d_x + 65 чисел. Данные — `load_real_keys`, `real_batch` (обучение), `real_eval_data` (валидация и тест);
опорные правила без обучения — `untrained_risk`, точный РМНК без обучения — `online_ridge`; контроль «смесь форм» —
`mix_batch`.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from exactcache.icl import (D_KEY, D_VAL, F64, FAMILIES, LOADS, SEED, _gauss_params, _past, synth_block, unit_rows,
                            woodbury)
from exactcache.mqar import WriteMixer
from exactcache.precond import AsymDeltaFn, write_rule

try:
    import triton
    import triton.language as tl
except ImportError:                                        # без Triton группы считает цикл `group_assign_loop`
    triton = None

FAMS = ("axes-100", "common-0.6", "strong-4-30")         # семейства, прошедшие П1 в РК-А
OWN = {"axes-100": "diag", "common-0.6": "dlr1", "strong-4-30": "groups4"}
RULES = ("delta", "diag", "dlr1", "groups4", "rls")
MU_RULES = ("diag", "dlr1", "groups4")
PAIRS = LOADS[-1] * D_KEY                                  # 320 пар: n/d = 10
SIGMA2 = 0.01
D_IN = D_KEY + D_VAL + 1                                   # [x; y; флаг]
WIN = 32                                                   # риск — по окнам из 32 вопросов
VAL_BLOCKS, TEST_BLOCKS = (0, 1), tuple(range(2, 10))      # блоки РК-А: подбор (512) и отчёт (2048)
GROUP_EPS = 1e-12                                          # в знаменателе весов групп: группа без веса не делит на 0
RLS_BETA_MIN = 1e-6                                        # как в `precond.write_rule(..., "rls")`


# ---------------------------------------------------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------------------------------------------------

def train_batch(fam: str, n: int, gen: torch.Generator, device="cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """n свежих последовательностей семейства (форма ключей, A и шум — свои у каждой): X [n, 320, 32], Y [n, 320, 64], fp32.
    Распределение — как у `icl.synth_block`; ключи для R не нужны."""
    kind, par = FAMILIES[fam]
    L, m = _gauss_params(kind, par, n, D_KEY, gen, device)
    X = unit_rows(torch.randn(n, PAIRS, D_KEY, generator=gen, device=device, dtype=F64) @ L.transpose(1, 2) + m[:, None])
    A = torch.randn(n, D_KEY, D_VAL, generator=gen, device=device, dtype=F64)
    Y = X @ A + math.sqrt(SIGMA2) * torch.randn(n, PAIRS, D_VAL, generator=gen, device=device, dtype=F64)
    return X.float(), Y.float()


def eval_data(fam: str, blocks, device="cuda") -> dict:
    """Последовательности РК-А (`icl.synth_block`, свои фиксированные сиды): X, XA = цели без шума, Y = XA + σZ — fp32."""
    X, XA, Y = [], [], []
    for b in blocks:
        d = synth_block(fam, b, device=device)
        V = d["V"]
        X.append(d["X"].float())
        XA.append(V[..., :D_VAL].float())
        Y.append((V[..., :D_VAL] + math.sqrt(SIGMA2) * V[..., D_VAL:]).float())
        del d, V
    return {"X": torch.cat(X), "XA": torch.cat(XA), "Y": torch.cat(Y)}


def tokens(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """[n, P, d_x], [n, P, 64] → [n, 2P, d_x + 65] (в РК-Б d_x = 32, токен из 97 чисел): на каждую пару вопрос
    [x_i; 0; 1], затем пример [x_i; y_i; 0]."""
    n, P, dx = X.shape
    one = X.new_ones(n, P, 1)
    q = torch.cat([X, torch.zeros_like(Y), one], -1)
    e = torch.cat([X, Y, torch.zeros_like(one)], -1)
    return torch.stack([q, e], 2).reshape(n, 2 * P, dx + Y.shape[-1] + 1)


# ---------------------------------------------------------------------------------------------------------------------
# Правила записи
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def group_assign_loop(k: torch.Tensor, beta: torch.Tensor, r: int = 4, eps: float = GROUP_EPS,
                      write: torch.Tensor | None = None):
    """Онлайн k-средних с точностью до знака, как `icl._track_chunks` (groups), но центры — средние с весами β.

    Ключ t относится к ближайшему из r центров по min(‖k − c‖, ‖k + c‖) (первые r ключей открывают r групп) и
    поворачивается знаком к центру; затем n_j ← n_j + β_t, c_j ← c_j + β_t (σ_t k_t − c_j) / n_j. Тогда c_j — среднее
    σ_i k_i группы с весами β_i. k: [B, T, H, d], beta: [B, T, H] → номер группы [B, T, H] (long) и знак σ [B, T, H]
    (±1, fp64). Без градиента: номер и знак кусочно-постоянны по ключам. Эталон для `group_assign` (ядро Triton).

    write ([B, T, H], 0/1; перезапуск РК-Б) — маска записи: группы открывают первые r токенов с write = 1 (примеры),
    токены с write = 0 (вопросы) групп не открывают (номер и знак им даются по ближайшему центру, но с β = 0 они ни на
    что не влияют). write = None — как при write ≡ 1: группы открывают первые r токенов (первый запуск)."""
    B, T, H, d = k.shape
    x = k.to(F64).transpose(1, 2).reshape(B * H, T, d)
    w = beta.to(F64).transpose(1, 2).reshape(B * H, T)
    n = x.shape[0]
    opens = (torch.ones(n, T, dtype=torch.bool, device=x.device) if write is None
             else write.transpose(1, 2).reshape(B * H, T) > 0.5)
    cen, cnt = x.new_zeros(n, r, d), x.new_zeros(n, r)
    eye = torch.eye(r, dtype=F64, device=x.device)
    rows = torch.arange(n, device=x.device)
    idx = torch.empty(n, T, dtype=torch.long, device=x.device)
    sgn = torch.ones(n, T, dtype=F64, device=x.device)
    n_open = torch.zeros(n, dtype=torch.long, device=x.device)                          # сколько групп уже открыто
    for t in range(T):
        kt = x[:, t]
        dots = (cen @ kt.unsqueeze(-1)).squeeze(-1)                                      # [n, r]
        near = ((cen * cen).sum(-1) - 2 * dots.abs()).argmin(-1)
        opening = opens[:, t] & (n_open < r)
        j = torch.where(opening, n_open, near)
        s = torch.where(~opening & (dots[rows, j] < 0), -1.0, 1.0).to(F64)
        n_open = n_open + opening.long()
        sgn[:, t] = s
        idx[:, t] = j
        oh = eye[j]
        cnt = cnt + oh * w[:, t, None]
        cen = cen + (oh * (w[:, t, None] / (cnt + eps))).unsqueeze(-1) * (s[:, None, None] * kt[:, None] - cen)
    return idx.view(B, H, T).transpose(1, 2), sgn.view(B, H, T).transpose(1, 2)


if triton is not None:
    @triton.jit
    def _group_assign_kernel(X, W, OPN, IDX, SGN, T, D: tl.constexpr, R: tl.constexpr, BD: tl.constexpr,
                             EPS: tl.constexpr):
        """Одна программа — одна последовательность: r центров [R, BD] в регистрах, шаги по времени подряд (fp64).
        OPN — маска записи (1 — токен может открыть группу); при OPN ≡ 1 группы открывают первые r токенов."""
        pid = tl.program_id(0).to(tl.int64)
        od = tl.arange(0, BD)
        orr = tl.arange(0, R)
        cen = tl.zeros([R, BD], dtype=tl.float64)
        cnt = tl.zeros([R], dtype=tl.float64)
        n_open = tl.program_id(0) * 0                                                   # открыто групп (int32)
        for t in range(T):
            k = tl.load(X + (pid * T + t) * D + od, mask=od < D, other=0.0)
            w = tl.load(W + pid * T + t)
            m = tl.load(OPN + pid * T + t)
            dots = tl.sum(cen * k[None, :], axis=1)
            near = tl.argmin(tl.sum(cen * cen, axis=1) - 2.0 * tl.abs(dots), axis=0)
            opening = (m > 0.5) & (n_open < R)
            closed = (m <= 0.5) | (n_open >= R)
            j = tl.where(opening, n_open, near)
            oh = orr == j
            s = tl.where(closed & (tl.sum(tl.where(oh, dots, 0.0), axis=0) < 0.0), -1.0, 1.0).to(tl.float64)
            n_open = n_open + opening.to(tl.int32)
            cnt = cnt + tl.where(oh, w, 0.0)
            a = w / (tl.sum(tl.where(oh, cnt, 0.0), axis=0) + EPS)
            cen = tl.where(oh[:, None], cen + a * (s * k[None, :] - cen), cen)
            tl.store(IDX + pid * T + t, j.to(tl.int64))
            tl.store(SGN + pid * T + t, s)


@torch.no_grad()
def group_assign(k: torch.Tensor, beta: torch.Tensor, r: int = 4, eps: float = GROUP_EPS,
                 write: torch.Tensor | None = None):
    """То же, что `group_assign_loop`, ядром Triton (на видеокарте); на ЦП или без Triton — цикл."""
    if triton is None or not k.is_cuda:
        return group_assign_loop(k, beta, r, eps, write)
    B, T, H, d = k.shape
    x = k.to(F64).transpose(1, 2).reshape(B * H, T, d).contiguous()
    w = beta.to(F64).transpose(1, 2).reshape(B * H, T).contiguous()
    opn = torch.ones_like(w) if write is None else write.to(F64).transpose(1, 2).reshape(B * H, T).contiguous()
    idx = torch.empty(B * H, T, dtype=torch.long, device=k.device)
    sgn = torch.empty(B * H, T, dtype=F64, device=k.device)
    _group_assign_kernel[(B * H,)](x, w, opn, idx, sgn, T, D=d, R=r, BD=triton.next_power_of_2(d), EPS=eps)
    return idx.view(B, H, T).transpose(1, 2), sgn.view(B, H, T).transpose(1, 2)


def groups_write(k: torch.Tensor, beta: torch.Tensor, lam: torch.Tensor, mu: torch.Tensor, r: int = 4,
                 assign=group_assign, write: torch.Tensor | None = None):
    """Диагональ остатка + ранг r по средним групп, суммы с весами β (fp64, дифференцируемо по k, β, λ, μ).

    Номера групп и знаки — из `assign` (без градиента). При них центры — суммы: n_j(t) = Σ_{i<t, j} β_i,
    c_j(t) = Σ_{i<t, j} β_i σ_i k_i / n_j(t); ранговая часть P ≈ Σ_j n_j c_j c_jᵀ = F Fᵀ, столбцы F — √n_j c_j.
    Диагональ остатка — λ + max(Σβk² − diag(F Fᵀ), 0), как в РК-А; (D + F Fᵀ)⁻¹k — формулой Вудбери (`icl.woodbury`).
    k: [B, T, H, d], beta: [B, T, H], lam, mu: [H] → u, шаг μβg/(1 + μβg). write — маска записи для открытия групп
    (`group_assign_loop`); β на токенах с write = 0 должна быть уже нулевой (это делает `icl_write`)."""
    B, T, H, d = k.shape
    idx, sgn = assign(k, beta, r, write=write)
    oh = F.one_hot(idx, r).to(k.dtype)                                                   # [B, T, H, r]
    S1 = _past((oh * (beta * sgn).unsqueeze(-1)).unsqueeze(-1) * k.unsqueeze(-2))       # [B, T, H, r, d]
    C = _past(oh * beta.unsqueeze(-1))                                                   # [B, T, H, r]
    Fm = (S1 / (C + GROUP_EPS).sqrt().unsqueeze(-1)).transpose(-1, -2)                  # [B, T, H, d, r]
    s2 = _past(beta.unsqueeze(-1) * k * k)                                               # Σ_{i<t} β_i k_i²
    mk = torch.stack([woodbury(k[:, :, h], s2[:, :, h], Fm[:, :, h], lam[h:h + 1])[0] for h in range(H)], 2)
    g = (k * mk).sum(-1)
    mbg = mu.view(1, 1, H) * beta * g
    return mk / g.unsqueeze(-1), mbg / (1 + mbg)


def rls_write(k: torch.Tensor, beta: torch.Tensor, lam: torch.Tensor, chunk: int = 64,
              write: torch.Tensor | None = None):
    """Точный взвешенный РМНК — то же, что `precond.write_rule(..., "rls")` (и та же нижняя граница β ≥ 10⁻⁶), но кусками
    по времени: O(T·d² + T·c²) вместо разложения Холецкого T×T.

    P_t = λI + Σ_{i<t} β_i k_i k_iᵀ. Внутри куска с началом t0 (P0 = P_{t0}, k̃_i = √β_i k_i): строки A — P0⁻¹k_i,
    Ã = diag(√β)A, I + K̃P0⁻¹K̃ᵀ = LLᵀ, W = L⁻¹Ã. Ведущий блок L — разложение ведущего блока, поэтому
    P_t⁻¹ = P0⁻¹ − W_{<t}ᵀW_{<t} и P_t⁻¹k_t = a_t − Σ_{i<t} W_i (W_iᵀk_t); в конце куска P⁻¹ ← P0⁻¹ − WᵀW.
    k: [B, T, H, d], beta: [B, T, H], lam: [H] (fp64) → u = P⁻¹k/g, шаг βg/(1 + βg); дифференцируемо.
    write ([B, T, H], 0/1; перезапуск РК-Б) — на токенах с write = 0 вес ровно 0 (граница 10⁻⁶ к ним не применяется):
    они не входят в P и не пишутся. √β берётся до умножения на маску, чтобы у √0 не было бесконечной производной."""
    B, T, H, d = k.shape
    bc = beta.clamp(min=RLS_BETA_MIN)
    sb = bc.sqrt()
    if write is not None:
        bc, sb = bc * write, sb * write
    kd = k.transpose(1, 2)                                                               # [B, H, T, d]
    sb = sb.transpose(1, 2).unsqueeze(-1)                                                # √β [B, H, T, 1]
    Pinv = (torch.eye(d, dtype=k.dtype, device=k.device) / lam.view(H, 1, 1)).expand(B, H, d, d)
    out = []
    for t0 in range(0, T, chunk):
        Kc = kd[:, :, t0:t0 + chunk]
        c = Kc.shape[2]
        A = Kc @ Pinv
        At, Kt = sb[:, :, t0:t0 + chunk] * A, sb[:, :, t0:t0 + chunk] * Kc
        L = torch.linalg.cholesky(At @ Kt.transpose(-1, -2) + torch.eye(c, dtype=k.dtype, device=k.device))
        W = torch.linalg.solve_triangular(L, At, upper=False)
        out.append(A - torch.tril(Kc @ W.transpose(-1, -2), -1) @ W)
        Pinv = Pinv - W.transpose(-1, -2) @ W
        Pinv = 0.5 * (Pinv + Pinv.transpose(-1, -2))
    mk = torch.cat(out, 2).transpose(1, 2)                                               # [B, T, H, d]
    g = (k * mk).sum(-1)
    bg = bc * g
    return mk / g.unsqueeze(-1), bg / (1 + bg)


def rule_reference(k, beta, rule, lam, mu, r=4, eps=GROUP_EPS, write=None):
    """Явный пошаговый эталон правил (для тестов и контроля К3), fp64, с автоградиентом. На шаге t по ключам до t
    строится P_t (или её приближение) как матрица d×d и решается система: g = kᵀP⁻¹k, u = P⁻¹k/g; шаг μβg/(1 + μβg),
    у rls — βg/(1 + βg) при β ≥ 10⁻⁶ (как в `write_rule`). Группы — онлайн k-средних с весами β по шагам (номер и знак —
    без градиента), столбцы ранговой части — c_j n_j / √(n_j + ε) ≈ √n_j c_j, как в `groups_write`.
    write ([B, T, 1], 0/1) — маска записи: β ← β·write (у rls — ровно 0 на токенах с write = 0), группы открывают
    первые r токенов с write = 1. delta — u = k, шаг β (для контроля маски на ядре).
    k: [B, T, 1, d], beta: [B, T, 1], lam, mu: [1] → u [B, T, 1, d], шаг [B, T, 1]."""
    B, T, H, d = k.shape
    assert H == 1
    if write is not None:
        beta = beta * write
    if rule == "delta":
        return k, beta
    wr = torch.ones_like(beta[:, :, 0]) if write is None else write[:, :, 0]
    k, beta, lam = k[:, :, 0], beta[:, :, 0], lam[0]
    eye = torch.eye(d, dtype=k.dtype, device=k.device)
    s1, s2, c = k.new_zeros(B, d), k.new_zeros(B, d), k.new_zeros(B)
    Pacc = lam * eye.expand(B, d, d)
    cen, cnt = k.new_zeros(B, r, d), k.new_zeros(B, r)
    n_open = torch.zeros(B, dtype=torch.long, device=k.device)
    us, steps = [], []
    for t in range(T):
        kt, bt = k[:, t], beta[:, t]
        if rule == "rls":
            P = Pacc
        elif rule == "diag":
            P = torch.diag_embed(lam + s2)
        elif rule == "dlr1":
            low = s1.unsqueeze(-1) * s1.unsqueeze(-2) / c.clamp(min=1e-6)[:, None, None]
            P = lam * eye + torch.diag_embed((s2 - torch.diagonal(low, dim1=-2, dim2=-1)).clamp(min=0)) + low
        else:
            Fm = (cen * (cnt / (cnt + eps).sqrt()).unsqueeze(-1)).transpose(1, 2)           # [B, d, r]
            P = torch.diag_embed(lam + (s2 - (Fm * Fm).sum(-1)).clamp(min=0)) + Fm @ Fm.transpose(1, 2)
        mk = torch.linalg.solve(P, kt)
        g = (kt * mk).sum(-1)
        us.append(mk / g.unsqueeze(-1))
        if rule == "rls":
            bc = bt.clamp(min=RLS_BETA_MIN) * wr[:, t]
            steps.append(bc * g / (1 + bc * g))
            Pacc = Pacc + bc[:, None, None] * kt.unsqueeze(-1) * kt.unsqueeze(-2)
        else:
            steps.append(mu[0] * bt * g / (1 + mu[0] * bt * g))
        s1, s2, c = s1 + bt[:, None] * kt, s2 + bt[:, None] * kt * kt, c + bt
        if rule == "groups4":
            with torch.no_grad():
                opening = (wr[:, t] > 0.5) & (n_open < r)                   # группу открывает токен с записью
                dots = (cen * kt.unsqueeze(1)).sum(-1)
                near = ((cen * cen).sum(-1) - 2 * dots.abs()).argmin(-1)
                j = torch.where(opening, n_open, near)
                s = torch.where(~opening & (dots[torch.arange(B), j] < 0), -1.0, 1.0).to(k.dtype)
                n_open = n_open + opening.long()
                oh = torch.eye(r, dtype=k.dtype, device=k.device)[j]
            cnt = cnt + oh * bt[:, None]
            cen = cen + (oh * (bt[:, None] / (cnt + eps))).unsqueeze(-1) * (s[:, None, None] * kt[:, None] - cen)
    return torch.stack(us, 1)[:, :, None], torch.stack(steps, 1)[:, :, None]


def family_keys(fam: str, B: int, seed: int, device="cpu", noise: float = 0.2):
    """Ключи как у обученного слоя (для проверок): на пару — ключ вопроса (шумная копия x) и ключ примера x, 640
    токенов; β малые на вопросах. → k [B, 640, 1, 32], β [B, 640, 1] (fp64)."""
    from exactcache.gdn import l2norm
    g = torch.Generator(device=device).manual_seed(seed)
    X = train_batch(fam, B, g, device)[0].double()
    kq = l2norm(X + noise * torch.randn(X.shape, generator=g, device=device, dtype=F64))
    k = torch.stack([kq, X], 2).reshape(B, -1, X.shape[-1])[:, :, None]
    b = torch.rand(B, k.shape[1], 1, generator=g, device=device, dtype=F64) * 0.8 + 0.1
    b[:, 0::2] = torch.rand(B, k.shape[1] // 2, 1, generator=g, device=device, dtype=F64) * 0.02 + 1e-3
    return k, b


def k3_errors(rule: str, fam: str | None, B: int = 2, seed: int = 6, device="cuda", masked: bool = False,
              keys: torch.Tensor | None = None) -> dict:
    """Контроль К3: путь обучения в fp32 (правило `icl_write` → ядро `AsymDeltaFn`) против явного правила
    `rule_reference` и пошаговой рекурсии состояния `precond.reference` в fp64, на 640 токенах ключей семейства
    (вопросы — шумные копии, β ≈ 0,007 на вопросах). → относительные ошибки нормы: выход и градиенты суммы ⟨o, случайный⟩
    по q, k, v, логиту β, log λ, log μ. masked — с маской записи перезапуска: на вопросах (чётные токены) β = 0.
    keys ([B, T, 1, d]) — свои ключи вместо ключей семейства (РК-В: настоящие ключи, вопрос и пример с одним x)."""
    from exactcache.gdn import l2norm
    from exactcache.precond import reference
    k0 = family_keys(fam, B, seed, device=device)[0] if keys is None else keys.to(device, F64)
    B = k0.shape[0]
    T, dv = k0.shape[1], D_VAL
    g = torch.Generator(device=device).manual_seed(seed + 1)
    q0 = k0 + 0.3 * torch.randn(k0.shape, generator=g, device=device, dtype=F64)
    v0 = torch.randn(B, T, 1, dv, generator=g, device=device, dtype=F64)
    b0 = torch.randn(B, T, 1, generator=g, device=device, dtype=F64)
    b0[:, 0::2] -= 5
    l0 = torch.tensor([0.1], dtype=F64, device=device).log()
    m0 = torch.tensor([4.0], dtype=F64, device=device).log()
    do = torch.randn(B, T, 1, dv, generator=g, device=device, dtype=F64)
    w0 = None
    if masked:
        w0 = torch.ones(B, T, 1, dtype=F64, device=device)
        w0[:, 0::2] = 0

    def run(dtype, rule_fn, kernel):
        xs = [t.to(dtype).clone().requires_grad_() for t in (q0, k0, v0, b0, l0, m0)]
        q, k, v, b, ll, lm = xs
        wr = None if w0 is None else w0.to(dtype)
        u, step = rule_fn(l2norm(k), torch.sigmoid(b), rule, ll.exp(), lm.exp(), write=wr)
        o = kernel(l2norm(q), l2norm(k), u, v, step)
        (o * do.to(dtype)).sum().backward()
        return o.detach().double(), [x.grad.double() if x.grad is not None else None for x in xs]

    o_ref, g_ref = run(F64, rule_reference, lambda q, k, u, v, s: reference(q, k, u, v, s, 1.0))
    o, g_got = run(torch.float32, icl_write, lambda q, k, u, v, s: AsymDeltaFn.apply(q, k, u, v, s, 1.0))
    out = {"выход": ((o - o_ref).norm() / o_ref.norm()).item()}
    for name, r, x in zip(("q", "k", "v", "β", "log λ", "log μ"), g_ref, g_got):
        out[name] = float("nan") if r is None else ((x - r).norm() / r.norm()).item()
    return out


def icl_write(k: torch.Tensor, beta: torch.Tensor, rule: str, lam: torch.Tensor | None = None,
              mu: torch.Tensor | None = None, write: torch.Tensor | None = None):
    """Ключ записи u и шаг для S_t = S_{t−1} + шаг_t · u_t (v_t − S_{t−1}ᵀk_t)ᵀ. Счёт в fp64, результат — в типе k.
    k: [B, T, H, d] (нормированные), beta: [B, T, H], lam, mu: [H] → u [B, T, H, d], шаг [B, T, H]; дифференцируемо.
    write ([B, T, H], 0/1; перезапуск РК-Б) — маска записи: β ← β·write у всех правил, поэтому токены с write = 0
    (вопросы) не пишутся (шаг 0) и не входят в суммы структур и РМНК; группы ранга 4 открывают только токены с
    write = 1. write = None — поведение первого запуска."""
    assert rule in RULES
    if write is not None:
        beta = beta * write
    if rule == "delta":
        return k, beta
    kd, bd, ld = k.to(F64), beta.to(F64), lam.to(F64)
    wd = None if write is None else write.to(F64)
    if rule == "rls":
        u, step = rls_write(kd, bd, ld, write=wd)
    elif rule == "groups4":
        u, step = groups_write(kd, bd, ld, mu.to(F64), r=4, write=wd)
    else:
        u, step = write_rule(kd, bd, rule + "_s", ld, mu=mu.to(F64))
    return u.to(k.dtype), step.to(k.dtype)


# ---------------------------------------------------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------------------------------------------------

class ICLMixer(WriteMixer):
    """Смеситель этапа РК-Б: `WriteMixer` (одна голова, без коротких свёрток), правило записи — `icl_write`.
    λ (`log_lam`, у всех правил, кроме дельты) и μ (`log_mu`, у diag, dlr1, groups4) — обучаемые, старт 1. Параметры
    λ и μ задаются константой, поэтому при одном сиде начальные веса у всех правил одинаковы.

    Перезапуск: mask_questions — на токенах с флагом вопроса β = 0 (маска записи `icl_write(write=1 − флаг)`);
    flag_gate — флаг входит в шлюз: β = σ(wᵀh + b + c·флаг), c (`flag_c`) обучается, старт flag0 = −8. Оба параметра
    константные, начальные веса остальных параметров при одном сиде те же.

    Починка общей составляющей (qk_from_x): ключ и запрос — только из x-части токена, k = normalize(W_k x),
    q = normalize(W_q x), W_k, W_q — D_KEY × d_k без сдвига; y, флаг и сдвиг входного слоя в них не входят. Значения и шлюз —
    из всего токена, как раньше. Проекции заменяются после создания базовых, поэтому без qk_from_x начальные веса прежние.
    d_x — размерность x (РК-В: 128), W_k, W_q — d_x × d_k."""

    def __init__(self, d_model: int, d_k: int, d_v: int, rule: str, lam0: float = 1.0, mu0: float = 1.0,
                 mask_questions: bool = False, flag_gate: bool = False, flag0: float = -8.0, qk_from_x: bool = False,
                 d_x: int = D_KEY):
        assert rule in RULES
        super().__init__(d_model, 1, d_k, d_v, rule=rule, lam0=lam0, conv=False)
        self.log_mu = nn.Parameter(torch.full((1,), math.log(mu0))) if rule in MU_RULES else None
        self.mask_questions = mask_questions
        self.flag_c = nn.Parameter(torch.full((1,), flag0)) if flag_gate else None
        self.qk_from_x = qk_from_x
        if qk_from_x:
            self.q_proj = nn.Linear(d_x, self.H * d_k, bias=False)
            self.k_proj = nn.Linear(d_x, self.H * d_k, bias=False)

    def lam_mu(self):
        lam = self.log_lam.float().exp().clamp(min=1e-4) if self.log_lam is not None else None
        mu = self.log_mu.float().exp() if self.log_mu is not None else None
        return lam, mu

    def gate_params(self) -> list:
        """Параметры шлюза β (b_proj и c) — без затухания весов в побочной проверке; без флага в шлюзе — пусто."""
        return [] if self.flag_c is None else [self.b_proj.weight, self.b_proj.bias, self.flag_c]

    def forward(self, x, stats=None, flag=None, xin=None):
        """flag: [B, T] — флаг вопроса из входа (нужен при mask_questions или flag_gate); xin: [B, T, d_x] — x-часть
        токенов (нужна при qk_from_x)."""
        B, T, _ = x.shape
        H, dk, dv = self.H, self.dk, self.dv
        src = x
        if self.qk_from_x:
            assert xin is not None, "qk_from_x: нужна x-часть токенов"
            src = xin
        q = F.normalize(self.q_proj(src).view(B, T, H, dk).float(), dim=-1)
        k = F.normalize(self.k_proj(src).view(B, T, H, dk).float(), dim=-1)
        v = self.v_proj(x).view(B, T, H, dv).float()
        logit = self.b_proj(x).float()
        if self.flag_c is not None:
            logit = logit + self.flag_c * flag.float().unsqueeze(-1)
        beta = torch.sigmoid(logit)
        write = (1 - flag.float()).unsqueeze(-1).expand(B, T, H) if self.mask_questions else None
        with torch.autocast("cuda", enabled=False):
            lam, mu = self.lam_mu()
            u, step = icl_write(k, beta, self.rule, lam, mu, write)
            if stats is not None:                                # β (с маской — та, что пишет) и шаг: [B, T, H]
                stats["beta"], stats["step"] = (beta if write is None else beta * write).detach(), step.detach()
            o = AsymDeltaFn.apply(q, k, u, v, step, 1.0)
        return self.o_proj(o.reshape(B, T, -1).to(x.dtype))


class ICLNet(nn.Module):
    """Вход [x; y; флаг] → n_layers × (RMSNorm → смеситель, RMSNorm → MLP) → RMSNorm → выход в 64 числа на вопросах.
    Порядок создания модулей — как у `MQARNet`. mask_questions, flag_gate — режимы перезапуска, qk_from_x — починка
    общей составляющей (`ICLMixer`); по умолчанию — слой первого запуска. d_x — размерность x в токене (РК-В: 128,
    вход — d_x + d_v + 1 чисел)."""

    def __init__(self, rule: str, d_model: int = 128, n_layers: int = 1, d_k: int = D_KEY, d_v: int = D_VAL,
                 mask_questions: bool = False, flag_gate: bool = False, qk_from_x: bool = False, d_x: int = D_KEY):
        super().__init__()
        self.qk_from_x, self.d_x = qk_from_x, d_x
        self.emb = nn.Linear(d_x + d_v + 1, d_model)
        self.mix = nn.ModuleList(ICLMixer(d_model, d_k, d_v, rule, mask_questions=mask_questions, flag_gate=flag_gate,
                                          qk_from_x=qk_from_x, d_x=d_x)
                                 for _ in range(n_layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
                                 for _ in range(n_layers))
        self.n1 = nn.ModuleList(nn.RMSNorm(d_model) for _ in range(n_layers))
        self.n2 = nn.ModuleList(nn.RMSNorm(d_model) for _ in range(n_layers))
        self.nf = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, d_v)

    def no_decay(self) -> list:
        """Параметры без затухания весов (шлюз β при флаге в шлюзе); иначе пусто."""
        return [p for mx in self.mix for p in mx.gate_params()]

    def forward(self, tok, stats=None):
        h = self.emb(tok)
        flag = tok[..., -1]
        xin = tok[..., :self.d_x] if self.qk_from_x else None
        for i, (mx, ml, a, b) in enumerate(zip(self.mix, self.mlp, self.n1, self.n2)):
            h = h + mx(a(h), None if stats is None else stats.setdefault(i, {}), flag, xin)
            h = h + ml(b(h))
        return self.head(self.nf(h[:, 0::2]))                   # предсказания на вопросах: [B, P, 64]


# ---------------------------------------------------------------------------------------------------------------------
# Оценка и обучение
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: ICLNet, data: dict, batch: int = 64) -> dict:
    """Риск по окнам из 32 вопросов для каждой последовательности: risk [n, P/32] (fp64, на ЦП); окно w — пары
    32w + 1 … 32w + 32, риск окна — Σ‖ŷ_i − Aᵀx_i‖² / Σ‖Aᵀx_i‖² (цели без шума). В РК-Б P = 320, окна 1, 3, 9 —
    n/d = 2, 4, 10; в РК-В P = 512, окна 7 и 15 — n/d = 2 и 4. Ещё средние по окнам: β на вопросах и на примерах, шаг на
    примерах (beta_q, beta_e, step_e: [P/32]). Данные могут лежать на ЦП: батч переносится на устройство модели."""
    was = model.training
    model.eval()
    X, XA, Y = data["X"], data["XA"], data["Y"]
    par = next(model.parameters(), None)
    dev = X.device if par is None else par.device
    n, nw = X.shape[0], X.shape[1] // WIN
    risk = torch.empty(n, nw, dtype=F64)
    sums = {key: torch.zeros(nw, dtype=F64, device=dev) for key in ("beta_q", "beta_e", "step_e")}
    for s in range(0, n, batch):
        sl = slice(s, s + batch)
        st = {}
        xa = XA[sl].to(dev)
        pred = model(tokens(X[sl].to(dev), Y[sl].to(dev)), st)
        b = pred.shape[0]
        err = (pred.double() - xa.double()).square().sum(-1).view(b, nw, WIN).sum(-1)
        den = xa.double().square().sum(-1).view(b, nw, WIN).sum(-1)
        risk[sl] = (err / den).cpu()
        be, stp = st[0]["beta"][..., 0].double(), st[0]["step"][..., 0].double()     # [b, 640]
        sums["beta_q"] += be[:, 0::2].reshape(b, nw, WIN).sum((0, 2))
        sums["beta_e"] += be[:, 1::2].reshape(b, nw, WIN).sum((0, 2))
        sums["step_e"] += stp[:, 1::2].reshape(b, nw, WIN).sum((0, 2))
    model.train(was)
    return {"risk": risk, **{key: (v / (n * WIN)).cpu() for key, v in sums.items()}}


def seq_loss(pred: torch.Tensor, Y: torch.Tensor, loss: str = "mse") -> torch.Tensor:
    """Потери обучения по предсказаниям на вопросах pred и наблюдаемым y (оба [n, P, d_v]).
    mse    — средний квадрат ошибки по всем вопросам и выходам батча (РК-Б и первый запуск РК-В);
    logmse — среднее по последовательностям от ln MSE_s, MSE_s — средний квадрат ошибки последовательности s по всем её
             вопросам и выходам (перезапуск РК-В: каждая последовательность весит по относительной ошибке)."""
    if loss == "mse":
        return F.mse_loss(pred, Y)
    if loss == "logmse":
        return (pred - Y).square().mean((1, 2)).log().mean()
    raise ValueError(f"неизвестные потери: {loss}")


def train(model: ICLNet, fam, steps: int, lr: float, seed: int, val: dict | None = None, batch: int = 64,
          wd: float = 0.1, warmup: float = 0.05, n_evals: int = 10, log=print, device="cuda", track: dict | None = None,
          loss: str = "mse"):
    """Обучение как `exactcache.mqar.train`: AdamW (β 0,9 / 0,98, затухание весов 0,1), линейный разогрев 5% и косинус,
    обрезка градиента 1,0; на каждом шаге — свежий батч семейства (генератор с сидом прогона). Потери — `seq_loss`:
    по умолчанию средний квадрат ошибки по всем вопросам против наблюдаемых y_i, loss = "logmse" — среднее по
    последовательностям от ln MSE_s (перезапуск РК-В). Без bf16: риск ~10⁻³ требует точности fp32. Параметры из
    `model.no_decay()` (шлюз β при флаге в шлюзе) — без затухания весов. fam — имя семейства или функция
    (n, генератор, устройство) → (X, Y): `real_batch` и `mix_batch` этапа РК-В.

    val — валидационные данные: риск n/d = 10 после каждой 1/n_evals доли шагов. track — если задан, туда же пишутся
    средние β на вопросах и примерах и шаг на примерах по валидации ({шаг: {...}}). → (секунды обучения без оценок,
    средние потери по 100 шагов, {шаг: валидационный риск})."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    nd = {id(p) for p in model.no_decay()}
    params = model.parameters() if not nd else [
        {"params": [p for p in model.parameters() if id(p) not in nd]},
        {"params": [p for p in model.parameters() if id(p) in nd], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.98), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(warmup * steps))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    every = max(1, steps // n_evals)
    losses, curve = [], {}
    run_loss = torch.zeros((), device=device)
    sec = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(steps):
        X, Y = fam(batch, gen, device) if callable(fam) else train_batch(fam, batch, gen, device)
        lval = seq_loss(model(tokens(X, Y)), Y, loss)
        opt.zero_grad(set_to_none=True)
        lval.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += lval.detach()
        if (s + 1) % 100 == 0:
            avg = run_loss.item() / 100
            if not math.isfinite(avg):
                raise RuntimeError(f"неконечная потеря к шагу {s + 1}")
            losses.append(avg)
            run_loss.zero_()
        if val is not None and ((s + 1) % every == 0 or s + 1 == steps):
            torch.cuda.synchronize()
            sec += time.perf_counter() - t0
            ev = evaluate(model, val)
            r = ev["risk"][:, -1].mean().item()
            curve[s + 1] = r
            extra = ""
            if track is not None:
                track[s + 1] = {key: ev[key].mean().item() for key in ("beta_q", "beta_e", "step_e")}
                extra = f", β: вопросы {track[s + 1]['beta_q']:.2e}, примеры {track[s + 1]['beta_e']:.3f}"
            log(f"шаг {s + 1}/{steps}: потеря {losses[-1] if losses else float('nan'):.5f}, валидационный риск {r:.5f}"
                f"{extra}, {sec:.0f} с")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
    torch.cuda.synchronize()
    sec += time.perf_counter() - t0
    return sec, losses, curve


# ---------------------------------------------------------------------------------------------------------------------
# Этап РК-В: настоящие ключи, смесь семейств, опорные правила без обучения
# ---------------------------------------------------------------------------------------------------------------------

def load_real_keys(dump, texts, n_pairs: int) -> torch.Tensor:
    """Первые n_pairs ключей текстов из выгрузки этапа 1 (`LXX.k.npy`: [тексты, токены, головы, d], fp16, файл на слой)
    → [len(texts), слоёв × голов, n_pairs, d] fp16 на ЦП. Головы — в порядке «слой, затем голова»: у DeltaNet 340M номер
    головы 8·слой + голова. Нормировка — при сборке последовательностей, в fp64."""
    files = sorted(Path(dump).glob("L??.k.npy"))
    if not files:
        raise FileNotFoundError(f"нет выгрузки ключей в {dump}")
    t = list(texts)
    parts = []
    for f in files:
        k = np.load(f, mmap_mode="r")
        parts.append(np.ascontiguousarray(k[t, :n_pairs].transpose(0, 2, 1, 3)))      # [тексты, головы, n, d]
    return torch.from_numpy(np.concatenate(parts, 1))


def real_batch(K: torch.Tensor, n: int, gen: torch.Generator, device="cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """n свежих последовательностей на настоящих ключах (обучение РК-В). K [тексты, головы, P, d] — ключи обучающих
    текстов на устройстве; текст и голова — случайные, равновероятно; A [d, 64] с элементами N(0, 1) и шум N(0, σ²) —
    свежие. → X [n, P, d] (строки единичной длины), Y [n, P, 64]; fp32."""
    nt, nh, P, d = K.shape
    ti = torch.randint(nt, (n,), generator=gen, device=device)
    hi = torch.randint(nh, (n,), generator=gen, device=device)
    X = unit_rows(K[ti, hi].to(F64))
    A = torch.randn(n, d, D_VAL, generator=gen, device=device, dtype=F64)
    Y = X @ A + math.sqrt(SIGMA2) * torch.randn(n, P, D_VAL, generator=gen, device=device, dtype=F64)
    return X.float(), Y.float()


def real_eval_data(K: torch.Tensor, texts, seed: int = SEED, shuffle: bool = False) -> dict:
    """Фиксированные последовательности на настоящих ключах (валидация и тест РК-В): все пары (голова, текст) в порядке
    «голова, затем текст» → X, XA (цели без шума), Y = XA + σZ: [головы × тексты, P, ·] fp32 на ЦП; heads, texts — номера.
    K — ключи этих текстов [len(texts), головы, P, d], texts — их номера в выгрузке. A и шум — от генератора на ЦП с сидом
    seed + 7919·голова + 104 729·текст (форма сида — как в `icl.real_block`). shuffle — те же пары и тот же шум
    в случайном порядке: перестановка своя у текста (сид seed + 1000 + текст) и общая для всех голов."""
    nt, nh, P, d = K.shape
    texts = list(texts)
    perms = [torch.from_numpy(np.random.default_rng(seed + 1000 + t).permutation(P)) for t in texts]
    X = torch.empty(nh * nt, P, d)
    XA = torch.empty(nh * nt, P, D_VAL)
    Y = torch.empty(nh * nt, P, D_VAL)
    for h in range(nh):
        x = unit_rows(K[:, h].to(F64))                                                  # [тексты, P, d]
        for j, t in enumerate(texts):
            gen = torch.Generator().manual_seed(seed + 7919 * h + 104_729 * t)
            A = torch.randn(d, D_VAL, generator=gen, dtype=F64)
            z = torch.randn(P, D_VAL, generator=gen, dtype=F64)
            xj = x[j]
            if shuffle:
                xj, z = xj[perms[j]], z[perms[j]]
            xa = xj @ A
            i = h * nt + j
            X[i], XA[i], Y[i] = xj.float(), xa.float(), (xa + math.sqrt(SIGMA2) * z).float()
    return {"X": X, "XA": XA, "Y": Y, "heads": torch.arange(nh).repeat_interleave(nt),
            "texts": torch.tensor(texts).repeat(nh)}


def mix_batch(n: int, gen: torch.Generator, device="cuda", fams=FAMS) -> tuple[torch.Tensor, torch.Tensor]:
    """Смесь семейств (контроль «смесь форм» этапа РК-В): семейство своё у каждой последовательности, равновероятно,
    дальше — как `train_batch`. → X [n, 320, 32], Y [n, 320, 64], fp32; последовательности сгруппированы по семействам."""
    idx = torch.randint(len(fams), (n,), generator=gen, device=device)
    counts = torch.bincount(idx, minlength=len(fams)).tolist()
    parts = [train_batch(f, c, gen, device) for f, c in zip(fams, counts) if c > 0]
    return torch.cat([x for x, _ in parts]), torch.cat([y for _, y in parts])


def window_risk(pred: torch.Tensor, xa: torch.Tensor) -> torch.Tensor:
    """Риск по окнам из 32 вопросов: Σ‖ŷ_i − Aᵀx_i‖² / Σ‖Aᵀx_i‖² → [n, P/32] fp64 на ЦП (как в `evaluate`)."""
    n = pred.shape[0]
    pred, xa = pred.double(), xa.to(pred.device).double()
    err = (pred - xa).square().sum(-1).view(n, -1, WIN).sum(-1)
    den = xa.square().sum(-1).view(n, -1, WIN).sum(-1)
    return (err / den).cpu()


@torch.no_grad()
def online_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = SIGMA2, chunk: int = 512, device="cuda") -> torch.Tensor:
    """Точный РМНК без обучения (1 шкалы РК-В): ŷ_i = x_iᵀ(λI + Σ_{j<i} x_j x_jᵀ)⁻¹ Σ_{j<i} x_j y_jᵀ. При A ~ N(0, I),
    шуме N(0, σ²) и λ = σ² это апостериорное среднее — лучшее возможное предсказание. Рекурсия Шермана — Моррисона в fp64,
    кусками по chunk последовательностей. X [n, P, d], Y [n, P, d_v] → ŷ [n, P, d_v] fp64 на ЦП."""
    n, P, d = X.shape
    out = torch.empty(n, P, Y.shape[-1], dtype=F64)
    for s in range(0, n, chunk):
        x, y = X[s:s + chunk].to(device, F64), Y[s:s + chunk].to(device, F64)
        b = x.shape[0]
        Pi = torch.eye(d, dtype=F64, device=device).repeat(b, 1, 1) / lam
        W = x.new_zeros(b, d, Y.shape[-1])
        pred = x.new_empty(b, P, Y.shape[-1])
        for i in range(P):
            xi = x[:, i]
            pred[:, i] = (xi.unsqueeze(1) @ W).squeeze(1)
            px = (Pi @ xi.unsqueeze(-1)).squeeze(-1)
            gain = px / (1 + (xi * px).sum(-1, keepdim=True))
            W += gain.unsqueeze(-1) * (y[:, i] - pred[:, i]).unsqueeze(1)
            Pi -= gain.unsqueeze(-1) * px.unsqueeze(1)
        out[s:s + b] = pred.cpu()
    return out


@torch.no_grad()
def untrained_risk(data: dict, rule: str, beta: float = 1.0, lam: float | None = None, mu: float | None = None,
                   batch: int = 256, device="cuda") -> torch.Tensor:
    """Правило без обучения по риску РК-Б и РК-В: k = q = x, значения y, пишутся только примеры; вопрос i читается из
    состояния после i − 1 примеров (S_{i−1}ᵀx_i). delta — шаг β. diag, dlr1 — `icl_write` при постоянном β:
    P = λI + βΣkkᵀ = β(λ'I + Σkkᵀ), поэтому u и шаг μβg/(1 + μβg) зависят только от λ' = λ/β и μ, и правило считается
    при β = 1 (lam — это λ'). Ядро `AsymDeltaFn` в fp32, как у обученного слоя (так же — `untrained_reference` РК-Б).
    → риск по окнам [n, P/32] fp64 на ЦП."""
    assert rule in ("delta", "diag", "dlr1")
    X, XA, Y = data["X"], data["XA"], data["Y"]
    n, P, _ = X.shape
    out = torch.empty(n, P // WIN, dtype=F64)
    for s in range(0, n, batch):
        x, xa, y = (t[s:s + batch].to(device) for t in (X, XA, Y))
        b = x.shape[0]
        k = x[:, :, None].contiguous()
        if rule == "delta":
            u, step = k, torch.full((b, P, 1), beta, device=device)
        else:
            u, step = icl_write(k, torch.ones(b, P, 1, device=device), rule, torch.tensor([lam], device=device),
                                None if mu is None else torch.tensor([mu], device=device))
        q = torch.cat([x[:, 1:], torch.zeros_like(x[:, :1])], 1)[:, :, None].contiguous()   # после примера t — вопрос t + 1
        o = AsymDeltaFn.apply(q, k, u.contiguous(), y[:, :, None].contiguous(), step.contiguous(), 1.0)[:, :, 0]
        pred = torch.cat([torch.zeros_like(o[:, :1]), o[:, :-1]], 1)
        out[s:s + b] = window_risk(pred, xa)
    return out
