"""Предобусловленная запись в готовой DeltaNet без обучения (путеводитель, Д12–Д17; разведка — scripts/explore_precond.py).

Правило дельты пишет пару по её ключу: S ← S + β k (v − Sᵀk)ᵀ. Предобусловленная запись меняет только ключ записи:

    r_t = v_t − S_{t−1}ᵀ k_t,   u_t = M_t k_t / (k_tᵀ M_t k_t),   S_t = S_{t−1} + β_t u_t r_tᵀ,   o_t = scale · S_tᵀ q_t,

M_t ≈ P_t⁻¹, P_t = λI + Σ_{i<t} k_i k_iᵀ — по прошлым ключам головы. Условие k_tᵀu_t = 1 сохраняет поправку дельты на текущем
ключе (S_tᵀk_t = S_{t−1}ᵀk_t + β_t r_t), а помехи на прошлых ключах меньше. Варианты M_t:
    delta — M = I, u = k (исходная модель, но через тот же путь счёта в fp32: контроль);
    diag  — диагональ P_t;
    dlr1  — P_t ≈ diag(λ + Σk² − (Σk)²/t) + (Σk)(Σk)ᵀ/t: точная диагональ и среднее направление, формула Шермана–Моррисона;
    full  — точная P_t⁻¹ (пошагово формулой Шермана–Моррисона в fp64), ориентир.
u_t зависит только от ключей, поэтому все u считаются заранее, а дальше работает блочное ядро с разными ключами чтения (k)
и записи (u) из fla (`precond_gated_delta_rule`: несимметричная KKᵀ, WY-форма, проход по блокам), затухания нет.
"""
from __future__ import annotations

import importlib
from contextlib import contextmanager

import torch

from exactcache.gdn import l2norm

F64 = torch.float64
VARIANTS = ("delta", "diag", "dlr1", "full")


def write_keys(k: torch.Tensor, variant: str, lam: float) -> torch.Tensor:
    """Ключи записи u: [B, T, H, d] по нормированным ключам k той же формы. Счёт в fp64, результат в типе k."""
    if variant == "delta":
        return k
    kd = k.to(F64)
    B, T, H, d = kd.shape
    if variant == "full":
        return _full_keys(kd, lam).to(k.dtype)
    s1 = torch.cumsum(kd, 1) - kd                                   # Σ_{i<t} k_i
    s2 = torch.cumsum(kd * kd, 1) - kd * kd                         # Σ_{i<t} k_i²
    if variant == "diag":
        mk = kd / (lam + s2)
    elif variant == "dlr1":
        cnt = torch.arange(T, device=k.device, dtype=F64).view(1, T, 1, 1)      # число прошлых ключей
        c = cnt.clamp(min=1)
        dc = lam + (s2 - s1 * s1 / c).clamp(min=0)
        a = s1 / c.sqrt()
        dk, da = kd / dc, a / dc
        mk = dk - da * ((a * dk).sum(-1, keepdim=True) / (1 + (a * da).sum(-1, keepdim=True)))
        mk = torch.where(cnt == 0, kd / lam, mk)
    else:
        raise ValueError(variant)
    return (mk / (kd * mk).sum(-1, keepdim=True)).to(k.dtype)


def _full_keys(kd: torch.Tensor, lam: float) -> torch.Tensor:
    B, T, H, d = kd.shape
    Pinv = torch.eye(d, device=kd.device, dtype=F64).repeat(B, H, 1, 1) / lam
    out = torch.empty_like(kd)
    for t in range(T):
        k = kd[:, t]                                                 # [B, H, d]
        pk = (Pinv @ k.unsqueeze(-1)).squeeze(-1)
        g = (pk * k).sum(-1, keepdim=True)
        out[:, t] = pk / g
        Pinv -= (pk / (1 + g)).unsqueeze(-1) * pk.unsqueeze(-2)
    return out


def asym_delta(q, k, u, v, beta, scale):
    """Блочное ядро fla: o_t = scale · S_tᵀ q_t, S_t = S_{t−1} + β_t u_t (v_t − S_{t−1}ᵀ k_t)ᵀ, S_0 = 0.
    q, k, u: [B, T, H, d_k], v: [B, T, H, d_v], beta: [B, T, H] — все одного типа (fp32)."""
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.common.chunk_o import chunk_fwd_o
    from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
    from fla.ops.precond_gated_delta_rule.chunk_precond_kkt_fwd import chunk_precond_kkt_fwd
    from fla.ops.utils import solve_tril

    g = torch.zeros_like(beta, dtype=torch.float32)
    A = chunk_precond_kkt_fwd(k=k, k_precond=u, g=g, beta=beta, chunk_size=64, output_dtype=torch.float32)
    A = solve_tril(A=A, output_dtype=k.dtype)
    w, vv = chunk_gated_delta_rule_fwd_wy(k=k, v=v, beta=beta, A=A, g=g)
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(k=u, w=w, u=vv, g=None, initial_state=None, output_final_state=False)
    return chunk_fwd_o(q=q, k=u, v=v_new, h=h, g=None, scale=scale)


def reference(q, k, u, v, beta, scale):
    """Медленный эталон asym_delta: пошаговая рекурсия в fp64. Для тестов и проверки на данных."""
    q, k, u, v, beta = (t.to(F64) for t in (q, k, u, v, beta))
    B, T, H, dk = k.shape
    S = torch.zeros(B, H, dk, v.shape[-1], dtype=F64, device=k.device)
    out = torch.empty(B, T, H, v.shape[-1], dtype=F64, device=k.device)
    for t in range(T):
        r = v[:, t] - (k[:, t].unsqueeze(-2) @ S).squeeze(-2)
        S = S + (beta[:, t, :, None] * u[:, t]).unsqueeze(-1) * r.unsqueeze(-2)
        out[:, t] = scale * (q[:, t].unsqueeze(-2) @ S).squeeze(-2)
    return out


@contextmanager
def precond_write(model, variant: str, lam: float = 1.0, sink: dict | None = None):
    """Пока открыт контекст, слои DeltaNet модели (fla) пишут в состояние по ключам u (variant, λ).
    sink — словарь для проверки: sink[номер слоя] = (q, k, u, v, beta, scale, o) последнего вызова, fp32."""
    assert variant in VARIANTS
    from exactcache.dump import delta_layers
    module = importlib.import_module("fla.layers.delta_net")
    orig_chunk, orig_rec = module.chunk_delta_rule, module.fused_recurrent_delta_rule
    layers = delta_layers(model, "deltanet")
    current = {"layer": None}
    hooks = [mod.register_forward_pre_hook(lambda mod_, a, i=i: current.update(layer=i)) for i, mod in layers]

    def wrapped(q, k, v, beta, initial_state=None, output_final_state=False, cu_seqlens=None,
                use_qk_l2norm_in_kernel=False, scale=None, **kw):
        assert initial_state is None and cu_seqlens is None and not kw, "только целые тексты без кэша генерации"
        dt = v.dtype
        q, k, v, beta = q.float(), k.float(), v.float(), beta.float()
        if use_qk_l2norm_in_kernel:
            q, k = l2norm(q), l2norm(k)
        scale = scale or q.shape[-1] ** -0.5
        u = write_keys(k, variant, lam)
        o = asym_delta(q, k, u, v, beta, scale)
        if sink is not None:
            sink[current["layer"]] = (q, k, u, v, beta, scale, o)
        return o.to(dt), None

    module.chunk_delta_rule = wrapped
    module.fused_recurrent_delta_rule = wrapped                     # короткие входы (≤ 64 токенов) — тем же путём
    try:
        yield layers
    finally:
        module.chunk_delta_rule, module.fused_recurrent_delta_rule = orig_chunk, orig_rec
        for h in hooks:
            h.remove()


# ---------------------------------------------------------------------------------------------------------------------
# Дообучение (этап ПД): блочное ядро с обратным проходом и запись «диагональ + ранг 1» с нормированными суммами.
# ---------------------------------------------------------------------------------------------------------------------

def write_keys_norm(k: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """dlr1 по средним вместо сумм: P̄_t = λ_h I + diag(m₂ − k̄²) + k̄k̄ᵀ, k̄ = Σ_{i<t}k_i / t, m₂ = Σ_{i<t}k_i² / t.

    Так как u не зависит от масштаба M, это та же запись, что dlr1 с λ_t = λ_h · t: сила предобусловливания не растёт
    с длиной текста (на этапе ПЗ при постоянном λ вред рос с позицией). При λ_h → ∞ запись переходит в дельту.
    k: [B, T, H, d] (нормированные, fp32), lam: [H] (> 0, с градиентом) → u: [B, T, H, d]; дифференцируемо."""
    B, T, H, d = k.shape
    s1 = torch.cumsum(k, 1) - k
    s2 = torch.cumsum(k * k, 1) - k * k
    cnt = torch.arange(T, device=k.device, dtype=k.dtype).view(1, T, 1, 1)
    c = cnt.clamp(min=1)
    a, m2 = s1 / c, s2 / c
    D = lam.view(1, 1, H, 1) + (m2 - a * a).clamp(min=0)
    dk, da = k / D, a / D
    mk = dk - da * ((a * dk).sum(-1, keepdim=True) / (1 + (a * da).sum(-1, keepdim=True)))
    u = mk / (k * mk).sum(-1, keepdim=True)
    return torch.where(cnt == 0, k, u)


class AsymDeltaFn(torch.autograd.Function):
    """То же, что asym_delta, с обратным проходом: внутренние функции fla `precond_gated_delta_rule` (несимметричная
    WY-форма) без их адаптивного ключа записи; затухания нет (g = 0). Градиенты — по q, k, u, v, β."""

    @staticmethod
    def forward(ctx, q, k, u, v, beta, scale):
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from fla.ops.common.chunk_o import chunk_fwd_o
        from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
        from fla.ops.precond_gated_delta_rule.chunk_precond_kkt_fwd import chunk_precond_kkt_fwd
        from fla.ops.utils import solve_tril
        q, k, u, v, beta = (t.contiguous() for t in (q, k, u, v, beta))
        g = torch.zeros_like(beta, dtype=torch.float32)
        A = chunk_precond_kkt_fwd(k=k, k_precond=u, g=g, beta=beta, chunk_size=64, output_dtype=torch.float32)
        A = solve_tril(A=A, output_dtype=k.dtype)
        w, vv = chunk_gated_delta_rule_fwd_wy(k=k, v=v, beta=beta, A=A, g=g)
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(k=u, w=w, u=vv, g=g, initial_state=None, output_final_state=False)
        o = chunk_fwd_o(q=q, k=u, v=v_new, h=h, g=g, scale=scale)
        ctx.save_for_backward(q, k, u, v, beta, A)
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx, do):
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
        from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local
        from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
        from fla.ops.precond_gated_delta_rule.chunk_precond_wy_bwd import prepare_precond_wy_repr_bwd
        q, k, u, v, beta, A = ctx.saved_tensors
        scale, do = ctx.scale, do.contiguous()
        g = torch.zeros_like(beta, dtype=torch.float32)
        w, vv = chunk_gated_delta_rule_fwd_wy(k=k, v=v, beta=beta, A=A, g=g)
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(k=u, w=w, u=vv, g=g, initial_state=None, output_final_state=False)
        dv = chunk_bwd_dv_local(q=q, k=u, do=do, g=g, scale=scale)
        dh, _, dv = chunk_gated_delta_rule_bwd_dhu(q=q, k=u, w=w, do=do, dv=dv, g=g, h0=None, dht=None, scale=scale)
        dq, du, dw, _ = chunk_bwd_dqkwg(q=q, k=u, v=v_new, do=do, h=h, dh=dh, w=w, g=g, dv=dv, scale=scale)
        dk, du_wy, dv, dbeta, _ = prepare_precond_wy_repr_bwd(k=k, k_precond=u, v=v, beta=beta, g=g, A=A, dw=dw, du=dv)
        return dq, dk, du + du_wy, dv, dbeta, None


_compiled = {}


@contextmanager
def precond_train(model, variant: str, log_lam: torch.Tensor | None = None, compile_keys: bool = False):
    """Слои DeltaNet считаются через AsymDeltaFn (с градиентами): variant "delta" — u = k (контроль),
    "dlr1n" — u = write_keys_norm(k, exp(log_lam[слой])). log_lam: [число слоёв, H] — обучаемый параметр.
    compile_keys — write_keys_norm через torch.compile (при обучении: форма постоянна; те же числа, в 5–6 раз быстрее)."""
    assert variant in ("delta", "dlr1n")
    wk = write_keys_norm
    if compile_keys:
        wk = _compiled.setdefault("wk", torch.compile(write_keys_norm, dynamic=False))
    from exactcache.dump import delta_layers
    module = importlib.import_module("fla.layers.delta_net")
    orig_chunk, orig_rec = module.chunk_delta_rule, module.fused_recurrent_delta_rule
    layers = delta_layers(model, "deltanet")
    pos = {i: j for j, (i, _) in enumerate(layers)}
    current = {"layer": None}
    hooks = [mod.register_forward_pre_hook(lambda mod_, a, i=i: current.update(layer=i)) for i, mod in layers]

    def wrapped(q, k, v, beta, initial_state=None, output_final_state=False, cu_seqlens=None,
                use_qk_l2norm_in_kernel=False, scale=None, **kw):
        assert initial_state is None and cu_seqlens is None and not kw
        dt = v.dtype
        q, k, v, beta = q.float(), k.float(), v.float(), beta.float()
        if use_qk_l2norm_in_kernel:
            q, k = l2norm(q), l2norm(k)
        scale = scale or q.shape[-1] ** -0.5
        u = k if variant == "delta" else wk(k, log_lam[pos[current["layer"]]].float().exp())
        return AsymDeltaFn.apply(q, k, u, v, beta, scale).to(dt), None

    module.chunk_delta_rule = wrapped
    module.fused_recurrent_delta_rule = wrapped
    try:
        yield layers
    finally:
        module.chunk_delta_rule, module.fused_recurrent_delta_rule = orig_chunk, orig_rec
        for h in hooks:
            h.remove()


# ---------------------------------------------------------------------------------------------------------------------
# Слой с нуля (этап ПМ): направление записи и шаг от нагрузки по статистике, взвешенной силой записи.
# ---------------------------------------------------------------------------------------------------------------------

RULES = ("delta", "diag", "dlr1", "diag_s", "dlr1_s", "rls")


def decayed_sum(x: torch.Tensor, gamma: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """Сумма прошлого с забыванием: a_t = Σ_{i<t} γ^{t−i} x_i, то есть a_0 = 0, a_t = γ (a_{t−1} + x_{t−1}).

    Счёт в два уровня: внутри блока — матрица степеней γ^{i−j}, между блоками — перенос с множителем γ^C. Используются
    только неотрицательные степени γ, поэтому при малом γ и длинном тексте счёт не теряет точность.
    x: [B, T, H, ...], gamma: [H] из (0, 1] → [B, T, H, ...]; дифференцируемо по x и γ. При γ = 1 это cumsum(x) − x."""
    B, T, H = x.shape[:3]
    tail = x.shape[3:]
    C = min(chunk, T)
    n = -(-T // C)
    y = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)                       # y_t = x_{t−1}
    if n * C != T:
        y = torch.cat([y, y.new_zeros(B, n * C - T, H, *tail)], 1)
    y = y.reshape(B, n, C, H, -1)
    g = gamma.to(x.dtype)
    i = torch.arange(C, device=x.device)
    W1 = (g.view(H, 1, 1) ** (i.view(C, 1) - i.view(1, C)).clamp(min=0)).tril()     # [H, C, C]: γ^{i−j} при i ≥ j
    local = torch.einsum("hij,bnjhd->bnihd", W1, y)                                 # Σ_{j≤i} γ^{i−j} y_j внутри блока
    if n > 1:
        m = torch.arange(n, device=x.device)
        W2 = ((g ** C).view(H, 1, 1) ** (m.view(n, 1) - 1 - m.view(1, n)).clamp(min=0)).tril(-1)   # γ^{C(n−1−m)}, m < n
        carry = torch.einsum("hnm,bmhd->bnhd", W2, local[:, :, -1])                 # итог прошлых блоков на входе блока
        local = local + (g.view(1, 1, 1, H, 1) ** (i.view(1, 1, C, 1, 1) + 1)) * carry.unsqueeze(2)
    return (local.reshape(B, n * C, H, -1)[:, :T] * g.view(1, 1, H, 1)).reshape(x.shape)


def write_rule(k: torch.Tensor, beta: torch.Tensor, rule: str, lam: torch.Tensor | None = None,
               decay: torch.Tensor | None = None, mu: torch.Tensor | None = None):
    """Ключ записи u и шаг записи для S_t = S_{t−1} + шаг_t · u_t (v_t − S_{t−1}ᵀk_t)ᵀ.

    Точность памяти — по тому, что в неё уже записано: P_{t−1} = λI + Σ_{i<t} β_i k_i k_iᵀ (вес пары — её сила записи β,
    как во взвешенном МНК). Обозначим M ≈ P_{t−1}⁻¹ и нагрузку g = k_tᵀ M k_t. Правила:
        delta  — u = k, шаг β (контроль тем же путём счёта);
        diag   — диагональ: P ≈ diag(λ + Σβk²), u = Mk/g, шаг β (только направление; этап ЯМ2);
        dlr1   — «диагональ + ранг 1»: P ≈ λI + diag(Σβk² − (Σβk)²/Σβ) + (Σβk)(Σβk)ᵀ/Σβ, u = Mk/g, шаг β;
        diag_s — диагональ: P ≈ diag(λ + Σβk²), u = Mk/g, шаг от нагрузки βg/(1 + βg);
        dlr1_s — «диагональ + ранг 1» и шаг от нагрузки βg/(1 + βg);
        rls    — точный взвешенный РМНК: G = λI + K̃K̃ᵀ = LLᵀ, K̃ = diag(√β)K, W = L⁻¹K̃; u_t = w_t/(k_tᵀw_t),
                 шаг 1 − λ/L_tt² (то же βg/(1 + βg) с точной P⁻¹). Ориентир: O(T³) на текст, счёт в fp64.
    Шаг от нагрузки — шаг РМНК: чем больше в памяти уже записано вдоль ключа (g мал), тем слабее запись.

    decay (γ: [H] из (0, 1], только diag, diag_s и dlr1_s) — забывание в оценке нагрузки, как в РМНК с забыванием
    P_t = γP_{t−1} + β_t k_t k_tᵀ: суммы Σ_{i<t} заменяются на Σ_{i<t} γ^{t−i}; шаг той же формы βg/(1 + βg). Отличие от
    точного РМНК с забыванием: начальная точность λ не затухает (у точного она λγ^t) — так оценка не вырождается на
    длинном тексте. Состояние S не затухает. При γ = 1 это правило без забывания; при γ → 0 суммы прошлого исчезают,
    M = I/λ и u = k (у diag это в точности дельта).

    mu (μ: [H] > 0, только diag_s и dlr1_s; этап РК-Б) — множитель в шаге от нагрузки: шаг μβg/(1 + μβg). При постоянном β
    шаг βg/(1 + βg) от β не зависит, и μ — вторая ручка сверх λ. mu = None — прежний шаг (μ = 1). С забыванием (decay)
    μ сочетается: нагрузка g считается по затухающим суммам, шаг — μβg/(1 + μβg) (этап ЯМ2).
    k: [B, T, H, d] (нормированные), beta: [B, T, H], lam: [H] (> 0) → u: [B, T, H, d], шаг: [B, T, H]; дифференцируемо."""
    assert rule in RULES
    assert decay is None or rule in ("diag", "diag_s", "dlr1_s")
    assert mu is None or rule in ("diag_s", "dlr1_s")
    if rule == "delta":
        return k, beta
    B, T, H, d = k.shape
    if rule == "rls":
        lam64 = lam.to(F64).view(1, H, 1, 1)
        kd = k.to(F64).transpose(1, 2)                                              # [B, H, T, d]
        kt = beta.to(F64).clamp(min=1e-6).sqrt().transpose(1, 2).unsqueeze(-1) * kd
        L = torch.linalg.cholesky(kt @ kt.transpose(-1, -2) + lam64 * torch.eye(T, device=k.device, dtype=F64))
        W = torch.linalg.solve_triangular(L, kt, upper=False)
        step = 1 - lam64.squeeze(-1) / torch.diagonal(L, dim1=-2, dim2=-1) ** 2     # [B, H, T]
        u = W / (kd * W).sum(-1, keepdim=True)
        return u.transpose(1, 2).to(k.dtype), step.transpose(1, 2).to(k.dtype)
    lam_ = lam.to(k.dtype).view(1, 1, H, 1)
    bk = beta.unsqueeze(-1) * k
    past = (lambda x: torch.cumsum(x, 1) - x) if decay is None else (lambda x: decayed_sum(x, decay))
    s2 = past(bk * k)                                                               # Σ_{i<t} β_i k_i²
    if rule in ("diag", "diag_s"):
        mk = k / (lam_ + s2)
    else:
        s1 = past(bk)                                                               # Σ_{i<t} β_i k_i
        c = past(beta).unsqueeze(-1).clamp(min=1e-6)                                # Σ_{i<t} β_i
        D = lam_ + (s2 - s1 * s1 / c).clamp(min=0)
        a = s1 / c.sqrt()
        dk, da = k / D, a / D
        mk = dk - da * ((a * dk).sum(-1, keepdim=True) / (1 + (a * da).sum(-1, keepdim=True)))
    g = (k * mk).sum(-1)
    u = mk / g.unsqueeze(-1)
    if mu is not None:
        mbg = mu.to(k.dtype).view(1, 1, H) * beta * g
        return u, mbg / (1 + mbg)
    return u, (beta if rule in ("diag", "dlr1") else beta * g / (1 + beta * g))
