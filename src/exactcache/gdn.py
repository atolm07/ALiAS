"""Эталонная реализация Gated DeltaNet — пошаговая рекурсия в матричной записи проекта.

Запись как в разделе 4 PDF: токены — строки, состояние S ∈ R^{d_k×d_v}, чтение z_tᵀ = q_tᵀ S.
Шаг t (порядок как в fla и transformers):
    S ← α_t S;   r_t = v_t − Sᵀ k_t;   S ← S + β_t k_t r_tᵀ;   z_t = scale · Sᵀ q_t.
q_t и k_t перед этим нормируются по L2 (внутри ядра fla: x / √(Σx² + 10⁻⁶)).

Нужна для проверки ядер fla на нашей видеокарте и для проверки выгрузки на этапе 1:
выход слоя, пересчитанный по выгруженным тензорам, должен совпасть с выходом модели.
"""
import torch
import torch.nn.functional as F

L2NORM_EPS = 1e-6  # как fla.modules.norm.l2norm.l2norm_fwd


def l2norm(x: torch.Tensor, eps: float = L2NORM_EPS) -> torch.Tensor:
    """Нормировка по последней оси, как в ядре fla."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gdn_gates(a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
              allow_neg_eigval: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Сырые выходы a_proj, b_proj → (log α, β), как внутри ядра fla.

    log α_t = −exp(A_log) · softplus(a_t + dt_bias),   β_t = sigmoid(b_t)  (2·sigmoid при allow_neg_eigval).
    a, b: [..., H];  A_log, dt_bias: [H].  Считаем в fp32 (или fp64, если вход fp64).
    """
    dt = torch.promote_types(a.dtype, torch.float32)
    log_alpha = -A_log.to(dt).exp() * F.softplus(a.to(dt) + dt_bias.to(dt))
    beta = torch.sigmoid(b.to(dt))
    return log_alpha, (2 * beta if allow_neg_eigval else beta)


def gdn_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_alpha: torch.Tensor,
                  beta: torch.Tensor, scale: float | None = None, initial_state: torch.Tensor | None = None,
                  normalize_qk: bool = True, dtype: torch.dtype = torch.float64
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Пошаговая рекурсия GDN.

    q, k: [B, T, H, d_k];  v: [B, T, H, d_v];  log_alpha, beta: [B, T, H];
    initial_state: [B, H, d_k, d_v] (запись проекта, не state_v_first).
    Возвращает выход [B, T, H, d_v] и конечное состояние [B, H, d_k, d_v] в типе dtype.
    """
    q, k, v, log_alpha, beta = (x.to(dtype) for x in (q, k, v, log_alpha, beta))
    if normalize_qk:
        q, k = l2norm(q), l2norm(k)
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    scale = dk ** -0.5 if scale is None else scale
    S = (torch.zeros(B, H, dk, dv, dtype=dtype, device=k.device) if initial_state is None
         else initial_state.to(dtype).clone())
    alpha = log_alpha.exp()
    out = torch.empty(B, T, H, dv, dtype=dtype, device=k.device)
    for t in range(T):
        kt = k[:, t]                                              # [B, H, d_k]
        S = S * alpha[:, t, :, None, None]
        r = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)        # r_t = v_t − Sᵀk_t
        S = S + beta[:, t, :, None, None] * kt[..., :, None] * r[..., None, :]
        out[:, t] = scale * torch.einsum("bhk,bhkv->bhv", q[:, t], S)
    return out, S
