"""Диагностики этапа 1 (раздел 8 PDF): дёшево предсказать, может ли поправка на рычаг что-то дать.

Для каждой головы и каждой точки t считаем по парам j ≤ t (окно — префикс последовательности):
    kappa      — нагрузка n_eff(t)/d_k, n_eff(t) = Σ_{j≤t} ρ_tj², ρ_tj = α_{j+1}···α_t;
    deff, deff_w — эффективная размерность (Σσ²)²/Σσ⁴ ключей K_{≤t} и взвешенных D_ρK_{≤t};
    mu         — когерентность (t/d_k)·max_j h_j, h_j = k_jᵀ(KᵀK + λI)⁻¹k_j;
и для двух постановок — A (цели Y = V) и (a) (затухающие цели Y = D_ρV), ключи без весов в обеих:
    lin_*      — ошибка лучшей линейной памяти ‖(I − Π)Y‖²/‖Y‖² (гребневой МНК по всем парам окна);
    base_*     — та же ошибка для случайных направлений значений при тех же ключах и нормах:
                 Σ‖y_j‖²(1 − h_j)/Σ‖y_j‖² (для A и n > d_k это ≈ 1 − d_k/n);
    rho_*      — корреляция Спирмена между порядками пар по ‖r_j‖² и по ‖r_j‖²/(1 + g_j);
    top_*      — доля общих пар среди m самых дорогих по обеим ценам (то, что осталось бы в кэше).
Здесь r_j и g_j — для МНК-состояния, в которое пара j не записана (кандидат вне состояния). Через полную
подгонку с невязками e_j и рычагами h_j: r_j = e_j/(1 − h_j), 1 + g_j = 1/(1 − h_j), поэтому
    ‖r_j‖² = ‖e_j‖²/(1 − h_j)²,   ‖r_j‖²/(1 + g_j) = ‖e_j‖²/(1 − h_j)   (цена удаления пары из МНК, раздел 6).
Всё в fp64.
"""
import torch

FIELDS = ["kappa", "deff", "deff_w", "mu", "lin_A", "base_A", "rho_A", "top_A", "lin_a", "base_a", "rho_a", "top_a"]


def n_eff(log_alpha: torch.Tensor) -> torch.Tensor:
    """n_eff(t) = α_t² n_eff(t−1) + 1 для всех t. log_alpha: [..., n] → [..., n]."""
    a2 = (2 * log_alpha.double()).exp()
    out = torch.empty_like(a2)
    acc = torch.zeros_like(a2[..., 0])
    for t in range(a2.shape[-1]):
        acc = a2[..., t] * acc + 1
        out[..., t] = acc
    return out


def spearman(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Корреляция Спирмена по последней оси (без поправки на ничьи)."""
    rx = x.argsort(-1).argsort(-1).double()
    ry = y.argsort(-1).argsort(-1).double()
    rx, ry = rx - rx.mean(-1, keepdim=True), ry - ry.mean(-1, keepdim=True)
    return (rx * ry).sum(-1) / (rx.norm(dim=-1) * ry.norm(dim=-1))


def top_overlap(x: torch.Tensor, y: torch.Tensor, m: int) -> torch.Tensor:
    """Доля общих элементов среди m наибольших по x и по y (последняя ось)."""
    m = min(m, x.shape[-1])
    a = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, x.topk(m, -1).indices, True)
    b = torch.zeros_like(y, dtype=torch.bool).scatter_(-1, y.topk(m, -1).indices, True)
    return (a & b).sum(-1).double() / m


def candidate_costs(K: torch.Tensor, KP: torch.Tensor, h: torch.Tensor, Y: torch.Tensor):
    """Цены пар как кандидатов вне МНК-состояния: (‖e‖², ‖r‖², ‖r‖²/(1 + g)), каждое [..., t].

    KP = K P⁻¹, h — рычаги полной подгонки по всем парам окна (P = KᵀK + λI)."""
    e2 = ((Y - K @ (KP.transpose(-1, -2) @ Y)) ** 2).sum(-1)
    one_h = (1 - h).clamp_min(1e-300)
    return e2, e2 / one_h ** 2, e2 / one_h


def window_stats(K: torch.Tensor, V: torch.Tensor, rho: torch.Tensor, lam: float, m: int) -> dict:
    """Диагностики одного окна. K: [..., t, d_k], V: [..., t, d_v], rho: [..., t] (ρ_tj). Всё fp64."""
    t, dk = K.shape[-2:]
    G = K.transpose(-1, -2) @ K
    Gw = K.transpose(-1, -2) @ (K * (rho * rho).unsqueeze(-1))
    deff = lambda A: A.diagonal(dim1=-2, dim2=-1).sum(-1) ** 2 / (A * A).sum((-1, -2))
    eye = torch.eye(dk, dtype=K.dtype, device=K.device)
    L = torch.linalg.cholesky(G + lam * eye)
    KP = torch.cholesky_solve(K.transpose(-1, -2), L).transpose(-1, -2)          # K P⁻¹: [..., t, d_k]
    h = (KP * K).sum(-1)
    out = dict(deff=deff(G), deff_w=deff(Gw), mu=t / dk * h.amax(-1))
    for tag, Y in (("A", V), ("a", V * rho.unsqueeze(-1))):
        e2, c_res, c_lev = candidate_costs(K, KP, h, Y)
        y2 = (Y * Y).sum(-1)
        out[f"lin_{tag}"] = e2.sum(-1) / y2.sum(-1)
        out[f"base_{tag}"] = (y2 * (1 - h)).sum(-1) / y2.sum(-1)
        out[f"rho_{tag}"] = spearman(c_res, c_lev)
        out[f"top_{tag}"] = top_overlap(c_res, c_lev, m)
    return out


def layer_diagnostics(k, v, log_alpha, points: list[int], lam: float = 1e-3, m: int = 32,
                      device: str = "cuda", budget: float = 2e7) -> dict[str, torch.Tensor]:
    """Диагностики слоя. k: [T, n, H, d_k], v: [T, n, H, d_v], log_alpha: [T, n, H] (numpy или torch).

    Возвращает словарь полей FIELDS, каждое — [T, H, число точек]. Тексты идут порциями,
    чтобы один тензор fp64 занимал не больше budget элементов.
    """
    T, n, H, dk = k.shape
    chunk = max(1, int(budget // (n * H * max(dk, v.shape[-1]))))
    res = {f: [] for f in FIELDS}
    for s in range(0, T, chunk):
        K = torch.as_tensor(k[s:s + chunk]).to(device).double().permute(0, 2, 1, 3)      # [B, H, n, d_k]
        V = torch.as_tensor(v[s:s + chunk]).to(device).double().permute(0, 2, 1, 3)
        la = torch.as_tensor(log_alpha[s:s + chunk]).to(device).double().permute(0, 2, 1)  # [B, H, n]
        L = la.cumsum(-1)
        ne = n_eff(la)
        per = {f: [] for f in FIELDS}
        for t in points:
            rho = (L[..., t - 1:t] - L[..., :t]).exp()                                     # ρ_tj, j ≤ t
            st = window_stats(K[..., :t, :], V[..., :t, :], rho, lam, m)
            st["kappa"] = ne[..., t - 1] / dk
            for f in FIELDS:
                per[f].append(st[f])
        for f in FIELDS:
            res[f].append(torch.stack(per[f], -1).cpu())
        del K, V, la, L
    return {f: torch.cat(x, 0) for f, x in res.items()}
