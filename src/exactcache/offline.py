"""Офлайн-ориентиры этапа 1 (раздел 8.5 PDF): знают всё окно сразу. Веса пар Ω = I, гребень λ.

    О1 — гребневой МНК по всем парам окна, в кэш m пар с наибольшей невязкой (оптимум пересекающегося режима);
    О2 — жадный LTS: m раз удалить пару с наибольшим ‖e_j‖²/(1 − h_j) и переподогнать (исключающий);
    О3 — О2, улучшенный C-шагами FAST-LTS: подогнать S по парам вне кэша, в кэш m пар с наибольшими
         невязками, повторять, пока набор меняется (не больше 20 раз). Сумма невязок не растёт.
Жадные удаления вложены, поэтому О2 для m = 16, 32, 64 получается из одного прогона до 64.
Цели: Y = V (A) или Y_j = ρ_tj v_j (a). Возвращаем М1 = Σ_{j∉C}‖Sᵀk_j − y_j‖² / Σ‖y_j‖².

Матрица Грама и KᵀY считаются один раз в fp64, при удалении пары из них вычитается её вклад;
решение — разложением Холецкого в fp64; невязки и рычаги всех пар окна — матричными умножениями в fp32.
"""
import torch


def window_offline(K, Y, ms: list[int], lam: float = 1e-3, c_steps: int = 20) -> dict[str, torch.Tensor]:
    """K: [B, t, d_k], Y: [B, t, d_v] (fp32, на GPU). Возвращает {'O1_m', 'O2_m', 'O3_m'}: М1 [B] (fp64)."""
    B, t, dk = K.shape
    K, Y = K.float(), Y.float()
    K64, Y64 = K.double(), Y.double()
    G0 = K64.transpose(-1, -2) @ K64 + lam * torch.eye(dk, dtype=torch.float64, device=K.device)
    C0 = K64.transpose(-1, -2) @ Y64
    y2 = (Y64 * Y64).sum((-1, -2))
    del K64, Y64
    b = torch.arange(B, device=K.device)

    def fit(cached):
        """S и P⁻¹ гребневого МНК по парам вне кэша; невязки ‖e_j‖² всех пар окна.
        В каждой строке батча в кэше одинаковое число пар."""
        G, C = G0, C0
        i = int(cached[0].sum())
        if i:
            idx = cached.float().topk(i, -1).indices.unsqueeze(-1)
            Kc = K.gather(1, idx.expand(-1, -1, dk)).double()
            Yc = Y.gather(1, idx.expand(-1, -1, Y.shape[-1])).double()
            G, C = G0 - Kc.transpose(-1, -2) @ Kc, C0 - Kc.transpose(-1, -2) @ Yc
        L = torch.linalg.cholesky(G)
        S = torch.cholesky_solve(C, L)
        e = ((Y - K @ S.float()) ** 2).sum(-1).double()
        return e, L

    def m1(e, cached):
        return e.masked_fill(cached, 0).sum(-1) / y2

    out = {}
    cached = torch.zeros(B, t, dtype=torch.bool, device=K.device)
    e, L = fit(cached)
    for m in ms:                                                      # О1
        top = e.topk(min(m, t), -1).indices
        out[f"O1_{m}"] = (e.sum(-1) - e.gather(1, top).sum(-1)) / y2
    for i in range(1, min(max(ms), t - 1) + 1):                       # О2: жадные удаления
        Pinv = torch.cholesky_inverse(L).float()
        h = ((K @ Pinv) * K).sum(-1).double()
        score = (e / (1 - h).clamp_min(1e-12)).masked_fill(cached, -torch.inf)
        cached[b, score.argmax(-1)] = True
        e, L = fit(cached)
        if i in ms:
            out[f"O2_{i}"] = m1(e, cached)
            c3, e3 = cached.clone(), e                                # О3: C-шаги от решения О2
            for _ in range(c_steps):
                new = torch.zeros_like(c3).scatter_(1, e3.topk(i, -1).indices, True)
                if (new == c3).all():
                    break
                c3 = new
                e3, _ = fit(c3)
            out[f"O3_{i}"] = torch.minimum(m1(e3, c3), out[f"O2_{i}"])
    return out
