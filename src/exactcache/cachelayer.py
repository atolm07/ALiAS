"""Обучаемый слой Gated DeltaNet с точным кэшем на m пар (этап 4а, MQAR).

Блок слоя — раздел 9 PDF с маршрутом по состоянию на начало блока, чтение — Д1
(внутренний путеводитель по теории, не публикуется). Запись в состояние считает ядро fla
`chunk_gated_delta_rule`: у пар, оставшихся в кэше, β обнуляется (β·w), а пары,
вытесненные из кэша, дописываются в начало блока с α = 1 и нулевым запросом.

Варианты (`cache`, `read`):
- `none`                     — обычный Gated DeltaNet;
- `excl`, `residual`         — исключающий кэш (И2: цена — взвешенная невязка β‖r‖²
                               по состоянию на начало блока), чтение с невязками (Д1), без шлюза;
- `excl`, `gsum`             — тот же кэш, чтение суммой со шлюзом η (шаг 8 PDF);
- `incl`, `gsum`             — «как HOLA» (П2): все пары пишутся в состояние,
                               кэш держит пары с наибольшей β‖r‖² в момент записи.

Вес β в цене — из взвешенного МНК (раздел 8.2 PDF, Ω = diag(β)): пара, которую слой не хочет
записывать (β ≈ 0: позиции ключей, запросов, заполнитель), не должна занимать слот.

Матричная запись как в конспекте: токены — строки, состояние S ∈ R^{d_k×d_v},
чтение z_tᵀ = q_tᵀ S_t. Тензоры fla: [B, T, H, d]; состояние: [B, H, d_k, d_v].
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gated_delta(q, k, v, g, beta, S0, impl: str = "fla"):
    """Запись Gated DeltaNet и чтение: выход [B, T, H, d_v] и конечное состояние.

    S_t = α_t S_{t−1} + β_t k_t (v_t − α_t S_{t−1}ᵀ k_t)ᵀ,  o_tᵀ = q_tᵀ S_t,  α_t = exp(g_t).
    `fla` — блочное ядро Triton; `torch` — пошаговая рекурсия (медленно, для тестов).
    """
    if impl == "fla":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        return chunk_gated_delta_rule(q, k, v, g, beta, scale=1.0, initial_state=S0, output_final_state=True)
    B, T, H, dk = q.shape
    S = S0 if S0 is not None else q.new_zeros(B, H, dk, v.shape[-1])
    out = []
    for t in range(T):
        S = g[:, t].exp()[..., None, None] * S
        r = v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], S)
        S = S + beta[:, t][..., None, None] * k[:, t][..., None] * r[:, :, None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


class CausalConv(nn.Module):
    """Короткая каузальная свёртка по каналам с SiLU, как в слое GDN."""

    def __init__(self, ch: int, width: int = 4):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, width, groups=ch, padding=width - 1)

    def forward(self, x):                                   # x: [B, T, ch]
        return F.silu(self.conv(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2))


def route(cost, valid, m):
    """Какие из m + C кандидатов остаются в кэше: m наибольших цен среди занятых.

    cost, valid: [B, m + C, H]. Возвращает индексы [B, m, H] и маску «в кэше» той же формы,
    что cost. Пустые кандидаты получают цену −inf и в кэш попадают, только если занятых
    меньше m (тогда слот остаётся пустым). Индексы упорядочены по возрастанию: слоты
    хранятся в порядке прихода, и в этом же порядке вытесненные пары пишутся в состояние.
    """
    c = cost.masked_fill(~valid, float("-inf"))
    keep = c.topk(m, dim=1).indices.sort(dim=1).values
    kept = torch.zeros_like(valid).scatter_(1, keep, True) & valid
    return keep, kept


class MemoryMixer(nn.Module):
    """Смеситель: Gated DeltaNet (H голов, d_k, d_v) с точным кэшем на m пар на голову."""

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int, m: int = 0,
                 cache: str = "none", read: str = "residual", block: int = 64, tau0: float = 8.0,
                 impl: str = "fla"):
        super().__init__()
        self.impl = impl
        assert cache in ("none", "excl", "incl") and read in ("residual", "gsum")
        assert cache == "none" or m > 0
        assert not (cache == "incl" and read == "residual"), "чтение с невязками — только у исключающего кэша"
        self.H, self.dk, self.dv, self.m, self.cache, self.read, self.C = n_heads, d_k, d_v, m, cache, read, block
        H = n_heads
        self.q_proj = nn.Linear(d_model, H * d_k, bias=False)
        self.k_proj = nn.Linear(d_model, H * d_k, bias=False)
        self.v_proj = nn.Linear(d_model, H * d_v, bias=False)
        self.q_conv, self.k_conv, self.v_conv = CausalConv(H * d_k), CausalConv(H * d_k), CausalConv(H * d_v)
        self.b_proj = nn.Linear(d_model, H)                  # сила записи β = σ(·)
        self.a_proj = nn.Linear(d_model, H)                  # затухание log α = −softplus(·)
        nn.init.constant_(self.a_proj.bias, -7.0)            # α ≈ 0,999 в начале
        self.o_proj = nn.Linear(H * d_v, d_model, bias=False)
        if cache != "none":
            self.log_tau = nn.Parameter(torch.full((H,), math.log(tau0)))   # температура внимания к кэшу
            self.null = nn.Parameter(torch.zeros(H))                          # логит нулевого слота
            if read == "gsum":
                self.eta_proj = nn.Linear(d_model, H)                         # шлюз η = σ(·)

    def project(self, x):
        B, T, _ = x.shape
        H, dk, dv = self.H, self.dk, self.dv
        q = F.normalize(self.q_conv(self.q_proj(x)).view(B, T, H, dk).float(), dim=-1)
        k = F.normalize(self.k_conv(self.k_proj(x)).view(B, T, H, dk).float(), dim=-1)
        v = self.v_conv(self.v_proj(x)).view(B, T, H, dv).float()
        beta = torch.sigmoid(self.b_proj(x).float())
        g = -F.softplus(self.a_proj(x).float())
        return q, k, v, beta, g

    def forward(self, x, stats: dict | None = None):
        q, k, v, beta, g = self.project(x)
        if self.cache == "none":
            o = self.mix_plain(q, k, v, beta, g)
        else:
            eta = torch.sigmoid(self.eta_proj(x).float()) if self.read == "gsum" else None
            o = self.mix_cache(q, k, v, beta, g, eta, stats)
        B, T = x.shape[:2]
        return self.o_proj(o.reshape(B, T, -1).to(x.dtype))

    def kernel_dtype(self, q):
        return torch.bfloat16 if torch.is_autocast_enabled() else q.dtype

    def mix_plain(self, q, k, v, beta, g):
        dt = self.kernel_dtype(q)
        o, _ = gated_delta(q.to(dt), k.to(dt), v.to(dt), g, beta.to(dt), None, self.impl)
        return o.float()

    def mix_cache(self, q, k, v, beta, g, eta, stats):
        B, T, H, dk = q.shape
        dv, m, C, dev = self.dv, self.m, self.C, q.device
        dt = self.kernel_dtype(q)
        tau = self.log_tau.exp().to(q.dtype)
        f = q.dtype
        S = torch.zeros(B, H, dk, dv, device=dev, dtype=f)
        Kc = torch.zeros(B, m, H, dk, device=dev, dtype=f)
        Vc = torch.zeros(B, m, H, dv, device=dev, dtype=f)
        Bc = torch.zeros(B, m, H, device=dev, dtype=f)
        cost_c = torch.zeros(B, m, H, device=dev, dtype=f)   # «как HOLA»: цена в момент записи
        valid_c = torch.zeros(B, m, H, dtype=torch.bool, device=dev)
        outs = []
        for c0 in range(0, T, C):
            sl = slice(c0, min(c0 + C, T))
            qb, kb, vb, bb, gb = q[:, sl], k[:, sl], v[:, sl], beta[:, sl], g[:, sl]
            n = qb.shape[1]
            Kh, Vh, Bh = torch.cat([Kc, kb], 1), torch.cat([Vc, vb], 1), torch.cat([Bc, bb], 1)
            valid = torch.cat([valid_c, torch.ones(B, n, H, dtype=torch.bool, device=dev)], 1)
            with torch.no_grad():
                Sd = S.detach()
                if self.cache == "excl":                      # И2: β‖r‖² по состоянию на начало блока
                    cost = Bh * (Vh - torch.einsum("bjhk,bhkv->bjhv", Kh, Sd)).pow(2).sum(-1)
                else:                                         # П2: старые слоты хранят свою цену
                    cb = bb * (vb - torch.einsum("bjhk,bhkv->bjhv", kb, Sd)).pow(2).sum(-1)
                    cost = torch.cat([cost_c, cb], 1)
                keep, kept = route(cost, valid, m)
                if self.cache == "excl":
                    w = (valid & ~kept).to(f)                 # пишем всё, что не в кэше
                else:
                    w = torch.cat([torch.zeros(B, m, H, device=dev, dtype=f), torch.ones(B, n, H, device=dev, dtype=f)], 1)
                # маска чтения: старые слоты, оставшиеся в кэше, и пары блока j ≤ t, ушедшие в кэш
                tri = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
                allow = torch.cat([kept[:, None, :m].expand(B, n, m, H),
                                   tri[None, :, :, None] & kept[:, None, m:]], 2)       # [B, t, j, H]
            logits = torch.einsum("bthk,bjhk->bhtj", qb, Kh) * tau[None, :, None, None]
            logits = logits.masked_fill(~allow.permute(0, 3, 1, 2), float("-inf"))
            null = self.null.to(f)[None, :, None, None].expand(B, H, n, 1)
            A = torch.softmax(torch.cat([logits, null], -1), -1)[..., :-1]              # [B, H, t, j]
            read_v = torch.einsum("bhtj,bjhv->bthv", A, Vh)
            if self.read == "residual":                        # Д1: z = Sᵀ(q − K̂ᵀa) + V̂ᵀa
                qr = qb - torch.einsum("bhtj,bjhk->bthk", A, Kh)
            else:
                qr = qb
            qq = torch.cat([torch.zeros(B, m, H, dk, device=dev, dtype=f), qr], 1)
            gg = torch.cat([torch.zeros(B, m, H, device=dev, dtype=f), gb], 1)
            o, S = gated_delta(qq.to(dt), Kh.to(dt), Vh.to(dt), gg, (Bh * w).to(dt), S, self.impl)
            o = o[:, m:].to(f)
            if self.read == "residual":
                outs.append(o + read_v)
            else:
                outs.append(o + eta[:, sl, :, None] * read_v)
            if stats is not None:                              # по позициям: вес нулевого слота и шлюз
                stats.setdefault("null", []).append((1 - A.sum(-1)).detach().float().mean(1))   # [B, n]
                if eta is not None:
                    stats.setdefault("eta", []).append(eta[:, sl].detach().float().mean(-1))    # [B, n]
            Kc = Kh.gather(1, keep[..., None].expand(-1, -1, -1, dk))
            Vc = Vh.gather(1, keep[..., None].expand(-1, -1, -1, dv))
            Bc = Bh.gather(1, keep)
            valid_c = kept.gather(1, keep)
            if self.cache == "incl":
                cost_c = cost.gather(1, keep)
        return torch.cat(outs, 1)


def reference_cache(q, k, v, beta, g, m, cache, read, tau, null, eta=None, C=64):
    """Медленный эталон того же блока: пошаговая рекурсия в fp64, свой маршрут.

    Тензоры [B, T, H, d]; tau, null: [H]; eta: [B, T, H] или None. Для тестов.
    """
    q, k, v, beta, g = (t.double() for t in (q, k, v, beta, g))
    tau, null = tau.double(), null.double()
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    out = torch.zeros(B, T, H, dv, dtype=torch.float64, device=q.device)
    for b in range(B):
        for h in range(H):
            S = torch.zeros(dk, dv, dtype=torch.float64, device=q.device)
            slots = []                                        # (k, v, β, цена записи)
            for c0 in range(0, T, C):
                idx = list(range(c0, min(c0 + C, T)))
                cand = [(s[0], s[1], s[2], s[3], "old") for s in slots]
                for t in idx:
                    cand.append((k[b, t, h], v[b, t, h], beta[b, t, h], None, t))
                costs = []
                for kk, vv, bb, c_old, tag in cand:
                    r = float(bb * ((vv - S.T @ kk) ** 2).sum())
                    costs.append(r if (cache == "excl" or tag != "old") else c_old)
                order = sorted(range(len(cand)), key=lambda i: -costs[i])[:m]
                inc = set(order)
                if cache == "excl":                           # консолидация вытесненных старых слотов
                    for i, (kk, vv, bb, _, tag) in enumerate(cand):
                        if tag == "old" and i not in inc:
                            S = S + bb * torch.outer(kk, vv - S.T @ kk)
                for t in idx:
                    i_t = len(slots) + (t - c0)
                    S = torch.exp(g[b, t, h]) * S
                    if cache == "incl" or i_t not in inc:
                        S = S + beta[b, t, h] * torch.outer(k[b, t, h], v[b, t, h] - S.T @ k[b, t, h])
                    vis = [i for i in inc if cand[i][4] == "old" or cand[i][4] <= t]
                    lg = torch.stack([tau[h] * (q[b, t, h] @ cand[i][0]) for i in vis] + [null[h]])
                    a = torch.softmax(lg, 0)[:-1]
                    rk = sum((a[j] * cand[i][0] for j, i in enumerate(vis)), torch.zeros(dk, dtype=torch.float64, device=q.device))
                    rv = sum((a[j] * cand[i][1] for j, i in enumerate(vis)), torch.zeros(dv, dtype=torch.float64, device=q.device))
                    if read == "residual":
                        out[b, t, h] = S.T @ (q[b, t, h] - rk) + rv
                    else:
                        out[b, t, h] = S.T @ q[b, t, h] + eta[b, t, h].double() * rv
                slots = [(cand[i][0], cand[i][1], cand[i][2], costs[i]) for i in sorted(inc)]
    return out
