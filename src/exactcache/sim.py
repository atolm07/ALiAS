"""Онлайн-моделирование правил кэша на настоящих головах (этап 1, раздел 8.5 PDF).

Батч — последовательности (слой × текст × голова). На шаге t приходит пара (k_t, v_t) с β_t, α_t.

Постановки:
    A   — без затухания: α ≡ 1, цель пары — v_j;
    a   — затухающие цели: S ← α_t S, цель пары j к шагу t — ρ_tj v_j, ρ_tj = α_{j+1}···α_t; P не затухает.
Правила записи в состояние (gain — что умножается на невязку r записываемой пары):
    delta — S ← S + β_j k_j r_jᵀ (β пары — из модели);
    rls   — рекурсивный МНК: P ← P + k kᵀ, S ← S + P⁻¹k rᵀ = S + P_old⁻¹k rᵀ/(1 + g), P_0 = λI.
Правила кэша (кэш на m пар):
    P0 — без кэша;  P1 — последние m пар;  P2 — m пар с наибольшей невязкой при записи
         (β‖r‖ для дельты, ‖r‖ для РМНК); в П-правилах все пары пишутся в S;
    I1 — как STILL: в каждом блоке из 64 пар несколько пар с наибольшей невязкой (по состоянию на начало
         блока) уходят в кэш навсегда и в S не пишутся; бюджет m разложен по блокам поровну;
    I2 — исключающий кэш, вытесняется кандидат с наименьшей ‖r‖²;
    I3 — то же с ценой ‖r‖²/(1 + kᵀP⁻¹k), P = λI + Σ kkᵀ по записанным парам (для дельты — точная
         ковариация записанных ключей, верхняя оценка пользы рычага).
    Ничья (равенство с относительной точностью tie_rtol): вытесняется самый старый кандидат.
Невязки и рычаги кандидатов обновляются на каждом шаге поправками ранга 1, каждые `refresh` шагов —
пересчитываются заново. P⁻¹ и рычаги — в fp64 (P_0 = λI с λ = 10⁻³ плохо обусловлена).

Метрики в точках t (окно — пары j < t, цели Y_j = ρ_tj v_j или v_j):
    M1 — Σ_{j∉C} ‖Sᵀk_j − y_j‖² / Σ_j ‖y_j‖²;
    M3 — доля пар, для которых прочитанное Sᵀk_j по косинусу ближе всего к своей цели y_j среди всех целей
         окна; пара из кэша засчитывается как верная;
    flip — для I3: доля вытеснений, на которых цена ‖r‖² выбрала бы другого кандидата, чем ‖r‖²/(1 + g).
"""
from dataclasses import dataclass

import torch

RULES = ["P0", "P1", "P2", "I1", "I2", "I3"]
NAMES = {"P0": "П0", "P1": "П1", "P2": "П2", "I1": "И1", "I2": "И2", "I3": "И3"}
BLOCK = 64


@dataclass
class Heads:
    """Последовательности батча. K: [B, n, d_k], V: [B, n, d_v] (fp16 или fp32, на CPU или GPU);
    beta, log_alpha: [B, n]."""
    K: torch.Tensor
    V: torch.Tensor
    beta: torch.Tensor
    log_alpha: torch.Tensor


def cheapest(cost, age, rtol):
    tied = cost <= cost.min(-1, keepdim=True).values * (1 + rtol)
    return torch.where(tied, age, torch.iinfo(age.dtype).max).argmin(-1)


def evaluate(heads: Heads, S, cached, t, setting, device, dtype, budget=2.5e8):
    """M1 и M3 в точке t для всего батча. S: [B, d_k, d_v]; cached: [B, t] (bool). Возвращает два [B]."""
    B = S.shape[0]
    chunk = max(1, int(budget // (t * t)))
    m1, m3 = torch.empty(B, dtype=torch.float64), torch.empty(B, dtype=torch.float64)
    for s in range(0, B, chunk):
        sl = slice(s, s + chunk)
        K = heads.K[sl, :t].to(device, dtype)
        Y = heads.V[sl, :t].to(device, dtype)
        if setting == "a":
            L = heads.log_alpha[sl, :t].to(device, torch.float64).cumsum(-1)
            Y = Y * (L[:, -1:] - L).exp().to(dtype).unsqueeze(-1)
        Z = K @ S[sl].to(dtype)
        c = cached[sl].to(device)
        e = ((Z - Y) ** 2).sum(-1).masked_fill(c, 0)
        m1[sl] = (e.sum(-1).double() / (Y * Y).sum((-1, -2)).double()).cpu()
        Zn = Z / Z.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        Yn = Y / Y.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        hit = (Zn @ Yn.transpose(-1, -2)).argmax(-1) == torch.arange(t, device=device)
        m3[sl] = (hit | c).double().mean(-1).cpu()
    return m1, m3


def run_online(heads: Heads, rule: str, write: str, m: int, setting: str, points: list[int],
               lam: float = 1e-3, device: str = "cuda", dtype=torch.float32, tie_rtol: float | None = None,
               refresh: int = 64, steps: int = 64, log_events: bool = False) -> dict[str, torch.Tensor]:
    """Онлайн-прогон одного правила. Возвращает M1, M3: [B, число точек] и flip: [B] (для I3).
    С log_events для I2 и I3 — ещё events: [B, n] (bool), шаги, на которых новая пара вошла в кэш."""
    assert rule in RULES and write in ("delta", "rls") and setting in ("A", "a")
    tie_rtol = tie_rtol if tie_rtol is not None else (1e-9 if dtype == torch.float64 else 1e-5)
    B, n, dk = heads.K.shape
    dv = heads.V.shape[-1]
    dev, f64 = device, torch.float64
    b = torch.arange(B, device=dev)
    S = torch.zeros(B, dk, dv, device=dev, dtype=dtype)
    need_P = write == "rls" or rule == "I3"
    Pinv = torch.eye(dk, device=dev, dtype=f64).repeat(B, 1, 1) / lam if need_P else None
    excl = rule in ("I2", "I3")
    if excl:
        m0 = min(m, n)
        slot = torch.full((B, m0), -1, device=dev, dtype=torch.long)        # номер пары в слоте
        sk = torch.zeros(B, m0, dk, device=dev, dtype=dtype)                # ключ, значение, β, ρ слота
        sv = torch.zeros(B, m0, dv, device=dev, dtype=dtype)
        sb = torch.zeros(B, m0, device=dev, dtype=dtype)
        srho = torch.zeros(B, m0, device=dev, dtype=dtype)
        sr = torch.zeros(B, m0, dv, device=dev, dtype=dtype)               # текущая невязка ρv − Sᵀk
        sg = torch.zeros(B, m0, device=dev, dtype=f64)                     # kᵀP⁻¹k
        flips = torch.zeros(B, device=dev)
        evictions = 0
    events = torch.zeros(B, n, device=dev, dtype=torch.bool) if excl and log_events else None
    score = torch.zeros(B, n, device=dev, dtype=dtype)                     # P2: невязка при записи
    i1_cached = torch.zeros(B, n, device=dev, dtype=torch.bool)            # I1: пары в кэше
    i1_budget = None
    if rule == "I1":
        nb = (n + BLOCK - 1) // BLOCK
        i1_budget = [(i + 1) * m // nb - i * m // nb for i in range(nb)]
    out_m1, out_m3 = [], []
    pts = set(points)

    def write_pair(k, r, beta, g, u):
        """Запись пары (ключ k, невязка r) в S: обновляет S, P⁻¹; возвращает gain и u = P_old⁻¹k."""
        nonlocal S, Pinv
        if write == "delta":
            gain = beta.unsqueeze(-1) * k
        else:
            gain = (u / (1 + g).unsqueeze(-1)).to(dtype)
        S.baddbmm_(gain.unsqueeze(2), r.unsqueeze(1))
        if need_P:
            Pinv.baddbmm_((u / (1 + g).unsqueeze(-1)).unsqueeze(2), u.unsqueeze(1), alpha=-1)
        return gain

    def refresh_slots():
        nonlocal sr, sg
        filled = slot >= 0
        sr = (srho.unsqueeze(-1) * sv - sk @ S) * filled.unsqueeze(-1)
        if need_P:
            kk = sk.to(f64)
            sg = ((kk @ Pinv) * kk).sum(-1) * filled

    for t0 in range(0, n, steps):
        t1 = min(n, t0 + steps)
        Kc = heads.K[:, t0:t1].to(dev, dtype)
        Vc = heads.V[:, t0:t1].to(dev, dtype)
        bc = heads.beta[:, t0:t1].to(dev, dtype)
        ac = (heads.log_alpha[:, t0:t1].to(dev, f64).exp().to(dtype) if setting == "a"
              else torch.ones(B, t1 - t0, device=dev, dtype=dtype))
        for t in range(t0, t1):
            k, v, beta, a = Kc[:, t - t0], Vc[:, t - t0], bc[:, t - t0], ac[:, t - t0]
            if setting == "a":
                S.mul_(a.view(-1, 1, 1))
            if rule == "I1" and t % BLOCK == 0:                  # выбор кэша блока по состоянию на его начало
                q = i1_budget[t // BLOCK]
                if q:
                    kb, vb = heads.K[:, t:t + BLOCK].to(dev, dtype), heads.V[:, t:t + BLOCK].to(dev, dtype)
                    w = ((vb - kb @ S) ** 2).sum(-1).sqrt()
                    if write == "delta":
                        w = w * heads.beta[:, t:t + BLOCK].to(dev, dtype)
                    i1_cached[b.unsqueeze(1), t + w.topk(min(q, w.shape[1]), -1).indices] = True
            r = v - (k.unsqueeze(1) @ S).squeeze(1)              # невязка новой пары, цель v_t
            u = g = None
            if need_P:
                u = (Pinv @ k.to(f64).unsqueeze(-1)).squeeze(-1)
                g = (u * k.to(f64)).sum(-1)
            if not excl:
                if rule == "I1":
                    keep = ~i1_cached[:, t]                       # пары кэша И1 в S не пишутся
                    if keep.all():
                        write_pair(k, r, beta, g, u)
                    else:
                        z = keep.to(dtype)
                        uu = u * keep.to(f64).unsqueeze(-1) if need_P else None
                        write_pair(k, r * z.unsqueeze(-1), beta, g, uu)
                else:
                    write_pair(k, r, beta, g, u)
                    if rule == "P2":
                        score[:, t] = r.norm(dim=-1) * (beta if write == "delta" else 1)
            else:
                sr = sr * a.view(-1, 1, 1)
                srho = srho * a.view(-1, 1)
                if t < m0:                                        # кэш ещё не полон
                    slot[:, t], sk[:, t], sv[:, t], sb[:, t] = t, k, v, beta
                    srho[:, t], sr[:, t] = 1, r
                    if need_P:
                        sg[:, t] = g
                else:
                    ck = torch.cat([sk, k.unsqueeze(1)], 1)
                    cv = torch.cat([sv, v.unsqueeze(1)], 1)
                    cb = torch.cat([sb, beta.unsqueeze(1)], 1)
                    crho = torch.cat([srho, torch.ones_like(srho[:, :1])], 1)
                    cr = torch.cat([sr, r.unsqueeze(1)], 1)
                    cage = torch.cat([slot, slot.new_full((B, 1), t)], 1)
                    c2 = (cr * cr).sum(-1).to(f64)
                    cost_res = c2
                    if need_P:
                        cg = torch.cat([sg, g.unsqueeze(1)], 1)
                        cost_lev = c2 / (1 + cg)
                    j = cheapest(cost_res, cage, tie_rtol)
                    if rule == "I3":
                        j_res, j = j, cheapest(cost_lev, cage, tie_rtol)
                        flips += (j != j_res).float()
                    evictions += 1
                    kj, rj = ck[b, j], cr[b, j]
                    uj = gj = None
                    if need_P:
                        uj = (Pinv @ kj.to(f64).unsqueeze(-1)).squeeze(-1)
                        gj = cg[b, j]
                    gain = write_pair(kj, rj, cb[b, j], gj, uj)
                    cr = cr - (ck @ gain.unsqueeze(-1)) * rj.unsqueeze(1)          # r_i −= (k_iᵀ gain) r_j
                    if need_P:
                        ku = (ck.to(f64) @ uj.unsqueeze(-1)).squeeze(-1)
                        cg = cg - ku * ku / (1 + gj).unsqueeze(-1)
                    ev = j < m0                                   # вытеснен слот — на его место новая пара
                    if events is not None:
                        events[:, t] = ev
                    js = j.clamp_max(m0 - 1)
                    slot[b[ev], js[ev]] = t
                    sk[b[ev], js[ev]], sv[b[ev], js[ev]], sb[b[ev], js[ev]] = k[ev], v[ev], beta[ev]
                    srho[b[ev], js[ev]] = 1
                    sr = cr[:, :m0].clone()
                    sr[b[ev], js[ev]] = cr[b[ev], m0]
                    if need_P:
                        sg = cg[:, :m0].clone()
                        sg[b[ev], js[ev]] = cg[b[ev], m0]
                if (t + 1) % refresh == 0:
                    refresh_slots()
            if t + 1 in pts:
                T = t + 1
                if rule == "P0":
                    cached = torch.zeros(B, T, dtype=torch.bool, device=dev)
                elif rule == "P1":
                    cached = torch.zeros(B, T, dtype=torch.bool, device=dev)
                    cached[:, max(0, T - m):] = True
                elif rule == "P2":
                    cached = torch.zeros(B, T, dtype=torch.bool, device=dev)
                    cached.scatter_(1, score[:, :T].topk(min(m, T), -1).indices, True)
                elif rule == "I1":
                    cached = i1_cached[:, :T]
                else:
                    cached = torch.zeros(B, T, dtype=torch.bool, device=dev)
                    sl = slot.clamp_min(0)
                    cached.scatter_(1, sl, slot >= 0)
                m1, m3 = evaluate(heads, S, cached, T, setting, dev, dtype)
                out_m1.append(m1)
                out_m3.append(m3)
    res = dict(M1=torch.stack(out_m1, -1), M3=torch.stack(out_m3, -1))
    if rule == "I3":
        res["flip"] = (flips / max(evictions, 1)).cpu()
    if events is not None:
        res["events"] = events.cpu()
    return res
