"""Этап 2а: кэш в готовой модели Gated DeltaNet без обучения.

Слой fla вызывает ядро `chunk_gated_delta_rule` с сырыми a, b и нормировкой внутри ядра. На время
контекста `exact_cache` вызов подменяется: q, k нормируются, β и log α считаются как в ядре
(`exactcache.gdn`), а дальше работает блочный алгоритм с кэшем на m пар в каждой голове.

Блок из C токенов (маршрут причинный, решается в конце блока по уже пришедшим парам):
1. Чтение. Пары блока пишутся в состояние как обычно; кэш — тот, что был на начало блока. Три формы:
   - "exact" — виртуальная консолидация (Д1 с весами минимальной нормы):
         a = (K_C K_Cᵀ + εI)⁻¹ K_C q,   z = scale · (Sᵀ(q − K_Cᵀa) + V_Cᵀa),
     будто пары кэша дописаны в состояние с точным выполнением S'ᵀk_j = v_j;
   - "delta" — то же, но пары дописываются правилом модели с их β поверх текущего состояния (a = Tᵀ K_C q);
   - "replay" — повтор в начале блока: пары кэша дописываются правилом модели в начале блока, токены
     блока ложатся поверх. Готовая GDN принимает только эту форму (пилот этапа 2а).
2. Маршрут. Кандидаты — m слотов кэша и C пар блока, цены считаются по состоянию на начало блока S_b.
3. Состояние на следующий блок. Исключающие варианты: от S_b заново пишутся пары блока, кроме
   оставшихся в кэше, затем вытесненные пары кэша (α = 1, «как новые»). «Как HOLA»: всё пишется
   в состояние (без повторённых пар).

Варианты (у всех одно чтение и один маршрут раз в блок):
    none    — исходное ядро;
    window  — m самых свежих пар, исключающее;
    lola    — окно m/2 самых свежих и m/2 пар с наибольшей ‖v − Sᵀk‖ среди остальных, исключающее
              (LoLA, arXiv 2505.23666: ошибка самовспоминания по текущему состоянию);
    hola    — пересекающийся: всё пишется в состояние, кэш держит пары с наибольшей β‖r‖² в момент записи;
    ours    — исключающий, m пар с наибольшей β‖r‖² по текущему состоянию, без окна.
"""
from __future__ import annotations

import importlib
from contextlib import contextmanager

import torch

from exactcache.cachelayer import gated_delta, route
from exactcache.gdn import gdn_gates, l2norm

VARIANTS = ("none", "window", "lola", "hola", "ours")


def vc_weights(Kc, valid, Q, eps):
    """Веса виртуальной консолидации для всех запросов блока.

    Kc: [B, m, H, d_k], valid: [B, m, H], Q: [B, n, H, d_k] → A: [B, H, n, m]; у пустых слотов вес 0.
    """
    vm = valid.permute(0, 2, 1).to(Kc.dtype)                       # [B, H, m]
    Kh = Kc.permute(0, 2, 1, 3) * vm[..., None]                    # пустые слоты — нулевые строки
    m = Kc.shape[1]
    G = Kh @ Kh.transpose(-1, -2) + torch.diag_embed(eps + (1 - vm))
    A = torch.linalg.solve(G, Kh @ Q.permute(0, 2, 3, 1))          # [B, H, m, n]
    return A.transpose(-1, -2)


def delta_weights(Kc, valid, Bc, Q):
    """Веса дельта-консолидации: пары кэша дописываются поверх состояния правилом модели, по порядку прихода.

    Запись u_j = β_j (v_j − S_{j−1}ᵀk_j) по m парам даёт S' = S + K_Cᵀ T (V_C − K_C S),
    T = (I + tril₋₁(diag(β) K_C K_Cᵀ))⁻¹ diag(β). Чтение S'ᵀq = Sᵀ(q − K_Cᵀa) + V_Cᵀa с a = Tᵀ K_C q.
    Kc: [B, m, H, d_k], valid, Bc: [B, m, H], Q: [B, n, H, d_k] → A: [B, H, n, m].
    """
    b = (Bc * valid.to(Bc.dtype)).permute(0, 2, 1)                 # [B, H, m]; у пустых слотов β = 0
    Kh = Kc.permute(0, 2, 1, 3)
    L = torch.tril(b[..., :, None] * (Kh @ Kh.transpose(-1, -2)), diagonal=-1)
    eye = torch.eye(L.shape[-1], dtype=L.dtype, device=L.device)
    T = torch.linalg.solve_triangular(eye + L, torch.diag_embed(b), upper=False)
    return (T.transpose(-1, -2) @ (Kh @ Q.permute(0, 2, 3, 1))).transpose(-1, -2)


def costs(variant, m, Kh, Vh, Bh, pos, cost_c, S):
    """Цены кандидатов [B, m + C, H] (больше — важнее держать в кэше)."""
    r2 = (Vh - torch.einsum("bjhk,bhkv->bjhv", Kh, S)).pow(2).sum(-1)
    if variant == "ours":
        return Bh * r2
    if variant == "hola":
        return torch.cat([cost_c, Bh[:, m:] * r2[:, m:]], 1)
    if variant == "window":
        return pos.to(r2.dtype)
    if variant == "lola":
        w = m // 2
        win = torch.zeros_like(pos, dtype=torch.bool).scatter_(1, pos.topk(w, dim=1).indices, True)
        return torch.where(win, torch.full_like(r2, float("inf")), r2)
    raise ValueError(variant)


def cached_gdn(q, k, v, log_alpha, beta, variant, m, eps, scale, C=64, impl="fla", stats=None, read="exact"):
    """Слой GDN с кэшем. q, k уже нормированы; тензоры [B, T, H, ·]. Возвращает выход [B, T, H, d_v].

    read: "exact" — виртуальная консолидация с точным выполнением (веса минимальной нормы, ε);
          "delta" — дельта-консолидация: пары кэша дописываются правилом модели с их β поверх текущего
                    состояния (ε не нужен);
          "replay" — повтор в начале блока: пары кэша дописываются правилом модели в начале блока,
                    токены блока ложатся поверх (порядок по свежести как у исходной модели).

    stats (список) получает на конце каждого блока позиции пар в кэше [B, m, H] (−1 — пустой слот).
    """
    B, T, H, dk = q.shape
    dv, dev, f = v.shape[-1], q.device, q.dtype
    S = torch.zeros(B, H, dk, dv, device=dev, dtype=f)
    Kc = torch.zeros(B, m, H, dk, device=dev, dtype=f)
    Vc = torch.zeros(B, m, H, dv, device=dev, dtype=f)
    Bc = torch.zeros(B, m, H, device=dev, dtype=f)
    cost_c = torch.zeros(B, m, H, device=dev, dtype=f)
    pos_c = torch.full((B, m, H), -1, device=dev, dtype=torch.long)
    valid_c = torch.zeros(B, m, H, dtype=torch.bool, device=dev)
    outs = []
    for c0 in range(0, T, C):
        sl = slice(c0, min(c0 + C, T))
        qb, kb, vb, bb, gb = q[:, sl], k[:, sl], v[:, sl], beta[:, sl], log_alpha[:, sl]
        n = qb.shape[1]
        # 1. чтение: пары блока — в состоянии, кэш — с начала блока
        S_read = S
        if m > 0 and bool(valid_c.any()) and read == "replay":
            z0 = torch.zeros(B, m, H, device=dev, dtype=f)
            _, S_read = gated_delta(torch.zeros_like(Kc), Kc, Vc, z0, Bc * valid_c.to(f), S, impl)
            qr, rv = qb, 0
        elif m > 0 and bool(valid_c.any()):
            A = vc_weights(Kc, valid_c, qb, eps) if read == "exact" else delta_weights(Kc, valid_c, Bc, qb)
            qr = qb - torch.einsum("bhtj,bjhk->bthk", A, Kc)
            rv = torch.einsum("bhtj,bjhv->bthv", A, Vc)
        else:
            qr, rv = qb, 0
        o, S_all = gated_delta(qr, kb, vb, gb, bb, S_read, impl)
        outs.append(scale * (o + rv))
        if S_read is not S and variant == "hola":          # состояние «как HOLA» — без повторённых пар
            _, S_all = gated_delta(torch.zeros_like(qb), kb, vb, gb, bb, S, impl)
        if m == 0:
            S = S_all
            continue
        # 2. маршрут в конце блока по состоянию на его начало
        Kh, Vh, Bh = torch.cat([Kc, kb], 1), torch.cat([Vc, vb], 1), torch.cat([Bc, bb], 1)
        pos = torch.cat([pos_c, torch.arange(c0, c0 + n, device=dev)[None, :, None].expand(B, n, H)], 1)
        valid = torch.cat([valid_c, torch.ones(B, n, H, dtype=torch.bool, device=dev)], 1)
        cost = costs(variant, m, Kh, Vh, Bh, pos, cost_c, S)
        keep, kept = route(cost, valid, m)
        # 3. состояние на следующий блок
        if variant == "hola":
            S = S_all
        else:
            wb = (~kept[:, m:]).to(f)
            ev = (valid_c & ~kept[:, :m]).to(f)
            ks, vs = torch.cat([kb, Kc], 1), torch.cat([vb, Vc], 1)
            gs = torch.cat([gb, torch.zeros(B, m, H, device=dev, dtype=f)], 1)
            bs = torch.cat([bb * wb, Bc * ev], 1)
            _, S = gated_delta(torch.zeros_like(ks), ks, vs, gs, bs, S, impl)
        # 4. новый кэш
        Kc = Kh.gather(1, keep[..., None].expand(-1, -1, -1, dk))
        Vc = Vh.gather(1, keep[..., None].expand(-1, -1, -1, dv))
        Bc, pos_c, cost_c = Bh.gather(1, keep), pos.gather(1, keep), cost.gather(1, keep)
        valid_c = kept.gather(1, keep)
        if stats is not None:
            stats.append(torch.where(valid_c, pos_c, torch.full_like(pos_c, -1)).cpu())
    return torch.cat(outs, 1)


@contextmanager
def exact_cache(model, variant: str, m: int, eps: float = 1e-2, C: int = 64, stats: dict | None = None,
                read: str = "exact"):
    """Пока открыт контекст, слои GDN модели (fla) считаются с кэшем. stats[номер слоя] — позиции в кэше."""
    assert variant in VARIANTS
    from exactcache.dump import delta_layers
    module = importlib.import_module("fla.layers.gated_deltanet")
    orig = module.chunk_gated_delta_rule
    layers = delta_layers(model, "gdn")
    current = {"layer": None}
    hooks = [mod.register_forward_pre_hook(lambda mod_, a, i=i: current.update(layer=i)) for i, mod in layers]

    def wrapped(*args, **kw):
        if variant == "none":
            return orig(*args, **kw)
        assert not args and kw.get("use_gate_in_kernel") and kw.get("use_beta_sigmoid_in_kernel") \
            and kw.get("use_qk_l2norm_in_kernel"), "ожидаем вызов слоя fla с сырыми a, b"
        assert kw.get("initial_state") is None and kw.get("cu_seqlens") is None, "только целые тексты"
        q, k, v = kw["q"], kw["k"], kw["v"]
        log_alpha, beta = gdn_gates(kw["g"], kw["beta"], kw["A_log"], kw["dt_bias"], kw.get("allow_neg_eigval", False))
        scale = kw.get("scale") or q.shape[-1] ** -0.5
        st = None if stats is None else stats.setdefault(current["layer"], [])
        o = cached_gdn(l2norm(q.float()), l2norm(k.float()), v.float(), log_alpha.float(), beta.float(),
                       variant, m, eps, scale, C, stats=st, read=read)
        return o.to(v.dtype), None

    module.chunk_gated_delta_rule = wrapped
    try:
        yield layers
    finally:
        module.chunk_gated_delta_rule = orig
        for h in hooks:
            h.remove()


def reference_retrofit(q, k, v, log_alpha, beta, variant, m, eps, scale, C=64, read="exact"):
    """Медленный эталон того же алгоритма: пошаговая рекурсия в fp64, свой маршрут. Для тестов."""
    q, k, v, log_alpha, beta = (t.double() for t in (q, k, v, log_alpha, beta))
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    out = torch.zeros(B, T, H, dv, dtype=torch.float64, device=q.device)
    write = lambda S, kk, vv, bb: S + bb * torch.outer(kk, vv - S.T @ kk)
    for b in range(B):
        for h in range(H):
            S = torch.zeros(dk, dv, dtype=torch.float64, device=q.device)
            slots = []                                         # (k, v, β, позиция, цена записи)
            for c0 in range(0, T, C):
                idx = list(range(c0, min(c0 + C, T)))
                S0 = S.clone()
                Sr = S.clone()
                for s_ in (slots if read == "replay" else []):
                    Sr = write(Sr, s_[0], s_[1], s_[2])
                if slots:
                    KC = torch.stack([s[0] for s in slots]); VC = torch.stack([s[1] for s in slots])
                    G = KC @ KC.T + eps * torch.eye(len(slots), dtype=torch.float64, device=q.device)
                for t in idx:
                    S = write(torch.exp(log_alpha[b, t, h]) * S, k[b, t, h], v[b, t, h], beta[b, t, h])
                    Sr = write(torch.exp(log_alpha[b, t, h]) * Sr, k[b, t, h], v[b, t, h], beta[b, t, h])
                    z = S.T @ q[b, t, h]
                    if read == "replay":
                        z = Sr.T @ q[b, t, h]
                    elif slots and read == "exact":
                        a = torch.linalg.solve(G, KC @ q[b, t, h])
                        z = S.T @ (q[b, t, h] - KC.T @ a) + VC.T @ a
                    elif slots:                                 # дописываем пары кэша по одной и читаем
                        Sv = S
                        for s_ in slots:
                            Sv = write(Sv, s_[0], s_[1], s_[2])
                        z = Sv.T @ q[b, t, h]
                    out[b, t, h] = scale * z
                if m == 0:
                    continue
                cand = [(s[0], s[1], s[2], s[3], s[4], True) for s in slots] + \
                       [(k[b, t, h], v[b, t, h], beta[b, t, h], t, None, False) for t in idx]
                r2 = [float(((c[1] - S0.T @ c[0]) ** 2).sum()) for c in cand]
                if variant == "ours":
                    cost = [c[2] * r for c, r in zip(cand, r2)]
                elif variant == "hola":
                    cost = [c[4] if c[5] else c[2] * r for c, r in zip(cand, r2)]
                elif variant == "window":
                    cost = [c[3] for c in cand]
                else:                                           # lola
                    win = set(sorted(range(len(cand)), key=lambda i: -cand[i][3])[: m // 2])
                    cost = [float("inf") if i in win else r for i, r in enumerate(r2)]
                inc = set(sorted(range(len(cand)), key=lambda i: -float(cost[i]))[:m])
                if variant != "hola":
                    S = S0
                    for t in idx:
                        S = torch.exp(log_alpha[b, t, h]) * S
                        if len(slots) + (t - c0) not in inc:
                            S = write(S, k[b, t, h], v[b, t, h], beta[b, t, h])
                    for i, s in enumerate(slots):
                        if i not in inc:
                            S = write(S, s[0], s[1], s[2])
                slots = [(cand[i][0], cand[i][1], cand[i][2], cand[i][3], float(cost[i])) for i in sorted(inc)]
    return out
