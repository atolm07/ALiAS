"""Игрушка из tools/ на PyTorch: батч последовательностей (тексты × головы) на GPU.

Те же правила, что в tools/cache_rules.py (рис. 2 PDF) и tools/online_rules.py (табл. 1 PDF),
только все последовательности батча считаются одновременно. Пока без затухания и с β = 1, как в
игрушке; затухание, β модели и постановки (a), (b) добавим на этапе 1.

Запись как в PDF: строки — пары. K: [B, n, d_k], V: [B, n, d_v], S: [B, d_k, d_v],
прочитанное значение для пары j — Sᵀk_j, то есть строка j матрицы K S.

Правила и их имена в разделе 8 PDF:
    none   — П0, кэша нет;
    window — П1, последние m пар;
    hola   — П2, m пар с наибольшей невязкой при записи (β = 1);
    lola   — m пар с наибольшей ошибкой в конце (офлайн, как self-recall в LoLA);
    entry  — исключающий кэш с консолидацией, вытесняется пара с наименьшей невязкой при входе
             (правило «исключающий + консолидация» с рис. 2);
    resid  — И2, вытесняется пара с наименьшей текущей ошибкой ‖r‖²;
    lev    — И3, вытесняется пара с наименьшей ценой ‖r‖²/(1 + kᵀP⁻¹k);
    incl_ls   — О1, МНК по всем парам, в кэш m пар с наибольшей невязкой;
    greedy_ls — О2, жадный LTS: m раз удалить пару с наибольшим ‖r‖²/(1 − h) и переподогнать.

Ничья в цене вытеснения (равенство с относительной точностью TIE_RTOL): вытесняется самая старая пара,
как в numpy-игрушке. Допуск рассчитан на fp64; в fp32 его надо поднять до ~1e-5.
"""
import torch

CACHE_RULES = ["none", "window", "hola", "lola", "excl", "incl_opt", "excl_opt"]  # столбцы cache_rules.csv
TIE_RTOL = 1e-9  # цены, равные с такой относительной точностью, — ничья (как TIE в tools/)


def read_err(S: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Ошибка чтения ‖Sᵀk_j − v_j‖² каждой пары: [B, n]."""
    R = K @ S - V
    return (R * R).sum(-1)


def mean_err(S: torch.Tensor, K: torch.Tensor, V: torch.Tensor, cached: torch.Tensor) -> torch.Tensor:
    """Средняя по всем n парам ошибка чтения; пары из кэша читаются точно (ошибка 0): [B]."""
    return read_err(S, K, V).masked_fill(cached, 0.0).mean(-1)


def idx_to_mask(idx: torch.Tensor, n: int) -> torch.Tensor:
    """Индексы пар [B, m] → маска [B, n]."""
    return torch.zeros(idx.shape[0], n, dtype=torch.bool, device=idx.device).scatter_(1, idx, True)


def delta_write_all(K: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Правило дельты (β = 1), все пары по очереди: S и невязка ‖r_t‖ в момент записи [B, n]."""
    B, n, dk = K.shape
    S = K.new_zeros(B, dk, V.shape[-1])
    w = K.new_empty(B, n)
    for t in range(n):
        k = K[:, t]
        r = V[:, t] - (k.unsqueeze(1) @ S).squeeze(1)          # r_t = v_t − Sᵀk_t
        w[:, t] = r.norm(dim=-1)
        S = S + k.unsqueeze(2) * r.unsqueeze(1)
    return S, w


def cheapest(cost: torch.Tensor, age: torch.Tensor, rtol: float = TIE_RTOL) -> torch.Tensor:
    """Номер кандидата с наименьшей ценой [B]; при ничьей — самого старого.

    cost: [B, c] — цены кандидатов; age: [B, c] — номера их пар в последовательности (меньше — старше).
    """
    tied = cost <= cost.min(-1, keepdim=True).values * (1 + rtol)
    return torch.where(tied, age, torch.iinfo(age.dtype).max).argmin(-1)


def exclusive_online(K: torch.Tensor, V: torch.Tensor, m: int, write: str = "delta",
                     cost: str = "resid", lam: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor]:
    """Исключающий кэш на m пар с консолидацией, онлайн.

    Первые m пар просто кладутся в кэш. Дальше на каждом шаге кандидаты — m пар кэша и новая пара;
    кандидат с наименьшей ценой (при ничьей — самый старый) пишется в S, остальные остаются в кэше.
    Пары кэша в S не пишутся.
    cost:  'entry' — невязка ‖r‖ в момент входа в кэш; 'resid' — текущая ‖r‖² (И2);
           'lev' — ‖r‖²/(1 + kᵀP⁻¹k) (И3).
    write: 'delta' — S += k rᵀ (β = 1); 'rls' — рекурсивный МНК, S += P⁻¹k rᵀ/(1 + kᵀP⁻¹k).
    P = λI + Σ kkᵀ по записанным в S парам; при дельте это точная ковариация записанных ключей.
    Возвращает S [B, d_k, d_v] и маску пар в кэше [B, n].
    """
    B, n, dk = K.shape
    dev = K.device
    b = torch.arange(B, device=dev)
    S = K.new_zeros(B, dk, V.shape[-1])
    need_P = write == "rls" or cost == "lev"
    if need_P:
        Pinv = torch.eye(dk, dtype=K.dtype, device=dev).repeat(B, 1, 1) / lam
    m0 = min(m, n)
    slot = torch.arange(m0, device=dev).repeat(B, 1)            # номера пар в слотах кэша
    if cost == "entry":
        score = V[:, :m0].norm(dim=-1)                          # пока кэш не полон, S = 0 и ‖r‖ = ‖v‖
    for t in range(m0, n):
        cand = torch.cat([slot, slot.new_full((B, 1), t)], 1)   # [B, m+1]: кэш и новая пара
        kc, vc = K[b[:, None], cand], V[b[:, None], cand]
        r = vc - kc @ S                                         # невязки кандидатов
        if cost == "entry":
            c = torch.cat([score, r[:, -1].norm(dim=-1, keepdim=True)], 1)
        else:
            c = (r * r).sum(-1)
            if cost == "lev":
                c = c / (1 + ((kc @ Pinv) * kc).sum(-1))
        j = cheapest(c, cand)                                   # кого пишем в S
        ki, ri = kc[b, j], r[b, j]
        if need_P:
            Pk = (Pinv @ ki.unsqueeze(-1)).squeeze(-1)
            den = 1 + (ki * Pk).sum(-1, keepdim=True)
        gain = Pk / den if write == "rls" else ki
        S = S + gain.unsqueeze(2) * ri.unsqueeze(1)
        if need_P:
            Pinv = Pinv - Pk.unsqueeze(2) * Pk.unsqueeze(1) / den.unsqueeze(2)
        ev = j < m0                                             # вытеснен слот: на его место новая пара
        slot[b[ev], j[ev]] = t
        if cost == "entry":
            score[b[ev], j[ev]] = c[b[ev], m0]
    return S, idx_to_mask(slot, n)


def ls_fit(K: torch.Tensor, V: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
    """МНК по выбранным строкам: S = K_rows⁺ V_rows (решение с наименьшей нормой при n < d_k)."""
    if rows is not None:
        K, V = K * rows.unsqueeze(-1), V * rows.unsqueeze(-1)
    return torch.linalg.pinv(K) @ V


def inclusive_ls(K: torch.Tensor, V: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """О1: МНК по всем парам, в кэш — m пар с наибольшей невязкой."""
    S = ls_fit(K, V)
    return S, idx_to_mask(read_err(S, K, V).topk(min(m, K.shape[1]), -1).indices, K.shape[1])


def greedy_exclusive_ls(K: torch.Tensor, V: torch.Tensor, m: int,
                        tol: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """О2: жадный LTS. m раз удаляем пару с наибольшим ‖r_j‖²/(1 − h_j) и переподгоняем МНК.

    h_j = k_jᵀ(K_restᵀK_rest)⁺k_j — рычаг. Последовательность, у которой оставшиеся пары
    уже подогнаны точно (RSS < tol), дальше не трогаем, как в numpy-версии.
    """
    B, n, _ = K.shape
    b = torch.arange(B, device=K.device)
    rest = torch.ones(B, n, dtype=torch.bool, device=K.device)
    active = torch.ones(B, dtype=torch.bool, device=K.device)
    for _ in range(min(m, n)):
        Kr = K * rest.unsqueeze(-1)
        S = torch.linalg.pinv(Kr) @ (V * rest.unsqueeze(-1))
        e = read_err(S, K, V).masked_fill(~rest, 0.0)
        active &= e.sum(-1) >= tol
        if not active.any():
            break
        h = ((K @ torch.linalg.pinv(Kr.transpose(1, 2) @ Kr)) * K).sum(-1)
        score = (e / (1 - h).clamp_min(1e-9)).masked_fill(~rest, -torch.inf)
        j = score.argmax(-1)
        rest[b[active], j[active]] = False
    return ls_fit(K, V, rest), ~rest


def cache_rules_batch(K: torch.Tensor, V: torch.Tensor, m: int) -> torch.Tensor:
    """Все правила рис. 2 для батча последовательностей: ошибки [B, 7] в порядке CACHE_RULES."""
    B, n, _ = K.shape
    S, w = delta_write_all(K, V)
    e = read_err(S, K, V)
    none = torch.zeros(B, n, dtype=torch.bool, device=K.device)
    window = none.clone()
    window[:, max(0, n - m):] = True
    top = lambda x: idx_to_mask(x.topk(min(m, n), -1).indices, n)
    out = [mean_err(S, K, V, c) for c in (none, window, top(w), top(e))]
    for S2, cached in (exclusive_online(K, V, m, write="delta", cost="entry"),
                       inclusive_ls(K, V, m), greedy_exclusive_ls(K, V, m)):
        out.append(mean_err(S2, K, V, cached))
    return torch.stack(out, -1)
