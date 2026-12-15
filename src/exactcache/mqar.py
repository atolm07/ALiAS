"""MQAR (multi-query associative recall, Zoology) для этапа 4а: данные, модель, обучение, оценка.

Последовательность для N пар: `a_1 b_1 … a_N b_N  a_π(1) … a_π(Q)  0 …`.
Ключи a — разные токены из [1, V/2), значения b — из [V/2, V), 0 — заполнитель.
Каждый ключ спрашивается не больше одного раза: Q = min(N, L − 2N). Метка стоит на позиции
запроса a_π(i): модель предсказывает значение b_π(i). Длина L = 64·⌈3N/64⌉ — кратна блоку слоя.

В отличие от Zoology, ответ после запроса во вход не подаётся. Иначе каждая спрошенная пара
записывается второй раз, а для исключающего кэша повтор пары из кэша дорог (состояние её не
знает) и при маршруте раз в блок вытесняет ещё не спрошенные пары. Теорема 2 — про N разных
пар, поэтому нагрузка памяти должна быть ровно N пар (решение 2026-12-08).
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from exactcache.cachelayer import CausalConv, MemoryMixer

VOCAB = 8192


def seq_len(N: int, block: int = 64) -> int:
    return block * math.ceil(3 * N / block)


def make_batch(B: int, N: int, gen: torch.Generator, device="cuda", L: int | None = None):
    """Токены [B, L], позиции запросов [B, Q] и правильные ответы [B, Q]."""
    L = L or seq_len(N)
    Q = min(N, L - 2 * N)
    half = VOCAB // 2
    keys = torch.rand(B, half - 1, generator=gen, device=device).argsort(1)[:, :N] + 1
    vals = torch.randint(half, VOCAB, (B, N), generator=gen, device=device)
    ask = torch.rand(B, N, generator=gen, device=device).argsort(1)[:, :Q]
    x = torch.zeros(B, L, dtype=torch.long, device=device)
    x[:, 0 : 2 * N : 2], x[:, 1 : 2 * N : 2] = keys, vals
    x[:, 2 * N : 2 * N + Q] = keys.gather(1, ask)
    pos = (2 * N + torch.arange(Q, device=device)).expand(B, Q)
    return x, pos, vals.gather(1, ask)


class AttnMixer(nn.Module):
    """Полное каузальное softmax-внимание с теми же короткими свёртками (верхняя граница)."""

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int):
        super().__init__()
        self.H, self.dk, self.dv = n_heads, d_k, d_v
        self.q_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.q_conv, self.k_conv, self.v_conv = CausalConv(n_heads * d_k), CausalConv(n_heads * d_k), CausalConv(n_heads * d_v)
        self.o_proj = nn.Linear(n_heads * d_v, d_model, bias=False)

    def forward(self, x, stats=None):
        B, T, _ = x.shape
        q = self.q_conv(self.q_proj(x)).view(B, T, self.H, self.dk).transpose(1, 2)
        k = self.k_conv(self.k_proj(x)).view(B, T, self.H, self.dk).transpose(1, 2)
        v = self.v_conv(self.v_proj(x)).view(B, T, self.H, self.dv).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, -1))


class WriteMixer(nn.Module):
    """Смеситель этапа ПМ: правило дельты без затухания и без кэша, правило записи — `exactcache.precond.write_rule`.

    Проекции и свёртки те же, что у `MemoryMixer` (и создаются в том же порядке: при одном сиде начальные веса
    одинаковы у всех правил). Запись и чтение считает несимметричное блочное ядро `AsymDeltaFn` в fp32.
    λ — обучаемый параметр головы (`log_lam`), старт λ₀.

    Правила с забыванием в оценке нагрузки (этап ЯМ): `diag_sf`, `dlr1_sf` — те же diag_s и dlr1_s, суммы прошлого
    затухают с γ = σ(`decay_logit`) на голову, старт γ₀ (`write_rule(..., decay=γ)`).

    Этап ЯМ2: `diag_sfm`, `dlr1_sfm` — то же с обучаемым множителем шага μ на голову (`log_mu`, старт μ₀): шаг
    μβg/(1 + μβg); при μ₀ = 1 на старте это в точности `diag_sf`, `dlr1_sf`. `diag_f` — только направление с забыванием:
    u = Mk/g, шаг β, как у дельты; при γ → 0 это дельта. Параметры λ, γ и μ задаются константой и случайных чисел не
    берут, поэтому начальные веса остальных параметров при одном сиде прежние.

    conv = False — без коротких свёрток (этап РК-Б): q, k, v — прямо из линейных проекций."""

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int, rule: str = "delta", lam0: float = 1.0,
                 decay0: float = 0.99, conv: bool = True, mu0: float = 1.0):
        super().__init__()
        self.learn_mu = rule.endswith("_sfm")
        rule = rule[:-1] if self.learn_mu else rule
        self.forget = rule.endswith(("_sf", "_f"))
        rule = rule[:-1] if rule.endswith("_sf") else rule[:-2] if rule.endswith("_f") else rule
        self.H, self.dk, self.dv, self.rule = n_heads, d_k, d_v, rule
        H = n_heads
        self.q_proj = nn.Linear(d_model, H * d_k, bias=False)
        self.k_proj = nn.Linear(d_model, H * d_k, bias=False)
        self.v_proj = nn.Linear(d_model, H * d_v, bias=False)
        cv = CausalConv if conv else (lambda ch: nn.Identity())
        self.q_conv, self.k_conv, self.v_conv = cv(H * d_k), cv(H * d_k), cv(H * d_v)
        self.b_proj = nn.Linear(d_model, H)                  # сила записи β = σ(·)
        self.o_proj = nn.Linear(H * d_v, d_model, bias=False)
        self.log_lam = nn.Parameter(torch.full((H,), math.log(lam0))) if rule != "delta" else None
        self.decay_logit = nn.Parameter(torch.full((H,), math.log(decay0 / (1 - decay0)))) if self.forget else None
        if self.learn_mu:                                    # у остальных правил параметра нет (наследники задают свой)
            self.log_mu = nn.Parameter(torch.full((H,), math.log(mu0)))

    def forward(self, x, stats=None):
        from exactcache.precond import AsymDeltaFn, write_rule
        B, T, _ = x.shape
        H, dk, dv = self.H, self.dk, self.dv
        q = F.normalize(self.q_conv(self.q_proj(x)).view(B, T, H, dk).float(), dim=-1)
        k = F.normalize(self.k_conv(self.k_proj(x)).view(B, T, H, dk).float(), dim=-1)
        v = self.v_conv(self.v_proj(x)).view(B, T, H, dv).float()
        beta = torch.sigmoid(self.b_proj(x).float())
        with torch.autocast("cuda", enabled=False):
            lam = self.log_lam.float().exp().clamp(min=1e-4) if self.log_lam is not None else None
            decay = torch.sigmoid(self.decay_logit.float()) if self.forget else None
            mu = self.log_mu.float().exp() if self.learn_mu else None
            u, step = write_rule(k, beta, self.rule, lam, decay, mu)
            if stats is not None:                            # средние по батчу: сила записи β, шаг и ‖u‖², [T, H]
                stats["beta"], stats["step"] = beta.detach().mean(0), step.detach().mean(0)
                stats["unorm"] = u.detach().square().sum(-1).mean(0)
            o = AsymDeltaFn.apply(q, k, u, v, step, 1.0)
        return self.o_proj(o.reshape(B, T, -1).to(x.dtype))


# Варианты: имя → (тип смесителя, cache, read); у типа write второе поле — правило записи (этап ПМ)
VARIANTS = {
    "gdn": ("gdn", "none", None),
    "ours": ("gdn", "excl", "residual"),
    "gsum": ("gdn", "excl", "gsum"),
    "hola": ("gdn", "incl", "gsum"),
    "attn": ("attn", None, None),
    **{f"w_{r}": ("write", r, None) for r in ("delta", "dlr1", "diag_s", "dlr1_s", "rls", "diag_sf", "dlr1_sf")},
}


class MQARNet(nn.Module):
    """Вложение → n_layers × (RMSNorm → смеситель, RMSNorm → MLP) → RMSNorm → голова."""

    def __init__(self, variant: str, d_model=128, n_layers=1, n_heads=1, d_k=32, d_v=64, m=0, block=64):
        super().__init__()
        kind, cache, read = VARIANTS[variant]
        self.emb = nn.Embedding(VOCAB, d_model)
        if kind == "attn":
            mk = lambda: AttnMixer(d_model, n_heads, d_k, d_v)
        elif kind == "write":
            mk = lambda: WriteMixer(d_model, n_heads, d_k, d_v, rule=cache)
        else:
            mk = lambda: MemoryMixer(d_model, n_heads, d_k, d_v, m=m if cache != "none" else 0,
                                     cache=cache, read=read or "residual", block=block)
        self.mix = nn.ModuleList(mk() for _ in range(n_layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
                                 for _ in range(n_layers))
        self.n1 = nn.ModuleList(nn.RMSNorm(d_model) for _ in range(n_layers))
        self.n2 = nn.ModuleList(nn.RMSNorm(d_model) for _ in range(n_layers))
        self.nf = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB, bias=False)

    def forward(self, x, pos, stats=None):
        h = self.emb(x)
        for i, (mx, ml, a, b) in enumerate(zip(self.mix, self.mlp, self.n1, self.n2)):
            h = h + mx(a(h), None if stats is None else stats.setdefault(i, {}))
            h = h + ml(b(h))
        h = h.gather(1, pos[..., None].expand(-1, -1, h.shape[-1]))      # логиты только на запросах
        return self.head(self.nf(h))


def memory_per_layer(variant: str, n_heads: int, d_k: int, d_v: int, m: int) -> int:
    """Память генерации на слой, в числах: состояние H·d_k·d_v плюс кэш H·m·(d_k + d_v + 1)."""
    kind, cache, _ = VARIANTS[variant]
    if kind == "attn":
        return -1                                          # растёт с длиной
    if kind == "write":                                    # состояние и статистика правила записи: Σβk, Σβk², Σβ или P⁻¹
        extra = {"delta": 0, "dlr1": 2 * d_k + 1, "diag_s": d_k, "dlr1_s": 2 * d_k + 1, "rls": d_k * (d_k + 1) // 2,
                 "diag_sf": d_k, "dlr1_sf": 2 * d_k + 1}[cache]                 # забывание памяти не добавляет: γ — параметр
        return n_heads * (d_k * d_v + extra)
    return n_heads * (d_k * d_v + (m * (d_k + d_v + 1) if cache != "none" else 0))


@torch.no_grad()
def evaluate(model, Ns, n_seq: int, seed: int, batch: int = 128, device="cuda"):
    """Точность по ответам для каждого N: доля верных argmax на позициях запросов."""
    model.eval()
    acc = {}
    for N in Ns:
        gen = torch.Generator(device=device).manual_seed(seed * 1000 + N)
        hit = tot = 0
        for s in range(0, n_seq, batch):
            x, pos, y = make_batch(min(batch, n_seq - s), N, gen, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, pos).argmax(-1)
            hit += (pred == y).sum().item()
            tot += y.numel()
        acc[N] = hit / tot
    model.train()
    return acc


@torch.no_grad()
def probe(model, N: int, seed: int, n_seq: int = 128, device="cuda"):
    """Обходит ли модель кэш: средний вес нулевого слота и шлюз η на позициях запросов, по слоям."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed * 1000 + N)
    x, pos, _ = make_batch(n_seq, N, gen, device)
    stats = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(x, pos, stats)
    model.train()
    out = {}
    for i, st in stats.items():
        for key, parts in st.items():
            out[f"{key}{i}"] = torch.cat(parts, 1).gather(1, pos).mean().item()
    return out


def threshold(acc: dict, level: float = 0.9) -> float:
    """Порог N_level: первое пересечение уровня сверху, линейная интерполяция между точками сетки.

    Если точность ниже уровня уже в первой точке — 0; если не опускается до конца сетки —
    последняя точка (порог цензурирован сверху).
    """
    Ns = sorted(acc)
    if acc[Ns[0]] < level:
        return 0.0
    for a, b in zip(Ns, Ns[1:]):
        if acc[b] < level:
            return a + (acc[a] - level) / (acc[a] - acc[b]) * (b - a)
    return float(Ns[-1])


def train(model, steps: int, lr: float, seed: int, n_range=(4, 96), tokens_per_step=32768,
          wd=0.1, warmup=0.05, log_every=500, log=print, device="cuda"):
    """AdamW, линейный разогрев и косинус; на каждом шаге — свежий батч с N ~ U{n_range}."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(warmup * steps))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    t0, run_loss = time.perf_counter(), 0.0
    for s in range(steps):
        N = int(torch.randint(n_range[0], n_range[1] + 1, (1,), generator=gen, device=device).item())
        L = seq_len(N)
        x, pos, y = make_batch(max(8, tokens_per_step // L), N, gen, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, pos)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item() if (s + 1) % 50 == 0 else 0.0
        if log_every and (s + 1) % log_every == 0:
            log(f"шаг {s + 1}/{steps}: потеря {run_loss / (log_every // 50):.3f}, {time.perf_counter() - t0:.0f} с")
            run_loss = 0.0
    return time.perf_counter() - t0
