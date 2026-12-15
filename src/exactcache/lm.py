"""Малая языковая модель из слоёв этапа ПМ (этап ЯМ): модель, потери по токенам, слова-повторы.

Модель: вложение → n_layers × (RMSNorm → WriteMixer, RMSNorm → MLP) → RMSNorm → голова с весами вложения.
Слой памяти — тот же `WriteMixer`, что на этапе ПМ: дельта без затухания, правило записи — параметр
(`delta`, `diag_s`, `dlr1_s`, с забыванием в оценке нагрузки — `diag_sf`, `dlr1_sf`; этап ЯМ2: с обучаемым множителем
шага — `diag_sfm`, `dlr1_sfm`, только направление — `diag_f`).

Слово-повтор (в работе Zoology — «AR hit»): токен x_t, у которого пара (x_{t−1}, x_t) уже встречалась раньше в том же
окне. Чтобы предсказать его, модели нужно достать пару из контекста. Частые пары («of the») модель знает из весов,
поэтому главная метрика берёт только пары, редкие в обучающих текстах.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exactcache.mqar import WriteMixer

RULES = ("delta", "diag_s", "dlr1_s", "diag_sf", "dlr1_sf", "diag_sfm", "dlr1_sfm", "diag_f")


class SmallLM(nn.Module):
    """Параметры, общие для всех правил, создаются в одном порядке: при одном сиде начальные веса одинаковы."""

    def __init__(self, rule: str, vocab: int = 32000, d_model: int = 256, n_layers: int = 6, n_heads: int = 4,
                 d_k: int = 32, d_v: int = 64, mu0: float = 1.0):
        super().__init__()
        assert rule in RULES
        self.rule, self.vocab = rule, vocab
        self.emb = nn.Embedding(vocab, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)           # голова делит веса с вложением: логиты порядка 0,3 на старте
        self.mix = nn.ModuleList(WriteMixer(d_model, n_heads, d_k, d_v, rule=rule, mu0=mu0) for _ in range(n_layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
                                 for _ in range(n_layers))
        self.n1 = nn.ModuleList(nn.RMSNorm(d_model) for _ in range(n_layers))
        self.n2 = nn.ModuleList(nn.RMSNorm(d_model) for _ in range(n_layers))
        self.nf = nn.RMSNorm(d_model)

    def body(self, x, stats=None):
        """x: [B, T] → скрытые векторы перед головой [B, T, d_model]."""
        h = self.emb(x)
        for i, (mx, ml, a, b) in enumerate(zip(self.mix, self.mlp, self.n1, self.n2)):
            h = h + mx(a(h), None if stats is None else stats.setdefault(i, {}))
            h = h + ml(b(h))
        return self.nf(h)

    def head(self, h):
        return F.linear(h, self.emb.weight)

    def forward(self, x):
        return self.head(self.body(x))

    def rule_params(self):
        """Выученные λ, γ и μ по слоям и головам (списки списков; пусто, если у правила их нет)."""
        lam = [m.log_lam.detach().exp().tolist() for m in self.mix if m.log_lam is not None]
        gam = [torch.sigmoid(m.decay_logit.detach()).tolist() for m in self.mix if m.decay_logit is not None]
        mu = [m.log_mu.detach().exp().tolist() for m in self.mix if m.learn_mu]
        return dict(lam=lam, decay=gam, mu=mu)


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def loss_backward(model: SmallLM, x: torch.Tensor, chunk: int = 2048) -> float:
    """Средние потери предсказания следующего токена по окну и обратный проход.

    Логиты на весь батч (32 768 токенов × 32 000 слов) в 8 ГБ не помещаются, поэтому голова и потери считаются кусками
    по `chunk` позиций (кусок в 2048 позиций — около 1 ГБ): градиент по скрытым векторам копится в отдельном тензоре,
    затем один обратный проход по телу."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.body(x)
    hd = h[:, :-1].detach().float().requires_grad_(True)
    hf, y = hd.reshape(-1, hd.shape[-1]), x[:, 1:].reshape(-1)
    total = torch.zeros((), device=x.device)
    for i in range(0, y.numel(), chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.head(hf[i:i + chunk])
        part = F.cross_entropy(logits.float(), y[i:i + chunk], reduction="sum") / y.numel()
        part.backward()
        total += part.detach()
    g = torch.zeros_like(h)
    g[:, :-1] = hd.grad.to(h.dtype)
    h.backward(g)
    return total.item()


@torch.no_grad()
def token_losses(model: SmallLM, windows: np.ndarray, batch: int = 16, chunk: int = 4096, device="cuda") -> np.ndarray:
    """Потери по токенам: [n, T − 1], столбец i — предсказание токена i + 1 по токенам 0…i."""
    model.eval()
    out = []
    for s in range(0, len(windows), batch):
        x = torch.from_numpy(windows[s:s + batch].astype(np.int64)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.body(x)[:, :-1].float()
        hf, y = h.reshape(-1, h.shape[-1]), x[:, 1:].reshape(-1)
        parts = []
        for i in range(0, y.numel(), chunk):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.head(hf[i:i + chunk])
            parts.append(F.cross_entropy(logits.float(), y[i:i + chunk], reduction="none"))
        out.append(torch.cat(parts).view(x.shape[0], -1).cpu().numpy())
    model.train()
    return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Слова-повторы
# ---------------------------------------------------------------------------------------------------------------------

def bigram_keys(x: np.ndarray, vocab: int) -> np.ndarray:
    """Пары соседних токенов одним числом: (x_{t−1}, x_t) → x_{t−1}·V + x_t. x: [..., T] → [..., T − 1]."""
    x = x.astype(np.int64)
    return x[..., :-1] * vocab + x[..., 1:]


def count_bigrams(stream: np.ndarray, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    """Все пары обучающего потока токенов: отсортированные ключи и их число вхождений."""
    keys, counts = np.unique(bigram_keys(stream, vocab), return_counts=True)
    return keys, counts.astype(np.uint32)


def lookup_counts(keys: np.ndarray, counts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Сколько раз пара встречалась в обучающих текстах (0 — ни разу)."""
    pos = np.searchsorted(keys, q).clip(max=len(keys) - 1)
    return np.where(keys[pos] == q, counts[pos], 0).astype(np.uint32)


def repeat_mask(windows: np.ndarray, vocab: int) -> np.ndarray:
    """Маска [n, T − 1]: пара (x_i, x_{i+1}) уже встречалась раньше в этом окне (столбцы — как у `token_losses`)."""
    keys = bigram_keys(windows, vocab)
    out = np.zeros(keys.shape, dtype=bool)
    for r, row in enumerate(keys):
        _, first = np.unique(row, return_index=True)
        seen = np.ones(len(row), dtype=bool)
        seen[first] = False                                  # первое вхождение пары — не повтор
        out[r] = seen
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Этап ЯМ2: выбор скорости обучения по коротким прогонам, сравнение по книгам, критерий по трём сидам
# ---------------------------------------------------------------------------------------------------------------------

def next_lr(val: dict, grid: tuple, lo: float, hi: float) -> tuple[list, float | None, bool]:
    """Выбор скорости обучения варианта по потерям на валидации у коротких прогонов.

    val: скорость → потери (не конечные — прогон разошёлся). Сначала считается вся сетка `grid`. Если лучшая скорость
    оказалась на краю посчитанного, добавляется соседняя за краем — вдвое больше или вдвое меньше, в пределах
    [lo, hi]. Возвращает (что ещё посчитать, выбранная скорость, осталась ли она на краю); пока есть что считать,
    выбранной скорости нет. Если разошлись все прогоны — ([], None, False)."""
    todo = [lr for lr in grid if lr not in val]
    if todo:
        return todo, None, False
    ok = {lr: v for lr, v in val.items() if np.isfinite(v)}
    if not ok:
        return [], None, False
    best, lrs = min(ok, key=ok.get), sorted(val)
    if best == lrs[-1] and best * 2 <= hi * (1 + 1e-9):
        return [best * 2], None, False
    if best == lrs[0] and best / 2 >= lo * (1 - 1e-9):
        return [best / 2], None, False
    return [], best, best in (lrs[0], lrs[-1])


def book_sums(loss: np.ndarray, mask: np.ndarray, book: np.ndarray) -> np.ndarray:
    """Суммы потерь по книгам на токенах маски. loss, mask: [n, T − 1], book: [n] — номер книги окна → [книг]."""
    out = np.zeros(int(book.max()) + 1)
    np.add.at(out, book, (loss * mask).sum(1, dtype=np.float64))
    return out


def rel_diff_books(sa: np.ndarray, sb: np.ndarray, n_boot: int = 1000, seed: int = 42,
                   level: float = 0.95) -> tuple[float, float, float]:
    """Относительная разность средних потерь Σa/Σb − 1 по суммам книг (`book_sums` на одной маске) и ДИ уровня `level`
    бутстрепом по книгам. Суммы нескольких прогонов складываются до вызова: так сравниваются потери, усреднённые по
    сидам."""
    nb = len(sa)
    pick = np.random.default_rng(seed).integers(0, nb, (n_boot, nb))
    with np.errstate(invalid="ignore", divide="ignore"):     # повтор выборки без токенов маски даёт nan — пропускаем
        boot = sa[pick].sum(1) / sb[pick].sum(1) - 1
    lo, hi = np.nanpercentile(boot, [50 * (1 - level), 50 * (1 + level)])
    return float(sa.sum() / sb.sum() - 1), float(lo), float(hi)


def criterion_ym2(m1: dict, m2: dict, need_m1: float, need_m2: float, need_m2_seed: float) -> dict:
    """Критерий этапа ЯМ2 для кандидата против контроля. m1, m2: {"pooled": (разность, низ ДИ, верх ДИ),
    "seeds": {сид: (разность, низ ДИ, верх ДИ)}} — М1 (слова-повторы с редкой парой) и М2 (все токены).

    Условие 1: по усреднённым по сидам потерям М1 ниже не меньше чем на |need_m1|, верхняя граница ДИ ниже нуля, и на
    каждом сиде М1 кандидата ниже, чем у контроля. Условие 2: по усреднённым потерям М2 не выше больше чем на need_m2,
    и ни на одном сиде не выше больше чем на need_m2_seed."""
    c1 = bool(m1["pooled"][0] <= need_m1 and m1["pooled"][2] < 0 and all(d < 0 for d, _, _ in m1["seeds"].values()))
    c2 = bool(m2["pooled"][0] <= need_m2 and all(d <= need_m2_seed for d, _, _ in m2["seeds"].values()))
    return dict(cond1=c1, cond2=c2, done=c1 and c2)
