"""Поиск новых подходов: сколько стоит сделать маршрутизацию пар параллельной. Разведка, не прогон этапа.

Исключающий кэш, постановка A, m = 32, головы с κ ≥ 1 (если их больше 24 — 24 головы равномерно по слоям),
тексты пилота, запись дельтой и РМНК, метрика М1 в 8 точках.
    P0, I2      — эталоны движка этапа 1: без кэша и пошаговое правило И2 (цена — текущая ‖r‖²);
    blockC      — маршруты решаются раз в C шагов: цены всех кандидатов (кэш и C новых пар) считаются по одному
                  состоянию, в кэше остаются m с наибольшей ценой, остальные пишутся в порядке прихода.
                  Внутри блока от состояния ничего не зависит, поэтому блок считается ядром целиком;
    правила без состояния: приоритет пары известен при её приходе, кэш держит m пар с наибольшим приоритетом,
    вытесненная пара пишется в состояние. Маску таких правил можно посчитать на процессоре до прохода:
        recent     — последние m пар (запись с задержкой на m шагов);
        novel_fifo — последние m первых вхождений токена в тексте;
        novel_rare — первые вхождения, из них самые редкие токены (частоты — по всем текстам выгрузки);
        rare       — самые редкие токены;
        random     — случайный приоритет (сид 42).
    arrival     — исключающий кэш с ценой, замороженной в момент прихода пары (‖r‖² по тогдашнему состоянию),
                  и P2 движка (пересекающийся кэш с той же замороженной ценой): вместе с I2 они разделяют,
                  что даёт исключение пар из состояния, а что — пересчёт цены (флаг --extra).
kept — какую долю выигрыша пошагового И2 над П0 сохраняет вариант (по головам, затем медиана).
Запуск: PYTHONPATH=src:scripts .venv/bin/python scripts/explore_routing.py gdn-340m [...]
→ results/explore/routing_<модель>.csv
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exactcache.sim import evaluate, run_online
from explore_cache import token_stats
from explore_events import TEXTS, load
from stage1_report import head_kappa

ROOT = Path(__file__).resolve().parents[1]
M = 32
F64 = torch.float64


class State:
    """Состояние и запись пары (как write_pair движка): дельта с β модели или РМНК с P_0 = λI."""

    def __init__(self, B, dk, dv, write, lam=1e-3):
        self.S = torch.zeros(B, dk, dv)
        self.Pinv = torch.eye(dk, dtype=F64).repeat(B, 1, 1) / lam if write == "rls" else None

    def write(self, k, v, beta, w):
        """Пишет пары батча с весом w ∈ {0, 1}: [B]."""
        r = (v - (k.unsqueeze(1) @ self.S).squeeze(1)) * w.unsqueeze(-1)
        if self.Pinv is None:
            gain = beta.unsqueeze(-1) * k
        else:
            u = (self.Pinv @ k.double().unsqueeze(-1)).squeeze(-1) * w.double().unsqueeze(-1)
            g = (u * k.double()).sum(-1)
            gain = (u / (1 + g).unsqueeze(-1)).float()
            self.Pinv.baddbmm_((u / (1 + g).unsqueeze(-1)).unsqueeze(2), u.unsqueeze(1), alpha=-1)
        self.S.baddbmm_(gain.unsqueeze(2), r.unsqueeze(1))


def metric(heads, S, cache, T):
    cached = torch.zeros(S.shape[0], T, dtype=torch.bool)
    cached.scatter_(1, cache, True)
    return evaluate(heads, S, cached, T, "A", "cpu", torch.float32)[0]


def run_block(heads, write, C, points):
    B, n, dk = heads.K.shape
    st = State(B, dk, heads.V.shape[-1], write)
    b = torch.arange(B).unsqueeze(1)
    cache = torch.empty(B, 0, dtype=torch.long)
    out = []
    for c0 in range(0, n, C):
        cand = torch.cat([cache, torch.arange(c0, c0 + C).expand(B, -1)], 1).sort(1).values
        Kc, Vc, bc = heads.K[b, cand].float(), heads.V[b, cand].float(), heads.beta[b, cand].float()
        keep = torch.ones(cand.shape, dtype=torch.bool)
        if cand.shape[1] > M:
            cost = ((Vc - Kc @ st.S) ** 2).sum(-1)
            keep = torch.zeros_like(keep).scatter_(1, cost.topk(M, -1).indices, True)
            for i in range(cand.shape[1]):
                st.write(Kc[:, i], Vc[:, i], bc[:, i], (~keep[:, i]).float())
        cache = cand[keep].reshape(B, -1)
        if c0 + C in points:
            out.append(metric(heads, st.S, cache, c0 + C))
    return torch.stack(out, -1)


def run_priority(heads, write, prio, points):
    """prio: [B, n] или None — тогда приоритет пары равен её ‖r‖² в момент прихода."""
    B, n, dk = heads.K.shape
    st = State(B, dk, heads.V.shape[-1], write)
    b = torch.arange(B)
    slot = torch.arange(M).repeat(B, 1)
    one = torch.ones(B)
    out = []
    arrival = prio is None
    if arrival:
        prio = (heads.V[:, :M].float() ** 2).sum(-1)                     # до первой записи состояние нулевое
        prio = torch.cat([prio, torch.zeros(B, n - M)], 1)
    for t in range(M, n):
        if arrival:
            k = heads.K[:, t].float()
            prio[:, t] = ((heads.V[:, t].float() - (k.unsqueeze(1) @ st.S).squeeze(1)) ** 2).sum(-1)
        pos = torch.cat([slot, slot.new_full((B, 1), t)], 1)
        p = prio[b.unsqueeze(1), pos]
        tied = p == p.min(-1, keepdim=True).values                       # ничья — вытесняется самая старая пара
        j = torch.where(tied, pos, n).argmin(-1)
        pj = pos[b, j]
        st.write(heads.K[b, pj].float(), heads.V[b, pj].float(), heads.beta[b, pj].float(), one)
        ev = j < M
        slot[b[ev], j[ev]] = t
        if t + 1 in points:
            out.append(metric(heads, st.S, slot, t + 1))
    return torch.stack(out, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--extra", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for model in args.models:
        meta = json.loads((ROOT / "data" / "dumps" / model / "meta.json").read_text())
        n, layers = meta["n"], meta["layers"]
        kap = head_kappa(model)
        pick = [(layers[i], int(h)) for i, h in zip(*np.nonzero(kap >= 1))]
        if len(pick) > 24:
            pick = [pick[i] for i in np.linspace(0, len(pick) - 1, 24).round().astype(int)]
        texts = TEXTS[meta["corpus"]]
        heads = load(model, pick, texts)
        B = heads.K.shape[0]
        points = [n * i // 8 for i in range(1, 9)]
        count, first = token_stats(np.load(ROOT / "data" / "dumps" / model / "ids.npy")[:, :n])
        count, first = count[texts], first[texts]
        pos = np.tile(np.arange(n, dtype=float), (len(texts), 1))
        rng = np.random.default_rng(42)
        prios = dict(recent=pos, novel_fifo=first * 1e7 + pos, novel_rare=np.where(first, -count, -1e9), rare=-count,
                     random=rng.random(pos.shape))
        rows, t0 = [], time.time()
        for write in ("delta", "rls"):
            rules = ("P0", "P2", "I2") if args.extra else ("P0", "I2")
            res = {rule: run_online(heads, rule, write, M, "A", points, device="cpu")["M1"] for rule in rules}
            if args.extra:
                res["arrival"] = run_priority(heads, write, None, set(points))
            for C in (() if args.extra else (4, 16, 64, 256)):
                res[f"block{C}"] = run_block(heads, write, C, set(points))
            for name, p in ({} if args.extra else prios).items():
                res[name] = run_priority(heads, write, torch.from_numpy(p).repeat(len(pick), 1), set(points))
            print(f"  {model} {write}: {time.time() - t0:.0f} с", flush=True)
            for name, m1 in res.items():
                for i in range(B):
                    layer, head = pick[i // len(texts)]
                    rows.append(dict(model=model, write=write, variant=name, layer=layer, head=head,
                                     text=texts[i % len(texts)], M1=float(m1[i].mean()), M1_last=float(m1[i, -1])))
        df = pd.DataFrame(rows)
        out = ROOT / "results" / "explore"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"routing_{'extra_' if args.extra else ''}{model}.csv", index=False)
        head = df.groupby(["write", "variant", "layer", "head"]).M1.mean().unstack("variant")
        tab = []
        for write, h in head.groupby(level="write"):
            for name in h.columns:
                tab.append(dict(write=write, variant=name, M1_head_median=h[name].median(),
                                vs_I2=(1 - h[name] / h["I2"]).median(),
                                kept=((h["P0"] - h[name]) / (h["P0"] - h["I2"])).median(),
                                heads_not_worse=(h[name] <= h["I2"]).mean()))
        print(f"{model}: голов {len(pick)}, последовательностей {B}")
        print(pd.DataFrame(tab).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
