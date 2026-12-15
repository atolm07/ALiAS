"""Поиск новых подходов: как часто новая пара входит в кэш и сколько стоит шаг моделирования на процессоре.
Разведка, не прогон этапа.

Правило И2, постановка A, m = 32, головы с κ ≥ 1 (если их больше 24 — 24 головы равномерно по слоям), тексты пилота.
    events     — шаги, на которых новая пара вошла в кэш (вытеснена старая пара кэша);
    предсказание для перестановочных цен: вероятность входа на шаге t равна m/t, всего m·Σ_{t>m} 1/t;
    по блокам из 64 шагов — среднее и наибольшее число событий (для схемы «оптимистичный блок + события»).
Заодно замер: секунд на шаг того же движка на процессоре (fp32) при разных размерах батча.
Запуск: PYTHONPATH=src:scripts .venv/bin/python scripts/explore_events.py gdn-340m [...]
→ results/explore/events_<модель>.csv
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exactcache.sim import Heads, run_online
from stage1_report import head_kappa

ROOT = Path(__file__).resolve().parents[1]
TEXTS = {"short": [0, 4, 8, 12, 16, 20, 22, 27], "long": [0, 3, 6]}
M = 32


def load(model, pick, texts):
    d = ROOT / "data" / "dumps" / model
    def get(name):
        xs = [torch.from_numpy(np.ascontiguousarray(np.load(d / f"L{l:02d}.{name}.npy", mmap_mode="r")[texts][:, :, h]))
              for l, h in pick]
        return torch.stack(xs).reshape((-1,) + xs[0].shape[1:])                  # [головы × тексты, n, ...]
    return Heads(get("k"), get("v"), get("beta"), get("log_alpha"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=16)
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
        rows = []
        for write in ("delta", "rls"):
            t0 = time.time()
            r = run_online(heads, "I2", write, M, "A", [n], device="cpu", log_events=True)
            sec = time.time() - t0
            ev = r["events"].numpy()                                             # [B, n]
            t = np.arange(n)
            pred = np.where(t >= M, M / np.maximum(t, 1), 0.0)
            blocks = ev[:, M:].reshape(B, -1)[:, : (n - M) // 64 * 64].reshape(B, -1, 64).sum(-1)
            eighths = [ev[:, max(M, n * i // 8):n * (i + 1) // 8].mean() for i in range(8)]
            pred8 = [pred[max(M, n * i // 8):n * (i + 1) // 8].mean() for i in range(8)]
            rows.append(dict(model=model, write=write, heads=len(pick), seqs=B, events_per_seq=ev.sum(1).mean(),
                             predicted=pred.sum(), rate=ev[:, M:].mean(), per_block_mean=blocks.mean(),
                             per_block_p95=np.quantile(blocks, 0.95), per_block_max=blocks.max(),
                             ms_per_step_cpu=1000 * sec / n,
                             **{f"rate_{i}": eighths[i] for i in range(8)}, **{f"pred_{i}": pred8[i] for i in range(8)}))
            print(f"  {model} {write}: {sec:.0f} с, {B} последовательностей", flush=True)
        df = pd.DataFrame(rows)
        out = ROOT / "results" / "explore"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"events_{model}.csv", index=False)
        pd.set_option("display.width", 250)
        print(df.round(3).T.to_string(), flush=True)


if __name__ == "__main__":
    main()
