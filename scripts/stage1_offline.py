"""Этап 1, шаг 6: офлайн-ориентиры О1–О3 в 8 точках, m ∈ {16, 32, 64}, постановки A и (a).

Запуск: PYTHONPATH=src .venv/bin/python scripts/stage1_offline.py gdn-340m [...]
Результат — data/stage1/offline/<модель>.npz: массивы O{1,2,3}_{m}_{A|a} формы [слои, тексты, головы, точки].
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from exactcache.offline import window_offline

ROOT = Path(__file__).resolve().parents[1]
MS = [16, 32, 64]
BUDGET = 2.5e8            # байт на порцию окон (K и Y в fp32 плюс временные)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()
    for model in args.models:
        out = ROOT / "data" / "stage1" / "offline" / f"{model}.npz"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        d = ROOT / "data" / "dumps" / model
        meta = json.loads((d / "meta.json").read_text())
        n, H, dk, dv, T, layers = meta["n"], meta["heads"], meta["d_k"], meta["d_v"], len(meta["texts"]), meta["layers"]
        points = [n * i // 8 for i in range(1, 9)]
        res = {f"O{o}_{m}_{s}": np.zeros((len(layers), T, H, len(points))) for o in (1, 2, 3) for m in MS for s in "Aa"}
        t0 = time.time()
        for li, layer in enumerate(layers):
            ld = lambda x: np.load(d / f"L{layer:02d}.{x}.npy", mmap_mode="r")
            k = torch.from_numpy(np.ascontiguousarray(np.moveaxis(ld("k"), 2, 1))).reshape(T * H, n, dk)
            v = torch.from_numpy(np.ascontiguousarray(np.moveaxis(ld("v"), 2, 1))).reshape(T * H, n, dv)
            la = torch.from_numpy(np.ascontiguousarray(np.moveaxis(ld("log_alpha"), 2, 1))).reshape(T * H, n)
            for pi, t in enumerate(points):
                chunk = max(1, int(BUDGET // (t * (dk + dv) * 4 * 4)))
                for s0 in range(0, T * H, chunk):
                    K = k[s0:s0 + chunk, :t].cuda().float()
                    V = v[s0:s0 + chunk, :t].cuda().float()
                    L = la[s0:s0 + chunk, :t].cuda().double().cumsum(-1)
                    rho = (L[:, -1:] - L).exp().float().unsqueeze(-1)
                    for s, Y in (("A", V), ("a", V * rho)):
                        r = window_offline(K, Y, MS)
                        for key, val in r.items():
                            res[f"{key}_{s}"].reshape(-1, len(points))[li * T * H + s0: li * T * H + s0 + len(val), pi] = \
                                val.cpu().numpy()
            print(f"  {model} слой {layer:2d}: {time.time() - t0:.0f} с", flush=True)
        np.savez(out, layers=np.array(layers), points=np.array(points), **res)
        print(f"{model}: {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()
