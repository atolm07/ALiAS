"""Этап 1, шаги 4–5: онлайн-моделирование правил кэша на выгрузках.

Запуск:
    PYTHONPATH=src .venv/bin/python scripts/stage1_sim.py gdn-340m --core     # И2, И3 × {дельта, РМНК}, m = 32, A
    PYTHONPATH=src .venv/bin/python scripts/stage1_sim.py gdn-340m --grid     # П0–И3 × {дельта, РМНК} × m × {A, a}

Батч — все головы всех слоёв и все тексты; слои идут группами, чтобы S и P⁻¹ помещались в видеопамять.
Результат прогона — data/stage1/sim/<модель>/<правило>_<запись>_m<m>_<постановка>.npz:
    M1, M3 — [слои, тексты, головы, точки];  flip — [слои, тексты, головы] (только И3);  layers, points.
Каждый прогон — строка в results/experiments.csv (М1 и М3 — средние по всем головам, текстам и точкам).
Готовые прогоны пропускаются.
"""
import argparse
import csv
import datetime
import json
import time
from pathlib import Path

import numpy as np
import torch

from exactcache.sim import NAMES, Heads, run_online

ROOT = Path(__file__).resolve().parents[1]
GPU_BUDGET = 1.5e9            # байт на S, P⁻¹ и порцию входов


def load_group(d: Path, layers: list[int]) -> Heads:
    """Входы группы слоёв, батч в порядке (слой, текст, голова)."""
    def get(name):
        x = np.stack([np.load(d / f"L{l:02d}.{name}.npy", mmap_mode="r") for l in layers])  # [L, T, n, H, ...]
        x = np.moveaxis(x, 3, 2)                                                            # [L, T, H, n, ...]
        return torch.from_numpy(np.ascontiguousarray(x.reshape((-1,) + x.shape[3:])))
    return Heads(get("k"), get("v"), get("beta"), get("log_alpha"))


def run(model: str, rule: str, write: str, m: int, setting: str):
    d = ROOT / "data" / "dumps" / model
    out = ROOT / "data" / "stage1" / "sim" / model / f"{rule}_{write}_m{m}_{setting}.npz"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((d / "meta.json").read_text())
    n, H, dk, dv, T = meta["n"], meta["heads"], meta["d_k"], meta["d_v"], len(meta["texts"])
    points = [n * i // 8 for i in range(1, 9)]
    per_seq = dk * dv * 4 + dk * dk * 8 + 64 * (dk + dv) * 4 + 4 * m * (dk + dv) * 4
    per_layer = T * H
    group = max(1, int(GPU_BUDGET // (per_seq * per_layer)))
    layers = meta["layers"]
    res = {"M1": [], "M3": [], "flip": []}
    t0 = time.time()
    for g0 in range(0, len(layers), group):
        ls = layers[g0:g0 + group]
        heads = load_group(d, ls)
        r = run_online(heads, rule, write, m, setting, points)
        for key in ("M1", "M3"):
            res[key].append(r[key].reshape(len(ls), T, H, -1).numpy())
        if "flip" in r:
            res["flip"].append(r["flip"].reshape(len(ls), T, H).numpy())
        del heads
        torch.cuda.empty_cache()
    arrays = {k: np.concatenate(v) for k, v in res.items() if v}
    np.savez(out, layers=np.array(layers), points=np.array(points), **arrays)
    sec = time.time() - t0
    m1, m3 = float(arrays["M1"].mean()), float(arrays["M3"].mean())
    note = f"{sec:.0f} с" + (f"; flip {arrays['flip'].mean():.3f}" if "flip" in arrays else "")
    log = ROOT / "results" / "experiments.csv"
    run_id = f"s1-{model}-{rule}-{write}-m{m}-{setting}"
    with open(log, "a", newline="") as f:
        csv.writer(f).writerow([datetime.date.today().isoformat(), run_id, 1, model, NAMES[rule], write, m, setting,
                                f"{m1:.4f}", "", f"{m3:.4f}", note])
    print(f"{run_id}: М1 {m1:.4f}, М3 {m3:.4f}, {note}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--core", action="store_true")
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()
    for model in args.models:
        if args.core:
            for write in ("delta", "rls"):
                for rule in ("I2", "I3"):
                    run(model, rule, write, 32, "A")
        if args.grid:
            for setting in ("A", "a"):
                for m in (16, 32, 64):
                    for write in ("delta", "rls"):
                        for rule in ("P0", "P1", "P2", "I1", "I2", "I3"):
                            if rule == "P0" and m != 32:
                                continue                     # без кэша m не важен
                            run(model, rule, write, m, setting)


if __name__ == "__main__":
    main()
