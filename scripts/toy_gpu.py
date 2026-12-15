"""Игрушка на GPU: пересчёт рис. 2 и табл. 1 PDF батчем и сравнение с numpy-версией.

Входы — ровно те же случайные пары, что в tools/cache_rules.py и tools/online_rules.py
(повторяем их поток случайных чисел). Все испытания одной точки считаются одним батчем.

Запуск: .venv/bin/python scripts/toy_gpu.py [--device cuda] [--out results/toy_gpu]
Пишет cache_rules.csv и online_rules.csv в формате игрушки и печатает расхождение
с tools/data/*.csv по столбцам.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from exactcache.toy import CACHE_RULES, cache_rules_batch, exclusive_online, mean_err

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cache_rules as np_cache  # noqa: E402  numpy-игрушка (только константы и поток случайных чисел)
import online_rules as np_online  # noqa: E402


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def cache_rules_inputs():
    """Поток cache_rules.py: rng = default_rng(1) на весь прогон; в каждом испытании k, затем v,
    затем жадный О2 вызывает rng.random() на каждом шаге, пока осталось больше D + 1 пар."""
    D, M, T = np_cache.D, np_cache.M, np_cache.TRIALS
    rng = np.random.default_rng(1)
    for n in range(16, 4 * D + 1, 16):
        ks, vs = [], []
        for _ in range(T):
            ks.append(unit(rng.standard_normal((n, D))))
            vs.append(unit(rng.standard_normal((n, D))))
            rng.random(max(0, min(M, n - D - 1)))
        yield n, np.stack(ks), np.stack(vs)


def online_rules_inputs(n: int, keys: str):
    """Поток online_rules.py: свой default_rng(n) на каждый столбец; в каждом испытании k, затем v."""
    D, T = np_online.D, np_online.TRIALS
    rng = np.random.default_rng(n)
    ks, vs = [], []
    for _ in range(T):
        ks.append(unit(rng.standard_normal((n, D)) * np_online.SPECTRA[keys]))
        vs.append(unit(rng.standard_normal((n, D))))
    return np.stack(ks), np.stack(vs)


def read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text().split()
    return lines[0].split(","), np.array([[float(x) for x in l.split(",")] for l in lines[1:]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "results" / "toy_gpu"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    to = lambda x: torch.tensor(x, dtype=torch.float64, device=args.device)

    t0 = time.time()
    rows, sem = ["ratio," + ",".join(CACHE_RULES)], []
    for n, k, v in cache_rules_inputs():
        e = cache_rules_batch(to(k), to(v), np_cache.M).cpu().numpy()       # [испытания, правила]
        rows.append(f"{n / np_cache.D:.4f}," + ",".join(f"{x:.5f}" for x in e.mean(0)))
        sem.append(e.std(0, ddof=1) / np.sqrt(len(e)))
    (out / "cache_rules.csv").write_text("\n".join(rows) + "\n")
    t1 = time.time()

    cols = [(kk, s, c) for kk in np_online.SPECTRA for s in ("delta", "rls") for c in ("resid", "lev")]
    rows2, sem2 = ["ratio," + ",".join(f"{kk}_{s}_{c}" for kk, s, c in cols)], []
    for n in (64, 80, 96, 128, 256):
        vals, se = [], []
        for kk, s, c in cols:
            K, V = map(to, online_rules_inputs(n, kk))
            S, cached = exclusive_online(K, V, np_online.M, write=s, cost=c, lam=np_online.LAM)
            e = mean_err(S, K, V, cached).cpu().numpy()
            vals.append(e.mean())
            se.append(e.std(ddof=1) / np.sqrt(len(e)))
        rows2.append(f"{n / np_online.D:.2f}," + ",".join(f"{x:.3f}" for x in vals))
        sem2.append(se)
    (out / "online_rules.csv").write_text("\n".join(rows2) + "\n")
    t2 = time.time()
    print(f"время: рис. 2 — {t1 - t0:.1f} с, табл. 1 — {t2 - t1:.1f} с ({args.device})")

    for name, se, digits in (("cache_rules", np.array(sem), 5), ("online_rules", np.array(sem2), 3)):
        hdr, ref = read_csv(ROOT / "tools" / "data" / f"{name}.csv")
        _, got = read_csv(out / f"{name}.csv")
        diff = np.abs(got - ref)[:, 1:]
        print(f"\n{name}.csv: столбец — макс. |GPU − numpy|, совпало ячеек из {len(ref)}, "
              f"макс. стандартная ошибка среднего по испытаниям")
        for i, col in enumerate(hdr[1:]):
            same = int((diff[:, i] < 0.5 * 10 ** -digits).sum())
            print(f"  {col:18s} {diff[:, i].max():.{digits}f}   {same:2d}/{len(ref)}   {se[:, i].max():.{digits}f}")


if __name__ == "__main__":
    main()
