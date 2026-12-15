"""Разведка после этапа 2а (в критерий не входит): кэш-оракул держит только токены справочника.

Вопрос: что мешает кэшу в готовой GDN — правило выбора пар или сам повтор старых пар в начале блока?
Оракул выбирает пары справочника (при равенстве — с наибольшей β‖r‖²), остальное как у нашего варианта:
исключающий кэш, повтор в начале блока, маршрут раз в блок. Тексты — тестовые тексты этапа 2а.

  PYTHONPATH=src .venv/bin/python scripts/explore_stage2a_oracle.py
      # → results/explore/stage2a_oracle.csv (средние) и stage2a_oracle_per_text.csv (по текстам, для ДИ)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exactcache.retrofit as R  # noqa: E402
from exactcache.models import load_model  # noqa: E402
from exactcache.phone import KINDS  # noqa: E402
from stage2a_phone import MODEL, MS, N_TEST, ROOT, TEST_SEED, score, texts  # noqa: E402

E = 5
PRIO = {}
_costs = R.costs


def oracle_costs(variant, m, Kh, Vh, Bh, pos, cost_c, S):
    """Цена нашего варианта плюс большой бонус парам справочника."""
    c = _costs("ours", m, Kh, Vh, Bh, pos, cost_c, S)
    return c + 1e6 * PRIO["t"][pos.clamp(min=0)] * (pos >= 0)


def main():
    model, tok = load_model(MODEL)
    es = texts(N_TEST, E, TEST_SEED, tok)
    rows, per_text = [], []
    for m in MS:
        acc = []
        for e in es:
            PRIO["t"] = torch.tensor(e["kind"] == KINDS.index("directory"), device="cuda", dtype=torch.float32)
            R.costs = oracle_costs
            try:
                acc.append(score(model, e, "ours", m)[0])
            finally:
                R.costs = _costs
        rows.append(dict(variant="oracle_directory", m=m, acc=round(float(np.mean(acc)), 4), texts=len(es)))
        per_text += [dict(variant="oracle_directory", m=m, text=i, acc=a) for i, a in enumerate(acc)]
        print(f"оракул (только справочник), m = {m}: точность {np.mean(acc):.3f}", flush=True)
    out = ROOT / "results/explore/stage2a_oracle.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (ROOT / "results/explore/stage2a_oracle_per_text.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_text[0]))
        w.writeheader()
        w.writerows(per_text)


if __name__ == "__main__":
    main()
