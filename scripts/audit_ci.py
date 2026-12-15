"""Сверка теории: доверительные интервалы для пилота И4 (scripts/audit_delta.py). Пилот, не прогон этапа.

Тот же расчёт, что в главном сравнении этапа 1 (scripts/stage1_report.py): М1 головы — среднее по текстам
и 8 точкам; выигрыш головы — 1 − М1(новое)/М1(И2); статистика — медиана по головам пилота; ДИ — бутстреп
по текстам (1000 повторов, сид 42; головы фиксированы). В пилоте всего 8 текстов, поэтому рядом — точный
знаковый тест по текстам (медиана выигрыша по головам на каждом тексте > 0), он не опирается на бутстреп.
Запуск: .venv/bin/python scripts/audit_ci.py → results/audit/pilot_ci.csv
"""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from stage1_report import boot_p

ROOT = Path(__file__).resolve().parents[1]
PILOTS = [("gdn-340m", "A", "loaded"), ("deltanet-340m", "A", "all"), ("gdn-340m", "a", "loaded")]
REPS = 1000


def sign_p(k: int, n: int) -> float:
    """Точный двусторонний знаковый тест: k из n текстов с выигрышем."""
    tail = sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(df: pd.DataFrame, write: str, new: str, base: str = "I2") -> dict:
    piv = df[df.write == write].pivot_table(index=["layer", "head"], columns=["rule", "text"], values="M1")
    a, b = piv[new].to_numpy(), piv[base].to_numpy()                      # [головы, тексты]
    T = a.shape[1]
    gain = 1 - a.mean(1) / b.mean(1)
    rng = np.random.default_rng(42)
    boot = np.array([np.median(1 - a[:, i].mean(1) / b[:, i].mean(1))
                     for i in (rng.integers(0, T, T) for _ in range(REPS))])
    lo, hi = np.quantile(boot, [0.025, 0.975])
    won = int((np.median(1 - a / b, 0) > 0).sum())
    return dict(write=write, rule=new, heads=a.shape[0], texts=T, gain_med=round(float(np.median(gain)), 4),
                ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4), p=boot_p(boot, REPS),
                heads_won=round(float((gain > 0).mean()), 4), texts_won=won, sign_p=round(sign_p(won, T), 4),
                M1_base=round(float(b.mean()), 4), M1_new=round(float(a.mean()), 4))


def main():
    rows = []
    for model, setting, heads in PILOTS:
        df = pd.read_csv(ROOT / "results" / "audit" / f"delta_{model}_{setting}_{heads}_m32.csv")
        for write, new in (("delta", "I4"), ("delta", "I3"), ("rls", "I3")):
            rows.append(dict(model=model, setting=setting, head_set=heads, **compare(df, write, new)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "audit" / "pilot_ci.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
