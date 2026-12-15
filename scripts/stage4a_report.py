"""Этап 4а: сводка сетки MQAR и проверка критерия.

  PYTHONPATH=src .venv/bin/python scripts/stage4a_report.py

Читает `results/stage4a/runs/*.json` и выбор скорости обучения, пишет
`results/stage4a/summary.csv` (все прогоны с выбранной скоростью: порог и точность по N),
`results/stage4a/criterion.csv` (пункты критерия и сравнения для отчёта по сидам)
и `results/stage4a/acc_curves.png` (точность от N, медиана по сидам и разброс).
"""
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage4a"
SEEDS = (42, 43, 44)
TAG = "L1-st20000"

# Цвета — слоты 1–6 категориальной палитры по порядку, у каждой модели свой слот на обоих графиках;
# маркеры — второе кодирование (жёлтый и бирюзовый на белом фоне контрастны меньше 3:1).
STYLE = {
    "gdn": ("GDN, d_k = 32", "#257de0", "o"),
    "ours": ("наш слой: исключающий кэш, чтение с невязками", "#f47230", "s"),
    "gsum": ("исключающий кэш, сумма со шлюзом", "#00b894", "^"),
    "hola": ("«как HOLA»: пересекающийся кэш", "#f2a600", "v"),
    "gdn_eq": ("GDN той же памяти (d_k = 56 / 80)", "#ee7fac", "D"),
    "attn": ("полное внимание", "#008a17", "x"),
}


def load():
    lr = json.loads((OUT / f"lr_choice-{TAG}.json").read_text())
    runs = {}
    for f in (OUT / "runs").glob("*.json"):
        r = json.loads(f.read_text())
        runs[(r["name"].split("-")[0], r["lr"], r["seed"])] = r
    return {c: [runs[(c, lr[c], s)] for s in SEEDS] for c in lr}


def criterion(R):
    rows = []
    def add(what, a, b, m, need=None, kind=None):
        d = [x["N90"] - y["N90"] for x, y in zip(R[a], R[b])]
        med = st.median(d)
        ok = "" if need is None else ("да" if (med >= need and (kind != "shift" or all(x > 0 for x in d))) else "нет")
        rows.append(dict(m=m, comparison=what, seed42=round(d[0], 1), seed43=round(d[1], 1), seed44=round(d[2], 1),
                         median=round(med, 1), required=need if need is not None else "", passed=ok))
    for m in (16, 32):
        add("п. 1: N90(наш) − N90(GDN)", f"ours{m}", "gdn", m, need=m / 2, kind="shift")
        add("п. 2: N90(наш) − N90(сумма со шлюзом)", f"ours{m}", f"gsum{m}", m, need=-4)
        add("отчёт: N90(наш) − N90(«как HOLA»)", f"ours{m}", f"hola{m}", m)
        add("отчёт: N90(сумма) − N90(«как HOLA»): только исключение", f"gsum{m}", f"hola{m}", m)
        add("отчёт: N90(GDN той же памяти) − N90(наш)", f"gdn_eq{m}", f"ours{m}", m)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def figure(R, path):
    Ns = sorted(int(n) for n in R["gdn"][0]["test"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, m in zip(axes, (16, 32)):
        for key in ("gdn", "ours", "gsum", "hola", "gdn_eq", "attn"):
            c = key if key in ("gdn", "attn") else f"{key}{m}"
            label, color, marker = STYLE[key]
            acc = [[r["test"][str(n)] for r in R[c]] for n in Ns]
            med = [st.median(a) for a in acc]
            ax.fill_between(Ns, [min(a) for a in acc], [max(a) for a in acc], color=color, alpha=0.15, lw=0)
            ax.plot(Ns, med, color=color, lw=1.6, marker=marker, ms=4, label=label)
        ax.axhline(0.9, color="#9c9c9c", lw=1, ls="--")
        ax.text(2, 0.89, "уровень 0,9 (порог N90)", color="#555555", fontsize=8, va="top")
        ax.set_title(f"m = {m} слотов кэша", fontsize=11)
        ax.set_xlabel("число пар N")
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, Ns[-1] + 4)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("точность ответов")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("MQAR, один слой, одна голова, d_v = 64: медиана по трём сидам, полоса — разброс", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(path, dpi=150)


def main():
    R = load()
    rows = []
    for c, rs in R.items():
        for r in rs:
            rows.append(dict(config=c, variant=r["variant"], m=r["m"], d_k=r["d_k"], d_v=r["d_v"], lr=r["lr"], seed=r["seed"],
                             memory=r["memory"], N90=round(r["N90"], 2), test_mean=round(r["test_mean"], 4),
                             **{f"acc_{n}": round(a, 4) for n, a in r["test"].items()}))
    write_csv(OUT / "summary.csv", rows)
    crit = criterion(R)
    write_csv(OUT / "criterion.csv", crit)
    figure(R, OUT / "acc_curves.png")
    print("N90 по сидам 42/43/44 (медиана):")
    for c, rs in R.items():
        print(f"  {c:9s} lr {rs[0]['lr']:<6g} " + " ".join(f"{r['N90']:6.1f}" for r in rs) + f"   ({st.median(r['N90'] for r in rs):.1f})")
    print("Критерий и сравнения:")
    for r in crit:
        print(f"  m = {r['m']}: {r['comparison']}: {r['seed42']}, {r['seed43']}, {r['seed44']} → медиана {r['median']}"
              + (f", нужно ≥ {r['required']}: {r['passed']}" if r["passed"] else ""))


if __name__ == "__main__":
    main()
