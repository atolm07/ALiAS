"""Рисунки статьи «анизотропия ключей и правило записи». Только готовые таблицы из results/, на процессоре.

  PYTHONPATH=src .venv/bin/python scripts/figures_anisotropy.py      # → papers/anisotropy/figures/*.pdf

1. map_f.pdf          — доля достижимого f по формам ключей и структурам записи, n/d = 10, σ² = 0,01
                        (`results/icl_regression/structures.csv`, `rules_cells.csv`).
2. share_memory.pdf   — доля пути до РМНК против памяти структуры, три семейства критерия (`structures.csv`).
3. real_keys.pdf      — ключи DeltaNet 340M: запас эталона в трёх постановках (`results/paper_anisotropy/reference_risks.csv`);
                        доля пути до РМНК у Д15 против доли общей составляющей по головам трёх моделей
                        (`results/icl_regression/real_*_heads.csv`).
4. trained_curves.pdf — обученный слой: риск по номеру вопроса (`results/icl_trained_v2/curves.csv`,
                        `results/icl_trained_v2_qkx/curves.csv`).
5. mqar.pdf           — MQAR: точность от числа пар (`results/precond_mqar2/curves.csv`; РМНК —
                        `results/precond_mqar/summary.csv`, скорость обучения не подбиралась).
6. lm.pdf             — малая языковая модель: изменение потерь на повторах с редкой парой по позициям
                        (`results/lm_small/criterion.csv`) и шаг записи слоя 0 (`results/lm_small/runs/*.json`).

Цвета и оформление — как в scripts/figures.py (константы скопированы, файл не импортируется): дельта — синий,
РМНК — бирюзовый, дешёвая структура — оранжевый, прочее — серый; второе кодирование — форма маркера.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "papers/anisotropy/figures"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e3e3e3", "#c2c2c2"
BLUE, ORANGE, AQUA, GRAY, LIGHT = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#d4d4d4"
REF = dict(color=INK2, lw=1.0, dashes=(5, 3.5))
WIDTH = 6.3                                         # ширина текста статьи, дюймы (160 мм)

plt.rcParams.update({
    "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "text.color": INK,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "pdf.fonttype": 42,
})


def ru(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def ru_axis(ax, axis="y", digits=None):
    """Десятичная запятая и длинный минус на делениях оси."""
    def fmt(v, _):
        if digits is None:
            s = f"{v:g}"
        else:
            s = f"{v:.{digits}f}"
        return s.replace(".", ",").replace("-", "−")
    getattr(ax, f"{axis}axis").set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(OUT / name)


FAMS_ROOM = ["common-0.6", "common-0.9", "axes-10", "axes-100", "strong-2-30", "strong-2-100", "strong-4-30",
             "strong-4-100", "rot-10", "rot-100", "mix", "ar1-0.9", "ar1-0.99", "ar2-real", "ar2-narrow"]
FAM_SHORT = {"common-0.6": "общая составляющая 0,6", "common-0.9": "общая составляющая 0,9", "axes-10": "по осям, κ = 10",
             "axes-100": "по осям, κ = 100", "strong-2-30": "2 направления, κ = 30",
             "strong-2-100": "2 направления, κ = 100", "strong-4-30": "4 направления, κ = 30",
             "strong-4-100": "4 направления, κ = 100", "rot-10": "поворот, κ = 10", "rot-100": "поворот, κ = 100",
             "mix": "смесь", "ar1-0.9": "окна AR(1), φ = 0,9", "ar1-0.99": "окна AR(1), φ = 0,99",
             "ar2-real": "окна AR(2), вещ. корни", "ar2-narrow": "окна AR(2), узкополосный", "iso": "изотропные",
             "common-0.3": "общая составляющая 0,3"}
MAP_COLS = [("diag", "диагональ"), ("dlr1", "Д15"), ("dft", "ДПФ +\nдиаг."), ("dct", "ДКП +\nдиаг."),
            ("stream4", "ранг 4\nна ходу"), ("oracle4", "ранг 4,\nоракул"), ("groups8", "ранг 8,\nгруппы"),
            ("fd8", "ранг 8,\nFD"), ("apa4", "окно\nK = 4"), ("rls", "РМНК")]


def main_cell(df):
    return df[(df.load == 10) & (df.sigma2 == 0.01)]


# ---------------------------------------------------------------------------------------------- 1. карта f
def fig_map():
    s = main_cell(pd.read_csv(RES / "icl_regression/structures.csv"))
    room = {r.family: 1 / r.ratio_to_delta for r in s[s.structure == "truecov"].itertuples()}
    fams = [f for f in FAMS_ROOM if room[f] >= 1.5]
    assert fams == FAMS_ROOM
    val = np.array([[s[(s.family == f) & (s.structure == c)].f.iloc[0] for c, _ in MAP_COLS] for f in fams])
    mem = [int(s[s.structure == c].memory.iloc[0]) for c, _ in MAP_COLS]
    cmap = mcolors.LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#9cc3f0", BLUE, "#0b3b73"])
    fig, ax = plt.subplots(figsize=(WIDTH, 4.6))
    ax.imshow(np.clip(val, 0, 2), cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for i in range(val.shape[0]):
        for j in range(val.shape[1]):
            v = val[i, j]
            ax.text(j, i, ru(v), ha="center", va="center", fontsize=7.3,
                    color="white" if min(v, 2) > 1.15 else INK)
    ax.set_xticks(range(len(MAP_COLS)), [f"{n}\n{m}" for (_, n), m in zip(MAP_COLS, mem)], fontsize=7.3)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(fams)), [f"{FAM_SHORT[f]} ({ru(room[f], 1)})" for f in fams], fontsize=7.5)
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(MAP_COLS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(fams)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    save(fig, "map_f.pdf")


# ---------------------------------------------------------------------------------------------- 2. доля пути и память
SERIES = [("oracle", "ранг r, оракул", GRAY, "s"), ("groups", "ранг r, средние по группам", ORANGE, "o"),
          ("fd", "ранг r, Frequent Directions", INK2, "^")]
SINGLE = [("diag", "диагональ", "D"), ("dlr1", "Д15", "*"), ("dct", "ДКП + диаг.", "v"), ("dft", "ДПФ + диаг.", "<")]


def fig_share_memory():
    s = main_cell(pd.read_csv(RES / "icl_regression/structures.csv"))
    fams = [("common-0.6", "общая составляющая 0,6"), ("axes-100", "по осям, κ = 100"), ("strong-4-30", "4 направления, κ = 30")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), sharey=True)
    for ax, (fam, title) in zip(axes, fams):
        g = s[s.family == fam].set_index("structure")
        for m, name, col, mk in SERIES:
            xs = [g.loc[f"{m}{r}", "memory"] for r in (1, 2, 4, 8)]
            ys = [g.loc[f"{m}{r}", "f_rls"] for r in (1, 2, 4, 8)]
            ax.plot(xs, ys, color=col, marker=mk, ms=3.8, lw=1.1)
        for st, name, mk in SINGLE:
            ax.plot(g.loc[st, "memory"], g.loc[st, "f_rls"], marker=mk, ms=5.5 if mk == "*" else 4, color=BLUE, lw=0,
                    mec=BLUE, mfc=BLUE if mk == "*" else "white")
        xs = [g.loc[f"apa{k}", "memory"] for k in (2, 4, 8)]
        ax.plot(xs, [g.loc[f"apa{k}", "f_rls"] for k in (2, 4, 8)], color=AQUA, marker="x", ms=4, lw=1.0, ls=":")
        ax.axhline(g.loc["truecov", "f_rls"], **REF)
        ax.axhline(1, color=AQUA, lw=1.0)
        ax.set_xscale("log")
        ax.set_xticks([16, 32, 64, 128, 256, 512], ["16", "32", "64", "128", "256", "512"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=8.5)
        ru_axis(ax, "y")
    axes[1].set_xlabel("память сверх состояния, чисел")
    axes[0].set_ylabel("доля пути до РМНК")
    hs = ([Line2D([], [], color=c, marker=mk, ms=3.8, lw=1.1, label=n) for _, n, c, mk in SERIES]
          + [Line2D([], [], color=BLUE, marker=mk, lw=0, ms=5.5 if mk == "*" else 4, mfc=BLUE if mk == "*" else "white",
                    label=n) for _, n, mk in SINGLE]
          + [Line2D([], [], color=AQUA, marker="x", ls=":", ms=4, label="окно K = 2, 4, 8"),
             Line2D([], [], **REF, label="эталон «истинной ковариации»"), Line2D([], [], color=AQUA, lw=1.0, label="РМНК")])
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2), columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "share_memory.pdf")


# ---------------------------------------------------------------------------------------------- 3. настоящие ключи
def fig_real_keys():
    rr = pd.read_csv(RES / "paper_anisotropy/reference_risks.csv")
    head = rr.groupby(["layer", "head", "setting", "rule"]).risk.mean().unstack("rule")
    room = (head.delta / head.reference).unstack("setting")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
    sets = [("order", "порядок\nтекста"), ("shuffled", "вперемешку"), ("positions", "случайные\nпозиции")]
    rng = np.random.default_rng(42)
    for i, (sname, lab) in enumerate(sets):
        v = room[sname].values
        a1.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color=BLUE, alpha=0.55, lw=0)
        a1.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=1.6)
    a1.axhline(1, **REF)
    a1.set_yscale("log")
    a1.set_xticks(range(3), [l for _, l in sets], fontsize=7.2)
    a1.set_xlim(-0.6, 2.6)
    a1.set_ylabel("запас: риск дельты / риск эталона")
    a1.set_title("а) эталон, DeltaNet 340M, 72 головы", fontsize=8.5)
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    models = [("deltanet-340m", "DeltaNet 340M", "n10", BLUE, "o"), ("qwen3.5-0.8b", "Qwen3.5-0.8B", "n10", ORANGE, "s"),
              ("gdn-340m", "GDN 340M", "n6", GRAY, "^")]
    for m, name, load, col, mk in models:
        h = pd.read_csv(RES / f"icl_regression/real_{m}_heads.csv")
        h = h[h.order == "исходный порядок"]
        a2.scatter(h.mean_share, h[f"frls_dlr1_{load}_s0.01"], s=8, color=col, marker=mk, alpha=0.6, lw=0, label=name)
    a2.set_xlabel("доля общей составляющей ‖k̄‖² головы")
    a2.set_ylabel("доля пути до РМНК у Д15")
    a2.set_title("б) Д15 по головам трех моделей", fontsize=8.5)
    a2.legend(loc="lower right", handletextpad=0.2, markerscale=1.6)
    ru_axis(a2, "x")
    ru_axis(a2, "y")
    fig.tight_layout(w_pad=1.2)
    save(fig, "real_keys.pdf")


# ---------------------------------------------------------------------------------------------- 4. обученный слой
def fig_trained():
    v2 = pd.read_csv(RES / "icl_trained_v2/curves.csv")
    qkx = pd.read_csv(RES / "icl_trained_v2_qkx/curves.csv")
    panels = [(v2, "axes-100", "diag", "по осям, κ = 100;\nдиагональ"),
              (v2, "strong-4-30", "groups4", "4 направления, κ = 30;\nранг 4 по группам"),
              (qkx, "common-0.6", "dlr1", "общая составляющая 0,6;\nД15 (ключ и запрос из x)")]
    cols = [c for c in v2.columns if c.startswith("pairs_")]
    x = [int(c.split("_")[2]) for c in cols]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True)
    for ax, (df, fam, own, title) in zip(axes, panels):
        for rule, col, mk, lab in (("delta", BLUE, "o", "дельта"), (own, ORANGE, "s", "своя структура"), ("rls", AQUA, "^", "РМНК")):
            y = df[(df.family == fam) & (df.rule == rule)][cols].median().values
            ax.plot(x, y, color=col, marker=mk, ms=3.2, lw=1.2, label=lab)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([64, 128, 192, 256, 320])
    axes[1].set_xlabel("номер вопроса в последовательности (правый конец отрезка из 32 вопросов)")
    axes[0].set_ylabel("риск")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    hs, ls_ = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1))
    save(fig, "trained_curves.pdf")


# ---------------------------------------------------------------------------------------------- 5. MQAR
def fig_mqar():
    c = pd.read_csv(RES / "precond_mqar2/curves.csv")
    s1 = pd.read_csv(RES / "precond_mqar/summary.csv")
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.5))
    for rule, col, mk, lab in (("delta", BLUE, "o", "дельта"), ("diag_s", GRAY, "^", "диагональ + шаг от нагрузки"),
                               ("dlr1_s", ORANGE, "s", "Д15 + шаг от нагрузки")):
        g = c[c.config == rule].groupby("N").accuracy
        ax.plot(g.median().index, g.median().values, color=col, marker=mk, ms=3, lw=1.2, label=lab)
        ax.fill_between(g.min().index, g.min().values, g.max().values, color=col, alpha=0.15, lw=0)
    acc = [col for col in s1.columns if col.startswith("acc_")]
    xs = [int(a[4:]) for a in acc]
    r = s1[s1.rule == "rls"][acc]
    ax.plot(xs, r.median().values, color=AQUA, lw=1.2, ls="--", label="РМНК (без подбора скорости обучения)")
    ax.axhline(0.9, **REF)
    ax.set_xlabel("число пар N")
    ax.set_ylabel("точность")
    ax.set_ylim(0.35, 1.01)
    ru_axis(ax, "y", 1)
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "mqar.pdf")


# ---------------------------------------------------------------------------------------------- 6. языковая модель
LM_RULES = [("diag_s", "диагональ + шаг", ORANGE, "o", "-"), ("diag_sf", "то же с забыванием", ORANGE, "^", "--"),
            ("dlr1_sf", "Д15 + шаг с забыванием", GRAY, "s", "-")]
BINS = ["0–256", "256–512", "512–1024", "1024–1536", "1536–2047"]


def fig_lm():
    cr = pd.read_csv(RES / "lm_small/criterion.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
    xb = np.arange(len(BINS))
    for i, (rule, lab, col, mk, ls) in enumerate(LM_RULES):
        g = cr[cr.rule == rule].set_index("metric")
        y = np.array([g.loc[f"повторы с редкой парой, позиции {b}", "rel_diff"] for b in BINS]) * 100
        lo = np.array([g.loc[f"повторы с редкой парой, позиции {b}", "ci_lo"] for b in BINS]) * 100
        hi = np.array([g.loc[f"повторы с редкой парой, позиции {b}", "ci_hi"] for b in BINS]) * 100
        off = (i - 1) * 0.12
        a1.errorbar(xb + off, y, yerr=[y - lo, hi - y], color=col, marker=mk, ms=3.5, lw=1.0, ls=ls, capsize=1.5,
                    label=lab)
    a1.axhline(0, **REF)
    a1.set_xticks(xb, [b.replace("–", "–\n") for b in BINS], fontsize=7.2)
    a1.set_xlabel("позиции в тексте")
    a1.set_ylabel("изменение потерь против дельты, %")
    a1.set_title("а) повторы с редкой парой", fontsize=8.5)
    ru_axis(a1, "y")
    for rule, lab, col, mk, ls in [("delta", "дельта", BLUE, "D", "-")] + LM_RULES:
        w = json.loads((RES / f"lm_small/runs/{rule}-L6-d256-st6000-lr0.004-s42.json").read_text())["write"]
        a2.plot(xb, w["step0"], color=col, marker=mk, ms=3.5, lw=1.1, ls=ls, label=lab)
    a2.set_yscale("log")
    a2.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
    a2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_xticks(xb, [b.replace("–", "–\n") for b in BINS], fontsize=7.2)
    a2.set_xlabel("позиции в тексте")
    a2.set_ylabel("средний шаг записи, слой 0")
    a2.set_title("б) шаг записи по позициям", fontsize=8.5)
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    hs, ls_ = a2.get_legend_handles_labels()
    fig.legend(hs, ls_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.05, 1, 1))
    save(fig, "lm.pdf")


if __name__ == "__main__":
    fig_map()
    fig_share_memory()
    fig_trained()
    fig_mqar()
    fig_lm()
    if (RES / "paper_anisotropy/reference_risks.csv").exists():
        fig_real_keys()
    else:
        print("reference_risks.csv ещё нет: рисунок real_keys.pdf пропущен")
