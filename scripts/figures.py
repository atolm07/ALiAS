"""Рисунки для README и технического отчёта. Только готовые данные, без новых прогонов.

  PYTHONPATH=src .venv/bin/python scripts/figures.py            # → results/figures/*.png
  PYTHONPATH=src .venv/bin/python scripts/figures.py --tables   # сначала пересчитать сводные таблицы из data/
  PYTHONPATH=src .venv/bin/python scripts/figures.py --paper    # → papers/cache/figures/*.pdf: рисунки статьи «кэш»
                                                                #   без заголовков, плюс игрушки toy и capacity

Рисунки строятся только по таблицам из `results/`. Три таблицы — пересчёт готовых результатов из `data/`
(в git их нет), поэтому они лежат в `results/` и обновляются ключом `--tables`:
  results/stage1/rule_gains.csv     — выигрыш каждого правила кэша над памятью без кэша и И2 над П2
                                      (`data/stage1/sim`, счёт как в `scripts/stage1_report.py`);
  results/stage1/lever_by_point.csv — выигрыш И3 над И2 по точкам окна, нагруженные головы (`data/stage1/sim`);
  results/stage2a/token_shares.csv  — доли токенов по частям текста в 100 тестовых телефонных книгах.

1. tail_law.png       — закон доли хвоста: выигрыш исключающего кэша (онлайн, И2, РМНК, m = 32) против предсказания
                        τ₃₂(1 + ε) по головам, пять моделей (`results/audit/joined_*.csv`, `laws.csv`); шестая
                        панель — доля хвоста τ_m от размера кэша (`results/explore/cache_*.csv`).
2. rules_ladder.png   — этап 1: выигрыш каждого правила кэша над памятью без кэша (`rule_gains.csv`).
3. lever_load.png     — этап 1: где помогает поправка на рычаг (`lever_by_point.csv`).
4. mqar_curves.png    — этап 4а: точность от числа пар (`results/stage4a/summary.csv`).
5. mqar_memory.png    — этап 4а: порог N90 от памяти слоя (`results/stage4a/summary.csv`).
6. mqar_n90.png       — этап 4а: порог N90 по сидам (`results/stage4a/summary.csv`); рисунок README.
7. retrofit_2a.png    — этап 2а: точность ответа в готовой GDN 1.3B с 95% ДИ по текстам
                        (`results/stage2a/per_text.csv`, оракул — `results/explore/stage2a_oracle_per_text.csv`).
8. retrofit_slots.png — этап 2а: что держит кэш на вопросах (`per_text.csv`, `token_shares.csv`).

Оформление: один цвет на смысл, а не на ранг. «Без кэша» — синий, «с кэшем» — оранжевый, полное внимание —
нейтральный серый; запись дельтой — синий, запись РМНК — бирюзовый. Подписи — цветом текста, не цветом ряда;
второе кодирование — форма маркера; опорные линии — серый пунктир.
"""
import argparse
import csv
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e3e3e3", "#c2c2c2"
BLUE, ORANGE, AQUA, GRAY, LIGHT = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#d4d4d4"
REF = dict(color=INK2, lw=1.2, dashes=(5, 3.5))    # опорная линия: порог, уровень, предсказание
GRID_MAX = 160           # верх сетки N в этапе 4а: N90 = 160 значит «не меньше 160»
MODELS = [("gdn-340m", "GDN 340M"), ("gdn-1.3b", "GDN 1.3B"), ("gdn-340m-hybrid", "гибрид GDN 340M (3:1)"),
          ("deltanet-340m", "DeltaNet 340M"), ("qwen3.5-0.8b", "Qwen3.5-0.8B")]
D_K = {"gdn-340m": 256, "gdn-1.3b": 256, "gdn-340m-hybrid": 256, "deltanet-340m": 128, "qwen3.5-0.8b": 128}
PAPER = False                       # ключ --paper: рисунки статьи «кэш» — PDF без заголовков, подпись даёт LaTeX
PAPER_OUT = ROOT / "papers/cache/figures"
PAPER_FS = 1.12                     # в статье рисунок ужимается до ширины полосы, поэтому шрифты крупнее

plt.rcParams.update({
    "font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "text.color": INK,
})


def ru(x, digits=1):
    return f"{x:.{digits}f}".replace(".", ",")


def frame(fig, title, xlabel=None, xlabel_y=0.0, legend=None, ncol=3, top=0.4, bottom=0.0, **layout):
    """Заголовок, общая подпись оси и легенда — текстом фигуры: tight_layout их не учитывает и не оставляет пустот.

    top и bottom — поля под заголовок и под подпись с легендой, в дюймах. В режиме статьи заголовка нет (его роль
    играет подпись LaTeX), а все шрифты рисунка увеличены в PAPER_FS раз."""
    h = fig.get_figheight()
    s = PAPER_FS if PAPER else 1.0
    if PAPER:
        for t in fig.findobj(matplotlib.text.Text):
            t.set_fontsize(t.get_fontsize() * s)
        for ax in fig.axes:
            ax.tick_params(labelsize=plt.rcParams["font.size"] * s)
        top, bottom, xlabel_y = 0.06, bottom * s, xlabel_y * s
    else:
        fig.text(0.5, 1 - 0.04 / h, title, ha="center", va="top", fontsize=10.5, color=INK, linespacing=1.25)
    if xlabel:
        fig.text(0.5, xlabel_y / h, xlabel, ha="center", va="bottom", fontsize=9.5 * s, color=INK)
    if legend:
        fig.legend(handles=legend, loc="lower center", ncol=ncol, fontsize=8.5 * s, bbox_to_anchor=(0.5, -0.02 / h),
                   columnspacing=1.5)
    fig.tight_layout(rect=(0, bottom / h, 1, 1 - top / h), **layout)


def lab(readme, paper):
    """Подпись ряда: в README — как была, в статье — без «наш»."""
    return paper if PAPER else readme


def save(fig, name):
    """README — PNG в results/figures/, статья — PDF в papers/cache/figures/."""
    if PAPER:
        fig.savefig(PAPER_OUT / f"{name}.pdf")
    else:
        fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- таблицы из data/ (ключ --tables)

def _sim(model, rule, write, m=32, setting="A"):
    return np.load(ROOT / "data/stage1/sim" / model / f"{rule}_{write}_m{m}_{setting}.npz")["M1"]     # [L, T, H, P]


def _gain(new, base, mask=None, reps=1000, seed=42):
    """Медиана по головам выигрыша 1 − М1(new)/М1(base) и её 95% ДИ бутстрепом по текстам.

    new, base — [слои, тексты, головы]; М1 головы — среднее по текстам. Счёт как в `scripts/stage1_report.py`."""
    T = new.shape[1]

    def stat(idx):
        with np.errstate(invalid="ignore", divide="ignore"):
            g = 1 - new[:, idx].mean(1) / base[:, idx].mean(1)
        return float(np.nanmedian(g[mask] if mask is not None else g))
    rng = np.random.default_rng(seed)
    boot = np.array([stat(rng.integers(0, T, T)) for _ in range(reps)])
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return stat(np.arange(T)), float(lo), float(hi)


def tables():
    """Пересчёт сводных таблиц из готовых результатов в `data/` (новых прогонов нет)."""
    gains, lever = [], []
    for model, _ in MODELS:
        diag = pd.read_parquet(ROOT / "data/stage1" / f"diag_{model}.parquet")
        loaded = diag.groupby(["layer", "head"]).kappa.mean().unstack().to_numpy() >= 1      # [слои, головы]
        points = np.load(ROOT / "data/stage1/sim" / model / "I2_rls_m32_A.npz")["points"]
        for write in ("delta", "rls"):
            cells = [("P0", r, 32) for r in ("P1", "P2", "I1", "I2", "I3")] + [("P0", "I2", 16), ("P0", "I2", 64),
                                                                                 ("P2", "I2", 32)]
            for base, rule, m in cells:
                new, old = _sim(model, rule, write, m).mean(-1), _sim(model, base, write, m if base != "P0" else 32).mean(-1)
                g, lo, hi = _gain(new, old)
                gl, lol, hil = _gain(new, old, loaded) if loaded.any() else (np.nan,) * 3
                gains.append(dict(model=model, write=write, m=m, rule=rule, base=base, heads=loaded.size,
                                  gain_med_all=round(g, 4), ci_lo_all=round(lo, 4), ci_hi_all=round(hi, 4),
                                  loaded=int(loaded.sum()), gain_med_loaded=round(gl, 4), ci_lo_loaded=round(lol, 4),
                                  ci_hi_loaded=round(hil, 4)))
            if not loaded.any():
                continue
            a2, a3 = _sim(model, "I2", write), _sim(model, "I3", write)
            for p, t in enumerate(points):
                g, lo, hi = _gain(a3[..., p], a2[..., p], loaded)
                lever.append(dict(model=model, write=write, t=int(t), load=round(int(t) / D_K[model], 3),
                                  loaded=int(loaded.sum()), gain_med=round(g, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                                  M1_I2=round(float(np.median(a2[..., p].mean(1)[loaded])), 4),
                                  M1_I3=round(float(np.median(a3[..., p].mean(1)[loaded])), 4)))
        print(f"{model}: таблицы этапа 1 пересчитаны", flush=True)
    pd.DataFrame(gains).to_csv(ROOT / "results/stage1/rule_gains.csv", index=False)
    pd.DataFrame(lever).to_csv(ROOT / "results/stage1/lever_by_point.csv", index=False)

    from transformers import AutoTokenizer                                   # доли токенов: только токенизатор

    from exactcache.models import MODELS as SPECS
    from exactcache.phone import KINDS, encode, make_texts
    spec = SPECS["gdn-1.3b"]
    tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
    es = [encode(t, tok, 2048) for t in make_texts(100, 5, 5, 2026)]         # тестовые тексты этапа 2а: E = 5, сид 2026
    share = np.mean([np.bincount(e["kind"], minlength=len(KINDS)) / len(e["kind"]) for e in es], 0)
    pd.DataFrame(dict(kind=KINDS, share=share.round(4), texts=len(es),
                      tokens_mean=round(float(np.mean([len(e["ids"]) for e in es])), 1))
                 ).to_csv(ROOT / "results/stage2a/token_shares.csv", index=False)
    print("таблицы: results/stage1/rule_gains.csv, results/stage1/lever_by_point.csv, results/stage2a/token_shares.csv")


# ---------------------------------------------------------------- этап 1: выгрузки голов

def tail_law():
    laws = pd.read_csv(ROOT / "results/audit/laws.csv").set_index("model")
    fig = plt.figure(figsize=(8.4, 6.0))
    gs = fig.add_gridspec(2, 3)
    axes = []
    for i in range(5):
        axes.append(fig.add_subplot(gs[i // 3, i % 3], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None))
    lim = 0
    heads = {}
    for name, _ in MODELS:
        d = pd.read_csv(ROOT / f"results/audit/joined_{name}.csv")
        h = d.groupby(["layer", "head"])[["gain_cache", "pred_cache"]].mean()
        heads[name] = h
        lim = max(lim, h.to_numpy().max())
    lim = 100 * lim * 1.05
    for i, (ax, (name, title)) in enumerate(zip(axes, MODELS)):
        h = heads[name]
        r2 = np.corrcoef(h.gain_cache, h.pred_cache)[0, 1] ** 2
        assert abs(r2 - laws.loc[name, "r2_cache_head"]) < 1e-9
        ax.plot([0, lim], [0, lim], zorder=1, **REF)
        ax.scatter(100 * h.pred_cache, 100 * h.gain_cache, s=14, color=BLUE, alpha=0.55, lw=0, zorder=2)
        ax.set_title(title, fontsize=10, color=INK)
        ax.text(0.04, 0.95, f"R² = {ru(r2, 2)}\n{len(h)} голов", transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.tick_params(labelleft=i % 3 == 0, labelbottom=i >= 2)
        if i % 3 == 0:
            ax.set_ylabel("выигрыш кэша, %\n(онлайн, m = 32)")
        if i >= 2:
            ax.set_xlabel("предсказание τ₃₂(1 + ε), %")

    # шестая панель: сама доля хвоста растёт с размером кэша медленно
    ax = fig.add_subplot(gs[1, 2])
    ax.plot([0.3, 60], [0.3, 60], zorder=1, **REF)
    ax.text(22, 15, "невязки\nравны", fontsize=8, color=INK2, ha="left", va="top")
    lines = (("deltanet-340m", "DeltaNet 340M", 2048, ORANGE, "s", 7.5, 3), ("gdn-340m", "GDN 340M", 2048, BLUE, "o", 4.5, 4),
             ("qwen3.5-0.8b", "Qwen3.5-0.8B", 8192, AQUA, "^", 6, 3))      # у GDN и DeltaNet линии совпадают: GDN — поверх
    for name, label, n, color, marker, size, z in lines:
        c = pd.read_csv(ROOT / f"results/explore/cache_{name}.csv")
        ms = [int(col[4:]) for col in c.columns if col.startswith("tau_")]
        tau = c.groupby(["layer", "head"])[[f"tau_{m}" for m in ms]].mean().median()
        ax.plot([100 * m / n for m in ms], 100 * tau.to_numpy(), color=color, lw=1.8, marker=marker, ms=size, mec="white",
                mew=0.7, label=label, zorder=z)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 60)
    ax.set_ylim(2.5, 100)
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.set_xticks([0.4, 1.6, 6.25, 25], ["0,4", "1,6", "6,25", "25"])
    ax.set_yticks([3, 10, 30, 100])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_major_formatter(fmt)
    ax.set_title(lab("Доля хвоста от размера кэша", "Доля хвоста τ_m"), fontsize=10, color=INK)
    ax.set_xlabel("пар в кэше, % окна (m / n)")
    ax.set_ylabel("доля хвоста τ_m, %", labelpad=1)
    h, names = ax.get_legend_handles_labels()
    ax.legend([h[1], h[0], h[2]], [names[1], names[0], names[2]], loc="upper left", fontsize=7.6, handlelength=1.6,
              borderaxespad=0.1, labelspacing=0.25)
    frame(fig, "Закон доли хвоста: выигрыш точного кэша задаётся хвостом невязок\n(точка — голова, среднее по текстам; "
          "пунктир — равенство)", top=0.44)
    save(fig, "tail_law")


def rules_ladder():
    d = pd.read_csv(ROOT / "results/stage1/rule_gains.csv")
    d = d[(d.base == "P0") & (d.m == 32)].set_index(["model", "write", "rule"])
    rules = [("P1", "П1: окно из m последних"), ("P2", lab("П2: «как HOLA»", "П2: по образцу HOLA")),
             ("I1", lab("И1: «как STILL»", "И1: по образцу STILL")), ("I2", lab("И2: «как LoLA»", "И2: по образцу LoLA")),
             ("I3", "И3: И2 с рычагом")]
    fig, axes = plt.subplots(1, 5, figsize=(8.6, 2.95), sharex=True, sharey=True)
    for ax, (name, title) in zip(axes, MODELS):
        for write, color, marker, dy in (("delta", BLUE, "o", 0.19), ("rls", AQUA, "s", -0.19)):
            for i, (rule, _) in enumerate(rules):
                r, y = d.loc[(name, write, rule)], len(rules) - 1 - i + dy
                ax.plot([100 * r.ci_lo_all, 100 * r.ci_hi_all], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
                ax.scatter([100 * r.gain_med_all], [y], s=36, color=color, marker=marker, edgecolor="white", linewidths=0.8,
                           zorder=3)
        ax.axhline(2.5, color=AXIS, lw=0.8, zorder=1)                 # выше — пересекающиеся, ниже — исключающие
        ax.set_title(lab(title.replace(" GDN 340M (3:1)", " 340M (3:1)"), title.replace(" GDN 340M (3:1)", " 3:1")),
                     fontsize=9.5, color=INK)
        ax.set_xlim(0, 15)
        ax.set_ylim(-0.6, len(rules) - 0.4)
        ax.set_xticks([0, 5, 10, 15])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rules)), [label for _, label in rules][::-1])
    handles = [plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=6, label="запись дельтой, β модели"),
               plt.Line2D([], [], color=AQUA, marker="s", ls="", ms=6, label="запись РМНК"),
               plt.Line2D([], [], color=INK2, lw=2, label="95% ДИ по текстам")]
    frame(fig, "Правила кэша на выгрузках пяти моделей (m = 32): правила выбора расходятся на проценты,\n"
          "рычаг (И3 против И2) не добавляет ничего; П — пары кэша пишутся и в состояние, И — не пишутся",
          lab("выигрыш над памятью без кэша (П0): снижение ошибки чтения М1, %, медиана по головам",
              "выигрыш над памятью без кэша (П0): снижение ошибки самочтения М1, %, медиана по головам"), xlabel_y=0.22,
          legend=handles, top=0.44, bottom=0.42, w_pad=0.6)
    save(fig, "rules_ladder")


def lever_load():
    d = pd.read_csv(ROOT / "results/stage1/lever_by_point.csv")
    d = d[d.model == "gdn-340m"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.05))
    for write, color, marker, label in (("delta", BLUE, "o", "запись дельтой, β модели"), ("rls", AQUA, "s", "запись РМНК")):
        g = d[d.write == write].sort_values("load")
        a.errorbar(g.load, 100 * g.gain_med, yerr=[100 * (g.gain_med - g.ci_lo), 100 * (g.ci_hi - g.gain_med)], color=color,
                   lw=2, marker=marker, ms=6.5, mec="white", mew=1, elinewidth=1.4, label=label, zorder=3)
        b.plot(g.load, g.M1_I2, color=color, lw=2, marker=marker, ms=6.5, mec="white", mew=1, zorder=3)
        first = g.iloc[0]
        a.annotate(f"{100 * first.gain_med:+.1f}%".replace(".", ",").replace("-", "−"), (first.load, 100 * first.gain_med),
                   xytext=(9, -3 if write == "rls" else -9), textcoords="offset points", fontsize=8.5, color=INK)
        b.annotate(ru(first.M1_I2, 4 if first.M1_I2 < 0.01 else 2), (first.load, first.M1_I2),
                   xytext=(9, -9) if write == "rls" else (4, -13), textcoords="offset points", fontsize=8.5, color=INK)
    a.axhline(0, color=AXIS, lw=1, zorder=1)
    a.set_title("Выигрыш И3 над И2, %", fontsize=10, color=INK)
    b.set_title(lab("Ошибка чтения М1 при правиле И2", "Ошибка самочтения М1 при правиле И2"), fontsize=10, color=INK)
    a.set_ylim(-13, 30)
    a.set_yticks([0, 10, 20, 30])
    b.set_ylim(-0.07, 0.5)
    b.set_yticks([0, 0.2, 0.4])
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ru(v)))
    for ax in (a, b):
        ax.set_xticks(range(1, 9))
        ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", lw=2, ms=6.5, mec="white", label="запись дельтой, β модели"),
               plt.Line2D([], [], color=AQUA, marker="s", lw=2, ms=6.5, mec="white", label="запись РМНК")]
    frame(fig, "Где помогает поправка на рычаг: только у порога ёмкости t = d_k, а там ошибка РМНК почти нулевая\n"
          "(GDN 340M, 12 нагруженных голов, m = 32; отрезок — 95% ДИ по текстам)",
          lab("нагрузка t / d_k: число записанных пар к точке замера в единицах размера ключа d_k = 256",
              "нагрузка памяти ν = t / d_k: число записанных пар в единицах размера ключа d_k = 256"), xlabel_y=0.22,
          legend=handles, top=0.44, bottom=0.42, w_pad=2.5)
    save(fig, "lever_load")


# ---------------------------------------------------------------- этап 4а: MQAR

NS = list(range(8, GRID_MAX + 1, 8))


def _n90(acc, level=0.9):
    """Первое пересечение уровня сверху с линейной интерполяцией по сетке N (как в `scripts/stage4a_report.py`)."""
    for i in range(1, len(NS)):
        if acc[i - 1] >= level > acc[i]:
            return NS[i - 1] + (acc[i - 1] - level) / (acc[i - 1] - acc[i]) * (NS[i] - NS[i - 1])
    return float(GRID_MAX)


def _mqar():
    d = pd.read_csv(ROOT / "results/stage4a/summary.csv")
    curves = {c: g.sort_values("seed")[[f"acc_{n}" for n in NS]].to_numpy() for c, g in d.groupby("config")}   # [сиды, N]
    return d, curves


def _naive(gdn, m):
    """Грубая модель: m пар кэша читаются точно, остальные N − m — с точностью GDN при N − m парах."""
    s = m // 8
    return np.array([[(m + (n - m) * row[i - s]) / n if i >= s else 1.0 for i, n in enumerate(NS)] for row in gdn])


def mqar_curves():
    _, curves = _mqar()
    spec = [  # ключи при m = 16 и m = 32, подпись, цвет, маркер
        (("attn", "attn"), "полное внимание", GRAY, "x"),
        (("gdn_eq16", "gdn_eq32"), "GDN той же памяти (d_k = 56 / 80)", BLUE, "D"),
        (("ours16", "ours32"), lab("наш: исключающий кэш", "исключающий кэш, чтение с невязками"), ORANGE, "s"),
        (("hola16", "hola32"), lab("«как HOLA»: пересекающийся кэш", "по образцу HOLA: пересекающийся кэш"), ORANGE, "v"),
        (("gdn", "gdn"), "GDN, d_k = 32", BLUE, "o"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    for j, (ax, m) in enumerate(zip(axes, (16, 32))):
        ax.axhline(0.9, zorder=1, **REF)
        naive = np.median(_naive(curves["gdn"], m), 0)
        ax.plot(NS, naive, color=INK2, lw=1.2, ls=(0, (1.2, 1.6)), zorder=2)
        for keys, label, color, marker in spec:
            a = curves[keys[j]]
            med = np.median(a, 0)
            ax.fill_between(NS, a.min(0), a.max(0), color=color, alpha=0.12, lw=0, zorder=2)
            ax.plot(NS, med, color=color, lw=1.8, marker=marker, ms=5 if marker != "x" else 4.5, mec="white" if marker != "x" else color,
                    mew=0.7 if marker != "x" else 1.2, zorder=3)
        ax.set_xlim(0, GRID_MAX + 4)
        ax.set_ylim(0.25, 1.03)
        ax.set_xticks(range(0, GRID_MAX + 1, 32))
        ax.set_title(f"m = {m} слотов кэша", fontsize=10, color=INK)
        ax.set_xlabel("число пар N")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ru(v)))
    axes[0].set_ylabel("точность ответов")
    axes[0].text(2, 0.885, "уровень 0,9: порог N90", fontsize=8, color=INK2, va="top")
    handles = [plt.Line2D([], [], color=c, marker=mk, lw=1.8, ms=5, mec="white" if mk != "x" else c, label=lab)
               for _, lab, c, mk in spec[::-1]]
    handles.append(plt.Line2D([], [], color=INK2, lw=1.2, ls=(0, (1.2, 1.6)),
                              label=lab("грубая модель: кэш точен, остальные N − m пар — как у GDN",
                                        "грубая модель: кэш точен, остальные N − m пар – как у GDN")))
    frame(fig, "MQAR, один слой, обучение с нуля: точность от числа пар\n"
          "(линия — медиана по 3 сидам, полоса — разброс сидов)", legend=handles, ncol=2, top=0.44, bottom=0.62, w_pad=1.5)
    save(fig, "mqar_curves")


def mqar_memory():
    d, _ = _mqar()
    g = d.groupby("config")
    mem, n90 = g.memory.first(), g.N90.apply(list)
    lines = [  # подпись, конфигурации слева направо, цвет, маркер
        ("GDN: растёт d_k", ("gdn", "gdn_eq16", "gdn_eq32"), BLUE, "o"),
        (lab("наш кэш: растёт m", "исключающий кэш: растёт m"), ("gdn", "ours16", "ours32"), ORANGE, "s"),
        (lab("«как HOLA»", "по образцу HOLA"), ("gdn", "hola16", "hola32"), ORANGE, "v"),
    ]
    place = {"gdn": ((-8, -3), "right"), "gdn_eq16": ((8, -11), "left"), "gdn_eq32": ((-8, 6), "right"),   # сдвиг подписи, выравнивание
             "ours16": ((-6, 7), "right"), "ours32": ((0, 9), "center"), "hola16": ((6, -14), "left"), "hola32": ((0, -15), "center")}
    fig, ax = plt.subplots(figsize=(4.4, 3.35))
    ax.axhline(GRID_MAX, zorder=1, **REF)
    ax.text(1510, GRID_MAX + 2.5, f"верх сетки: N = {GRID_MAX}", fontsize=8, color=INK2, va="bottom")
    for label, configs, color, marker in lines:
        x, med = [mem[c] for c in configs], [st.median(n90[c]) for c in configs]
        ax.plot(x, med, color=color, lw=1.8, zorder=2)
        for c, xi, mi in zip(configs, x, med):
            if c == "gdn" and color != BLUE:
                continue
            ax.scatter([xi] * len(n90[c]), n90[c], s=14, color=color, alpha=0.4, lw=0, zorder=3)
            ax.scatter([xi], [mi], s=52, color=color, marker=marker, edgecolor="white", linewidths=0.9, zorder=4)
            ax.annotate(f"≥ {GRID_MAX}" if mi >= GRID_MAX else ru(mi), (xi, mi), xytext=place[c][0], textcoords="offset points",
                        fontsize=8.3, color=INK, ha=place[c][1])
    ax.set_xlim(1450, 5500)
    ax.set_ylim(50, 175)
    ax.set_xticks([2048, 3600, 5152], ["2048\nd_k = 32", "≈ 3600\nd_k = 56\nили m = 16", "≈ 5150\nd_k = 80\nили m = 32"])
    ax.set_xlabel("память слоя на генерации, чисел")
    ax.set_ylabel("порог N90, пар")
    handles = [plt.Line2D([], [], color=c, marker=mk, lw=1.8, ms=6, mec="white", label=lab) for lab, _, c, mk in lines]
    ax.legend(handles=handles, loc="upper left", fontsize=8.3, bbox_to_anchor=(0.0, 0.89), borderaxespad=0.2)
    frame(fig, "MQAR: порог ёмкости от памяти слоя\n(крупный знак — медиана по 3 сидам, мелкий — сид)", top=0.44)
    save(fig, "mqar_memory")


def mqar_n90():
    rows = list(csv.DictReader((ROOT / "results/stage4a/summary.csv").open()))
    n90 = {}
    for r in rows:
        n90.setdefault(r["config"], []).append(float(r["N90"]))
    # строки снизу вверх; у каждой — ключ конфигурации для m = 16 и m = 32, цвет и маркер
    spec = [
        ("GDN, d_k = 32", ("gdn", "gdn"), BLUE, "o"),
        ("«как HOLA»: пересекающийся кэш", ("hola16", "hola32"), ORANGE, "v"),
        ("наш: исключающий кэш,\nчтение с невязками", ("ours16", "ours32"), ORANGE, "s"),
        ("исключающий кэш,\nсумма со шлюзом", ("gsum16", "gsum32"), ORANGE, "^"),
        ("GDN той же памяти\n(d_k = 56 / 80)", ("gdn_eq16", "gdn_eq32"), BLUE, "D"),
        ("полное внимание", ("attn", "attn"), GRAY, "x"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True)
    for j, (ax, m) in enumerate(zip(axes, (16, 32))):
        for y, (label, keys, color, marker) in enumerate(spec):
            vals = n90[keys[j]]
            med = st.median(vals)
            ax.scatter(vals, [y] * len(vals), s=22, color=color, alpha=0.45, lw=0, zorder=2)
            ax.scatter([med], [y], s=70, color=color, marker=marker, zorder=3,
                       linewidths=1.6 if marker == "x" else 0)
            top = med >= GRID_MAX                                     # упёрлось в верх сетки: подпись слева от знака
            ax.text(med - 5 if top else med + 4, y if top else y + 0.22, f"≥ {GRID_MAX}" if top else ru(med), fontsize=8.5,
                    color=INK, ha="right" if top else "left", va="center" if top else "bottom")
        ax.axvline(st.median(n90["gdn"]), zorder=1, **REF)
        ax.axvline(GRID_MAX, color=AXIS, lw=1, zorder=1)
        ax.set_xlim(40, GRID_MAX + 6)
        ax.set_title(f"m = {m} слотов кэша", fontsize=10, color=INK)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(spec)), [s[0] for s in spec])
    fig.supxlabel("порог N90: число пар, при котором точность падает до 90%", fontsize=9.5, color=INK, y=0.12)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", ls="", label="GDN без кэша"),
               plt.Line2D([], [], color=ORANGE, marker="s", ls="", label="GDN с кэшем"),
               plt.Line2D([], [], color=GRAY, marker="x", ls="", label="полное внимание"),
               plt.Line2D([], [], color=INK2, marker="o", ls="", alpha=0.45, ms=4, label="отдельный сид"),
               plt.Line2D([], [], label="порог GDN, d_k = 32", **REF),
               plt.Line2D([], [], color=AXIS, lw=1, label=f"верх сетки: N = {GRID_MAX}")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("MQAR, обучение с нуля, один слой: кэш сдвигает порог при том же d_k,\n"
                 "но GDN той же памяти лучше (крупный знак — медиана по 3 сидам)", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.15, 1, 0.95), w_pad=2)
    fig.savefig(OUT / "mqar_n90.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- этап 2а: готовая GDN 1.3B

def boot_ci(x, reps=1000, seed=42):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def retrofit_2a():
    acc = {}
    for r in csv.DictReader((ROOT / "results/stage2a/per_text.csv").open()):
        acc.setdefault((r["variant"], int(r["m"])), []).append(float(r["acc"]))
    for r in csv.DictReader((ROOT / "results/explore/stage2a_oracle_per_text.csv").open()):
        acc.setdefault(("oracle", int(r["m"])), []).append(float(r["acc"]))
    spec = [  # снизу вверх
        ("оракул: только справочник\n(разведка, вне критерия)", "oracle", ORANGE, "D", False),
        (lab("«как HOLA»: пересекающийся", "по образцу HOLA: пересекающийся"), "hola", ORANGE, "v", True),
        (lab("наш: исключающий, β‖r‖²", "исключающий по β‖r‖²"), "ours", ORANGE, "s", True),
        (lab("«как LoLA»: окно m/2 + кэш m/2", "по образцу LoLA: окно m/2 + кэш m/2"), "lola", ORANGE, "^", True),
        ("окно из m последних пар", "window", ORANGE, "o", True),
        ("без кэша", "none", BLUE, "o", True),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    base = np.mean(acc[("none", 0)])
    for ax, m in zip(axes, (32, 64)):
        for y, (label, key, color, marker, filled) in enumerate(spec):
            x = np.array(acc[(key, 0 if key == "none" else m)])
            mean, lo, hi = boot_ci(x)
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([mean], [y], s=60, marker=marker, zorder=3,
                       facecolor=color if filled else "white", edgecolor=color, linewidths=1.6)
            ax.text(lo - 0.012, y, ru(mean, 2), va="center", ha="right", fontsize=8.5, color=INK)
        ax.axvline(base, zorder=1, **REF)
        ax.set_xlim(0, 0.55)
        ax.set_title(f"m = {m} слотов на голову", fontsize=10, color=INK)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ru(v)))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(spec)), [s[0] for s in spec])
    frame(fig, "Готовая GDN 1.3B без обучения, телефонные книги: любой кэш вредит, даже оракул\n"
          "(отрезок — 95% ДИ бутстрепа по 100 текстам)",
          lab("точность ответа: доля номеров, названных целиком верно (пунктир — без кэша)",
              "точность ответа: доля номеров, названных целиком верно (пунктир – без кэша)"), xlabel_y=0.03, top=0.44,
          bottom=0.22, w_pad=2)
    save(fig, "retrofit_2a")


def retrofit_slots():
    d = pd.read_csv(ROOT / "results/stage2a/per_text.csv")
    d = d[d.variant != "none"].groupby(["variant", "m"])[["share_directory", "share_quiz", "share_prose", "share_other"]].mean()
    tok = pd.read_csv(ROOT / "results/stage2a/token_shares.csv").set_index("kind").share
    parts = [("directory", "справочник: то, о чём спросят", BLUE, "white"), ("quiz", "вопросы и ответы", GRAY, "white"),
             ("prose", "проза", LIGHT, INK)]
    rows = [(lab("«как HOLA»", "по образцу HOLA"), "hola"), (lab("наш", "исключающий"), "ours"),
            (lab("«как LoLA»", "по образцу LoLA"), "lola"), ("окно", "window"),
            ("все токены текста", None)]                               # снизу вверх
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.7), sharey=True)
    for ax, m in zip(axes, (32, 64)):
        for y, (label, key) in enumerate(rows):
            share = {k: (tok[k] if key is None else d.loc[(key, m), f"share_{k}"]) for k, *_ in parts}
            left = 0.0                                                # «прочее» (меньше 0,3% слотов) не рисуем
            for k, _, color, ink in parts:
                w = 100 * share[k]
                ax.barh(y, w, left=left, height=0.56, color=color, edgecolor="white", linewidth=1.6, zorder=2)
                if w >= 17:
                    ax.text(left + w / 2, y, f"{ru(w, 0)}%", ha="center", va="center", fontsize=8, color=ink, zorder=3)
                left += w
            ax.text(102, y, f"{ru(100 * share['directory']) if share['directory'] else '0'}%", va="center", fontsize=8.5,
                    color=INK)
        ax.axhline(len(rows) - 1.5, color=AXIS, lw=0.8, zorder=1)
        ax.text(102, len(rows) - 0.42, "на справочнике", fontsize=8, color=INK2, va="bottom")
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.55, len(rows) - 0.3)
        ax.set_title(f"m = {m} слотов на голову", fontsize=10, color=INK, x=lab(0.5, 0.36))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.grid(visible=False)
        ax.spines["right"].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for _, lab, c, _ in parts]
    frame(fig, "Что держит кэш, когда модель отвечает на вопросы: доля слотов по частям текста\n"
          "(готовая GDN 1.3B, среднее по 100 текстам, всем слоям и головам)", legend=handles, top=0.44, bottom=0.24,
          w_pad=5.5)
    fig.subplots_adjust(right=0.86 if PAPER else 0.885, wspace=1.0 if PAPER else 0.78)
    save(fig, "retrofit_slots")


# ---------------------------------------------------------------- игрушки (только статья, ключ --paper)

def toy():
    """Случайные единичные пары, d = 64, m = 16: ошибка чтения от n/d (`results/toy_gpu/cache_rules.csv`)."""
    d = pd.read_csv(ROOT / "results/toy_gpu/cache_rules.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    spec = [  # столбец, подпись, цвет, маркер, штрих
        ("none", "без кэша", BLUE, "o", "-"),
        ("window", "окно из m последних", ORANGE, "o", ":"),
        ("hola", "по образцу HOLA: невязка при записи", ORANGE, "v", "-"),
        ("lola", "текущая ошибка, офлайн", ORANGE, "^", "-"),
        ("excl", "исключающий, онлайн", ORANGE, "s", "-"),
        ("incl_opt", "МНК, пересекающийся", INK, None, (0, (5, 3))),
        ("excl_opt", "МНК, исключающий, жадно", INK, None, (0, (6, 2, 1.5, 2))),
    ]
    for x, text in ((1.0, "n = d"), (1.25, "n = d + m")):
        ax.axvline(x, color=AXIS, lw=1, zorder=1)
        ax.text(x + 0.04, 1.5, text, fontsize=8.5, color=INK2, va="top", rotation=90)
    for col, label, color, marker, ls in spec:
        ax.plot(d.ratio, d[col], color=color, lw=1.6, ls=ls, marker=marker, ms=4.2,
                mfc="white" if col == "window" else color, mec=color if col == "window" else "white", mew=0.7,
                label=label, zorder=3)
    ax.set_xlim(0.2, 4.05)
    ax.set_ylim(-0.02, 1.55)
    ax.set_xticks([0.25, 1, 1.25, 2, 3, 4], ["0,25", "1", "1,25", "2", "3", "4"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ru(v)))
    ax.set_xlabel("число пар к размерности ключа, n / d")
    ax.set_ylabel("ошибка чтения на пару")
    handles, labels = ax.get_legend_handles_labels()
    frame(fig, None, legend=handles, ncol=2, bottom=0.78)
    save(fig, "toy")


def capacity():
    """Ёмкость линейной памяти, d = 64: сумма, дельта, МНК (`tools/data/capacity.csv`)."""
    d = pd.read_csv(ROOT / "tools/data/capacity.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(d.ratio, d.hebb_theory, zorder=2, **REF)
    ax.plot(d.ratio, d.lstsq_theory, zorder=2, **REF)
    spec = [("hebb", "сумма: S = KᵀV", GRAY, "o"),
            ("delta", "дельта, β = 1, один проход", BLUE, "s"),
            ("lstsq", "МНК", AQUA, "D")]
    for col, label, color, marker in spec:
        ax.plot(d.ratio, d[col], color=color, lw=1.7, marker=marker, ms=3.4, mec="white", mew=0.5, label=label,
                markevery=2, zorder=3)
    ax.text(2.1, 1.85, "(n − 1)/d", fontsize=8.5, color=INK2, ha="left")
    ax.text(3.2, 0.6, "1 − d/n", fontsize=8.5, color=INK2, ha="left")
    ax.axvline(1, color=AXIS, lw=1, zorder=1)
    ax.set_xlim(0, 4.05)
    ax.set_ylim(0, 2.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ru(v)))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ru(v)))
    ax.set_xlabel("число пар к размерности ключа, n / d")
    ax.set_ylabel("ошибка чтения")
    handles, _ = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], label="теория: (n − 1)/d и 1 − d/n", **REF))
    frame(fig, None, legend=handles, ncol=2, bottom=0.62)
    save(fig, "capacity")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true", help="пересчитать сводные таблицы из data/ (нужны выгрузки и токенизатор)")
    ap.add_argument("--paper", action="store_true", help="рисунки статьи «кэш»: PDF в papers/cache/figures/")
    args = ap.parse_args()
    if args.tables:
        tables()
    if args.paper:
        PAPER = True
        plt.rcParams.update({"pdf.fonttype": 42})
        PAPER_OUT.mkdir(parents=True, exist_ok=True)
        for draw in (toy, capacity, tail_law, rules_ladder, lever_load, mqar_curves, mqar_memory, retrofit_2a,
                     retrofit_slots):
            draw()
        print("готово:", ", ".join(sorted(p.name for p in PAPER_OUT.glob("*.pdf"))))
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for draw in (tail_law, rules_ladder, lever_load, mqar_curves, mqar_memory, mqar_n90, retrofit_2a,
                     retrofit_slots):
            draw()
        print("готово:", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
