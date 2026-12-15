"""Этап ПМ2: устойчив ли результат этапа ПМ.

Решение 2026-12-10: этап урезан до проверки скорости обучения (часть `lr`: дельта, dlr1_s и diag_s, сиды 42–44):
  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_mqar2.py grid --part lr
  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_mqar2.py report --part lr
Части `main` и `wide` (пять сидов, равная память, d_k = 64) отложены, код оставлен:
  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_mqar2.py pilot              # новые конфигурации, 200 шагов
  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_mqar2.py grid --part main   # d_k = 32 и контроль равной памяти
  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_mqar2.py grid --part wide   # d_k = 64, для отчёта
  PYTHONPATH=src:scripts .venv/bin/python scripts/precond_mqar2.py report

Отличия от этапа ПМ (`scripts/precond_mqar.py`), всё остальное то же:
  - сетка скорости обучения шире: {1e-3, 3e-3, 5e-3, 1e-2}; если лучшая — на верхнем краю, добавляется 2e-2;
  - пять сидов вместо трёх;
  - контроль равной памяти: дельта с `d_k = 33` (2112 чисел против 2113 у dlr1_s с `d_k = 32`);
  - для отчёта: слой с `d_k = 64`, N ~ U{4…256}, тест N = 16…320, три сида.
Прогоны этапа ПМ не пересчитываются: `run` берёт их из `results/precond_mqar/runs/`. Новые прогоны пишутся туда же,
выбор скорости обучения и сводки этапа — в `results/precond_mqar2/`. Прогоны идут по одному.
"""
import argparse
import csv
import datetime
import json
import math
import statistics as st

import torch

from exactcache.mqar import MQARNet, train
from precond_mqar import D_V, LOGS, ROOT, RUNS, STEPS, log_to, run, write_csv

RES2 = ROOT / "results/precond_mqar2"
LRS, LR_UP = (1e-3, 3e-3, 5e-3, 1e-2), 2e-2
SEEDS = (42, 43, 44, 45, 46)
BASE = dict(d_k=32, n_train=(4, 128), test_n=list(range(8, 161, 8)), eval_batch=128)
WIDE = dict(d_k=64, n_train=(4, 256), test_n=list(range(16, 321, 16)), eval_batch=64)
# конфигурация → (правило, слой и задача, сиды, подпись)
CONFIGS = {
    "delta": ("delta", BASE, SEEDS, "дельта, d_k = 32"),
    "dlr1_s": ("dlr1_s", BASE, SEEDS, "диагональ + ранг 1 + шаг, d_k = 32"),
    "diag_s": ("diag_s", BASE, SEEDS, "диагональ + шаг, d_k = 32"),
    "delta33": ("delta", {**BASE, "d_k": 33}, SEEDS, "дельта, d_k = 33 (равная память)"),
    "delta64": ("delta", WIDE, SEEDS[:3], "дельта, d_k = 64"),
    "dlr1_s64": ("dlr1_s", WIDE, SEEDS[:3], "диагональ + ранг 1 + шаг, d_k = 64"),
}
PARTS = {"lr": ("delta", "dlr1_s", "diag_s"), "main": ("delta", "dlr1_s", "delta33"), "wide": ("delta64", "dlr1_s64")}
PART_SEEDS = {"lr": 3}                              # часть lr — сиды 42–44, как на этапе ПМ


def seeds_of(cfg, part):
    return CONFIGS[cfg][2][:PART_SEEDS.get(part, len(SEEDS))]
NEED_PAIRED, NEED_EQUAL = 8.0, 6.0                  # критерий: медианы разностей N90, пары


def one(cfg, lr, seed, log):
    rule, kw, _, _ = CONFIGS[cfg]
    return run(rule, lr, seed, log, **kw)


def pilot(a):
    log = log_to(LOGS / "pilot2.log")
    for cfg in a.configs:
        rule, kw, _, _ = CONFIGS[cfg]
        torch.manual_seed(42)
        model = MQARNet(f"w_{rule}", n_layers=1, d_k=kw["d_k"], d_v=D_V).cuda()
        torch.cuda.reset_peak_memory_stats()
        sec = train(model, 200, 3e-3, 42, n_range=kw["n_train"], log_every=0)
        ok = all(torch.isfinite(p).all().item() for p in model.parameters())
        log(f"{cfg}: 200 шагов за {sec:.0f} с → 20 000 шагов за {sec * 100 / 60:.0f} мин; пик памяти: выделено "
            f"{torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ, занято {torch.cuda.max_memory_reserved() / 2**30:.2f} ГБ; "
            f"веса конечны: {'да' if ok else 'НЕТ'}")


def grid(a):
    """Сначала сетка скорости обучения при сиде 42 (прогоны конфигураций чередуются), выбор по валидации, затем сиды."""
    cfgs = PARTS[a.part]
    logs = {c: log_to(LOGS / f"pm2-{c}.log") for c in cfgs}
    res = {c: [] for c in cfgs}
    for lr in LRS:
        for c in cfgs:
            res[c].append(one(c, lr, 42, logs[c]))
    best = {}
    RES2.mkdir(parents=True, exist_ok=True)
    for c in cfgs:
        top = max(res[c], key=lambda r: r["val_mean"])
        if top["lr"] == LRS[-1]:                                      # лучшая на верхнем краю: одна добавочная точка
            res[c].append(one(c, LR_UP, 42, logs[c]))
            top = max(res[c], key=lambda r: r["val_mean"])
        best[c] = top["lr"]
        grid_txt = ", ".join(f"{r['lr']:g} → {r['val_mean']:.3f}" for r in res[c])
        edge = best[c] in (min(r["lr"] for r in res[c]), max(r["lr"] for r in res[c]))
        logs[c](f"{c}: выбран lr {best[c]:g} (валидация: {grid_txt})" + ("; ЛУЧШАЯ НА КРАЮ СЕТКИ" if edge else ""))
        (RES2 / f"lr_choice-{c}.json").write_text(json.dumps(
            {"lr": best[c], "on_edge": edge, "val_mean": {f"{r['lr']:g}": round(r["val_mean"], 4) for r in res[c]}}))
    for seed in SEEDS[1:]:
        for c in cfgs:
            if seed in seeds_of(c, a.part):
                one(c, best[c], seed, logs[c])
    for c in cfgs:
        logs[c](f"{c}: готово")


def load(part=None):
    """Законченные конфигурации: имя → прогоны по сидам при выбранной скорости обучения."""
    R, choice = {}, {}
    for c, (rule, kw, _, _) in CONFIGS.items():
        if part == "lr" and c not in PARTS["lr"]:
            continue
        seeds = seeds_of(c, part)
        f = RES2 / f"lr_choice-{c}.json"
        if not f.exists():
            continue
        choice[c] = json.loads(f.read_text())
        tag = "" if (kw["d_k"], kw["n_train"]) == (32, (4, 128)) else f"-dk{kw['d_k']}-N{kw['n_train'][1]}"
        runs = [RUNS / f"{rule}{tag}-L1-st{STEPS}-lr{choice[c]['lr']:g}-s{s}.json" for s in seeds]
        if all(p.exists() for p in runs):
            R[c] = [json.loads(p.read_text()) for p in runs]
    return R, choice


def sign_p(d):
    """Односторонний знаковый тест: вероятность получить не меньше стольких плюсов при равных шансах."""
    n, k = len(d), sum(v > 0 for v in d)
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def report(a):
    R, choice = load(a.part)
    if not R:
        print("законченных конфигураций нет")
        return
    rows, curves = [], []
    for c, rr in R.items():
        for r in rr:
            rows.append(dict(config=c, name=CONFIGS[c][3], rule=r["rule"], d_k=r["d_k"], lr=r["lr"], lr_on_edge=choice[c]["on_edge"],
                             seed=r["seed"], memory=r["memory"], N90=round(r["N90"], 2), N50=round(r["N50"], 2),
                             test_mean=round(r["test_mean"], 4), lam="" if not r["lam"] else round(r["lam"][0], 4),
                             failed=r["failed"]))
            curves += [dict(config=c, seed=r["seed"], N=int(N), accuracy=round(acc, 4)) for N, acc in r["test"].items()]
    write_csv(RES2 / "summary.csv", rows)
    write_csv(RES2 / "curves.csv", curves)                            # точность по числу пар: сетки у d_k = 32 и 64 разные
    print("конфигурация                           lr      память  N90 по сидам                             медиана  разброс")
    for c, rr in R.items():
        n90 = [r["N90"] for r in rr]
        print(f"{CONFIGS[c][3]:38s} {rr[0]['lr']:<7g} {rr[0]['memory']:<7d} " + "  ".join(f"{x:6.1f}" for x in n90).ljust(40)
              + f" {st.median(n90):7.1f}  {max(n90) - min(n90):6.1f}" + ("   lr на краю сетки" if choice[c]["on_edge"] else ""))
    crit = []

    def add(item, what, x, y, need=None, min_pos=None):
        if x not in R or y not in R:
            return
        d = [p["N90"] - q["N90"] for p, q in zip(R[x], R[y])]
        med, pos = st.median(d), sum(v > 0 for v in d)
        ok = "" if need is None else ("да" if pos >= min_pos and med >= need else "нет")
        crit.append(dict(item=item, comparison=what, diffs=" ".join(f"{v:+.1f}" for v in d), positive=f"{pos} из {len(d)}",
                         sign_p=round(sign_p(d), 3), median=round(med, 1),
                         median_rel=round(med / st.median(q["N90"] for q in R[y]), 3),
                         required="" if need is None else need, passed=ok))
    if a.part == "lr":                                                # критерий этапа ПМ при лучшей скорости обучения
        add("критерий", "N90(dlr1_s) − N90(delta), у каждого своя лучшая скорость", "dlr1_s", "delta", NEED_PAIRED, 3)
        add("отчёт", "N90(diag_s) − N90(delta): шаг с одной диагональю", "diag_s", "delta")
        add("отчёт", "N90(dlr1_s) − N90(diag_s): вклад ранга 1", "dlr1_s", "diag_s")
    else:
        add("критерий 1", "N90(dlr1_s) − N90(delta), d_k = 32 у обоих", "dlr1_s", "delta", NEED_PAIRED, 5)
        add("критерий 2", "N90(dlr1_s, d_k = 32) − N90(delta, d_k = 33): равная память", "dlr1_s", "delta33", NEED_EQUAL, 4)
        add("отчёт", "N90(delta, d_k = 33) − N90(delta, d_k = 32): лишняя единица d_k", "delta33", "delta")
        add("отчёт", "N90(dlr1_s) − N90(delta), d_k = 64 у обоих", "dlr1_s64", "delta64")
    if crit:
        write_csv(RES2 / "criterion.csv", crit)
        for r in crit:
            print(f"  {r['item']:10s} {r['comparison']:62s} {r['diffs']:34s} плюсов {r['positive']}, p = {r['sign_p']:.3f}, "
                  f"медиана {r['median']:+.1f} ({r['median_rel']:+.1%})"
                  + (f"  нужно ≥ {r['required']:g}: {r['passed']}" if r["passed"] else ""))
        main = [r["passed"] for r in crit if r["item"].startswith("критерий")]
        if len(main) == (1 if a.part == "lr" else 2):
            print("  критерий этапа:", "выполнен" if set(main) == {"да"} else "не выполнен")
        for c in R:
            print(f"  {c}: валидация по сетке — " + ", ".join(f"{k} → {v:.3f}" for k, v in choice[c]["val_mean"].items()))
    path = ROOT / "results/experiments.csv"
    have = {r["run_id"] for r in csv.DictReader(path.open())}
    with path.open("a", newline="") as f:
        for c, rr in R.items():
            for r in rr:
                rid = f"pm-{r['name']}"
                if rid in have:
                    continue
                have.add(rid)
                csv.writer(f).writerow([datetime.date.today().isoformat(), rid, "ПМ2", f"mqar-L1-dk{r['d_k']}", "—", CONFIGS[c][3],
                                        0, "MQAR", f"{r['N90']:.2f}", f"{r['test_mean']:.4f}", "",
                                        f"M1 = N90, M2 = средняя точность; lr {r['lr']:g}; сид {r['seed']}; {r['steps']} шагов; "
                                        f"{r['train_sec']:.0f} с; память слоя {r['memory']}"
                                        + (f"; λ {r['lam'][0]:.3g}" if r["lam"] else "") + (f"; сбой: {r['failed']}" if r["failed"] else "")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "grid", "report"))
    ap.add_argument("--part", choices=tuple(PARTS), default="lr")
    ap.add_argument("--configs", nargs="+", default=["delta33", "delta64", "dlr1_s64"], choices=tuple(CONFIGS))
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"pilot": pilot, "grid": grid, "report": report}[a.mode](a)
