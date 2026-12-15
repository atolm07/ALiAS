"""Этап ПМ: малый слой с нуля на MQAR с разными правилами записи.

  PYTHONPATH=src .venv/bin/python scripts/precond_mqar.py pilot                    # скорость и отсутствие ошибок, 200 шагов
  PYTHONPATH=src .venv/bin/python scripts/precond_mqar.py grid --rules delta       # подбор lr при сиде 42, затем сиды 43, 44
  PYTHONPATH=src .venv/bin/python scripts/precond_mqar.py report                   # сводка, критерий, строки experiments.csv

Слой, задача, обучение и оценка — как на этапе 4а (`exactcache.mqar`, `scripts/stage4a_mqar.py`): 1 слой, `d_k = 32`,
`d_v = 64`, 20 000 шагов, N ~ U{4…128}, порог N90 на тесте. Отличие одно — смеситель `WriteMixer` (дельта без затухания)
с правилом записи из `exactcache.precond.write_rule`. Прогоны идут по одному: два процесса сразу занимают 7,8 ГБ
видеопамяти и идут втрое медленнее. Прогоны — `results/precond_mqar/runs/`, журналы — `data/precond_mqar/logs/`.
"""
import argparse
import csv
import datetime
import json
import statistics as st
from pathlib import Path

import torch

from exactcache.mqar import MQARNet, evaluate, memory_per_layer, threshold, train

ROOT = Path(__file__).resolve().parents[1]
RES, LOGS = ROOT / "results/precond_mqar", ROOT / "data/precond_mqar/logs"
RUNS = RES / "runs"
RULES = ("delta", "dlr1", "diag_s", "dlr1_s", "rls")
NAME = {"delta": "дельта (контроль)", "dlr1": "диагональ + ранг 1", "diag_s": "диагональ + шаг от нагрузки",
        "dlr1_s": "диагональ + ранг 1 + шаг от нагрузки", "rls": "точный РМНК (ориентир)"}
TEST_N = list(range(8, 161, 8))
VAL_SEED, TEST_SEED, N_SEQ = 1, 2, 256
LRS = (1e-3, 3e-3)                                  # этап 4а: при 1e-2 слой не обучается
SEEDS = (42, 43, 44)
D_K, D_V, STEPS, N_TRAIN = 32, 64, 20000, (4, 128)
NEED = 8.0                                          # критерий: медиана прироста N90 не меньше 8 пар


def log_to(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a")

    def log(msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def run(rule, lr, seed, log, steps=STEPS, d_k=D_K, n_train=N_TRAIN, test_n=TEST_N, eval_batch=128):
    """Один прогон; готовый берётся из файла. Этап ПМ — параметры по умолчанию; другой `d_k` или диапазон N (этап ПМ2)
    попадают в имя прогона."""
    tag = "" if (d_k, n_train) == (D_K, N_TRAIN) else f"-dk{d_k}-N{n_train[1]}"
    name = f"{rule}{tag}-L1-st{steps}-lr{lr:g}-s{seed}"
    out = RUNS / f"{name}.json"
    if out.exists():
        return json.loads(out.read_text())
    torch.manual_seed(seed)
    model = MQARNet(f"w_{rule}", n_layers=1, d_k=d_k, d_v=D_V).cuda()
    log(f"{name}: старт, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} млн параметров")
    res = dict(name=name, rule=rule, d_k=d_k, d_v=D_V, steps=steps, lr=lr, seed=seed, n_train=list(n_train),
               memory=memory_per_layer(f"w_{rule}", 1, d_k, D_V, 0))
    try:
        sec = train(model, steps, lr, seed, n_range=n_train, log=lambda s: log(f"{name}: {s}"))
        val = evaluate(model, test_n, N_SEQ, VAL_SEED, batch=eval_batch)
        test = evaluate(model, test_n, N_SEQ, TEST_SEED, batch=eval_batch)
        lam = model.mix[0].log_lam.detach().exp().tolist() if model.mix[0].log_lam is not None else None
        res.update(train_sec=round(sec, 1), val=val, test=test, val_mean=sum(val.values()) / len(val),
                   test_mean=sum(test.values()) / len(test), N90_val=threshold(val), N90=threshold(test),
                   N50=threshold(test, 0.5), lam=lam, failed="")
        log(f"{name}: готово за {sec:.0f} с; N90 = {res['N90']:.1f}, N50 = {res['N50']:.1f}, средняя точность "
            f"{res['test_mean']:.3f}" + (f", λ = {lam[0]:.3g}" if lam else "") + "; "
            + " ".join(f"{N}:{a:.2f}" for N, a in test.items() if N % (test_n[-1] // 5) == 0))
    except RuntimeError as e:                       # расходимость: неконечные веса, разложение Холецкого не прошло
        res.update(train_sec=0.0, val={}, test={}, val_mean=0.0, test_mean=0.0, N90_val=0.0, N90=0.0, N50=0.0, lam=None,
                   failed=str(e)[:200])
        log(f"{name}: прогон не удался — {res['failed']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def pilot(a):
    log = log_to(LOGS / "pilot.log")
    for rule in a.rules:
        torch.manual_seed(42)
        model = MQARNet(f"w_{rule}", n_layers=1, d_k=D_K, d_v=D_V).cuda()
        torch.cuda.reset_peak_memory_stats()
        sec = train(model, 200, 1e-3, 42, n_range=N_TRAIN, log_every=0)
        ok = all(torch.isfinite(p).all().item() for p in model.parameters())
        log(f"{rule}: 200 шагов за {sec:.0f} с → 20 000 шагов за {sec * 100 / 60:.0f} мин; пик памяти "
            f"{torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ; веса конечны: {'да' if ok else 'НЕТ'}")


def grid(a):
    """Прогоны правил чередуются (сначала все правила с одной lr и одним сидом): парное сравнение видно раньше.
    Порядок на числа не влияет: каждый прогон сам задаёт сид."""
    logs = {rule: log_to(LOGS / f"{rule}.log") for rule in a.rules}
    res = {rule: [] for rule in a.rules}
    for lr in LRS:                                                    # подбор lr при сиде 42 по валидации
        for rule in a.rules:
            res[rule].append(run(rule, lr, 42, logs[rule]))
    best = {}
    for rule in a.rules:
        best[rule] = max(res[rule], key=lambda r: r["val_mean"])["lr"]
        logs[rule](f"{rule}: выбран lr {best[rule]:g} (валидация: "
                   + ", ".join(f"{r['lr']:g} → {r['val_mean']:.3f}" for r in res[rule]) + ")")
        RES.mkdir(parents=True, exist_ok=True)
        (RES / f"lr_choice-{rule}.json").write_text(json.dumps({"lr": best[rule]}))
    for seed in SEEDS[1:]:
        for rule in a.rules:
            run(rule, best[rule], seed, logs[rule])
    for rule in a.rules:
        logs[rule](f"{rule}: готово")


def load():
    R = {}
    for rule in RULES:
        f = RES / f"lr_choice-{rule}.json"
        if not f.exists():
            continue
        lr = json.loads(f.read_text())["lr"]
        runs = [RUNS / f"{rule}-L1-st{STEPS}-lr{lr:g}-s{s}.json" for s in SEEDS]
        if all(p.exists() for p in runs):
            R[rule] = [json.loads(p.read_text()) for p in runs]
    return R


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(a):
    R = load()
    rows = [dict(rule=rule, name=NAME[rule], lr=r["lr"], seed=r["seed"], memory=r["memory"], N90=round(r["N90"], 2),
                 N50=round(r["N50"], 2), test_mean=round(r["test_mean"], 4), lam="" if not r["lam"] else round(r["lam"][0], 4),
                 failed=r["failed"], **{f"acc_{N}": round(r["test"].get(str(N), r["test"].get(N, 0.0)), 4) for N in TEST_N})
            for rule, rr in R.items() for r in rr]
    if not rows:
        print("законченных правил нет")
        return
    write_csv(RES / "summary.csv", rows)
    print("правило                                  lr      память  N90 по сидам            медиана  средняя точность  λ")
    for rule, rr in R.items():
        n90 = [r["N90"] for r in rr]
        print(f"{NAME[rule]:40s} {rr[0]['lr']:<7g} {rr[0]['memory']:<7d} " + "  ".join(f"{x:6.1f}" for x in n90)
              + f"  {st.median(n90):7.1f}  {st.median(r['test_mean'] for r in rr):.3f}             "
              + ("" if not rr[0]["lam"] else ", ".join(f"{r['lam'][0]:.3g}" for r in rr)))
    crit = []

    def add(item, what, x, y, need=None):
        if x not in R or y not in R:
            return
        d = [p["N90"] - q["N90"] for p, q in zip(R[x], R[y])]
        med = st.median(d)
        ok = "" if need is None else ("да" if all(v > 0 for v in d) and med >= need else "нет")
        crit.append(dict(item=item, comparison=what, seed42=round(d[0], 1), seed43=round(d[1], 1), seed44=round(d[2], 1),
                         median=round(med, 1), required="" if need is None else need, passed=ok))
    add("критерий", "N90(диагональ + ранг 1 + шаг) − N90(дельта)", "dlr1_s", "delta", NEED)
    add("отчёт", "N90(диагональ + ранг 1) − N90(дельта): одно направление", "dlr1", "delta")
    add("отчёт", "N90(диагональ + шаг) − N90(дельта): шаг без ранга 1", "diag_s", "delta")
    add("отчёт", "N90(диагональ + ранг 1 + шаг) − N90(диагональ + шаг): вклад ранга 1", "dlr1_s", "diag_s")
    add("отчёт", "N90(точный РМНК) − N90(дельта): верхняя граница", "rls", "delta")
    add("отчёт", "N90(точный РМНК) − N90(диагональ + ранг 1 + шаг): что осталось", "rls", "dlr1_s")
    if crit:
        write_csv(RES / "criterion.csv", crit)
        for r in crit:
            print(f"  {r['item']:9s} {r['comparison']:68s} {r['seed42']:+6.1f} {r['seed43']:+6.1f} {r['seed44']:+6.1f}  "
                  f"медиана {r['median']:+6.1f}" + (f"  нужно ≥ {r['required']:g}: {r['passed']}" if r["passed"] else ""))
    path = ROOT / "results/experiments.csv"
    have = {r["run_id"] for r in csv.DictReader(path.open())}
    with path.open("a", newline="") as f:
        for rule, rr in R.items():
            for r in rr:
                rid = f"pm-{r['name']}"
                if rid in have:
                    continue
                csv.writer(f).writerow([datetime.date.today().isoformat(), rid, "ПМ", f"mqar-L1-dk{D_K}", "—", NAME[rule], 0, "MQAR",
                                        f"{r['N90']:.2f}", f"{r['test_mean']:.4f}", "",
                                        f"M1 = N90, M2 = средняя точность; lr {r['lr']:g}; сид {r['seed']}; {r['steps']} шагов; "
                                        f"{r['train_sec']:.0f} с; память слоя {r['memory']}"
                                        + (f"; λ {r['lam'][0]:.3g}" if r["lam"] else "") + (f"; сбой: {r['failed']}" if r["failed"] else "")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "grid", "report"))
    ap.add_argument("--rules", nargs="+", default=list(RULES), choices=RULES)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"pilot": pilot, "grid": grid, "report": report}[a.mode](a)
