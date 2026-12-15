"""Этап 4а: MQAR, сдвиг порога ёмкости.

  PYTHONPATH=src .venv/bin/python scripts/stage4a_mqar.py pilot --steps 3000 10000         # пилот: gdn и attn, 1 и 2 слоя; кэш — только скорость
  PYTHONPATH=src .venv/bin/python scripts/stage4a_mqar.py grid --steps S --layers L  # сетка: подбор lr при сиде 42, затем сиды 43 и 44

Каждый прогон сетки — JSON в `results/stage4a/runs/` и строка в `results/experiments.csv`
(M1 = порог N90 на тесте, M2 = средняя точность на тесте). Уже посчитанные прогоны пропускаются.
Пилот — разведка: JSON в `data/stage4a/pilot/`, в таблицу экспериментов не попадает.
"""
import argparse
import csv
import datetime
import json
from pathlib import Path

import torch

from exactcache.mqar import MQARNet, evaluate, memory_per_layer, probe, threshold, train

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/stage4a/runs"
PILOT = ROOT / "data/stage4a/pilot_noecho"            # pilot/ — первые прогоны с эхом ответа (до 2026-12-08 22:40)
LOGS = ROOT / "data/stage4a/logs"
TEST_N = list(range(8, 161, 8))                     # пилот: порог GDN ≈ 62 при d_k = 32, нужен запас сверху
VAL_SEED, TEST_SEED, N_SEQ = 1, 2, 256
LRS = (1e-3, 3e-3, 1e-2)                            # пилот: при 1e-3 и 3000 шагах GDN не выходит с плато
D_K, D_V = 32, 64
N_TRAIN = (4, 128)                                  # N ~ U{4, …, 128} при обучении

CONFIGS = {
    "gdn": dict(variant="gdn", d_k=D_K, m=0),
    "attn": dict(variant="attn", d_k=D_K, m=0),
    "gdn_eq16": dict(variant="gdn", d_k=56, m=0),
    "gdn_eq32": dict(variant="gdn", d_k=80, m=0),
    **{f"{v}{m}": dict(variant=v, d_k=D_K, m=m) for v in ("ours", "gsum", "hola") for m in (16, 32)},
}
RULE = {"gdn": "—", "attn": "внимание", "ours": "И2-блок, чтение Д1", "gsum": "И2-блок, сумма+η", "hola": "П2, сумма+η"}


def log_to(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a")
    def log(msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        f.write(line + "\n"); f.flush()
    return log


def run(name, cfg, layers, steps, lr, seed, out_dir, log):
    out = out_dir / f"{name}.json"
    if out.exists():
        return json.loads(out.read_text())
    torch.manual_seed(seed)
    model = MQARNet(cfg["variant"], n_layers=layers, d_k=cfg["d_k"], d_v=D_V, m=cfg["m"]).cuda()
    log(f"{name}: старт, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} млн параметров")
    sec = train(model, steps, lr, seed, n_range=N_TRAIN, log=lambda s: log(f"{name}: {s}"))
    val = evaluate(model, TEST_N, N_SEQ, VAL_SEED)
    test = evaluate(model, TEST_N, N_SEQ, TEST_SEED)
    pr = {N: probe(model, N, TEST_SEED) for N in (48, 64, 96, 128)} if cfg["m"] and cfg["variant"] != "gdn" else {}
    res = dict(name=name, **cfg, layers=layers, d_v=D_V, steps=steps, lr=lr, seed=seed, train_sec=round(sec, 1),
               memory=memory_per_layer(cfg["variant"], 1, cfg["d_k"], D_V, cfg["m"]),
               val=val, test=test, val_mean=sum(val.values()) / len(val), test_mean=sum(test.values()) / len(test),
               N90_val=threshold(val), N90=threshold(test), probe=pr)
    log(f"{name}: готово за {sec:.0f} с; N90 = {res['N90']:.1f}, средняя точность {res['test_mean']:.3f}, "
        + " ".join(f"{N}:{a:.2f}" for N, a in test.items()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def add_row(res):
    path = ROOT / "results/experiments.csv"
    rid = f"s4a-{res['name']}"
    if any(r["run_id"] == rid for r in csv.DictReader(path.open())):
        return
    v = res["variant"]
    with path.open("a", newline="") as f:
        csv.writer(f).writerow([datetime.date.today().isoformat(), rid, "4а", f"mqar-L{res['layers']}-dk{res['d_k']}",
                                RULE[v], "—" if v == "attn" else "delta", res["m"], "MQAR",
                                f"{res['N90']:.2f}", f"{res['test_mean']:.4f}", "",
                                f"M1 = N90, M2 = средняя точность; lr {res['lr']:g}; сид {res['seed']}; "
                                f"{res['steps']} шагов; {res['train_sec']:.0f} с"])


def pilot(a):
    log = log_to(LOGS / "pilot_noecho.log")
    for steps in a.steps:
        for layers in (1, 2):
            for c in ("gdn", "attn"):
                run(f"{c}-L{layers}-lr{a.lr:g}-s42-st{steps}", CONFIGS[c], layers, steps, a.lr, 42, PILOT, log)
    for c in ("ours16", "gsum32", "hola16", "gdn_eq32"):            # только скорость и отсутствие ошибок
        model = MQARNet(CONFIGS[c]["variant"], n_layers=1, d_k=CONFIGS[c]["d_k"], d_v=D_V, m=CONFIGS[c]["m"]).cuda()
        torch.cuda.reset_peak_memory_stats()
        sec = train(model, 200, a.lr, 42, log_every=0)
        log(f"{c}: 200 шагов за {sec:.0f} с, пик памяти {torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ")


def grid(a):
    log = log_to(LOGS / f"grid-L{a.layers}.log")
    a.steps = a.steps[0]
    tag = f"L{a.layers}-st{a.steps}"
    best = {}
    for c, cfg in CONFIGS.items():                                    # подбор lr при сиде 42
        res = [run(f"{c}-{tag}-lr{lr:g}-s42", cfg, a.layers, a.steps, lr, 42, RUNS, log) for lr in LRS]
        best[c] = max(res, key=lambda r: r["val_mean"])
        log(f"{c}: выбран lr {best[c]['lr']:g} (валидация: "
            + ", ".join(f"{r['lr']:g} → {r['val_mean']:.3f}" for r in res) + ")")
        add_row(best[c])
    (RUNS.parent / f"lr_choice-{tag}.json").write_text(json.dumps({c: r["lr"] for c, r in best.items()}, indent=1))
    for seed in (43, 44):
        for c, cfg in CONFIGS.items():
            add_row(run(f"{c}-{tag}-lr{best[c]['lr']:g}-s{seed}", cfg, a.layers, a.steps, best[c]["lr"], seed, RUNS, log))
    log("сетка готова")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "grid"))
    ap.add_argument("--steps", type=int, nargs="+", default=[4000])
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-3, help="скорость обучения пилота")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"pilot": pilot, "grid": grid}[a.mode](a)
