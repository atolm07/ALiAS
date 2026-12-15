"""Этап РК-Б: регрессия в контексте, обученный однослойный слой.

  PYTHONPATH=src .venv/bin/python scripts/icl_trained.py pilot                     # К3, число шагов, замер времени
  PYTHONPATH=src .venv/bin/python scripts/icl_trained.py grid  --families axes-100 --rules delta own rls
  PYTHONPATH=src .venv/bin/python scripts/icl_trained.py seeds --families axes-100 --rules delta own rls
  PYTHONPATH=src .venv/bin/python scripts/icl_trained.py report                    # сводка, критерий, контроли

Слой, данные и правила — `exactcache.icl_train`. На семейство три правила: дельта (0 шкалы), своё правило из П1 в клетке
«полное» (`own`: по осям — diag, общая составляющая — dlr1, 4 направления — groups4) и точный РМНК (1 шкалы).
grid — сетка скоростей обучения при сиде 42, выбор по риску n/d = 10 на 512 валидационных последовательностях (блоки 0–1
РК-А), при лучшей на верхнем краю — ещё 2·10⁻²; seeds — сиды 43 и 44 с выбранной скоростью. Тест — 2048 последовательностей
(блоки 2–9 РК-А), общие для всех правил и сидов. Число шагов фиксирует пилот (results/icl_trained/steps.json).
Прогоны идут строго по одному; готовый прогон берётся из файла (results/icl_trained/runs/), поэтому части можно
перезапускать. Риски по последовательностям и веса — data/icl_trained/.

Перезапуск (`--v2`, с побочной проверкой обучаемого шлюза): вопросы только читают (на вопросах
β = 0 у всех правил, группы открывают только примеры), К1 — 1,2 × риск дельты без обучения в конфигурации РК-А по
метрике РК-Б (results/icl_trained/untrained_reference.csv). Сводки — results/icl_trained_v2/, данные — data/icl_trained_v2/,
строки rkb2-* в results/experiments.csv. Часть side — побочная проверка: дельта без маски, флаг в шлюзе.

  PYTHONPATH=src .venv/bin/python scripts/icl_trained.py --v2 pilot
  PYTHONPATH=src .venv/bin/python scripts/icl_trained.py --v2 grid --rules delta
  PYTHONPATH=src .venv/bin/python scripts/icl_trained.py --v2 side                 # после основного счёта, если К1 выполнен
"""
import argparse
import csv
import datetime
import json
import re
import statistics as st
import time
from pathlib import Path

import numpy as np
import torch

from exactcache import icl
from exactcache.icl_train import (FAMS, OWN, PAIRS, TEST_BLOCKS, VAL_BLOCKS, WIN, ICLNet, eval_data, evaluate, k3_errors,
                                  train, train_batch, tokens)

ROOT = Path(__file__).resolve().parents[1]
RES, DATA = ROOT / "results/icl_trained", ROOT / "data/icl_trained"
RUNS, RAW, WEIGHTS, LOGS = RES / "runs", DATA / "runs", DATA / "weights", DATA / "logs"
V2, PREFIX = False, "rkb"                         # перезапуск включает `configure(True)`
QKX, QKX_FAMS = False, ("common-0.6",)            # починка общей составляющей: ключ и запрос только из x (`--v2 --qkx`)
K1_REF_FILE = ROOT / "results/icl_trained/untrained_reference.csv"          # опорные риски К1 перезапуска (только чтение)
SIDE_FAM = "axes-100"                             # побочная проверка шлюза; до решения 2026-12-13 — common-0.6
LRS, LR_EXTRA = (1e-3, 3e-3, 1e-2), 2e-2
SEEDS = (42, 43, 44)
PILOT = dict(fam="axes-100", rule="delta", lr=3e-3, seed=42)
PILOT_STEPS, PILOT_DROP = 6000, 0.02              # ориентир; удвоение, если за последние 20% шагов риск упал > 2%
NEED_SHARE = {"common-0.6": 0.34, "axes-100": 0.36, "strong-4-30": 0.25}     # (б): половина доли РК-А
K1_FACTOR, K2_ROOM = 1.2, 1.5
RULE_RU = {"delta": "дельта", "diag": "диагональ", "dlr1": "диагональ + ранг 1 по среднему (Д15)",
           "groups4": "диагональ + ранг 4 по средним групп", "rls": "точный РМНК"}
ROLE = {"delta": "0 шкалы", "rls": "1 шкалы"}
DECISIONS = (
    "Точный РМНК считается кусками по 64 токена (формула Вудбери, fp64, `icl_train.rls_write`), а не разложением "
    "Холецкого матрицы T×T из `precond.write_rule(..., \"rls\")`: правило то же (тест: u, шаг и градиенты по k, β, λ "
    "совпадают до 10⁻⁹), шаг обучения в ~10 раз быстрее (26 мс против 280 мс на правило и ядро).",
    "Номера групп для ранга 4 считает ядро Triton (`icl_train.group_assign`), эталон — цикл `group_assign_loop`; на "
    "245 760 решениях номера и знаки совпали. Ранг 4 по группам при β ≡ 1 совпадает со структурой groups4 РК-А до 10⁻¹³.",
    "Группы: отнесение ключа к группе и открытие групп — по ключам, как в РК-А (первые 4 токена открывают 4 группы, "
    "даже если это вопросы с β ≈ 0); с весами β — счётчики и центры групп, как требует план («все накопленные суммы — с "
    "весами β»).",
    "Обучение в fp32 без bf16 (на этапе ПМ — bf16): риск порядка 10⁻³ требует точности выше bf16.",
    "Валидация и тест — те же последовательности, что подбор и отчёт РК-А (`icl.synth_block`, блоки 0–1 и 2–9, свои "
    "фиксированные сиды); обучающие — свежие на каждом шаге из генератора с сидом прогона.",
    "Потери — средний квадрат ошибки по всем 320 вопросам против наблюдаемых y_i (с шумом), как в постановке; риск — "
    "против целей без шума.",
    "К1 проверяется на каждом из трёх сидов (в плане не сказано «медиана»), К2 — по медиане, как в плане.",
    "Как у `MQARNet`: последний RMSNorm перед выходом сохранён; затухание весов 0,1 действует на все параметры, в том "
    "числе log λ и log μ; входной и выходной линейные слои — со сдвигом.",
)
DECISIONS_V2 = (
    "Маска: β на токене = σ(wᵀh + b) · (1 − флаг), флаг берётся из входа; градиент в шлюз от вопросов нулевой. Так β = 0 на "
    "вопросах у дельты, своего правила и РМНК; суммы структур и РМНК копятся с этими весами, поэтому вопросы в них не "
    "входят. Проверено: с маской u и шаг на примерах совпадают с тем же правилом на одних примерах без маски (до 10⁻¹⁴), "
    "на вопросах шаг ровно 0 (`tests/test_icl_train.py`).",
    "У РМНК нижняя граница β ≥ 10⁻⁶ (как в `precond.write_rule`) действует только на примерах: на вопросах вес ровно 0, "
    "иначе вопросы входили бы в P с весом 10⁻⁶. √β берётся до умножения на маску (у √0 бесконечная производная).",
    "Группы ранга 4: первые 4 примера открывают группы 0–3 (ядро Triton и эталон fp64 исправлены по протоколу); вопросу "
    "номер группы даётся по ближайшему центру, но с β = 0 он ни на что не влияет.",
    "Поведение первого запуска воспроизводится: без маски новый код побитно совпадает с кодом первого запуска (номера "
    "групп, u и шаг всех правил, выход слоя, 200 шагов обучения), маска 1 на всех токенах — побитно без маски "
    "(отдельная проверка вне репозитория и тесты).",
    "К3 перезапуска — с маской (вопросы с β = 0), для дельты, трёх своих правил и РМНК; дельта добавлена к четырём строкам "
    "первого запуска.",
    "Предел К1 — 1,2 × риск из untrained_reference.csv без округления (в плане — округлённые 0,0242 / 0,0137 / 0,0192).",
    "В таблицах β на вопросах — та β, что пишет (с маской — 0); шлюз на вопросах не учитывается.",
    "Остальное как в первом запуске: точный РМНК кусками по 64 токена (формула Вудбери); номера групп считает ядро Triton; "
    "обучение в fp32; валидация и тест — блоки 0–1 и 2–9 РК-А; потери против y с шумом, риск против целей без шума; "
    "последний RMSNorm, затухание весов 0,1 на всех параметрах (в том числе log λ, log μ и шлюз β), сдвиги во входном и "
    "выходном слоях.",
    "Побочная проверка: c умножается на флаг (1 на вопросах, 0 на примерах), поэтому на примерах шлюз тот же, что у дельты "
    "с маской; без затухания весов — b_proj (вес и сдвиг) и c, у остальных параметров 0,1. β по ходу обучения — средние по "
    "512 валидационным последовательностям до обучения и после каждых 10% шагов.",
    "Продолжение счёта (решение автора 2026-12-13, после итога перезапуска): своё правило и РМНК — только в "
    "семействах, где К1 выполнен; семейство с невыполненным К1 засчитывается как невыполненное; побочная проверка "
    "перенесена с общей составляющей на «по осям».",
)
DECISIONS_QKX = (
    "Починка общей составляющей: проекции ключа и запроса — матрицы 32 × 32 без сдвига от x-части токена "
    "(`ICLMixer(qk_from_x=True)`). Они создаются после базовых, поэтому при том же сиде начальные веса MLP и выходного "
    "слоя другие, чем в перезапуске; у всех трёх правил семейства они одинаковы.",
    "Число шагов — из пилота перезапуска (6000), пилот не повторялся. Сошлось ли обучение — справочно, по падению "
    "валидационного риска за последние 20% шагов.",
    "К3 не повторялся: ядро и правила записи те же. Путь «ключ и запрос из x» проверен тестом `test_qk_from_x`: ключ и "
    "запрос не зависят от y и флага, предсказания причинны, градиенты конечны у всех правил.",
    "К1 проверяется до счёта Д15 и РМНК (часть k1check); при невыполненном К1 они не считаются.",
)


def configure(v2: bool, qkx: bool = False):
    """Перезапуск: свои папки сводок и данных, маска записи на вопросах, префикс строк rkb2. Починка общей составляющей
    (только вместе с перезапуском): ключ и запрос только из x, папки *_v2_qkx, префикс rkb2x."""
    global RES, DATA, RUNS, RAW, WEIGHTS, LOGS, V2, PREFIX, QKX
    if qkx and not v2:
        raise SystemExit("--qkx — только вместе с --v2")
    if v2:
        RES, DATA = ROOT / "results/icl_trained_v2", ROOT / "data/icl_trained_v2"
        V2, PREFIX = True, "rkb2"
    if qkx:
        RES, DATA = ROOT / "results/icl_trained_v2_qkx", ROOT / "data/icl_trained_v2_qkx"
        QKX, PREFIX = True, "rkb2x"
    RUNS, RAW, WEIGHTS, LOGS = RES / "runs", DATA / "runs", DATA / "weights", DATA / "logs"


def log_to(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a")

    def log(msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def rules_of(fam: str, rules) -> list[str]:
    return [OWN[fam] if r == "own" else r for r in rules]


_DATA = {}


def data(fam: str):
    """Валидационные и тестовые последовательности семейства (на видеокарте держится одно семейство)."""
    if fam not in _DATA:
        _DATA.clear()
        torch.cuda.empty_cache()
        _DATA[fam] = (eval_data(fam, VAL_BLOCKS), eval_data(fam, TEST_BLOCKS))
    return _DATA[fam]


def run_name(fam, rule, lr, seed, steps):
    return f"{fam}-{rule}-st{steps}-lr{lr:g}-s{seed}"


def run(fam: str, rule: str, lr: float, seed: int, steps: int, log, side: bool = False) -> dict:
    """Один прогон: обучение, оценка на валидации и тесте; готовый берётся из файла. В перезапуске — маска записи на
    вопросах; side — побочная проверка (без маски, флаг в шлюзе), имя с префиксом side-."""
    name = ("side-" if side else "") + run_name(fam, rule, lr, seed, steps)
    out = RUNS / f"{name}.json"
    if out.exists():
        return json.loads(out.read_text())
    val, test = data(fam)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    mask = V2 and not side
    model = ICLNet(rule, mask_questions=mask, flag_gate=side, qk_from_x=QKX).cuda()
    res = dict(name=name, family=fam, rule=rule, lr=lr, seed=seed, steps=steps, memory=icl.memory(rule, 32),
               params=sum(p.numel() for p in model.parameters()), failed="", date=datetime.date.today().isoformat(),
               mask=mask, side=side, **({"qk_from_x": True} if QKX else {}))
    log(f"{name}: старт, {res['params']} параметров" + ("; вопросы только читают" if mask else "")
        + ("; флаг в шлюзе, без маски" if side else "") + ("; ключ и запрос только из x" if QKX else ""))
    track = {} if V2 else None
    if side:                                    # β до обучения
        ev0 = evaluate(model, val)
        track[0] = {key: ev0[key].mean().item() for key in ("beta_q", "beta_e", "step_e")}
        log(f"{name}: до обучения β: вопросы {track[0]['beta_q']:.2e}, примеры {track[0]['beta_e']:.3f}")
    t0 = time.perf_counter()
    try:
        sec, losses, curve = train(model, fam, steps, lr, seed, val=val, log=lambda s: log(f"{name}: {s}"), track=track)
        ev_val, ev_test = evaluate(model, val), evaluate(model, test)
        if not (torch.isfinite(ev_test["risk"]).all() and torch.isfinite(ev_val["risk"]).all()):
            raise RuntimeError("неконечный риск на валидации или тесте")
        lam, mu = model.mix[0].lam_mu()
        tr = ev_test["risk"]
        res.update(train_sec=round(sec, 1), total_sec=round(time.perf_counter() - t0, 1),
                   val_curve={str(s): v for s, v in curve.items()}, val_risk=ev_val["risk"][:, -1].mean().item(),
                   test_risk=tr[:, -1].mean().item(), test_risk_nd2=tr[:, 1].mean().item(),
                   test_risk_nd4=tr[:, 3].mean().item(), test_windows=tr.mean(0).tolist(),
                   lam=None if lam is None else lam.item(), mu=None if mu is None else mu.item(),
                   beta_q=ev_test["beta_q"].mean().item(), beta_e=ev_test["beta_e"].mean().item(),
                   step_e=ev_test["step_e"].mean().item(), beta_e_windows=ev_test["beta_e"].tolist(),
                   beta_q_windows=ev_test["beta_q"].tolist(), step_e_windows=ev_test["step_e"].tolist(),
                   final_loss=losses[-1] if losses else None)
        if track is not None:
            res["val_track"] = {str(s): v for s, v in track.items()}
        if side:
            res["flag_c"] = model.mix[0].flag_c.item()
        RAW.mkdir(parents=True, exist_ok=True)
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(RAW / f"{name}.npz", test_risk=tr.numpy(), val_risk=ev_val["risk"].numpy(),
                            losses=np.array(losses))
        torch.save(model.state_dict(), WEIGHTS / f"{name}.pt")
        log(f"{name}: готово за {sec:.0f} с обучения; риск n/d = 10: валидация {res['val_risk']:.5f}, тест "
            f"{res['test_risk']:.5f}; n/d = 2: {res['test_risk_nd2']:.4f}, 4: {res['test_risk_nd4']:.4f}"
            + (f"; λ = {res['lam']:.4g}" if lam is not None else "") + (f", μ = {res['mu']:.4g}" if mu is not None else "")
            + f"; β: вопросы {res['beta_q']:.4f}, примеры {res['beta_e']:.3f}")
    except RuntimeError as e:                   # расходимость: неконечные потери, разложение Холецкого не прошло
        res.update(train_sec=0.0, total_sec=round(time.perf_counter() - t0, 1), val_risk=None, test_risk=None,
                   failed=str(e)[:300])
        log(f"{name}: прогон не удался — {res['failed']}")
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    RUNS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def steps_file() -> Path:
    """Файл пилота: при починке общей составляющей — пилот перезапуска (число шагов одно на все прогоны)."""
    return ROOT / "results/icl_trained_v2/steps.json" if QKX else RES / "steps.json"


def fixed_steps() -> int:
    f = steps_file()
    if not f.exists():
        raise SystemExit("число шагов не зафиксировано: сначала часть pilot")
    return json.loads(f.read_text())["steps"]


def choose(res: list[dict]):
    ok = [r for r in res if not r["failed"] and r["val_risk"] is not None]
    return min(ok, key=lambda r: r["val_risk"]) if ok else None


def load_choice() -> dict:
    f = RES / "lr_choice.json"
    return json.loads(f.read_text()) if f.exists() else {}


# ---------------------------------------------------------------------------------------------------------------------
# Части
# ---------------------------------------------------------------------------------------------------------------------

def pilot(a):
    """К3 до счёта; число шагов по правилу удвоения; замер времени шага всех правил и оценка счёта."""
    if QKX:
        raise SystemExit("при починке общей составляющей пилот не нужен: число шагов — из пилота перезапуска")
    log = log_to(LOGS / "pilot.log")
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    k3_set = (("diag", "axes-100"), ("dlr1", "common-0.6"), ("groups4", "strong-4-30"), ("rls", "axes-100"))
    if V2:                                      # перезапуск: К3 с маской, и для дельты
        k3_set = (("delta", "axes-100"),) + k3_set
    for rule, fam in k3_set:
        err = k3_errors(rule, fam, masked=V2)
        ok = err["выход"] < 5e-3 and all(v < 1e-2 for k, v in err.items() if k != "выход" and v == v)
        rows.append(dict(rule=rule, family=fam, **{k: f"{v:.2e}" for k, v in err.items()}, passed="да" if ok else "нет"))
        log(f"К3 {rule} ({fam}): " + ", ".join(f"{k} {v:.2e}" for k, v in err.items()) + f" — {'да' if ok else 'НЕТ'}")
    write_csv(RES / "k3.csv", rows)
    if not all(r["passed"] == "да" for r in rows):
        raise SystemExit("К3 не выполнен — счёт не начинаем")
    steps, hist = PILOT_STEPS, []
    while True:
        r = run(PILOT["fam"], PILOT["rule"], PILOT["lr"], PILOT["seed"], steps, log)
        if r["failed"]:
            raise SystemExit(f"пилот не удался: {r['failed']}")
        c = r["val_curve"]
        r80, r100 = c[str(int(0.8 * steps))], c[str(steps)]
        drop = (r80 - r100) / r80
        hist.append(dict(steps=steps, risk80=r80, risk100=r100, drop=drop, train_sec=r["train_sec"]))
        log(f"пилот {steps} шагов: риск на 80% {r80:.5f}, в конце {r100:.5f}, падение {100 * drop:.2f}% "
            f"({'> 2%: шаги удваиваются' if drop > PILOT_DROP else '≤ 2%: число шагов зафиксировано'})")
        if drop <= PILOT_DROP:
            break
        steps *= 2
    per_step = bench(log)
    runs_per = len(LRS) + len(SEEDS) - 1
    est = {fam: {rule: per_step[rule] * steps * runs_per for rule in ("delta", OWN[fam], "rls")} for fam in FAMS}
    total_h = sum(sum(v.values()) for v in est.values()) / 3600
    log(f"оценка счёта: {steps} шагов × {runs_per} прогонов на пару (без добавочной скорости 2·10⁻²): "
        + "; ".join(f"{fam}: {sum(v.values()) / 60:.0f} мин" for fam, v in est.items()) + f"; всего {total_h:.1f} ч"
        + (" — больше 6 ч: сначала «по осям»" if total_h > 6 else ""))
    (RES / "steps.json").write_text(json.dumps(dict(steps=steps, history=hist, sec_per_step=per_step,
                                                    estimate_hours=round(total_h, 2)), ensure_ascii=False, indent=1))


def bench(log, n: int = 30, warm: int = 5) -> dict:
    """Секунды на шаг обучения (данные, прямой и обратный проходы, оптимизатор) для каждого правила на его семействе."""
    out = {}
    for rule, fam in (("delta", "axes-100"), ("diag", "axes-100"), ("dlr1", "common-0.6"), ("groups4", "strong-4-30"),
                      ("rls", "axes-100")):
        torch.manual_seed(0)
        model = ICLNet(rule, mask_questions=V2).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        gen = torch.Generator(device="cuda").manual_seed(0)
        for i in range(warm + n):
            if i == warm:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            X, Y = train_batch(fam, 64, gen)
            loss = torch.nn.functional.mse_loss(model(tokens(X, Y)), Y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        out[rule] = (time.perf_counter() - t0) / n
        log(f"шаг обучения {rule} ({fam}): {1000 * out[rule]:.1f} мс")
    return out


def grid(a):
    """Сетка скоростей при сиде 42 для каждой пары (семейство, правило); выбор по валидации."""
    steps = fixed_steps()
    for fam in a.families:
        for rule in rules_of(fam, a.rules):
            log = log_to(LOGS / f"{fam}-{rule}.log")
            res = [run(fam, rule, lr, 42, steps, log) for lr in LRS]
            best = choose(res)
            if best is not None and best["lr"] == LRS[-1]:
                res.append(run(fam, rule, LR_EXTRA, 42, steps, log))
                best = choose(res)
            choice = load_choice()
            choice[f"{fam}/{rule}"] = dict(lr=None if best is None else best["lr"],
                                           val={f"{r['lr']:g}": r["val_risk"] for r in res})
            (RES / "lr_choice.json").write_text(json.dumps(choice, ensure_ascii=False, indent=1))
            log(f"{fam}/{rule}: " + ("все скорости разошлись" if best is None else f"выбрана скорость {best['lr']:g}")
                + " (валидация: " + ", ".join(f"{r['lr']:g} → " + ("сбой" if r["failed"] else f"{r['val_risk']:.5f}")
                                             for r in res) + ")")


def seeds(a):
    """Сиды 43 и 44 с выбранной скоростью."""
    steps = fixed_steps()
    choice = load_choice()
    for fam in a.families:
        for rule in rules_of(fam, a.rules):
            log = log_to(LOGS / f"{fam}-{rule}.log")
            key = f"{fam}/{rule}"
            if key not in choice or choice[key]["lr"] is None:
                raise SystemExit(f"{key}: скорость не выбрана — сначала часть grid")
            for seed in SEEDS[1:]:
                run(fam, rule, choice[key]["lr"], seed, steps, log)
            log(f"{key}: сиды готовы")


def side(a):
    """Побочная проверка шлюза (только перезапуск, после своего правила и РМНК и только если К1 выполнен в её семействе):
    дельта без маски, β = σ(wᵀh + b + c·флаг), c — старт −8, шлюз без затухания весов; семейство SIDE_FAM («по осям» —
    решение автора 2026-12-13, до него — «общая составляющая 0,6»), сиды 42–44; скорость и число шагов — как у дельты
    этого семейства в перезапуске."""
    if not V2 or QKX:
        raise SystemExit("побочная проверка — только в перезапуске (--v2, без --qkx)")
    steps, choice, _, R = load_runs()
    fails = k1_failures(R, rka_reference())
    if fails is None or SIDE_FAM in fails:
        raise SystemExit("К1 перезапуска в семействе побочной проверки не выполнен или не посчитан — проверка не считается")
    rest = [fam for fam in FAMS if fam not in fails and not all((fam, r) in R for r in (OWN[fam], "rls"))]
    if rest:
        raise SystemExit("сначала своё правило и РМНК: не досчитаны в " + ", ".join(rest))
    c = choice.get(f"{SIDE_FAM}/delta")
    log = log_to(LOGS / "side.log")
    for seed in SEEDS:
        run(SIDE_FAM, "delta", c["lr"], seed, steps, log, side=True)
    log("побочная проверка: прогоны готовы")


@torch.no_grad()
def qkx_section(R: dict, steps: int) -> list[str]:
    """Починка, справочно: cos между ключом и запросом одного x у обученных слоёв (256 тестовых последовательностей
    блока 2; у перезапуска на этом семействе — −0,74) и падение валидационного риска за последние 20% шагов."""
    out = ["## Справочно (вне критерия): ключ и запрос одного x, сходимость", "",
           "cos(k(x), q(x)) = cos(W_k x, W_q x), среднее по парам 256 тестовых последовательностей (в перезапуске на этом "
           "семействе у дельты −0,74, в удачных семействах ±1,000). Падение — (R₈₀% − R₁₀₀%) / R₈₀% по валидационному "
           "риску; в пилоте перезапуска порог удвоения шагов — 2%.", "",
           "| правило | сид | cos(k, q) | \\|cos(k, q)\\| | падение за последние 20% шагов |", "|---|---|---|---|---|"]
    for (fam, rule), rr in R.items():
        X = data(fam)[1]["X"][:256]
        for r in rr:
            sd = torch.load(WEIGHTS / f"{r['name']}.pt")
            q = torch.nn.functional.normalize(X @ sd["mix.0.q_proj.weight"].T, dim=-1)
            k = torch.nn.functional.normalize(X @ sd["mix.0.k_proj.weight"].T, dim=-1)
            c = (q * k).sum(-1)
            cv = r["val_curve"]
            r80, r100 = cv[str(int(0.8 * steps))], cv[str(steps)]
            out.append(f"| {RULE_RU[rule]} | {r['seed']} | {c.mean().item():+.3f} | {c.abs().mean().item():.3f} | "
                       f"{100 * (r80 - r100) / r80:.2f}% |")
    return out + [""]


def v2_family_ok() -> dict:
    """Итоги (а) и (б) перезапуска по семействам (results/icl_trained_v2/criterion.csv, строки «итог»), кроме семейств
    починки."""
    out = {}
    for r in csv.DictReader((ROOT / "results/icl_trained_v2/criterion.csv").open()):
        if r["seed"] == "итог" and r["family"] not in QKX_FAMS:
            out[r["family"]] = r["ratio"] == "(а) да" and r["share_lo"] == "(б) да"
    return out


def k1check(a):
    """К1 до счёта своих правил: обученная дельта на каждом сиде не хуже 1,2 опорного риска (в перезапуске — по метрике
    РК-Б). Код выхода 1, если К1 не выполнен или прогоны дельты не закончены в каком-либо семействе из --families."""
    _, _, _, R = load_runs()
    ref = k1_reference(rka_reference())
    bad = []
    for fam in a.families:
        if (fam, "delta") not in R:
            raise SystemExit(f"{fam}: прогоны дельты не закончены")
        md = [per_seq(x)[:, -1].mean() for x in R[(fam, "delta")]]
        lim = K1_FACTOR * ref[fam][0]
        ok = all(m <= lim for m in md)
        print(f"К1, {icl.FAMILY_RU[fam]}: " + ", ".join(f"{m:.5f}" for m in md) + f" при пределе {lim:.5f} — "
              + ("выполнен" if ok else "НЕ выполнен"))
        if not ok:
            bad.append(fam)
    if bad:
        raise SystemExit("К1 не выполнен (" + ", ".join(bad) + "): своё правило и РМНК не считаются")


# ---------------------------------------------------------------------------------------------------------------------
# Сводка
# ---------------------------------------------------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rka_reference() -> dict:
    """Из РК-А (results/icl_regression/rules_cells.csv, n/d = 10, σ² = 0,01): риск лучшей дельты, риск РМНК, своё правило
    в клетке «полное» (λ' = λ/β, μ, риск, доля пути к РМНК)."""
    out = {}
    for r in csv.DictReader((ROOT / "results/icl_regression/rules_cells.csv").open()):
        if r["family"] not in FAMS or r["load"] != "10" or r["sigma2"] != "0.01":
            continue
        o = out.setdefault(r["family"], {})
        if r["rule"] in ("delta", "rls"):
            o[r["rule"]] = float(r["risk"])
            if r["rule"] == "delta":
                o["delta_beta"] = float(r["beta"])
        elif r["rule"] == OWN[r["family"]] and r["cell"] == "full":
            o["own"] = dict(lam=float(r["lam"]), mu=float(r["mu"]), risk=float(r["risk"]), share=float(r["f_rls"]))
    return out


def k1_reference(rka: dict) -> dict:
    """Опорный риск К1 по семействам → (риск, подпись). Первый запуск — лучшая дельта РК-А (rules_cells.csv). Перезапуск —
    дельта без обучения в конфигурации РК-А по метрике РК-Б (results/icl_trained/untrained_reference.csv, только чтение)."""
    if not V2:
        return {fam: (rka[fam]["delta"], "лучшая дельта РК-А") for fam in FAMS}
    out = {}
    for r in csv.DictReader(K1_REF_FILE.open()):
        if "(лучшая в РК-А)" in r["config"]:
            beta = r["config"].split(" (")[0].split(", ")[-1]                       # «β = 0.7»
            out[r["family"]] = (float(r["risk_nd10"]), f"дельта без обучения при {beta} (конфигурация РК-А), метрика РК-Б")
    return out


def k1_failures(R: dict, rka: dict):
    """Семейства, где К1 не выполнен (на каком-либо сиде); None — если дельта посчитана не во всех семействах."""
    ref = k1_reference(rka)
    if not all((fam, "delta") in R for fam in FAMS):
        return None
    return [fam for fam in FAMS
            if any(per_seq(x)[:, -1].mean() > K1_FACTOR * ref[fam][0] for x in R[(fam, "delta")])]


def untrained_reference(rka: dict) -> list[dict]:
    """Справочно, вне протокола: конфигурации РК-А без обучения, посчитанные по риску РК-Б на тех же 2048 тестовых
    последовательностях. Ключи k = x, значения y, пишутся только примеры; вопрос i читается из состояния после i − 1
    примеров (S_{i−1}ᵀx_i). Дельта — при β из РК-А и при β 0,5–1; своё правило — при λ', μ из РК-А; РМНК — λ' = 0,01.
    Правила — `icl_write` при β = 1 (тогда λ = λ'). Кэш — untrained_reference.csv; в перезапуске — таблица первого
    запуска (только чтение)."""
    from exactcache.icl_train import icl_write
    from exactcache.precond import AsymDeltaFn
    if V2:
        return list(csv.DictReader(K1_REF_FILE.open()))
    f = RES / "untrained_reference.csv"
    if f.exists():
        return list(csv.DictReader(f.open()))
    rows = []
    for fam in FAMS:
        test = data(fam)[1]
        own = rka[fam]["own"]
        cfgs = ([("delta", f"дельта, β = {b:g}" + (" (лучшая в РК-А)" if b == rka[fam]["delta_beta"] else ""), b, None, None)
                 for b in sorted({0.5, 0.7, 0.8, 0.9, 1.0, rka[fam]["delta_beta"]})]
                + [(OWN[fam], f"{RULE_RU[OWN[fam]]}, λ' = {own['lam']:g}, μ = {own['mu']:g} (РК-А)", 1.0, own["lam"], own["mu"]),
                   ("rls", "точный РМНК, λ' = 0,01 (РК-А)", 1.0, 0.01, None)])
        for rule, label, beta, lam, mu in cfgs:
            risk = []
            for s in range(0, test["X"].shape[0], 256):
                X, XA, Y = (test[key][s:s + 256] for key in ("X", "XA", "Y"))
                n = X.shape[0]
                k = X[:, :, None].contiguous()
                b = torch.full((n, PAIRS, 1), beta, device=X.device)
                if rule == "delta":
                    u, step = k, b
                else:
                    u, step = icl_write(k, b, rule, torch.tensor([lam], device=X.device),
                                        None if mu is None else torch.tensor([mu], device=X.device))
                q = torch.cat([X[:, 1:], torch.zeros_like(X[:, :1])], 1)[:, :, None].contiguous()     # после примера t — вопрос t + 1
                o = AsymDeltaFn.apply(q, k, u.contiguous(), Y[:, :, None].contiguous(), step.contiguous(), 1.0)[:, :, 0]
                pred = torch.cat([torch.zeros_like(o[:, :1]), o[:, :-1]], 1).double()
                err = (pred - XA.double()).square().sum(-1).view(n, -1, WIN).sum(-1)
                den = XA.double().square().sum(-1).view(n, -1, WIN).sum(-1)
                risk.append((err / den).cpu())
            r = torch.cat(risk)
            rows.append(dict(family=fam, config=label, risk_nd2=round(r[:, 1].mean().item(), 6),
                             risk_nd4=round(r[:, 3].mean().item(), 6), risk_nd10=round(r[:, 9].mean().item(), 6)))
    write_csv(f, rows)
    return rows


@torch.no_grad()
def probe_delta(R: dict) -> list[dict]:
    """Справочно, вне протокола: что выучила дельта (выбранная скорость, все сиды; 256 тестовых последовательностей, блок 2).
    β вопросов и примеров; средние |cos| между ключом вопроса k_q, ключом примера k_e и запросом вопроса q_q одной пары;
    средний |cos| между ключами разных вопросов последовательности; ‖v_q‖ / ‖v_e‖. Кэш — probe_delta.csv."""
    import torch.nn.functional as F
    f = RES / "probe_delta.csv"
    if f.exists():
        return list(csv.DictReader(f.open()))
    rows = []
    for fam in FAMS:
        if (fam, "delta") not in R:
            continue
        test = data(fam)[1]
        tok = tokens(test["X"][:256], test["Y"][:256])
        for r in R[(fam, "delta")]:
            m = ICLNet("delta").cuda()
            m.load_state_dict(torch.load(WEIGHTS / f"{r['name']}.pt"))
            m.eval()
            mx, h = m.mix[0], m.n1[0](m.emb(tok))
            q, k = F.normalize(mx.q_proj(h), dim=-1), F.normalize(mx.k_proj(h), dim=-1)
            v, beta = mx.v_proj(h), torch.sigmoid(mx.b_proj(h))[..., 0]
            kq, ke, qq = k[:, 0::2], k[:, 1::2], q[:, 0::2]
            cos = lambda x, y: round((x * y).sum(-1).abs().mean().item(), 3)
            rows.append(dict(family=fam, seed=r["seed"], test_risk=round(r["test_risk"], 5),
                             beta_q=round(beta[:, 0::2].mean().item(), 4), beta_e=round(beta[:, 1::2].mean().item(), 4),
                             cos_kq_ke=cos(kq, ke), cos_qq_ke=cos(qq, ke), cos_qq_kq=cos(qq, kq),
                             cos_kq_kq=round((kq @ kq.transpose(1, 2)).abs().mean().item(), 3),
                             vq_over_ve=round((v[:, 0::2].norm(dim=-1).mean() / v[:, 1::2].norm(dim=-1).mean()).item(), 3)))
    write_csv(f, rows)
    return rows


def load_runs():
    """Прогоны основной части: R[(семейство, правило)] = три прогона с выбранной скоростью (сиды 42–44); сетка — все
    прогоны при сиде 42."""
    steps = fixed_steps()
    choice = load_choice()
    allruns = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))]
    allruns = [r for r in allruns if not r.get("side")]                    # побочная проверка — отдельно (`load_side`)
    R = {}
    for fam in FAMS:
        for rule in ("delta", OWN[fam], "rls"):
            c = choice.get(f"{fam}/{rule}")
            if not c or c["lr"] is None:
                continue
            rr = [RUNS / f"{run_name(fam, rule, c['lr'], s, steps)}.json" for s in SEEDS]
            if all(p.exists() for p in rr):
                R[(fam, rule)] = [json.loads(p.read_text()) for p in rr]
    return steps, choice, allruns, R


def load_side() -> list[dict]:
    """Прогоны побочной проверки (перезапуск), по сидам."""
    return sorted((json.loads(p.read_text()) for p in RUNS.glob("side-*.json")), key=lambda r: r["seed"])


def per_seq(r: dict) -> np.ndarray:
    return np.load(RAW / f"{r['name']}.npz")["test_risk"]                  # [2048, 10]


def side_section(R: dict, k1ref: dict, W: np.ndarray) -> list[str]:
    """Перезапуск, побочная проверка шлюза: риск против дельты с маской на тех же сидах (парный бутстреп) и предела К1,
    выученное c, β на вопросах и примерах (тест — в конце, валидация — по ходу обучения). Пишет side.csv, side_beta.csv."""
    sd = load_side()
    if not sd:
        return []
    fam = SIDE_FAM
    lim = K1_FACTOR * k1ref[fam][0]
    masked = {r["seed"]: r for r in R.get((fam, "delta"), [])}
    out = ["## Побочная проверка обучаемого шлюза (вне критерия, на вердикт не влияет)", "",
           f"Дельта, {icl.FAMILY_RU[fam]}, без маски: β = σ(wᵀh + b + c·флаг), c обучается, старт −8; шлюз (b_proj и c) без "
           f"затухания весов; скорость {sd[0]['lr']:g} и {sd[0]['steps']} шагов — как у дельты с маской. Предел К1 — "
           f"{lim:.5f}. Отношение рисков — к дельте с маской того же сида, 95% ДИ — парный бутстреп.", "",
           "| сид | риск n/d = 10 | дельта с маской | шлюз / маска [95% ДИ] | в пределе К1 | c в конце | β̄ вопросов (тест) | "
           "β̄ примеров (тест) |", "|---|---|---|---|---|---|---|---|"]
    rows, beta_rows, ok = [], [], []
    for r in sd:
        if r["failed"]:
            out.append(f"| {r['seed']} | сбой: {r['failed'][:80]} | | | | | | |")
            continue
        ok.append(r)
        rs = per_seq(r)[:, -1]
        m = masked.get(r["seed"])
        rm = per_seq(m)[:, -1] if m is not None else None
        lo, hi = icl.ci((W @ rs) / (W @ rm)) if rm is not None else (float("nan"), float("nan"))
        ratio = rs.mean() / rm.mean() if rm is not None else float("nan")
        out.append(f"| {r['seed']} | {rs.mean():.5f} | " + ("—" if rm is None else f"{rm.mean():.5f}")
                   + f" | {ratio:.3f} [{lo:.3f}; {hi:.3f}] | {'да' if rs.mean() <= lim else 'нет'} | {r['flag_c']:.2f} | "
                   f"{r['beta_q']:.2e} | {r['beta_e']:.3f} |")
        rows.append(dict(family=fam, seed=r["seed"], lr=r["lr"], steps=r["steps"], risk=round(float(rs.mean()), 6),
                         masked_delta_risk=None if rm is None else round(float(rm.mean()), 6), ratio=round(float(ratio), 4),
                         ratio_lo=round(lo, 4), ratio_hi=round(hi, 4), k1_limit=round(lim, 6),
                         within_k1="да" if rs.mean() <= lim else "нет", flag_c=round(r["flag_c"], 4),
                         beta_q_test=r["beta_q"], beta_e_test=r["beta_e"]))
        for s, v in sorted(r["val_track"].items(), key=lambda x: int(x[0])):
            beta_rows.append(dict(seed=r["seed"], step=int(s), beta_q=v["beta_q"], beta_e=v["beta_e"], step_e=v["step_e"]))
    if rows:
        write_csv(RES / "side.csv", rows)
    if beta_rows:
        write_csv(RES / "side_beta.csv", beta_rows)
    if ok:
        marks = sorted({int(s) for r in ok for s in r["val_track"]})
        out += ["", "β по ходу обучения — средние по 512 валидационным последовательностям (шаг 0 — до обучения):", "",
                "| шаг | " + " | ".join(f"β̄ вопросов, сид {r['seed']}" for r in ok) + " | "
                + " | ".join(f"β̄ примеров, сид {r['seed']}" for r in ok) + " |", "|---|" + "---|" * (2 * len(ok))]
        for s in marks:
            out.append(f"| {s} | " + " | ".join(f"{r['val_track'][str(s)]['beta_q']:.2e}" for r in ok) + " | "
                       + " | ".join(f"{r['val_track'][str(s)]['beta_e']:.3f}" for r in ok) + " |")
    return out + [""]


def report(a):
    steps, choice, allruns, R = load_runs()
    rka = rka_reference()
    k1ref = k1_reference(rka)
    W = icl.boot_weights(len(TEST_BLOCKS) * icl.GEN_BLOCK)                 # 1000 × 2048, сид 42, общий для всех сравнений
    lines = [f"# Этап РК-Б: обученный однослойный слой — сводка", "",
             f"Критерий записан до запуска. Шагов обучения: {steps}; батч 64; тест — 2048 "
             f"последовательностей (блоки 2–9 РК-А), валидация — 512 (блоки 0–1). Риск — по последним 32 вопросам "
             f"(пары 289–320) против целей без шума; доля пути = ln(Rδ/Rправила) / ln(Rδ/RРМНК). ДИ — бутстреп по "
             f"последовательностям, 1000 повторов, парный.", ""]
    if V2:
        lines = ["# Этап РК-Б, перезапуск: вопросы только читают — сводка", "",
                 "Перезапуск с побочной проверкой обучаемого шлюза (решение "
                 "автора 2026-12-12) и продолжение счёта (решение автора 2026-12-13). На вопросах β = 0 у "
                 "всех правил (вопросы не пишутся и не входят в суммы структур и РМНК, группы ранга 4 открывают только "
                 "примеры), флаг остаётся во входе. К1 — риск обученной "
                 "дельты не больше 1,2 риска дельты без обучения в конфигурации РК-А по метрике РК-Б "
                 "(`results/icl_trained/untrained_reference.csv`), на каждом сиде. Остальное — как в первом запуске "
                 f"(`results/icl_trained/`). Шагов обучения: {steps}; батч 64; тест — 2048 последовательностей (блоки 2–9 "
                 "РК-А), валидация — 512 (блоки 0–1). Риск — по последним 32 вопросам (пары 289–320) против целей без "
                 "шума; доля пути = ln(Rδ/Rправила) / ln(Rδ/RРМНК). ДИ — бутстреп по последовательностям, 1000 повторов, "
                 "парный.", ""]
    if QKX:
        lines = ["# Этап РК-Б: починка общей составляющей (ключ и запрос только из x) — сводка", "",
                 "Починка общей составляющей (решение автора 2026-12-13). "
                 "Только семейство «общая составляющая 0,6». Ключ и запрос — k = normalize(W_k x), q = normalize(W_q x), "
                 "W_k, W_q — 32 × 32 без сдвига; значения и шлюз β — из всего токена; вопросы только читают. Остальное — "
                 "как в перезапуске (`results/icl_trained_v2/`): К1 — 1,2 × риск дельты без обучения в конфигурации РК-А "
                 f"по метрике РК-Б, на каждом сиде; шагов обучения {steps} (пилот перезапуска); батч 64; тест — 2048 "
                 "последовательностей (блоки 2–9 РК-А), валидация — 512 (блоки 0–1). Риск — по последним 32 вопросам "
                 "(пары 289–320) против целей без шума; доля пути = ln(Rδ/Rправила) / ln(Rδ/RРМНК). ДИ — бутстреп по "
                 "последовательностям, 1000 повторов, парный.", ""]
    fams = QKX_FAMS if QKX else FAMS
    crit_rows, ctrl_rows, fam_ok, k1_fail = [], [], {}, []
    for fam in fams:
        own = OWN[fam]
        lines += [f"## {icl.FAMILY_RU[fam]}: правило «{RULE_RU[own]}»", ""]
        if (fam, "delta") not in R:
            lines += ["Прогоны дельты не закончены.", ""]
            continue
        rd = [per_seq(x)[:, -1] for x in R[(fam, "delta")]]
        md = [x.mean() for x in rd]
        # К1: обученная дельта на каждом сиде не хуже 1,2 опорного риска (первый запуск — лучшая дельта РК-А;
        # перезапуск — дельта без обучения в конфигурации РК-А по метрике РК-Б)
        ref, ref_label = k1ref[fam]
        k1_lim = K1_FACTOR * ref
        k1 = [m <= k1_lim for m in md]
        if not all(k1):
            k1_fail.append(fam)
        ctrl = dict(family=fam, delta_lr=R[(fam, "delta")][0]["lr"], **({"k1_ref": round(ref, 6)} if V2 else {}),
                    k1_limit=round(k1_lim, 6),
                    **{f"delta_s{s}": round(m, 6) for s, m in zip(SEEDS, md)},
                    **{f"delta_to_{'ref' if V2 else 'rka'}_s{s}": round(m / ref, 3) for s, m in zip(SEEDS, md)},
                    k1="да" if all(k1) else "нет")
        k1_line = (f"- К1: обученная дельта (скорость {R[(fam, 'delta')][0]['lr']:g}) {', '.join(f'{m:.5f}' for m in md)} "
                   f"при пределе {k1_lim:.5f} (1,2 × " + (f"{ref:.5f} — {ref_label}" if V2 else f"{ref:.5f} из РК-А")
                   + f"; отношение {', '.join(f'{m / ref:.2f}' for m in md)}): **{'да' if all(k1) else 'нет'}**;")
        if (fam, "rls") in R:
            rr = [per_seq(x)[:, -1] for x in R[(fam, "rls")]]
            mr = [x.mean() for x in rr]
            # К2: обученный РМНК в 1,5 раза лучше обученной дельты (медиана по сидам)
            room = [d / r for d, r in zip(md, mr)]
            k2 = st.median(room) >= K2_ROOM
            ctrl.update(**{f"room_s{s}": round(x, 3) for s, x in zip(SEEDS, room)}, room_median=round(st.median(room), 3),
                        k2="да" if k2 else "нет")
        ctrl_rows.append(ctrl)
        if not all((fam, r) in R for r in (own, "rls")):
            if QKX:                                 # починка: при невыполненном К1 семейство остаётся невыполненным
                note = ("не считались: К1 не выполнен и после починки, семейство остаётся невыполненным ((а) и (б) — нет)."
                        if fam in k1_fail else "не закончены.")
                if fam in k1_fail:
                    crit_rows.append(dict(family=fam, rule=own, seed="итог",
                                          ratio="(а) не считалось (К1 не выполнен после починки) — нет", ratio_lo="",
                                          ratio_hi="", share="—", share_lo="(б) нет", share_hi=""))
            elif V2:                                # решение автора 2026-12-13: остальные семейства досчитываются
                note = ("не считались: К1 не выполнен; по решению автора 2026-12-13 семейство засчитывается как "
                        "невыполненное ((а) и (б) — нет)." if fam in k1_fail else "не закончены.")
                if fam in k1_fail:
                    crit_rows.append(dict(family=fam, rule=own, seed="итог", ratio="(а) не считалось (К1 не выполнен) — нет",
                                          ratio_lo="", ratio_hi="", share="—", share_lo="(б) нет", share_hi=""))
            else:
                note = "не считались: счёт остановлен после невыполненного К1." if k1_fail else "не закончены."
            lines += [k1_line, "- прогоны своего правила и РМНК " + note, ""]
            continue
        ro = [per_seq(x)[:, -1] for x in R[(fam, own)]]
        mo = [x.mean() for x in ro]
        # (а): верхняя граница ДИ отношения рисков своё/дельта ниже 1 на каждом сиде
        ratio, ratio_ci, share, share_ci = [], [], [], []
        for d, o, r in zip(rd, ro, rr):
            bd, bo, br = W @ d, W @ o, W @ r
            ratio.append(o.mean() / d.mean())
            ratio_ci.append(icl.ci(bo / bd))
            share.append(float(icl.share(d.mean(), o.mean(), r.mean())))
            share_ci.append(icl.ci(np.log(bd / bo) / np.log(bd / br)))
        ok_a = all(hi < 1 for _, hi in ratio_ci)
        med_share = st.median(share)
        ok_b = k2 and med_share >= NEED_SHARE[fam]
        fam_ok[fam] = ok_a and ok_b
        for s, x, (lo, hi), sh, (slo, shi) in zip(SEEDS, ratio, ratio_ci, share, share_ci):
            crit_rows.append(dict(family=fam, rule=own, seed=s, ratio=round(x, 4), ratio_lo=round(lo, 4), ratio_hi=round(hi, 4),
                                  share=round(sh, 4), share_lo=round(slo, 4), share_hi=round(shi, 4)))
        crit_rows.append(dict(family=fam, rule=own, seed="итог", ratio="(а) " + ("да" if ok_a else "нет"), ratio_lo="",
                              ratio_hi="", share=f"медиана {med_share:.4f} (нужно ≥ {NEED_SHARE[fam]})",
                              share_lo="(б) " + ("да" if ok_b else "нет"), share_hi=""))
        lines += ["| сид | риск дельты | риск правила | риск РМНК | правило/дельта [95% ДИ] | доля пути [95% ДИ] |",
                  "|---|---|---|---|---|---|"]
        for s, a_, b_, c_, x, (lo, hi), sh, (slo, shi) in zip(SEEDS, md, mo, mr, ratio, ratio_ci, share, share_ci):
            lines.append(f"| {s} | {a_:.5f} | {b_:.5f} | {c_:.5f} | {x:.3f} [{lo:.3f}; {hi:.3f}] | {sh:.3f} [{slo:.3f}; {shi:.3f}] |")
        lines += ["", f"- (а) лучше дельты на каждом сиде (верхняя граница ДИ < 1): **{'да' if ok_a else 'нет'}**;",
                  f"- (б) медиана доли пути {med_share:.3f}, нужно ≥ {NEED_SHARE[fam]} (половина {rka[fam]['own']['share']:.2f} "
                  f"из РК-А): **{'да' if ok_b else 'нет'}**" + ("" if k2 else " — К2 не выполнен, семейство в (б) не участвует") + ";",
                  k1_line,
                  f"- К2: РМНК лучше дельты в {', '.join(f'{x:.2f}' for x in room)} раза, медиана {st.median(room):.2f} "
                  f"(нужно ≥ 1,5): **{'да' if k2 else 'нет'}**.", ""]
    n_ok = sum(fam_ok.values())
    k1_names = ", ".join(icl.FAMILY_RU[f] for f in k1_fail)
    rest_done = all(fam in fam_ok for fam in FAMS if fam not in k1_fail)
    if QKX:                                     # починка: итог семейства + итог этапа вместе с перезапуском
        fam = QKX_FAMS[0]
        ok_fix = False if fam in k1_fail else fam_ok.get(fam)
        if ok_fix is None:
            verdict = "**Починка общей составляющей: счёт не закончен.**"
        else:
            allok = {**v2_family_ok(), fam: ok_fix}
            n_all = sum(allok.values())
            verdict = (("**Починка: К1 не выполнен и после неё**, Д15 и РМНК не считались; семейство остаётся невыполненным."
                        if fam in k1_fail else
                        f"**Починка: в семействе «{icl.FAMILY_RU[fam]}» (а) и (б) {'выполнены' if ok_fix else 'не выполнены'}.**")
                       + f" Итог этапа с починкой: (а) и (б) выполнены в {n_all} семействах из {len(FAMS)} — критерий "
                       f"{'выполнен' if n_all >= 2 else 'не выполнен'} (нужно хотя бы 2 из 3; по осям и 4 направления — "
                       "из перезапуска, `results/icl_trained_v2/criterion.csv`).")
    elif V2 and k1_fail and rest_done:          # решение автора 2026-12-13: семейство без К1 — невыполненное
        verdict = (f"**Итог этапа: (а) и (б) выполнены в {n_ok} семействах из {len(FAMS)} — критерий "
                   f"{'выполнен' if n_ok >= 2 else 'не выполнен'}** (нужно хотя бы 2 из 3). К1 не выполнен ({k1_names}): по "
                   "решению автора 2026-12-13 это семейство засчитано как невыполненное, своё правило и РМНК в нём "
                   "не считались.")
    elif V2 and k1_fail:
        verdict = (f"**К1 не выполнен ({k1_names}).** По решению автора 2026-12-13 своё правило и РМНК считаются в "
                   "остальных семействах; счёт не закончен.")
    elif k1_fail:
        verdict = ("**Контроль К1 не выполнен (" + k1_names + "): обученная дельта хуже 1,2 риска лучшей дельты РК-А. По "
                   "правилу этапа счёт остановлен после прогонов дельты; критерий (а)/(б) не оценивается, результаты не "
                   "толкуем до разбора.**")
    else:
        verdict = (f"**Итог этапа: (а) и (б) выполнены в {n_ok} семействах из {len(fam_ok)} "
                   f"— критерий {'выполнен' if n_ok >= 2 else 'не выполнен'}** (нужно хотя бы 2 из 3)."
                   + ("" if len(fam_ok) == len(FAMS) else " Посчитаны не все семейства."))
    if QKX:
        order = ("Порядок счёта: сетка скоростей и сиды дельты, затем К1 (часть k1check); при выполненном К1 — Д15 и РМНК "
                 "(сетка, сиды)." + (" К1 не выполнен: Д15 и РМНК не считались." if k1_fail else ""))
    elif V2:
        order = ("Порядок счёта: пилот, затем сетка скоростей и сиды дельты во всех трёх семействах (К1), затем своё правило "
                 "и РМНК, затем побочная проверка шлюза." + (f" К1 не выполнен ({k1_names}); счёт остановился, и по решению "
                                                              "автора 2026-12-13 своё правило и РМНК считались только в "
                                                              "семействах, где К1 выполнен, а побочная проверка — по осям."
                                                              if k1_fail else ""))
    else:
        order = ("Порядок счёта: пилот, затем сетка скоростей и сиды дельты во всех трёх семействах (К1 известен до счёта "
                 "остальных правил)." + (" К1 не выполнен уже на сиде 42 «по осям»; прогоны дельты остальных семейств и "
                                         "сидов досчитаны, чтобы К1 был известен во всех семействах; свои правила и РМНК не "
                                         "запускались." if k1_fail else ""))
    lines[4:4] = [verdict, "", order, ""]
    if crit_rows:
        write_csv(RES / "criterion.csv", crit_rows)
    if ctrl_rows:
        write_csv(RES / "controls.csv", ctrl_rows)
    ref = untrained_reference(rka)
    lines += [("## Конфигурации РК-А без обучения по риску РК-Б (по ним — пределы К1)" if V2 else
               "## Справочно (вне протокола): конфигурации РК-А без обучения по риску РК-Б"), "",
              "Те же 2048 тестовых последовательностей; ключи k = x, значения y, пишутся только примеры; вопрос i — из "
              "состояния после i − 1 примеров. Отличие от риска РК-А (состояние после всех 320 пар, риск по R) — только в "
              "определении риска." + (" Таблица первого запуска (`results/icl_trained/untrained_reference.csv`); предел "
                                      "К1 — 1,2 × риск дельты, помеченной «лучшая в РК-А»." if V2 else ""),
              "", "| семейство | конфигурация | n/d = 2 | n/d = 4 | n/d = 10 |", "|---|---|---|---|---|"]
    for r in ref:
        if r["family"] not in fams:
            continue
        lines.append(f"| {icl.FAMILY_RU[r['family']]} | {r['config']} | {float(r['risk_nd2']):.4f} | {float(r['risk_nd4']):.4f} | "
                     f"{float(r['risk_nd10']):.5f} |")
    lines.append("")
    if QKX:
        lines += qkx_section(R, steps)
    elif V2:
        lines += side_section(R, k1ref, W)
    pr = [] if V2 else probe_delta(R)
    if pr:
        lines += ["## Справочно (вне протокола): что выучила дельта", "",
                  "256 тестовых последовательностей; k_q, k_e — ключи вопроса и примера одной пары, q_q — запрос вопроса; "
                  "«\\|cos\\| ключей вопросов» — средний модуль косинуса между ключами разных вопросов одной последовательности.", "",
                  "| семейство | сид | риск n/d = 10 | β̄ вопросов | β̄ примеров | \\|cos(k_q, k_e)\\| | \\|cos(q_q, k_e)\\| | "
                  "\\|cos(q_q, k_q)\\| | \\|cos\\| ключей вопросов | ‖v_q‖ / ‖v_e‖ |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in pr:
            lines.append(f"| {icl.FAMILY_RU[r['family']]} | {r['seed']} | {float(r['test_risk']):.5f} | {float(r['beta_q']):.4f} | "
                         f"{float(r['beta_e']):.3f} | {float(r['cos_kq_ke']):.3f} | {float(r['cos_qq_ke']):.3f} | "
                         f"{float(r['cos_qq_kq']):.3f} | {float(r['cos_kq_kq']):.3f} | {float(r['vq_over_ve']):.3f} |")
        lines.append("")
    # выученные λ, μ, β
    lines += ["## Выученные λ, μ и β против подобранных в РК-А", "",
              "λ' = λ / β̄ примеров (в единицах РК-А: P = β(λ'I + Σkkᵀ)). В РК-А: по осям диагональ λ' = 0,1, μ = 4; общая "
              "составляющая Д15 λ' = 0,1, μ = 4; 4 направления ранг 4 по группам λ' = 1, μ = 16; РМНК λ' = 0,01; лучшая "
              "дельта β = 0,7 / 0,7 / 1,0.", "",
              "| семейство | правило | сид | λ | μ | β̄ вопросов | β̄ примеров | λ' = λ/β̄ | шаг на примерах |",
              "|---|---|---|---|---|---|---|---|---|"]
    learned = []
    for (fam, rule), rr in R.items():
        for r in rr:
            lp = None if r["lam"] is None else r["lam"] / r["beta_e"]
            learned.append(dict(family=fam, rule=rule, seed=r["seed"], lr=r["lr"], lam=r["lam"], mu=r["mu"],
                                beta_q=r["beta_q"], beta_e=r["beta_e"], lam_over_beta=lp, step_e=r["step_e"]))
            lines.append(f"| {icl.FAMILY_RU[fam]} | {RULE_RU[rule]} | {r['seed']} | "
                         + ("—" if r["lam"] is None else f"{r['lam']:.4g}") + " | "
                         + ("—" if r["mu"] is None else f"{r['mu']:.3g}") + f" | {r['beta_q']:.4f} | {r['beta_e']:.3f} | "
                         + ("—" if lp is None else f"{lp:.4g}") + f" | {r['step_e']:.3f} |")
    if learned:
        write_csv(RES / "learned.csv", learned)
    # риск при n/d = 2, 4, 10 и кривая по окнам
    lines += ["", "## Риск при n/d = 2, 4, 10 (среднее по сидам) и кривая по позиции", "",
              "| семейство | правило | n/d = 2 | n/d = 4 | n/d = 10 |", "|---|---|---|---|---|"]
    curves = []
    for (fam, rule), rr in R.items():
        lines.append(f"| {icl.FAMILY_RU[fam]} | {RULE_RU[rule]} | {np.mean([r['test_risk_nd2'] for r in rr]):.4f} | "
                     f"{np.mean([r['test_risk_nd4'] for r in rr]):.4f} | {np.mean([r['test_risk'] for r in rr]):.5f} |")
        for r in rr:
            curves.append(dict(family=fam, rule=rule, seed=r["seed"],
                               **{f"pairs_{WIN * w + 1}_{WIN * (w + 1)}": round(x, 6) for w, x in enumerate(r["test_windows"])}))
    if curves:
        write_csv(RES / "curves.csv", curves)
        lines += ["", "Кривая риска по окнам из 32 вопросов — `curves.csv` (столбец — пары окна; окно 289–320 — n/d = 10).", ""]
    # сетка скоростей
    grid_rows = []
    for r in allruns:
        if r["seed"] == 42 and r["steps"] == steps:
            grid_rows.append(dict(family=r["family"], rule=r["rule"], lr=r["lr"], val_risk=r["val_risk"],
                                  test_risk=r["test_risk"], chosen="да" if choice.get(f"{r['family']}/{r['rule']}", {}).get("lr") == r["lr"] else "",
                                  failed=r["failed"]))
    if grid_rows:
        grid_rows.sort(key=lambda x: (FAMS.index(x["family"]), x["rule"], x["lr"]))
        write_csv(RES / "grid.csv", grid_rows)
        lines += ["## Сетка скоростей обучения (сид 42, риск n/d = 10 на валидации)", "",
                  "| семейство | правило | 10⁻³ | 3·10⁻³ | 10⁻² | 2·10⁻² | выбрана |", "|---|---|---|---|---|---|---|"]
        for fam in FAMS:
            for rule in ("delta", OWN[fam], "rls"):
                c = choice.get(f"{fam}/{rule}")
                if not c:
                    continue
                cells = [("—" if f"{lr:g}" not in c["val"] else ("сбой" if c["val"][f"{lr:g}"] is None else f"{c['val'][f'{lr:g}']:.5f}"))
                         for lr in LRS + (LR_EXTRA,)]
                lines.append(f"| {icl.FAMILY_RU[fam]} | {RULE_RU[rule]} | " + " | ".join(cells) + f" | {c['lr']:g} |")
        low = [f"{icl.FAMILY_RU[k.split('/')[0]]}, {RULE_RU[k.split('/')[1]]}" for k, c in choice.items()
               if c.get("lr") == LRS[0]]
        if V2 and low:
            lines += ["", "Лучшая скорость на нижнем краю сетки (10⁻³): " + "; ".join(low) + ". Протокол добавляет скорость "
                      "только у верхнего края; вниз сетка не расширялась."]
        lines.append("")
    # К3 и пилот
    k3 = list(csv.DictReader((RES / "k3.csv").open())) if (RES / "k3.csv").exists() else []
    if k3:
        lines += ["## К3: ядро и правила против пошаговой рекурсии fp64", "",
                  "Путь обучения (fp32: правило `icl_write` → ядро `AsymDeltaFn`) против явного правила и рекурсии "
                  "состояния в fp64, 640 токенов, 2 последовательности; относительная ошибка нормы (выход ≤ 5·10⁻³, "
                  "градиенты ≤ 10⁻²)." + (" С маской перезапуска: на вопросах β = 0." if V2 else ""), "",
                  "| правило | семейство | выход | q | k | v | β | log λ | log μ | выполнен |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in k3:
            lines.append(f"| {RULE_RU[r['rule']]} | {icl.FAMILY_RU[r['family']]} | {r['выход']} | {r['q']} | {r['k']} | "
                         f"{r['v']} | {r['β']} | {r['log λ']} | {r['log μ']} | {r['passed']} |")
        lines.append("")
    sj = json.loads(steps_file().read_text())
    lines += ["## Пилот: число шагов" + (" (пилот перезапуска, при починке не повторялся)" if QKX else ""), "",
              "Дельта" + (" с маской" if V2 else "") + ", сид 42, скорость 3·10⁻³, «по осям»; шаги удваиваются, если за "
              "последние 20% шагов валидационный риск упал больше чем на 2%.", "",
              "| шагов | риск на 80% | риск в конце | падение | время обучения, с |", "|---|---|---|---|---|"]
    for h in sj["history"]:
        lines.append(f"| {h['steps']} | {h['risk80']:.5f} | {h['risk100']:.5f} | {100 * h['drop']:.2f}% | {h['train_sec']:.0f} |")
    lines += ["", f"Зафиксировано {sj['steps']} шагов. Шаг обучения: "
              + ", ".join(f"{RULE_RU[k]} {1000 * v:.0f} мс" for k, v in sj["sec_per_step"].items())
              + f"; оценка счёта {sj['estimate_hours']:.1f} ч.", ""]
    lines += ["## Отступления от плана и решения, которых в плане нет", ""] + [f"- {x}" for x in
                                                                              (DECISIONS_V2 + DECISIONS_QKX if QKX else
                                                                               DECISIONS_V2 if V2 else DECISIONS)] + [""]
    # время и память
    sd = load_side() if V2 else []
    every = allruns + sd
    tot = sum(r.get("total_sec", 0) for r in every)
    peak = max((r.get("peak_reserved_gb", 0) for r in every), default=0)
    lines += ["## Время и память", "",
              f"Прогонов {len(every)}" + (f" (из них побочная проверка — {len(sd)})" if sd else "")
              + f", счёт {tot / 3600:.2f} ч (с оценками на валидации и тесте); пик видеопамяти "
              f"(зарезервировано) {peak:.2f} ГБ.", "",
              "| правило | прогонов | среднее время обучения, с | пик видеопамяти, ГБ |", "|---|---|---|---|"]
    for rule in ("delta", "diag", "dlr1", "groups4", "rls"):
        rr = [r for r in allruns if r["rule"] == rule and not r["failed"]]
        if rr:
            lines.append(f"| {RULE_RU[rule]} | {len(rr)} | {np.mean([r['train_sec'] for r in rr]):.0f} | "
                         f"{max(r['peak_reserved_gb'] for r in rr):.2f} |")
    sok = [r for r in sd if not r["failed"]]
    if sok:
        lines.append(f"| дельта, флаг в шлюзе (побочная проверка) | {len(sok)} | "
                     f"{np.mean([r['train_sec'] for r in sok]):.0f} | {max(r['peak_reserved_gb'] for r in sok):.2f} |")
    lines = [re.sub(r"(?<=\d)\.(?=\d)", ",", x) for x in lines]                 # десятичная запятая, как в сводках РК-А
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    add_experiments(every)


def add_experiments(allruns: list[dict]):
    """По строке в results/experiments.csv на прогон (пилоты и все скорости сетки тоже)."""
    path = ROOT / "results/experiments.csv"
    have = {r["run_id"] for r in csv.DictReader(path.open())}
    n_new = 0
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        for r in allruns:
            rid = f"{PREFIX}-{r['name']}"
            if rid in have:
                continue
            note = (f"M1 = риск на тесте n/d = 10 (2048), M2 = риск на валидации (512), M3 = риск на тесте n/d = 4; "
                    f"скорость {r['lr']:g}; сид {r['seed']}; {r['steps']} шагов; {r.get('train_sec', 0):.0f} с; "
                    f"память правила {r['memory']}")
            if not r["failed"]:
                note += (("" if r["lam"] is None else f"; λ {r['lam']:.4g}") + ("" if r["mu"] is None else f"; μ {r['mu']:.4g}")
                         + f"; β вопросов {r['beta_q']:.4f}, примеров {r['beta_e']:.3f}")
            else:
                note += f"; сбой: {r['failed']}"
            if r.get("side") and not r["failed"]:
                note += f"; c в конце {r['flag_c']:.3f}"
            model = "обученный слой: 1 слой, 1 голова, d_k = 32, d_v = 64, d_model = 128"
            if V2:
                model += ("; без маски, флаг в шлюзе (c, старт −8), побочная проверка" if r.get("side")
                          else "; вопросы только читают (β = 0 на вопросах)")
            if QKX:
                model += "; ключ и запрос только из x"
            stage = "РК-Б, починка общей составляющей" if QKX else "РК-Б, перезапуск" if V2 else "РК-Б"
            w.writerow([r["date"], rid, stage, model,
                        "—", RULE_RU[r["rule"]], 0, f"{icl.FAMILY_RU[r['family']]}; n/d = 10, σ² = 0,01",
                        "" if r["failed"] else f"{r['test_risk']:.6f}", "" if r["failed"] else f"{r['val_risk']:.6f}",
                        "" if r["failed"] else f"{r['test_risk_nd4']:.5f}", note])
            n_new += 1
    print(f"\nстрок добавлено в results/experiments.csv: {n_new}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "grid", "seeds", "k1check", "report", "side"))
    ap.add_argument("--families", nargs="+", default=None, choices=FAMS)
    ap.add_argument("--rules", nargs="+", default=["delta", "own", "rls"], choices=("delta", "own", "rls"))
    ap.add_argument("--v2", action="store_true",
                    help="перезапуск: вопросы только читают, К1 по метрике РК-Б; results/icl_trained_v2, data/icl_trained_v2")
    ap.add_argument("--qkx", action="store_true",
                    help="починка общей составляющей (с --v2): ключ и запрос только из x; results/icl_trained_v2_qkx, "
                         "data/icl_trained_v2_qkx, строки rkb2x")
    a = ap.parse_args()
    configure(a.v2, a.qkx)
    if a.families is None:
        a.families = list(QKX_FAMS if QKX else FAMS)
    elif QKX and set(a.families) - set(QKX_FAMS):
        raise SystemExit("--qkx — только для семейства " + ", ".join(QKX_FAMS))
    {"pilot": pilot, "grid": grid, "seeds": seeds, "k1check": k1check, "report": report, "side": side}[a.mode](a)
