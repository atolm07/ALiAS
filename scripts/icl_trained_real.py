"""Этап РК-В: регрессия в контексте на настоящих ключах DeltaNet 340M, обученный слой (критерий записан до запуска).

  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py reference      # опорные значения без обучения, порог (б)
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py pilot          # К3, число шагов, замер времени
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py grid  --rules delta
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py seeds --rules delta
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py k1check        # при невыполненном К1 — стоп
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py grid  --rules dlr1
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py seeds --rules dlr1
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py mix            # контроль «смесь форм» (d = 32), вне критерия
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py report

Данные — ключи DeltaNet 340M из выгрузки этапа 1 (data/dumps/deltanet-340m): 24 слоя × 8 голов = 192 головы, d = 128.
Последовательность — первые 512 ключей текста одной головы (n/d = 4), y = Aᵀx + ε, A — 128 × 64 с элементами N(0, 1),
σ² = 0,01. Тексты: обучение — чётные 0–22 (12), валидация — чётные 24–30 (4), тест — нечётные 1–31 (16) × 192 головы =
3072 последовательности. Слой — как в РК-Б после починки общей составляющей (`exactcache.icl_train.ICLNet`: вопросы только
читают, ключ и запрос только из x), d_k = d_x = 128. Правила: дельта (0 шкалы), Д15 (кандидат), точный РМНК без обучения
при λ = σ² (1 шкалы, `online_ridge`). Прогоны идут строго по одному; готовый прогон берётся из файла
(results/icl_trained_real/runs/). Риски по последовательностям и веса — data/icl_trained_real/.

Перезапуск с потерями по логарифму ошибки (`--logloss`; решение автора 2026-12-13 после разбора К1 первого запуска):
потери — среднее по последовательностям от ln MSE_s (`exactcache.icl_train.seq_loss`), остальное
как в первом запуске. Число шагов и батч, опорные значения, порог (б) и К3 — из первого запуска (results/icl_trained_real/,
data/icl_trained_real/, только чтение); части pilot и reference в этом режиме не работают. Сводки —
results/icl_trained_real_log/, данные — data/icl_trained_real_log/, строки rkv2-* в results/experiments.csv.

  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py --logloss grid --rules delta
  PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py --logloss report
"""
import argparse
import csv
import datetime
import functools
import json
import math
import statistics as st
import time
from pathlib import Path

import numpy as np
import torch

from exactcache import icl
from exactcache.icl_train import (FAMS, SIGMA2, TEST_BLOCKS, VAL_BLOCKS, WIN, ICLNet, eval_data, evaluate, k3_errors,
                                  load_real_keys, mix_batch, online_ridge, real_batch, real_eval_data, tokens, train,
                                  untrained_risk, unit_rows, window_risk)

ROOT = Path(__file__).resolve().parents[1]
DUMP = ROOT / "data/dumps/deltanet-340m"
RES, DATA = ROOT / "results/icl_trained_real", ROOT / "data/icl_trained_real"
RUNS, RAW, WEIGHTS, LOGS = RES / "runs", DATA / "runs", DATA / "weights", DATA / "logs"
REF_RES, REF_DATA = RES, DATA                     # первый запуск: пилот, опорные значения, К3 (в перезапуске — только чтение)
LOGLOSS, PREFIX, LOSS = False, "rkv", "mse"       # перезапуск с потерями ln MSE — `configure(True)`
D, P = 128, 512                                   # d_k = d_x, пар в последовательности (n/d = 4)
NW = P // WIN                                     # 16 окон по 32 вопроса
W_ND2, W_ND4 = 7, 15                              # окна n/d = 2 (пары 225–256) и n/d = 4 (пары 481–512)
TRAIN_TEXTS, VAL_TEXTS, TEST_TEXTS = tuple(range(0, 24, 2)), tuple(range(24, 32, 2)), tuple(range(1, 32, 2))
N_HEADS = 192
RULES = ("delta", "dlr1")
LRS, LR_HI, LR_LO = (1e-3, 3e-3, 1e-2), 2e-2, 3e-4
SEEDS = (42, 43, 44)
PILOT = dict(rule="delta", lr=3e-3, seed=42)
PILOT_STEPS, PILOT_DROP, MAX_HOURS = 6000, 0.02, 4.0
DELTA_BETAS = (0.5, 0.7, 0.8, 0.9, 1.0)
D15_LAMS, D15_MUS = icl.LAMS, icl.MUS             # сетка РК-А целиком: λ' 0,001–10 (9), μ 1/4–256 (6); решение 2026-12-13
K1_FACTOR, K2_MIN = 1.2, 1.5
K3_OUT, K3_GRAD = 5e-3, 1e-2
K3_HEADS = (5, 100)                               # К3: текст 24, головы 5 (слой 0) и 100 (слой 12)
MIX_STEPS_FILE = ROOT / "results/icl_trained_v2/steps.json"       # число шагов при d = 32 — пилот перезапуска РК-Б
RULE_RU = {"delta": "дельта", "dlr1": "Д15", "rls": "точный РМНК без обучения"}
BATCH = 64


def configure(logloss: bool):
    """--logloss: перезапуск с потерями «среднее по последовательностям от ln MSE_s»; выходы —
    results/icl_trained_real_log/ и data/icl_trained_real_log/, строки rkv2-*."""
    global RES, DATA, RUNS, RAW, WEIGHTS, LOGS, LOGLOSS, PREFIX, LOSS
    if logloss:
        RES, DATA = ROOT / "results/icl_trained_real_log", ROOT / "data/icl_trained_real_log"
        LOGLOSS, PREFIX, LOSS = True, "rkv2", "logmse"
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


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def num(x, nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def g_ru(x) -> str:
    """Короткая запись числа с запятой (скорости, β, λ', μ)."""
    return f"{x:g}".replace(".", ",")


# ---------------------------------------------------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------------------------------------------------

_KEYS, _EVAL, _TRAIN, _MIX = {}, {}, {}, {}


def keys(split: str) -> torch.Tensor:
    """Ключи текстов части (train, val, test): [тексты, 192, 512, 128] fp16 на ЦП."""
    if split not in _KEYS:
        _KEYS[split] = load_real_keys(DUMP, {"train": TRAIN_TEXTS, "val": VAL_TEXTS, "test": TEST_TEXTS}[split], P)
        assert _KEYS[split].shape[1:] == (N_HEADS, P, D), _KEYS[split].shape
    return _KEYS[split]


def eval_set(split: str, shuffle: bool = False) -> dict:
    """Валидация (768 последовательностей, на видеокарте) и тест (3072, на ЦП); shuffle — те же пары вперемешку."""
    key = (split, shuffle)
    if key not in _EVAL:
        d = real_eval_data(keys(split), VAL_TEXTS if split == "val" else TEST_TEXTS, shuffle=shuffle)
        if split == "val":
            d = {k: v.cuda() for k, v in d.items()}
        _EVAL[key] = d
    return _EVAL[key]


def sampler():
    """Обучающие батчи: `real_batch` по ключам 12 обучающих текстов (на видеокарте)."""
    if "K" not in _TRAIN:
        _TRAIN["K"] = keys("train").cuda()
    return functools.partial(real_batch, _TRAIN["K"])


def mix_val() -> dict:
    """Валидация смеси: блоки 0–1 РК-А трёх семейств (по 512 последовательностей), на видеокарте."""
    if "val" not in _MIX:
        parts = [eval_data(fam, VAL_BLOCKS) for fam in FAMS]
        _MIX["val"] = {k: torch.cat([p[k] for p in parts]) for k in ("X", "XA", "Y")}
    return _MIX["val"]


def mix_test(fam: str) -> dict:
    """Тест семейства для смеси: блоки 2–9 РК-А (2048 последовательностей), на ЦП."""
    if fam not in _MIX:
        _MIX[fam] = {k: v.cpu() for k, v in eval_data(fam, TEST_BLOCKS).items()}
        torch.cuda.empty_cache()
    return _MIX[fam]


def per_head(r: np.ndarray, w: int = W_ND4) -> np.ndarray:
    """Риски последовательностей [3072, 16] (порядок «голова, затем текст») → [192 головы, 16 текстов] в окне w."""
    return np.asarray(r)[:, w].reshape(N_HEADS, len(TEST_TEXTS))


# ---------------------------------------------------------------------------------------------------------------------
# Модель и прогоны
# ---------------------------------------------------------------------------------------------------------------------

def make_model(rule: str, mix: bool = False) -> ICLNet:
    """Слой этапа: вопросы только читают, ключ и запрос только из x; РК-В — d_k = d_x = 128, смесь форм — d = 32."""
    if mix:
        return ICLNet(rule, mask_questions=True, qk_from_x=True)
    return ICLNet(rule, d_model=128, d_k=D, d_v=64, mask_questions=True, qk_from_x=True, d_x=D)


def batch_of(mix: bool) -> int:
    """Батч: смесь форм — 64, как в РК-Б; РК-В — из пилота (64, по плану 32, если оценка счёта больше 4 ч)."""
    return 64 if mix else BATCH


def run_name(rule, lr, seed, steps, mix=False):
    b = batch_of(mix)
    return f"{'mix' if mix else 'real'}-{rule}-st{steps}-lr{lr:g}-s{seed}" + ("" if b == 64 else f"-b{b}")


def run(rule: str, lr: float, seed: int, steps: int, log, mix: bool = False) -> dict:
    """Один прогон: обучение, оценка на валидации и тесте (РК-В — ещё тест вперемешку, смесь — тест каждого семейства);
    готовый берётся из файла."""
    name = run_name(rule, lr, seed, steps, mix)
    out = RUNS / f"{name}.json"
    if out.exists():
        return json.loads(out.read_text())
    val = mix_val() if mix else eval_set("val")
    data_fn = mix_batch if mix else sampler()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    model = make_model(rule, mix).cuda()
    res = dict(name=name, rule=rule, lr=lr, seed=seed, steps=steps, batch=batch_of(mix), mix=mix, d=32 if mix else D,
               memory=icl.memory(rule, 32 if mix else D), params=sum(p.numel() for p in model.parameters()), failed="",
               date=datetime.date.today().isoformat(), loss=LOSS)
    log(f"{name}: старт, {res['params']} параметров; вопросы только читают; ключ и запрос только из x"
        + ("; смесь трёх семейств, d = 32" if mix else f"; настоящие ключи, d = {D}, {P} пар")
        + ("; потери — среднее ln MSE последовательности" if LOSS == "logmse" else ""))
    track = {}
    t0 = time.perf_counter()
    try:
        sec, losses, curve = train(model, data_fn, steps, lr, seed, val=val, batch=batch_of(mix),
                                   log=lambda s: log(f"{name}: {s}"), track=track, loss=LOSS)
        ev_val = evaluate(model, val)
        tests = ({fam: evaluate(model, mix_test(fam)) for fam in FAMS} if mix
                 else {"test": evaluate(model, eval_set("test")), "shuf": evaluate(model, eval_set("test", True))})
        if not (all(torch.isfinite(e["risk"]).all() for e in tests.values()) and torch.isfinite(ev_val["risk"]).all()):
            raise RuntimeError("неконечный риск на валидации или тесте")
        lam, mu = model.mix[0].lam_mu()
        main = tests[FAMS[0]] if mix else tests["test"]
        res.update(train_sec=round(sec, 1), total_sec=round(time.perf_counter() - t0, 1),
                   val_curve={str(s): v for s, v in curve.items()}, val_risk=ev_val["risk"][:, -1].mean().item(),
                   test_risk={k: e["risk"][:, -1].mean().item() for k, e in tests.items()},
                   lam=None if lam is None else lam.item(), mu=None if mu is None else mu.item(),
                   beta_q=main["beta_q"].mean().item(), beta_e=main["beta_e"].mean().item(),
                   step_e=main["step_e"].mean().item(), final_loss=losses[-1] if losses else None,
                   val_track={str(s): v for s, v in track.items()})
        if not mix:
            res["test_risk_nd2"] = tests["test"]["risk"][:, W_ND2].mean().item()
        RAW.mkdir(parents=True, exist_ok=True)
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(RAW / f"{name}.npz", val=ev_val["risk"].numpy(), losses=np.array(losses),
                            **{k: e["risk"].numpy() for k, e in tests.items()})
        torch.save(model.state_dict(), WEIGHTS / f"{name}.pt")
        log(f"{name}: готово за {sec:.0f} с обучения; риск на валидации {res['val_risk']:.5f}; тест "
            + ", ".join(f"{k} {v:.5f}" for k, v in res["test_risk"].items())
            + (f"; λ = {res['lam']:.4g}" if lam is not None else "") + (f", μ = {res['mu']:.4g}" if mu is not None else "")
            + f"; β: вопросы {res['beta_q']:.4f}, примеры {res['beta_e']:.3f}")
    except RuntimeError as e:                   # расходимость: неконечные потери
        res.update(train_sec=0.0, total_sec=round(time.perf_counter() - t0, 1), val_risk=None, test_risk=None,
                   failed=str(e)[:300])
        log(f"{name}: прогон не удался — {res['failed']}")
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    RUNS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def steps_info() -> dict:
    f = REF_RES / "steps.json"                    # в перезапуске — пилот первого запуска
    if not f.exists():
        raise SystemExit("число шагов не зафиксировано: сначала часть pilot")
    return json.loads(f.read_text())


def fixed_steps(mix: bool = False) -> int:
    """Число шагов: РК-В — из пилота этапа (и батч оттуда же), смесь форм — из пилота перезапуска РК-Б (d = 32)."""
    global BATCH
    if mix:
        return json.loads(MIX_STEPS_FILE.read_text())["steps"]
    info = steps_info()
    BATCH = info.get("batch", 64)
    return info["steps"]


def choose(res: list[dict]):
    ok = [r for r in res if not r["failed"] and r["val_risk"] is not None]
    return min(ok, key=lambda r: r["val_risk"]) if ok else None


def load_choice(res: Path | None = None) -> dict:
    """Выбор скоростей; res — папка сводок (по умолчанию текущего запуска, REF_RES — первого)."""
    f = (res or RES) / "lr_choice.json"
    return json.loads(f.read_text()) if f.exists() else {}


def lr_grid(rule: str, steps: int, log, mix: bool = False):
    """Сетка скоростей при сиде 42; при лучшей на верхнем краю — ещё 2·10⁻², на нижнем — 3·10⁻⁴; выбор по валидации."""
    res = [run(rule, lr, 42, steps, log, mix) for lr in LRS]
    best = choose(res)
    if best is not None and best["lr"] in (LRS[0], LRS[-1]):
        res.append(run(rule, LR_HI if best["lr"] == LRS[-1] else LR_LO, 42, steps, log, mix))
        best = choose(res)
    key = f"{'mix' if mix else 'real'}/{rule}"
    choice = load_choice()
    choice[key] = dict(lr=None if best is None else best["lr"], val={f"{r['lr']:g}": r["val_risk"] for r in res})
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "lr_choice.json").write_text(json.dumps(choice, ensure_ascii=False, indent=1))
    log(f"{key}: " + ("все скорости разошлись" if best is None else f"выбрана скорость {best['lr']:g}")
        + " (валидация: " + ", ".join(f"{r['lr']:g} → " + ("сбой" if r["failed"] else f"{r['val_risk']:.5f}")
                                     for r in res) + ")")


def seed_runs(rule: str, steps: int, log, mix: bool = False):
    key = f"{'mix' if mix else 'real'}/{rule}"
    c = load_choice().get(key)
    if not c or c["lr"] is None:
        raise SystemExit(f"{key}: скорость не выбрана — сначала сетка")
    for seed in SEEDS[1:]:
        run(rule, c["lr"], seed, steps, log, mix)
    log(f"{key}: сиды готовы")


def chosen_runs(rule: str, mix: bool = False, res: Path | None = None) -> list[dict] | None:
    """Три прогона с выбранной скоростью (сиды 42–44) или None, если не все готовы; res — как в `load_choice`."""
    c = load_choice(res).get(f"{'mix' if mix else 'real'}/{rule}")
    if not c or c["lr"] is None:
        return None
    steps = fixed_steps(mix)
    paths = [(res or RES) / "runs" / f"{run_name(rule, c['lr'], s, steps, mix)}.json" for s in SEEDS]
    if not all(p.exists() for p in paths):
        return None
    runs = [json.loads(p.read_text()) for p in paths]
    return None if any(r["failed"] for r in runs) else runs


def raw(r: dict, data: Path | None = None) -> dict:
    """Риски прогона по последовательностям; data — папка данных (по умолчанию текущего запуска, REF_DATA — первого)."""
    z = np.load((data or DATA) / "runs" / f"{r['name']}.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------------------------------------------------
# Опорные значения без обучения
# ---------------------------------------------------------------------------------------------------------------------

def share(r_delta, r_rule, r_ref):
    """Доля пути от дельты до РМНК: ln(Rδ/Rправила) / ln(Rδ/RРМНК) (поэлементно)."""
    return np.log(r_delta / r_rule) / np.log(r_delta / r_ref)


def reference(a):
    """Опорные значения без обучения — до обучения, по метрике этапа (риск n/d = 4, пары 481–512). Дельта — одно β на все
    головы из DELTA_BETAS; Д15 — одна конфигурация (λ', μ) на все головы. Выбор — по среднему риску на 768 валидационных
    последовательностях (как выбор скорости обучения). При постоянном β полное правило Д15 от β не зависит
    (P = β(λ'I + Σkkᵀ)), поэтому сетка Д15 — λ' × μ. РМНК — точный, без обучения, λ = σ². На тесте (и на тесте
    вперемешку) — выбранные конфигурации. → data/icl_trained_real/reference.npz, results/icl_trained_real/reference.json и
    reference_grid.csv; порог (б) — половина медианы по головам доли пути опорного Д15."""
    if LOGLOSS:
        raise SystemExit("в перезапуске опорные значения не пересчитываются: они из первого запуска (только чтение)")
    f_npz, f_json = DATA / "reference.npz", RES / "reference.json"
    if f_json.exists():
        raise SystemExit("опорные значения уже посчитаны (results/icl_trained_real/reference.json)")
    log = log_to(LOGS / "reference.log")
    val, test, shuf = eval_set("val"), eval_set("test"), eval_set("test", True)
    rows, val_r = [], {}
    t0 = time.perf_counter()
    for b in DELTA_BETAS:
        r = untrained_risk(val, "delta", beta=b)
        val_r[("delta", b)] = r
        rows.append(dict(rule="delta", beta=b, lam="", mu="", val_risk_nd4=r[:, W_ND4].mean().item(),
                         val_risk_nd2=r[:, W_ND2].mean().item()))
        log(f"дельта β = {b:g}: риск на валидации {rows[-1]['val_risk_nd4']:.5f}")
    for lam in D15_LAMS:
        for mu in D15_MUS:
            r = untrained_risk(val, "dlr1", lam=lam, mu=mu)
            val_r[("dlr1", lam, mu)] = r
            rows.append(dict(rule="dlr1", beta="", lam=lam, mu=mu, val_risk_nd4=r[:, W_ND4].mean().item(),
                             val_risk_nd2=r[:, W_ND2].mean().item()))
            log(f"Д15 λ' = {lam:g}, μ = {mu:g}: риск на валидации {rows[-1]['val_risk_nd4']:.5f}")
    b_star = min(DELTA_BETAS, key=lambda b: val_r[("delta", b)][:, W_ND4].mean().item())
    lam_star, mu_star = min(((lm, m) for lm in D15_LAMS for m in D15_MUS),
                            key=lambda c: val_r[("dlr1",) + c][:, W_ND4].mean().item())
    log(f"выбрано: дельта β = {b_star:g}; Д15 λ' = {lam_star:g}, μ = {mu_star:g}")
    out = {"delta_val": val_r[("delta", b_star)].numpy(), "dlr1_val": val_r[("dlr1", lam_star, mu_star)].numpy(),
           "rls_val": window_risk(online_ridge(val["X"], val["Y"], SIGMA2), val["XA"]).numpy()}
    for tag, d in (("test", test), ("shuf", shuf)):
        out[f"delta_{tag}"] = untrained_risk(d, "delta", beta=b_star).numpy()
        out[f"dlr1_{tag}"] = untrained_risk(d, "dlr1", lam=lam_star, mu=mu_star).numpy()
        out[f"rls_{tag}"] = window_risk(online_ridge(d["X"], d["Y"], SIGMA2), d["XA"]).numpy()
        log(f"{tag}: дельта {out[f'delta_{tag}'][:, W_ND4].mean():.5f}, Д15 {out[f'dlr1_{tag}'][:, W_ND4].mean():.5f}, "
            f"РМНК {out[f'rls_{tag}'][:, W_ND4].mean():.5f}")
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f_npz, **out)
    Rd, R15, Rr = (per_head(out[f"{k}_test"]).mean(1) for k in ("delta", "dlr1", "rls"))
    sh = share(Rd, R15, Rr)
    s0 = float(np.median(sh))
    info = dict(date=datetime.date.today().isoformat(), delta_beta=b_star, dlr1_lam=lam_star, dlr1_mu=mu_star,
                s0=s0, need_share=s0 / 2, ratio_dlr1_delta=float(np.median(R15 / Rd)),
                frac_heads_dlr1_better=float(np.mean(R15 < Rd)), room=float(np.median(Rd / Rr)),
                heads_room_below_1_5=int(np.sum(Rd / Rr < 1.5)),
                test_mean={k: float(out[f"{k}_test"][:, W_ND4].mean()) for k in ("delta", "dlr1", "rls")},
                sec=round(time.perf_counter() - t0, 1), grid_lams=list(D15_LAMS), grid_mus=list(D15_MUS),
                delta_betas=list(DELTA_BETAS))
    RES.mkdir(parents=True, exist_ok=True)
    write_csv(RES / "reference_grid.csv", [{k: (f"{v:.6f}" if isinstance(v, float) and k.startswith("val") else v)
                                            for k, v in r.items()} for r in rows])
    f_json.write_text(json.dumps(info, ensure_ascii=False, indent=1))
    log(f"опорный Д15 без обучения: доля пути s⁰ = {s0:.3f} (медиана по 192 головам), порог (б) = {s0 / 2:.3f}; "
        f"Д15 / дельта = {info['ratio_dlr1_delta']:.3f}; запас РМНК {info['room']:.2f}; {info['sec']:.0f} с")


def load_reference() -> tuple[dict, dict]:
    f = REF_RES / "reference.json"
    if not f.exists():
        raise SystemExit("нет опорных значений: сначала часть reference")
    z = np.load(REF_DATA / "reference.npz")
    return json.loads(f.read_text()), {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------------------------------------------------
# Части
# ---------------------------------------------------------------------------------------------------------------------

def k3_keys() -> torch.Tensor:
    """Ключи К3: текст 24, головы K3_HEADS; вопрос и пример пары — один x (ключ только из x) → [2, 1024, 1, 128] fp64."""
    x = unit_rows(keys("val")[0, list(K3_HEADS)].to(torch.float64))                     # [2, 512, 128]
    return torch.stack([x, x], 2).reshape(len(K3_HEADS), 2 * P, D)[:, :, None]


def bench(log, n: int = 20, warm: int = 5) -> dict:
    """Секунды на шаг обучения (данные, прямой и обратный проходы, оптимизатор) для дельты и Д15 при d = 128."""
    out = {}
    fn = sampler()
    for rule in RULES:
        torch.manual_seed(0)
        model = make_model(rule).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        gen = torch.Generator(device="cuda").manual_seed(0)
        for i in range(warm + n):
            if i == warm:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            X, Y = fn(BATCH, gen)
            loss = torch.nn.functional.mse_loss(model(tokens(X, Y)), Y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        out[rule] = (time.perf_counter() - t0) / n
        log(f"шаг обучения {rule}: {1000 * out[rule]:.1f} мс (батч {BATCH})")
    return out


def pilot(a):
    """К3 до счёта; число шагов по правилу удвоения (дельта, сид 42, 3·10⁻³); замер шага и оценка счёта. Если оценка
    больше 4 ч — по плану батч 32: пилот повторяется с --batch 32."""
    global BATCH
    if LOGLOSS:
        raise SystemExit("в перезапуске пилот не повторяется: число шагов и батч — из первого запуска")
    BATCH = a.batch
    log = log_to(LOGS / "pilot.log")
    RES.mkdir(parents=True, exist_ok=True)
    if not (RES / "k3.csv").exists():
        rows, kk = [], k3_keys()
        for rule in RULES:
            err = k3_errors(rule, None, masked=True, keys=kk)
            ok = err["выход"] < K3_OUT and all(v < K3_GRAD for k, v in err.items() if k != "выход" and v == v)
            rows.append(dict(rule=rule, heads=" ".join(map(str, K3_HEADS)), **{k: f"{v:.2e}" for k, v in err.items()},
                             passed="да" if ok else "нет"))
            log(f"К3 {rule} (d = {D}, 1024 токена, маска, ключ из x): "
                + ", ".join(f"{k} {v:.2e}" for k, v in err.items()) + f" — {'да' if ok else 'НЕТ'}")
        write_csv(RES / "k3.csv", rows)
    rows = list(csv.DictReader((RES / "k3.csv").open()))
    if not all(r["passed"] == "да" for r in rows):
        raise SystemExit("К3 не выполнен — счёт не начинаем")
    steps, hist = PILOT_STEPS, []
    while True:
        r = run(PILOT["rule"], PILOT["lr"], PILOT["seed"], steps, log)
        if r["failed"]:
            raise SystemExit(f"пилот не удался: {r['failed']}")
        c = r["val_curve"]
        r80, r100 = c[str(int(0.8 * steps))], c[str(steps)]
        drop = (r80 - r100) / r80
        hist.append(dict(steps=steps, risk80=r80, risk100=r100, drop=drop, train_sec=r["train_sec"],
                         peak_reserved_gb=r["peak_reserved_gb"]))
        log(f"пилот {steps} шагов: риск на 80% {r80:.5f}, в конце {r100:.5f}, падение {100 * drop:.2f}% "
            f"({'> 2%: шаги удваиваются' if drop > PILOT_DROP else '≤ 2%: число шагов зафиксировано'})")
        if drop <= PILOT_DROP:
            break
        steps *= 2
    per_step = bench(log)
    runs_per = len(LRS) + len(SEEDS) - 1
    eval_sec = r["total_sec"] - r["train_sec"]                  # оценки на валидации и тесте одного прогона
    main_h = sum((per_step[rule] * steps + eval_sec) * runs_per for rule in RULES) / 3600
    mix_h = 2 * runs_per * 150 / 3600                           # смесь форм: d = 32, ~1,5–2,5 мин на прогон (РК-Б)
    total_h = main_h + mix_h
    log(f"оценка счёта: {steps} шагов × {runs_per} прогонов на правило (без добавочных скоростей): основной счёт "
        f"{main_h:.1f} ч, смесь форм ≈ {mix_h:.1f} ч, всего {total_h:.1f} ч"
        + (f" — больше {MAX_HOURS:g} ч: по плану батч 32 (pilot --batch 32)" if total_h > MAX_HOURS and BATCH == 64 else ""))
    (RES / "steps.json").write_text(json.dumps(dict(steps=steps, batch=BATCH, history=hist, sec_per_step=per_step,
                                                    estimate_hours=round(total_h, 2)), ensure_ascii=False, indent=1))
    if total_h > MAX_HOURS and BATCH == 64:
        raise SystemExit("оценка больше 4 ч: по плану — батч 32; повторить pilot --batch 32")


def need_rules(a) -> list[str]:
    if not a.rules:
        raise SystemExit("укажите --rules: сначала delta (сетка, сиды, k1check), затем dlr1")
    return a.rules


def grid(a):
    steps = fixed_steps()
    a.rules = need_rules(a)
    for rule in a.rules:
        if rule == "dlr1":
            k1_or_stop()
        lr_grid(rule, steps, log_to(LOGS / f"real-{rule}.log"))


def seeds(a):
    steps = fixed_steps()
    a.rules = need_rules(a)
    for rule in a.rules:
        if rule == "dlr1":
            k1_or_stop()
        seed_runs(rule, steps, log_to(LOGS / f"real-{rule}.log"))


def k1_values() -> list[float] | None:
    """К1 по сидам: медиана по головам отношения «риск обученной дельты / риск опорной дельты без обучения»."""
    runs = chosen_runs("delta")
    if runs is None:
        return None
    _, ref = load_reference()
    r0 = per_head(ref["delta_test"]).mean(1)
    return [float(np.median(per_head(raw(r)["test"]).mean(1) / r0)) for r in runs]


def k1_or_stop():
    v = k1_values()
    if v is None:
        raise SystemExit("К1: прогоны дельты не закончены (сетка и сиды)")
    if any(x > K1_FACTOR for x in v):
        raise SystemExit("К1 не выполнен: " + ", ".join(f"{x:.3f}" for x in v) + f" при пределе {K1_FACTOR} — стоп "
                         "после прогонов дельты (Д15 не считается)")


def k1check(a):
    k1_or_stop()
    print("К1 выполнен: медиана по головам «обученная дельта / опорная дельта без обучения» — "
          + ", ".join(f"{x:.3f}" for x in k1_values()) + f" (предел {K1_FACTOR})")


def mix(a):
    """Контроль «смесь форм» (вне критерия): d = 32, семейство своё у каждой последовательности; дельта и Д15, сетка
    скоростей при сиде 42, затем сиды 43 и 44; число шагов — из пилота перезапуска РК-Б."""
    steps = fixed_steps(mix=True)
    for rule in RULES:
        log = log_to(LOGS / f"mix-{rule}.log")
        lr_grid(rule, steps, log, mix=True)
        seed_runs(rule, steps, log, mix=True)


# ---------------------------------------------------------------------------------------------------------------------
# Сводка
# ---------------------------------------------------------------------------------------------------------------------

def head_stats(rd: np.ndarray, r15: np.ndarray, rr: np.ndarray, W: np.ndarray) -> dict:
    """По рискам [головы, тексты]: медианы по головам отношения Д15/дельта и доли пути, бутстреп по текстам (веса W
    [1000, тексты], одни для всех голов), доля голов с выигрышем."""
    Rd, R15, Rr = rd.mean(1), r15.mean(1), rr.mean(1)
    Bd, B15, Br = rd @ W.T, r15 @ W.T, rr @ W.T                                    # [головы, 1000]
    ratio_b = np.median(B15 / Bd, axis=0)
    share_b = np.median(share(Bd, B15, Br), axis=0)
    return dict(ratio=float(np.median(R15 / Rd)), ratio_ci=icl.ci(ratio_b), share=float(np.median(share(Rd, R15, Rr))),
                share_ci=icl.ci(share_b), win=float(np.mean(R15 < Rd)), room=float(np.median(Rd / Rr)),
                Rd=float(Rd.mean()), R15=float(R15.mean()), Rr=float(Rr.mean()))


def mix_section(lines: list[str]) -> list[dict]:
    """Контроль «смесь форм»: по семействам и сидам — риски, Д15/дельта и доля пути до точного РМНК без обучения
    (λ = σ²), ДИ — бутстреп по последовательностям."""
    rd_runs, r15_runs = chosen_runs("delta", mix=True), chosen_runs("dlr1", mix=True)
    lines += ["", "## Контроль «смесь форм» (вне критерия)", ""]
    if rd_runs is None or r15_runs is None:
        lines.append("Не посчитан (часть mix).")
        return []
    f = DATA / "mix_rls.npz"
    if f.exists():
        rls = dict(np.load(f))
    else:
        rls = {}
        for fam in FAMS:
            d = mix_test(fam)
            rls[fam] = window_risk(online_ridge(d["X"], d["Y"], SIGMA2), d["XA"]).numpy()
        np.savez_compressed(f, **rls)
    W = icl.boot_weights(rls[FAMS[0]].shape[0])
    rows = []
    lines += ["Одна модель (d = 32, вопросы только читают, ключ и запрос из x) учится на смеси трёх семейств РК-Б; тест — "
              "2048 последовательностей каждого семейства (блоки 2–9 РК-А), риск n/d = 10. Шкала: 0 — обученная дельта, "
              "1 — точный РМНК без обучения при λ = σ². ДИ — бутстреп по последовательностям, 1000 повторов.", "",
              "| семейство | сид | дельта | Д15 | РМНК | Д15 / дельта [95% ДИ] | доля пути [95% ДИ] |",
              "|---|---|---|---|---|---|---|"]
    for fam in FAMS:
        rr = rls[fam][:, -1]
        for a_, b_ in zip(rd_runs, r15_runs):
            rd, r15 = raw(a_)[fam][:, -1], raw(b_)[fam][:, -1]
            ratio_b = (W @ r15) / (W @ rd)
            share_b = share(W @ rd, W @ r15, W @ rr)
            row = dict(family=fam, seed=a_["seed"], delta=rd.mean(), dlr1=r15.mean(), rls=rr.mean(),
                       ratio=r15.mean() / rd.mean(), ratio_ci=icl.ci(ratio_b),
                       share=float(share(rd.mean(), r15.mean(), rr.mean())), share_ci=icl.ci(share_b))
            rows.append(row)
            lines.append(f"| {icl.FAMILY_RU[fam]} | {a_['seed']} | {num(row['delta'], 5)} | {num(row['dlr1'], 5)} | "
                         f"{num(row['rls'], 5)} | {num(row['ratio'])} [{num(row['ratio_ci'][0])}; {num(row['ratio_ci'][1])}] | "
                         f"{num(row['share'])} [{num(row['share_ci'][0])}; {num(row['share_ci'][1])}] |")
    lines += ["", "Выученные λ, μ у Д15: " + "; ".join(f"сид {r['seed']}: λ = {num(r['lam'], 4)}, μ = {num(r['mu'], 2)}"
                                                    for r in r15_runs)
              + f". Скорости: дельта {g_ru(rd_runs[0]['lr'])}, Д15 {g_ru(r15_runs[0]['lr'])}."]
    return rows


DECISIONS = (
    "При постоянном β полное правило Д15 от β не зависит: P = λI + βΣkkᵀ = β(λ'I + Σkkᵀ), u = Mk/g и шаг μβg/(1 + μβg) "
    "выражаются через λ' и μ. Поэтому сетка опорного Д15 — λ' × μ, а β из сетки дельты на Д15 не влияет; Д15 считается "
    "при β = 1 и λ = λ' (так же — `untrained_reference` РК-Б).",
    "Выбор опорных конфигураций без обучения (β дельты; λ', μ Д15) — по среднему риску n/d = 4 на 768 валидационных "
    "последовательностях, как выбор скорости обучения.",
    "Тексты: валидация — чётные 24, 26, 28, 30; обучение — чётные 0–22; тест — нечётные 1–31.",
    "A и шум теста — генератор на ЦП с сидом 42 + 7919·голова + 104 729·текст (форма сида — как в РК-А, номер головы — "
    "8·слой + голова). Вперемешку — та же перестановка пар у всех голов текста, своя у текста.",
    "Точный РМНК без обучения — рекурсия Шермана — Моррисона в fp64 (`online_ridge`), не через ядро. Дельта и Д15 (обученные "
    "и опорные) — ядро fla в fp32; оно перемножает матрицы с точностью TF32, относительная ошибка выхода ~1,5·10⁻³ "
    "(допуск К3 — 5·10⁻³).",
    "Доля пути считается по средним по текстам рискам головы; головы с малым запасом РМНК не исключаются (их число — в "
    "таблице опорных значений).",
    "К1 и К2 — по точечной медиане по головам на каждом сиде; ДИ — только у (а) и доли пути.",
    "Смесь форм: число шагов — из пилота перезапуска РК-Б (d = 32), скорости — та же сетка с расширением на краях.",
)
DECISIONS_LOG = (
    "Перезапуск с потерями по логарифму ошибки (решение автора 2026-12-13, принято после разбора К1 первого запуска "
    "— изменение после просмотра данных): потери обучения — среднее по последовательностям батча от ln MSE_s (MSE_s — "
    "средний квадрат ошибки последовательности по всем её вопросам и 64 выходам против наблюдаемых y) вместо среднего "
    "квадрата ошибки по батчу, в том числе в смеси форм. Остальное как в первом запуске; пилот, опорные значения, порог (б) "
    "и К3 не пересчитывались — они из первого запуска (`results/icl_trained_real/`, `data/icl_trained_real/`).",
)


def report(a):
    info, ref = load_reference()
    steps = fixed_steps()
    sinfo = steps_info()
    restart = ["Перезапуск (решение автора 2026-12-13, после разбора К1 первого запуска). Меняются только потери "
               "обучения: среднее по последовательностям батча от ln MSE_s вместо среднего квадрата ошибки по батчу. "
               "Критерий, К1, К2, опорные значения, порог (б), число шагов и батч — как в первом запуске "
               "(`results/icl_trained_real/`).", ""]
    lines = ["# Этап РК-В" + (", перезапуск с потерями по логарифму ошибки" if LOGLOSS else "")
             + ": регрессия в контексте на настоящих ключах DeltaNet 340M — сводка", ""] + (restart if LOGLOSS else []) + [
             ("Критерий утверждён автором 2026-12-13, до первого запуска. " if LOGLOSS else
              "Критерий утверждён автором 2026-12-13, до запуска. ") + "192 головы, d = 128, "
             "последовательность — первые 512 ключей текста (n/d = 4), σ² = 0,01. Тест — 16 нечётных текстов × 192 головы; "
             "риск — по последним 32 вопросам (пары 481–512) против целей без шума; риск головы — среднее по текстам. "
             "Шкала: 0 — обученная дельта того же сида, 1 — точный РМНК без обучения (λ = σ²). ДИ — бутстреп по текстам "
             "(кластер — текст), 1000 повторов, парный.", ""]
    runs = {rule: chosen_runs(rule) for rule in RULES}
    k1v = k1_values()
    W = icl.boot_weights(len(TEST_TEXTS))
    rr = per_head(ref["rls_test"])
    crit_rows, stats = [], []
    if runs["delta"] is not None and runs["dlr1"] is not None:
        for a_, b_ in zip(runs["delta"], runs["dlr1"]):
            s = head_stats(per_head(raw(a_)["test"]), per_head(raw(b_)["test"]), rr, W)
            s["seed"] = a_["seed"]
            stats.append(s)
    k2v = [s["room"] for s in stats]
    k1_ok = k1v is not None and all(x <= K1_FACTOR for x in k1v)
    k2_ok = bool(stats) and all(x >= K2_MIN for x in k2v)
    a_ok = bool(stats) and all(s["ratio_ci"][1] < 1 for s in stats)
    med_share = float(np.median([s["share"] for s in stats])) if stats else math.nan
    b_ok = k2_ok and med_share >= info["need_share"]
    if k1v is None:
        verdict = "**Счёт не закончен:** прогоны дельты не готовы."
    elif not k1_ok:
        verdict = "**К1 не выполнен — стоп после прогонов дельты, критерий не оценивается.**"
    elif not stats:
        verdict = "**Счёт не закончен:** прогоны Д15 не готовы."
    else:
        verdict = (f"**Критерий {'выполнен' if a_ok and b_ok else 'не выполнен'}:** (а) {'да' if a_ok else 'нет'}, "
                   f"(б) {'да' if b_ok else ('не оценивается (К2 не выполнен)' if not k2_ok else 'нет')}.")
    lines += [verdict, ""]
    if stats:
        lines += ["## Критерий", "",
                  "| сид | дельта | Д15 | РМНК | Д15 / дельта, медиана по головам [95% ДИ] | голов с выигрышем | "
                  "доля пути, медиана [95% ДИ] |", "|---|---|---|---|---|---|---|"]
        for s in stats:
            lines.append(f"| {s['seed']} | {num(s['Rd'], 5)} | {num(s['R15'], 5)} | {num(s['Rr'], 5)} | {num(s['ratio'])} "
                         f"[{num(s['ratio_ci'][0])}; {num(s['ratio_ci'][1])}] | {100 * s['win']:.0f}% | {num(s['share'])} "
                         f"[{num(s['share_ci'][0])}; {num(s['share_ci'][1])}] |")
            crit_rows.append(dict(seed=s["seed"], risk_delta=s["Rd"], risk_dlr1=s["R15"], risk_rls=s["Rr"],
                                  ratio=s["ratio"], ratio_lo=s["ratio_ci"][0], ratio_hi=s["ratio_ci"][1],
                                  heads_better=s["win"], share=s["share"], share_lo=s["share_ci"][0],
                                  share_hi=s["share_ci"][1], room=s["room"]))
        lines += ["", "Риски в таблице — средние по 3072 тестовым последовательностям; отношение и доля пути — медианы по "
                  "головам от рисков голов.", "",
                  f"- (а) Д15 лучше дельты на каждом сиде (верхняя граница ДИ < 1): **{'да' if a_ok else 'нет'}**;",
                  f"- (б) медиана по сидам доли пути {num(med_share)}, нужно ≥ {num(info['need_share'])} (половина "
                  f"s⁰ = {num(info['s0'])} опорного Д15 без обучения): **{'да' if b_ok else 'нет'}**;"]
        write_csv(RES / "criterion.csv", crit_rows)
    lines += ["", "## Контроли", ""]
    if k1v is not None:
        lines.append(f"- К1: медиана по головам «обученная дельта / опорная дельта без обучения (β = {g_ru(info['delta_beta'])})» "
                     + ", ".join(num(x) for x in k1v) + f" при пределе {g_ru(K1_FACTOR)}: **{'да' if k1_ok else 'нет'}**;")
    if stats:
        lines.append(f"- К2: РМНК лучше обученной дельты в " + ", ".join(num(x, 2) for x in k2v)
                     + f" раза (медиана по головам; нужно ≥ {g_ru(K2_MIN)}): **{'да' if k2_ok else 'нет'}**;")
    k3 = list(csv.DictReader((REF_RES / "k3.csv").open())) if (REF_RES / "k3.csv").exists() else []
    if k3:
        lines.append("- К3 (d = 128, 1024 токена, маска, вопрос и пример с одним x; текст 24, головы "
                     + ", ".join(map(str, K3_HEADS)) + "): " + "; ".join(
                         f"{RULE_RU[r['rule']]} — выход {r['выход']}, градиенты до "
                         f"{max(float(v) for k, v in r.items() if k not in ('rule', 'heads', 'выход', 'passed') and v != 'nan'):.1e}"
                         f" — {r['passed']}" for r in k3) + ".")
    if k1v is not None and not k1_ok:
        lines += k1_section(chosen_runs("delta"), ref)
    if LOGLOSS:
        lines += first_section(runs, ref) + conv_section(runs)
    lines += ["", "## Опорные значения без обучения (до обучения)", "",
              f"Выбор по среднему риску n/d = 4 на валидации: дельта β = {g_ru(info['delta_beta'])}; Д15 "
              f"λ' = {g_ru(info['dlr1_lam'])}, μ = {g_ru(info['dlr1_mu'])}. На тесте: дельта {num(info['test_mean']['delta'], 5)}, Д15 "
              f"{num(info['test_mean']['dlr1'], 5)}, РМНК {num(info['test_mean']['rls'], 5)}; Д15 / дельта — медиана по головам "
              f"{num(info['ratio_dlr1_delta'])}, Д15 лучше у {100 * info['frac_heads_dlr1_better']:.0f}% голов; доля пути "
              f"s⁰ = {num(info['s0'])}, порог (б) = {num(info['need_share'])}. Запас РМНК (дельта / РМНК) — медиана "
              f"{num(info['room'], 2)}; голов с запасом < 1,5: {info['heads_room_below_1_5']}. Сетка — "
              + ("`results/icl_trained_real/reference_grid.csv` (первый запуск)." if LOGLOSS else "`reference_grid.csv`."), ""]
    if stats:
        lines += ["## Выученные значения против опорных", "",
                  "λ' = λ / β̄ примеров (P = β(λ'I + Σkkᵀ)); у опорного Д15 — λ' и μ из сетки.", "",
                  "| правило | сид | λ | μ | β̄ вопросов | β̄ примеров | λ' | шаг на примерах | скорость |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for rule in RULES:
            for r in runs[rule]:
                lp = None if r["lam"] is None else r["lam"] / r["beta_e"]
                lines.append(f"| {RULE_RU[rule]} | {r['seed']} | {num(r['lam'], 4)} | {num(r['mu'], 2)} | {num(r['beta_q'], 4)} | "
                             f"{num(r['beta_e'])} | {num(lp, 4)} | {num(r['step_e'])} | {g_ru(r['lr'])} |")
        lines += ["", "## Справочно: n/d = 2, кривая по позиции, пары вперемешку", ""]
        nd2 = []
        for a_, b_ in zip(runs["delta"], runs["dlr1"]):
            s2 = head_stats(per_head(raw(a_)["test"], W_ND2), per_head(raw(b_)["test"], W_ND2),
                            per_head(ref["rls_test"], W_ND2), W)
            sh = head_stats(per_head(raw(a_)["shuf"]), per_head(raw(b_)["shuf"]), per_head(ref["rls_shuf"]), W)
            nd2.append((a_["seed"], s2, sh))
        r0 = head_stats(per_head(ref["delta_shuf"]), per_head(ref["dlr1_shuf"]), per_head(ref["rls_shuf"]), W)
        lines += ["| сид | n/d = 2: Д15 / дельта | n/d = 2: доля пути | вперемешку: Д15 / дельта [95% ДИ] | "
                  "вперемешку: доля пути |", "|---|---|---|---|---|"]
        for seed, s2, sh in nd2:
            lines.append(f"| {seed} | {num(s2['ratio'])} | {num(s2['share'])} | {num(sh['ratio'])} "
                         f"[{num(sh['ratio_ci'][0])}; {num(sh['ratio_ci'][1])}] | {num(sh['share'])} |")
        lines.append(f"| без обучения | — | — | {num(r0['ratio'])} [{num(r0['ratio_ci'][0])}; {num(r0['ratio_ci'][1])}] | "
                     f"{num(r0['share'])} |")
        curves = []
        for w in range(NW):
            row = {"pairs": f"{32 * w + 1}–{32 * w + 32}"}
            for rule in RULES:
                row[rule] = float(np.mean([raw(r)["test"][:, w].mean() for r in runs[rule]]))
            row["rls"] = float(ref["rls_test"][:, w].mean())
            row["ratio_median_heads"] = float(np.median([np.median(per_head(raw(b_)["test"], w).mean(1)
                                                                   / per_head(raw(a_)["test"], w).mean(1))
                                                         for a_, b_ in zip(runs["delta"], runs["dlr1"])]))
            curves.append(row)
        write_csv(RES / "curves.csv", curves)
        lines += ["", "Кривая риска по окнам из 32 вопросов (средние по сидам) — `curves.csv`."]
        lines += diag_section(runs)
    mix_rows = mix_section(lines)
    if mix_rows:
        write_csv(RES / "mix.csv", [{**r, "ratio_ci": "", "share_ci": "",
                                     "ratio_lo": r["ratio_ci"][0], "ratio_hi": r["ratio_ci"][1],
                                     "share_lo": r["share_ci"][0], "share_hi": r["share_ci"][1]} for r in mix_rows])
    allruns = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))]
    lines += ["", "## Сетка скоростей обучения (сид 42, риск на валидации)", "",
              "| часть | правило | " + " | ".join(g_ru(lr) for lr in (LR_LO,) + LRS + (LR_HI,)) + " | выбрана |",
              "|---|---|" + "---|" * (len(LRS) + 3)]
    for key, c in sorted(load_choice().items()):
        part, rule = key.split("/")
        lines.append(f"| {'смесь форм' if part == 'mix' else 'РК-В'} | {RULE_RU[rule]} | "
                     + " | ".join(num(c["val"].get(f"{lr:g}"), 5) for lr in (LR_LO,) + LRS + (LR_HI,))
                     + f" | {'—' if c['lr'] is None else g_ru(c['lr'])} |")
    lines += ["", "## Пилот: число шагов" + (" (первый запуск, в перезапуске не повторялся)" if LOGLOSS else ""), "",
              "Дельта, сид 42, скорость 3·10⁻³; шаги удваиваются, если за последние 20% шагов валидационный риск упал "
              "больше чем на 2%.", "", "| шагов | риск на 80% | риск в конце | падение | время обучения, с |",
              "|---|---|---|---|---|"]
    for h in sinfo["history"]:
        lines.append(f"| {h['steps']} | {num(h['risk80'], 5)} | {num(h['risk100'], 5)} | {num(100 * h['drop'], 2)}% | "
                     f"{h['train_sec']:.0f} |")
    lines += ["", f"Зафиксировано {steps} шагов, батч {sinfo['batch']}. Шаг обучения: "
              + ", ".join(f"{RULE_RU[k]} {1000 * v:.0f} мс" for k, v in sinfo["sec_per_step"].items())
              + f"; оценка счёта {num(sinfo['estimate_hours'], 1)} ч.", "",
              "## Отступления от плана и решения, которых в плане нет", ""] + [f"- {d}" for d in DECISIONS
                                                                              + (DECISIONS_LOG if LOGLOSS else ())]
    ok_runs = [r for r in allruns if not r["failed"]]
    lines += ["", "## Время и память", "",
              f"Прогонов {len(allruns)} (сбоев {len(allruns) - len(ok_runs)}), счёт "
              f"{num(sum(r['total_sec'] for r in allruns) / 3600, 2)} ч; опорные значения — "
              + ("из первого запуска" if LOGLOSS else f"{info['sec']:.0f} с") + "; пик "
              f"видеопамяти (зарезервировано) {num(max((r['peak_reserved_gb'] for r in allruns), default=0), 2)} ГБ.", "",
              "| часть | правило | прогонов | среднее время обучения, с | пик видеопамяти, ГБ |", "|---|---|---|---|---|"]
    for part in (False, True):
        for rule in RULES:
            rs = [r for r in ok_runs if r["mix"] == part and r["rule"] == rule]
            if rs:
                lines.append(f"| {'смесь форм' if part else 'РК-В'} | {RULE_RU[rule]} | {len(rs)} | "
                             f"{st.mean(r['train_sec'] for r in rs):.0f} | {num(max(r['peak_reserved_gb'] for r in rs), 2)} |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    add_experiments(allruns, info)


def k1_section(runs_delta: list[dict], ref: dict) -> list[str]:
    """Разбор невыполненного К1: отношение «обученная дельта / опорная дельта» по головам, по третям голов по риску
    опорной дельты (лёгкие → трудные), средние риски и выученная β."""
    r0 = per_head(ref["delta_test"]).mean(1)
    grp = np.digitize(r0, np.quantile(r0, [1 / 3, 2 / 3]))
    out = ["", "## Разбор К1", "",
           "Отношение «обученная дельта / опорная дельта без обучения» по головам; трети голов — по риску опорной дельты "
           f"(медианы {num(float(np.median(r0[grp == 0])), 4)} / {num(float(np.median(r0[grp == 1])), 4)} / "
           f"{num(float(np.median(r0[grp == 2])), 4)}).", "",
           "| сид | средний риск: обученная / опора | медиана отношения | 10% / 90% | голов хуже опоры | "
           "медиана по третям: лёгкие / средние / трудные | β̄ примеров |", "|---|---|---|---|---|---|---|"]
    for r in runs_delta:
        q = per_head(raw(r)["test"]).mean(1) / r0
        out.append(f"| {r['seed']} | {num(float(per_head(raw(r)['test']).mean()), 5)} / {num(float(r0.mean()), 5)} | "
                   f"{num(float(np.median(q)))} | {num(float(np.quantile(q, .1)))} / {num(float(np.quantile(q, .9)))} | "
                   f"{100 * np.mean(q > 1):.0f}% | " + " / ".join(num(float(np.median(q[grp == g]))) for g in range(3))
                   + f" | {num(r['beta_e'])} |")
    if not LOGLOSS:
        out += ["", "Проверка по весам сида 42 (отдельный скрипт вне репозитория): выход слоя совпадает с точной дельтой на его ключах и β, а разница с опорой — от β."]
    return out


def first_section(runs: dict, ref: dict) -> list[str]:
    """Перезапуск: сравнение обученной дельты с первым запуском (потери — средний квадрат ошибки) — средний риск, К1 по
    головам и по третям голов по риску опорной дельты, выученное β."""
    first = chosen_runs("delta", res=REF_RES)
    out = ["", "## Сравнение с первым запуском", ""]
    if first is None or runs["delta"] is None:
        return out + ["Не посчитано: прогоны дельты не готовы."]
    r0 = per_head(ref["delta_test"]).mean(1)
    grp = np.digitize(r0, np.quantile(r0, [1 / 3, 2 / 3]))
    out += ["Обученная дельта с выбранной скоростью; первый запуск — потери «средний квадрат ошибки по батчу», перезапуск — "
            "«среднее ln MSE последовательности». Отношение — «обученная / опорная дельта без обучения (β = 0,5)» по "
            "головам, его медиана — К1 (предел 1,2); трети голов — по риску опорной дельты (медианы "
            f"{num(float(np.median(r0[grp == 0])), 4)} / {num(float(np.median(r0[grp == 1])), 4)} / "
            f"{num(float(np.median(r0[grp == 2])), 4)}).", "",
            "| потери | сид | скорость | средний риск | К1: медиана отношения | медиана по третям: лёгкие / средние / "
            "трудные | голов хуже опоры | β̄ примеров |", "|---|---|---|---|---|---|---|---|"]
    out.append(f"| опора без обучения | — | — | {num(float(r0.mean()), 5)} | 1 | 1 / 1 / 1 | — | 0,5 |")
    for label, rs, data in (("средний квадрат", first, REF_DATA), ("ln MSE", runs["delta"], DATA)):
        for r in rs:
            rh = per_head(raw(r, data)["test"]).mean(1)
            q = rh / r0
            out.append(f"| {label} | {r['seed']} | {g_ru(r['lr'])} | {num(float(rh.mean()), 5)} | {num(float(np.median(q)))} | "
                       + " / ".join(num(float(np.median(q[grp == g]))) for g in range(3))
                       + f" | {100 * np.mean(q > 1):.0f}% | {num(r['beta_e'])} |")
    return out


def conv_section(runs: dict) -> list[str]:
    """Справочно: сходимость — падение валидационного риска за последние 20% шагов у выбранных прогонов."""
    rows = []
    for mix in (False, True):
        for rule in RULES:
            for r in (runs[rule] if not mix else chosen_runs(rule, mix=True)) or []:
                c = r["val_curve"]
                r80, r100 = c[str(int(0.8 * r["steps"]))], c[str(r["steps"])]
                rows.append(f"| {'смесь форм' if mix else 'РК-В'} | {RULE_RU[rule]} | {r['seed']} | {num(r80, 5)} | "
                            f"{num(r100, 5)} | {num(100 * (r80 - r100) / r80, 2)}% |")
    if not rows:
        return []
    return ["", "## Сходимость (справочно)", "",
            "Падение валидационного риска за последние 20% шагов у прогонов с выбранной скоростью (у пилота порог "
            "удвоения шагов — 2%).", "",
            "| часть | правило | сид | риск на 80% шагов | риск в конце | падение |", "|---|---|---|---|---|---|"] + rows


def diag_section(runs: dict) -> list[str]:
    """Диагностики голов из РК-А (средние по текстам) против выигрыша обученного Д15: ранговая корреляция Спирмена."""
    from scipy.stats import spearmanr
    f = ROOT / "results/icl_regression/real_deltanet-340m_heads.csv"
    if not f.exists():
        return []
    dg = {(int(r["layer"]), int(r["head"])): r for r in csv.DictReader(f.open()) if r["order"] == "исходный порядок"}
    lr = np.median(np.stack([np.log(per_head(raw(b_)["test"]).mean(1) / per_head(raw(a_)["test"]).mean(1))
                             for a_, b_ in zip(runs["delta"], runs["dlr1"])]), axis=0)          # [192]
    names = {"mean_share": "доля общей составляющей", "axial": "осевость", "conc1": "концентрация в 1 направлении",
             "conc4": "концентрация в 4 направлениях", "kappa": "κ"}
    out = ["", "Диагностики голов (РК-А, по всему тексту) против ln(Д15 / дельта) обученных слоёв (медиана по сидам), "
           "ранговая корреляция Спирмена по 192 головам:", "", "| диагностика | ρ | p |", "|---|---|---|"]
    for k, ru in names.items():
        x = [float(dg[(h // 8, h % 8)][k]) for h in range(N_HEADS)]
        rho, p = spearmanr(x, lr)
        out.append(f"| {ru} | {num(float(rho), 2)} | {p:.1e} |")
    return out


def add_experiments(allruns: list[dict], info: dict):
    """По строке в results/experiments.csv на прогон и строка опорных значений."""
    path = ROOT / "results/experiments.csv"
    have = {r["run_id"] for r in csv.DictReader(path.open())}
    n_new = 0
    model = "обученный слой: 1 слой, 1 голова, d_k = {d}, d_v = 64, d_model = 128; вопросы только читают; ключ и запрос только из x"
    stage = "РК-В, перезапуск с потерями ln MSE" if LOGLOSS else "РК-В"
    if LOGLOSS:
        model += "; потери — среднее ln MSE последовательности"
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if not LOGLOSS and "rkv-reference" not in have:
            w.writerow([info["date"], "rkv-reference", "РК-В", "правила без обучения, k = q = x", "—",
                        "дельта / Д15 / точный РМНК", 0, "DeltaNet 340M, 192 головы; n/d = 4, σ² = 0,01",
                        f"{info['test_mean']['delta']:.6f}", f"{info['test_mean']['dlr1']:.6f}",
                        f"{info['test_mean']['rls']:.6f}",
                        f"M1 = дельта (β = {info['delta_beta']:g}), M2 = Д15 (λ' = {info['dlr1_lam']:g}, μ = {info['dlr1_mu']:g}), "
                        f"M3 = РМНК (λ = σ²): риск n/d = 4 на тесте (3072); s⁰ = {info['s0']:.4f}, порог (б) {info['need_share']:.4f}"])
            n_new += 1
        for r in allruns:
            rid = f"{PREFIX}-{r['name']}"
            if rid in have:
                continue
            note = (f"скорость {r['lr']:g}; сид {r['seed']}; {r['steps']} шагов; батч {r['batch']}; "
                    f"{r.get('train_sec', 0):.0f} с; память правила {r['memory']}")
            if r["failed"]:
                note += f"; сбой: {r['failed']}"
            else:
                note += (("" if r["lam"] is None else f"; λ {r['lam']:.4g}") + ("" if r["mu"] is None else f"; μ {r['mu']:.4g}")
                         + f"; β вопросов {r['beta_q']:.4f}, примеров {r['beta_e']:.3f}")
            if r["mix"]:
                if not r["failed"]:
                    note = ("M1 = средний по семействам риск на тесте n/d = 10 (3 × 2048), M2 = риск на валидации (3 × 512); "
                            + ", ".join(f"{icl.FAMILY_RU[k]} {v:.5f}" for k, v in r["test_risk"].items()) + "; " + note)
                m1 = "" if r["failed"] else f"{st.mean(r['test_risk'].values()):.6f}"
                w.writerow([r["date"], rid, f"{stage}, контроль «смесь форм»", model.format(d=32), "—", RULE_RU[r["rule"]], 0,
                            "смесь трёх семейств РК-Б; n/d = 10, σ² = 0,01", m1,
                            "" if r["failed"] else f"{r['val_risk']:.6f}", "", note])
            else:
                if not r["failed"]:
                    note = ("M1 = риск на тесте n/d = 4 (3072), M2 = риск на валидации (768), M3 = риск на тесте n/d = 2; "
                            f"вперемешку {r['test_risk']['shuf']:.5f}; " + note)
                w.writerow([r["date"], rid, stage, model.format(d=D), "—", RULE_RU[r["rule"]], 0,
                            "DeltaNet 340M, 192 головы; n/d = 4, σ² = 0,01",
                            "" if r["failed"] else f"{r['test_risk']['test']:.6f}",
                            "" if r["failed"] else f"{r['val_risk']:.6f}",
                            "" if r["failed"] else f"{r['test_risk_nd2']:.5f}", note])
            n_new += 1
    print(f"\nстрок добавлено в results/experiments.csv: {n_new}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("reference", "pilot", "grid", "seeds", "k1check", "mix", "report"))
    ap.add_argument("--rules", nargs="+", default=None, choices=RULES, help="grid и seeds: delta, затем dlr1")
    ap.add_argument("--batch", type=int, default=64, choices=(32, 64), help="только pilot: батч (по плану 32, если > 4 ч)")
    ap.add_argument("--logloss", action="store_true",
                    help="перезапуск с потерями «среднее ln MSE последовательности»: results/icl_trained_real_log, "
                         "data/icl_trained_real_log, строки rkv2; пилот и опорные значения — из первого запуска")
    a = ap.parse_args()
    configure(a.logloss)
    {"reference": reference, "pilot": pilot, "grid": grid, "seeds": seeds, "k1check": k1check, "mix": mix,
     "report": report}[a.mode](a)
