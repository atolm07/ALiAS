"""Этап ЯМ2: малая языковая модель на PG-19 — структура по форме ключей, обучаемый множитель шага, своя скорость
обучения, три сида.

  PYTHONPATH=src .venv/bin/python scripts/lm_small2.py data      # отложенные книги: третья часть train, в обучение не входила
  PYTHONPATH=src .venv/bin/python scripts/lm_small2.py pilot     # скорость, видеопамять и стартовый шаг вариантов
  PYTHONPATH=src .venv/bin/python scripts/lm_small2.py all       # весь счёт по порядку; повторный запуск продолжает с места остановки
  PYTHONPATH=src .venv/bin/python scripts/lm_small2.py report    # таблицы и критерий
  PYTHONPATH=src .venv/bin/python scripts/lm_small2.py train diag_sfm --seed 42 --lr 4e-3              # один прогон
  PYTHONPATH=src .venv/bin/python scripts/lm_small2.py train delta --lr 8e-3 --steps 1000 --tag lrp   # короткий прогон

Модель, обучающие тексты, расписание и оценка — те же, что на этапе ЯМ (`scripts/lm_small.py`). Отличия этапа:
  * кандидаты — `diag_sfm` (диагональ) и `dlr1_sfm` (диагональ + ранг 1 по среднему ключу): шаг от нагрузки с
    забыванием и обучаемым множителем шага μ на голову, шаг μβg/(1 + μβg); старт μ₀ — свой у структуры (6 и 9): при нём
    установившийся шаг необученной модели близок к шагу дельты. Критерий считается для каждого кандидата; кандидатов
    два, поэтому доверительный интервал в критерии — уровня 97,5% (поправка Бонферрони);
  * скорость обучения — своя у каждого варианта: короткие прогоны по сетке, выбор по потерям на валидации, расширение
    сетки, если лучшая скорость на краю (`exactcache.lm.next_lr`);
  * три сида; сравнение — по потерям, усреднённым по сидам, парно по тем же токенам;
  * итог считается на отложенных книгах — третьей части train PG-19, которой не было в обучении; test — для сравнения
    с этапом ЯМ;
  * дополнительно, вне критерия: кандидаты между собой и прогоны этапа ЯМ на отложенных книгах.
Прогоны идут по одному. Прогон дельты с теми же шагами, скоростью и сидом, что на этапе ЯМ, не пересчитывается: берутся
его веса, считается только оценка.
"""
import argparse
import csv
import datetime
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lm_small as base
from exactcache.lm import (RULES, SmallLM, bigram_keys, book_sums, criterion_ym2, lookup_counts, loss_backward, n_params,
                           next_lr, rel_diff_books, repeat_mask, token_losses)

ROOT, DATA = base.ROOT, base.DATA
RES, RUNS, LOGS = ROOT / "results/lm_small2", DATA / "runs", DATA / "logs"
HELD_PART = "data/train-00002-of-00023-8e4dd6b70d51dfcf.parquet"   # третья часть train: в обучении первые две
CONTROL, CANDIDATES, EXTRA = "delta", ("diag_sfm", "dlr1_sfm"), ()    # EXTRA — варианты вне критерия, один сид
VARIANTS = (CONTROL,) + CANDIDATES + EXTRA
SEEDS = (42, 43, 44)
MU0 = {"diag_sfm": 6.0, "dlr1_sfm": 9.0}            # старт множителя шага: установившийся шаг необученной модели ≈ шагу дельты
LEVEL = 1 - 0.05 / len(CANDIDATES)                  # уровень ДИ в критерии: поправка Бонферрони на число кандидатов
STEPS = 6000                                        # как на этапе ЯМ
LR_GRID, LR_LO, LR_HI = (2e-3, 4e-3, 8e-3), 1e-3, 1.6e-2   # сетка и пределы её расширения
NEED_M1, NEED_M2, NEED_M2_SEED = -0.01, 0.002, 0.005        # критерий: М1 ≤ −1%; М2 ≤ +0,2% и ≤ +0,5% на каждом сиде
REFS = (("delta", 4e-3), ("diag_sf", 4e-3), ("dlr1_sf", 4e-3))   # прогоны этапа ЯМ (сид 42): оценка на отложенных книгах
DUP_SHARE = 0.2                                     # книга считается уже известной по обучению, если доля новых пар
#                                                     в ней меньше этой части медианы по книгам
SPLITS = ("val", "test", "held")
SPLIT_NAME = {"val": "валидация", "test": "test", "held": "отложенные книги"}
NAME = {**base.NAME, "diag_sfm": "диагональ + шаг от нагрузки с обучаемым множителем, с забыванием",
        "dlr1_sfm": "диагональ + ранг 1 + шаг от нагрузки с обучаемым множителем, с забыванием",
        "diag_f": "диагональ, только направление, с забыванием"}
M1, M2 = "повторы с редкой парой (М1)", "все токены (М2)"
EVAL_LIMIT = 0                                      # проба: столько первых окон каждого набора (0 — все)


def cfg():
    f = RES / "config.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_cfg(**kw):
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "config.json").write_text(json.dumps({**cfg(), **kw}, ensure_ascii=False, indent=1))


def eval_set(split):
    ev = base.eval_set(split)
    return {k: v[:EVAL_LIMIT] for k, v in ev.items()} if EVAL_LIMIT else ev


def model_for(rule):
    return SmallLM(rule, vocab=base.VOCAB, **base.MODEL, mu0=MU0.get(rule, 1.0))


def run_json(name):
    """Итог прогона этапа; None, если его ещё нет."""
    f = RES / "runs" / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


# ---------------------------------------------------------------------------------------------------------------------
# Данные: отложенные книги
# ---------------------------------------------------------------------------------------------------------------------

def data(a):
    """Отложенный набор: книги третьей части train. Окна, разметка слов-повторов и счётчик пар — как у val и test."""
    from transformers import AutoTokenizer
    from exactcache.models import MODELS
    log = base.log_to(DATA / "log.txt")
    if (DATA / f"held_{base.EV}_windows.npy").exists():
        log("отложенные книги: набор уже собран")
        return
    tok = AutoTokenizer.from_pretrained(MODELS[base.TOKENIZER].repo, revision=MODELS[base.TOKENIZER].revision)
    assert len(tok) == base.VOCAB
    keys, counts = np.load(DATA / "bigram_keys.npy"), np.load(DATA / "bigram_counts.npy")
    books = base.book_tokens(HELD_PART, tok, log)
    # Книга, которая есть и в обучении (другое издание), видна по доле пар, не встречавшихся в обучающих текстах
    novel = np.array([float((lookup_counts(keys, counts, bigram_keys(ids, base.VOCAB)) == 0).mean()) for ids in books])
    cut = DUP_SHARE * float(np.median(novel))
    keep = novel >= cut
    log(f"отложенные книги: доля новых пар в книге — медиана {np.median(novel):.3%}, 5-й и 95-й процентили "
        f"{np.percentile(novel, 5):.3%} и {np.percentile(novel, 95):.3%}; ниже {cut:.3%} — {int((~keep).sum())} книг, исключены")
    wins, owner = base.eval_windows([b for b, k in zip(books, keep) if k])
    rep = repeat_mask(wins, base.VOCAB)
    cnt = lookup_counts(keys, counts, bigram_keys(wins, base.VOCAB))
    for name, arr in (("windows", wins), ("book", owner), ("repeat", rep), ("bcount", cnt)):
        np.save(DATA / f"held_{base.EV}_{name}.npy", arr)
    rare = rep & (cnt <= base.RARE_MAX)
    per_book = np.bincount(owner, weights=rare.sum(1), minlength=int(owner.max()) + 1)
    share = per_book / per_book.sum()
    stats = dict(part=HELD_PART, books_in_part=len(books), books_excluded=int((~keep).sum()), novel_share_median=float(np.median(novel)),
                 novel_share_cut=cut, books=int(len(np.unique(owner))), windows=int(len(wins)), tokens=int(rep.size),
                 repeat=float(rep.mean()), repeat_rare=float(rare.mean()), repeat_rare_tokens=int(rare.sum()),
                 repeat_rare_top_book_share=float(share.max()), repeat_rare_effective_books=float(1 / (share ** 2).sum()),
                 repeat_rare_by_pos={f"{lo}–{hi}": int(rare[:, lo:hi].sum()) for lo, hi in zip(base.POS_BINS, base.POS_BINS[1:])})
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "data_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    log(f"отложенные книги: {stats['windows']} окон из {stats['books']} книг; повторов {rep.mean():.1%}, с редкой парой "
        f"(≤ {base.RARE_MAX}) {rare.mean():.2%} — {int(rare.sum())} токенов; на одну книгу не больше {share.max():.1%} из них, "
        f"эффективное число книг {stats['repeat_rare_effective_books']:.0f}")


# ---------------------------------------------------------------------------------------------------------------------
# Замер, обучение и оценка
# ---------------------------------------------------------------------------------------------------------------------

def pilot(a):
    """Скорость и пик видеопамяти вариантов этапа на полном размере; шаг записи необученной модели по месту в окне."""
    log = base.log_to(LOGS / "ym2_pilot.log")
    secs, peaks, start = {}, {}, {}
    val = eval_set("val")["windows"]
    for rule in VARIANTS:
        torch.manual_seed(42)
        model = model_for(rule).cuda()
        w = base.write_stats(model, val)
        L = base.MODEL["n_layers"]
        start[rule] = {key: [round(float(np.mean([w[f"{key}{i}"][j] for i in range(L)])), 4) for j in range(len(base.POS_BINS) - 1)]
                       for key in ("beta", "step", "unorm")}
        opt = base.make_opt(model, 1e-3)
        torch.cuda.reset_peak_memory_stats()
        for s, x in enumerate(base.batches(42, 40)):
            if s == 10:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = loss_backward(model, x)
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.CLIP)
            opt.step()
        torch.cuda.synchronize()
        sec = (time.perf_counter() - t0) / 30
        ok = all(torch.isfinite(p).all().item() for p in model.parameters())
        secs[rule], peaks[rule] = sec, torch.cuda.max_memory_reserved() / 2 ** 30
        log(f"{rule}: {n_params(model) / 1e6:.2f} млн параметров; {sec:.3f} с на шаг, {STEPS} шагов за {sec * STEPS / 60:.0f} мин; "
            f"потери после 40 шагов {loss:.2f}; пик видеопамяти {peaks[rule]:.2f} ГБ; веса конечны: {'да' if ok else 'НЕТ'}; "
            f"необученная модель, позиции {base.POS_BINS}: β {start[rule]['beta']}, шаг {start[rule]['step']}, ‖u‖² {start[rule]['unorm']}")
        assert ok, f"{rule}: веса не конечны"
        del model, opt
        torch.cuda.empty_cache()
    save_cfg(sec_per_step={k: round(v, 4) for k, v in secs.items()}, peak_gb={k: round(v, 2) for k, v in peaks.items()},
             untrained_write=start, mu0=MU0)
    if max(peaks.values()) > base.PEAK_GB:
        raise SystemExit(f"пик видеопамяти {max(peaks.values()):.2f} ГБ выше {base.PEAK_GB} ГБ — прогоны не запускать")


def train(a):
    """Один прогон: обучение (или веса прогона этапа ЯМ с тем же именем), оценка, итог в `results/lm_small2/runs/`."""
    steps = a.steps or STEPS
    name = base.run_name(a.variant, steps, a.lr, a.seed, a.tag)
    out = RES / "runs" / f"{name}.json"
    log = base.log_to(LOGS / f"{name}.log")
    if out.exists():
        log(f"{name}: уже посчитан")
        return
    run_dir, old = RUNS / name, base.RES / "runs" / f"{name}.json"
    ckpt = DATA / "runs" / name / "model.pt"
    torch.manual_seed(a.seed)
    model = model_for(a.variant).cuda()
    if old.exists() and ckpt.exists():                      # прогон этапа ЯМ: то же обучение, считается только оценка
        res = json.loads(old.read_text())
        assert not res["failed"], name
        model.load_state_dict(torch.load(ckpt))
        res["reused"] = "ЯМ"
        log(f"{name}: веса прогона этапа ЯМ, обучение не повторяется")
    else:
        log(f"{name}: старт, {n_params(model) / 1e6:.2f} млн параметров, {steps * base.BATCH * base.SEQ / 1e6:.0f} млн токенов")
        res = dict(name=name, rule=a.variant, steps=steps, lr=a.lr, seed=a.seed, tag=a.tag, model=base.MODEL,
                   params=n_params(model), tokens=steps * base.BATCH * base.SEQ, reused="")
        torch.cuda.reset_peak_memory_stats()
        try:
            sec, last = base.fit(model, steps, a.lr, a.seed, lambda s: log(f"{name}: {s}"))
        except RuntimeError as e:
            res.update(train_sec=0.0, failed=str(e)[:200])
            log(f"{name}: прогон не удался — {res['failed']}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            return
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), run_dir / "model.pt")
        res.update(train_sec=round(sec, 1), train_loss=last, peak_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), failed="")
    res.update(mu0=MU0[a.variant] if model.mix[0].learn_mu else None, **model.rule_params())
    run_dir.mkdir(parents=True, exist_ok=True)
    for split in ("val",) if a.tag else SPLITS:             # короткие прогоны выбора скорости считают только валидацию
        ev, f = eval_set(split), run_dir / f"{split}_loss.npy"
        if f.exists():
            loss = np.load(f)
        else:
            loss = token_losses(model, ev["windows"])
            np.save(f, loss)
        assert loss.shape == ev["repeat"].shape, (split, loss.shape)
        res[split] = base.metrics(loss, ev)
    res["write"] = base.write_stats(model, eval_set("val")["windows"])
    v = res["val"]
    log(f"{name}: готово; валидация: все {v['all']:.4f}, повторы с редкой парой {v['repeat_rare']:.4f}, "
        f"все повторы {v['repeat_any']:.4f}, остальные {v['other']:.4f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# Порядок счёта
# ---------------------------------------------------------------------------------------------------------------------

def short_vals(rule, lr_steps):
    """Потери на валидации у коротких прогонов варианта: скорость → потери (nan — прогон разошёлся). Короткие прогоны
    дельты этапа ЯМ (те же шаги, сид и код) берутся как есть."""
    val = {}
    for d in (base.RES / "runs", RES / "runs"):
        for f in sorted(d.glob(f"{rule}-L{base.MODEL['n_layers']}-d{base.MODEL['d_model']}-st{lr_steps}-lr*-s42-{base.LR_TAG}.json")):
            r = json.loads(f.read_text())
            val[r["lr"]] = math.nan if r["failed"] else r["val"]["all"]
    return val


def picked(a):
    """Выбор скорости обучения: вариант → (что досчитать, выбранная скорость, на краю ли). Скорость из `lr_override`
    в config.json (замена после разошедшегося основного прогона) важнее выбора по коротким прогонам."""
    over = cfg().get("lr_override", {})
    out = {}
    for rule in VARIANTS:
        todo, best, edge = next_lr(short_vals(rule, a.lr_steps), LR_GRID, LR_LO, LR_HI)
        out[rule] = (todo, over.get(rule, best), edge)
    return out


def pending(a):
    """Что осталось посчитать, по порядку: короткие прогоны выбора скорости; основные прогоны (сиды по очереди, в каждом —
    дельта, затем кандидаты); варианты вне критерия; прогоны этапа ЯМ на отложенных книгах."""
    pick = picked(a)
    jobs = [dict(variant=rule, seed=42, lr=lr, steps=a.lr_steps, tag=base.LR_TAG) for rule in VARIANTS for lr in pick[rule][0]]
    if jobs:
        return jobs
    if any(lr is None for _, lr, _ in pick.values()):
        raise SystemExit("у варианта разошлись все короткие прогоны — скорость обучения не выбрана")
    steps = a.steps or STEPS
    main = [(rule, seed) for seed in a.seeds for rule in (CONTROL,) + CANDIDATES] + [(rule, a.seeds[0]) for rule in EXTRA]
    jobs = [dict(variant=rule, seed=seed, lr=pick[rule][1], steps=steps, tag="") for rule, seed in main]
    jobs += [dict(variant=rule, seed=42, lr=lr, steps=STEPS, tag="") for rule, lr in REFS
             if (base.RES / "runs" / f"{base.run_name(rule, STEPS, lr, 42)}.json").exists()]
    return [j for j in jobs if run_json(base.run_name(j["variant"], j["steps"], j["lr"], j["seed"], j["tag"])) is None]


def first_seed_check(a):
    """После первого сида: может ли критерий ещё быть выполнен хотя бы одним кандидатом. Возвращает (может, пояснение)."""
    pick, steps, seed = picked(a), a.steps or STEPS, a.seeds[0]
    ev = eval_set("held")
    rare = ev["repeat"] & (ev["bcount"] <= base.RARE_MAX)
    masks = ((M1, rare), (M2, np.ones_like(rare)))

    def sums(rule):
        loss = np.load(RUNS / base.run_name(rule, steps, pick[rule][1], seed) / "held_loss.npy")
        return {w: book_sums(loss, m, ev["book"]) for w, m in masks}

    sb, ok, why = sums(CONTROL), False, []
    for rule in CANDIDATES:
        sa = sums(rule)
        d = {w: rel_diff_books(sa[w], sb[w])[0] for w, _ in masks}
        can = d[M1] < 0 and d[M2] <= NEED_M2_SEED
        ok |= can
        why.append(f"{rule}: М1 {d[M1]:+.2%}, М2 {d[M2]:+.2%} — {'может' if can else 'не может'}")
    return ok, f"сид {seed}, отложенные книги (нужно: М1 ниже нуля, М2 не выше {NEED_M2_SEED:+.1%}): " + "; ".join(why)


def run_all(a):
    """Весь счёт этапа по порядку, каждый прогон — отдельным процессом. Повторный запуск продолжает с места остановки."""
    log = base.log_to(LOGS / "ym2_all.log")
    assert (DATA / f"held_{base.EV}_windows.npy").exists(), "сначала data: отложенные книги не собраны"
    steps, checked = a.steps or STEPS, False
    while True:
        jobs = pending(a)
        pick = picked(a)
        if all(not todo and lr is not None for todo, lr, _ in pick.values()):
            save_cfg(lr={r: lr for r, (_, lr, _) in pick.items()}, lr_on_edge={r: bool(e) for r, (_, _, e) in pick.items()},
                     lr_val={r: {f"{lr:g}": (None if math.isnan(v) else round(v, 4)) for lr, v in sorted(short_vals(r, a.lr_steps).items())}
                             for r in VARIANTS})
        if not jobs:
            break
        j = jobs[0]
        first = [run_json(base.run_name(rule, steps, pick[rule][1], a.seeds[0])) for rule in (CONTROL,) + CANDIDATES] if not j["tag"] else []
        if first and all(first) and (j["seed"] != a.seeds[0] or j["variant"] in EXTRA) and not a.no_stop and not checked:
            ok, why = first_seed_check(a)
            checked = True
            log(("критерий ещё может быть выполнен: " if ok else "КРИТЕРИЙ УЖЕ НЕ МОЖЕТ БЫТЬ ВЫПОЛНЕН: ") + why)
            if not ok:
                save_cfg(stopped_after_first_seed=why)
                log("остановка по протоколу этапа: остальные сиды не считаются до решения; отчёт — report")
                break
        name = base.run_name(j["variant"], j["steps"], j["lr"], j["seed"], j["tag"])
        log(f"запуск: {name}; в очереди ещё {len(jobs) - 1}")
        cmd = [sys.executable, str(Path(__file__).resolve()), "train", j["variant"], "--seed", str(j["seed"]), "--lr", repr(j["lr"]),
               "--steps", str(j["steps"]), "--tag", j["tag"]] + (["--sandbox", str(a.sandbox)] if a.sandbox else []) \
            + (["--eval-limit", str(EVAL_LIMIT)] if EVAL_LIMIT else [])
        code = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}).returncode
        r = run_json(name)
        if code != 0 or r is None:
            raise SystemExit(f"{name}: прогон завершился с ошибкой (код {code}) — остановка")
        if r["failed"] and not j["tag"]:
            raise SystemExit(f"{name}: основной прогон разошёлся ({r['failed']}). По протоколу этапа вариант пересчитывается на следующей "
                             "по валидации скорости: записать её в lr_override в config.json и запустить all снова")
    report(a)


# ---------------------------------------------------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------------------------------------------------

def masks_for(ev):
    rare = ev["repeat"] & (ev["bcount"] <= base.RARE_MAX)
    out = {M1: rare, M2: np.ones_like(rare), "все повторы": ev["repeat"], "остальные": ~ev["repeat"]}
    for lo, hi in zip(base.POS_BINS, base.POS_BINS[1:]):
        for label, src in (("повторы с редкой парой", rare), ("все токены", np.ones_like(rare))):
            m = np.zeros_like(rare)
            m[:, lo:hi] = src[:, lo:hi]
            out[f"{label}, позиции {lo}–{hi}"] = m
    return out


def report(a):
    steps = a.steps or STEPS
    runs = [json.loads(p.read_text()) for p in sorted((RES / "runs").glob("*.json"))]
    short = [r for r in runs if r["tag"]]
    done = [r for r in runs if not r["tag"] and not r["failed"]]
    pick = picked(a)
    lr_rows = [dict(rule=rule, lr=lr, val_all=("" if math.isnan(v) else round(v, 4)), picked=int(lr == pick[rule][1]),
                    source="ЯМ" if not any(s["rule"] == rule and s["lr"] == lr for s in short) else "ЯМ2")
               for rule in VARIANTS for lr, v in sorted(short_vals(rule, a.lr_steps).items())]
    if lr_rows:
        base.write_csv(RES / "lr_pick.csv", lr_rows)
        print("выбор скорости обучения (короткие прогоны, потери на валидации; * — выбрана):")
        for rule in VARIANTS:
            print(f"  {rule:9s} " + "  ".join(f"{r['lr']:g}: {r['val_all']}{'*' if r['picked'] else ''}" for r in lr_rows if r["rule"] == rule)
                  + ("   НА КРАЮ СЕТКИ" if pick[rule][2] else "") + ("" if not pick[rule][0] else f"   не посчитаны: {pick[rule][0]}"))
    if not done:
        print("законченных основных прогонов нет")
        return
    keys = ("all", "repeat_rare", "repeat_any", "other")
    rows = [dict(rule=r["rule"], name=NAME[r["rule"]], seed=r["seed"], lr=r["lr"], steps=r["steps"], params=r["params"],
                 train_sec=r["train_sec"], reused=r.get("reused", ""),
                 **{f"{s}_{k}": round(r[s][k], 4) for s in ("held", "test", "val") for k in keys},
                 lam=json.dumps(r.get("lam", [])), decay=json.dumps(r.get("decay", [])), mu=json.dumps(r.get("mu", []))) for r in done]
    base.write_csv(RES / "summary.csv", rows)
    print("\nпотери: отложенные книги | test | валидация")
    print("правило     сид  lr      " + " | ".join("все (М2)  редкая пара (М1)  все повторы  остальные" for _ in range(3)))
    for r in done:
        print(f"{r['rule']:10s} {r['seed']:<4d} {r['lr']:<7g} " + " | ".join(
            f"{r[s]['all']:.4f}    {r[s]['repeat_rare']:.4f}            {r[s]['repeat_any']:.4f}       {r[s]['other']:.4f}   "
            for s in ("held", "test", "val")))
    for r in done:
        if r.get("lam"):
            med = lambda xs: " ".join(f"{np.median(x):.2f}" for x in xs)
            print(f"  {r['rule']} сид {r['seed']}: по слоям (медиана по головам) λ {med(r['lam'])}"
                  + (f"; γ {' '.join(f'{np.median(x):.3f}' for x in r['decay'])}" if r.get("decay") else "")
                  + (f"; μ {med(r['mu'])}" if r.get("mu") else ""))
    wrows = [dict(rule=r["rule"], seed=r["seed"], lr=r["lr"], layer=i, quantity=q,
                  **{f"pos_{lo}_{hi}": r["write"][f"{q}{i}"][j] for j, (lo, hi) in enumerate(zip(base.POS_BINS, base.POS_BINS[1:]))})
             for r in done for i in range(base.MODEL["n_layers"]) for q in ("beta", "step", "unorm") if f"{q}{i}" in r["write"]]
    base.write_csv(RES / "write.csv", wrows)

    by = {(r["rule"], r["lr"], r["seed"], r["steps"]): r for r in done}
    main = {rule: {s: by[(rule, pick[rule][1], s, steps)] for s in a.seeds if (rule, pick[rule][1], s, steps) in by}
            for rule in VARIANTS if pick[rule][1] is not None}
    have = lambda rule, s: s in main.get(rule, {})
    pairs = [(rule, s, main[rule][s], main[CONTROL][s]) for rule in CANDIDATES + EXTRA for s in a.seeds if have(rule, s) and have(CONTROL, s)]
    if len(CANDIDATES) == 2:                                # кандидаты между собой: второй против первого
        one, two = CANDIDATES
        pairs += [(f"{two} против {one}", s, main[two][s], main[one][s]) for s in a.seeds if have(one, s) and have(two, s)]
    ref = {rule: by.get((rule, lr, 42, STEPS)) for rule, lr in REFS}
    pairs += [(f"{rule} (этап ЯМ)", 42, ref[rule], ref[CONTROL]) for rule, _ in REFS if rule != CONTROL and ref[rule] and ref.get(CONTROL)]
    labels = list(dict.fromkeys(p[0] for p in pairs))
    crit, exact, strict = [], {}, {}
    for split in SPLITS:
        ev = eval_set(split)
        masks = masks_for(ev)
        sums = {}
        for n in sorted({r["name"] for _, _, x, y in pairs for r in (x, y)}):    # потери прогона читаются один раз
            loss = np.load(RUNS / n / f"{split}_loss.npy")
            sums[n] = {what: book_sums(loss, m, ev["book"]) for what, m in masks.items()}
            del loss
        tokens = {what: int(m.sum()) for what, m in masks.items()}

        def add(label, seed, sa, sb):
            for what in masks:
                d, lo, hi = exact[(split, label, seed, what)] = rel_diff_books(sa[what], sb[what])
                crit.append(dict(split=split, rule=label, seed=seed, metric=what, rel_diff=round(d, 5), ci_lo=round(lo, 5),
                                 ci_hi=round(hi, 5), tokens=tokens[what]))
            if label in CANDIDATES:                         # для критерия: ДИ с поправкой на число кандидатов
                strict[(split, label, seed)] = rel_diff_books(sa[M1], sb[M1], level=LEVEL)

        for label, seed, x, y in pairs:
            add(label, seed, sums[x["name"]], sums[y["name"]])
        for label in labels:                                # потери, усреднённые по сидам: суммы по книгам складываются
            ps = [(x, y) for l_, _, x, y in pairs if l_ == label]
            if len(ps) > 1:
                add(label, "все", {w: sum(sums[x["name"]][w] for x, _ in ps) for w in masks},
                    {w: sum(sums[y["name"]][w] for _, y in ps) for w in masks})
    base.write_csv(RES / "criterion.csv", crit)
    for split in ("held", "test", "val"):
        print(f"\n{SPLIT_NAME[split]}: относительная разность потерь (минус — лучше; без пометки — против дельты), 95% ДИ по книгам")
        for c in crit:
            if c["split"] == split and "позиции" not in c["metric"]:
                print(f"  {c['rule']:28s} сид {str(c['seed']):4s} {c['metric']:28s} {c['rel_diff']:+.2%}  [{c['ci_lo']:+.2%}; {c['ci_hi']:+.2%}]")
    if len(a.seeds) > 1 and all(have(rule, s) for rule in (CONTROL,) + CANDIDATES for s in a.seeds):
        verdicts = {}
        print(f"\nКРИТЕРИЙ (отложенные книги, против {CONTROL}, сиды {', '.join(map(str, a.seeds))}; ДИ для М1 уровня {LEVEL:.1%}"
              + (f" — поправка на число кандидатов ({len(CANDIDATES)})" if len(CANDIDATES) > 1 else "") + "):")
        for rule in CANDIDATES:
            m1 = {"pooled": strict[("held", rule, "все")], "seeds": {s: exact[("held", rule, s, M1)] for s in a.seeds}}
            m2 = {"pooled": exact[("held", rule, "все", M2)], "seeds": {s: exact[("held", rule, s, M2)] for s in a.seeds}}
            v = verdicts[rule] = criterion_ym2(m1, m2, NEED_M1, NEED_M2, NEED_M2_SEED)
            v["m1"], v["m2"] = [round(x, 5) for x in m1["pooled"]], round(m2["pooled"][0], 5)
            print(f"  {rule}:")
            print(f"    условие 1: М1 по усреднённым потерям {m1['pooled'][0]:+.2%} [{m1['pooled'][1]:+.2%}; {m1['pooled'][2]:+.2%}], нужно ≤ {NEED_M1:+.0%} "
                  f"и ДИ ниже нуля; по сидам " + ", ".join(f"{d:+.2%}" for d, _, _ in m1["seeds"].values()) + f", нужно ниже нуля на каждом: "
                  f"{'да' if v['cond1'] else 'нет'}")
            print(f"    условие 2: М2 по усреднённым потерям {m2['pooled'][0]:+.3%}, нужно ≤ {NEED_M2:+.1%}; по сидам "
                  + ", ".join(f"{d:+.3%}" for d, _, _ in m2["seeds"].values()) + f", нужно ≤ {NEED_M2_SEED:+.1%} на каждом: "
                  f"{'да' if v['cond2'] else 'нет'}")
            print(f"    оба условия: {'да' if v['done'] else 'нет'}")
        passed = [rule for rule in CANDIDATES if verdicts[rule]["done"]]
        print(f"  критерий {'ВЫПОЛНЕН: ' + ', '.join(passed) if passed else 'НЕ ВЫПОЛНЕН: оба условия не выполняет ни один кандидат'}")
        for rule in (CONTROL,) + CANDIDATES:
            for k, what in (("all", "М2"), ("repeat_rare", "М1")):
                v = [main[rule][s]["held"][k] for s in a.seeds]
                print(f"  разброс между сидами, {rule}, {what}: " + " ".join(f"{x:.4f}" for x in v) + f"; ст. откл. {np.std(v, ddof=1):.4f}")
        save_cfg(criterion=dict(done=bool(passed), passed=passed, by_rule=verdicts, level=LEVEL),
                 need=dict(m1=NEED_M1, m2=NEED_M2, m2_seed=NEED_M2_SEED), seeds=list(a.seeds))
    else:
        print(f"\nкритерий не считается: основные прогоны готовы не у всех вариантов и сидов ({', '.join(map(str, a.seeds))})")
    path = ROOT / "results/experiments.csv"
    if a.sandbox:
        return
    have = {r["run_id"] for r in csv.DictReader(path.open())}
    with path.open("a", newline="") as f:
        for r in runs:
            rid = f"lm2-{r['name']}"
            if rid in have:
                continue
            if r["failed"]:                                  # разошедшийся прогон: строка без метрик
                csv.writer(f).writerow([datetime.date.today().isoformat(), rid, "ЯМ2", f"lm-L{base.MODEL['n_layers']}-d{base.MODEL['d_model']}",
                                        "—", NAME[r["rule"]], 0, "PG-19, с нуля", "", "", "",
                                        f"прогон не удался: {r['failed']}; lr {r['lr']:g}; сид {r['seed']}; {r['steps']} шагов"])
                continue
            s = "val" if r["tag"] else "held"
            note = (f"M1 = потери на словах-повторах с редкой парой, M2 = потери на всех токенах ({SPLIT_NAME[s]}); lr {r['lr']:g}; "
                    f"сид {r['seed']}; {r['steps']} шагов × {base.BATCH * base.SEQ} токенов"
                    + (f"; μ₀ = {r['mu0']:g}" if r.get("mu0") else "") + ("; короткий прогон выбора скорости обучения" if r["tag"] else "")
                    + (f"; веса прогона этапа {r['reused']}, обучение не повторялось" if r.get("reused") else f"; {r['train_sec']:.0f} с"))
            csv.writer(f).writerow([datetime.date.today().isoformat(), rid, "ЯМ2", f"lm-L{base.MODEL['n_layers']}-d{base.MODEL['d_model']}",
                                    "—", NAME[r["rule"]], 0, "PG-19, с нуля", f"{r[s]['repeat_rare']:.4f}", f"{r[s]['all']:.4f}", "", note])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("data", "pilot", "train", "all", "report"))
    ap.add_argument("variant", nargs="?", choices=RULES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None, help="шагов основного прогона (по умолчанию 6000)")
    ap.add_argument("--lr-steps", type=int, default=base.LR_STEPS, help="шагов короткого прогона выбора скорости")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-stop", action="store_true", help="all: не останавливаться после первого сида")
    ap.add_argument("--sandbox", type=Path, default=None, help="проба: итоги, веса и журналы — в эту папку, не в проект")
    ap.add_argument("--eval-limit", type=int, default=0, help="проба: оценка на первых стольких окнах каждого набора")
    a = ap.parse_args()
    if a.sandbox:
        RES, RUNS, LOGS = a.sandbox / "results", a.sandbox / "runs", a.sandbox / "logs"
    EVAL_LIMIT = a.eval_limit
    torch.backends.cuda.matmul.allow_tf32 = True
    {"data": data, "pilot": pilot, "train": train, "all": run_all, "report": report}[a.mode](a)
