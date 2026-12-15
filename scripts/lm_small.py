"""Этап ЯМ: малая языковая модель с нуля на PG-19, правила записи в память.

  PYTHONPATH=src .venv/bin/python scripts/lm_small.py data                    # токены, окна оценки, счётчик пар
  PYTHONPATH=src .venv/bin/python scripts/lm_small.py pilot                   # скорость и видеопамять → число шагов
  PYTHONPATH=src .venv/bin/python scripts/lm_small.py train delta --lr 2e-3 --steps 1000 --tag lrp   # подбор скорости
  PYTHONPATH=src .venv/bin/python scripts/lm_small.py lrpick                  # лучшая скорость обучения контроля
  PYTHONPATH=src .venv/bin/python scripts/lm_small.py train delta --seed 42   # обучение и оценка одного варианта
  PYTHONPATH=src .venv/bin/python scripts/lm_small.py report
Число шагов (`pilot`) и скорость обучения (`lrpick`) пишутся в `results/lm_small/config.json` до основных прогонов.

Модель — `exactcache.lm.SmallLM`: 6 слоёв, d_model = 256, 4 головы памяти (d_k = 32, d_v = 64, как на этапе ПМ),
словарь токенизатора DeltaNet 340M (32 000). Тексты — PG-19: обучение — первые две части train, выбор скорости
обучения — validation, итог — test. Варианты отличаются только правилом записи; при одном сиде начальные веса и порядок
окон одинаковы. Главная метрика — потери на словах-повторах с редкой парой (`exactcache.lm`), парно по тем же окнам.
Прогоны идут по одному: два процесса на видеокарте замедляют друг друга втрое.
"""
import argparse
import csv
import datetime
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from exactcache.lm import RULES, SmallLM, count_bigrams, bigram_keys, lookup_counts, loss_backward, n_params, repeat_mask, token_losses

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data/lm_small", ROOT / "results/lm_small"
TOKENIZER = "deltanet-340m"
TRAIN_PARTS = ("data/train-00000-of-00023-5263dc4323e881d2.parquet", "data/train-00001-of-00023-2b13c68dbeba63b5.parquet")
VAL_PART = "data/validation-00000-of-00001-0f92e2337f79aeac.parquet"
VOCAB, SEQ, BATCH = 32000, 2048, 16                 # 16 × 2048 = 32 768 токенов на шаг, как на этапе ПМ
MODEL = dict(d_model=256, n_layers=6, n_heads=4, d_k=32, d_v=64)
WINDOWS_PER_BOOK = 64                               # окна оценки на книгу (сид 42), без пересечений
RARE_MAX = 10                                       # редкая пара: не больше стольких вхождений в обучающих токенах
EV = f"w{WINDOWS_PER_BOOK}"                         # метка набора оценки в именах файлов
STEPS_MAX, RUN_MINUTES = 6000, 75                   # бюджет: 6000 шагов, но не дольше 75 минут на прогон (по замеру)
LR_GRID, LR_STEPS, LR_TAG = (1e-3, 2e-3, 4e-3), 1000, "lrp"   # подбор скорости обучения: короткие прогоны контроля
PEAK_GB = 7.3                                       # выше — видеопамять уходит в общую, счёт замедляется в десятки раз
NEED_M1, NEED_M2 = -0.02, 0.005                     # критерий: М1 ниже на 2% (ДИ ниже нуля), М2 не выше на 0,5%
CANDIDATES = ("diag_s", "diag_sf", "dlr1_sf")       # кандидаты критерия (dlr1_sf добавлен 2026-12-10 до основных прогонов)
WD, WARMUP, CLIP, BETAS = 0.1, 0.05, 1.0, (0.9, 0.98)
POS_BINS = (0, 256, 512, 1024, 1536, 2047)          # границы позиций для потерь по месту в окне
NAME = {"delta": "дельта (контроль)", "diag_s": "диагональ + шаг от нагрузки", "dlr1_s": "диагональ + ранг 1 + шаг от нагрузки",
        "diag_sf": "диагональ + шаг от нагрузки, с забыванием", "dlr1_sf": "диагональ + ранг 1 + шаг от нагрузки, с забыванием"}


def cfg():
    f = RES / "config.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_cfg(**kw):
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "config.json").write_text(json.dumps({**cfg(), **kw}, ensure_ascii=False, indent=1))


def log_to(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a")

    def log(msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------------------------------------------------

def book_tokens(part, tok, log):
    """Книги одной части PG-19: массивы [BOS] книга [EOS]."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from exactcache.data import PG19_REPO, PG19_REV
    texts = pq.read_table(hf_hub_download(PG19_REPO, part, repo_type="dataset", revision=PG19_REV),
                          columns=["text"]).to_pydict()["text"]
    out = []
    for i in range(0, len(texts), 32):
        for ids in tok(texts[i:i + 32], add_special_tokens=False)["input_ids"]:
            out.append(np.array([tok.bos_token_id] + ids + [tok.eos_token_id], dtype=np.uint16))
    log(f"{part.split('/')[-1][:20]}: {len(out)} книг, {sum(map(len, out)) / 1e6:.1f} млн токенов")
    return out


def eval_windows(books, seed=42):
    """До WINDOWS_PER_BOOK непересекающихся окон из каждой книги; номер книги — для бутстрепа по книгам."""
    wins, owner = [], []
    for b, ids in enumerate(books):
        n = len(ids) // SEQ
        pick = np.sort(np.random.default_rng(seed + b).permutation(n)[:WINDOWS_PER_BOOK])
        wins += [ids[i * SEQ:(i + 1) * SEQ] for i in pick]
        owner += [b] * len(pick)
    return np.stack(wins), np.array(owner, dtype=np.int32)


def data(a):
    from transformers import AutoTokenizer
    from exactcache.data import PG19_TEST
    from exactcache.models import MODELS
    log = log_to(DATA / "log.txt")
    tok = AutoTokenizer.from_pretrained(MODELS[TOKENIZER].repo, revision=MODELS[TOKENIZER].revision)
    assert len(tok) == VOCAB
    DATA.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    if (DATA / "bigram_counts.npy").exists():               # обучающий поток и счётчик пар уже готовы
        stream = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
        keys, counts = np.load(DATA / "bigram_keys.npy"), np.load(DATA / "bigram_counts.npy")
    else:
        stream = np.concatenate([ids for part in TRAIN_PARTS for ids in book_tokens(part, tok, log)])
        stream = stream[: len(stream) // SEQ * SEQ]
        stream.tofile(DATA / "train.bin")
        log(f"обучение: {len(stream) / 1e6:.1f} млн токенов, {len(stream) // SEQ} окон по {SEQ}")
        keys, counts = count_bigrams(stream, VOCAB)
        np.save(DATA / "bigram_keys.npy", keys)
        np.save(DATA / "bigram_counts.npy", counts)
        log(f"пары в обучении: {len(keys) / 1e6:.1f} млн разных")
    stats = dict(train_tokens=int(len(stream)), train_bigrams=int(len(keys)), rare_max=RARE_MAX,
                 windows_per_book=WINDOWS_PER_BOOK)
    for split, part in (("val", VAL_PART), ("test", PG19_TEST)):
        wins, owner = eval_windows(book_tokens(part, tok, log))
        rep = repeat_mask(wins, VOCAB)
        cnt = lookup_counts(keys, counts, bigram_keys(wins, VOCAB))
        for name, arr in (("windows", wins), ("book", owner), ("repeat", rep), ("bcount", cnt)):
            np.save(DATA / f"{split}_{EV}_{name}.npy", arr)
        share = {f"повтор, пара в обучении {lo}–{hi}": float((rep & (cnt >= lo) & (cnt <= hi)).mean())
                 for lo, hi in ((0, 0), (1, 10), (11, 100), (101, 1000), (1001, 10 ** 9))}
        rare = rep & (cnt <= RARE_MAX)
        per_book = np.bincount(owner, weights=rare.sum(1), minlength=int(owner.max()) + 1)
        stats[split] = dict(windows=int(len(wins)), books=int(owner.max() + 1), tokens=int(rep.size),
                            repeat=float(rep.mean()), repeat_rare=float(rare.mean()), repeat_rare_tokens=int(rare.sum()),
                            repeat_rare_top_book_share=float(per_book.max() / per_book.sum()),
                            repeat_rare_by_pos={f"{lo}–{hi}": int(rare[:, lo:hi].sum()) for lo, hi in zip(POS_BINS, POS_BINS[1:])},
                            share=share)
        log(f"{split}: {len(wins)} окон из {owner.max() + 1} книг; повторов {rep.mean():.1%}, с редкой парой "
            f"(≤ {RARE_MAX}) {(rep & (cnt <= RARE_MAX)).mean():.2%}; по частоте пары: "
            + ", ".join(f"{k.split('обучении ')[1]}: {v:.2%}" for k, v in share.items()))
    (RES / f"data_stats_{EV}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))


def train_windows():
    return np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r").reshape(-1, SEQ)


def eval_set(split):
    return {k: np.load(DATA / f"{split}_{EV}_{k}.npy") for k in ("windows", "book", "repeat", "bcount")}


# ---------------------------------------------------------------------------------------------------------------------
# Обучение и оценка
# ---------------------------------------------------------------------------------------------------------------------

def make_opt(model, lr):
    """AdamW; затухание весов — только у матриц (не у смещений, норм, λ и γ: их оно тянуло бы к λ = 1 и γ = 0,5)."""
    mats = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([dict(params=mats, weight_decay=WD), dict(params=rest, weight_decay=0.0)], lr=lr,
                             betas=BETAS, fused=True)


def batches(seed, steps):
    """Порядок окон обучения: перестановки по сиду, одна за другой; у всех вариантов одинаковый."""
    wins, rng, order = train_windows(), np.random.default_rng(seed), np.empty(0, dtype=np.int64)
    for s in range(steps):
        while len(order) < BATCH:
            order = np.concatenate([order, rng.permutation(len(wins))])
        idx, order = np.sort(order[:BATCH]), order[BATCH:]
        yield torch.from_numpy(wins[idx].astype(np.int64)).cuda()


def fit(model, steps, lr, seed, log, log_every=100):
    opt = make_opt(model, lr)
    warm = max(1, int(WARMUP * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    t0, run, last = time.perf_counter(), 0.0, float("nan")
    for s, x in enumerate(batches(seed, steps)):
        opt.zero_grad(set_to_none=True)
        loss = loss_backward(model, x)
        if not math.isfinite(loss):
            raise RuntimeError(f"потери не конечны на шаге {s + 1}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        run += loss
        if log_every and (s + 1) % log_every == 0:
            last, sec = run / log_every, time.perf_counter() - t0
            log(f"шаг {s + 1}/{steps}: потери {last:.3f}, {sec:.0f} с, {(s + 1) * BATCH * SEQ / sec / 1e3:.0f} тыс. токенов/с")
            run = 0.0
    return time.perf_counter() - t0, last


def metrics(loss, ev):
    """Потери: все токены, слова-повторы с редкой парой (М1), все повторы, остальные; по месту в окне."""
    rare = ev["repeat"] & (ev["bcount"] <= RARE_MAX)
    out = dict(all=float(loss.mean()), repeat_rare=float(loss[rare].mean()), repeat_any=float(loss[ev["repeat"]].mean()),
               other=float(loss[~ev["repeat"]].mean()))
    for lo, hi in zip(POS_BINS, POS_BINS[1:]):
        out[f"all_{lo}_{hi}"] = float(loss[:, lo:hi].mean())
        m = rare[:, lo:hi]
        out[f"repeat_rare_{lo}_{hi}"] = float(loss[:, lo:hi][m].mean()) if m.any() else float("nan")
    return out


@torch.no_grad()
def write_stats(model, windows):
    """Средний шаг записи и сила записи β по слоям и месту в окне (на первых 16 окнах оценки)."""
    model.eval()
    stats = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model.body(torch.from_numpy(windows[:16].astype(np.int64)).cuda(), stats)
    model.train()
    out = {}
    for i, st in stats.items():
        for key, v in st.items():                            # v: [T, H]
            out[f"{key}{i}"] = [round(v[lo:hi].mean().item(), 4) for lo, hi in zip(POS_BINS, POS_BINS[1:])]
    return out


def run_name(rule, steps, lr, seed, tag=""):
    return f"{rule}-L{MODEL['n_layers']}-d{MODEL['d_model']}-st{steps}-lr{lr:g}-s{seed}" + (f"-{tag}" if tag else "")


def train(a):
    a.steps, a.lr = a.steps or cfg()["steps"], a.lr or cfg()["lr"]     # основные прогоны — по config.json
    name = run_name(a.variant, a.steps, a.lr, a.seed, a.tag)
    out = RES / "runs" / f"{name}.json"
    log = log_to(DATA / "logs" / f"{name}.log")
    if out.exists():
        log(f"{name}: уже посчитан")
        return
    torch.manual_seed(a.seed)
    model = SmallLM(a.variant, vocab=VOCAB, **MODEL).cuda()
    log(f"{name}: старт, {n_params(model) / 1e6:.2f} млн параметров, {a.steps * BATCH * SEQ / 1e6:.0f} млн токенов")
    res = dict(name=name, rule=a.variant, steps=a.steps, lr=a.lr, seed=a.seed, tag=a.tag, model=MODEL, params=n_params(model),
               tokens=a.steps * BATCH * SEQ)
    torch.cuda.reset_peak_memory_stats()
    try:
        sec, last = fit(model, a.steps, a.lr, a.seed, lambda s: log(f"{name}: {s}"))
        run_dir = DATA / "runs" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), run_dir / "model.pt")
        res.update(train_sec=round(sec, 1), train_loss=last, peak_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                   failed="", **model.rule_params())
        for split in ("val",) if a.tag else ("val", "test"):  # короткие прогоны выбора скорости обучения тест не трогают
            ev = eval_set(split)
            loss = token_losses(model, ev["windows"])
            np.save(run_dir / f"{split}_loss.npy", loss)
            res[split] = metrics(loss, ev)
        res["write"] = write_stats(model, eval_set("val")["windows"])
        v = res["val"]
        log(f"{name}: готово за {sec:.0f} с; валидация: все {v['all']:.4f}, повторы с редкой парой {v['repeat_rare']:.4f}, "
            f"все повторы {v['repeat_any']:.4f}, остальные {v['other']:.4f}")
    except RuntimeError as e:
        res.update(train_sec=0.0, failed=str(e)[:200])
        log(f"{name}: прогон не удался — {res['failed']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))


def pilot(a):
    """Скорость и пик видеопамяти каждого варианта; число шагов основных прогонов — одно для всех, по самому медленному."""
    log = log_to(DATA / "logs" / "pilot.log")
    secs, peaks = {}, {}
    for rule in a.variants:
        torch.manual_seed(42)
        model = SmallLM(rule, vocab=VOCAB, **MODEL).cuda()
        opt = make_opt(model, 1e-3)
        torch.cuda.reset_peak_memory_stats()
        for s, x in enumerate(batches(42, 40)):
            if s == 10:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = loss_backward(model, x)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
        torch.cuda.synchronize()
        sec = (time.perf_counter() - t0) / 30
        ok = all(torch.isfinite(p).all().item() for p in model.parameters())
        secs[rule], peaks[rule] = sec, torch.cuda.max_memory_reserved() / 2 ** 30
        log(f"{rule}: {n_params(model) / 1e6:.2f} млн параметров; {sec:.3f} с на шаг, {BATCH * SEQ / sec / 1e3:.0f} тыс. токенов/с, "
            f"{STEPS_MAX} шагов за {sec * STEPS_MAX / 60:.0f} мин; потери после 40 шагов {loss:.2f}; пик памяти: выделено "
            f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} ГБ, занято {peaks[rule]:.2f} ГБ; "
            f"веса конечны: {'да' if ok else 'НЕТ'}")
        assert ok, f"{rule}: веса не конечны"
        del model, opt
        torch.cuda.empty_cache()
    steps = min(STEPS_MAX, int(RUN_MINUTES * 60 / max(secs.values()) // 100 * 100))
    log(f"число шагов основных прогонов: {steps} ({steps * BATCH * SEQ / 1e6:.0f} млн токенов, "
        f"до {steps * max(secs.values()) / 60:.0f} мин на прогон)")
    save_cfg(steps=steps, sec_per_step={k: round(v, 4) for k, v in secs.items()}, peak_gb={k: round(v, 2) for k, v in peaks.items()})
    if max(peaks.values()) > PEAK_GB:
        raise SystemExit(f"пик видеопамяти {max(peaks.values()):.2f} ГБ выше {PEAK_GB} ГБ — прогоны не запускать")


def lrpick(a):
    """Скорость обучения — лучшая по потерям на валидации у коротких прогонов контроля; одна для всех вариантов."""
    log = log_to(DATA / "logs" / "pilot.log")
    val = {}
    for lr in LR_GRID:
        f = RES / "runs" / f"{run_name('delta', LR_STEPS, lr, 42, LR_TAG)}.json"
        r = json.loads(f.read_text())
        if not r["failed"]:
            val[lr] = r["val"]["all"]
    best = min(val, key=val.get)
    edge = best in (min(LR_GRID), max(LR_GRID))
    log("скорость обучения по контролю (дельта, 1000 шагов, потери на валидации): "
        + ", ".join(f"{lr:g} → {v:.4f}" for lr, v in val.items()) + f"; выбрана {best:g}" + ("; НА КРАЮ СЕТКИ" if edge else ""))
    save_cfg(lr=best, lr_val={f"{lr:g}": round(v, 4) for lr, v in val.items()}, lr_on_edge=edge)


# ---------------------------------------------------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------------------------------------------------

def rel_diff(la, lb, mask, book, n_boot=1000, seed=42):
    """Относительная разность средних потерь a/b − 1 на токенах маски и 95% ДИ бутстрепом по книгам."""
    nb = int(book.max()) + 1
    sa, sb = np.zeros(nb), np.zeros(nb)
    np.add.at(sa, book, (la * mask).sum(1))
    np.add.at(sb, book, (lb * mask).sum(1))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, nb, (n_boot, nb))
    with np.errstate(invalid="ignore", divide="ignore"):     # повтор выборки без токенов маски даёт nan — пропускаем
        boot = sa[pick].sum(1) / sb[pick].sum(1) - 1
    return sa.sum() / sb.sum() - 1, np.nanpercentile(boot, 2.5), np.nanpercentile(boot, 97.5)


def report(a):
    a.steps, a.lr = a.steps or cfg()["steps"], a.lr or cfg()["lr"]
    runs = [json.loads(p.read_text()) for p in sorted((RES / "runs").glob("*.json"))]
    runs = [r for r in runs if not r["tag"] and not r["failed"] and r["steps"] == a.steps and r["lr"] == a.lr]
    if not runs:
        print("законченных прогонов нет")
        return
    ev = eval_set("test")
    rare = ev["repeat"] & (ev["bcount"] <= RARE_MAX)
    masks = {"повторы с редкой парой (М1)": rare, "все токены (М2)": np.ones_like(rare), "все повторы": ev["repeat"],
             "остальные": ~ev["repeat"]}
    loss = {r["name"]: np.load(DATA / "runs" / r["name"] / "test_loss.npy").astype(np.float64) for r in runs}
    rows = [dict(rule=r["rule"], name=NAME[r["rule"]], seed=r["seed"], lr=r["lr"], steps=r["steps"], params=r["params"],
                 train_sec=r["train_sec"], **{f"test_{k}": round(v, 4) for k, v in r["test"].items()},
                 **{f"val_{k}": round(r["val"][k], 4) for k in ("all", "repeat_rare", "repeat_any", "other")},
                 lam=json.dumps(r.get("lam", [])), decay=json.dumps(r.get("decay", []))) for r in runs]
    write_csv(RES / "summary.csv", rows)
    print(f"шагов {a.steps}, скорость обучения {a.lr:g}; потери на test (в скобках — М1 на валидации)")
    print("правило                                            сид  все (М2)  повторы, редкая пара (М1)  все повторы  остальные")
    for r in runs:
        t = r["test"]
        print(f"{NAME[r['rule']]:50s} {r['seed']:<4d} {t['all']:.4f}    {t['repeat_rare']:.4f} ({r['val']['repeat_rare']:.4f})            "
              f"{t['repeat_any']:.4f}       {t['other']:.4f}")
    for r in runs:
        if r.get("lam"):
            print(f"  {r['rule']} сид {r['seed']}: λ по слоям (медиана по головам) "
                  + " ".join(f"{np.median(l):.2f}" for l in r["lam"])
                  + ("; γ по слоям (все головы) " + " | ".join(" ".join(f"{g:.3f}" for g in l) for l in r["decay"]) if r.get("decay") else ""))
    crit = []
    base = {r["seed"]: r for r in runs if r["rule"] == "delta"}
    for r in runs:
        if r["rule"] == "delta" or r["seed"] not in base:
            continue
        for what, m in masks.items():
            d, lo, hi = rel_diff(loss[r["name"]], loss[base[r["seed"]]["name"]], m, ev["book"])
            crit.append(dict(rule=r["rule"], seed=r["seed"], metric=what, rel_diff=round(d, 5), ci_lo=round(lo, 5),
                             ci_hi=round(hi, 5), tokens=int(m.sum())))
        for lo_, hi_ in zip(POS_BINS, POS_BINS[1:]):
            m = np.zeros_like(rare)
            m[:, lo_:hi_] = rare[:, lo_:hi_]
            d, lo, hi = rel_diff(loss[r["name"]], loss[base[r["seed"]]["name"]], m, ev["book"])
            crit.append(dict(rule=r["rule"], seed=r["seed"], metric=f"повторы с редкой парой, позиции {lo_}–{hi_}",
                             rel_diff=round(d, 5), ci_lo=round(lo, 5), ci_hi=round(hi, 5), tokens=int(m.sum())))
    if crit:
        write_csv(RES / "criterion.csv", crit)
        print("\nотносительная разность потерь против дельты того же сида (минус — лучше), 95% ДИ по книгам:")
        for c in crit:
            print(f"  {c['rule']:8s} сид {c['seed']}  {c['metric']:45s} {c['rel_diff']:+.2%}  [{c['ci_lo']:+.2%}; {c['ci_hi']:+.2%}]")
        cands = [r for r in runs if r["seed"] == 42 and r["rule"] in CANDIDATES]
        if cands and 42 in base:                              # кандидат — лучший по М1 на валидации при сиде 42
            cand = min(cands, key=lambda r: r["val"]["repeat_rare"])["rule"]
            print(f"\nкандидат (лучший по М1 на валидации, сид 42; посчитаны {', '.join(r['rule'] for r in cands)} "
                  f"из {', '.join(CANDIDATES)}): {cand}")
            verdict = {}
            for seed in sorted({c["seed"] for c in crit if c["rule"] == cand}):
                m1 = next(c for c in crit if (c["rule"], c["seed"], c["metric"]) == (cand, seed, "повторы с редкой парой (М1)"))
                m2 = next(c for c in crit if (c["rule"], c["seed"], c["metric"]) == (cand, seed, "все токены (М2)"))
                ok1 = m1["rel_diff"] <= NEED_M1 and m1["ci_hi"] < 0
                ok2 = m2["rel_diff"] <= NEED_M2
                verdict[seed] = ok1 and ok2
                print(f"  сид {seed}: М1 {m1['rel_diff']:+.2%} [{m1['ci_lo']:+.2%}; {m1['ci_hi']:+.2%}], нужно ≤ {NEED_M1:+.0%} и ДИ ниже нуля: "
                      f"{'да' if ok1 else 'нет'}; М2 {m2['rel_diff']:+.2%}, нужно ≤ {NEED_M2:+.1%}: {'да' if ok2 else 'нет'}")
            save_cfg(candidate=cand, criterion_by_seed={str(k): bool(v) for k, v in verdict.items()})
    path = ROOT / "results/experiments.csv"
    have = {r["run_id"] for r in csv.DictReader(path.open())}
    with path.open("a", newline="") as f:
        for r in runs:
            rid = f"lm-{r['name']}"
            if rid in have:
                continue
            t = r["test"]
            csv.writer(f).writerow([datetime.date.today().isoformat(), rid, "ЯМ", f"lm-L{MODEL['n_layers']}-d{MODEL['d_model']}", "—",
                                    NAME[r["rule"]], 0, "PG-19, с нуля", f"{t['repeat_rare']:.4f}", f"{t['all']:.4f}", "",
                                    f"M1 = потери на словах-повторах с редкой парой, M2 = потери на всех токенах (тест); "
                                    f"lr {r['lr']:g}; сид {r['seed']}; {r['steps']} шагов × {BATCH * SEQ} токенов; "
                                    f"{r['train_sec']:.0f} с"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("data", "pilot", "lrpick", "train", "report"))
    ap.add_argument("variant", nargs="?", choices=RULES)
    ap.add_argument("--variants", nargs="+", default=["delta", "diag_s", "diag_sf", "dlr1_sf"], choices=RULES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"data": data, "pilot": pilot, "lrpick": lrpick, "train": train, "report": report}[a.mode](a)
