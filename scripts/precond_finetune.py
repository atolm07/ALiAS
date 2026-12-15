"""Этап ПД: короткое дообучение DeltaNet 340M с предобусловленной записью.

  PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py data              # окна по 2048 токенов из PG-19 (train)
  PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py bench             # скорость, память, λ₀ без обучения
  PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py train delta       # контроль: дельта, то же дообучение
  PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py train dlr1n       # «диагональ + ранг 1», обучаемый λ
  PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py eval delta        # телефонные книги + PG-19 (как этап ПЗ)
  PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py report            # бутстреп и критерий

Обучение возобновляется с последней контрольной точки (каждые 500 шагов). Данные, модели — в `data/precond_finetune/`,
сводки — в `results/precond_finetune/`.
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

from exactcache.models import load_model
from exactcache.precond import precond_train

import precond_deltanet as PZ

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data/precond_finetune", ROOT / "results/precond_finetune"
MODEL, SEQ, SEED = "deltanet-340m", 2048, 42
PG19_TRAIN = "data/train-00000-of-00023-5263dc4323e881d2.parquet"
MICRO, ACCUM = 4, 2                      # 4 × 2 × 2048 = 16 384 токена на шаг
LR, LR_LAM, WD, WARMUP, CLIP = 3e-5, 1e-2, 0.01, 100, 1.0
N_CALIB = 20                             # окна для λ₀ — вне обучающей части
LAM0_GRID = (1.0, 3.0, 10.0, 30.0, 100.0)
CFG = DATA / "config.json"               # бюджет шагов и λ₀ — фиксируются до обучения (bench)


def log(msg, path=None):
    PZ.log(msg, path or DATA / "log.txt")


def windows():
    return np.memmap(DATA / "tokens.bin", dtype=np.uint16, mode="r").reshape(-1, SEQ)


def data(a):
    """Книги первой части PG-19 train подряд: [BOS] книга [EOS], нарезка на окна по SEQ токенов."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from exactcache.data import PG19_REPO, PG19_REV
    from exactcache.models import MODELS
    tok = AutoTokenizer.from_pretrained(MODELS[MODEL].repo, revision=MODELS[MODEL].revision)
    path = hf_hub_download(PG19_REPO, PG19_TRAIN, repo_type="dataset", revision=PG19_REV)
    texts = pq.read_table(path, columns=["text"]).to_pydict()["text"]
    DATA.mkdir(parents=True, exist_ok=True)
    out, n = [], 0
    for i in range(0, len(texts), 16):
        for ids in tok(texts[i:i + 16], add_special_tokens=False)["input_ids"]:
            out.append(np.array([tok.bos_token_id] + ids + [tok.eos_token_id], dtype=np.uint16))
            n += len(ids) + 2
        if n >= a.tokens:
            break
    flat = np.concatenate(out)
    flat = flat[: len(flat) // SEQ * SEQ]
    flat.tofile(DATA / "tokens.bin")
    log(f"данные: {len(out)} книг, {len(flat) / 1e6:.1f} млн токенов, {len(flat) // SEQ} окон по {SEQ}")


def split():
    """Порядок окон (сид 42): последние N_CALIB — для выбора λ₀, остальные — обучение."""
    perm = np.random.default_rng(SEED).permutation(len(windows()))
    return perm[:-N_CALIB], perm[-N_CALIB:]


def batch(idx):
    return torch.from_numpy(windows()[np.sort(idx)].astype(np.int64)).cuda()


def build(variant, lam0):
    model, _ = load_model(MODEL, dtype=torch.float32)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    L, H = len(model.model.layers), model.config.num_heads
    log_lam = torch.nn.Parameter(torch.full((L, H), math.log(lam0), device="cuda")) if variant == "dlr1n" else None
    return model, log_lam


@torch.no_grad()
def calib_loss(model, variant, log_lam, idx):
    model.eval()
    tot = 0.0
    with precond_train(model, variant, log_lam), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in idx:
            x = batch([i])
            tot += model(input_ids=x, labels=x, use_cache=False).loss.item()
    return tot / len(idx)


def bench(a):
    """Скорость и пик памяти шага обоих вариантов; λ₀ — наименьший из сетки, при котором потери без обучения
    на калибровочных окнах выше контроля не больше чем на 1% (старт почти с дельты)."""
    train_idx, cal_idx = split()
    res = {}
    for variant in ("delta", "dlr1n"):
        model, log_lam = build(variant, 100.0)
        opt = torch.optim.AdamW([p for p in model.parameters()] + ([log_lam] if log_lam is not None else []),
                                lr=1e-9, fused=True)
        torch.cuda.reset_peak_memory_stats()
        with precond_train(model, variant, log_lam, compile_keys=True):
            model.train()
            for step in range(6):
                if step == 2:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                for m in range(ACCUM):
                    x = batch(train_idx[(step * ACCUM + m) * MICRO:(step * ACCUM + m + 1) * MICRO])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(input_ids=x, labels=x, use_cache=False).loss / ACCUM
                    loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 4
        res[variant] = MICRO * ACCUM * SEQ / dt
        log(f"bench {variant}: {dt:.2f} с на шаг, {res[variant]:.0f} токенов/с, пик {torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ")
        del model, opt
        torch.cuda.empty_cache()
    model, log_lam = build("dlr1n", 100.0)
    base = calib_loss(model, "delta", None, cal_idx)
    log(f"λ₀: контроль без обучения — потери {base:.4f} на {N_CALIB} калибровочных окнах")
    lam0 = None
    for lam in LAM0_GRID:
        log_lam.data.fill_(math.log(lam))
        lo = calib_loss(model, "dlr1n", log_lam, cal_idx)
        log(f"λ₀: λ = {lam:g} — потери {lo:.4f} ({100 * (lo / base - 1):+.2f}%)")
        if lam0 is None and lo <= base * 1.01:
            lam0 = lam
    log(f"λ₀ = {lam0:g}; скорость: контроль {res['delta']:.0f}, dlr1n {res['dlr1n']:.0f} токенов/с")
    cfg = json.loads(CFG.read_text()) if CFG.exists() else {}
    cfg.update(lam0=lam0, tok_per_s=res)
    CFG.write_text(json.dumps(cfg, indent=1))


def lr_at(step, steps):
    if step < WARMUP:
        return (step + 1) / WARMUP
    p = (step - WARMUP) / max(1, steps - WARMUP)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))


def train(a):
    cfg = json.loads(CFG.read_text())
    steps, lam0 = cfg["steps"], cfg["lam0"]
    torch.manual_seed(SEED)
    train_idx, _ = split()
    need = steps * ACCUM * MICRO
    assert need <= len(train_idx), f"окон {len(train_idx)} < {need}"
    out = DATA / a.variant
    out.mkdir(parents=True, exist_ok=True)
    model, log_lam = build(a.variant, lam0)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    rest = [p for n, p in model.named_parameters() if p.ndim < 2]
    groups = [dict(params=decay, weight_decay=WD), dict(params=rest, weight_decay=0.0)]
    if log_lam is not None:
        groups.append(dict(params=[log_lam], weight_decay=0.0, lr=LR_LAM))
    opt = torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.95), fused=True)
    base_lr = [g["lr"] for g in opt.param_groups]
    start = 0
    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if log_lam is not None:
            log_lam.data.copy_(st["log_lam"])
        start = st["step"]
        log(f"{a.variant}: продолжение с шага {start}")
    logf = out / "train_log.csv"
    model.train()
    t0, run_loss = time.perf_counter(), []
    with precond_train(model, a.variant, log_lam, compile_keys=True):
        for step in range(start, steps):
            for g, b in zip(opt.param_groups, base_lr):
                g["lr"] = b * lr_at(step, steps)
            tot = 0.0
            for m in range(ACCUM):
                j = (step * ACCUM + m) * MICRO
                x = batch(train_idx[j:j + MICRO])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=x, labels=x, use_cache=False).loss / ACCUM
                loss.backward()
                tot += loss.item()
            if not math.isfinite(tot):
                raise RuntimeError(f"{a.variant}: потери не конечны на шаге {step + 1}")
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            run_loss.append(tot)
            if (step + 1) % 50 == 0 or step + 1 == steps:
                lam = log_lam.detach().exp() if log_lam is not None else None
                row = dict(step=step + 1, loss=round(float(np.mean(run_loss)), 4), grad_norm=round(gn, 3),
                           lr=f"{opt.param_groups[0]['lr']:.2e}",
                           tok_per_s=round((step + 1 - start) * ACCUM * MICRO * SEQ / (time.perf_counter() - t0)),
                           lam_median=round(lam.median().item(), 4) if lam is not None else "",
                           lam_min=round(lam.min().item(), 4) if lam is not None else "",
                           lam_max=round(lam.max().item(), 4) if lam is not None else "")
                new = not logf.exists()
                with logf.open("a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
                log(f"{a.variant}: шаг {step + 1}/{steps}, потери {row['loss']}, {row['tok_per_s']} ток/с"
                    + (f", λ медиана {row['lam_median']} [{row['lam_min']}; {row['lam_max']}]" if lam is not None else ""))
                run_loss = []
            if (step + 1) % 500 == 0 and step + 1 < steps:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step + 1,
                                log_lam=log_lam.detach() if log_lam is not None else None), ck)
    torch.save(dict(model=model.state_dict(), log_lam=log_lam.detach() if log_lam is not None else None), out / "final.pt")
    if ck.exists():
        ck.rename(out / "ckpt_last.pt")      # не удаляем: последняя контрольная точка остаётся рядом
    log(f"{a.variant}: обучение закончено, {steps} шагов, {steps * ACCUM * MICRO * SEQ / 1e6:.1f} млн токенов")


@torch.no_grad()
def evaluate(a):
    """Как этап ПЗ: 300 телефонных книг (E = 2, сид 2026) и 100 отрывков PG-19 (сид 2027), веса после дообучения."""
    model, tok = load_model(MODEL, dtype=torch.float32)
    st = torch.load(DATA / a.variant / "final.pt", map_location="cuda", weights_only=False)
    model.load_state_dict(st["model"])
    model.eval()
    log_lam = st["log_lam"]
    es = PZ.phone_texts(PZ.N_TEST, 2, PZ.TEST_SEED, tok)
    pgs = PZ.pg_passages(PZ.N_PG, PZ.PG_SEED, tok)
    RES.mkdir(parents=True, exist_ok=True)

    def logits(ids):
        x = torch.tensor(ids, device="cuda")[None]
        with precond_train(model, a.variant, log_lam), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=x, use_cache=False).logits[0].float()

    rows = []
    for i, e in enumerate(es):
        lg = logits(e["ids"])
        pred = lg.argmax(-1).cpu().numpy()
        acc = float(np.mean([all(pred[p - 1] == e["ids"][p] for p in ans) for ans in e["answers"]]))
        rows.append(dict(variant=a.variant, text=i, acc=acc))
    bins = [(s, min(s + PZ.PG_BIN, SEQ - 1)) for s in range(0, SEQ - 1, PZ.PG_BIN)]
    grows = []
    for i, ids in enumerate(pgs):
        lg = logits(ids)
        x = torch.tensor(ids, device="cuda")
        nll = torch.nn.functional.cross_entropy(lg[:-1], x[1:], reduction="none").cpu().numpy()
        grows.append(dict(variant=a.variant, passage=i, mean=round(float(nll.mean()), 5),
                          **{f"pos{s + 1}_{e_}": round(float(nll[s:e_].mean()), 5) for s, e_ in bins}))
    for name, rr in (("phone_per_text.csv", rows), ("pg19_per_passage.csv", grows)):
        path = RES / name
        old = [r for r in csv.DictReader(path.open()) if r["variant"] != a.variant] if path.exists() else []
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(old + rr)
    acc, pg = np.mean([r["acc"] for r in rows]), np.mean([r["mean"] for r in grows])
    lam_txt = ""
    if log_lam is not None:
        lam = log_lam.exp()
        lam_txt = f"; λ после обучения: медиана {lam.median().item():.3g}, от {lam.min().item():.3g} до {lam.max().item():.3g}"
    log(f"eval {a.variant}: точность {acc:.3f}, потери PG-19 {pg:.4f}{lam_txt}", RES / "eval.log")
    cfg = json.loads(CFG.read_text())
    with (ROOT / "results/experiments.csv").open("a", newline="") as f:
        csv.writer(f).writerow([datetime.date.today().isoformat(), f"pd-{a.variant}", "ПД", MODEL, "—",
                                "дельта (контроль)" if a.variant == "delta" else "диагональ + ранг 1 по средним, обучаемый λ",
                                0, "дообучение; телефонные книги + PG-19", f"{acc:.4f}", f"{pg:.4f}", "",
                                f"M1 = точность ответа (E = 2, 300 текстов), M2 = потери PG-19 (100 отрывков по 2048); "
                                f"дообучение {cfg['steps']} шагов × {MICRO * ACCUM * SEQ} токенов на PG-19 train{lam_txt}"])


def report(a):
    acc, pg = {}, {}
    for r in csv.DictReader((RES / "phone_per_text.csv").open()):
        acc.setdefault(r["variant"], {})[int(r["text"])] = float(r["acc"])
    for r in csv.DictReader((RES / "pg19_per_passage.csv").open()):
        pg.setdefault(r["variant"], {})[int(r["passage"])] = float(r["mean"])
    vec = lambda d, v: np.array([d[v][i] for i in sorted(d["delta"])])
    rel = lambda xy: xy[:, 0].mean() / xy[:, 1].mean() - 1
    d1, lo1, hi1 = PZ.boot(vec(acc, "dlr1n") - vec(acc, "delta"))
    d2, lo2, hi2 = PZ.boot(np.stack([vec(pg, "dlr1n"), vec(pg, "delta")], 1), stat=rel)
    out = [dict(comparison="dlr1n − delta", metric="точность", item="п. 1", value=round(d1, 4), ci_lo=round(lo1, 4),
                ci_hi=round(hi1, 4), passed="да" if lo1 > 0 else "нет"),
           dict(comparison="dlr1n / delta − 1", metric="потери PG-19", item="п. 2", value=round(d2, 5),
                ci_lo=round(lo2, 5), ci_hi=round(hi2, 5), passed="да" if hi2 <= 0.01 else "нет")]
    with (RES / "criterion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for v in ("delta", "dlr1n"):
        print(f"  {v:5s}: точность {np.mean(list(acc[v].values())):.3f}, потери PG-19 {np.mean(list(pg[v].values())):.4f}")
    for r in out:
        print(f"  {r['metric']:12s} {r['comparison']:18s} {r['value']:+.4f} [{r['ci_lo']:+.4f}; {r['ci_hi']:+.4f}] "
              f"{r['item']} {r['passed']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("data", "bench", "train", "eval", "report"))
    ap.add_argument("variant", nargs="?", choices=("delta", "dlr1n"))
    ap.add_argument("--tokens", type=int, default=70_000_000)
    a = ap.parse_args()
    {"data": data, "bench": bench, "train": train, "eval": evaluate, "report": report}[a.mode](a)
