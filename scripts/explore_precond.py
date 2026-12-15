"""Разведка (вне плана): предобусловленная дельта на выгрузках готовых моделей.

Вопрос: сколько разрыва «дельта → РМНК» по М1 закрывает предобусловливатель записи «диагональ + ранг 1 по
среднему ключу» по сравнению с одной диагональю (так устроены Preconditioned DeltaNet 2604.21100,
IA-DeltaNet 2611.34985 и OSDN 2605.13473) и с точным предобусловливателем. Этап О допускает пересчёты из
готовых выгрузок; новых прогонов моделей нет, строк в results/experiments.csv нет.

Правило записи — как у IA-DeltaNet: r = v − Sᵀk, u = M k / (kᵀ M k), S ← S + β u rᵀ. Условие kᵀu = 1
сохраняет поправку дельты на текущем ключе, β модели сохраняет смысл. M ≈ P⁻¹, где
P = λI + Σ_{i<t} k_i k_iᵀ — ковариация прошлых ключей:
    delta — M = I, обычная дельта; должна совпасть с движком этапа 1 (P0_delta_m32_A);
    diag  — M = diag(λ + Σ k_i²)⁻¹;
    dlr1  — P ≈ λI + diag(Σ k_i² − (Σ k_i)²/n) + (Σ k_i)(Σ k_i)ᵀ/n: диагональ P точная, среднее направление
            учтено точно, M — по формуле Шермана–Моррисона; всё строится по префиксным суммам k и k², O(d) на шаг;
    full  — M = P⁻¹ точно (IA-DeltaNet в рекуррентной форме), O(d²) на шаг;
    eig<r> — ориентир «диагональ + ранг r» (r = 1, 4, 16): r главных собственных векторов P пересчитываются в начале
            каждого блока из 64 шагов (без заглядывания вперёд), диагональ P по-прежнему точная; M — по Вудбери.
            Это не дешёвое правило, а оценка, сколько дал бы лучший низкоранговый вариант и насколько средний ключ
            хуже лучшего направления ранга 1. λ — тот же, что выбран для dlr1 (решено до прогона).
Ориентир — РМНК без кэша из прогонов этапа 1 (data/stage1/sim/<модель>/P0_rls_m32_A.npz).
Постановка A (α ≡ 1), без кэша, М1 в точке t = n.

Протокол (записан до первого прогона):
    - λ ∈ {1e-3, 1e-2, 1e-1, 1, 10} для diag, dlr1, full выбирается по чётным текстам (калибровка):
      наибольшая медиана по всем головам выигрыша 1 − М1(вариант)/М1(дельта), М1 головы — среднее по текстам;
    - отчёт — по нечётным текстам с выбранным λ: медиана выигрыша над дельтой по всем и по нагруженным
      (κ ≥ 1) головам, парное сравнение dlr1 с diag, 95% ДИ — бутстреп по текстам, 1000 повторов, сид 42.

Запуск:
    PYTHONPATH=src:scripts .venv/bin/python scripts/explore_precond.py check
    PYTHONPATH=src:scripts .venv/bin/python scripts/explore_precond.py calib gdn-340m ...
    PYTHONPATH=src:scripts .venv/bin/python scripts/explore_precond.py run gdn-340m ...
    PYTHONPATH=src:scripts .venv/bin/python scripts/explore_precond.py extra gdn-340m ...    # ориентиры eig<r>
    PYTHONPATH=src:scripts .venv/bin/python scripts/explore_precond.py deff gdn-340m qwen3.5-0.8b   # d_eff записи
    PYTHONPATH=src:scripts .venv/bin/python scripts/explore_precond.py report
Массивы М1 — data/explore/precond/<модель>/; сводки — results/explore/precond_calib.csv, precond.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stage1_report import head_kappa

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("diag", "dlr1", "full")
EXTRA = ("eig1", "eig4", "eig16")
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
MODELS = ("gdn-340m", "gdn-1.3b", "gdn-340m-hybrid", "deltanet-340m", "qwen3.5-0.8b")
GPU_BUDGET = 1.5e9
OUT = ROOT / "data" / "explore" / "precond"
F64 = torch.float64


def precond_dir(k, variant, lam, s1, s2, cnt, Pinv, lowrank=None):
    """u = M k / (kᵀ M k) для батча k: [B, d] (fp64). s1, s2: [B, d]; cnt — число прошлых ключей;
    lowrank — (U [B, d, r], w [B, r], диагональ U diag(w) Uᵀ [B, d]) для eig<r> или None до первого пересчёта."""
    if variant == "delta":
        return k
    if variant == "diag":
        mk = k / (lam + s2)
    elif variant == "dlr1":
        if cnt == 0:
            mk = k / lam
        else:
            dc = lam + (s2 - s1 * s1 / cnt).clamp(min=0)
            a = s1 / cnt ** 0.5
            dk, da = k / dc, a / dc
            mk = dk - da * ((a * dk).sum(-1, keepdim=True) / (1 + (a * da).sum(-1, keepdim=True)))
    elif variant == "full":
        mk = (Pinv @ k.unsqueeze(-1)).squeeze(-1)
    elif variant.startswith("eig"):
        if lowrank is None:
            mk = k / (lam + s2)
        else:
            U, w, ld = lowrank
            D = lam + (s2 - ld).clamp(min=0)
            dk, DU = k / D, U / D.unsqueeze(-1)
            A = torch.diag_embed(1 / w) + U.transpose(1, 2) @ DU
            y = torch.linalg.solve(A, (U.transpose(1, 2) @ dk.unsqueeze(-1))).squeeze(-1)
            mk = dk - (DU @ y.unsqueeze(-1)).squeeze(-1)
    else:
        raise ValueError(variant)
    return mk / (k * mk).sum(-1, keepdim=True)


def run_seq(K, V, beta, variant, lam, device="cuda", dtype=torch.float32, steps=64):
    """Онлайн-запись всех пар. K, V: [B, n, d] (на CPU), beta: [B, n]. Возвращает S: [B, d_k, d_v]."""
    B, n, dk = K.shape
    dv = V.shape[-1]
    S = torch.zeros(B, dk, dv, device=device, dtype=dtype)
    s1 = torch.zeros(B, dk, device=device, dtype=F64)
    s2 = torch.zeros(B, dk, device=device, dtype=F64)
    Pinv = torch.eye(dk, device=device, dtype=F64).repeat(B, 1, 1) / lam if variant == "full" else None
    eig = variant.startswith("eig")
    C = torch.zeros(B, dk, dk, device=device, dtype=F64) if eig else None
    lowrank = None
    for t0 in range(0, n, steps):
        if eig and t0 > 0:                                   # пересчёт главных направлений в начале блока
            r = int(variant[3:])
            w, U = torch.linalg.eigh(C)
            w, U = w[:, -r:].clamp(min=1e-12), U[:, :, -r:]
            lowrank = (U, w, (U * U * w.unsqueeze(1)).sum(-1))
        Kc = K[:, t0:t0 + steps].to(device, dtype)
        Vc = V[:, t0:t0 + steps].to(device, dtype)
        bc = beta[:, t0:t0 + steps].to(device, dtype)
        for i in range(Kc.shape[1]):
            k, v, b = Kc[:, i], Vc[:, i], bc[:, i]
            k64 = k.to(F64)
            u = precond_dir(k64, variant, lam, s1, s2, t0 + i, Pinv, lowrank).to(dtype)
            r = v - (k.unsqueeze(1) @ S).squeeze(1)
            S.baddbmm_((b.unsqueeze(-1) * u).unsqueeze(2), r.unsqueeze(1))
            if variant in ("diag", "dlr1") or eig:
                s1 += k64
                s2 += k64 * k64
                if eig:
                    C.baddbmm_(k64.unsqueeze(2), k64.unsqueeze(1))
            elif variant == "full":
                pk = (Pinv @ k64.unsqueeze(-1)).squeeze(-1)
                Pinv.baddbmm_((pk / (1 + (pk * k64).sum(-1, keepdim=True))).unsqueeze(2), pk.unsqueeze(1), alpha=-1)
    return S


def m1_final(K, V, S, device="cuda", dtype=torch.float32, chunk=128):
    """М1 в точке t = n: Σ_j ‖Sᵀk_j − v_j‖² / Σ_j ‖v_j‖² по всем парам."""
    out = torch.empty(K.shape[0], dtype=F64)
    for s in range(0, K.shape[0], chunk):
        k = K[s:s + chunk].to(device, dtype)
        v = V[s:s + chunk].to(device, dtype)
        e = k @ S[s:s + chunk] - v
        out[s:s + chunk] = ((e.to(F64) ** 2).sum((1, 2)) / (v.to(F64) ** 2).sum((1, 2))).cpu()
    return out


def meta(model):
    return json.loads((ROOT / "data" / "dumps" / model / "meta.json").read_text())


def load(model, layers, texts):
    """K, V, β для слоёв и текстов; батч в порядке (слой, текст, голова)."""
    d = ROOT / "data" / "dumps" / model

    def get(name):
        x = np.stack([np.load(d / f"L{l:02d}.{name}.npy", mmap_mode="r")[texts] for l in layers])  # [L, T, n, H, ...]
        x = np.moveaxis(x, 3, 2)
        return torch.from_numpy(np.ascontiguousarray(x.reshape((-1,) + x.shape[3:])))
    return get("k"), get("v"), get("beta")


def split(model, part):
    T = len(meta(model)["texts"])
    return list(range(0, T, 2)) if part == "even" else list(range(1, T, 2))


def stage1_m1(model, write, texts):
    """М1 в точке n из прогона этапа 1 без кэша: [L, T', H]."""
    z = np.load(ROOT / "data" / "stage1" / "sim" / model / f"P0_{write}_m32_A.npz")
    return z["M1"][..., -1][:, texts]                 # сначала точка, потом тексты: иначе NumPy переставит оси


def simulate(model, variant, lam, part):
    """М1 [L, T', H] для варианта; кэшируется в data/explore/precond/."""
    path = OUT / model / f"{variant}_lam{lam:g}_{part}.npy"
    if path.exists():
        return np.load(path)
    mt, texts = meta(model), split(model, part)
    L, H, dk, dv = len(mt["layers"]), mt["heads"], mt["d_k"], mt["d_v"]
    per_seq = dk * dv * 4 + (dk * dk * 8 * (3 if variant.startswith("eig") else 1)
                             if variant == "full" or variant.startswith("eig") else 0) + 64 * (dk + dv) * 4
    group = max(1, int(GPU_BUDGET // (per_seq * len(texts) * H)))
    res, t0 = [], time.time()
    for g0 in range(0, L, group):
        ls = mt["layers"][g0:g0 + group]
        K, V, beta = load(model, ls, texts)
        S = run_seq(K, V, beta, variant, lam)
        res.append(m1_final(K, V, S).numpy().reshape(len(ls), len(texts), H))
        del K, V, beta, S
        torch.cuda.empty_cache()
    arr = np.concatenate(res)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    bad = int((~np.isfinite(arr)).sum())
    print(f"  {model} {variant} λ={lam:g} {part}: {time.time() - t0:.0f} с, медиана М1 {np.nanmedian(arr):.4f}"
          + (f", нечисловых {bad}" if bad else ""), flush=True)
    return arr


def head_gain(x, base):
    """Выигрыш головы над base: 1 − mean_T(x)/mean_T(base); x, base: [L, T, H] → [L, H]."""
    return 1 - np.nanmean(x, 1) / np.nanmean(base, 1)


def check():
    """1) delta совпадает с движком этапа 1; 2) пакетные формулы M k совпадают с явным обращением P (fp64)."""
    model, texts, layers = "gdn-340m", [0, 1], [3]
    K, V, beta = load(model, layers, texts)
    S = run_seq(K, V, beta, "delta", 1.0)
    got = m1_final(K, V, S).numpy().reshape(1, len(texts), -1)
    want = np.load(ROOT / "data" / "stage1" / "sim" / model / "P0_delta_m32_A.npz")["M1"][..., -1][layers][:, texts]
    rel = float(np.max(np.abs(got - want) / want))
    print(f"1) дельта против движка этапа 1: относительное расхождение М1 {rel:.1e}")
    assert rel < 1e-4
    n = 300
    K64, V64, b64 = K[:6, :n].to(F64), V[:6, :n].to(F64), beta[:6, :n].to(F64)
    for variant in VARIANTS:
        for lam in (1e-2, 1.0):
            got = run_seq(K64, V64, b64, variant, lam, device="cuda", dtype=F64)
            S = torch.zeros_like(got)
            for t in range(n):
                k, v, b = K64[:, t].cuda(), V64[:, t].cuda(), b64[:, t].cuda()
                past = K64[:, :t].cuda()
                full = lam * torch.eye(k.shape[-1], device="cuda", dtype=F64) + past.transpose(1, 2) @ past
                if variant == "diag":
                    P = torch.diag_embed(torch.diagonal(full, dim1=1, dim2=2))
                elif variant == "dlr1":
                    if t == 0:
                        P = full
                    else:
                        s1 = past.sum(1)
                        P = full - (past - s1.unsqueeze(1) / t).transpose(1, 2) @ (past - s1.unsqueeze(1) / t)
                        cdiag = torch.diagonal(full - P, dim1=1, dim2=2)                 # диагональ центрированной части
                        P = P + torch.diag_embed(cdiag)
                else:
                    P = full
                mk = torch.linalg.solve(P, k.unsqueeze(-1)).squeeze(-1)
                u = mk / (k * mk).sum(-1, keepdim=True)
                r = v - (k.unsqueeze(1) @ S).squeeze(1)
                S = S + (b.unsqueeze(-1) * u).unsqueeze(2) * r.unsqueeze(1)
            err = float((got - S).abs().max() / S.abs().max())
            print(f"2) {variant}, λ = {lam:g}: пакетная форма против явного обращения P, относительно {err:.1e}")
            assert err < 1e-8, variant
    for variant in ("eig1", "eig4"):
        r, lam = int(variant[3:]), 1e-2
        got = run_seq(K64, V64, b64, variant, lam, device="cuda", dtype=F64)
        S, low = torch.zeros_like(got), None
        for t in range(n):
            k, v, b = K64[:, t].cuda(), V64[:, t].cuda(), b64[:, t].cuda()
            past = K64[:, :t].cuda()
            Ct = past.transpose(1, 2) @ past
            if t > 0 and t % 64 == 0:
                w, U = torch.linalg.eigh(Ct)
                low = U[:, :, -r:] @ torch.diag_embed(w[:, -r:].clamp(min=1e-12)) @ U[:, :, -r:].transpose(1, 2)
            s2 = torch.diagonal(Ct, dim1=1, dim2=2)
            if low is None:
                P = torch.diag_embed(lam + s2)
            else:
                P = torch.diag_embed(lam + (s2 - torch.diagonal(low, dim1=1, dim2=2)).clamp(min=0)) + low
            mk = torch.linalg.solve(P, k.unsqueeze(-1)).squeeze(-1)
            u = mk / (k * mk).sum(-1, keepdim=True)
            rr = v - (k.unsqueeze(1) @ S).squeeze(1)
            S = S + (b.unsqueeze(-1) * u).unsqueeze(2) * rr.unsqueeze(1)
        err = float((got - S).abs().max() / S.abs().max())
        print(f"3) {variant}, λ = {lam:g}: Вудбери против явного обращения P, относительно {err:.1e}")
        assert err < 1e-8, variant


def pr(G):
    """Эффективная размерность (Σσ²)²/Σσ⁴ по матрице Грама G: [B, d, d] → [B] (как deff в exactcache.diagnostics)."""
    G = G.to(F64)
    return (G.diagonal(dim1=-2, dim2=-1).sum(-1) ** 2 / (G * G).sum((-1, -2))).cpu()


def deff(models, texts_by_model={"gdn-340m": [1, 3, 13, 15, 23, 25], "qwen3.5-0.8b": [1, 3, 5, 7]}):
    """Эффективная размерность ключей, направлений записи û = u/‖u‖ и итогового состояния S (по SSᵀ), медианы по
    (слой, текст, голова). Ключи у всех вариантов одни и те же; меняются только направления записи."""
    rows = []
    for model in models:
        texts, mt = texts_by_model[model], meta(model)
        K, V, beta = load(model, mt["layers"], texts)
        Kg = K.cuda().float()
        dk_eff = float(pr(Kg.transpose(1, 2) @ Kg).median())
        del Kg
        for variant in ("delta",) + VARIANTS:
            lam = 1.0 if variant == "delta" else best_lam(model, variant)
            B, n, dk = K.shape
            S = torch.zeros(B, dk, V.shape[-1], device="cuda")
            Gu = torch.zeros(B, dk, dk, device="cuda")
            s1 = torch.zeros(B, dk, device="cuda", dtype=F64)
            s2 = torch.zeros(B, dk, device="cuda", dtype=F64)
            Pinv = torch.eye(dk, device="cuda", dtype=F64).repeat(B, 1, 1) / lam if variant == "full" else None
            for t in range(n):
                k, v, b = K[:, t].cuda().float(), V[:, t].cuda().float(), beta[:, t].cuda().float()
                k64 = k.to(F64)
                u = precond_dir(k64, variant, lam, s1, s2, t, Pinv)
                uh = (u / u.norm(dim=-1, keepdim=True)).float()
                Gu.baddbmm_(uh.unsqueeze(2), uh.unsqueeze(1))
                r = v - (k.unsqueeze(1) @ S).squeeze(1)
                S.baddbmm_((b.unsqueeze(-1) * u.float()).unsqueeze(2), r.unsqueeze(1))
                s1 += k64
                s2 += k64 * k64
                if variant == "full":
                    pk = (Pinv @ k64.unsqueeze(-1)).squeeze(-1)
                    Pinv.baddbmm_((pk / (1 + (pk * k64).sum(-1, keepdim=True))).unsqueeze(2), pk.unsqueeze(1), alpha=-1)
            row = dict(model=model, variant=variant, lam=lam, deff_keys=round(dk_eff, 1),
                       deff_write=round(float(pr(Gu).median()), 1), deff_state=round(float(pr(S @ S.transpose(1, 2)).median()), 1))
            print(row, flush=True)
            rows.append(row)
            del S, Gu, Pinv
            torch.cuda.empty_cache()
    path = ROOT / "results" / "explore" / "precond_deff.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"→ {path.relative_to(ROOT)}")


def calib(models):
    rows = []
    for model in models:
        texts = split(model, "even")
        base = stage1_m1(model, "delta", texts)
        for variant in VARIANTS:
            for lam in LAMS:
                g = head_gain(simulate(model, variant, lam, "even"), base)
                rows.append(dict(model=model, variant=variant, lam=lam, med_gain_all=round(float(np.nanmedian(g)), 4)))
    path = ROOT / "results" / "explore" / "precond_calib.csv"
    old = list(csv.DictReader(open(path))) if path.exists() else []
    old = [r for r in old if r["model"] not in models]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "variant", "lam", "med_gain_all"])
        w.writeheader()
        w.writerows(old + rows)
    print(f"калибровка → {path.relative_to(ROOT)}")


def best_lam(model, variant):
    rows = [r for r in csv.DictReader(open(ROOT / "results" / "explore" / "precond_calib.csv"))
            if r["model"] == model and r["variant"] == variant]
    return float(max(rows, key=lambda r: float(r["med_gain_all"]))["lam"])


def mean_key_diag(model, texts):
    """Средний ключ по окну у каждой (слой, текст, голова): ‖k̄‖² и доля внедиагональной массы k̂k̂ᵀ, 1 − Σk̂_i⁴."""
    mt = meta(model)
    d = ROOT / "data" / "dumps" / model
    e, off = [], []
    for l in mt["layers"]:
        k = np.load(d / f"L{l:02d}.k.npy", mmap_mode="r")[texts].astype(np.float32).mean(1)    # [T', H, d]
        nrm = np.linalg.norm(k, axis=-1, keepdims=True)
        e.append((nrm[..., 0] ** 2))
        off.append(1 - ((k / nrm) ** 4).sum(-1))
    return float(np.median(e)), float(np.median(off))


def run(models):
    for model in models:
        for variant in VARIANTS:
            simulate(model, variant, best_lam(model, variant), "odd")


def extra(models):
    """Ориентиры eig<r> на нечётных текстах с λ, выбранным для dlr1."""
    for model in models:
        for variant in EXTRA:
            simulate(model, variant, best_lam(model, "dlr1"), "odd")


def boot_median(x, base, loaded, reps=1000, seed=42):
    """Медиана по головам выигрыша над base и 95% ДИ бутстрепом по текстам. x, base: [L, T, H]."""
    rng = np.random.default_rng(seed)
    T = x.shape[1]
    est = float(np.nanmedian(head_gain(x, base)[loaded]))
    bs = [np.nanmedian(head_gain(x[:, idx], base[:, idx])[loaded])
          for idx in (rng.integers(0, T, T) for _ in range(reps))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi)


def fmt(t):
    return f"{100 * t[0]:+.1f}% [{100 * t[1]:+.1f}; {100 * t[2]:+.1f}]"


def report():
    rows = []
    for model in MODELS:
        if not all((OUT / model / f"{v}_lam{best_lam(model, v):g}_odd.npy").exists() for v in VARIANTS):
            continue
        texts = split(model, "odd")
        base, rls = stage1_m1(model, "delta", texts), stage1_m1(model, "rls", texts)
        x = {v: np.load(OUT / model / f"{v}_lam{best_lam(model, v):g}_odd.npy") for v in VARIANTS}
        kappa = head_kappa(model)
        groups = {"все": np.ones_like(kappa, dtype=bool), "нагруженные": kappa >= 1}
        e, off = mean_key_diag(model, texts)
        for gname, mask in groups.items():
            if mask.sum() == 0:
                continue
            row = dict(model=model, heads=gname, n_heads=int(mask.sum()), texts=len(texts),
                       mean_key_energy=round(e, 3), mean_key_offdiag=round(off, 3))
            for v in VARIANTS:
                row[f"lam_{v}"] = best_lam(model, v)
                row[f"{v}_vs_delta"] = fmt(boot_median(x[v], base, mask))
            row["rls_vs_delta"] = fmt(boot_median(rls, base, mask))
            row["dlr1_vs_diag"] = fmt(boot_median(x["dlr1"], x["diag"], mask))
            row["full_vs_dlr1"] = fmt(boot_median(x["full"], x["dlr1"], mask))
            lam1 = best_lam(model, "dlr1")
            for v in EXTRA:
                f = OUT / model / f"{v}_lam{lam1:g}_odd.npy"
                row[f"{v}_vs_delta"] = fmt(boot_median(np.load(f), base, mask)) if f.exists() else ""
            f = OUT / model / f"eig1_lam{lam1:g}_odd.npy"
            row["dlr1_vs_eig1"] = fmt(boot_median(x["dlr1"], np.load(f), mask)) if f.exists() else ""
            rows.append(row)
    path = ROOT / "results" / "explore" / "precond.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"→ {path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "calib", "run", "extra", "report", "deff"])
    ap.add_argument("models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    if a.mode == "check":
        check()
    elif a.mode == "calib":
        calib(a.models)
    elif a.mode == "run":
        run(a.models)
    elif a.mode == "extra":
        extra(a.models)
    elif a.mode == "deff":
        deff(a.models)
    else:
        report()


if __name__ == "__main__":
    sys.exit(main())
