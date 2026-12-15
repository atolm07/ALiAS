"""Разведка (вне плана): «диагональ + ранг 1» вместе с шагом от нагрузки. Обучений нет, строк в experiments.csv нет.

До сих пор предобусловливатель менял только направление записи u = Mk/(kᵀMk), а шаг β оставался от модели. РМНК —
та же запись с шагом g/(1 + g), g = kᵀP⁻¹k (путеводитель, Д12): чем полнее память вдоль ключа, тем слабее запись.
Вопрос: сколько от разрыва «дельта → РМНК» берёт дешёвое правило, где и направление, и шаг считаются по
«диагонали + ранг 1» (суммы k и k², O(d) на шаг)?

    <направление>     — u от варианта (delta, diag, dlr1, full), шаг β;
    <направление>_s   — то же направление, шаг g̃/(1 + g̃), g̃ = kᵀMk с тем же приближением M ≈ P⁻¹; β модели не нужен.
                        full_s — это РМНК без весов.

  toy   — случайные ключи как в MQAR (d_k = 32, d_v = 64, 4096 значений): точность чтения всех N пар и порог N90.
          Ключи: общая составляющая с долей c квадрата нормы. Прогноз для слоя, обученного с нуля.
  dumps — М1 в точке t = n на выгрузках готовых моделей (как scripts/explore_precond.py: λ по чётным текстам,
          отчёт по нечётным, бутстреп по текстам).

  PYTHONPATH=src:scripts .venv/bin/python scripts/explore_step.py toy
  PYTHONPATH=src:scripts .venv/bin/python scripts/explore_step.py dumps deltanet-340m gdn-340m
Сводки — results/explore/step_toy.csv, step_dumps.csv; массивы — data/explore/step/.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
F64 = torch.float64
LAMS = (1e-3, 1e-2, 1e-1, 1.0)
TOY_LAMS = (1e-2, 1e-1, 0.3, 1.0, 3.0)        # при шаге от нагрузки первый шаг равен 1/(1 + λ)
DIRS = ("delta", "diag", "dlr1", "full")


def direction(k, kind, lam, s1, s2, cnt, Pinv):
    """M k для приближения M ≈ P⁻¹ (не нормировано): k, s1, s2 — [B, d] fp64, cnt — число прошлых ключей."""
    if kind == "delta":
        return k
    if kind == "diag":
        return k / (lam + s2)
    if kind == "dlr1":
        if cnt == 0:
            return k / lam
        dc = lam + (s2 - s1 * s1 / cnt).clamp(min=0)
        a = s1 / cnt ** 0.5
        dk, da = k / dc, a / dc
        return dk - da * ((a * dk).sum(-1, keepdim=True) / (1 + (a * da).sum(-1, keepdim=True)))
    if kind == "full":
        return (Pinv @ k.unsqueeze(-1)).squeeze(-1)
    raise ValueError(kind)


def write_all(K, V, kind, step, lam, beta=None, marks=(), dtype=F64):
    """Онлайн-запись всех пар. K: [B, n, d_k], V: [B, n, d_v] (на устройстве счёта).
    step: "beta" (β из beta: число или [B, n]), "kappa" (1/(1 + t/d_k)), "lev" (g̃/(1 + g̃)).
    Возвращает конечное состояние и состояния в точках marks (после записи marks[i] пар)."""
    B, n, dk = K.shape
    dev = K.device
    S = torch.zeros(B, dk, V.shape[-1], device=dev, dtype=dtype)
    s1 = torch.zeros(B, dk, device=dev, dtype=F64)
    s2 = torch.zeros(B, dk, device=dev, dtype=F64)
    Pinv = torch.eye(dk, device=dev, dtype=F64).repeat(B, 1, 1) / lam if kind == "full" else None
    snaps = {}
    for t in range(n):
        k64 = K[:, t].to(F64)
        mk = direction(k64, kind, lam, s1, s2, t, Pinv)
        g = (k64 * mk).sum(-1, keepdim=True)
        u = mk / g
        if step == "beta":
            b = beta if not torch.is_tensor(beta) else beta[:, t].to(F64).unsqueeze(-1)
        elif step == "kappa":
            b = 1.0 / (1.0 + t / dk)
        else:
            assert kind != "delta"
            b = g / (1 + g)
        k = K[:, t].to(dtype)
        r = V[:, t].to(dtype) - (k.unsqueeze(1) @ S).squeeze(1)
        S.baddbmm_((b * u).to(dtype).unsqueeze(2), r.unsqueeze(1))
        s1 += k64
        s2 += k64 * k64
        if kind == "full":
            Pinv.baddbmm_((mk / (1 + g)).unsqueeze(2), mk.unsqueeze(1), alpha=-1)
        if t + 1 in marks:
            snaps[t + 1] = S.clone()
    return S, snaps


# ---------------------------------------------------------------------------------------------------------------------

def toy(a):
    from exactcache.mqar import threshold
    dk, dv, nv, B = 32, 64, 4096, a.trials
    Ns = list(range(8, a.n_max + 1, 8))
    rows = []
    for c in a.common:
        g = torch.Generator().manual_seed(42)
        mu = torch.nn.functional.normalize(torch.randn(dk, generator=g, dtype=F64), dim=0)
        z = torch.randn(B, a.n_max, dk, generator=g, dtype=F64)
        z = torch.nn.functional.normalize(z - (z @ mu).unsqueeze(-1) * mu, dim=-1)
        K = c ** 0.5 * mu + (1 - c) ** 0.5 * z                       # ‖k‖ = 1, ‖среднее‖² = c
        code = torch.nn.functional.normalize(torch.randn(nv, dv, generator=g, dtype=F64), dim=-1)
        idx = torch.randint(nv, (B, a.n_max), generator=g)
        V = code[idx]

        def acc_curve(kind, step, lam, beta=None):
            _, snaps = write_all(K, V, kind, step, lam, beta, marks=Ns)
            return {N: ((K[:, :N] @ snaps[N]) @ code.T).argmax(-1).eq(idx[:, :N]).double().mean().item() for N in Ns}

        cands = {"delta": [("delta", "beta", 0.0, b) for b in (1.0, 0.7, 0.5, 0.3)],
                 "delta, шаг 1/(1 + t/d)": [("delta", "kappa", 0.0, None)]}
        for kind in DIRS[1:]:
            cands[kind] = [(kind, "beta", lam, b) for lam in TOY_LAMS for b in (1.0, 0.7, 0.5, 0.3)]
            cands[kind + "_s"] = [(kind, "lev", lam, None) for lam in TOY_LAMS]
        for name, cc in cands.items():
            best = None
            for kind, step, lam, beta in cc:
                acc = acc_curve(kind, step, lam, beta)
                mean = float(np.mean([acc[N] for N in Ns if N <= 128]))      # как N ~ U{4…128} при обучении этапа 4а
                if best is None or mean > best[0]:
                    best = (mean, acc, lam, beta)
            mean, acc, lam, beta = best
            rows.append(dict(common=c, rule=name, lam=lam, beta="" if beta is None else beta, N90=round(threshold(acc), 1),
                             N50=round(threshold(acc, 0.5), 1), mean_acc=round(mean, 4),
                             **{f"acc_{N}": round(acc[N], 4) for N in (32, 64, 96, 128, 160)}))
            print(f"c = {c:g}  {name:24s} λ = {lam:<6g} β = {str(beta):5s} N90 = {rows[-1]['N90']:6.1f}  N50 = {rows[-1]['N50']:6.1f}  "
                  + " ".join(f"{N}:{acc[N]:.2f}" for N in (32, 64, 96, 128, 160)), flush=True)
    out = ROOT / "results/explore/step_toy.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("→", out)


# ---------------------------------------------------------------------------------------------------------------------

def dumps(a):
    import explore_precond as EP
    OUT = ROOT / "data/explore/step"
    rows = []
    for model in a.models:
        mt = EP.meta(model)
        L, H, dk, dv = len(mt["layers"]), mt["heads"], mt["d_k"], mt["d_v"]

        def sim(name, lam, part):
            path = OUT / model / f"{name}_lam{lam:g}_{part}.npy"
            if path.exists():
                return np.load(path)
            kind = name[:-2]
            texts = EP.split(model, part)
            per_seq = dk * dv * 4 + (dk * dk * 8 if kind == "full" else 0) + 64 * (dk + dv) * 4
            group = max(1, int(EP.GPU_BUDGET // (per_seq * len(texts) * H)))
            res, t0 = [], time.time()
            for g0 in range(0, L, group):
                ls = mt["layers"][g0:g0 + group]
                K, V, _ = EP.load(model, ls, texts)
                S = torch.cat([write_all(K[s:s + 256].cuda(), V[s:s + 256].cuda(), kind, "lev", lam, dtype=torch.float32)[0]
                               for s in range(0, K.shape[0], 256)])
                res.append(EP.m1_final(K, V, S).numpy().reshape(len(ls), len(texts), H))
                del K, V, S
                torch.cuda.empty_cache()
            arr = np.concatenate(res)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, arr)
            print(f"  {model} {name} λ={lam:g} {part}: {time.time() - t0:.0f} с, медиана М1 {np.nanmedian(arr):.4f}", flush=True)
            return arr

        even, odd = EP.split(model, "even"), EP.split(model, "odd")
        base_e, base_o = EP.stage1_m1(model, "delta", even), EP.stage1_m1(model, "delta", odd)
        rls_o = EP.stage1_m1(model, "rls", odd)
        row = dict(model=model, heads=L * H, texts=len(odd))
        for kind in ("diag", "dlr1", "full"):
            lam_d = EP.best_lam(model, kind)
            old = EP.simulate(model, kind, lam_d, "odd")
            row[f"{kind}"] = EP.fmt(EP.boot_median(old, base_o, None))
            name = kind + "_s"
            lams = (1e-3,) if kind == "full" else a.lams                # full_s — РМНК этапа 1 (λ = 10⁻³): проверка
            cal = {lam: float(np.nanmedian(EP.head_gain(sim(name, lam, "even"), base_e))) for lam in lams}
            lam = max(cal, key=cal.get)
            new = sim(name, lam, "odd")
            row[f"lam_{name}"] = lam
            row[name] = EP.fmt(EP.boot_median(new, base_o, None))
            row[f"{name}_vs_{kind}"] = EP.fmt(EP.boot_median(new, old, None))
            if kind == "full":
                row["full_s_minus_rls"] = f"{np.nanmax(np.abs(np.nanmean(new, 1) / np.nanmean(rls_o, 1) - 1)):.1e}"
        row["rls"] = EP.fmt(EP.boot_median(rls_o, base_o, None))
        new, full_s = sim("dlr1_s", row["lam_dlr1_s"], "odd"), rls_o
        gap = 1 - np.nanmean(new, 1) / np.nanmean(base_o, 1), 1 - np.nanmean(full_s, 1) / np.nanmean(base_o, 1)
        row["dlr1_s_share_of_rls"] = f"{np.nanmedian(gap[0]) / np.nanmedian(gap[1]):.2f}"
        rows.append(row)
        print(row, flush=True)
    out = ROOT / "results/explore/step_dumps.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("→", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("toy", "dumps"))
    ap.add_argument("models", nargs="*", default=["deltanet-340m"])
    ap.add_argument("--trials", type=int, default=256)
    ap.add_argument("--n-max", type=int, default=200)
    ap.add_argument("--common", type=float, nargs="+", default=[0.0, 0.2, 0.4])
    ap.add_argument("--lams", type=float, nargs="+", default=list(LAMS))
    a = ap.parse_args()
    {"toy": toy, "dumps": dumps}[a.mode](a)
