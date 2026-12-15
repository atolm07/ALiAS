"""Числа статьи «анизотропия ключей и правило записи», которых нет в results/ в готовом виде. Всё — на процессоре.

Подкоманды:
  reference — почему эталон «истинной ковариации» u = Ro⁺k/(kᵀRo⁺k) проигрывает дельте на ключах DeltaNet 340M.
              Три постановки на одних и тех же A и шуме: пары — первые n ключей текста по порядку (как в опыте
              регрессии в контексте без обучения); те же пары вперемешку; пары и запросы — случайные позиции текста.
              72 головы (по 3 на слой, выбраны случайно до счёта, сид 42), около получаса на 8 потоках;
  share     — доля пути до РМНК на ключах трёх моделей с бутстреп-ДИ по текстам (по сохранённым рискам опыта
              без обучения, data/icl_regression/real/);
  blockrls  — точность блочного РМНК по обратному корню (T Tᵀ = P⁻¹) в fp32 против fp64 на ключах GDN 340M;
  derived   — производные числа текста статьи из таблиц results/ (медианы, размахи, отношения);
  all       — share, blockrls и derived (reference считается отдельно: он долгий).
Выход — results/paper_anisotropy/; сырые риски reference по ходу счёта — data/paper_anisotropy/.

Запуск: CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/paper_anisotropy.py <подкоманда>
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from exactcache import icl  # noqa: E402

OUT = ROOT / "results/paper_anisotropy"
RAWDIR = ROOT / "data/paper_anisotropy"
RES = ROOT / "results"
SEED = 42
F64 = torch.float64


def write_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ====================================================================== reference: три постановки
D, N_PAIRS, NQ, TAIL, TTEXT, NT = 128, 1280, 256, 512, 2048, 32
DVS = DVN = 32                      # столбцы сигнала и шума в значениях
S2 = 0.01
SIG = math.sqrt(S2)
BETAS = torch.tensor([0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6], dtype=F64)
EVEN, ODD = torch.arange(0, NT, 2), torch.arange(1, NT, 2)
RTOL = 1e-10
SETTINGS = {"order": "пары по порядку текста", "shuffled": "те же пары вперемешку",
            "positions": "пары и запросы — случайные позиции текста"}
REF_HEADS = {L: sorted(np.random.default_rng(SEED + L).choice(8, 3, replace=False).tolist()) for L in range(24)}


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def ref_dirs(Ro, X):
    """u = Ro⁺k / (kᵀRo⁺k): псевдообратная с порогом 10⁻¹⁰·λ_max, как truecov_dirs опыта без обучения."""
    ev, V = torch.linalg.eigh(Ro)
    inv = torch.where(ev > RTOL * ev[:, -1:], 1 / ev.clamp(min=1e-300), torch.zeros_like(ev))
    Y = ((X @ V) * inv[:, None]) @ V.transpose(1, 2)
    return Y / (Y * X).sum(-1, keepdim=True)


def run_states(X, Vv, U, betas):
    """S ← S + β·u·(v − Sᵀk)ᵀ при постоянной β, для всех β сразу → S [nβ, B, d, w]."""
    nb, B, w = len(betas), X.shape[0], Vv.shape[-1]
    S = torch.zeros(nb, B, X.shape[-1], w, dtype=F64)
    bb = betas.view(nb, 1, 1, 1)
    for t in range(X.shape[1]):
        r = Vv[None, :, t] - torch.einsum("nbdw,bd->nbw", S, X[:, t])
        S += bb * U[None, :, t, :, None] * r[:, :, None, :]
    return S


def text_risks(S, A, Q):
    """Риск по текстам: среднее по запросам ‖Mᵀq‖² / среднее ‖Aᵀq‖², M = S_A − A + σ·S_ε → [nβ, B]."""
    E, N = S[..., :DVS] - A[None], S[..., DVS:]
    qE, qN = Q[None] @ E, Q[None] @ N
    err = (qE ** 2).sum(-1) + 2 * SIG * (qE * qN).sum(-1) + S2 * (qN ** 2).sum(-1)
    den = ((Q @ A) ** 2).sum(-1)
    return err.mean(-1) / den.mean(-1)


def rule_risks(X, Vv, U, A, Q):
    """β — по сетке на чётных текстах (средний риск), отчёт — на нечётных при выбранной β."""
    tune = text_risks(run_states(X[EVEN], Vv[EVEN], U[EVEN], BETAS), A[EVEN], Q[EVEN]).mean(1)
    ib = int(torch.argmin(tune))
    rk = text_risks(run_states(X[ODD], Vv[ODD], U[ODD], BETAS[ib:ib + 1]), A[ODD], Q[ODD])[0]
    return float(BETAS[ib]), ib in (0, len(BETAS) - 1), rk.tolist()


def reference_head(L, h, kl):
    K = unit(torch.from_numpy(np.ascontiguousarray(kl[:, :, h])).to(F64))               # [32, 2048, d]
    g = torch.Generator().manual_seed(SEED * 1000 + L * 8 + h)
    A = torch.randn(NT, D, DVS, generator=g, dtype=F64)
    Z = torch.randn(NT, N_PAIRS, DVN, generator=g, dtype=F64)
    ar = torch.arange(NT)[:, None]
    Ro = K.transpose(1, 2) @ K / TTEXT                                                   # второй момент всего текста
    qpos = torch.stack([torch.from_numpy(TTEXT - TAIL + np.random.default_rng(SEED + t).choice(TAIL, NQ, replace=False))
                        for t in range(NT)])
    X = K[:, :N_PAIRS]
    Q = K[ar, qpos]
    Vv = torch.cat([X @ A, Z], -1)
    perms = torch.stack([torch.from_numpy(np.random.default_rng(SEED + 1000 + t).permutation(N_PAIRS)) for t in range(NT)])
    Xs, Vs = X[ar, perms], Vv[ar, perms]
    pos = torch.stack([torch.from_numpy(np.random.default_rng(SEED + 2000 + t).permutation(TTEXT)) for t in range(NT)])
    Xp, Qp = K[ar, pos[:, :N_PAIRS]], K[ar, pos[:, N_PAIRS:N_PAIRS + NQ]]
    Vp = torch.cat([Xp @ A, Z], -1)
    data = {"order": (X, Vv, Q), "shuffled": (Xs, Vs, Q), "positions": (Xp, Vp, Qp)}
    out = {"layer": L, "head": h}
    for s, (Xr, Vr, Qr) in data.items():
        for rule, U in (("delta", Xr), ("reference", ref_dirs(Ro, Xr))):
            beta, edge, rk = rule_risks(Xr, Vr, U, A, Qr)
            out[f"{s}|{rule}"] = {"beta": beta, "edge": edge, "risk": rk}
    return out


def reference(threads: int):
    torch.set_num_threads(threads)
    RAWDIR.mkdir(parents=True, exist_ok=True)
    raw = RAWDIR / "reference_heads.jsonl"
    done = set()
    if raw.exists():
        done = {(r["layer"], r["head"]) for r in map(json.loads, raw.read_text().splitlines())}
    dump = ROOT / "data/dumps/deltanet-340m"
    t_all = time.time()
    for L in range(24):
        kl = np.load(dump / f"L{L:02d}.k.npy", mmap_mode="r")
        for h in REF_HEADS[L]:
            if (L, h) in done:
                continue
            t0 = time.time()
            r = reference_head(L, h, kl)
            r["sec"] = round(time.time() - t0, 1)
            with raw.open("a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            rooms = {s: np.mean(r[f"{s}|delta"]["risk"]) / np.mean(r[f"{s}|reference"]["risk"]) for s in SETTINGS}
            print(f"L{L:02d} h{h}: запас " + ", ".join(f"{s} {v:.3f}" for s, v in rooms.items()) + f"; {r['sec']:.0f} с",
                  flush=True)
    reference_summary(raw)
    print(f"всего {time.time() - t_all:.0f} с", flush=True)


def reference_summary(raw: Path):
    rows = [json.loads(x) for x in raw.read_text().splitlines()]
    rows.sort(key=lambda r: (r["layer"], r["head"]))
    long = []
    for r in rows:
        for s in SETTINGS:
            for rule in ("delta", "reference"):
                c = r[f"{s}|{rule}"]
                for i, v in enumerate(c["risk"]):
                    long.append({"layer": r["layer"], "head": r["head"], "setting": s, "rule": rule, "beta": c["beta"],
                                 "beta_on_edge": c["edge"], "text": int(ODD[i]), "risk": v})
    write_rows(OUT / "reference_risks.csv", long)
    W = icl.boot_weights(len(ODD))
    summ = []
    for s, name in SETTINGS.items():
        rd = np.array([r[f"{s}|delta"]["risk"] for r in rows])                       # [головы, тексты]
        rr = np.array([r[f"{s}|reference"]["risk"] for r in rows])
        room = rd.mean(1) / rr.mean(1)
        boot = np.median((rd @ W.T) / (rr @ W.T), axis=0)
        lo, hi = icl.ci(boot)
        bd = np.array([r[f"{s}|delta"]["beta"] for r in rows])
        br = np.array([r[f"{s}|reference"]["beta"] for r in rows])
        summ.append({"setting": s, "setting_ru": name, "heads": len(rows), "room_median": round(float(np.median(room)), 4),
                     "room_lo": round(lo, 4), "room_hi": round(hi, 4),
                     "heads_room_gt1": round(float(np.mean(room > 1)), 4),
                     "risk_delta_median": float(np.median(rd.mean(1))), "risk_reference_median": float(np.median(rr.mean(1))),
                     "beta_delta_median": float(np.median(bd)), "beta_reference_median": float(np.median(br)),
                     "beta_on_edge_heads": int(sum(r[f"{s}|{x}"]["edge"] for r in rows for x in ("delta", "reference")))})
    write_rows(OUT / "reference_summary.csv", summ)
    for x in summ:
        print(f"{x['setting_ru']}: запас медиана {x['room_median']:.2f} [{x['room_lo']:.2f}; {x['room_hi']:.2f}], "
              f"голов с запасом > 1: {x['heads_room_gt1']:.0%}", flush=True)


# ====================================================================== share: доля пути до РМНК на ключах моделей
SHARE_THR = 0.38


def share():
    import icl_regression as R
    rows = []
    for model in R.MODELS:
        for shuffle in (False, True):
            heads = R.load_real(model, shuffle)
            nt = heads[0][2].test.shape[-1]
            W = icl.boot_weights(nt)
            vals, boots, rooms = [], [], []
            for layer, h, g, dg in heads:
                cell = R.MAIN
                rc = R.best_of(g, ("diag", "dlr1"), cell)
                r, rd, rr = g.risks(rc, cell), g.risks(("delta", "—"), cell), g.risks(("rls", "—"), cell)
                room = rd.mean() / rr.mean()
                if room < 1.5:
                    continue
                rooms.append(room)
                vals.append(icl.share(rd.mean(), r.mean(), rr.mean()))
                boots.append(icl.share(W @ rd, W @ r, W @ rr))
            vals = np.array(vals)
            lo, hi = icl.ci(np.median(np.stack(boots), axis=0))
            rows.append({"model": model, "order": "вперемешку" if shuffle else "исходный порядок", "heads": len(vals),
                         "excluded": len(heads) - len(vals), "texts": nt, "share_median": round(float(np.median(vals)), 4),
                         "share_lo": round(lo, 4), "share_hi": round(hi, 4),
                         "heads_ge_038": round(float(np.mean(vals >= SHARE_THR)), 4),
                         "heads_ge_07": round(float(np.mean(vals >= 0.7)), 4),
                         "delta_over_rls_median": round(float(np.median(rooms)), 3)})
            print(rows[-1], flush=True)
    write_rows(OUT / "real_share.csv", rows)


# ====================================================================== blockrls: точность в fp32
def blockrls():
    import bench_split as B
    d = ROOT / "data/dumps/gdn-340m"
    layers = json.loads((d / "meta.json").read_text())["layers"]
    get = lambda name: torch.from_numpy(np.concatenate([np.moveaxis(
        np.load(d / f"L{l:02d}.{name}.npy", mmap_mode="r")[:2], 2, 1).reshape(-1, 2048, B.D)
        for l in (layers[0], layers[-1])]).astype(np.float64))
    K, V = get("k"), get("v")
    lam = 1e-3

    def run(dtype):
        k, v = K.to(dtype), V.to(dtype)
        S = torch.zeros(k.shape[0], B.D, B.D, dtype=dtype)
        T = torch.eye(B.D, dtype=dtype).repeat(k.shape[0], 1, 1) / lam ** 0.5
        Z = []
        for c in range(0, k.shape[1], B.C):
            z, S, T = B.rls_chunk(k[:, c:c + B.C], v[:, c:c + B.C], k[:, c:c + B.C], S, T)
            Z.append(z)
        return torch.cat(Z, 1).double(), S.double(), (T @ T.mT).double()

    ref, out = run(torch.float64), run(torch.float32)
    err = [float((a - b).norm() / b.norm()) for a, b in zip(out, ref)]
    row = {"source": f"GDN 340M, слои {layers[0]} и {layers[-1]}, 2 текста", "sequences": int(K.shape[0]),
           "tokens": int(K.shape[1]), "blocks": int(K.shape[1] // B.C), "d": B.D, "lam": lam,
           "err_output": err[0], "err_state": err[1], "err_pinv": err[2]}
    print(row, flush=True)
    write_rows(OUT / "block_rls_accuracy.csv", [row])


# ====================================================================== derived: производные числа текста
def derived() -> list[dict]:
    """Производные числа статьи. Каждая строка: ключ, значение, источник, как получено."""
    out = []

    def add(key, value, source, how):
        out.append({"key": key, "value": float(value), "source": source, "how": how})

    # доля пути до РМНК у эталона «истинной ковариации» (σ² = 0,01), 16 анизотропных семейств
    rc = pd.read_csv(RES / "icl_regression/rules_cells.csv")
    t = rc[(rc.rule == "truecov") & (rc.sigma2 == 0.01) & (rc.family != "iso")]
    for load in (2, 4, 10):
        v = t[t.load == load].f_rls
        add(f"truecov_frls_min_n{load}", v.min(), "results/icl_regression/rules_cells.csv", "rule = truecov, σ² = 0,01, без iso: минимум f_rls")
        add(f"truecov_frls_max_n{load}", v.max(), "results/icl_regression/rules_cells.csv", "то же: максимум")
        add(f"truecov_frls_median_n{load}", v.median(), "results/icl_regression/rules_cells.csv", "то же: медиана по 16 семействам")
    crit = {"common-0.6": "общая 0,6", "axes-100": "оси κ = 100", "strong-4-30": "4 направления κ = 30"}
    for fam in crit:
        v = t[(t.load == 10) & (t.family == fam)].f_rls.iloc[0]
        add(f"truecov_frls_{fam}", v, "results/icl_regression/rules_cells.csv", "n/d = 10: f_rls эталона в семействе критерия")
        add(f"threshold_07_{fam}", 0.7 * v, "results/icl_regression/rules_cells.csv", "0,7 · f_rls эталона (Ан5)")
    # «только шаг» на изотропных ключах (главная ячейка)
    # диагностики ключей по всем головам (исходный порядок, по всему тексту)
    for model in ("deltanet-340m", "qwen3.5-0.8b", "gdn-340m"):
        h = pd.read_csv(RES / f"icl_regression/real_{model}_heads.csv")
        h = h[h.order == "исходный порядок"]
        for col in ("mean_share", "axial", "conc1", "conc4", "kappa"):
            add(f"keys_{model}_{col}", h[col].median(), f"results/icl_regression/real_{model}_heads.csv", f"медиана {col} по головам")
        add(f"keys_{model}_heads", len(h), f"results/icl_regression/real_{model}_heads.csv", "число голов")
    ks = pd.read_csv(RES / "precond_finetune/analysis/key_stats.csv")
    add("deltanet_common_k_gt09", (ks.common_k > 0.9).sum(), "results/precond_finetune/analysis/key_stats.csv", "голов с общей составляющей ключа > 0,9")
    add("deltanet_common_k_gt05", (ks.common_k > 0.5).sum(), "results/precond_finetune/analysis/key_stats.csv", "голов с общей составляющей ключа > 0,5")
    add("deltanet_common_q_gt07", (ks.common_q > 0.7).sum(), "results/precond_finetune/analysis/key_stats.csv", "голов, где запрос > 0,7 из общей составляющей")
    add("deltanet_common_q_median", ks.common_q.median(), "results/precond_finetune/analysis/key_stats.csv", "медиана доли общей составляющей запроса")
    # самочтение на выгрузках: размах выигрышей по моделям (все головы) и линейная доля пути
    pc = pd.read_csv(RES / "explore/precond.csv")
    pa = pc[pc.heads == "все"]
    num = lambda s: float(str(s).split("%")[0])
    for col in ("diag_vs_delta", "dlr1_vs_delta", "full_vs_delta", "rls_vs_delta", "dlr1_vs_diag", "dlr1_vs_eig1"):
        v = pa[col].map(num)
        add(f"dumps_{col}_min", v.min(), "results/explore/precond.csv", f"{col}, все головы: минимум по моделям, %")
        add(f"dumps_{col}_max", v.max(), "results/explore/precond.csv", f"{col}, все головы: максимум по моделям, %")
    for _, r in pa.iterrows():
        dg, dl, fu, e16 = (num(r[c]) for c in ("diag_vs_delta", "dlr1_vs_delta", "full_vs_delta", "eig16_vs_delta"))
        add(f"dumps_linshare_rank1_{r.model}", (dl - dg) / (fu - dg), "results/explore/precond.csv",
            "(Д15 − диагональ) / (точное направление − диагональ) по выигрышам самочтения")
        add(f"dumps_linshare_eig16_{r.model}", (e16 - dg) / (fu - dg), "results/explore/precond.csv",
            "(16 главных направлений − диагональ) / (точное направление − диагональ)")
    for _, r in pa.iterrows():
        add(f"dumps_mean_key_energy_{r.model}", r.mean_key_energy, "results/explore/precond.csv", "доля квадрата нормы ключа у среднего ключа")
    # шаг слоя 0 в малой языковой модели: первый и последний отрезок позиций
    for rule in ("delta", "diag_s", "diag_sf", "dlr1_sf"):
        w = json.loads((RES / f"lm_small/runs/{rule}-L6-d256-st6000-lr0.004-s42.json").read_text())["write"]
        add(f"lm_step0_first_{rule}", w["step0"][0], f"results/lm_small/runs/{rule}-L6-d256-st6000-lr0.004-s42.json", "шаг слоя 0, позиции 0–256")
        add(f"lm_step0_last_{rule}", w["step0"][-1], f"results/lm_small/runs/{rule}-L6-d256-st6000-lr0.004-s42.json", "шаг слоя 0, позиции 1536–2047")
    lm = pd.read_csv(RES / "lm_small/criterion.csv")
    rare = lm[(lm.rule == "diag_s") & (lm.metric == "повторы с редкой парой (М1)")].tokens.iloc[0]
    alltok = lm[(lm.rule == "diag_s") & (lm.metric == "все токены (М2)")].tokens.iloc[0]
    add("lm_rare_tokens_share", rare / alltok, "results/lm_small/criterion.csv", "доля токенов «повтор с редкой парой»")
    # MQAR: точный РМНК без подбора скорости
    mq = pd.read_csv(RES / "precond_mqar/summary.csv")
    add("mqar_rls_n90_median", mq[mq.rule == "rls"].N90.median(), "results/precond_mqar/summary.csv", "медиана N90 точного РМНК по сидам")
    add("mqar_delta_n90_median", mq[mq.rule == "delta"].N90.median(), "results/precond_mqar/summary.csv", "медиана N90 дельты по сидам")
    mq2 = pd.read_csv(RES / "precond_mqar2/summary.csv")
    for rule in ("delta", "diag_s", "dlr1_s"):
        add(f"mqar2_{rule}_n90_median", mq2[mq2.rule == rule].N90.median(), "results/precond_mqar2/summary.csv", f"медиана N90 {rule} по сидам")
    # обученный слой: во сколько раз своё правило лучше обученной дельты (медиана по сидам)
    for path, fam in (("icl_trained_v2", "axes-100"), ("icl_trained_v2", "strong-4-30"), ("icl_trained_v2_qkx", "common-0.6")):
        c = pd.read_csv(RES / f"{path}/criterion.csv")
        c = c[(c.family == fam) & (c.seed != "итог")]
        add(f"trained_gain_{fam}", 1 / c.ratio.astype(float).median(), f"results/{path}/criterion.csv", "1 / медиана отношения рисков по сидам")
        add(f"trained_share_{fam}", c.share.astype(float).median(), f"results/{path}/criterion.csv", "медиана доли пути по сидам")
    # замер блочного РМНК на видеокарте: во сколько раз дороже блока дельты
    bs = pd.read_csv(RES / "explore/bench_split.csv")
    for B in (16, 768):
        g = bs[(bs.B == B) & (bs.device == "cuda")].set_index("task").ms
        add(f"bench_rls_over_delta_B{B}", g["rls_chunk"] / g["delta_chunk"], "results/explore/bench_split.csv", f"rls_chunk / delta_chunk, B = {B}, видеокарта")
        add(f"bench_qr_over_rls_B{B}", g["rls_chunk_qr"] / g["rls_chunk"], "results/explore/bench_split.csv", f"rls_chunk_qr / rls_chunk, B = {B}")
        add(f"bench_cg10_over_rls_B{B}", g["cg10"] / g["rls_chunk"], "results/explore/bench_split.csv", f"cg10 / rls_chunk, B = {B}")
    return out


def write_derived():
    rows = derived()
    write_rows(OUT / "derived.csv", rows)
    print(f"derived.csv: {len(rows)} строк", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["reference", "reference-summary", "share", "blockrls", "derived", "all"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "reference":
        reference(a.threads)
    elif a.what == "reference-summary":
        reference_summary(RAWDIR / "reference_heads.jsonl")
    if a.what in ("share", "all"):
        share()
    if a.what in ("blockrls", "all"):
        torch.set_num_threads(a.threads)
        blockrls()
    if a.what in ("derived", "all"):
        write_derived()


if __name__ == "__main__":
    main()
