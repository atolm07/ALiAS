"""Этап РК-А: регрессия в контексте без обучения — форма анизотропии ключей × дешёвое правило записи.

  PYTHONPATH=src .venv/bin/python scripts/icl_regression.py pilot             # время и пик видеопамяти
  PYTHONPATH=src .venv/bin/python scripts/icl_regression.py run               # синтетика: все семейства
  PYTHONPATH=src .venv/bin/python scripts/icl_regression.py real --model deltanet-340m   # настоящие ключи
  PYTHONPATH=src .venv/bin/python scripts/icl_regression.py report            # сводки в results/icl_regression/

Синтетика: на семейство 512 подборочных последовательностей (блоки 0–1) и 2048 отчётных (блоки 2–9). Подбор — все
конфигурации из сеток `exactcache.icl` на подборочных; для каждой пары (правило, клетка) и каждой ячейки (нагрузка, шум)
выбирается конфигурация с наименьшим средним риском; на отчётных считаются только выбранные. Контроль К4 — выбранные
конфигурации на первых 64 отчётных последовательностях в fp64 против fp32.
Настоящие ключи: подбор на чётных текстах, отчёт — на нечётных, отдельно для каждой головы; контроль — те же пары
вперемешку. Сырые данные — `data/icl_regression/`, сводки — `results/icl_regression/`.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from exactcache import icl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/icl_regression"
RES = ROOT / "results/icl_regression"
DUMPS = ROOT / "data/dumps"
MODELS = ("deltanet-340m", "qwen3.5-0.8b", "gdn-340m")
N_K4 = 64


def log_to(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(*a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log


def unit_of(c: icl.Cfg) -> str:
    return "base" if c.rule in ("delta", "truecov") else c.rule


def cfg_arrays(cfgs) -> dict:
    f = lambda x: np.nan if x is None else x
    return {"cfg_rule": np.array([c.rule for c in cfgs]), "cfg_cell": np.array([c.cell for c in cfgs]),
            "cfg_lam": np.array([f(c.lam) for c in cfgs]), "cfg_beta": np.array([f(c.beta) for c in cfgs]),
            "cfg_mu": np.array([f(c.mu) for c in cfgs]), "cfg_delta": np.array([f(c.delta) for c in cfgs])}


def select(cfgs, mean: np.ndarray, rcs) -> np.ndarray:
    """Для каждой пары (правило, клетка) — номер конфигурации с наименьшим средним риском на подборе.
    mean [C, …ячейки] → [len(rcs), …ячейки]."""
    member = {rc: [] for rc in rcs}
    for i, c in enumerate(cfgs):
        for rc in icl.cfg_rule_cells(c):
            if rc in member:
                member[rc].append(i)
    out = np.empty((len(rcs),) + mean.shape[1:], dtype=np.int64)
    for a, rc in enumerate(rcs):
        idx = np.array(member[rc])
        out[a] = idx[np.argmin(mean[idx], axis=0)]
    return out


def tune_all(data: dict, n: int, snaps, real: bool, cache=None):
    """Все конфигурации на всех последовательностях данных: (список конфигураций, риски [C, n, NS, NN])."""
    cfgs, risks = [], []
    for unit in icl.units(real):
        cs = icl.unit_configs(unit)
        risks.append(icl.evaluate(data, unit, {0: cs}, {0: (0, n)}, snaps, cache=cache)[0])
        cfgs += cs
    return cfgs, torch.cat(risks).numpy()


def by_unit(cfgs, idx) -> dict:
    out = {}
    for i in idx:
        out.setdefault(unit_of(cfgs[i]), []).append(int(i))
    return out


def sub(data: dict, n: int) -> dict:
    return {k: v[:n] for k, v in data.items() if torch.is_tensor(v)}


def cat_data(blocks) -> dict:
    out = {k: torch.cat([b[k] for b in blocks]) for k in blocks[0] if torch.is_tensor(blocks[0][k])}
    out["diag"] = {k: np.concatenate([b["diag"][k] for b in blocks]) for k in blocks[0]["diag"]}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Синтетика
# ---------------------------------------------------------------------------------------------------------------------

def synth_family(fam: str, dev: str, log) -> dict:
    t0 = time.time()
    snaps = tuple(L * icl.D_KEY for L in icl.LOADS)
    nb_tune = icl.N_TUNE // icl.GEN_BLOCK
    tune = cat_data([icl.synth_block(fam, b, device=dev) for b in range(nb_tune)])
    cfgs, risks = tune_all(tune, icl.N_TUNE, snaps, real=False, cache={})
    mean = risks.mean(1)                                                         # [C, NS, NN]
    del tune, risks
    rcs = icl.rule_cells()
    sel = select(cfgs, mean, rcs)                                                # [n_rc, NS, NN]
    t_tune = time.time() - t0
    chosen = sorted(set(sel.ravel().tolist()))
    pos = {i: p for p, i in enumerate(chosen)}
    groups = by_unit(cfgs, chosen)
    test = np.empty((len(chosen), icl.N_TEST, len(snaps), len(icl.NOISES)))
    diag, k4 = [], None
    for bi in range(icl.N_TEST // icl.GEN_BLOCK):
        data = icl.synth_block(fam, nb_tune + bi, device=dev)
        cache = {}
        rows = slice(bi * icl.GEN_BLOCK, (bi + 1) * icl.GEN_BLOCK)
        for unit, idx in groups.items():
            r = icl.evaluate(data, unit, {0: [cfgs[i] for i in idx]}, {0: (0, icl.GEN_BLOCK)}, snaps, cache=cache)[0]
            test[[pos[i] for i in idx], rows] = r.numpy()
        diag.append(data["diag"])
        if bi == 0:                                                              # К4: fp64 на первых 64 отчётных
            d64 = sub(data, N_K4)
            r64 = np.empty((len(chosen), N_K4, len(snaps), len(icl.NOISES)))
            for unit, idx in groups.items():
                r = icl.evaluate(d64, unit, {0: [cfgs[i] for i in idx]}, {0: (0, N_K4)}, snaps, torch.float64)[0]
                r64[[pos[i] for i in idx]] = r.numpy()
            rel = np.abs(test[:, :N_K4] - r64) / r64
            relm = np.abs(test[:, :N_K4].mean(1) - r64.mean(1)) / r64.mean(1)
            k4 = (float(rel.max()), float(relm.max()))
        del data, cache
    rc_test = np.empty(sel.shape + (icl.N_TEST,))
    for a in range(sel.shape[0]):
        for s in range(sel.shape[1]):
            for j in range(sel.shape[2]):
                rc_test[a, s, j] = test[pos[int(sel[a, s, j])], :, s, j]
    out = {"rcs": np.array([f"{r}|{c}" for r, c in rcs]), "sel": sel, "tune_mean": mean, "test": rc_test,
           "snaps": np.array(snaps), "k4": np.array(k4), "time": np.array([t_tune, time.time() - t0]),
           **cfg_arrays(cfgs), **{f"diag_{k}": np.concatenate([dd[k] for dd in diag]) for k in diag[0]}}
    log(f"{fam}: подбор {t_tune:.0f} с, всего {time.time() - t0:.0f} с, выбрано конфигураций {len(chosen)}, "
        f"К4: max отн. разность {k4[0]:.2e} (по средним {k4[1]:.2e}), пик видеопамяти "
        f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} ГБ")
    return out


def cmd_run(a):
    dev = "cuda"
    log = log_to(RAW / "run.log")
    fams = a.fam or list(icl.FAMILIES)
    log(f"== синтетика {time.strftime('%Y-%m-%d %H:%M')}: семейства {fams}")
    for fam in fams:
        path = RAW / "synth" / f"{fam}.npz"
        if path.exists() and not a.force:
            log(f"{fam}: уже есть, пропуск")
            continue
        torch.cuda.reset_peak_memory_stats()
        out = synth_family(fam, dev, log)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)


# ---------------------------------------------------------------------------------------------------------------------
# Настоящие ключи
# ---------------------------------------------------------------------------------------------------------------------

def real_layers(model: str) -> list[int]:
    return sorted(int(p.name[1:3]) for p in (DUMPS / model).glob("L*.k.npy"))


def real_layer(model: str, layer: int, shuffle: bool, dev: str, log) -> dict:
    """Один слой: головы идут блоками; в блоке по каждому узлу входы считаются один раз на все тексты, затем подбор на
    чётных текстах, выбор по голове и отчёт на нечётных."""
    t0 = time.time()
    k = np.load(DUMPS / model / f"L{layer:02d}.k.npy", mmap_mode="r")
    n_text, _, H, d = k.shape
    loads = icl.LOADS if d <= 128 else (2, 4, 6)
    snaps = tuple(L * d for L in loads)
    NS, NN = len(snaps), len(icl.NOISES)
    even, odd = list(range(0, n_text, 2)), list(range(1, n_text, 2))
    nte, nto = len(even), len(odd)
    seed = icl.SEED * 7919 + MODELS.index(model) * 1009 + layer
    hb = max(1, int(2.6e7 // (n_text * snaps[-1] * d)))
    rcs = icl.rule_cells(real=True)
    rc_ix = {rc: a for a, rc in enumerate(rcs)}
    cfgs, off = [], {}
    for unit in icl.units(True):
        off[unit] = len(cfgs)
        cfgs += icl.unit_configs(unit)
    tune_mean = np.empty((len(cfgs), H, NS, NN))
    sel = np.empty((len(rcs), H, NS, NN), dtype=np.int64)
    test = np.empty((len(rcs), H, NS, NN, nto))
    diag = {}
    for h0 in range(0, H, hb):
        hs = list(range(h0, min(H, h0 + hb)))
        data = icl.real_block(k, hs, even + odd, snaps[-1], seed, shuffle, dev)
        tsl = {hl: (hl * n_text, hl * n_text + nte) for hl in range(len(hs))}
        esl = {hl: (hl * n_text + nte, (hl + 1) * n_text) for hl in range(len(hs))}
        cache = {}
        for unit in icl.units(True):
            cs, o = icl.unit_configs(unit), off[unit]
            r = icl.evaluate(data, unit, {hl: cs for hl in tsl}, tsl, snaps, cache=cache, keep=True)
            urcs = [rc for rc in rcs if any(rc in icl.cfg_rule_cells(c) for c in cs)]
            chosen = {}
            for hl, h in enumerate(hs):
                tune_mean[o:o + len(cs), h] = r[hl].mean(1).numpy()
                sl = select(cs, tune_mean[o:o + len(cs), h], urcs) + o
                for a, rc in enumerate(urcs):
                    sel[rc_ix[rc], h] = sl[a]
                chosen[hl] = sorted(set(sl.ravel().tolist()))
            rt = icl.evaluate(data, unit, {hl: [cfgs[i] for i in chosen[hl]] for hl in chosen}, esl, snaps,
                              cache=cache, keep=True)
            for hl, h in enumerate(hs):
                pos = {i: p for p, i in enumerate(chosen[hl])}
                for rc in urcs:
                    a = rc_ix[rc]
                    for s in range(NS):
                        for j in range(NN):
                            test[a, h, s, j] = rt[hl][pos[int(sel[a, h, s, j])], :, s, j].numpy()
            cache.pop(("prep", unit, torch.float32), None)
        for kk, v in data["diag"].items():
            diag.setdefault(kk, []).append(v.reshape(len(hs), n_text)[:, nte:])
        del data, cache
    out = {"rcs": np.array([f"{r}|{c}" for r, c in rcs]), "sel": sel, "tune_mean": tune_mean, "test": test,
           "snaps": np.array(snaps), "time": np.array([time.time() - t0]), **cfg_arrays(cfgs),
           **{f"diag_{kk}": np.concatenate(v) for kk, v in diag.items()}}
    log(f"{model} L{layer:02d}{' вперемешку' if shuffle else ''}: {time.time() - t0:.0f} с, "
        f"пик видеопамяти {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} ГБ")
    return out


def cmd_real(a):
    dev = "cuda"
    log = log_to(RAW / "run.log")
    layers = a.layers or real_layers(a.model)
    log(f"== настоящие ключи {a.model} {time.strftime('%Y-%m-%d %H:%M')}: слои {layers}")
    for shuffle in (False, True):
        for layer in layers:
            path = RAW / "real" / a.model / f"L{layer:02d}{'_shuf' if shuffle else ''}.npz"
            if path.exists() and not a.force:
                continue
            torch.cuda.reset_peak_memory_stats()
            out = real_layer(a.model, layer, shuffle, dev, log)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **out)


# ---------------------------------------------------------------------------------------------------------------------
# Пилот
# ---------------------------------------------------------------------------------------------------------------------

def cmd_pilot(a):
    dev = "cuda"
    log = log_to(RAW / "pilot.log")
    n_cfg = sum(len(icl.unit_configs(u)) for u in icl.units())
    log(f"== пилот {time.strftime('%Y-%m-%d %H:%M')}: конфигураций на семейство {n_cfg}, "
        f"на голову {sum(len(icl.unit_configs(u)) for u in icl.units(True))}")
    if not a.real:
        snaps = tuple(L * icl.D_KEY for L in icl.LOADS)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        tune = cat_data([icl.synth_block("axes-100", b, device=dev) for b in range(icl.N_TUNE // icl.GEN_BLOCK)])
        log(f"генерация 512 последовательностей: {time.time() - t0:.1f} с")
        cache = {}
        times = {}
        for unit in icl.units():
            t1 = time.time()
            cs = icl.unit_configs(unit)
            icl.evaluate(tune, unit, {0: cs}, {0: (0, icl.N_TUNE)}, snaps, cache=cache)
            torch.cuda.synchronize()
            times[unit] = time.time() - t1
        t_tune = time.time() - t0
        log("подбор по узлам, с: " + ", ".join(f"{u} {t:.1f}" for u, t in times.items()))
        log(f"подбор одного семейства: {t_tune:.0f} с, пик видеопамяти {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} ГБ")
        # отчётный блок: по 6 выбранных конфигураций на пару (правило, клетка) — оценка сверху
        t1 = time.time()
        data = icl.synth_block("axes-100", 2, device=dev)
        cache = {}
        for unit in icl.units():
            cs = icl.unit_configs(unit)
            icl.evaluate(data, unit, {0: cs[::max(1, len(cs) // 12)]}, {0: (0, icl.GEN_BLOCK)}, snaps, cache=cache)
        t_block = time.time() - t1
        est = len(icl.FAMILIES) * (t_tune + t_block * icl.N_TEST / icl.GEN_BLOCK)
        log(f"один отчётный блок (256 посл.): {t_block:.0f} с; оценка синтетики: {est / 60:.0f} мин")
    # настоящие ключи: один слой каждой модели целиком (подбор и отчёт, без записи на диск)
    if not a.synth:
        for model in MODELS:
            torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            real_layer(model, real_layers(model)[0], False, dev, log)
            t_layer = time.time() - t1
            n_layers = len(real_layers(model))
            log(f"{model}: слой {t_layer:.0f} с; слоёв {n_layers}; оценка модели с контролем вперемешку: "
                f"{2 * n_layers * t_layer / 60:.0f} мин")


# ---------------------------------------------------------------------------------------------------------------------
# Сводки
# ---------------------------------------------------------------------------------------------------------------------

MAIN = (2, 0)                    # ячейка критерия: третья нагрузка (n/d = 10; у GDN — 6) и σ² = 0,01
EXTRA = ("delta", "truecov", "rls", "stream4") + tuple(f"apa{k}" for k in icl.WINDOWS)
P1 = (("common-0.6", "dlr1"), ("axes-100", "diag"), ("strong-4-30", "stream4"))
THR, THR_LO, HARM = 0.7, 0.5, 1.05


def num(x, nd=2) -> str:
    """Число для таблиц по-русски: запятая, минус — длинный."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    s = f"{x:.{nd}f}".replace(".", ",")
    return s.replace("-", "−")


def sci(x: float) -> str:
    """Число в виде 2,7·10⁸."""
    m, e = f"{x:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m.replace('.', ',')}·10{str(int(e)).translate(sup)}"


class Group:
    """Одна группа последовательностей: семейство синтетики или голова настоящих ключей."""

    def __init__(self, rcs, sel, tune, test, cfg):
        self.rcs, self.sel, self.tune, self.test, self.cfg = rcs, sel, tune, test, cfg
        self.ix = {rc: i for i, rc in enumerate(rcs)}

    def risks(self, rc, cell):
        return self.test[(self.ix[rc],) + cell]

    def tune_risk(self, rc, cell):
        return self.tune[(int(self.sel[(self.ix[rc],) + cell]),) + cell]

    def params(self, rc, cell) -> dict:
        i = int(self.sel[(self.ix[rc],) + cell])
        return {k: float(self.cfg[k][i]) for k in ("lam", "beta", "mu", "delta")}

    def struct_rc(self, struct, cell):
        """Пара (правило, клетка) структуры, выбранная на подборе (наименьший риск подбора среди её клеток)."""
        if struct == "stream4":
            cands = [(m, c) for m in ("groups4", "fd4") for c in icl.cells_of(m)]
        elif struct in icl.STRUCTS:
            cands = [(struct, c) for c in icl.cells_of(struct)]
        else:
            cands = [(struct, "—")]
        cands = [rc for rc in cands if rc in self.ix]
        return min(cands, key=lambda rc: self.tune_risk(rc, cell)) if cands else None


def risk_ratio(g: Group, rc_a, rc_b, cell, W) -> tuple[float, tuple[float, float]]:
    """Риск a / риск b по средним и 95% ДИ бутстрепа (парного: одни последовательности). < 1 — a лучше b.
    В отличие от f, не зависит от запаса ячейки и годится и там, где запас меньше 1,5 или меньше 1."""
    a, b = g.risks(rc_a, cell), g.risks(rc_b, cell)
    return float(a.mean() / b.mean()), icl.ci((W @ a) / (W @ b))


def fstat(g: Group, rc, cell, W) -> dict:
    """Доля достижимого f и доля пути до РМНК с бутстреп-ДИ, запас ячейки, доля последовательностей лучше дельты."""
    r, rd = g.risks(rc, cell), g.risks(("delta", "—"), cell)
    rt, rr = g.risks(("truecov", "—"), cell), g.risks(("rls", "—"), cell)
    fb = icl.share(W @ rd, W @ r, W @ rt)
    fbr = icl.share(W @ rd, W @ r, W @ rr)
    return {"risk": r.mean(), "f": icl.share(rd.mean(), r.mean(), rt.mean()), "ci": icl.ci(fb), "fb": fb,
            "f_rls": icl.share(rd.mean(), r.mean(), rr.mean()), "ci_rls": icl.ci(fbr),
            "room": rd.mean() / rt.mean(), "better": float((r < rd).mean()), "ratio": r.mean() / rd.mean()}


def load_synth() -> dict:
    out = {}
    for fam in icl.FAMILIES:
        p = RAW / "synth" / f"{fam}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        rcs = [tuple(x.split("|")) for x in z["rcs"]]
        cfg = {k[4:]: z[k] for k in z.files if k.startswith("cfg_")}
        g = Group(rcs, z["sel"], z["tune_mean"], z["test"], cfg)
        g.k4, g.time = z["k4"], z["time"]
        g.diag = {k[5:]: z[k] for k in z.files if k.startswith("diag_")}
        out[fam] = g
    return out


def write_csv(path: Path, rows: list[dict]):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def md_table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def struct_list() -> list[str]:
    return list(icl.STRUCTS) + list(EXTRA)


def report_synth(G: dict, W, lines: list[str]) -> dict:
    """Все таблицы синтетики; возвращает итоги для общей сводки."""
    cells = [(s, j) for s in range(len(icl.LOADS)) for j in range(len(icl.NOISES))]
    rows_rc, rows_st = [], []
    F = {}                                                                   # (fam, struct, cell) → fstat
    for fam, g in G.items():
        for cell in cells:
            load, s2 = icl.LOADS[cell[0]], icl.NOISES[cell[1]]
            for rc in g.rcs:
                st = fstat(g, rc, cell, W)
                p = g.params(rc, cell)
                rows_rc.append({"family": fam, "family_ru": icl.FAMILY_RU[fam], "load": load, "sigma2": s2,
                                "rule": rc[0], "rule_ru": icl.rule_ru(rc[0]), "cell": rc[1], "cell_ru": icl.CELL_RU[rc[1]],
                                **p, "memory": icl.memory(rc[0], icl.D_KEY), "risk": st["risk"], "f": st["f"],
                                "f_lo": st["ci"][0], "f_hi": st["ci"][1], "f_rls": st["f_rls"],
                                "f_rls_lo": st["ci_rls"][0], "f_rls_hi": st["ci_rls"][1], "room": st["room"],
                                "frac_better": st["better"], "ratio_to_delta": st["ratio"],
                                "harm": st["ratio"] > HARM})
            for struct in struct_list():
                rc = g.struct_rc(struct, cell)
                if rc is None:
                    continue
                st = fstat(g, rc, cell, W)
                F[(fam, struct, cell)] = st
                rows_st.append({"family": fam, "family_ru": icl.FAMILY_RU[fam], "load": load, "sigma2": s2,
                                "structure": struct, "structure_ru": icl.rule_ru(struct), "chosen_rule": rc[0],
                                "chosen_cell": rc[1], **g.params(rc, cell),
                                "memory": icl.memory(rc[0] if struct != "stream4" else rc[0], icl.D_KEY),
                                "risk": st["risk"], "f": st["f"], "f_lo": st["ci"][0], "f_hi": st["ci"][1],
                                "f_rls": st["f_rls"], "f_rls_lo": st["ci_rls"][0], "f_rls_hi": st["ci_rls"][1],
                                "room": st["room"], "frac_better": st["better"], "ratio_to_delta": st["ratio"],
                                "harm": st["ratio"] > HARM})
    write_csv(RES / "rules_cells.csv", rows_rc)
    write_csv(RES / "structures.csv", rows_st)

    # П1
    res = {}
    p1rows, passed = [], 0
    for fam, struct in P1:
        st = F.get((fam, struct, MAIN))
        if st is None:
            continue
        rc = G[fam].struct_rc(struct, MAIN)
        ok = st["f"] >= THR and st["ci"][0] >= THR_LO and st["room"] >= icl.GOOD_ROOM
        passed += ok
        dirs = [(m, "dir") for m in (("groups4", "fd4") if struct == "stream4" else (struct,))]
        rcd = min([x for x in dirs if x in G[fam].ix], key=lambda x: G[fam].tune_risk(x, MAIN))
        sd = fstat(G[fam], rcd, MAIN, W)
        p1rows.append([icl.FAMILY_RU[fam], icl.rule_ru(struct), f"{icl.rule_ru(rc[0])}, {icl.CELL_RU[rc[1]]}",
                       _params_ru(G[fam].params(rc, MAIN), rc), num(st["room"]), num(st["f"]),
                       f"[{num(st['ci'][0])}; {num(st['ci'][1])}]", num(st["f_rls"]), num(st["better"]),
                       f"{num(sd['f'])} [{num(sd['ci'][0])}; {num(sd['ci'][1])}]", "да" if ok else "нет"])
        res[("P1", fam)] = (st, rc, ok, sd, rcd)
    p1_done = passed >= 2 and len(p1rows) == 3
    res["P1"] = (passed, p1_done)
    p1head = ["семейство", "«своё» правило", "выбрано на подборе", "параметры", "запас", "f", "ДИ 95%", "f до РМНК",
              "доля посл. лучше дельты", "f при постоянном шаге [ДИ]", "порог пройден"]
    write_csv(RES / "criterion_P1.csv", [dict(zip(p1head, r)) for r in p1rows])
    lines += ["## П1 — порог этапа (n/d = 10, σ² = 0,01)", "",
              md_table(p1head, p1rows), "",
              f"Порог пройден в {passed} из 3 семейств → П1 {'ВЫПОЛНЕН' if p1_done else 'НЕ выполнен'} "
              f"(нужно f ≥ 0,7, нижняя граница ДИ ≥ 0,5, хотя бы в двух из трёх). Столбец «f при постоянном шаге» — "
              f"справочно: та же структура в клетке «только направление» (u = Mk/g, шаг β), лучшая на подборе; "
              f"в критерий не входит (клетка выбирается на подборе).", ""]

    # П2
    def fb(fam, struct):
        return F[(fam, struct, MAIN)]["fb"], F[(fam, struct, MAIN)]["f"]
    contrasts = []
    try:
        a, a0 = fb("axes-100", "diag")
        b, b0 = fb("rot-100", "diag")
        contrasts.append(("диагональ: f(оси κ = 100) − f(поворот κ = 100)", a0 - b0, a - b))
        a1, a10 = fb("common-0.6", "dlr1")
        a2, a20 = fb("common-0.6", "diag")
        b1, b10 = fb("axes-100", "dlr1")
        b2, b20 = fb("axes-100", "diag")
        contrasts.append(("ранг 1: [f(Д15) − f(диаг.)] на общей 0,6 минус то же на осях κ = 100",
                          (a10 - a20) - (b10 - b20), (a1 - a2) - (b1 - b2)))
        c1, c10 = fb("strong-4-30", "stream4")
        c2, c20 = fb("strong-4-30", "dlr1")
        e1, e10 = fb("common-0.6", "stream4")
        e2, e20 = fb("common-0.6", "dlr1")
        contrasts.append(("ранг 4: [f(ранг 4 на ходу) − f(Д15)] на 4 направлениях κ = 30 минус то же на общей 0,6",
                          (c10 - c20) - (e10 - e20), (c1 - c2) - (e1 - e2)))
    except KeyError:
        pass
    p2rows, p2pass = [], 0
    for name, point, boot in contrasts:
        lo, hi = icl.ci(boot)
        ok = point >= 0.2 and lo > 0
        p2pass += ok
        p2rows.append([name, num(point), f"[{num(lo)}; {num(hi)}]", "да" if ok else "нет"])
    res["P2"] = (p2pass, p2pass >= 2 and len(p2rows) == 3, p2rows)
    write_csv(RES / "contrasts_P2.csv", [dict(zip(["контраст", "разность", "ДИ 95%", "прошёл"], r)) for r in p2rows])
    lines += ["## П2 — «выигрыш привязан к форме» (n/d = 10, σ² = 0,01)", "",
              md_table(["контраст", "разность f", "ДИ 95%", "≥ 0,2 и ДИ > 0"], p2rows), "",
              f"Прошли {p2pass} из 3 → П2 {'подтверждена' if res['P2'][1] else 'не подтверждена'}.", ""]

    # Контроли
    k_rows = []
    if "iso" in G:
        g = G["iso"]
        devs = []
        for cell in cells:
            rd, rt = g.risks(("delta", "—"), cell).mean(), g.risks(("truecov", "—"), cell).mean()
            devs.append(abs(rt / rd - 1))
        k1 = max(devs) <= 0.05
        k_rows.append(["К1", "истинная ковариация на изотропных = дельта в пределах 5% риска (все 6 ячеек)",
                       "макс. |риск/риск дельты − 1| = " + num(100 * max(devs), 1) + "%", "да" if k1 else "нет"])
        res["K1"] = k1
    if ("strong-4-30", "oracle4", MAIN) in F:
        st = F[("strong-4-30", "oracle4", MAIN)]
        k_rows.append(["К2", "оракул ранга 4 на 4 направлениях κ = 30: f ≥ 0,9",
                       f"f = {num(st['f'])} [{num(st['ci'][0])}; {num(st['ci'][1])}]", "да" if st["f"] >= 0.9 else "нет"])
        res["K2"] = st["f"] >= 0.9
    if ("ar1-0.9", "dct", MAIN) in F:
        st = F[("ar1-0.9", "dct", MAIN)]
        k_rows.append(["К3", "ДКП + диагональ на окнах AR(1) ρ = 0,9: f ≥ 0,7",
                       f"f = {num(st['f'])} [{num(st['ci'][0])}; {num(st['ci'][1])}]", "да" if st["f"] >= 0.7 else "нет"])
        res["K3"] = st["f"] >= 0.7
    k4 = np.array([g.k4 for g in G.values()])
    if len(k4):
        ok4 = k4[:, 0].max() < 0.01
        k_rows.append(["К4", "fp32 против fp64 на 64 последовательностях: риск отличается < 1%",
                       f"макс. по последовательностям {num(100 * k4[:, 0].max(), 4)}%, по средним "
                       f"{num(100 * k4[:, 1].max(), 4)}%", "да" if ok4 else "нет"])
        res["K4"] = ok4
    write_csv(RES / "controls.csv", [dict(zip(["контроль", "что", "результат", "выполнен"], r)) for r in k_rows])
    lines += ["## Контроли постановки", "", md_table(["", "условие", "результат", "выполнен"], k_rows), ""]

    # Карта: f лучших клеток структур по семействам (главная ячейка)
    cols = ["diag", "dlr1", "stream4", "dct", "dft", "oracle1", "oracle4", "groups1", "fd1", "groups8", "fd8",
            "exact", "apa4"]
    map_rows = []
    for fam in G:
        st0 = F.get((fam, "delta", MAIN))
        if st0 is None:
            continue
        mark = " (запас < 1,5: f не толкуем)" if st0["room"] < icl.GOOD_ROOM else ""
        map_rows.append([icl.FAMILY_RU[fam] + mark, num(st0["room"])] +
                        [num(F[(fam, s, MAIN)]["f"]) if (fam, s, MAIN) in F else "—" for s in cols] +
                        [num(F[(fam, "rls", MAIN)]["f"])])
    lines += ["## Карта: доля достижимого f по семействам (n/d = 10, σ² = 0,01; клетка и параметры — с подбора)", "",
              "Запас — риск дельты / риск «истинной ковариации»; при запасе < 1,5 доля f неустойчива и для выводов "
              "не годится. Столбцы — структуры (память сверх состояния): диагональ 32, Д15 65, ранг 4 на ходу ≈ 160, "
              "ДКП 32, ДПФ 17, оракул/группы/FD ранга r ≈ (r + 1)·32, точная P 528, окно K = 4 — 384.", "",
              md_table(["семейство", "запас"] + [icl.rule_ru(s) for s in cols] + ["РМНК"], map_rows), ""]

    # 2×2
    t_rows, cnt = [], {"all": [0, 0, 0, 0, 0], "room": [0, 0, 0, 0, 0]}   # пар; полное лучше/хуже направления; шаг лучше/хуже дельты
    for fam, g in G.items():
        room = F[(fam, "delta", MAIN)]["room"]
        for struct in ("diag", "dlr1", "groups4", "fd4", "dct", "exact"):
            fs = {}
            for c in ("dir", "step", "full"):
                if (struct, c) in g.ix:
                    fs[c] = fstat(g, (struct, c), MAIN, W)
            if len(fs) < 3:
                continue
            pf = g.params((struct, "full"), MAIN)
            ps = g.params((struct, "step"), MAIN)
            q_fd, ci_fd = risk_ratio(g, (struct, "full"), (struct, "dir"), MAIN, W)
            q_sd, ci_sd = risk_ratio(g, (struct, "step"), ("delta", "—"), MAIN, W)
            for key in ("all",) + (("room",) if room >= icl.GOOD_ROOM else ()):
                c = cnt[key]
                c[0] += 1
                c[1] += ci_fd[1] < 1
                c[2] += ci_fd[0] > 1
                c[3] += ci_sd[1] < 1
                c[4] += ci_sd[0] > 1
            t_rows.append([icl.FAMILY_RU[fam], num(room), icl.rule_ru(struct), num(fs["dir"]["f"]), num(fs["step"]["f"]),
                           num(ps["mu"]), num(fs["full"]["f"]), num(pf["mu"]),
                           f"{num(q_fd, 3)} [{num(ci_fd[0], 3)}; {num(ci_fd[1], 3)}]",
                           f"{num(q_sd, 3)} [{num(ci_sd[0], 3)}; {num(ci_sd[1], 3)}]"])
    res["2x2"] = cnt
    with open(RES / "table_2x2.md", "w") as f:
        f.write("# Таблицы 2×2 «направление × шаг» (n/d = 10, σ² = 0,01)\n\n"
                "Клетка «дельта» (u = k, шаг β) — f = 0 по определению. «Только направление» — u = Mk/g, шаг β; "
                "«только шаг» — u = k и шаг μg/(1 + μg); «полное» — u = Mk/g и шаг μg/(1 + μg); μ подобран по сетке "
                "{1/4, 1, 4, 16, 64, 256}. Два последних столбца — отношения средних рисков с 95% ДИ парного бутстрепа "
                "(< 1 — первое правило лучше). При запасе < 1,5 доли f неустойчивы (при запасе < 1 у f обратный знак), "
                "там смотреть только на отношения рисков.\n\n")
        f.write(md_table(["семейство", "запас", "структура", "f: только направление", "f: только шаг", "μ", "f: полное",
                          "μ", "риск полного / риск «только направления» [ДИ]", "риск «только шага» / риск дельты [ДИ]"],
                         t_rows) + "\n")
    a, r = cnt["all"], cnt["room"]
    lines += [f"## 2×2 «направление × шаг» (подробно — `table_2x2.md`)", "",
              f"По {a[0]} парам (семейство, структура) в главной ячейке, сравнение по рискам с парным бутстрепом: "
              f"полное правило значимо лучше «только направления» в {a[1]}, хуже — в {a[2]}; «только шаг» значимо лучше "
              f"дельты в {a[3]}, хуже — в {a[4]}. Только семейства с запасом ≥ 1,5 ({r[0]} пар): {r[1]} / {r[2]} и "
              f"{r[3]} / {r[4]}.", ""]

    # Окно
    w_rows = []
    for fam, g in G.items():
        row = [icl.FAMILY_RU[fam]]
        for K in icl.WINDOWS:
            st = F.get((fam, f"apa{K}", MAIN))
            mem = icl.memory(f"apa{K}", icl.D_KEY)
            same = [(F[(fam, s, MAIN)]["f"], s) for s in icl.STRUCTS + ("stream4",)
                    if (fam, s, MAIN) in F and icl.memory(s if s != "stream4" else "fd4", icl.D_KEY) <= mem]
            best = max(same) if same else (math.nan, "—")
            row += [num(st["f"]) if st else "—", f"{num(best[0])} ({icl.rule_ru(best[1])})"]
        w_rows.append(row)
    with open(RES / "window.md", "w") as f:
        f.write("# Окно последних K пар (APA) против структур не большей памяти (n/d = 10, σ² = 0,01)\n\n"
                "Для каждого K — f окна и наибольшая f среди структур с памятью не больше K·(d + d_v) "
                "(описательно: максимум по тестовым значениям).\n\n")
        f.write(md_table(["семейство", "окно K = 2 (192)", "лучшая структура ≤ 192", "окно K = 4 (384)",
                          "лучшая ≤ 384", "окно K = 8 (768)", "лучшая ≤ 768"], w_rows) + "\n")

    # Ступенька ранга
    r_rows = []
    for fam in ("strong-2-30", "strong-2-100", "strong-4-30", "strong-4-100", "mix", "common-0.6"):
        if fam not in G:
            continue
        for m in icl.METHODS:
            r_rows.append([icl.FAMILY_RU[fam], icl.METHOD_RU[m]] +
                          [num(F[(fam, f"{m}{r}", MAIN)]["f"]) if (fam, f"{m}{r}", MAIN) in F else "—" for r in icl.RANKS])
    with open(RES / "rank_steps.md", "w") as f:
        f.write("# Ступенька ранга: f диагонали + ранга r (n/d = 10, σ² = 0,01)\n\n")
        f.write(md_table(["семейство", "направления", "r = 1", "r = 2", "r = 4", "r = 8"], r_rows) + "\n")

    # Не вредит на чужих формах
    h_rows = []
    for struct in ("diag", "dlr1", "stream4", "dct", "dft", "exact", "apa4"):
        bad = [(icl.FAMILY_RU[fam], F[(fam, struct, MAIN)]["ratio"]) for fam in G
               if (fam, struct, MAIN) in F and F[(fam, struct, MAIN)]["ratio"] > HARM]
        n_all = sum(1 for fam in G for cell in cells if (fam, struct, cell) in F)
        n_bad = sum(1 for fam in G for cell in cells if (fam, struct, cell) in F and F[(fam, struct, cell)]["ratio"] > HARM)
        h_rows.append([icl.rule_ru(struct), "; ".join(f"{a} (×{num(b)})" for a, b in bad) or "нигде",
                       f"{n_bad} из {n_all}"])
    with open(RES / "harm.md", "w") as f:
        f.write("# Где правило хуже дельты больше чем на 5% риска\n\n"
                "Второй столбец — главная ячейка (n/d = 10, σ² = 0,01), в скобках — риск правила / риск дельты; "
                "третий — по всем 6 ячейкам (нагрузка × шум) всех семейств.\n\n")
        f.write(md_table(["структура", "семейства (главная ячейка)", "ячеек всего"], h_rows) + "\n")
    lines += ["## Не вредит на чужих формах (подробно — `harm.md`)", "",
              md_table(["структура", "хуже дельты > 5% (главная ячейка)", "ячеек всего"], h_rows), ""]

    # Доля — память
    write_csv(RES / "memory_share.csv",
              [{"family": fam, "structure": s, "memory": icl.memory(s if s != "stream4" else "fd4", icl.D_KEY),
                "f": F[(fam, s, MAIN)]["f"], "f_lo": F[(fam, s, MAIN)]["ci"][0], "f_hi": F[(fam, s, MAIN)]["ci"][1]}
               for fam in G for s in struct_list() if (fam, s, MAIN) in F and s not in ("delta", "truecov")])
    res["F"] = F
    return res


MAP_ROWS = ("common-0.6", "common-0.9", "axes-10", "axes-100", "strong-2-30", "strong-2-100", "strong-4-30",
            "strong-4-100", "rot-10", "rot-100", "mix", "ar1-0.9", "ar1-0.99", "ar2-real", "ar2-narrow")
MAP_COLS = (("diag", "диагональ\n32"), ("dlr1", "Д15\n65"), ("dft", "ДПФ\n17"), ("dct", "ДКП\n32"),
            ("stream4", "ранг 4\nна ходу\n≈160"), ("oracle4", "ранг 4,\nоракул\n160"), ("groups8", "ранг 8,\nгруппы\n≈290"),
            ("fd8", "ранг 8,\nFD\n288"), ("apa4", "окно\nK = 4\n384"), ("rls", "РМНК\n528"))


def figure_map(G: dict, F: dict, path: Path):
    """Тепловая карта f (главная ячейка) по семействам с запасом ≥ 1,5 и структурам; числа — в клетках."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ramp = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
            "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]                     # одна синяя шкала, светлое — около нуля
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    rows = [f for f in MAP_ROWS if f in G and (f, "delta", MAIN) in F and F[(f, "delta", MAIN)]["room"] >= icl.GOOD_ROOM]
    vals = np.array([[F[(f, c, MAIN)]["f"] if (f, c, MAIN) in F else np.nan for c, _ in MAP_COLS] for f in rows])
    vmax = 2.0
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 2.2), dpi=150)
    ax.imshow(np.clip(vals, 0, vmax), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(MAP_COLS)):
            v = vals[i, j]
            if np.isnan(v):
                continue
            dark = min(max(v, 0), vmax) > 0.55 * vmax
            ax.text(j, i, num(v), ha="center", va="center", fontsize=8.5, color="#ffffff" if dark else "#1a1a1a")
    ax.set_xticks(range(len(MAP_COLS)), [lab for _, lab in MAP_COLS], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [f"{icl.FAMILY_RU[f]} (запас {num(F[(f, 'delta', MAIN)]['room'], 1)})" for f in rows],
                  fontsize=9)
    ax.set_xticks(np.arange(len(MAP_COLS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.suptitle("Доля достижимого f по формам ключей и структурам записи\n"
                 "n/d = 10, σ² = 0,01; у структуры — лучшая клетка на подборе. 0 — как дельта, 1 — как «истинная "
                 "ковариация»;\nцвет обрезан на 2; под названием структуры — память сверх состояния (чисел)",
                 x=0.012, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def _params_ru(p: dict, rc) -> str:
    out = []
    if not math.isnan(p["lam"]):
        out.append(f"λ/β = {num(p['lam'], 3)}")
    if not math.isnan(p["beta"]):
        out.append(f"β = {num(p['beta'])}")
    if not math.isnan(p["mu"]):
        out.append(f"μ = {num(p['mu'])}")
    if not math.isnan(p["delta"]):
        out.append(f"δ = {num(p['delta'], 3)}")
    return ", ".join(out)


def load_real(model: str, shuffle: bool) -> list:
    """Головы модели: [(слой, голова, Group, диагностики головы)]."""
    out = []
    for p in sorted((RAW / "real" / model).glob(f"L??{'_shuf' if shuffle else ''}.npz")):
        z = np.load(p)
        rcs = [tuple(x.split("|")) for x in z["rcs"]]
        cfg = {k[4:]: z[k] for k in z.files if k.startswith("cfg_")}
        diag = {k[5:]: z[k] for k in z.files if k.startswith("diag_")}
        for h in range(z["sel"].shape[1]):
            g = Group(rcs, z["sel"][:, h], z["tune_mean"][:, h], z["test"][:, h], cfg)
            out.append((int(p.name[1:3]), h, g, {k: float(np.mean(v[h])) for k, v in diag.items()}))
    return out


def best_of(g: Group, structs, cell):
    rcs = [g.struct_rc(s, cell) for s in structs]
    return min([rc for rc in rcs if rc is not None], key=lambda rc: g.tune_risk(rc, cell))


REAL_STRUCTS = ("diag", "dlr1", "stream4", "dct", "exact", "rls", "apa4", "oracle4", "fd8")
DIAG_RU = {"mean_share": "доля общей составляющей", "axial": "осевость", "conc1": "концентрация в 1 напр.",
           "conc4": "концентрация в 4 напр.", "kappa": "κ"}


def report_real(lines: list[str]) -> dict:
    """Настоящие ключи. П3 — по плану: f лучшего из «диагональ» и «Д15» (выбор на подборе), головы с запасом < 1,5
    исключаются. Кроме того — показатели, не зависящие от эталона «истинной ковариации»: риск правила / риск дельты и
    доля пути до РМНК (она есть в плане среди показателей «в отчёт»)."""
    from scipy.stats import spearmanr
    res = {}
    for model in MODELS:
        heads = load_real(model, False)
        if not heads:
            continue
        shuf = load_real(model, True)
        nt = heads[0][2].test.shape[-1]
        W = icl.boot_weights(nt)
        d = 256 if model.startswith("gdn") else 128
        loads = icl.LOADS if d <= 128 else (2, 4, 6)
        tag = f"n{loads[MAIN[0]]}_s{icl.NOISES[MAIN[1]]}"
        rows, summ = [], {}
        for part, hs in (("исходный порядок", heads), ("вперемешку", shuf)):
            if not hs:
                continue
            per = []
            for layer, h, g, dg in hs:
                rec = {"model": model, "order": part, "layer": layer, "head": h, **dg}
                for cell in [(s_, j) for s_ in range(3) for j in range(2)]:
                    t = f"n{loads[cell[0]]}_s{icl.NOISES[cell[1]]}"
                    if part == "вперемешку" and cell[0] != MAIN[0]:
                        continue                                   # перемешаны первые n пар главной нагрузки
                    for struct in REAL_STRUCTS:
                        rc = g.struct_rc(struct, cell)
                        if rc is None:
                            continue
                        st = fstat(g, rc, cell, W)
                        rec[f"f_{struct}_{t}"] = st["f"]
                        rec[f"frls_{struct}_{t}"] = st["f_rls"]
                        rec[f"ratio_{struct}_{t}"] = st["ratio"]
                        rec[f"better_{struct}_{t}"] = st["better"]
                    rec[f"room_{t}"] = fstat(g, ("delta", "—"), cell, W)["room"]
                    for nm, rc in (("delta", ("delta", "—")), ("true", ("truecov", "—")), ("rls", ("rls", "—"))):
                        rec[f"risk_{nm}_{t}"] = g.risks(rc, cell).mean()
                    rc = best_of(g, ("diag", "dlr1"), cell)
                    st = fstat(g, rc, cell, W)
                    rec[f"f_best_{t}"], rec[f"frls_best_{t}"], rec[f"ratio_best_{t}"] = st["f"], st["f_rls"], st["ratio"]
                    rec[f"best_{t}"] = rc[0]
                    if cell == MAIN:
                        rd = g.risks(("delta", "—"), cell)
                        per.append((rec, st["fb"], st["room"], np.log((W @ g.risks(rc, cell)) / (W @ rd))))
                rows.append(rec)
            inc = [(r, fb) for r, fb, room, _ in per if room >= icl.GOOD_ROOM]
            exc = [r for r, fb, room, _ in per if room < icl.GOOD_ROOM]
            med_b = np.median(np.stack([fb for _, fb in inc]), axis=0) if inc else np.array([math.nan])
            lr_b = np.median(np.stack([lb for *_, lb in per]), axis=0)      # медиана ln(риск лучшего / риск дельты)
            rooms = np.array([r[f"room_{tag}"] for r, *_ in per])
            corr = {}
            if len(per) > 5:                                            # по всем головам, на шкале рисков
                for dname in DIAG_RU:
                    x = [r[dname] for r, *_ in per]
                    for yname, num_, den_ in (("ln(диаг./дельта)", "diag", None), ("ln(Д15/диаг.)", "dlr1", "diag"),
                                              ("ln(ранг 4/Д15)", "stream4", "dlr1")):
                        y = [math.log(r[f"ratio_{num_}_{tag}"] / (r[f"ratio_{den_}_{tag}"] if den_ else 1.0))
                             for r, *_ in per]
                        corr[(dname, yname)] = spearmanr(x, y).statistic
            summ[part] = {
                "n": len(per), "inc": len(inc), "exc": len(exc),
                "med": float(np.median([r[f"f_best_{tag}"] for r, _ in inc])) if inc else math.nan,
                "ci": icl.ci(med_b) if inc else (math.nan, math.nan),
                "frac": float(np.mean([r[f"f_best_{tag}"] >= THR for r, _ in inc])) if inc else math.nan,
                "room_med": float(np.median(rooms)), "room_max": float(rooms.max()),
                "room_q": [float(x) for x in np.quantile(rooms, [0.1, 0.9])],
                "kappa_med": float(np.median([r["kappa"] for r, *_ in per])),
                "ratio_best": float(np.exp(np.median([math.log(r[f"ratio_best_{tag}"]) for r, *_ in per]))),
                "ratio_best_ci": tuple(float(np.exp(x)) for x in icl.ci(lr_b)),
                "frls_best": float(np.median([r[f"frls_best_{tag}"] for r, *_ in per])),
                "dlr1_wins": float(np.mean([r[f"best_{tag}"] == "dlr1" for r, *_ in per])),
                "corr": corr,
                "med_struct": {s_: (float(np.median([r[f"ratio_{s_}_{tag}"] for r, *_ in per if f"ratio_{s_}_{tag}" in r])),
                                    float(np.median([r[f"frls_{s_}_{tag}"] for r, *_ in per if f"frls_{s_}_{tag}" in r])),
                                    float(np.mean([r[f"ratio_{s_}_{tag}"] > HARM for r, *_ in per if f"ratio_{s_}_{tag}" in r])))
                               for s_ in REAL_STRUCTS},
            }
        write_csv(RES / f"real_{model}_heads.csv", rows)
        summ["time"] = sum(float(np.load(q)["time"][0]) for q in (RAW / "real" / model).glob("L??*.npz"))
        res[model] = summ
        s0 = summ.get("исходный порядок")
        if s0 is None:
            continue
        title = "П3 — настоящие ключи" if model == "deltanet-340m" else "Настоящие ключи (в отчёт)"
        lines += [f"## {title}: {model}, n/d = {loads[MAIN[0]]}, σ² = 0,01", "",
                  f"Голов {s0['n']} (отчёт — {nt} нечётных текстов, бутстреп по текстам). Запас (риск дельты / риск "
                  f"«истинной ковариации»): медиана {num(s0['room_med'])}, 10–90% — {num(s0['room_q'][0])}–"
                  f"{num(s0['room_q'][1])}, максимум {num(s0['room_max'])}; голов с запасом ≥ 1,5 — {s0['inc']}. "
                  f"κ второго момента ключей по тексту — медиана {sci(s0['kappa_med'])}.", ""]
        if s0["inc"]:
            lines += [f"Медиана f лучшего из «диагональ» и «Д15» по головам с запасом: {num(s0['med'])} "
                      f"[{num(s0['ci'][0])}; {num(s0['ci'][1])}], доля голов с f ≥ 0,7 — {num(s0['frac'])}.", ""]
        if model == "deltanet-340m":
            if s0["inc"]:
                res["P3"] = s0["med"] >= THR
                lines += [f"П3 {'подтверждена' if res['P3'] else 'не подтверждена'} (нужно: медиана ≥ 0,7).", ""]
            else:
                res["P3"] = None
                lines += ["**П3 в заданном виде не вычисляется:** ни у одной головы запас не достигает 1,5. Эталон "
                          "u = Ro⁻¹k/(kᵀRo⁻¹k) с точной обратной ко второму моменту ключей по тексту на настоящих "
                          "ключах хуже дельты: Ro почти вырожден, и направление уходит в слабые собственные "
                          "направления. Ниже — показатели, не зависящие от этого эталона.", ""]
        lines += [f"Лучшее из «диагональ» и «Д15» (выбор на подборе; Д15 выбран у доли {num(s0['dlr1_wins'])} голов): "
                  f"медиана по головам риск / риск дельты = {num(s0['ratio_best'], 3)} "
                  f"[{num(s0['ratio_best_ci'][0], 3)}; {num(s0['ratio_best_ci'][1], 3)}], доля пути до РМНК — "
                  f"{num(s0['frls_best'])}.", ""]
        st_rows = [[icl.rule_ru(s_), num(v[0], 3), num(v[1]), num(100 * v[2], 0) + "%"] for s_, v in s0["med_struct"].items()]
        lines += [md_table(["структура (лучшая клетка на подборе)", "медиана риск / риск дельты", "медиана доли пути до РМНК",
                            "голов хуже дельты > 5%"], st_rows), ""]
        s1 = summ.get("вперемешку")
        if s1:
            lines += [f"Контроль вперемешку (те же первые {loads[MAIN[0]]}·d пар в случайном порядке): медиана запаса "
                      f"{num(s1['room_med'])}, голов с запасом ≥ 1,5 — {s1['inc']} из {s1['n']}; лучшее из двух: риск / "
                      f"риск дельты = {num(s1['ratio_best'], 3)} [{num(s1['ratio_best_ci'][0], 3)}; "
                      f"{num(s1['ratio_best_ci'][1], 3)}], доля пути до РМНК {num(s1['frls_best'])}.", ""]
        lines += [f"Время счёта: {summ['time'] / 60:.0f} мин (оба порядка).", ""]
        if s0["corr"]:
            ys = ("ln(диаг./дельта)", "ln(Д15/диаг.)", "ln(ранг 4/Д15)")
            lines += ["Диагностики головы и выигрыш правил (ранговая корреляция Спирмена по всем головам; отрицательная — "
                      "чем больше диагностика, тем сильнее правило в числителе выигрывает):", "",
                      md_table(["диагностика"] + list(ys), [[DIAG_RU[dn]] + [num(s0["corr"][(dn, y)]) for y in ys]
                                                            for dn in DIAG_RU]), ""]
    return res


def experiments_rows(G: dict, R: dict, F: dict):
    """По строке в results/experiments.csv на ячейку (семейство, параметр, шум) при n/d = 10 и на модель × шум."""
    import csv
    path = ROOT / "results/experiments.csv"
    have = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            have.add(row["run_id"])
    new = []
    show = ("diag", "dlr1", "stream4", "dct", "dft", "exact", "apa4")
    for fam, g in G.items():
        for j, s2 in enumerate(icl.NOISES):
            cell = (MAIN[0], j)
            if (fam, "delta", cell) not in F:
                continue
            rid = f"icl-{fam}-s{s2}-n10-s42"
            if rid in have:
                continue
            fs = "; ".join(f"{icl.rule_ru(s)} {num(F[(fam, s, cell)]['f'])}" for s in show if (fam, s, cell) in F)
            ranks = max((F[(fam, f'{m}{r}', cell)]["f"], f"{m}{r}") for m in ("oracle", "groups", "fd") for r in icl.RANKS
                        if (fam, f"{m}{r}", cell) in F)
            new.append(["2026-12-12", rid, "РК-А", f"синтетика: {icl.FAMILY_RU[fam]}", "—",
                        "лучшие клетки структур (подбор на 512, отчёт на 2048)", 0, f"n/d = 10, σ² = {num(s2)}",
                        f"{F[(fam, 'delta', cell)]['risk']:.5f}", f"{F[(fam, 'truecov', cell)]['risk']:.5f}",
                        f"{F[(fam, 'rls', cell)]['risk']:.5f}",
                        f"M1 = риск дельты, M2 = риск «истинной ковариации», M3 = риск РМНК; запас "
                        f"{num(F[(fam, 'delta', cell)]['room'])}; f: {fs}; лучший ранг r: {icl.rule_ru(ranks[1])} "
                        f"{num(ranks[0])}; сид 42"])
    for model, summ in R.items():
        if model not in MODELS:                                  # в R есть и итог П3
            continue
        s0 = summ.get("исходный порядок")
        if not s0:
            continue
        load = 6 if model.startswith("gdn") else 10
        rid = f"icl-real-{model}-n{load}-s42"
        if rid in have:
            continue
        s1 = summ.get("вперемешку", {})
        new.append(["2026-12-12", rid, "РК-А", model, "—", "лучшее из «диагональ» и «Д15» по голове (выбор на подборе)", 0,
                    f"настоящие ключи, n/d = {load}, σ² = 0,01", f"{s0['ratio_best']:.4f}", f"{s0['frls_best']:.4f}",
                    f"{s1.get('ratio_best', math.nan):.4f}",
                    f"M1 = медиана по головам риска лучшего из двух / риска дельты, M2 = медиана доли пути до РМНК, "
                    f"M3 = M1 в контроле вперемешку; голов {s0['n']}, с запасом ≥ 1,5 — {s0['inc']} (медиана запаса "
                    f"{s0['room_med']:.3f}); подбор на чётных текстах, отчёт на нечётных; сид 42"])
    if new:
        with open(path, "a", newline="") as f:
            csv.writer(f).writerows(new)
    return len(new)


def report():
    RES.mkdir(parents=True, exist_ok=True)
    G = load_synth()
    lines = ["# Этап РК-А: регрессия в контексте, правила без обучения — сводка", "",
             "Критерий записан до запуска. Подбор β, λ/β, μ, δ и клетки — на 512 "
             "подборочных последовательностях, отчёт — на 2048 других; бутстреп 1000 повторов, 95% ДИ, сид 42. "
             "f — доля пути от дельты до «истинной ковариации» по средним рискам.", ""]
    res = {}
    if G:
        W = icl.boot_weights(icl.N_TEST)
        res = report_synth(G, W, lines)
        figure_map(G, res["F"], RES / "map_f.png")
        lines += ["Рисунок карты — `map_f.png` (семейства с запасом ≥ 1,5).", ""]
        t = sum(float(g.time[1]) for g in G.values())
        lines += [f"Время счёта синтетики: {t / 60:.0f} мин на {len(G)} семейств.", ""]
    R = report_real(lines)
    lines += ["## Отступления от плана и уточнения", "",
              "- Сетки не сокращались: пилот дал оценку счёта около 2 ч 5 мин (синтетика 16 мин, DeltaNet 35, Qwen 16, "
              "GDN 58, с контролем вперемешку).",
              "- Параметризация без β: P' = λ'I + Σ_{i<t} kᵢkᵢᵀ, λ' = λ/β; шаг от нагрузки μβg/(1 + μβg) = μg'/(1 + μg') от β "
              "не зависит. Сетка задана по λ' (λ/β).",
              "- Клетка «дельта» в выбор клетки структуры не входит; «точная P» — та же структура с теми же клетками, "
              "РМНК — её полное правило при μ = 1.",
              "- Средние по группам — онлайн k-средних с точностью до знака (k и −k дают одну kkᵀ), первые r ключей "
              "открывают группы. Диагональ остатка у всех структур ранга r — max(s₂ − diag(ранговой части), 0) + λ'.",
              "- ДПФ + диагональ хранит d/2 + 1 = 17 чисел (общая мощность у пары cos/sin), а не 32 из таблицы плана.",
              "- На настоящих ключах нет «точных выборочных» направлений: это около 10⁷ разложений d × d на слой.",
              "- Настоящие ключи: подбор отдельно для каждой головы на её чётных текстах; A ~ N(0, 1) и шум — свои у "
              "каждой пары (голова, текст), d_v = 64. Ro — второй момент нормированных ключей головы по всему тексту "
              "(как R в синтетике); у Qwen3.5 у некоторых голов есть тождественно нулевые координаты ключей, поэтому "
              "в эталоне берётся псевдообратная (собственные числа ниже 10⁻¹⁰·λ_max отброшены).",
              "- Qwen3.5-0.8B: в выгрузке 8 текстов — подбор на 4, отчёт на 4, бутстреп по 4 текстам грубый. "
              "GDN 340M: главная нагрузка n/d = 6 (по плану).",
              "- Контроль вперемешку — только в главной нагрузке: перемешаны первые n пар вместе с их шумом.",
              "- Одна реализация шума на последовательность для обоих σ² (риск при любом σ считается из одного прохода); "
              "нагрузки — префиксы одной последовательности. R для окон рядов — по 4096 независимым стационарным окнам.",
              "- «Смесь» — как в разведке (room_check.py): оси с s от 1 до 0,1, 4 сильных направления с собственным "
              "числом в 10 раз больше среднего по осям, общая составляющая с 50% энергии.",
              "- К1 проверен по всем 6 ячейкам (нагрузка × шум), а не только в главной.",
              "- Добавлены справочные показатели, не меняющие критерий: f при постоянном шаге у правил П1; отношения "
              "рисков с ДИ в таблицах 2×2; на настоящих ключах — риск / риск дельты и доля пути до РМНК.", ""]
    top = []
    if "P1" in res:
        top.append(f"П1 — {'выполнен' if res['P1'][1] else 'не выполнен'} (порог пройден в {res['P1'][0]} из 3 семейств)")
    if "P2" in res:
        top.append(f"П2 — {'подтверждена' if res['P2'][1] else 'не подтверждена'} ({res['P2'][0]} из 3 контрастов)")
    ks = [k for k in ("K1", "K2", "K3", "K4") if k in res]
    if ks:
        bad = [k.replace("K", "К") for k in ks if not res[k]]
        top.append("контроли К1–К4 выполнены" if not bad and len(ks) == 4 else f"контроли не выполнены: {', '.join(bad)}")
    if "deltanet-340m" in R:
        p3 = R.get("P3")
        top.append("П3 в заданном виде не вычисляется (ни у одной головы DeltaNet запас не достигает 1,5)" if p3 is None
                   else f"П3 — {'подтверждена' if p3 else 'не подтверждена'}")
    if top:
        lines[4:4] = ["**Итог:** " + "; ".join(top) + ".", ""]
    with open(RES / "summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    n_new = experiments_rows(G, R, res.get("F", {}))
    print("\n".join(lines))
    print(f"\nстрок добавлено в results/experiments.csv: {n_new}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    pp = s.add_parser("pilot")
    pp.add_argument("--real", action="store_true", help="только настоящие ключи")
    pp.add_argument("--synth", action="store_true", help="только синтетика")
    r = s.add_parser("run")
    r.add_argument("--fam", nargs="*")
    r.add_argument("--force", action="store_true")
    q = s.add_parser("real")
    q.add_argument("--model", choices=MODELS, required=True)
    q.add_argument("--layers", nargs="*", type=int)
    q.add_argument("--force", action="store_true")
    s.add_parser("report")
    a = p.parse_args()
    if a.cmd == "report":
        report()
    else:
        {"pilot": cmd_pilot, "run": cmd_run, "real": cmd_real}[a.cmd](a)


if __name__ == "__main__":
    main()
