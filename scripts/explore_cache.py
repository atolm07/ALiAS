"""Поиск новых подходов: замеры по структуре кэша на настоящих головах. Разведка, не прогон этапа.

Окно t = n, постановка A, гребневой МНК по всем парам (λ = 10⁻³), невязки e_j, рычаги H. Для каждой головы и текста:
    tau_m      — доля энергии невязок в m наибольших, m = 32 … n/2: сколько убрал бы большой кэш (уровень ОЗУ);
    dc_ratio   — «двойной счёт»: кэш из 32 пар с наибольшей невязкой, состояние — МНК по остальным, выход читается
                 суммой «состояние + кэш». Ошибка на паре кэша тогда — прогноз состояния S_exclᵀk_j. dc_ratio —
                 сумма квадратов этих прогнозов, делённая на выигрыш кэша tr(E_Cᵀ(I − H_CC)⁻¹E_C). Больше 1 —
                 чтение суммой съедает весь выигрыш; чтение с невязками (Д1) этой ошибки не имеет;
    pred_share — доля энергии значений пар кэша, которую предсказывает исключающее состояние;
    own, shared_layer, shared_all — доля энергии невязок головы в её собственных 32 позициях, в 32 позициях,
                 общих для голов слоя (по сумме долей), и общих для всех слоёв: стоит ли делить позиции кэша.
Наборы позиций, общие для всех голов и слоёв (sets_<модель>.csv), сравниваем по выигрышу исключающего МНК
tr(E_Cᵀ(I − H_CC)⁻¹E_C)/RSS, в долях от выигрыша собственного набора головы (32 наибольшие невязки):
    shared_all, shared_layer — общие позиции, выбранные по невязкам (подсказка от состояний);
    recent     — последние 32 позиции;
    novel_fifo — последние 32 позиции, где токен встретился в тексте впервые;
    novel_rare — среди первых вхождений 32 самых редких токена (частоты — по всем текстам выгрузки);
    rare       — 32 самых редких токена без условия первого вхождения;
    random     — случайные 32 позиции (сид 42).
Правила recent … rare не смотрят на состояние: их маску можно посчитать на процессоре до прохода по блоку.
И по головам: средняя β против нагрузки κ и против шага РМНК 1/(1 + κ); средняя β по восьмым долям окна.
Запуск: PYTHONPATH=src:scripts .venv/bin/python scripts/explore_cache.py gdn-340m [...]
→ results/explore/{cache,sets,beta,beta_pos}_<модель>.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from stage1_report import head_kappa

ROOT = Path(__file__).resolve().parents[1]
LAM = 1e-3
M = 32
STEP = 32


def fit(K, Y):
    """Гребневой МНК по всем парам: множитель Холецкого L матрицы P и невязки E."""
    P = K.transpose(1, 2) @ K + LAM * torch.eye(K.shape[-1], dtype=K.dtype)
    L = torch.linalg.cholesky(P)
    return L, Y - K @ torch.cholesky_solve(K.transpose(1, 2) @ Y, L)


def excl_gain(K, E, L, C):
    """Набор C: [B, m]. Выигрыш исключающего МНК tr(E_Cᵀ(I − H_CC)⁻¹E_C) и невязки пар набора у него."""
    KC = K.gather(1, C.unsqueeze(-1).expand(-1, -1, K.shape[-1]))
    EC = E.gather(1, C.unsqueeze(-1).expand(-1, -1, E.shape[-1]))
    HCC = KC @ torch.cholesky_solve(KC.transpose(1, 2), L)
    loo = torch.linalg.solve(torch.eye(C.shape[1], dtype=K.dtype) - HCC, EC)
    return (EC * loo).sum((1, 2)), loo


def layer_stats(K, Y):
    """K: [B, n, d_k], Y: [B, n, d_v] fp64. Возвращает доли энергии невязок x [B, n] и словарь [B]-векторов."""
    n = K.shape[1]
    L, E = fit(K, Y)
    e2 = (E * E).sum(-1)
    rss = e2.sum(-1)
    srt = e2.sort(-1, descending=True)
    cum = srt.values.cumsum(-1) / rss.unsqueeze(-1)
    out = {f"tau_{m}": cum[:, m - 1] for m in (32, 64, 128, 256, 512, 1024) if m <= n // 2}
    C = srt.indices[:, :M]
    gain, loo = excl_gain(K, E, L, C)
    YC = Y.gather(1, C.unsqueeze(-1).expand(-1, -1, Y.shape[-1]))
    pred = YC - loo
    out["dc_ratio"] = (pred * pred).sum((1, 2)) / gain
    out["pred_share"] = (pred * pred).sum((1, 2)) / (YC * YC).sum((1, 2))
    out["gain_excl"] = gain / rss
    return e2 / rss.unsqueeze(-1), out


def token_stats(ids):
    """ids: [T, n] → частота токена по всем текстам выгрузки [T, n] и маска первых вхождений в своём тексте."""
    count = np.bincount(ids.reshape(-1))[ids].astype(float)
    first = np.zeros(ids.shape, bool)
    for t in range(ids.shape[0]):
        first[t, np.unique(ids[t], return_index=True)[1]] = True
    return count, first


def token_sets(ids, rng):
    """Наборы позиций по одним токенам (без состояния). ids: [T, n] → словарь имя → [T, M] и маска первых вхождений."""
    T, n = ids.shape
    count, first = token_stats(ids)
    pos = np.arange(n)

    def top(score):                                                         # ничьи — в пользу поздних позиций
        return np.stack([np.lexsort((-pos, -score[t]))[:M] for t in range(T)])
    sets = dict(recent=top(np.tile(pos, (T, 1)).astype(float)), novel_fifo=top(first.astype(float)),
                novel_rare=top(np.where(first, -count, -np.inf)), rare=top(-count),
                random=np.stack([rng.permutation(n)[:M] for _ in range(T)]))
    return sets, first


def load_layer(d, layer, T, H, n):
    k = torch.from_numpy(np.load(d / f"L{layer:02d}.k.npy")).double()                    # [T, n, H, d_k]
    v = torch.from_numpy(np.load(d / f"L{layer:02d}.v.npy")).double()
    return k.permute(0, 2, 1, 3).reshape(T * H, n, -1), v.permute(0, 2, 1, 3).reshape(T * H, n, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for model in args.models:
        d = ROOT / "data" / "dumps" / model
        meta = json.loads((d / "meta.json").read_text())
        layers, H, n = meta["layers"], meta["heads"], meta["n"]
        kinds = [t["kind"] for t in meta["texts"]]
        T, Lr = len(kinds), len(layers)
        X, stats, betas, betas_pos = [], [], [], []
        for layer in layers:
            K, V = load_layer(d, layer, T, H, n)
            xs, st = [], {}
            for s in range(0, T * H, STEP):
                x, part = layer_stats(K[s:s + STEP], V[s:s + STEP])
                xs.append(x)
                for key, val in part.items():
                    st.setdefault(key, []).append(val)
            X.append(torch.cat(xs).reshape(T, H, n))
            stats.append({key: torch.cat(val).reshape(T, H) for key, val in st.items()})
            beta = np.load(d / f"L{layer:02d}.beta.npy")                                 # [T, n, H]
            betas.append(beta.mean((0, 1)))
            betas_pos.append(beta.reshape(T, 8, n // 8, H).mean((0, 2, 3)))
            print(f"  {model} слой {layer}", flush=True)
        X = torch.stack(X)                                                                # [L, T, H, n]
        own = X.topk(M, -1).values.sum(-1)                                                # [L, T, H]
        pos_layer = X.sum(2).topk(M, -1).indices                                          # [L, T, 32]
        shared_layer = X.gather(-1, pos_layer.unsqueeze(2).expand(-1, -1, H, -1)).sum(-1)
        pos_all = X.sum((0, 2)).topk(M, -1).indices                                       # [T, 32]
        shared_all = X.gather(-1, pos_all.view(1, T, 1, M).expand(Lr, -1, H, -1)).sum(-1)
        rows = []
        for li, layer in enumerate(layers):
            for t in range(T):
                for h in range(H):
                    rows.append(dict(layer=layer, text=t, head=h, kind=kinds[t], own=float(own[li, t, h]),
                                     shared_layer=float(shared_layer[li, t, h]), shared_all=float(shared_all[li, t, h]),
                                     **{key: float(val[t, h]) for key, val in stats[li].items()}))
        df = pd.DataFrame(rows)
        out = ROOT / "results" / "explore"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"cache_{model}.csv", index=False)

        # второй проход: выигрыш исключающего МНК для наборов, общих для всех голов
        ids = np.load(d / "ids.npy")[:, :n]
        sets, first = token_sets(ids, np.random.default_rng(42))
        sets = {name: torch.from_numpy(C) for name, C in sets.items()}
        sets["shared_all"] = pos_all
        xbar = X.mean((0, 2)).numpy()                                                     # [T, n]
        gains = {name: [] for name in list(sets) + ["shared_layer"]}
        for li, layer in enumerate(layers):
            K, V = load_layer(d, layer, T, H, n)
            cur = dict(sets, shared_layer=pos_layer[li])
            part = {name: [] for name in cur}
            for s in range(0, T * H, STEP):
                L, E = fit(K[s:s + STEP], V[s:s + STEP])
                rss = (E * E).sum((1, 2))
                for name, C in cur.items():
                    C = C.repeat_interleave(H, 0)[s:s + STEP]                             # порядок (текст, голова)
                    part[name].append(excl_gain(K[s:s + STEP], E, L, C)[0] / rss)
            for name in cur:
                gains[name].append(torch.cat(part[name]).reshape(T, H))
            print(f"  {model} слой {layer}, наборы", flush=True)
        sdf = df[["layer", "text", "head", "kind"]].copy()
        sdf["own"] = df.gain_excl
        for name, g in gains.items():
            sdf[name] = torch.stack(g).reshape(-1).numpy()                                # [L, T, H] → строки df
        sdf.to_csv(out / f"sets_{model}.csv", index=False)

        kap = head_kappa(model)                                                           # [L, H]
        bdf = pd.DataFrame(dict(layer=np.repeat(layers, H), head=np.tile(range(H), Lr),
                                beta=np.stack(betas).reshape(-1), kappa=kap.reshape(-1)))
        bdf["beta_rls"] = 1 / (1 + bdf.kappa)
        bdf.to_csv(out / f"beta_{model}.csv", index=False)
        bp = np.stack(betas_pos)                                                          # [L, 8]
        pd.DataFrame(bp, index=layers, columns=[f"t{i + 1}" for i in range(8)]).to_csv(out / f"beta_pos_{model}.csv")

        med = df.median(numeric_only=True)
        taus = "  ".join(f"m={c.split('_')[1]}: {med[c]:.3f}" for c in df.columns if c.startswith("tau_"))
        print(f"{model}: доля хвоста (медиана) {taus}")
        print(f"  двойной счёт: dc_ratio медиана {med.dc_ratio:.2f}, доля окон с dc_ratio > 1: "
              f"{(df.dc_ratio > 1).mean():.2f}; прогноз состояния объясняет {med.pred_share:.2f} энергии значений кэша")
        print(f"  общие позиции: своя доля {med.own:.3f}, общие на слой {med.shared_layer:.3f} "
              f"({(df.shared_layer / df.own).median():.2f} от своей), общие на модель {med.shared_all:.3f} "
              f"({(df.shared_all / df.own).median():.2f})")
        names = ["shared_layer", "shared_all", "novel_rare", "novel_fifo", "rare", "recent", "random"]
        print(f"  выигрыш исключающего МНК: свой набор {sdf.own.median():.4f}; в долях от своего (медиана): "
              + ", ".join(f"{name} {(sdf[name] / sdf.own).median():.2f}" for name in names))
        print(f"  первые вхождения токена: {first.mean():.2f} позиций, {float((xbar * first).sum() / xbar.sum()):.2f} "
              f"энергии невязок (в среднем по головам)")
        ld = bdf[bdf.kappa >= 1]
        print(f"  β и нагрузка: Спирмен(β, κ) = {spearmanr(bdf.beta, bdf.kappa)[0]:.2f}; средняя β у нагруженных "
              f"{ld.beta.mean():.2f} при 1/(1+κ) = {ld.beta_rls.mean():.2f}; у остальных "
              f"{bdf[bdf.kappa < 1].beta.mean():.2f} при {bdf[bdf.kappa < 1].beta_rls.mean():.2f}")
        print("  β по восьмым долям окна (среднее по слоям): " + " ".join(f"{x:.3f}" for x in bp.mean(0)), flush=True)


if __name__ == "__main__":
    main()
