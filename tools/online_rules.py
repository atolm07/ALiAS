"""Онлайн-память с исключающим кэшем: правило записи в состояние × правило вытеснения.

Кэш на M пар. На шаге t кандидаты = кэш ∪ {t}; один кандидат с наименьшей «ценой» уходит в
состояние (консолидация), остальные остаются в кэше. Пары из кэша в состояние не пишутся.
Состояние:  delta — правило дельты, β = 1;  rls — рекурсивный МНК (точный онлайн-МНК, гребень λ).
Цена:       resid — ‖v − Sᵀk‖² (текущая ошибка, как self-recall в LoLA);
            lev   — ‖v − Sᵀk‖² / (1 + kᵀP⁻¹k), P = λI + Σ kkᵀ по парам в состоянии: на столько
                    вырастет сумма квадратов невязок МНК, если дописать пару в состояние.
Ничья: если цены кандидатов равны с относительной точностью TIE, вытесняется самый старый. Так бывает
на первом вытеснении: S = 0, P⁻¹ = I/λ, векторы единичные, и у всех M + 1 кандидатов одна цена. Без
явного правила выбор решал бы последний бит округления, и числа зависели бы от сборки numpy и BLAS.
Ключи: iso — изотропные; aniso — спектр масштабов s_i = i^{-0.7} до нормировки.

Запуск: python tools/online_rules.py tools/data/online_rules.csv
"""
import sys

import numpy as np

D, M, TRIALS, LAM = 64, 16, 30, 1e-3
TIE = 1e-9  # цены, равные с такой относительной точностью, — ничья
SPECTRA = {"iso": np.ones(D), "aniso": np.arange(1, D + 1) ** -0.7}


def unit(m):
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def cheapest(cost):
    """Номер кандидата с наименьшей ценой; при ничьей — самого старого (кандидаты идут от старых к новым)."""
    return int(np.argmax(cost <= cost.min() * (1 + TIE)))


def trial(k, v, state, score):
    """Одна последовательность пар (k, v): средняя ошибка чтения по всем парам."""
    n = len(k)
    S, Pinv, cache = np.zeros((D, D)), np.eye(D) / LAM, []
    for t in range(n):
        cand = cache + [t]
        if len(cand) <= M:
            cache = cand
            continue
        cost = np.sum((v[cand] - k[cand] @ S) ** 2, axis=1)
        if score == "lev":
            cost = cost / (1 + np.einsum("ij,jk,ik->i", k[cand], Pinv, k[cand]))
        i = cand[cheapest(cost)]
        cache = [c for c in cand if c != i]
        Pk = Pinv @ k[i]
        gain = k[i] if state == "delta" else Pk / (1 + k[i] @ Pk)
        S += np.outer(gain, v[i] - S.T @ k[i])
        Pinv -= np.outer(Pk, Pk) / (1 + k[i] @ Pk)
    e = np.sum((k @ S - v) ** 2, axis=1)
    e[cache] = 0.0
    return e.mean()


def run(n, keys, state, score, rng):
    tot = 0.0
    for _ in range(TRIALS):
        k = unit(rng.standard_normal((n, D)) * SPECTRA[keys])
        v = unit(rng.standard_normal((n, D)))
        tot += trial(k, v, state, score)
    return tot / TRIALS


if __name__ == "__main__":
    cols = [(kk, s, c) for kk in SPECTRA for s in ("delta", "rls") for c in ("resid", "lev")]
    rows = ["ratio," + ",".join(f"{kk}_{s}_{c}" for kk, s, c in cols)]
    for n in (64, 80, 96, 128, 256):
        vals = [run(n, kk, s, c, np.random.default_rng(n)) for kk, s, c in cols]
        rows.append(f"{n / D:.2f}," + ",".join(f"{x:.3f}" for x in vals))
    with open(sys.argv[1], "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))
