"""Линейная память S ∈ R^{d×d} плюс точный кэш на M пар: какие пары хранить точно.

Модель как в tools/memory_capacity.py: n пар (k_j, v_j), случайные единичные векторы.
Пара из кэша читается точно, остальные читаются из S. Ошибка — средняя по всем n парам
величина ‖Sᵀk_j − v_j‖² (для пар в кэше 0).

Онлайн-правила (состояние пишется правилом дельты, β = 1, один проход):
  none    — кэша нет;
  window  — кэш = последние M пар, в S пишутся все пары;
  hola    — кэш = M пар с наибольшей невязкой в момент записи (как в HOLA), в S пишутся все;
  lola    — кэш = M пар с наибольшей ошибкой чтения в конце (как self-recall в LoLA; не онлайн);
  excl    — исключающая запись с консолидацией: пара в кэше не пишется в S; вытесненная пара
            дописывается в S правилом дельты. Вытесняется пара с наименьшей невязкой при входе,
            при ничьей (равенство с относительной точностью TIE) — самая старая. Ничья здесь есть
            всегда: первые M + 1 пар входят при S = 0 с невязкой ‖v‖ = 1.
Ориентиры (S по МНК):
  incl_opt — S по всем n парам, в кэш M пар с наибольшей невязкой МНК;
  excl_opt — S только по парам вне кэша; кэш строится жадно: на каждом шаге удаляется пара,
             удаление которой сильнее всего уменьшает сумму квадратов невязок, ‖r_j‖²/(1 − h_jj).

Запуск: python tools/cache_rules.py tools/data/cache_rules.csv
"""
import sys

import numpy as np

D, M, TRIALS = 64, 16, 30
TIE = 1e-9  # невязки, равные с такой относительной точностью, — ничья
rng = np.random.default_rng(1)
NAMES = ["none", "window", "hola", "lola", "excl", "incl_opt", "excl_opt"]


def unit(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def err(S, k, v, cached) -> float:
    e = np.sum((k @ S - v) ** 2, axis=1)
    e[list(cached)] = 0.0
    return float(e.mean())


def lstsq_resid(k, v):
    S = np.linalg.lstsq(k, v, rcond=None)[0]
    return S, v - k @ S


def greedy_exclusive(k, v, m):
    """Жадно убирает m пар; шаг — пара с наибольшим ‖r_j‖²/(1 − h_jj) (формула удаления наблюдения)."""
    rest, cached = list(range(len(k))), []
    for _ in range(m):
        kr, vr = k[rest], v[rest]
        S, r = lstsq_resid(kr, vr)
        rss = float(np.sum(r ** 2))
        if rss < 1e-12:
            break
        h = np.einsum("ij,jk,ik->i", kr, np.linalg.pinv(kr.T @ kr), kr)
        score = np.sum(r ** 2, axis=1) / np.clip(1 - h, 1e-9, None)
        j = int(np.argmax(score))
        # проверка формулы: RSS после удаления j равна rss − score[j]
        if len(rest) > D + 1 and rng.random() < 0.02:
            rest2 = rest[:j] + rest[j + 1:]
            assert abs(np.sum(lstsq_resid(k[rest2], v[rest2])[1] ** 2) - (rss - score[j])) < 1e-6
        cached.append(rest.pop(j))
    S = lstsq_resid(k[rest], v[rest])[0]
    return S, cached


def trial(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Одна последовательность пар (k, v): ошибки всех правил в порядке NAMES."""
    n = len(k)
    out = np.zeros(len(NAMES))
    S, w = np.zeros((D, D)), np.zeros(n)
    for j in range(n):
        r = v[j] - S.T @ k[j]
        w[j] = np.linalg.norm(r)
        S += np.outer(k[j], r)
    cur = np.sum((k @ S - v) ** 2, axis=1)
    out[0] += err(S, k, v, [])
    out[1] += err(S, k, v, range(max(0, n - M), n))
    out[2] += err(S, k, v, np.argsort(-w)[:M])
    out[3] += err(S, k, v, np.argsort(-cur)[:M])

    S, cache = np.zeros((D, D)), {}            # номер пары → невязка при входе; порядок — от старых к новым
    for j in range(n):
        cache[j] = float(np.linalg.norm(v[j] - S.T @ k[j]))
        if len(cache) <= M:
            continue
        rmin = min(cache.values())
        i = next(c for c in cache if cache[c] <= rmin * (1 + TIE))   # при ничьей — самая старая
        del cache[i]
        S += np.outer(k[i], v[i] - S.T @ k[i])
    out[4] += err(S, k, v, cache)

    S, r = lstsq_resid(k, v)
    out[5] += err(S, k, v, np.argsort(-np.sum(r ** 2, axis=1))[:M])
    S, cached = greedy_exclusive(k, v, M)
    out[6] += err(S, k, v, cached)
    return out


def run(n: int) -> np.ndarray:
    out = np.zeros(len(NAMES))
    for _ in range(TRIALS):
        k, v = unit(rng.standard_normal((n, D))), unit(rng.standard_normal((n, D)))
        out += trial(k, v)
    return out / TRIALS


if __name__ == "__main__":
    rows = ["ratio," + ",".join(NAMES)]
    for n in range(16, 4 * D + 1, 16):
        rows.append(f"{n / D:.4f}," + ",".join(f"{x:.5f}" for x in run(n)))
    with open(sys.argv[1], "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))
