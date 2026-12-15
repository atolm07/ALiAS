"""Движок онлайн-моделирования (exactcache.sim) против медленной эталонной реализации и игрушки.

Эталон ниже пересчитывает всё «в лоб», без поправок ранга 1: если движок где-то ошибся в обновлениях
невязок, рычагов или затухания, числа разойдутся.
"""
import numpy as np
import pytest
import torch

from exactcache.sim import BLOCK, RULES, Heads, run_online
from exactcache.toy import exclusive_online, mean_err

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAM = 1e-3


def ref_online(k, v, beta, la, rule, write, m, setting, points, tie=1e-9):
    n, dk = k.shape
    alpha = np.exp(la) if setting == "a" else np.ones(n)
    S, Pinv = np.zeros((dk, v.shape[1])), np.eye(dk) / LAM
    cache, score, i1 = [], np.zeros(n), np.zeros(n, bool)
    nb = -(-n // BLOCK)
    budget = [(i + 1) * m // nb - i * m // nb for i in range(nb)]
    out = []

    def write_pair(kk, r, bb):
        nonlocal S, Pinv
        u = Pinv @ kk
        g = kk @ u
        gain = bb * kk if write == "delta" else u / (1 + g)
        S = S + np.outer(gain, r)
        Pinv = Pinv - np.outer(u, u) / (1 + g)

    for t in range(n):
        S = alpha[t] * S
        for c in cache:
            c["rho"] *= alpha[t]
        if rule == "I1" and t % BLOCK == 0 and budget[t // BLOCK]:
            w = np.linalg.norm(v[t:t + BLOCK] - k[t:t + BLOCK] @ S, axis=1)
            if write == "delta":
                w = w * beta[t:t + BLOCK]
            i1[t + np.argsort(-w, kind="stable")[:budget[t // BLOCK]]] = True
        if rule in ("P0", "P1", "P2", "I1"):
            r = v[t] - S.T @ k[t]
            if not i1[t]:
                write_pair(k[t], r, beta[t])
            score[t] = np.linalg.norm(r) * (beta[t] if write == "delta" else 1)
        else:
            cand = cache + [dict(j=t, rho=1.0)]
            if len(cand) <= m:
                cache = cand
            else:
                js = [c["j"] for c in cand]
                y = np.array([c["rho"] * v[c["j"]] for c in cand])
                r = y - k[js] @ S
                cost = (r ** 2).sum(1)
                if rule == "I3":
                    cost = cost / (1 + np.einsum("ij,jk,ik->i", k[js], Pinv, k[js]))
                i = int(np.argmax(cost <= cost.min() * (1 + tie)))      # кандидаты идут от старых к новым
                write_pair(k[js[i]], r[i], beta[js[i]])
                cache = cand[:i] + cand[i + 1:]
        if t + 1 in points:
            T = t + 1
            L = np.cumsum(la[:T]) if setting == "a" else np.zeros(T)
            Y = v[:T] * np.exp(L[-1] - L)[:, None]
            cached = np.zeros(T, bool)
            if rule == "P1":
                cached[max(0, T - m):] = True
            elif rule == "P2":
                cached[np.argsort(-score[:T], kind="stable")[:m]] = True
            elif rule == "I1":
                cached = i1[:T].copy()
            elif rule in ("I2", "I3"):
                cached[[c["j"] for c in cache]] = True
            Z = k[:T] @ S
            e = ((Z - Y) ** 2).sum(1)
            e[cached] = 0
            cos = (Z / np.linalg.norm(Z, axis=1, keepdims=True)) @ (Y / np.linalg.norm(Y, axis=1, keepdims=True)).T
            hit = (cos.argmax(1) == np.arange(T)) | cached
            out.append((e.sum() / (Y ** 2).sum(), hit.mean()))
    return np.array(out)


def random_heads(B, n, dk, dv, seed):
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((B, n, dk)) * np.arange(1, dk + 1) ** -0.5
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.standard_normal((B, n, dv)) * rng.uniform(0.5, 2, (B, n, 1))
    beta = rng.uniform(0.1, 1, (B, n))
    la = np.log(rng.uniform(0.95, 1, (B, n)))
    return k, v, beta, la


@pytest.mark.parametrize("setting", ["A", "a"])
@pytest.mark.parametrize("write", ["delta", "rls"])
@pytest.mark.parametrize("rule", RULES)
def test_engine_matches_reference(rule, write, setting):
    B, n, dk, dv, m = 3, 3 * BLOCK, 8, 6, 5
    k, v, beta, la = random_heads(B, n, dk, dv, seed=42)
    points = np.array([BLOCK, 2 * BLOCK, 3 * BLOCK])
    heads = Heads(*(torch.tensor(x) for x in (k, v, beta, la)))
    got = run_online(heads, rule, write, m, setting, points.tolist(), lam=LAM, device=DEV, dtype=torch.float64,
                     refresh=16)
    for i in range(B):
        ref = ref_online(k[i], v[i], beta[i], la[i], rule, write, m, setting, points.tolist())
        np.testing.assert_allclose(got["M1"][i].numpy(), ref[:, 0], rtol=1e-7, atol=1e-12)
        np.testing.assert_array_equal(np.rint(got["M3"][i].numpy() * points), np.rint(ref[:, 1] * points))
    if rule == "I3":
        assert ((got["flip"] >= 0) & (got["flip"] <= 1)).all()


@pytest.mark.parametrize("write", ["delta", "rls"])
@pytest.mark.parametrize("rule,cost", [("I2", "resid"), ("I3", "lev")])
def test_engine_matches_toy(rule, cost, write):
    """Постановка A, β = 1, единичные векторы (с ничьями на первом вытеснении): движок = игрушка."""
    rng = np.random.default_rng(7)
    B, n, d, m = 4, 96, 64, 16
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    k, v = unit(rng.standard_normal((B, n, d))), unit(rng.standard_normal((B, n, d)))
    K, V = torch.tensor(k, device=DEV), torch.tensor(v, device=DEV)
    S, cached = exclusive_online(K, V, m, write=write, cost=cost, lam=LAM)
    want = mean_err(S, K, V, cached).cpu().numpy()
    heads = Heads(torch.tensor(k), torch.tensor(v), torch.ones(B, n, dtype=torch.float64),
                  torch.zeros(B, n, dtype=torch.float64))
    got = run_online(heads, rule, write, m, "A", [n], lam=LAM, device=DEV, dtype=torch.float64)
    np.testing.assert_allclose(got["M1"][:, 0].numpy(), want, rtol=1e-9)
