"""Игрушка на GPU (exactcache.toy) против numpy-игрушки tools/ (рис. 2 и табл. 1 PDF).

1. По испытаниям все правила совпадают до округления, на двух видах входов:
   - без ничьих: у значений случайные нормы;
   - как в самой игрушке: все векторы единичные. Тогда на первом вытеснении S = 0, и у всех m + 1
     кандидатов одна цена (‖v‖² = 1 или 1/(1 + 1/λ)). Обе версии разрешают ничью одинаково, явным
     правилом: вытесняется самая старая пара. Округление в последнем бите на выбор не влияет.
2. На входах рис. 2 и табл. 1 (медленный тест) средние совпадают с CSV PDF до последнего знака.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from exactcache.toy import CACHE_RULES, TIE_RTOL, cache_rules_batch, cheapest, exclusive_online, mean_err

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
import cache_rules as np_cache  # noqa: E402
import online_rules as np_online  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
D, M = np_cache.D, np_cache.M
to = lambda x: torch.tensor(x, dtype=torch.float64, device=DEV)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make_inputs(n, B, spectrum, seed, unit_v):
    """Ключи единичные. Значения единичные, как в игрушке (unit_v), или со случайными нормами (ничьих нет)."""
    rng = np.random.default_rng(seed)
    k = unit(rng.standard_normal((B, n, D)) * spectrum)
    v = unit(rng.standard_normal((B, n, D)))
    if not unit_v:
        v = v * rng.uniform(0.5, 1.5, (B, n, 1))
    return k, v


def test_tie_tolerance_is_shared():
    assert TIE_RTOL == np_cache.TIE == np_online.TIE


def test_cheapest_prefers_oldest_on_tie():
    cost = to([[1.0, 1.0 + 1e-12, 1.0 - 1e-12, 2.0],      # ничья трёх первых: старший из них — возраст 2
               [0.5, 1.0, 1.0, 0.5 + 1e-3]])              # минимум один, без ничьей
    age = torch.tensor([[5, 2, 9, 0], [3, 0, 1, 2]], device=DEV)
    assert cheapest(cost, age).tolist() == [1, 0]


@pytest.mark.parametrize("unit_v", [False, True], ids=["generic", "ties"])
@pytest.mark.parametrize("n", [16, 48, 64, 80, 96, 160])
def test_cache_rules_per_trial(n, unit_v):
    k, v = make_inputs(n, B=4, spectrum=np.ones(D), seed=n, unit_v=unit_v)
    ref = np.stack([np_cache.trial(k[i], v[i]) for i in range(len(k))])
    got = cache_rules_batch(to(k), to(v), M).cpu().numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("unit_v", [False, True], ids=["generic", "ties"])
@pytest.mark.parametrize("n", [64, 96])
@pytest.mark.parametrize("keys", ["iso", "aniso"])
@pytest.mark.parametrize("state", ["delta", "rls"])
@pytest.mark.parametrize("score", ["resid", "lev"])
def test_online_rules_per_trial(n, keys, state, score, unit_v):
    k, v = make_inputs(n, B=4, spectrum=np_online.SPECTRA[keys], seed=n + 1, unit_v=unit_v)
    ref = np.array([np_online.trial(k[i], v[i], state, score) for i in range(len(k))])
    K, V = to(k), to(v)
    S, cached = exclusive_online(K, V, M, write=state, cost=score, lam=np_online.LAM)
    np.testing.assert_allclose(mean_err(S, K, V, cached).cpu().numpy(), ref, rtol=1e-9)


# ---------- входы самой игрушки: рис. 2 и табл. 1 PDF ----------

def read_csv(name):
    lines = (ROOT / "tools" / "data" / name).read_text().split()
    return lines[0].split(","), np.array([[float(x) for x in l.split(",")] for l in lines[1:]])


@pytest.mark.slow
def test_figure2_matches_numpy():
    from toy_gpu import cache_rules_inputs
    hdr, ref = read_csv("cache_rules.csv")
    assert hdr[1:] == CACHE_RULES
    for row, (n, k, v) in zip(ref, cache_rules_inputs()):
        assert row[0] == pytest.approx(n / D)
        got = cache_rules_batch(to(k), to(v), M).mean(0).cpu().numpy()
        np.testing.assert_allclose(got, row[1:], rtol=0, atol=0.5e-5 + 1e-12, err_msg=f"n = {n}")


@pytest.mark.slow
def test_table1_matches_numpy():
    from toy_gpu import online_rules_inputs
    hdr, ref = read_csv("online_rules.csv")
    for row in ref:
        n = round(row[0] * D)
        for col, (keys, state, score) in enumerate(c.split("_") for c in hdr[1:]):
            K, V = map(to, online_rules_inputs(n, keys))
            S, cached = exclusive_online(K, V, M, write=state, cost=score, lam=np_online.LAM)
            got = mean_err(S, K, V, cached).mean().item()
            assert abs(got - row[1 + col]) <= 0.5e-3 + 1e-12, (n, keys, state, score, got, row[1 + col])
