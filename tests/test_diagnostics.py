"""Диагностики этапа 1 (exactcache.diagnostics) против прямого счёта и перебора."""
import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from exactcache.diagnostics import candidate_costs, layer_diagnostics, n_eff, spearman, top_overlap, window_stats

LAM = 1e-3


def test_n_eff_matches_direct_sum():
    rng = np.random.default_rng(42)
    la = torch.tensor(np.log(rng.uniform(0.5, 1.0, (3, 50))))
    got = n_eff(la)
    L = la.cumsum(-1)
    for t in (0, 7, 49):
        want = (2 * (L[:, t:t + 1] - L[:, :t + 1])).exp().sum(-1)
        torch.testing.assert_close(got[:, t], want)


def test_candidate_costs_match_refit_without_pair():
    """‖r_j‖² и ‖r_j‖²/(1 + g_j) для МНК-состояния без пары j — через полную подгонку и перебором."""
    rng = np.random.default_rng(42)
    t, dk, dv = 30, 8, 5
    K = torch.tensor(rng.standard_normal((t, dk)) * np.arange(1, dk + 1) ** -1.0)
    Y = torch.tensor(rng.standard_normal((t, dv)))
    P = K.T @ K + LAM * torch.eye(dk, dtype=K.dtype)
    KP = K @ torch.linalg.inv(P)
    h = (KP * K).sum(-1)
    _, c_res, c_lev = candidate_costs(K, KP, h, Y)
    for j in range(t):
        keep = [i for i in range(t) if i != j]
        Pj = K[keep].T @ K[keep] + LAM * torch.eye(dk, dtype=K.dtype)
        Sj = torch.linalg.solve(Pj, K[keep].T @ Y[keep])
        r2 = ((Y[j] - Sj.T @ K[j]) ** 2).sum()
        g = K[j] @ torch.linalg.solve(Pj, K[j])
        torch.testing.assert_close(c_res[j], r2, rtol=1e-9, atol=0)
        torch.testing.assert_close(c_lev[j], r2 / (1 + g), rtol=1e-9, atol=0)


def test_window_stats_against_direct_formulas():
    rng = np.random.default_rng(1)
    t, dk, dv = 40, 6, 4
    K = torch.tensor(rng.standard_normal((t, dk)))
    V = torch.tensor(rng.standard_normal((t, dv)))
    rho = torch.tensor(np.cumprod(np.full(t, 0.97))[::-1].copy())
    st = window_stats(K, V, rho, LAM, m=5)
    s = np.linalg.svd(K.numpy(), compute_uv=False)
    assert st["deff"].item() == pytest.approx((s ** 2).sum() ** 2 / (s ** 4).sum(), rel=1e-12)
    sw = np.linalg.svd((K * rho[:, None]).numpy(), compute_uv=False)
    assert st["deff_w"].item() == pytest.approx((sw ** 2).sum() ** 2 / (sw ** 4).sum(), rel=1e-12)
    for tag, Y in (("A", V), ("a", V * rho[:, None])):
        A = np.vstack([K.numpy(), np.sqrt(LAM) * np.eye(dk)])
        B = np.vstack([Y.numpy(), np.zeros((dk, dv))])
        S = np.linalg.lstsq(A, B, rcond=None)[0]
        lin = ((K.numpy() @ S - Y.numpy()) ** 2).sum() / (Y.numpy() ** 2).sum()
        assert st[f"lin_{tag}"].item() == pytest.approx(lin, rel=1e-9)
    x, y = torch.tensor(rng.standard_normal((3, 20))), torch.tensor(rng.standard_normal((3, 20)))
    for i in range(3):
        assert spearman(x, y)[i].item() == pytest.approx(spearmanr(x[i], y[i]).statistic, rel=1e-12)
    assert top_overlap(x, x, 4).tolist() == [1.0, 1.0, 1.0]


def test_layer_diagnostics_shapes_and_kappa_without_decay():
    rng = np.random.default_rng(2)
    T, n, H, dk = 3, 64, 2, 8
    k = rng.standard_normal((T, n, H, dk)).astype(np.float16)
    v = rng.standard_normal((T, n, H, dk)).astype(np.float16)
    la = np.zeros((T, n, H), np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = layer_diagnostics(k, v, la, points=[16, 64], device=dev, budget=n * H * dk)   # по тексту за раз
    assert out["kappa"].shape == (T, H, 2)
    torch.testing.assert_close(out["kappa"][..., 1], torch.full((T, H), n / dk, dtype=torch.float64))
    torch.testing.assert_close(out["lin_A"], out["lin_a"])                # без затухания (a) = A
