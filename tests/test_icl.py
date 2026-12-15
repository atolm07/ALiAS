"""Регрессия в контексте (exactcache.icl): структуры M против явного обращения, окно против явного МНК по окну,
ядро записи против пошаговой рекурсии на numpy, РМНК при μ = 1, риск, fp32 против fp64 (контроль К4)."""
import math

import numpy as np
import pytest
import torch

from exactcache import icl

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="нужна видеокарта")


def keys(B=3, T=40, d=16, seed=0):
    """Анизотропные ключи: оси с убывающей мощностью + общее направление + два сильных направления."""
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(d, generator=g, dtype=torch.float64)
    U = torch.linalg.qr(torch.randn(d, 2, generator=g, dtype=torch.float64))[0]
    x = (torch.randn(B, T, d, generator=g, dtype=torch.float64) * torch.arange(1, d + 1) ** -0.6
         + 0.5 * mu / mu.norm() + torch.randn(B, T, 2, generator=g, dtype=torch.float64) @ U.T * 1.5)
    return icl.unit_rows(x)


def ref_cov(X, seed=1):
    g = torch.Generator().manual_seed(seed)
    Y = icl.unit_rows(X[:, :1] + 0.3 * torch.randn(X.shape[0], 500, X.shape[2], generator=g, dtype=torch.float64))
    return Y.transpose(1, 2) @ Y / 500


def kmeans_explicit(x, r):
    """Онлайн k-средних с точностью до знака, по одному ключу, без пакетов."""
    cen, cnt, states = [], [], []
    for k in x:
        states.append((np.array(cen).reshape(-1, len(k)).copy(), np.array(cnt, dtype=float)))
        if len(cen) < r:
            cen.append(k.copy())
            cnt.append(1.0)
            continue
        dots = np.array([c @ k for c in cen])
        j = int(np.argmin([c @ c - 2 * abs(dd) for c, dd in zip(cen, dots)]))
        s = -1.0 if dots[j] < 0 else 1.0
        cnt[j] += 1
        cen[j] = cen[j] + (s * k - cen[j]) / cnt[j]
    return states


def fd_explicit(x, r):
    """Frequent Directions через полное SVD: к наброску из r строк дописывается ключ, вычитается наименьший σ²."""
    d = x.shape[1]
    sk, states = np.zeros((r, d)), []
    for k in x:
        states.append(sk.copy())
        ext = np.vstack([sk, k])
        _, s, vt = np.linalg.svd(ext, full_matrices=False)
        s2 = np.zeros(r + 1)
        s2[:len(s)] = s ** 2
        vt_full = np.zeros((r + 1, d))
        vt_full[:len(s)] = vt
        keep = np.sqrt(np.clip(s2 - s2.min(), 0, None))
        sk = (keep[:, None] * vt_full)[:r]
    return states


def approx_P(struct, x, t, lam, Ro):
    """Явная матрица P̃ ≈ λ'I + Σ_{i<t} k_i k_iᵀ для структуры (numpy); x — все ключи последовательности."""
    d = x.shape[1]
    x_past = x[:t]
    G = x_past.T @ x_past
    s2 = np.diag(G).copy()
    if struct == "diag":
        return np.diag(lam + s2)
    if struct == "exact":
        return lam * np.eye(d) + G
    if struct == "dlr1":
        if t == 0:
            return lam * np.eye(d)
        s1 = x_past.sum(0)
        return np.diag(lam + s2 - s1 ** 2 / t) + np.outer(s1, s1) / t
    if struct in ("dct", "dft"):
        if struct == "dct":
            B = icl.dct_basis(d).numpy()
            pw = np.diag(B.T @ G @ B)
        else:
            Bt, freq = icl.dft_basis(d)
            B, freq = Bt.numpy(), freq.numpy()
            pw0 = np.diag(B.T @ G @ B)
            pw = np.array([pw0[freq == f].mean() for f in freq])
        return B @ np.diag(lam + pw) @ B.T
    m = struct.rstrip("0123456789")
    r = int(struct[len(m):])
    if m == "oracle":
        U = np.linalg.eigh(Ro)[1][:, -r:]
        C = U.T @ G @ U
        L = U @ C @ U.T
    elif m == "sample":
        e, V = np.linalg.eigh(G)
        L = V[:, -r:] @ np.diag(e[-r:]) @ V[:, -r:].T
    elif m == "groups":
        cen, cnt = kmeans_explicit(x, r)[t]
        L = (cen.T * cnt) @ cen if len(cnt) else np.zeros((d, d))
    else:
        sk = fd_explicit(x, r)[t]
        L = sk.T @ sk
        assert np.linalg.eigvalsh(G - L).min() > -1e-9                     # набросок FD не больше накопленного
    return np.diag(lam + np.clip(s2 - np.diag(L), 0, None)) + L


@pytest.mark.parametrize("struct", ["diag", "dlr1", "dct", "dft", "exact", "oracle1", "oracle4", "sample2", "sample8",
                                    "groups1", "groups4", "fd2", "fd4"])
@pytest.mark.parametrize("lam", [0.01, 1.0])
def test_structure_explicit(struct, lam):
    X = keys()
    Ro = ref_cov(X)
    data = {"X": X, "Ro": Ro}
    mk = icl.structure_mk(data, struct, [0.3, lam])[1]
    for b, t in [(0, 0), (1, 1), (2, 3), (0, 9), (1, 25), (2, 39)]:
        x = X[b].numpy()
        P = approx_P(struct, x, t, lam, Ro[b].numpy())
        want = np.linalg.solve(P, x[t])
        assert np.allclose(mk[b, t].numpy(), want, rtol=1e-8, atol=1e-10), (struct, b, t)


def test_groups_residual_nonnegative():
    """Средние по группам с точностью до знака: Σkkᵀ = внутригрупповой разброс + Σ n c cᵀ, остаток на диагонали ≥ 0."""
    x = keys(B=1, T=60)[0].numpy()
    for t, (cen, cnt) in enumerate(kmeans_explicit(x, 4)):
        if len(cnt):
            G = x[:t].T @ x[:t]
            assert np.linalg.eigvalsh(G - (cen.T * cnt) @ cen).min() > -1e-9


def test_bases_orthonormal():
    for d in (16, 32):
        for B in (icl.dct_basis(d), icl.dft_basis(d)[0]):
            assert torch.allclose(B.T @ B, torch.eye(d, dtype=torch.float64), atol=1e-12)


def test_woodbury_explicit():
    g = torch.Generator().manual_seed(3)
    d, r = 12, 3
    k, s2 = torch.randn(d, generator=g, dtype=torch.float64), torch.rand(d, generator=g, dtype=torch.float64) * 5
    F = torch.randn(d, r, generator=g, dtype=torch.float64)
    F[:, 2] = 0                                                                 # вырожденная ранговая часть
    D = 0.1 + (s2 - torch.diag(F @ F.T)).clamp(min=0)
    want = torch.linalg.solve(torch.diag(D) + F @ F.T, k)
    got = icl.woodbury(k[None, None], s2[None, None], F[None, None], [0.1, 0.5])
    assert torch.allclose(got[0, 0, 0], want, rtol=1e-10)


def test_truecov_dirs():
    X = keys()
    Ro = ref_cov(X)
    u = icl.truecov_dirs(X, Ro)
    for b, t in [(0, 0), (2, 17)]:
        v = torch.linalg.solve(Ro[b], X[b, t])
        assert torch.allclose(u[b, t], v / (v @ X[b, t]), rtol=1e-10)


def test_truecov_dirs_singular():
    """Вырожденный Ro (у всех ключей последние 4 координаты нулевые, как у некоторых голов Qwen3.5): псевдообратная даёт
    то же направление, что точное решение в подпространстве ключей, дополненное нулями."""
    X = keys(d=16)
    X[..., 12:] = 0
    X = icl.unit_rows(X)
    Ro = ref_cov(X)
    Ro[:, 12:, :] = 0
    Ro[:, :, 12:] = 0
    u = icl.truecov_dirs(X, Ro)
    assert torch.isfinite(u).all()
    for b, t in [(0, 0), (1, 33)]:
        v = torch.linalg.solve(Ro[b, :12, :12], X[b, t, :12])
        assert torch.allclose(u[b, t, :12], v / (v @ X[b, t, :12]), rtol=1e-8)
        assert torch.all(u[b, t, 12:] == 0)
    assert torch.allclose((u * X).sum(-1), torch.ones(X.shape[:2], dtype=X.dtype))


def test_kappa_singular():
    """κ в диагностиках — по ненулевой части спектра R: нулевые координаты ключей его не взрывают."""
    X = keys(B=2, T=400, d=16)
    full = icl.key_diagnostics(X)["kappa"]
    Z = X.clone()
    Z[..., 12:] = 0
    Z = icl.unit_rows(Z)
    k = icl.key_diagnostics(Z)["kappa"]
    assert np.all(np.isfinite(k)) and np.all(k < 1e6) and np.all(full < 1e6)


def scan_numpy(K, V, U, ST, cu, cs, snaps):
    """Пошаговая рекурсия на numpy в fp64 (эталон для ядра)."""
    K, V, U, ST = (np.asarray(a, dtype=np.float64) for a in (K, V, U, ST))
    B, T, d = K.shape
    out = np.zeros((len(cu), B, len(snaps), d, V.shape[-1]))
    for c in range(len(cu)):
        for b in range(B):
            S = np.zeros((d, V.shape[-1]))
            for t in range(max(snaps)):
                upd = np.zeros_like(S)
                for j in range(U.shape[3]):
                    tj = max(t - j, 0)
                    upd += np.outer(U[cu[c], b, t, j], V[b, tj] - S.T @ K[b, tj])
                S = S + ST[cs[c], b, t] * upd
                if t + 1 in snaps:
                    out[c, b, list(snaps).index(t + 1)] = S
    return out


@cuda
@pytest.mark.parametrize("d,kw", [(16, 1), (32, 1), (32, 3), (128, 1)])
def test_kernel_vs_numpy(d, kw):
    g = torch.Generator().manual_seed(d + kw)
    B, T, W = 3, 30, 128
    K = icl.unit_rows(torch.randn(B, T, d, generator=g, dtype=torch.float64))
    V = torch.randn(B, T, W, generator=g, dtype=torch.float64)
    U = icl.unit_rows(torch.randn(2, B, T, kw, d, generator=g, dtype=torch.float64)) / kw
    ST = torch.rand(3, B, T, generator=g, dtype=torch.float64)
    cu, cs, snaps = [1, 0, 1], [2, 0, 1], (7, 19, 30)
    want = scan_numpy(K, V, U, ST, cu, cs, snaps)
    args = [a.cuda() for a in (K, V, U, ST)] + [torch.tensor(cu, dtype=torch.int32, device="cuda"),
                                               torch.tensor(cs, dtype=torch.int32, device="cuda")]
    got64 = icl.scan(*args, snaps).cpu().numpy()
    got32 = icl.scan(*[a.float() for a in args[:4]], *args[4:], snaps).double().cpu().numpy()
    assert np.allclose(got64, want, rtol=1e-11, atol=1e-11)
    assert np.abs(got32 - want).max() < 1e-4 * max(1.0, np.abs(want).max())
    ref = icl.scan_reference(*args, snaps).cpu().numpy()
    assert np.allclose(ref, want, rtol=1e-11, atol=1e-11)


def toy_data(B=4, T=60, d=16, seed=5, device="cpu"):
    X = keys(B=B, T=T, d=d, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    A = torch.randn(B, d, icl.D_VAL, generator=g, dtype=torch.float64)
    Z = torch.randn(B, T, icl.D_VAL, generator=g, dtype=torch.float64)
    R = ref_cov(X)
    return {k: v.to(device) for k, v in icl.make_data(X, R, R, A, Z).items()}


@cuda
@pytest.mark.parametrize("lam", [0.01, 0.3])
def test_full_mu1_is_rls(lam):
    """Полное правило с точной M при μ = 1 — РМНК: после n шагов S_n = (λ'I + XᵀX)⁻¹XᵀY по всем столбцам V."""
    data = toy_data(device="cuda")
    cfg = [icl.Cfg("exact", "full", lam=lam, mu=1.0)]
    dirs, steps, iu, is_ = icl.build_inputs(data, "exact", cfg, torch.float64)
    snaps = (17, 60)
    S = icl.scan(data["X"], data["V"], dirs, steps, iu, is_, snaps)[0]
    for si, n in enumerate(snaps):
        X, V = data["X"][:, :n], data["V"][:, :n]
        ridge = torch.linalg.solve(lam * torch.eye(X.shape[2], dtype=X.dtype, device="cuda") + X.transpose(1, 2) @ X,
                                   X.transpose(1, 2) @ V)
        assert torch.allclose(S[:, si], ridge, rtol=1e-8, atol=1e-9)


@cuda
@pytest.mark.parametrize("K", [2, 4])
def test_apa_is_window_ls(K):
    """Окно при β = 1: S_t = argmin_S ‖Y_t − X_tᵀS‖² + δ‖S − S_{t−1}‖² (явный МНК по окну через lstsq)."""
    data = toy_data(device="cuda")
    delta = 0.05
    cfg = [icl.Cfg(f"apa{K}", "—", beta=1.0, delta=delta)]
    dirs, steps, iu, is_ = icl.build_inputs(data, f"apa{K}", cfg, torch.float64)
    for t in (1, 2, K + 3, 40):
        S0, S1 = icl.scan(data["X"], data["V"], dirs, steps, iu, is_, (t, t + 1))[0].transpose(0, 1).cpu().numpy()
        X, V = data["X"].cpu().numpy(), data["V"].cpu().numpy()
        for b in range(X.shape[0]):
            idx = [t - j for j in range(K) if t - j >= 0]                  # окно для шага t + 1 (0-based t)
            Xw, Yw = X[b, idx], V[b, idx]
            d = Xw.shape[1]
            Aug = np.vstack([Xw, np.sqrt(delta) * np.eye(d)])
            rhs = np.vstack([Yw, np.sqrt(delta) * S0[b]])
            want = np.linalg.lstsq(Aug, rhs, rcond=None)[0]
            assert np.allclose(S1[b], want, rtol=1e-8, atol=1e-9), (K, t, b)


def test_risks_from_states():
    g = torch.Generator().manual_seed(7)
    C, B, NS, d, dv = 2, 3, 2, 8, 5
    st = torch.randn(C, B, NS, d, 2 * dv, generator=g, dtype=torch.float64)
    A = torch.randn(B, d, dv, generator=g, dtype=torch.float64)
    M = torch.randn(B, d, d, generator=g, dtype=torch.float64)
    R = M @ M.transpose(1, 2)
    got = icl.risks_from_states(st, A, R)
    for c, b, s, j in [(0, 0, 0, 0), (1, 2, 1, 1)]:
        S = st[c, b, s, :, :dv] + math.sqrt(icl.NOISES[j]) * st[c, b, s, :, dv:]
        E = S - A[b]
        assert torch.isclose(got[c, b, s, j], torch.trace(E.T @ R[b] @ E) / torch.trace(A[b].T @ R[b] @ A[b]))


def test_synth_families():
    """Генераторы: ключи единичной длины, блок воспроизводится, формы видны в диагностиках."""
    out = {}
    for fam in ("iso", "common-0.6", "axes-100", "rot-100", "strong-4-30", "ar1-0.9"):
        a = icl.synth_block(fam, 0, T=40, n=16, n_ref=512, device="cpu")
        b = icl.synth_block(fam, 0, T=40, n=16, n_ref=512, device="cpu")
        assert torch.equal(a["X"], b["X"]) and torch.equal(a["A"], b["A"])
        assert torch.allclose(a["X"].norm(dim=-1), torch.ones(16, 40, dtype=torch.float64))
        out[fam] = {k: float(np.median(v)) for k, v in a["diag"].items()}
    assert out["common-0.6"]["mean_share"] > 0.4 > out["iso"]["mean_share"] + 0.3
    assert out["axes-100"]["axial"] > 0.9 > 0.6 > out["rot-100"]["axial"]       # у изотропных C ∝ I — тоже «осевая»
    assert out["strong-4-30"]["conc4"] > 0.6 > out["iso"]["conc4"]
    assert out["axes-100"]["kappa"] > 30 and out["iso"]["kappa"] < 5


@cuda
def test_fp32_matches_fp64():
    """Контроль К4 в малом: риски в fp32 и fp64 на одних последовательностях отличаются меньше чем на 1%."""
    data = icl.synth_block("axes-100", 0, n=32, device="cuda")
    snaps = (64, 128, 320)
    for unit, cfgs in [("base", [icl.Cfg("delta", "—", beta=0.5), icl.Cfg("truecov", "—", beta=0.7)]),
                       ("diag", [icl.Cfg("diag", "full", lam=0.01, mu=16.0), icl.Cfg("diag", "dir", lam=0.1, beta=1.0)]),
                       ("fd4", [icl.Cfg("fd4", "full", lam=0.003, mu=4.0)]),
                       ("exact", [icl.Cfg("exact", "full", lam=0.01, mu=1.0)]),
                       ("apa4", [icl.Cfg("apa4", "—", beta=0.7, delta=0.03)])]:
        sl = {0: (0, 32)}
        r32 = icl.evaluate(data, unit, {0: cfgs}, sl, snaps, torch.float32)[0]
        r64 = icl.evaluate(data, unit, {0: cfgs}, sl, snaps, torch.float64)[0]
        assert ((r32 - r64).abs() / r64).max() < 1e-2, unit


def test_exact_across_chunks():
    """Точная P⁻¹ блоками по 64 шага: на шагах из второго и третьего блока — как явное обращение."""
    X = keys(B=2, T=150, d=16, seed=9)
    mk = icl.structure_mk({"X": X}, "exact", [0.01, 1.0])
    for i, lam in enumerate([0.01, 1.0]):
        for b, t in [(0, 63), (0, 64), (1, 100), (1, 149)]:
            P = lam * torch.eye(16, dtype=torch.float64) + X[b, :t].T @ X[b, :t]
            assert torch.allclose(mk[i, b, t], torch.linalg.solve(P, X[b, t]), rtol=1e-9, atol=1e-11), (lam, b, t)


@pytest.mark.parametrize("struct", ["diag", "dlr1", "dft", "oracle2", "sample4", "groups4", "fd2"])
def test_time_chunks_consistent(struct):
    """Счёт кусками по времени не меняет результата: мелкие куски против одного большого."""
    X = keys(B=2, T=70, d=16, seed=11)
    data = {"X": X, "Ro": ref_cov(X)}
    whole = icl.structure_mk(data, struct, [0.03, 3.0])
    parts = torch.cat([mk for _, mk in icl.mk_chunks(data, struct, [0.03, 3.0], budget=1500)], 2)
    assert torch.allclose(whole, parts, rtol=1e-12, atol=1e-14)
