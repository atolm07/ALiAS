"""Предобусловленная запись (exactcache.precond): ключи записи против явных матриц, блочное ядро против пошаговой рекурсии."""
import pytest
import torch

from exactcache.gdn import l2norm
from exactcache.precond import asym_delta, reference, write_keys

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="нужна видеокарта")


def keys(B=2, T=150, H=3, d=16, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(H, d, generator=g)
    k = torch.randn(B, T, H, d, generator=g) * torch.arange(1, d + 1) ** -0.7 + 0.6 * l2norm(mu)
    return l2norm(k.double()).to(device)


@pytest.mark.parametrize("variant", ["diag", "dlr1", "full"])
@pytest.mark.parametrize("lam", [1e-2, 1.0])
def test_write_keys_explicit(variant, lam):
    k = keys()
    u = write_keys(k, variant, lam)
    B, T, H, d = k.shape
    assert torch.allclose((u * k).sum(-1), torch.ones(B, T, H, dtype=k.dtype), atol=1e-10)   # kᵀu = 1
    for b, t, h in [(0, 0, 0), (1, 1, 2), (0, 37, 1), (1, T - 1, 0)]:
        past = k[b, :t, h]
        P = lam * torch.eye(d, dtype=k.dtype) + past.T @ past
        if variant == "diag":
            M = torch.diag(1 / torch.diag(P))
        elif variant == "full":
            M = torch.linalg.inv(P)
        else:
            if t == 0:
                M = torch.eye(d, dtype=k.dtype) / lam
            else:
                s1 = past.sum(0)
                A = torch.diag(torch.diag(P) - s1 ** 2 / t) + torch.outer(s1, s1) / t
                M = torch.linalg.inv(A)
        mk = M @ k[b, t, h]
        assert torch.allclose(u[b, t, h], mk / (k[b, t, h] @ mk), rtol=1e-8, atol=1e-10), (variant, b, t, h)


def test_delta_keys_unchanged():
    k = keys()
    assert write_keys(k, "delta", 1.0) is k


@cuda
@pytest.mark.parametrize("variant", ["delta", "dlr1", "full"])
def test_asym_kernel_matches_recurrence(variant):
    """Блочное ядро fla с разными ключами чтения и записи = пошаговая рекурсия (T не кратно 64)."""
    B, T, H, d, dv = 2, 200, 3, 64, 32
    g = torch.Generator().manual_seed(1)
    k = keys(B, T, H, d, seed=1)
    q = l2norm(torch.randn(B, T, H, d, generator=g, dtype=torch.float64))
    v = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64) * 0.9 + 0.05
    u = write_keys(k, variant, 0.1)
    ref = reference(q, k, u, v, beta, d ** -0.5)
    dev = lambda x: x.float().cuda()
    got = asym_delta(dev(q), dev(k), dev(u), dev(v), dev(beta), d ** -0.5).double().cpu()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 5e-3, rel                                         # ядра fla считают произведения в TF32: у дельты тоже 1,6·10⁻³


def test_write_keys_norm_is_dlr1_with_growing_lambda():
    """dlr1 по средним с λ_h = dlr1 по суммам с λ_t = λ_h · t (u не зависит от масштаба M)."""
    from exactcache.precond import write_keys_norm
    k = keys()
    lam = torch.tensor([0.3, 1.0, 3.0], dtype=k.dtype)
    u = write_keys_norm(k, lam)
    B, T, H, d = k.shape
    assert torch.equal(u[:, 0], k[:, 0])
    for b, t, h in [(0, 1, 0), (1, 37, 1), (0, T - 1, 2)]:
        past = k[b, :t, h]
        s1 = past.sum(0)
        A = torch.diag(lam[h] * t + (past ** 2).sum(0) - s1 ** 2 / t) + torch.outer(s1, s1) / t
        mk = torch.linalg.solve(A, k[b, t, h])
        assert torch.allclose(u[b, t, h], mk / (k[b, t, h] @ mk), rtol=1e-8, atol=1e-10)


@cuda
@pytest.mark.parametrize("variant", ["delta", "dlr1n"])
def test_asym_fn_gradients(variant):
    """Градиенты AsymDeltaFn (и через u = write_keys_norm(k, λ) — по k и λ) против автоградиента пошаговой рекурсии fp64."""
    from exactcache.precond import AsymDeltaFn, write_keys_norm
    B, T, H, d, dv = 1, 150, 2, 64, 64
    g = torch.Generator().manual_seed(3)
    k0 = torch.randn(B, T, H, d, generator=g, dtype=torch.float64) * torch.arange(1, d + 1) ** -0.5 + 0.5
    q0 = torch.randn(B, T, H, d, generator=g, dtype=torch.float64)
    v0 = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    b0 = torch.rand(B, T, H, generator=g, dtype=torch.float64) * 0.8 + 0.1
    l0 = torch.tensor([0.05, 0.5], dtype=torch.float64).log()
    do = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)

    def run(dtype, device, fn):
        xs = [t.to(device, dtype).requires_grad_() for t in (q0, k0, v0, b0, l0)]
        q, k, v, b, ll = xs
        qn, kn = l2norm(q), l2norm(k)
        u = kn if variant == "delta" else write_keys_norm(kn, ll.exp())
        o = fn(qn, kn, u, v, b)
        (o * do.to(device, dtype)).sum().backward()
        return [x.grad.double().cpu() if x.grad is not None else torch.zeros_like(x, device="cpu") for x in xs]

    ref = run(torch.float64, "cuda", lambda q, k, u, v, b: reference(q, k, u, v, b, d ** -0.5))
    got = run(torch.float32, "cuda", lambda q, k, u, v, b: AsymDeltaFn.apply(q, k, u, v, b, d ** -0.5))
    for name, r, x in zip(("q", "k", "v", "beta", "log_lam"), ref, got):
        if r.abs().max() == 0:
            continue
        rel = ((x - r).norm() / r.norm()).item()
        assert rel < 1e-2, (name, rel)


def _rule_inputs(B=2, T=40, H=2, d=8, seed=5):
    g = torch.Generator().manual_seed(seed)
    k = l2norm(torch.randn(B, T, H, d, generator=g, dtype=torch.float64) * torch.arange(1, d + 1) ** -0.5 + 0.4)
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64) * 0.9 + 0.05
    lam = torch.tensor([0.05, 1.0], dtype=torch.float64)
    return k, beta, lam


@pytest.mark.parametrize("rule", ["dlr1", "diag_s", "dlr1_s", "rls"])
def test_write_rule_explicit(rule):
    """u и шаг против явного построения P_{t−1} = λI + Σ_{i<t} β_i k_i k_iᵀ (или её приближения) и обращения."""
    from exactcache.precond import write_rule
    k, beta, lam = _rule_inputs()
    u, step = write_rule(k, beta, rule, lam)
    B, T, H, d = k.shape
    eye = torch.eye(d, dtype=torch.float64)
    for b in range(B):
        for h in range(H):
            for t in (0, 1, 7, T - 1):
                kk, bb = k[b, :t, h], beta[b, :t, h]
                full = lam[h] * eye + (bb[:, None] * kk).T @ kk
                if rule == "rls":
                    P = full
                elif rule == "diag_s":
                    P = torch.diag(torch.diag(full))
                else:
                    s1, c = (bb[:, None] * kk).sum(0), bb.sum().clamp(min=1e-6)
                    low = torch.outer(s1, s1) / c
                    P = lam[h] * eye + torch.diag(torch.diag(full - lam[h] * eye - low).clamp(min=0)) + low
                mk = torch.linalg.solve(P, k[b, t, h])
                g = k[b, t, h] @ mk
                want = beta[b, t, h] if rule == "dlr1" else beta[b, t, h] * g / (1 + beta[b, t, h] * g)
                assert torch.allclose(u[b, t, h], mk / g, atol=1e-9, rtol=1e-8), (rule, t)
                assert torch.allclose(step[b, t, h], want, atol=1e-10, rtol=1e-8), (rule, t)
    assert torch.allclose((k * u).sum(-1), torch.ones_like(beta), atol=1e-9)


def test_write_rule_rls_is_weighted_ridge():
    """Запись по правилу rls даёт взвешенный гребневый МНК после каждого шага: чтение в конце совпадает с решением."""
    from exactcache.precond import write_rule
    k, beta, lam = _rule_inputs()
    B, T, H, d = k.shape
    v = torch.randn(B, T, H, 5, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    u, step = write_rule(k, beta, "rls", lam)
    out = reference(k, k, u, v, step, 1.0)                           # o_t = S_tᵀ k_t
    for b in range(B):
        for h in range(H):
            for t in (0, 9, T - 1):
                kk, bb, vv = k[b, :t + 1, h], beta[b, :t + 1, h], v[b, :t + 1, h]
                S = torch.linalg.solve(lam[h] * torch.eye(d, dtype=torch.float64) + (bb[:, None] * kk).T @ kk,
                                       (bb[:, None] * kk).T @ vv)
                assert torch.allclose(out[b, t, h], S.T @ k[b, t, h], atol=1e-9), (b, h, t)


@cuda
@pytest.mark.parametrize("rule", ["dlr1_s", "rls"])
def test_write_rule_gradients(rule):
    """Градиенты слоя с нуля (write_rule → AsymDeltaFn) по q, k, v, β и log λ против автоградиента рекурсии fp64."""
    from exactcache.precond import AsymDeltaFn, write_rule
    B, T, H, d, dv = 2, 128, 1, 32, 64
    g = torch.Generator().manual_seed(7)
    k0 = torch.randn(B, T, H, d, generator=g, dtype=torch.float64) + 0.3
    q0 = torch.randn(B, T, H, d, generator=g, dtype=torch.float64)
    v0 = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    b0 = torch.randn(B, T, H, generator=g, dtype=torch.float64)
    l0 = torch.tensor([0.5], dtype=torch.float64).log()
    do = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)

    def run(dtype, fn):
        xs = [t.to("cuda", dtype).requires_grad_() for t in (q0, k0, v0, b0, l0)]
        q, k, v, b, ll = xs
        qn, kn = l2norm(q), l2norm(k)
        u, step = write_rule(kn, torch.sigmoid(b), rule, ll.exp())
        (fn(qn, kn, u, v, step) * do.to("cuda", dtype)).sum().backward()
        return [x.grad.double().cpu() for x in xs]

    ref = run(torch.float64, lambda q, k, u, v, b: reference(q, k, u, v, b, 1.0))
    got = run(torch.float32, lambda q, k, u, v, b: AsymDeltaFn.apply(q, k, u, v, b, 1.0))
    for name, r, x in zip(("q", "k", "v", "beta", "log_lam"), ref, got):
        rel = ((x - r).norm() / r.norm()).item()
        assert rel < 1e-2, (name, rel)


@cuda
@pytest.mark.parametrize("d", [33, 64])
@pytest.mark.parametrize("rule", ["delta", "dlr1_s"])
def test_write_rule_kernel_other_key_sizes(rule, d):
    """Этап ПМ2: нечётная (33) и двойная (64) размерность ключа — блочное ядро с правилом записи = пошаговая рекурсия."""
    from exactcache.precond import AsymDeltaFn, write_rule
    B, T, H, dv = 2, 256, 1, 64
    g = torch.Generator().manual_seed(3)
    k = keys(B, T, H, d, seed=3)
    q = l2norm(torch.randn(B, T, H, d, generator=g, dtype=torch.float64))
    v = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64) * 0.9 + 0.05
    lam = torch.full((H,), 0.3, dtype=torch.float64)
    u, step = write_rule(k, beta, rule, lam)
    ref = reference(q, k, u, v, step, 1.0)
    dev = lambda x: x.float().cuda()
    u32, step32 = write_rule(dev(k), dev(beta), rule, dev(lam))
    got = AsymDeltaFn.apply(dev(q), dev(k), u32, dev(v), step32, 1.0).double().cpu()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 5e-3, rel


@cuda
def test_write_mixer_same_init_and_delta_path():
    """У всех правил при одном сиде одинаковые начальные веса; при λ → ∞ правило dlr1 переходит в дельту."""
    from exactcache.mqar import MQARNet, make_batch
    nets = {}
    for rule in ("delta", "dlr1", "dlr1_s", "rls"):
        torch.manual_seed(42)
        nets[rule] = MQARNet(f"w_{rule}").cuda()
    for rule in ("dlr1", "dlr1_s", "rls"):
        for (n, a), (_, b) in zip(nets["delta"].named_parameters(),
                                  [(n, p) for n, p in nets[rule].named_parameters() if "log_lam" not in n]):
            assert torch.equal(a, b), (rule, n)
    x, pos, y = make_batch(4, 12, torch.Generator(device="cuda").manual_seed(0))
    nets["dlr1"].mix[0].log_lam.data.fill_(14.0)                    # λ ≈ 10⁶: запись неотличима от дельты
    a, b = nets["delta"](x, pos), nets["dlr1"](x, pos)
    assert torch.allclose(a, b, atol=2e-3, rtol=2e-3), (a - b).abs().max()
    for rule in ("dlr1_s", "rls"):
        out = nets[rule](x, pos)
        assert torch.isfinite(out).all()
        out.float().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in nets[rule].parameters())
