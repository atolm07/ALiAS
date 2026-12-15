"""Слой GDN с точным кэшем (этап 4а): блочная логика против пошагового эталона, ядро fla против PyTorch."""
import pytest
import torch

from exactcache.cachelayer import MemoryMixer, gated_delta, reference_cache

VARIANTS = [("excl", "residual"), ("excl", "gsum"), ("incl", "gsum")]


def inputs(B, T, H, dk, dv, dtype, device="cpu", seed=42):
    g = torch.Generator(device=device).manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, device=device, dtype=dtype)
    q = torch.nn.functional.normalize(rnd(B, T, H, dk), dim=-1)
    k = torch.nn.functional.normalize(rnd(B, T, H, dk), dim=-1)
    v = rnd(B, T, H, dv)
    beta = torch.sigmoid(rnd(B, T, H))
    gate = -0.2 * torch.rand(B, T, H, generator=g, device=device, dtype=dtype)
    eta = torch.sigmoid(rnd(B, T, H))
    return q, k, v, beta, gate, eta


def mixer(cache, read, H, dk, dv, m, C, impl, dtype, device="cpu"):
    mx = MemoryMixer(8, H, dk, dv, m=m, cache=cache, read=read, block=C, impl=impl).to(device, dtype)
    with torch.no_grad():
        mx.log_tau.copy_(torch.tensor([1.5, 2.5][:H], dtype=dtype))
        mx.null.copy_(torch.tensor([0.3, -0.4][:H], dtype=dtype))
    return mx


@pytest.mark.parametrize("cache,read", VARIANTS)
def test_block_logic_matches_stepwise_reference(cache, read):
    """Блочный путь (маршрут, консолидация, маски, Д1) = пошаговый эталон в fp64.

    Длина 40 при блоке 16: три блока, последний неполный; m = 4 — кэш заполняется в первом же блоке.
    """
    B, T, H, dk, dv, m, C = 2, 40, 2, 6, 5, 4, 16
    q, k, v, beta, gate, eta = inputs(B, T, H, dk, dv, torch.float64)
    mx = mixer(cache, read, H, dk, dv, m, C, "torch", torch.float64)
    out = mx.mix_cache(q, k, v, beta, gate, eta if read == "gsum" else None, None)
    ref = reference_cache(q, k, v, beta, gate, m, cache, read, mx.log_tau.exp().detach(), mx.null.detach(),
                          eta if read == "gsum" else None, C=C)
    assert (out - ref).abs().max().item() < 1e-10


@pytest.mark.parametrize("cache,read", VARIANTS)
def test_empty_cache_is_plain_gdn(cache, read):
    """При m = 0 слой с кэшем совпадает с обычным Gated DeltaNet (у «как HOLA» и так всё пишется)."""
    B, T, H, dk, dv, C = 2, 40, 2, 6, 5, 16
    q, k, v, beta, gate, eta = inputs(B, T, H, dk, dv, torch.float64)
    mx = mixer(cache, read, H, dk, dv, 4, C, "torch", torch.float64)
    mx.m = 0
    out = mx.mix_cache(q, k, v, beta, gate, eta if read == "gsum" else None, None)
    plain, _ = gated_delta(q, k, v, gate, beta, None, "torch")
    assert (out - plain).abs().max().item() < 1e-12


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="нужен CUDA")
@pytest.mark.parametrize("cache,read", VARIANTS)
def test_fla_kernel_matches_torch_with_grads(cache, read):
    """Ядро fla внутри блочного цикла (начальное состояние каждого блока, обратный проход через него)
    против пошаговой рекурсии на PyTorch: выход и градиенты по q, k, v, β, g, η, τ, нулевому слоту.

    Допуск 2e-2 по относительной норме: матричные произведения в Triton идут в TF32
    (у самого ядра ≈ 1e-3, `tests/test_fla_kernel.py`), а цикл по блокам их накапливает.
    """
    B, T, H, dk, dv, m, C = 2, 64, 1, 16, 16, 4, 16
    base = inputs(B, T, H, dk, dv, torch.float32, device="cuda")
    w = torch.randn(B, T, H, dv, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))
    res = {}
    for impl in ("fla", "torch"):
        leaves = [t.clone().requires_grad_() for t in base]
        q, k, v, beta, gate, eta = leaves
        mx = mixer(cache, read, H, dk, dv, m, C, impl, torch.float32, device="cuda")
        out = mx.mix_cache(q, k, v, beta, gate, eta if read == "gsum" else None, None)
        (out * w).sum().backward()
        grads = [t.grad for t in leaves[:5]] + ([eta.grad] if read == "gsum" else []) + [mx.log_tau.grad, mx.null.grad]
        res[impl] = (out.detach(), [x.detach() for x in grads])
    rel = lambda a, b: ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
    assert rel(res["fla"][0], res["torch"][0]) < 2e-2
    for a, b in zip(res["fla"][1], res["torch"][1]):
        assert rel(a, b) < 2e-2
