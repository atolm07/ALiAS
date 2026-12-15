"""Этап 2а: кэш в готовой GDN — блочный алгоритм против пошагового эталона, ядро fla, совпадение с моделью."""
import pytest
import torch

from exactcache.cachelayer import gated_delta
from exactcache.retrofit import cached_gdn, reference_retrofit

CACHED = ("window", "lola", "hola", "ours")


def inputs(B, T, H, dk, dv, dtype, device="cpu", seed=42):
    g = torch.Generator(device=device).manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, device=device, dtype=dtype)
    q = torch.nn.functional.normalize(rnd(B, T, H, dk), dim=-1)
    k = torch.nn.functional.normalize(rnd(B, T, H, dk), dim=-1)
    v = rnd(B, T, H, dv)
    log_alpha = -0.2 * torch.rand(B, T, H, generator=g, device=device, dtype=dtype)
    beta = torch.sigmoid(rnd(B, T, H))
    return q, k, v, log_alpha, beta


@pytest.mark.parametrize("read", ("exact", "delta", "replay"))
@pytest.mark.parametrize("variant", CACHED)
def test_block_algorithm_matches_stepwise_reference(variant, read):
    """Чтение (виртуальная консолидация), причинный маршрут в конце блока, пересчёт состояния без пар кэша,
    дописывание вытесненных — блочный путь совпадает с пошаговым эталоном в fp64. Чтение двух видов:
    точное (веса минимальной нормы), дельта-консолидация (эталон дописывает пары кэша по одной поверх
    состояния) и повтор в начале блока (пары кэша — до токенов блока).
    Длина 40 при блоке 16: три блока, последний неполный; m = 4 (у «как LoLA» — окно 2 и кэш 2)."""
    B, T, H, dk, dv, m, C = 2, 40, 2, 6, 5, 4, 16
    x = inputs(B, T, H, dk, dv, torch.float64)
    out = cached_gdn(*x, variant, m, 1e-2, 0.4, C=C, impl="torch", read=read)
    ref = reference_retrofit(*x, variant, m, 1e-2, 0.4, C=C, read=read)
    assert (out - ref).abs().max().item() < 1e-10


def test_no_cache_is_plain_gdn():
    """При m = 0 цикл по блокам с передачей состояния — это обычный Gated DeltaNet."""
    B, T, H, dk, dv, C = 2, 40, 2, 6, 5, 16
    q, k, v, la, b = inputs(B, T, H, dk, dv, torch.float64)
    out = cached_gdn(q, k, v, la, b, "ours", 0, 1e-2, 0.4, C=C, impl="torch")
    plain, _ = gated_delta(q, k, v, la, b, None, "torch")
    assert (out - 0.4 * plain).abs().max().item() < 1e-12


def test_routing_is_causal():
    """Выход на позициях до конца блока не зависит от токенов после них: маршрут решается в конце блока
    только по пришедшим парам. Меняем вторую половину последовательности — первая половина не меняется."""
    B, T, H, dk, dv, m, C = 1, 48, 1, 6, 5, 4, 16
    x = list(inputs(B, T, H, dk, dv, torch.float64))
    y = [t.clone() for t in x]
    y[2][:, 24:] += 1.0
    y[0][:, 24:] = torch.nn.functional.normalize(y[0][:, 24:] + 0.5, dim=-1)
    for variant in CACHED:
        a = cached_gdn(*x, variant, m, 1e-2, 1.0, C=C, impl="torch")
        b = cached_gdn(*y, variant, m, 1e-2, 1.0, C=C, impl="torch")
        assert (a[:, :24] - b[:, :24]).abs().max().item() == 0.0


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="нужен CUDA")
@pytest.mark.parametrize("read", ("exact", "delta", "replay"))
@pytest.mark.parametrize("variant", CACHED)
def test_fla_kernel_matches_torch(variant, read):
    """Ядро fla внутри алгоритма против пошаговой рекурсии на PyTorch (fp32; TF32 в Triton)."""
    B, T, H, dk, dv, m, C = 1, 192, 2, 32, 32, 16, 64
    x = inputs(B, T, H, dk, dv, torch.float32, device="cuda")
    a = cached_gdn(*x, variant, m, 1e-2, dk ** -0.5, C=C, impl="fla", read=read)
    b = cached_gdn(*x, variant, m, 1e-2, dk ** -0.5, C=C, impl="torch", read=read)
    assert ((a - b).norm() / b.norm()).item() < 1e-2


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="нужен CUDA")
def test_model_logits_unchanged_without_cache():
    """GDN 340M: подмена ядра с m = 0 даёт те же логиты, что исходная модель (допуск как у ядра в fp32)."""
    from exactcache.models import load_model
    from exactcache.retrofit import exact_cache
    model, tok = load_model("gdn-340m")
    x = tok("The phone number of James Smith is 555-123-4567. " * 40, return_tensors="pt")["input_ids"][:, :300].cuda()
    with torch.no_grad():
        ref = model(x, use_cache=False).logits.float()
        with exact_cache(model, "none", 0):
            same = model(x, use_cache=False).logits.float()
        with exact_cache(model, "ours", 0):
            got = model(x, use_cache=False).logits.float()
    assert torch.equal(same, ref)
    assert ((got - ref).norm() / ref.norm()).item() < 5e-3
