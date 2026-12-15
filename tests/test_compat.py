"""Замена flash_attn_func для полного внимания fla совпадает с явной формулой softmax-внимания."""
import pytest
import torch

from exactcache.compat import reference_attention, sdpa_flash_attn_func

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("h_kv", [16, 8])                  # без GQA и как в гибриде m-a-p (16 на 8)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_sdpa_matches_reference(h_kv, dtype):
    g = torch.Generator(device=DEV).manual_seed(42)
    q = torch.randn(2, 300, 16, 64, generator=g, device=DEV).to(dtype)
    k = torch.randn(2, 300, h_kv, 64, generator=g, device=DEV).to(dtype)
    v = torch.randn(2, 300, h_kv, 64, generator=g, device=DEV).to(dtype)
    o = sdpa_flash_attn_func(q, k, v, causal=True)
    ref = reference_attention(q, k, v, causal=True)
    tol = 1e-3 if dtype == torch.float32 else 2e-2
    assert ((o.float() - ref.float()).norm() / ref.float().norm()).item() < tol
