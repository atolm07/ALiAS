"""Ядра fla для Gated DeltaNet на нашей видеокарте (RTX 50xx, sm_120) против эталонной рекурсии.

Вызываем ядра так же, как слой fla.layers.GatedDeltaNet: сырые a, b и q, k после свёртки,
sigmoid, затухание и L2-нормировка — внутри ядра, состояние в раскладке state_v_first.
Эталон — exactcache.gdn.gdn_recurrent в fp64.
"""
import pytest
import torch

from exactcache.gdn import gdn_gates, gdn_recurrent

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="нужен CUDA")]

# Допуск на относительную ошибку ‖o − o_ref‖ / ‖o_ref‖. Замер на RTX 5070 (fla 0.6.1, Triton 3.8):
#   chunk fp32 ≈ 1.2e-3 (матричные произведения в Triton идут в TF32), chunk bf16 ≈ 3.5e-3,
#   fused_recurrent fp32 ≈ 1e-6..4e-6, fused_recurrent bf16 ≈ 1.7e-3 (округление выхода до bf16).
TOL = {("chunk", torch.float32): 5e-3, ("chunk", torch.bfloat16): 2e-2,
       ("fused_recurrent", torch.float32): 1e-4, ("fused_recurrent", torch.bfloat16): 1e-2}


def make_inputs(B, T, H, dk, dv, dtype, seed=42):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, device="cuda")
    q = torch.nn.functional.silu(rnd(B, T, H, dk))
    k = torch.nn.functional.silu(rnd(B, T, H, dk))
    v = torch.nn.functional.silu(rnd(B, T, H, dv))
    a, b = rnd(B, T, H), rnd(B, T, H)
    # как при инициализации слоя fla: A ~ U(0, 16), dt ~ лог-равномерно на [1e-3, 1e-1]
    A_log = torch.empty(H, device="cuda").uniform_(0, 16, generator=g).log()
    dt = torch.exp(torch.rand(H, generator=g, device="cuda") * (torch.log(torch.tensor(0.1)) - torch.log(torch.tensor(1e-3))) + torch.log(torch.tensor(1e-3)))
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    return [x.to(dtype) for x in (q, k, v, a, b)] + [A_log, dt_bias]


def run_kernel(kernel, q, k, v, a, b, A_log, dt_bias, S0=None):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    fn = chunk_gated_delta_rule if kernel == "chunk" else fused_recurrent_gated_delta_rule
    with torch.no_grad():
        o, S = fn(q=q, k=k, v=v, g=a, beta=b, initial_state=S0, output_final_state=True,
                  use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, state_v_first=True,
                  use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias)
    return o, S.transpose(-1, -2)          # state_v_first: [V, K] → запись проекта [K, V]


def rel(x, y):
    return (x.double() - y.double()).norm().item() / y.double().norm().item()


@pytest.mark.parametrize("kernel", ["chunk", "fused_recurrent"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("dk", [128, 256])
def test_kernel_matches_recurrence(kernel, dtype, dk):
    # T не кратно 64 — проверяем и неполный последний блок
    q, k, v, a, b, A_log, dt_bias = make_inputs(B=2, T=300, H=4, dk=dk, dv=dk, dtype=dtype)
    o, S = run_kernel(kernel, q, k, v, a, b, A_log, dt_bias)
    log_alpha, beta = gdn_gates(a, b, A_log, dt_bias)
    o_ref, S_ref = gdn_recurrent(q, k, v, log_alpha, beta)
    assert rel(o, o_ref) < TOL[kernel, dtype], (rel(o, o_ref), rel(S, S_ref))
    assert rel(S, S_ref) < TOL[kernel, dtype]


@pytest.mark.parametrize("kernel", ["chunk", "fused_recurrent"])
def test_initial_state_and_split(kernel):
    """Две половины с переносом состояния дают то же, что один проход (так модель работает с кэшем)."""
    q, k, v, a, b, A_log, dt_bias = make_inputs(B=1, T=256, H=4, dk=256, dv=256, dtype=torch.float32)
    o, S = run_kernel(kernel, q, k, v, a, b, A_log, dt_bias)
    h = 100
    o1, S1 = run_kernel(kernel, *(x[:, :h] for x in (q, k, v, a, b)), A_log, dt_bias)
    o2, S2 = run_kernel(kernel, *(x[:, h:] for x in (q, k, v, a, b)), A_log, dt_bias,
                        S0=S1.transpose(-1, -2).contiguous())
    tol = TOL[kernel, torch.float32]
    assert rel(torch.cat([o1, o2], 1), o) < tol
    assert rel(S2, S) < tol


@pytest.mark.slow
def test_kernel_full_length_340m_shape():
    """Форма 340M: 4 головы, d_k = d_v = 256, контекст 2048. Ошибка TF32 не должна расти с длиной."""
    q, k, v, a, b, A_log, dt_bias = make_inputs(B=1, T=2048, H=4, dk=256, dv=256, dtype=torch.float32)
    o, S = run_kernel("chunk", q, k, v, a, b, A_log, dt_bias)
    log_alpha, beta = gdn_gates(a, b, A_log, dt_bias)
    o_ref, S_ref = gdn_recurrent(q, k, v, log_alpha, beta)
    assert rel(o, o_ref) < TOL["chunk", torch.float32], rel(o, o_ref)
    assert rel(S, S_ref) < TOL["chunk", torch.float32], rel(S, S_ref)
