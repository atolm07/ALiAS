"""Этап РК-Б (exactcache.icl_train): правила записи против явного пошагового построения и пошаговой рекурсии fp64
(контроль К3), совпадение с правилами РК-А и с `precond.write_rule`, одинаковые начальные веса у всех правил.
Перезапуск: маска записи (вопросы не пишутся и не входят в суммы, группы открывают только примеры), К3 с маской,
маска 1 = поведение первого запуска, флаг в шлюзе. Этап РК-В: настоящие ключи, точный РМНК, опорные значения без
обучения, потери перезапуска (среднее ln MSE последовательности)."""
import math

import pytest
import torch

from exactcache.icl_train import family_keys, rule_reference
from exactcache.precond import write_rule

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="нужна видеокарта")
F64 = torch.float64


FAM_OF = {"diag": "axes-100", "dlr1": "common-0.6", "groups4": "strong-4-30", "rls": "axes-100"}


@pytest.mark.parametrize("rule", ["diag", "dlr1", "groups4", "rls"])
def test_rules_explicit(rule):
    """u и шаг `icl_write` (fp64) против явного пошагового построения P_t и решения системы."""
    from exactcache.icl_train import icl_write
    k, b = family_keys(FAM_OF[rule], 2, seed=1)
    k, b = k[:, :160], b[:, :160]
    lam, mu = torch.tensor([0.07], dtype=F64), torch.tensor([3.0], dtype=F64)
    u, step = icl_write(k, b, rule, lam, mu)
    u0, step0 = rule_reference(k, b, rule, lam, mu)
    assert torch.allclose(u, u0, atol=1e-9, rtol=1e-7), (u - u0).abs().max()
    assert torch.allclose(step, step0, atol=1e-10, rtol=1e-8), (step - step0).abs().max()
    assert torch.allclose((k * u).sum(-1), torch.ones_like(b), atol=1e-9)


@pytest.mark.parametrize("lam", [0.01, 1.0])
def test_rules_match_rka(lam):
    """При β ≡ 1 направления совпадают со структурами РК-А (`icl.structure_mk`), шаг — μg/(1 + μg)."""
    from exactcache.icl import structure_mk, synth_block
    from exactcache.icl_train import icl_write
    X = synth_block("strong-4-30", 0, n=256, device="cpu")["X"][:4]
    ones = torch.ones(*X.shape[:2], 1, dtype=F64)
    mu = torch.tensor([4.0], dtype=F64)
    for rule, struct in (("diag", "diag"), ("dlr1", "dlr1"), ("groups4", "groups4"), ("rls", "exact")):
        mk = structure_mk({"X": X}, struct, [lam])[0]
        g = (mk * X).sum(-1)
        u, step = icl_write(X[:, :, None], ones, rule, torch.tensor([lam], dtype=F64), mu)
        want = (g / (1 + g)) if rule == "rls" else 4 * g / (1 + 4 * g)
        assert torch.allclose(u[:, :, 0], mk / g.unsqueeze(-1), atol=1e-9, rtol=1e-7), rule
        assert torch.allclose(step[:, :, 0], want, atol=1e-10, rtol=1e-8), rule


def test_rls_chunks_match_write_rule():
    """РМНК кусками = `precond.write_rule(..., "rls")` (разложение T×T): значения и градиенты по k, β, λ."""
    from exactcache.icl_train import rls_write
    k0, b0 = family_keys("axes-100", 2, seed=2)
    k0, b0 = k0[:, :200], b0[:, :200]
    b0[0, 5] = 1e-8                                                   # β ниже границы 10⁻⁶
    l0 = torch.tensor([0.03], dtype=F64).log()
    w = torch.randn(*k0.shape[:3], 33, generator=torch.Generator().manual_seed(3), dtype=F64)
    res = []
    for fn in (lambda k, b, lm: rls_write(k, b, lm, chunk=64), lambda k, b, lm: write_rule(k, b, "rls", lm)):
        k, b, ll = (t.clone().requires_grad_() for t in (k0, b0, l0))
        u, step = fn(k, b, ll.exp())
        ((u * w[..., :32]).sum() + (step * w[..., 32]).sum()).backward()
        res.append((u.detach(), step.detach(), k.grad, b.grad, ll.grad))
    for name, x, y in zip(("u", "шаг", "dk", "dβ", "dlogλ"), *res):
        assert torch.allclose(x, y, atol=1e-9, rtol=1e-7), (name, (x - y).abs().max())


def test_write_rule_mu():
    """`write_rule(..., mu)`: при μ = 1 — прежний шаг; при μ ≠ 1 — μβg/(1 + μβg), направление то же."""
    k, b = family_keys("common-0.6", 2, seed=4)
    lam = torch.tensor([0.2], dtype=F64)
    for rule in ("diag_s", "dlr1_s"):
        u0, s0 = write_rule(k, b, rule, lam)
        u1, s1 = write_rule(k, b, rule, lam, mu=torch.ones(1, dtype=F64))
        u2, s2 = write_rule(k, b, rule, lam, mu=torch.tensor([5.0], dtype=F64))
        assert torch.equal(u0, u1) and torch.allclose(s0, s1, atol=1e-15) and torch.equal(u0, u2)
        bg = s0 / (1 - s0)                                               # βg из прежнего шага
        assert torch.allclose(s2, 5 * bg / (1 + 5 * bg), atol=1e-12)


@cuda
def test_group_assign_kernel_matches_loop():
    """Ядро Triton для групп = цикл: номера и знаки совпадают на ключах семейств (с дублями вопрос/пример)."""
    from exactcache.icl_train import group_assign, group_assign_loop
    for fam in ("strong-4-30", "common-0.6", "axes-100"):
        k, b = family_keys(fam, 8, seed=5, device="cuda")
        for kk in (k, k.float()):
            i0, s0 = group_assign_loop(kk, b)
            i1, s1 = group_assign(kk, b)
            assert torch.equal(i0, i1) and torch.equal(s0, s1), fam


@cuda
@pytest.mark.parametrize("rule", ["diag", "dlr1", "groups4", "rls"])
def test_k3_kernel_vs_fp64_recursion(rule):
    """Контроль К3 (`icl_train.k3_errors`): fp32-путь обучения (правило `icl_write` → ядро `AsymDeltaFn`) против явного
    правила и пошаговой рекурсии состояния в fp64 на 640 токенах: выход — в пределах 5·10⁻³, градиенты по q, k, v, β,
    log λ, log μ — в пределах 10⁻² (относительная норма)."""
    from exactcache.icl_train import k3_errors
    err = k3_errors(rule, FAM_OF[rule])
    assert err.pop("выход") < 5e-3, err
    for name, rel in err.items():
        if rel != rel:                                                    # NaN: у rls нет μ
            assert rule == "rls" and name == "log μ"
            continue
        assert rel < 1e-2, (name, rel)


@cuda
def test_same_init_and_finite():
    """При одном сиде у всех правил одинаковые начальные веса (кроме λ и μ); нет коротких свёрток; прямой и обратный
    проходы конечны; выход — по одному вектору на вопрос."""
    from exactcache.icl_train import RULES, ICLNet, tokens, train_batch
    nets = {}
    for rule in RULES:
        torch.manual_seed(42)
        nets[rule] = ICLNet(rule).cuda()
    base = dict(nets["delta"].named_parameters())
    assert not any("conv" in n for n in base)
    for rule, net in nets.items():
        own = {n: p for n, p in net.named_parameters() if "log_lam" not in n and "log_mu" not in n}
        assert own.keys() == base.keys(), rule
        assert all(torch.equal(own[n], base[n]) for n in base), rule
        assert (net.mix[0].log_mu is not None) == (rule in ("diag", "dlr1", "groups4")), rule
    X, Y = train_batch("strong-4-30", 4, torch.Generator(device="cuda").manual_seed(0))
    tok = tokens(X, Y)
    assert tok.shape == (4, 640, 97)
    assert torch.equal(tok[:, 0::2, :32], X) and torch.equal(tok[:, 1::2, 32:96], Y)
    assert (tok[:, 0::2, 32:96] == 0).all() and (tok[:, 0::2, 96] == 1).all() and (tok[:, 1::2, 96] == 0).all()
    for rule, net in nets.items():
        out = net(tok)
        assert out.shape == (4, 320, 64) and torch.isfinite(out).all(), rule
        ((out - Y) ** 2).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()), rule


def _question_mask(b):
    """Маска записи для ключей `family_keys`: чётные токены — вопросы (0), нечётные — примеры (1)."""
    w = torch.ones_like(b)
    w[:, 0::2] = 0
    return w


@pytest.mark.parametrize("rule", ["delta", "diag", "dlr1", "groups4", "rls"])
def test_masked_rule_equals_examples_only(rule):
    """С маской вопросы не пишутся и в суммы не входят: на примерах u и шаг — те же, что у правила на одних примерах
    без маски (у групп — открытие только примерами); на вопросах шаг 0; совпадает с явным пошаговым эталоном."""
    from exactcache.icl_train import icl_write
    k, b = family_keys(FAM_OF.get(rule, "strong-4-30"), 2, seed=7)
    k, b = k[:, :200], b[:, :200]
    w = _question_mask(b)
    lam, mu = torch.tensor([0.07], dtype=F64), torch.tensor([3.0], dtype=F64)
    u, step = icl_write(k, b, rule, lam, mu, write=w)
    ue, se = icl_write(k[:, 1::2], b[:, 1::2], rule, lam, mu)
    assert torch.allclose(u[:, 1::2], ue, atol=1e-10, rtol=1e-8), (u[:, 1::2] - ue).abs().max()
    assert torch.allclose(step[:, 1::2], se, atol=1e-12, rtol=1e-10), (step[:, 1::2] - se).abs().max()
    assert (step[:, 0::2] == 0).all()
    u0, s0 = rule_reference(k, b, rule, lam, mu, write=w)
    assert torch.allclose(u, u0, atol=1e-9, rtol=1e-7) and torch.allclose(step, s0, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("rule", ["delta", "diag", "dlr1", "groups4", "rls"])
def test_mask_ones_is_unmasked(rule):
    """Маска 1 на всех токенах — побитно поведение первого запуска (без маски): u, шаг и градиенты."""
    from exactcache.icl_train import icl_write
    k0, b0 = family_keys("strong-4-30", 2, seed=8)
    k0, b0 = k0[:, :160], b0[:, :160]
    lam, mu = torch.tensor([0.05], dtype=F64), torch.tensor([2.0], dtype=F64)
    res = []
    for wr in (None, torch.ones_like(b0)):
        k, b = k0.clone().requires_grad_(), b0.clone().requires_grad_()
        u, step = icl_write(k, b, rule, lam, mu, write=wr)
        (u.sum() + step.sum()).backward()
        res.append((u.detach(), step.detach(), k.grad, b.grad))
    assert all(torch.equal(x, y) for x, y in zip(*res)), rule


@cuda
def test_group_assign_masked():
    """Группы с маской: ядро Triton = цикл; первые 4 примера открывают группы 0–3, вопросы групп не открывают; на примерах
    номера и знаки — как у групп на одних примерах; при маске 1 — как без маски."""
    from exactcache.icl_train import group_assign, group_assign_loop
    for fam in ("strong-4-30", "common-0.6", "axes-100"):
        k, b = family_keys(fam, 8, seed=9, device="cuda")
        w = _question_mask(b)
        i1, s1 = group_assign(k, b * w, write=w)
        i0, s0 = group_assign_loop(k, b * w, write=w)
        assert torch.equal(i0, i1) and torch.equal(s0, s1), fam
        assert (i1[:, 1:8:2, 0] == torch.arange(4, device="cuda")).all(), fam
        ie, se = group_assign_loop(k[:, 1::2], b[:, 1::2])
        assert torch.equal(i1[:, 1::2], ie) and torch.equal(s1[:, 1::2], se), fam
        i2, s2 = group_assign(k, b, write=torch.ones_like(b))
        i3, s3 = group_assign_loop(k, b)
        assert torch.equal(i2, i3) and torch.equal(s2, s3), fam


@cuda
@pytest.mark.parametrize("rule", ["delta", "diag", "dlr1", "groups4", "rls"])
def test_k3_masked(rule):
    """К3 с маской перезапуска (на вопросах β = 0): fp32-путь обучения против явного правила и рекурсии fp64 — выход в
    пределах 5·10⁻³, градиенты в пределах 10⁻²."""
    from exactcache.icl_train import k3_errors
    err = k3_errors(rule, FAM_OF.get(rule, "axes-100"), masked=True)
    assert err.pop("выход") < 5e-3, err
    for name, rel in err.items():
        if rel != rel:                                                    # NaN: у правила нет λ или μ
            assert (rule == "delta" and name in ("log λ", "log μ")) or (rule == "rls" and name == "log μ"), (name, rule)
            continue
        assert rel < 1e-2, (name, rel)


@cuda
def test_masked_net_and_flag_gate():
    """Слой с маской: на вопросах β и шаг ровно 0, выход и градиенты конечны у всех правил. Флаг в шлюзе: c = −8 на старте,
    β на вопросах ≈ σ(−8)·…, без затухания — b_proj и c; остальные начальные веса — как у дельты первого запуска."""
    from exactcache.icl_train import RULES, ICLNet, tokens, train_batch
    X, Y = train_batch("common-0.6", 4, torch.Generator(device="cuda").manual_seed(1))
    tok = tokens(X, Y)
    for rule in RULES:
        torch.manual_seed(42)
        net = ICLNet(rule, mask_questions=True).cuda()
        st = {}
        out = net(tok, st)
        assert (st[0]["beta"][:, 0::2] == 0).all() and (st[0]["step"][:, 0::2] == 0).all(), rule
        assert (st[0]["beta"][:, 1::2] > 0).all() and net.no_decay() == [], rule
        ((out - Y) ** 2).mean().backward()
        assert torch.isfinite(out).all(), rule
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()), rule
    torch.manual_seed(42)
    base = ICLNet("delta").cuda()
    torch.manual_seed(42)
    gate = ICLNet("delta", flag_gate=True).cuda()
    c = gate.mix[0].flag_c
    assert c.item() == -8.0 and {id(p) for p in gate.no_decay()} == {id(gate.mix[0].b_proj.weight),
                                                                       id(gate.mix[0].b_proj.bias), id(c)}
    pb = dict(base.named_parameters())
    assert all(torch.equal(p, pb[n]) for n, p in gate.named_parameters() if n in pb)
    st0, st1 = {}, {}
    base(tok, st0), gate(tok, st1)
    bq0, bq1 = st0[0]["beta"][:, 0::2], st1[0]["beta"][:, 0::2]
    assert torch.allclose(bq1, torch.sigmoid(torch.logit(bq0.double()) - 8).float(), rtol=1e-4)
    assert torch.equal(st0[0]["beta"][:, 1::2], st1[0]["beta"][:, 1::2]) and bq1.mean() < 1e-3


@cuda
def test_qk_from_x():
    """Починка общей составляющей: ключ и запрос — только из x (32 × 32, без сдвига). Ключ и запрос не зависят от y и
    флага: на вопросе и примере одной пары они одинаковы, замена y их не меняет. Предсказания причинны; у всех правил
    выход и градиенты конечны."""
    import torch.nn.functional as F
    from exactcache.icl_train import RULES, ICLNet, tokens, train_batch
    X, Y = train_batch("common-0.6", 4, torch.Generator(device="cuda").manual_seed(1))
    tok = tokens(X, Y)
    g = torch.Generator(device="cuda").manual_seed(2)
    Y2 = torch.randn(Y.shape, generator=g, device="cuda")
    Xf = F.normalize(torch.randn(X[:, 100:].shape, generator=g, device="cuda"), dim=-1)
    Yf = torch.randn(Y[:, 100:].shape, generator=g, device="cuda")
    for rule in RULES:
        torch.manual_seed(42)
        net = ICLNet(rule, mask_questions=True, qk_from_x=True).cuda()
        mx = net.mix[0]
        assert mx.q_proj.weight.shape == (32, 32) and mx.k_proj.weight.shape == (32, 32), rule
        assert mx.q_proj.bias is None and mx.k_proj.bias is None, rule
        got = {}
        hooks = [mx.q_proj.register_forward_hook(lambda m, i, o: got.__setitem__("q", o.detach().clone())),
                 mx.k_proj.register_forward_hook(lambda m, i, o: got.__setitem__("k", o.detach().clone()))]
        out = net(tok)
        q0, k0 = got["q"], got["k"]
        assert torch.allclose(q0[:, 0::2], q0[:, 1::2], rtol=0, atol=1e-6), rule        # вопрос и пример одной пары
        assert torch.allclose(k0[:, 0::2], k0[:, 1::2], rtol=0, atol=1e-6), rule
        net(tokens(X, Y2))
        assert torch.equal(got["q"], q0) and torch.equal(got["k"], k0), rule             # y в ключ и запрос не входит
        for h in hooks:
            h.remove()
        Xb, Yb = torch.cat([X[:, :100], Xf], 1), torch.cat([Y[:, :100], Yf], 1)
        assert torch.allclose(net(tokens(Xb, Yb))[:, :100], out[:, :100], rtol=0, atol=1e-6), rule   # причинность
        ((out - Y) ** 2).mean().backward()
        assert torch.isfinite(out).all(), rule
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()), rule


@cuda
def test_evaluate_risk_windows():
    """Риск окна — Σ‖ŷ − Aᵀx‖² / Σ‖Aᵀx‖² по 32 вопросам: нулевой выход даёт 1, точный — 0."""
    from exactcache.icl_train import evaluate

    class Fixed(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, tok, stats=None):
            n, T = tok.shape[:2]
            stats.setdefault(0, {}).update(beta=torch.full((n, T, 1), 0.5, device=tok.device),
                                           step=torch.full((n, T, 1), 0.25, device=tok.device))
            return self.out

    g = torch.Generator(device="cuda").manual_seed(0)
    X = torch.randn(8, 320, 32, generator=g, device="cuda")
    XA = torch.randn(8, 320, 64, generator=g, device="cuda")
    data = {"X": X, "XA": XA, "Y": XA}
    r0 = evaluate(Fixed(torch.zeros_like(XA)), data, batch=8)
    r1 = evaluate(Fixed(XA.clone()), data, batch=8)
    assert torch.allclose(r0["risk"], torch.ones(8, 10, dtype=F64)) and (r1["risk"] == 0).all()
    assert torch.allclose(r0["beta_q"], torch.full((10,), 0.5, dtype=F64)) and torch.allclose(r0["step_e"], torch.full((10,), 0.25, dtype=F64))
    half = XA.clone()
    half[:, 288:] *= 0.5                                                  # окно n/d = 10: ошибка 0,25 доли
    assert torch.allclose(evaluate(Fixed(half), data, batch=8)["risk"][:, 9], torch.full((8,), 0.25, dtype=F64))


# ---------------------------------------------------------------------------------------------------------------------
# Этап РК-В: настоящие ключи, d_x как параметр, опорные правила без обучения
# ---------------------------------------------------------------------------------------------------------------------

def test_online_ridge_exact():
    """Точный РМНК без обучения: рекурсия Шермана — Моррисона против прямого решения (λI + XᵀX)w = XᵀY по парам до i."""
    from exactcache.icl_train import online_ridge
    g = torch.Generator().manual_seed(3)
    X = torch.nn.functional.normalize(torch.randn(3, 40, 6, generator=g, dtype=F64) + 0.8, dim=-1)
    Y = torch.randn(3, 40, 5, generator=g, dtype=F64)
    pred = online_ridge(X, Y, lam=0.01, chunk=2, device="cpu")
    assert (pred[:, 0] == 0).all()
    for i in (1, 7, 39):
        A = X[:, :i].transpose(1, 2) @ X[:, :i] + 0.01 * torch.eye(6, dtype=F64)
        w = torch.linalg.solve(A, X[:, :i].transpose(1, 2) @ Y[:, :i])
        ref = (X[:, i].unsqueeze(1) @ w).squeeze(1)
        assert torch.allclose(pred[:, i], ref, rtol=1e-9, atol=1e-11), (i, (pred[:, i] - ref).abs().max())


@cuda
@pytest.mark.parametrize("rule", ["delta", "dlr1"])
def test_untrained_risk_matches_recursion(rule):
    """Опорное правило без обучения (`untrained_risk`, ядро fp32) против явной рекурсии в fp64: вопрос i читается из
    состояния после i − 1 примеров; у Д15 при β = 1 λ = λ'."""
    from exactcache.icl_train import WIN, untrained_risk, window_risk
    g = torch.Generator(device="cuda").manual_seed(4)
    n, P, d = 3, 2 * WIN, 16
    X = torch.nn.functional.normalize(torch.randn(n, P, d, generator=g, device="cuda", dtype=F64) + 0.5, dim=-1)
    A = torch.randn(n, d, 64, generator=g, device="cuda", dtype=F64)
    XA = X @ A
    Y = XA + 0.1 * torch.randn(XA.shape, generator=g, device="cuda", dtype=F64)
    data = {"X": X.float(), "XA": XA.float(), "Y": Y.float()}
    if rule == "delta":
        got = untrained_risk(data, "delta", beta=0.8)
        u, step = X[:, :, None], torch.full((n, P, 1), 0.8, device="cuda", dtype=F64)
    else:
        got = untrained_risk(data, "dlr1", lam=0.1, mu=4.0)
        u, step = rule_reference(X[:, :, None], torch.ones(n, P, 1, device="cuda", dtype=F64), "dlr1",
                                 torch.tensor([0.1], device="cuda", dtype=F64), torch.tensor([4.0], device="cuda", dtype=F64))
    Xf, Yf = data["X"].double(), data["Y"].double()
    S = torch.zeros(n, d, 64, device="cuda", dtype=F64)
    pred = torch.empty(n, P, 64, device="cuda", dtype=F64)
    for i in range(P):
        pred[:, i] = (Xf[:, i].unsqueeze(1) @ S).squeeze(1)
        r = Yf[:, i] - (Xf[:, i].unsqueeze(1) @ S).squeeze(1)
        S = S + (step[:, i, 0, None] * u[:, i, 0]).unsqueeze(-1) * r.unsqueeze(1)
    ref = window_risk(pred, data["XA"].double())
    assert got.shape == (n, 2)
    # ядро fla в fp32 перемножает матрицы через tl.dot с точностью TF32 по умолчанию: относительная ошибка выхода
    # ~1,5·10⁻³ (допуск К3 — 5·10⁻³), риск сдвигается на доли процента
    assert torch.allclose(got, ref, rtol=5e-3, atol=1e-6), (got, ref)


def test_load_real_keys(tmp_path):
    """Выгрузка [тексты, токены, головы, d] по файлу на слой → [тексты, слоёв × голов, n, d], голова 8·слой + голова."""
    import numpy as np
    from exactcache.icl_train import load_real_keys
    rng = np.random.default_rng(0)
    layers = [rng.standard_normal((4, 10, 2, 3)).astype(np.float16) for _ in range(2)]
    for i, k in enumerate(layers):
        np.save(tmp_path / f"L{i:02d}.k.npy", k)
    K = load_real_keys(tmp_path, [1, 3], 5)
    assert K.shape == (2, 4, 5, 3) and K.dtype == torch.float16
    for j, t in enumerate((1, 3)):
        for layer in range(2):
            for h in range(2):
                assert np.array_equal(K[j, 2 * layer + h].numpy(), layers[layer][t, :5, h])


def test_real_eval_data():
    """Последовательности (голова, текст): строки единичной длины, XA = XᵀA, Y − XA ~ σ; вперемешку — те же пары и тот же
    шум в перестановке текста; A и шум не зависят от набора текстов."""
    import numpy as np
    from exactcache.icl_train import SIGMA2, real_eval_data
    g = torch.Generator().manual_seed(5)
    K = torch.randn(3, 2, 64, 8, generator=g).half()
    texts = [1, 3, 5]
    d0 = real_eval_data(K, texts)
    d1 = real_eval_data(K, texts, shuffle=True)
    assert d0["X"].shape == (6, 64, 8) and d0["Y"].shape == (6, 64, 64)
    assert torch.allclose(d0["X"].norm(dim=-1), torch.ones(6, 64), atol=1e-6)
    assert d0["heads"].tolist() == [0, 0, 0, 1, 1, 1] and d0["texts"].tolist() == texts * 2
    noise = (d0["Y"] - d0["XA"]).double()
    assert abs(noise.var().item() - SIGMA2) < 0.2 * SIGMA2
    for i in range(6):
        p = torch.from_numpy(np.random.default_rng(42 + 1000 + texts[i % 3]).permutation(64))
        for key in ("X", "XA", "Y"):
            assert torch.equal(d1[key][i], d0[key][i][p]), (key, i)
    d2 = real_eval_data(K[1:2], [3])                                       # один текст: те же A и шум у (голова, текст)
    assert torch.equal(d2["Y"][0], d0["Y"][1]) and torch.equal(d2["Y"][1], d0["Y"][4])


@cuda
def test_iclnet_dx_real():
    """Слой РК-В: d_x = d_k = 128, вход 193 числа, ключ и запрос только из x (128 × 128), вопросы только читают.
    Предсказания причинны, выход и градиенты конечны у дельты и Д15."""
    from exactcache.icl_train import ICLNet, real_batch, tokens
    g = torch.Generator(device="cuda").manual_seed(6)
    K = torch.randn(2, 3, 96, 128, generator=g, device="cuda").half()
    X, Y = real_batch(K, 4, g)
    assert X.shape == (4, 96, 128) and Y.shape == (4, 96, 64)
    tok = tokens(X, Y)
    assert tok.shape == (4, 192, 193)
    Xf, Yf = real_batch(K, 4, g)
    for rule in ("delta", "dlr1"):
        torch.manual_seed(42)
        net = ICLNet(rule, d_k=128, d_x=128, mask_questions=True, qk_from_x=True).cuda()
        assert net.emb.weight.shape == (128, 193) and net.mix[0].k_proj.weight.shape == (128, 128), rule
        out = net(tok)
        assert out.shape == (4, 96, 64), rule
        Xb, Yb = torch.cat([X[:, :50], Xf[:, 50:]], 1), torch.cat([Y[:, :50], Yf[:, 50:]], 1)
        assert torch.allclose(net(tokens(Xb, Yb))[:, :50], out[:, :50], rtol=0, atol=1e-6), rule   # причинность
        ((out - Y) ** 2).mean().backward()
        assert torch.isfinite(out).all(), rule
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()), rule


@cuda
def test_mix_batch():
    """Смесь семейств: n последовательностей, семейство у каждой своё; при одном генераторе — воспроизводимо."""
    from exactcache.icl_train import mix_batch
    X, Y = mix_batch(64, torch.Generator(device="cuda").manual_seed(7))
    X2, _ = mix_batch(64, torch.Generator(device="cuda").manual_seed(7))
    assert X.shape == (64, 320, 32) and Y.shape == (64, 320, 64) and torch.equal(X, X2)
    assert torch.allclose(X.norm(dim=-1), torch.ones(64, 320, device="cuda"), atol=1e-5)


def test_seq_loss_values():
    """Потери обучения: mse — ровно F.mse_loss; logmse — среднее по последовательностям от ln MSE_s (MSE_s — средний квадрат
    ошибки последовательности по всем вопросам и выходам); градиент logmse по предсказанию — 2(ŷ − y) / (n · P · d_v · MSE_s)."""
    from exactcache.icl_train import seq_loss
    g = torch.Generator().manual_seed(8)
    pred = torch.randn(3, 5, 4, generator=g, dtype=torch.float64)
    Y = torch.randn(3, 5, 4, generator=g, dtype=torch.float64) * torch.tensor([0.1, 1.0, 10.0], dtype=torch.float64)[:, None, None]
    assert torch.equal(seq_loss(pred, Y), torch.nn.functional.mse_loss(pred, Y))
    assert torch.equal(seq_loss(pred, Y, "mse"), torch.nn.functional.mse_loss(pred, Y))
    mse_s = [sum((pred[s, i, j] - Y[s, i, j]).item() ** 2 for i in range(5) for j in range(4)) / 20 for s in range(3)]
    expect = sum(math.log(m) for m in mse_s) / 3
    p = pred.clone().requires_grad_(True)
    val = seq_loss(p, Y, "logmse")
    assert abs(val.item() - expect) < 1e-12
    val.backward()
    grad = 2 * (pred - Y) / (3 * 20 * torch.tensor(mse_s, dtype=torch.float64)[:, None, None])
    assert torch.allclose(p.grad, grad, rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        seq_loss(pred, Y, "l1")


@cuda
def test_logmse_grads_finite():
    """Слой РК-В с потерями logmse: потеря и градиенты всех параметров конечны у дельты и Д15."""
    from exactcache.icl_train import ICLNet, real_batch, seq_loss, tokens
    g = torch.Generator(device="cuda").manual_seed(9)
    K = torch.randn(2, 3, 96, 128, generator=g, device="cuda").half()
    X, Y = real_batch(K, 4, g)
    for rule in ("delta", "dlr1"):
        torch.manual_seed(42)
        net = ICLNet(rule, d_k=128, d_x=128, mask_questions=True, qk_from_x=True).cuda()
        val = seq_loss(net(tokens(X, Y)), Y, "logmse")
        val.backward()
        assert torch.isfinite(val), rule
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()), rule


@cuda
def test_train_default_loss_unchanged():
    """train без параметра loss — средний квадрат ошибки, как до перезапуска РК-В: веса после нескольких шагов те же, что
    при loss = "mse"; при loss = "logmse" — другие."""
    from exactcache.icl_train import ICLNet, real_batch, train
    K = torch.randn(2, 3, 64, 128, generator=torch.Generator().manual_seed(10)).half().cuda()
    fam = lambda n, gen, device: real_batch(K, n, gen, device)
    nets = {}
    for key, kw in (("default", {}), ("mse", {"loss": "mse"}), ("logmse", {"loss": "logmse"})):
        torch.manual_seed(42)
        nets[key] = ICLNet("delta", d_k=128, d_x=128, mask_questions=True, qk_from_x=True).cuda()
        train(nets[key], fam, steps=5, lr=1e-3, seed=0, batch=4, log=lambda s: None, **kw)
    pd, pm, pl = (list(nets[k].parameters()) for k in ("default", "mse", "logmse"))
    assert all(torch.equal(a, b) for a, b in zip(pd, pm))
    assert not all(torch.equal(a, b) for a, b in zip(pd, pl))
