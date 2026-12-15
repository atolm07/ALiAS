"""Этапы ЯМ и ЯМ2: забывание в оценке нагрузки, множитель шага, малая языковая модель, разметка слов-повторов."""
import numpy as np
import pytest
import torch

from exactcache.gdn import l2norm
from exactcache.precond import decayed_sum, reference, write_rule

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="нужна видеокарта")
F64 = torch.float64
TINY = dict(vocab=512, d_model=64, n_layers=2, n_heads=2, d_k=16, d_v=32)


@pytest.mark.parametrize("T", [1, 7, 64, 200])
@pytest.mark.parametrize("gam", [[1.0, 0.9], [0.5, 1e-3]])
def test_decayed_sum_matches_recursion(T, gam):
    """a_t = γ(a_{t−1} + x_{t−1}), a_0 = 0 — против цикла; при γ = 1 это cumsum(x) − x."""
    g = torch.Generator().manual_seed(T)
    x = torch.rand(2, T, 2, 5, generator=g, dtype=F64)
    gm = torch.tensor(gam, dtype=F64)
    a, want = torch.zeros(2, 2, 5, dtype=F64), []
    for t in range(T):
        want.append(a.clone())
        a = gm.view(1, 2, 1) * (a + x[:, t])
    assert torch.allclose(decayed_sum(x, gm, chunk=16), torch.stack(want, 1), atol=1e-12)
    assert torch.allclose(decayed_sum(x[..., 0], gm, chunk=16), torch.stack(want, 1)[..., 0], atol=1e-12)
    one = torch.ones(2, dtype=F64)
    assert torch.allclose(decayed_sum(x, one), x.cumsum(1) - x, atol=1e-12)


@pytest.mark.parametrize("rule", ["diag_s", "dlr1_s"])
def test_write_rule_decay_gradients(rule):
    """Градиенты ключа записи и шага по γ, λ и β — против конечных разностей (fp64)."""
    g = torch.Generator().manual_seed(5)
    k = l2norm(torch.randn(1, 40, 2, 4, generator=g, dtype=F64) + 0.3)
    w = torch.randn(1, 40, 2, 4, generator=g, dtype=F64)

    def f(logit, log_lam, b):
        u, step = write_rule(k, torch.sigmoid(b), rule, log_lam.exp(), decay=torch.sigmoid(logit))
        return (u * w).sum() + step.sum()

    args = (torch.tensor([2.0, -0.5], dtype=F64, requires_grad=True), torch.tensor([-1.0, 0.3], dtype=F64, requires_grad=True),
            torch.randn(1, 40, 2, generator=g, dtype=F64).requires_grad_())
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-6, rtol=1e-4)


def _keys(seed=7, B=2, T=60, H=2, d=6):
    g = torch.Generator().manual_seed(seed)
    k = l2norm(torch.randn(B, T, H, d, generator=g, dtype=F64) + 0.3)
    beta = torch.rand(B, T, H, generator=g, dtype=F64) * 0.9 + 0.05
    return g, k, beta


@pytest.mark.parametrize("rule", ["diag_s", "dlr1_s"])
def test_write_rule_mu_with_decay(rule):
    """Этап ЯМ2: множитель шага вместе с забыванием. Направление от μ не зависит; шаг — μβg/(1 + μβg), где g — нагрузка
    по затухающим суммам (βg восстанавливается из шага при μ = 1 и сверяется с явной рекурсией). Градиент по μ — против
    конечных разностей."""
    g, k, beta = _keys()
    lam, gam, mu = torch.tensor([0.3, 1.5], dtype=F64), torch.tensor([0.97, 0.6], dtype=F64), torch.tensor([5.0, 0.4], dtype=F64)
    u0, s0 = write_rule(k, beta, rule, lam, decay=gam)
    u1, s1 = write_rule(k, beta, rule, lam, decay=gam, mu=torch.ones(2, dtype=F64))
    u2, s2 = write_rule(k, beta, rule, lam, decay=gam, mu=mu)
    assert torch.equal(u0, u1) and torch.allclose(s0, s1, atol=1e-15)
    assert torch.equal(u0, u2)
    bg = s0 / (1 - s0)
    assert torch.allclose(s2, mu * bg / (1 + mu * bg), atol=1e-12)
    if rule == "diag_s":                                     # нагрузка — по явной рекурсии P_t = γ(P_{t−1} + β k²)
        B, T, H, d = k.shape
        acc, want = torch.zeros(B, H, d, dtype=F64), []
        for t in range(T):
            gt = (k[:, t] ** 2 / (lam.view(1, H, 1) + acc)).sum(-1)
            x = mu * beta[:, t] * gt
            want.append(x / (1 + x))
            acc = gam.view(1, H, 1) * (acc + beta[:, t].unsqueeze(-1) * k[:, t] ** 2)
        assert torch.allclose(s2, torch.stack(want, 1), atol=1e-12)
    w = torch.randn(k.shape, generator=g, dtype=F64)

    def f(log_mu, logit):
        u, step = write_rule(k[:1, :30], beta[:1, :30], rule, lam, decay=torch.sigmoid(logit), mu=log_mu.exp())
        return (u * w[:1, :30]).sum() + step.sum()

    args = (torch.tensor([1.2, -0.7], dtype=F64, requires_grad=True), torch.tensor([2.0, -0.5], dtype=F64, requires_grad=True))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-6, rtol=1e-4)


def test_write_rule_direction_only():
    """Этап ЯМ2: правило `diag` — направление диагонали и шаг β. Ключ записи тот же, что у diag_s (с забыванием и без),
    kᵀu = 1; при γ → 0 прошлое не учитывается и u = k, то есть правило совпадает с дельтой."""
    _, k, beta = _keys(seed=11)
    lam = torch.tensor([0.3, 1.5], dtype=F64)
    for gam in (None, torch.tensor([0.97, 0.6], dtype=F64)):
        u, step = write_rule(k, beta, "diag", lam, decay=gam)
        us, _ = write_rule(k, beta, "diag_s", lam, decay=gam)
        assert torch.equal(u, us) and torch.equal(step, beta)
        assert torch.allclose((k * u).sum(-1), torch.ones_like(beta), atol=1e-12)
        assert (u.norm(dim=-1) >= 1 - 1e-12).all()              # ‖u‖ ≥ 1 при kᵀu = 1 и ‖k‖ = 1
    u, step = write_rule(k, beta, "diag", lam, decay=torch.tensor([1e-13, 1e-13], dtype=F64))
    assert torch.allclose(u, k, atol=1e-10) and torch.equal(step, beta)


@cuda
@pytest.mark.parametrize("rule,mu", [("diag_s", None), ("dlr1_s", None), ("diag_s", [5.0, 1.0, 20.0, 0.3]),
                                     ("dlr1_s", [5.0, 1.0, 20.0, 0.3]), ("diag", None)])
def test_decay_kernel_matches_recurrence(rule, mu):
    """Правило с забыванием: блочное ядро fp32 = пошаговая рекурсия fp64 (размеры слоя этапа ЯМ). Этап ЯМ2: то же с
    множителем шага и для правила «только направление»."""
    from exactcache.precond import AsymDeltaFn
    B, T, H, d, dv = 2, 256, 4, 32, 64
    g = torch.Generator().manual_seed(9)
    k = l2norm(torch.randn(B, T, H, d, generator=g, dtype=F64) + 0.3)
    q = l2norm(torch.randn(B, T, H, d, generator=g, dtype=F64))
    v = torch.randn(B, T, H, dv, generator=g, dtype=F64)
    beta = torch.rand(B, T, H, generator=g, dtype=F64) * 0.9 + 0.05
    lam = torch.tensor([0.3, 1.0, 0.1, 2.0], dtype=F64)
    gam = torch.tensor([0.999, 0.99, 0.9, 0.5], dtype=F64)
    mu = None if mu is None else torch.tensor(mu, dtype=F64)
    u, step = write_rule(k, beta, rule, lam, decay=gam, mu=mu)
    ref = reference(q, k, u, v, step, 1.0)
    dev = lambda x: x.float().cuda()
    u32, step32 = write_rule(dev(k), dev(beta), rule, dev(lam), decay=dev(gam), mu=None if mu is None else dev(mu))
    got = AsymDeltaFn.apply(dev(q), dev(k), u32, dev(v), step32, 1.0).double().cpu()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 5e-3, rel


@cuda
def test_small_lm_same_init_and_forget_limit():
    """Общие веса при одном сиде одинаковы у всех правил; при γ → 1 правило с забыванием совпадает с правилом без него."""
    from exactcache.lm import RULES, SmallLM
    nets = {}
    for rule in RULES:
        torch.manual_seed(42)
        nets[rule] = SmallLM(rule, **TINY).cuda()
    own = ("log_lam", "decay_logit", "log_mu")
    base = dict(nets["delta"].named_parameters())
    for rule in RULES[1:]:
        for n, p in nets[rule].named_parameters():
            if not n.endswith(own):
                assert torch.equal(p, base[n]), (rule, n)
    x = torch.randint(0, TINY["vocab"], (2, 256), generator=torch.Generator().manual_seed(1)).cuda()
    for plain, forget in (("diag_s", "diag_sf"), ("dlr1_s", "dlr1_sf")):
        for m in nets[forget].mix:
            m.decay_logit.data.fill_(30.0)                   # γ = 1 с точностью fp32
        with torch.no_grad():
            a, b = nets[plain].body(x), nets[forget].body(x)
        assert ((a - b).norm() / a.norm()).item() < 1e-4, forget


@cuda
def test_small_lm_stage2_rules():
    """Этап ЯМ2. При μ₀ = 1 правило с обучаемым множителем на старте совпадает с diag_sf; при другом μ₀ общие веса те же, а
    выход другой; градиент до `log_mu` доходит. Правило «только направление» при γ → 0 совпадает с дельтой."""
    from exactcache.lm import SmallLM, loss_backward

    def net(rule, **kw):
        torch.manual_seed(42)
        return SmallLM(rule, **TINY, **kw).cuda()

    x = torch.randint(0, TINY["vocab"], (2, 256), generator=torch.Generator().manual_seed(1)).cuda()
    sf, sfm, sfm5, dl, df = net("diag_sf"), net("diag_sfm"), net("diag_sfm", mu0=5.0), net("delta"), net("diag_f")
    assert [m.log_mu.exp().tolist() for m in sfm5.mix] == [pytest.approx([5.0, 5.0])] * 2
    assert sfm.rule_params()["mu"] == [pytest.approx([1.0, 1.0])] * 2 and sf.rule_params()["mu"] == []
    for (n, p), (n5, p5) in zip(sfm.named_parameters(), sfm5.named_parameters()):
        assert n == n5 and (torch.equal(p, p5) or n.endswith("log_mu")), n
    with torch.no_grad():
        a, b, c = sf.body(x), sfm.body(x), sfm5.body(x)
    assert torch.equal(a, b)
    assert ((a - c).norm() / a.norm()).item() > 1e-3
    with torch.no_grad():                                    # то же для «диагональ + ранг 1»
        assert torch.equal(net("dlr1_sf").body(x), net("dlr1_sfm").body(x))
    loss_backward(sfm5, x)
    assert all(m.log_mu.grad is not None and m.log_mu.grad.abs().sum() > 0 for m in sfm5.mix)
    for m in df.mix:
        m.decay_logit.data.fill_(-30.0)                      # γ ≈ 10⁻¹³: прошлое в оценке нагрузки не учитывается
    with torch.no_grad():
        a, b = dl.body(x), df.body(x)
    assert ((a - b).norm() / a.norm()).item() < 1e-4


def test_next_lr():
    """Выбор скорости обучения: сначала вся сетка, затем расширение за край вдвое в пределах [lo, hi]."""
    from exactcache.lm import next_lr
    grid, lo, hi = (2e-3, 4e-3, 8e-3), 1e-3, 1.6e-2
    assert next_lr({}, grid, lo, hi) == ([2e-3, 4e-3, 8e-3], None, False)
    assert next_lr({2e-3: 4.5, 4e-3: 4.4}, grid, lo, hi) == ([8e-3], None, False)
    assert next_lr({2e-3: 4.5, 4e-3: 4.4, 8e-3: 4.45}, grid, lo, hi) == ([], 4e-3, False)
    assert next_lr({2e-3: 4.5, 4e-3: 4.4, 8e-3: 4.3}, grid, lo, hi) == ([1.6e-2], None, False)
    assert next_lr({2e-3: 4.5, 4e-3: 4.4, 8e-3: 4.3, 1.6e-2: 4.35}, grid, lo, hi) == ([], 8e-3, False)
    assert next_lr({2e-3: 4.5, 4e-3: 4.4, 8e-3: 4.3, 1.6e-2: 4.2}, grid, lo, hi) == ([], 1.6e-2, True)   # дальше не идём
    assert next_lr({2e-3: 4.3, 4e-3: 4.4, 8e-3: 4.5}, grid, lo, hi) == ([1e-3], None, False)
    assert next_lr({1e-3: 4.2, 2e-3: 4.3, 4e-3: 4.4, 8e-3: 4.5}, grid, lo, hi) == ([], 1e-3, True)
    assert next_lr({1e-3: 4.6, 2e-3: 4.3, 4e-3: 4.4, 8e-3: 4.5}, grid, lo, hi) == ([], 2e-3, False)
    nan = float("nan")                                       # разошедшийся прогон лучшим не бывает
    assert next_lr({2e-3: 4.5, 4e-3: 4.4, 8e-3: nan}, grid, lo, hi) == ([], 4e-3, False)
    assert next_lr({2e-3: nan, 4e-3: nan, 8e-3: float("inf")}, grid, lo, hi) == ([], None, False)


def test_book_sums_and_rel_diff():
    """Суммы по книгам и относительная разность с ДИ по книгам — против прямого счёта; сложение сумм прогонов равно
    сравнению потерь, усреднённых по сидам."""
    from exactcache.lm import book_sums, rel_diff_books
    rng = np.random.default_rng(3)
    n, T, nb = 40, 30, 7
    book = np.sort(rng.integers(0, nb, n)).astype(np.int32)
    book[-1] = nb - 1
    la = [rng.random((n, T)).astype(np.float32) + 1 for _ in range(3)]
    lb = [rng.random((n, T)).astype(np.float32) + 1.2 for _ in range(3)]
    mask = rng.random((n, T)) < 0.3
    sa, sb = book_sums(la[0], mask, book), book_sums(lb[0], mask, book)
    for b in range(nb):
        assert sa[b] == pytest.approx(float(la[0][book == b][mask[book == b]].astype(np.float64).sum()), rel=1e-12)
    d, lo, hi = rel_diff_books(sa, sb)
    assert d == pytest.approx(la[0][mask].astype(np.float64).sum() / lb[0][mask].astype(np.float64).sum() - 1, rel=1e-12)
    pick = np.random.default_rng(42).integers(0, nb, (1000, nb))
    boot = np.array([sa[p].sum() / sb[p].sum() - 1 for p in pick])
    assert (lo, hi) == pytest.approx((np.percentile(boot, 2.5), np.percentile(boot, 97.5)), rel=1e-12)
    assert lo <= d <= hi
    d2, lo2, hi2 = rel_diff_books(sa, sb, level=0.975)       # уровень с поправкой на двух кандидатов: интервал шире
    assert d2 == d and (lo2, hi2) == pytest.approx((np.percentile(boot, 1.25), np.percentile(boot, 98.75)), rel=1e-12)
    assert lo2 <= lo and hi2 >= hi
    pa, pb = sum(book_sums(x, mask, book) for x in la), sum(book_sums(x, mask, book) for x in lb)
    mean_a, mean_b = np.mean(la, 0, dtype=np.float64), np.mean(lb, 0, dtype=np.float64)
    assert rel_diff_books(pa, pb)[0] == pytest.approx(mean_a[mask].sum() / mean_b[mask].sum() - 1, rel=1e-9)


def test_criterion_ym2():
    """Критерий этапа ЯМ2: оба условия, пороги включительно, проверка каждого сида."""
    from exactcache.lm import criterion_ym2
    need = dict(need_m1=-0.02, need_m2=0.002, need_m2_seed=0.005)
    seeds = lambda *d: {42 + i: (x, x - 0.01, x + 0.01) for i, x in enumerate(d)}
    m1 = dict(pooled=(-0.025, -0.04, -0.01), seeds=seeds(-0.03, -0.02, -0.001))
    m2 = dict(pooled=(0.002, 0.001, 0.003), seeds=seeds(0.005, 0.0, -0.001))
    assert criterion_ym2(m1, m2, **need) == dict(cond1=True, cond2=True, done=True)
    assert criterion_ym2(dict(m1, pooled=(-0.019, -0.04, -0.01)), m2, **need)["cond1"] is False       # меньше 2%
    assert criterion_ym2(dict(m1, pooled=(-0.025, -0.05, 0.0)), m2, **need)["cond1"] is False         # ДИ не ниже нуля
    assert criterion_ym2(dict(m1, seeds=seeds(-0.03, -0.05, 0.0)), m2, **need)["cond1"] is False      # сид без выигрыша
    assert criterion_ym2(m1, dict(m2, pooled=(0.0021, 0.001, 0.003)), **need) == dict(cond1=True, cond2=False, done=False)
    assert criterion_ym2(m1, dict(m2, seeds=seeds(0.0051, 0.0, 0.0)), **need)["cond2"] is False       # сид с платой > 0,5%


@cuda
def test_chunked_loss_matches_full():
    """Потери и градиенты при счёте головы кусками = обычный проход с полными логитами; потери по токенам — те же."""
    from exactcache.lm import SmallLM, loss_backward, token_losses
    torch.manual_seed(0)
    model = SmallLM("dlr1_sf", **TINY).cuda()
    x = torch.randint(0, TINY["vocab"], (3, 128), generator=torch.Generator().manual_seed(2)).cuda()
    loss = loss_backward(model, x, chunk=100)
    got = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)[:, :-1]
    full = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten())
    full.backward()
    assert abs(loss - full.item()) < 2e-3 * full.item()
    for n, p in model.named_parameters():
        rel = ((got[n] - p.grad).norm() / p.grad.norm().clamp(min=1e-12)).item()
        assert rel < 5e-2, (n, rel)
    per_token = token_losses(model, x.cpu().numpy().astype(np.uint16), batch=2, chunk=100)
    assert per_token.shape == (3, 127)
    assert abs(per_token.mean() - full.item()) < 2e-3 * full.item()


def test_repeat_mask_and_counts():
    """Слово-повтор: пара (x_{i}, x_{i+1}) уже была в окне; счётчик пар обучения — против прямого перебора."""
    from exactcache.lm import bigram_keys, count_bigrams, lookup_counts, repeat_mask
    rng = np.random.default_rng(0)
    V = 7
    wins = rng.integers(0, V, (5, 60)).astype(np.uint16)
    got = repeat_mask(wins, V)
    for r in range(5):
        seen = set()
        for i in range(59):
            pair = (int(wins[r, i]), int(wins[r, i + 1]))
            assert got[r, i] == (pair in seen)
            seen.add(pair)
    stream = rng.integers(0, V, 500).astype(np.uint16)
    stream[stream == 3] = 4                                  # пар с токеном 3 в обучении нет
    keys, counts = count_bigrams(stream, V)
    cnt = lookup_counts(keys, counts, bigram_keys(wins, V))
    for r in range(5):
        for i in range(59):
            a, b = int(wins[r, i]), int(wins[r, i + 1])
            assert cnt[r, i] == int(((stream[:-1] == a) & (stream[1:] == b)).sum())
