"""Данные MQAR и порог точности (этап 4а)."""
import torch

from exactcache.mqar import VOCAB, make_batch, seq_len, threshold


def test_batch_layout():
    """Пары, затем запросы без повторов и без ответов во входе; метка — значение спрошенного ключа."""
    gen = torch.Generator().manual_seed(42)
    for N in (4, 24, 48, 80):
        x, pos, y = make_batch(16, N, gen, device="cpu")
        L = seq_len(N)
        assert x.shape == (16, L) and L % 64 == 0
        keys, vals = x[:, 0:2 * N:2], x[:, 1:2 * N:2]
        assert ((keys >= 1) & (keys < VOCAB // 2)).all() and (vals >= VOCAB // 2).all()
        for b in range(16):
            assert len(set(keys[b].tolist())) == N                       # ключи разные
            asked = x[b, pos[b]].tolist()
            assert len(set(asked)) == len(asked)                         # каждый ключ спрошен один раз
            table = dict(zip(keys[b].tolist(), vals[b].tolist()))
            assert [table[a] for a in asked] == y[b].tolist()            # ответ — значение этого ключа
            assert not set(x[b, 2 * N:].tolist()) & set(vals[b].tolist())   # значений после пар нет
            assert (x[b, 2 * N + pos.shape[1]:] == 0).all()              # дальше — заполнитель


def test_threshold():
    acc = {8: 1.0, 16: 0.98, 24: 0.86, 32: 0.4}
    assert abs(threshold(acc) - (16 + 0.08 / 0.12 * 8)) < 1e-12
    assert threshold({8: 0.5, 16: 0.3}) == 0.0
    assert threshold({8: 1.0, 16: 0.95}) == 16.0
