"""Замеры: что в слое считать на видеокарте, что на процессоре.

Одна единица работы — блок из C = 64 токенов одного слоя: B последовательностей (голова × пример батча),
d_k = d_v = 256, кэш m = 32. B = 16 — слой модели 340M (4 головы) при батче 4; B = 768 — большой батч, как в движке.
Ключи модельные, с резко убывающим спектром (как у настоящих голов), сид 42.
    delta_chunk   — блочное ядро DeltaNet: (B⁻¹ + A)U = V − KS₀, выход и новое состояние;
    rls_chunk     — точный РМНК блока по обратному корню T, T Tᵀ = P⁻¹ (Д2, Д11): произведения матриц и
                    операции C×C, fp32;
    rls_chunk_qr  — то же в корневой форме с QR (Д9);
    cg10, cg30    — решение системы для каждого токена блока сопряжёнными градиентами (как в MesaNet);
    chol32/64     — разложение Холецкого B матриц 256×256;
    routing       — жадная маршрутизация блока в пространстве Грама (Д8): C последовательных раундов;
    block_route   — маршрут раз в блок: цены m + C кандидатов по одному состоянию и выбор m наибольших;
    roundtrip     — пересылка трёх матриц Грама на процессор и маски обратно;
    tiny_step     — десять мелких операций над тензором [B, 96, 96]: цена «шага» без вычислений.
Перед замером ядра сверяются с пошаговой рекурсией в fp64. В конце — точность rls_chunk в fp32 на окне из
2048 токенов (32 блока подряд) против fp64: на ключах и значениях голов GDN 340M, если дамп на месте.
Запуск: PYTHONPATH=src .venv/bin/python scripts/bench_split.py [--device cuda] → results/explore/bench_split.csv
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
D, C, M = 256, 64, 32


def make(B, dev, dtype, d=D, c=C, n0=512):
    g = torch.Generator().manual_seed(42)
    spec = torch.exp(-torch.arange(d) / 32.0)
    unit = lambda *s: torch.nn.functional.normalize(torch.randn(*s, d, generator=g) * spec, dim=-1)
    K0, K, Q = unit(B, n0), unit(B, c), unit(B, c)
    V, S0 = torch.randn(B, c, d, generator=g), torch.randn(B, d, d, generator=g) * 0.1
    beta = torch.rand(B, c, generator=g) * 0.6 + 0.2
    P0 = K0.double().mT @ K0.double() + 1e-3 * torch.eye(d, dtype=torch.float64)
    R0 = torch.linalg.cholesky(P0).mT                                       # верхнетреугольная, R0ᵀR0 = P0
    return [x.to(dev, dtype) for x in (K, V, Q, S0, beta, P0, R0, torch.linalg.inv(R0))]


def delta_chunk(K, V, Q, S0, beta):
    T = torch.tril(K @ K.mT, -1) + torch.diag_embed(1 / beta)
    U = torch.linalg.solve_triangular(T, V - K @ S0, upper=False)
    return Q @ S0 + torch.tril(Q @ K.mT) @ U, S0 + K.mT @ U


def rls_chunk(K, V, Q, S0, T0):
    eye = torch.eye(K.shape[1], device=K.device, dtype=K.dtype)
    X = K @ T0
    L = torch.linalg.cholesky(eye + X @ X.mT)
    E = torch.linalg.solve_triangular(L, V - K @ S0, upper=False)
    W = T0 @ torch.linalg.solve_triangular(L, X, upper=False).mT            # P0⁻¹ Kᵀ L⁻ᵀ
    T1 = T0 - W @ torch.linalg.solve_triangular(L + eye, X, upper=False)    # T1 T1ᵀ = (P0 + KᵀK)⁻¹
    return Q @ S0 + torch.tril(Q @ W) @ E, S0 + W @ E, T1


def rls_chunk_qr(K, V, Q, S0, R0):
    X = torch.linalg.solve_triangular(R0, K, upper=True, left=False)        # K R0⁻¹
    L = torch.linalg.cholesky(torch.eye(K.shape[1], device=K.device, dtype=K.dtype) + X @ X.mT)
    E = torch.linalg.solve_triangular(L, V - K @ S0, upper=False)
    W = torch.linalg.solve_triangular(R0, torch.linalg.solve_triangular(L, X, upper=False).mT, upper=True)
    R1 = torch.linalg.qr(torch.cat([R0, K], 1), mode="r").R
    return Q @ S0 + torch.tril(Q @ W) @ E, S0 + W @ E, R1


def cg_chunk(K, Q, P0, steps):
    mv = lambda X: X @ P0 + torch.tril(X @ K.mT) @ K                        # (P0 + K[:t]ᵀK[:t]) x_t для всех t
    x, r = torch.zeros_like(Q), Q.clone()
    p, rs = r.clone(), (r * r).sum(-1, keepdim=True)
    for _ in range(steps):
        Ap = mv(p)
        a = rs / (p * Ap).sum(-1, keepdim=True)
        x, r = x + a * p, r - a * Ap
        rs2 = (r * r).sum(-1, keepdim=True)
        p, rs = r + (rs2 / rs) * p, rs2
    return x


def gram_routing(G, Nr, beta, rounds):
    """И2 с дельтой: раунд — вытеснить и записать кандидата с наименьшей (N_r)_ii. Возвращает маску оставшихся."""
    B, N, _ = G.shape
    b = torch.arange(B, device=G.device)
    alive = torch.ones(B, N, dtype=torch.bool, device=G.device)
    for _ in range(rounds):
        j = Nr.diagonal(dim1=1, dim2=2).masked_fill(~alive, float("inf")).argmin(-1)
        c, nj = beta[b, j].unsqueeze(-1) * G[b, :, j], Nr[b, :, j]
        Nr = (Nr - c.unsqueeze(2) * nj.unsqueeze(1) - nj.unsqueeze(2) * c.unsqueeze(1)
              + nj[b, j].view(-1, 1, 1) * c.unsqueeze(2) * c.unsqueeze(1))
        alive[b, j] = False
    return alive


def selftest():
    """Ядра против пошаговых рекурсий в fp64 на малом размере."""
    f64 = torch.float64
    K, V, Q, S0, beta, P0, R0, T0 = make(2, "cpu", f64, d=24, c=10, n0=60)
    S, Pinv, Sd, Zr, Zd = S0.clone(), torch.linalg.inv(P0), S0.clone(), [], []
    for t in range(K.shape[1]):
        k, v = K[:, t], V[:, t]
        u = (Pinv @ k.unsqueeze(-1)).squeeze(-1)
        g = (u * k).sum(-1, keepdim=True)
        S = S + (u / (1 + g)).unsqueeze(2) * (v - (k.unsqueeze(1) @ S).squeeze(1)).unsqueeze(1)
        Pinv = Pinv - (u / (1 + g)).unsqueeze(2) * u.unsqueeze(1)
        Zr.append((Q[:, t].unsqueeze(1) @ S).squeeze(1))
        Sd = Sd + (beta[:, t:t + 1] * k).unsqueeze(2) * (v - (k.unsqueeze(1) @ Sd).squeeze(1)).unsqueeze(1)
        Zd.append((Q[:, t].unsqueeze(1) @ Sd).squeeze(1))
    Z, S1, R1 = rls_chunk_qr(K, V, Q, S0, R0)
    assert torch.allclose(Z, torch.stack(Zr, 1)) and torch.allclose(S1, S)
    assert torch.allclose(R1.mT @ R1, P0 + K.mT @ K)
    Z, S1, T1 = rls_chunk(K, V, Q, S0, T0)
    assert torch.allclose(Z, torch.stack(Zr, 1)) and torch.allclose(S1, S) and torch.allclose(T1 @ T1.mT, Pinv)
    Z, S1 = delta_chunk(K, V, Q, S0, beta)
    assert torch.allclose(Z, torch.stack(Zd, 1)) and torch.allclose(S1, Sd)
    x = cg_chunk(K, Q, P0, 60)
    for t in (0, 9):
        Pt = P0 + K[:, :t + 1].mT @ K[:, :t + 1]
        assert torch.allclose((Pt @ x[:, t].unsqueeze(-1)).squeeze(-1), Q[:, t], atol=1e-6)
    # маршрутизация по матрицам Грама против явной рекурсии по состоянию
    Kc, Vc, bc, Sx = K, V, beta, S0.clone()
    R = Vc - Kc @ Sx
    alive = gram_routing(Kc @ Kc.mT, R @ R.mT, bc, 6)
    left = torch.ones(2, Kc.shape[1], dtype=torch.bool)
    for _ in range(6):
        R = Vc - Kc @ Sx
        j = (R * R).sum(-1).masked_fill(~left, float("inf")).argmin(-1)
        for i in range(2):
            Sx[i] += bc[i, j[i]] * torch.outer(Kc[i, j[i]], R[i, j[i]])
            left[i, j[i]] = False
    assert (alive == left).all()


def accuracy(dev, lam=1e-3):
    """rls_chunk в fp32 на 32 блоках подряд против fp64: относительная ошибка выхода, состояния и P⁻¹."""
    d = ROOT / "data" / "dumps" / "gdn-340m"
    if (d / "meta.json").exists():
        layers = json.loads((d / "meta.json").read_text())["layers"]
        get = lambda name: torch.from_numpy(np.concatenate([np.moveaxis(
            np.load(d / f"L{l:02d}.{name}.npy", mmap_mode="r")[:2], 2, 1).reshape(-1, 2048, D)
            for l in (layers[0], layers[-1])]).astype(np.float64))
        K, V, src = get("k"), get("v"), "головы GDN 340M (слои %d и %d, 2 текста)" % (layers[0], layers[-1])
    else:
        g = torch.Generator().manual_seed(42)
        K = torch.nn.functional.normalize(torch.randn(16, 2048, D, generator=g, dtype=torch.float64)
                                          * torch.exp(-torch.arange(D) / 32.0), dim=-1)
        V, src = torch.randn(16, 2048, D, generator=g, dtype=torch.float64), "модельные ключи"

    def run(dtype):
        k, v = K.to(dev, dtype), V.to(dev, dtype)
        S = torch.zeros(k.shape[0], D, D, device=dev, dtype=dtype)
        T = torch.eye(D, device=dev, dtype=dtype).repeat(k.shape[0], 1, 1) / lam ** 0.5
        Z = []
        for c in range(0, k.shape[1], C):
            z, S, T = rls_chunk(k[:, c:c + C], v[:, c:c + C], k[:, c:c + C], S, T)
            Z.append(z)
        return torch.cat(Z, 1).double(), S.double(), (T @ T.mT).double()

    ref, out = run(torch.float64), run(torch.float32)
    err = [float((a - b).norm() / b.norm()) for a, b in zip(out, ref)]
    print(f"точность fp32, {src}, {K.shape[0]} последовательностей: выход {err[0]:.1e}, состояние {err[1]:.1e}, "
          f"P⁻¹ {err[2]:.1e}", flush=True)


def timeit(fn, sync, budget=2.0):
    fn()
    sync()
    reps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < budget or reps < 3:
        fn()
        reps += 1
    sync()
    return (time.perf_counter() - t0) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batches", type=int, nargs="+", default=[16, 768])
    args = ap.parse_args()
    selftest()
    gpu = args.device == "cuda"
    rows = []
    for B in args.batches:
        for dev in (["cuda", "cpu"] if gpu else ["cpu"]):
            sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
            K, V, Q, S0, beta, P0, R0, T0 = make(B, dev, torch.float32)
            N = M + C
            g = torch.Generator().manual_seed(42)
            Kc = torch.nn.functional.normalize(torch.randn(B, N, D, generator=g), dim=-1).to(dev)
            Rc = torch.randn(B, N, D, generator=g).to(dev)
            Gk, Nr, bn = Kc @ Kc.mT, Rc @ Rc.mT, (torch.rand(B, N, generator=g) * 0.6 + 0.2).to(dev)
            tiny = torch.randn(B, N, N, device=dev)

            def tiny_step():
                x = tiny
                for _ in range(10):
                    x = x * 0.5 + 1.0
                return x
            tasks = dict(delta_chunk=lambda: delta_chunk(K, V, Q, S0, beta), rls_chunk=lambda: rls_chunk(K, V, Q, S0, T0),
                         rls_chunk_qr=lambda: rls_chunk_qr(K, V, Q, S0, R0),
                         cg10=lambda: cg_chunk(K, Q, P0, 10), cg30=lambda: cg_chunk(K, Q, P0, 30),
                         chol32=lambda: torch.linalg.cholesky(P0), chol64=lambda: torch.linalg.cholesky(P0.double()),
                         routing=lambda: gram_routing(Gk, Nr, bn, C),
                         block_route=lambda: ((Rc - Kc @ S0) ** 2).sum(-1).topk(M, -1).indices, tiny_step=tiny_step)
            if dev == "cuda":
                tasks["roundtrip"] = lambda: (Gk.cpu(), Nr.cpu(), bn.cpu(), torch.ones(B, N, dtype=torch.bool).cuda())
            for name, fn in tasks.items():
                rows.append(dict(B=B, device=dev, task=name, ms=timeit(fn, sync)))
                print(f"B={B:4d} {dev:5s} {name:12s} {rows[-1]['ms']:9.3f} мс", flush=True)
            if dev == "cuda":
                rows.append(dict(B=B, device=dev, task="peak_vram_gb", ms=torch.cuda.max_memory_allocated() / 2 ** 30))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "explore"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"bench_split{'' if gpu else '_cpu'}.csv", index=False)
    print(df.pivot_table(index="task", columns=["B", "device"], values="ms").round(3).to_string())
    accuracy(args.device)


if __name__ == "__main__":
    main()
