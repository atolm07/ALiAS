"""Сверка теории, проверка У1–У3 на настоящих головах. Пилот, не прогон этапа.

Для каждой головы, текста и окна t = n (постановка A, цели V) считаем по гребневому МНК всех пар окна:
    lin    — J_all/Σ‖y‖²: ошибка лучшей линейной памяти (должна совпасть с М1 правила П0 с РМНК в точке n);
    tau_m  — доля хвоста: сумма m наибольших ‖e_j‖², делённая на Σ‖e‖² (столько может убрать кэш на m пар,
             если состояние не меняется);
    lam_m  — λ_max(H_CC) для C — m пар с наибольшей невязкой;
    excl_m — выигрыш исключающего режима над пересекающимся при этом C, в долях убранного:
             tr(E_Cᵀ H_CC (I − H_CC)⁻¹ E_C)/‖E_C‖² (У1);
    hC_m   — средний рычаг h_j по этим m парам (граница У3 для выигрыша И3 над И2 на шаге);
    h_med  — медианный рычаг по всем парам окна;
и для m = 32 — офлайн-зеркало сравнения И3 и И2 (У5): x_j = ‖e_j‖²/(1 − h_j) — точная цена записи пары
(её И3 и считает), s_j = ‖e_j‖²/(1 − h_j)² = ‖r_j‖² (её считает И2). C_x и C_s — по m пар с наибольшими x и s:
    lev_pred — 1 − (J − gain(C_x))/(J − gain(C_s)), gain(C) = tr(E_Cᵀ (I − H_CC)⁻¹ E_C) — насколько набор И3
               лучше набора И2, если состояние — МНК по остальным парам;
    ov_xs    — доля общих пар в C_x и C_s;
    var_eta  — дисперсия log(1/(1 − h)) у пар на границе отбора (места m/2 … 2m по x): по У5 выигрыш
               поправки — второго порядка по разбросу множителя на границе.
Запуск: PYTHONPATH=src .venv/bin/python scripts/audit_offline.py gdn-340m [...] → results/audit/offline_<модель>.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
LAM = 1e-3
MS = (16, 32, 64)


def window_stats(K, Y, ms=MS, lam=LAM):
    """K: [B, t, d_k], Y: [B, t, d_v] fp64. Возвращает словарь [B]-векторов."""
    B, t, dk = K.shape
    P = K.transpose(1, 2) @ K + lam * torch.eye(dk, dtype=K.dtype)
    L = torch.linalg.cholesky(P)
    S = torch.cholesky_solve(K.transpose(1, 2) @ Y, L)
    E = Y - K @ S
    e2 = (E * E).sum(-1)
    KP = torch.cholesky_solve(K.transpose(1, 2), L).transpose(1, 2)              # K P⁻¹
    h = (KP * K).sum(-1)
    y2 = (Y * Y).sum((1, 2))
    rss = e2.sum(-1)
    out = dict(lin=rss / y2, pen=lam * (S * S).sum((1, 2)) / rss, h_med=h.median(-1).values)
    order = e2.argsort(-1, descending=True)
    def set_gain(C):
        KC = K.gather(1, C.unsqueeze(-1).expand(-1, -1, dk))
        EC = E.gather(1, C.unsqueeze(-1).expand(-1, -1, E.shape[-1]))
        HCC = KC @ torch.cholesky_solve(KC.transpose(1, 2), L)
        I = torch.eye(C.shape[1], dtype=K.dtype).expand(B, -1, -1)
        return (EC * torch.linalg.solve(I - HCC, EC)).sum((1, 2))

    x, s_ = e2 / (1 - h), e2 / (1 - h) ** 2
    Cx, Cs = x.topk(32, -1).indices, s_.topk(32, -1).indices
    out["lev_pred"] = 1 - (rss - set_gain(Cx)) / (rss - set_gain(Cs))
    out["ov_xs"] = (torch.zeros_like(x, dtype=torch.bool).scatter_(1, Cx, True)
                    & torch.zeros_like(x, dtype=torch.bool).scatter_(1, Cs, True)).sum(-1).double() / 32
    band = x.argsort(-1, descending=True)[:, 16:64]
    out["var_eta"] = (-(1 - h.gather(1, band)).log()).var(-1)
    for m in ms:
        C = order[:, :m]
        KC = K.gather(1, C.unsqueeze(-1).expand(-1, -1, dk))
        EC = E.gather(1, C.unsqueeze(-1).expand(-1, -1, E.shape[-1]))
        HCC = KC @ torch.cholesky_solve(KC.transpose(1, 2), L)                     # [B, m, m]
        lam_max = torch.linalg.eigvalsh(HCC)[:, -1]
        I = torch.eye(m, dtype=K.dtype).expand(B, m, m)
        gain = (EC * (HCC @ torch.linalg.solve(I - HCC, EC))).sum((1, 2))
        top = e2.gather(1, C).sum(-1)
        out[f"tau_{m}"] = top / rss
        out[f"lam_{m}"] = lam_max
        out[f"excl_{m}"] = gain / top
        out[f"hC_{m}"] = h.gather(1, C).mean(-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()
    torch.set_num_threads(16)
    for model in args.models:
        d = ROOT / "data" / "dumps" / model
        meta = json.loads((d / "meta.json").read_text())
        kinds = [t["kind"] for t in meta["texts"]]
        rows = []
        for layer in meta["layers"]:
            k = torch.from_numpy(np.load(d / f"L{layer:02d}.k.npy")).double()           # [T, n, H, d_k]
            v = torch.from_numpy(np.load(d / f"L{layer:02d}.v.npy")).double()
            T, n, H, dk = k.shape
            K = k.permute(0, 2, 1, 3).reshape(T * H, n, dk)
            V = v.permute(0, 2, 1, 3).reshape(T * H, n, -1)
            st = {}
            for s0 in range(0, T * H, 32):
                part = window_stats(K[s0:s0 + 32], V[s0:s0 + 32])
                for key, val in part.items():
                    st.setdefault(key, []).append(val)
            st = {key: torch.cat(val).numpy() for key, val in st.items()}
            for i in range(T * H):
                rows.append(dict(layer=layer, text=i // H, head=i % H, kind=kinds[i // H],
                                 **{key: float(val[i]) for key, val in st.items()}))
            print(f"  {model} слой {layer}", flush=True)
        out = ROOT / "results" / "audit" / f"offline_{model}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{model}: {out}", flush=True)


if __name__ == "__main__":
    main()
