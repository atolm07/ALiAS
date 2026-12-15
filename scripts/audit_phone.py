"""Сверка теории: куда попадает хвост невязок в телефонных книгах. Пилот.

Для текстов-телефонных книг размечаем токены: справочник («Phone directory:» и записи), вопросы
(«Questions and answers:» и дальше) и обычный текст. По каждой голове (окно t = n, постановка A) берём
m = 32 пары с наибольшей невязкой гребневого МНК и смотрим, какая их доля приходится на каждую часть,
против доли токенов этой части в окне.
Запуск: PYTHONPATH=src .venv/bin/python scripts/audit_phone.py gdn-340m
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from exactcache.data import build_corpus
from exactcache.models import MODELS

ROOT = Path(__file__).resolve().parents[1]
LAM, M = 1e-3, 32
torch.set_num_threads(16)
model = sys.argv[1]
d = ROOT / "data" / "dumps" / model
meta = json.loads((d / "meta.json").read_text())
spec = MODELS[model]
tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
texts = build_corpus(meta["corpus"])
ids = np.load(d / "ids.npy")
phone = [i for i, t in enumerate(texts) if t.kind == "phone"]
n = meta["n"]
labels = {}
for i in phone:
    t = texts[i].text
    enc = tok(t, return_offsets_mapping=True)
    assert enc["input_ids"][:n] == ids[i].tolist(), "токены не совпали с выгрузкой"
    a, q = t.find("Phone directory:"), t.find("Questions and answers:")
    lines = t[a:].split("\n")                                               # справочник — строки «Имя: номер»
    k = 1
    while k < len(lines) and ": " in lines[k] and lines[k].split(": ")[-1][:3].isdigit():
        k += 1
    end = a + sum(len(x) + 1 for x in lines[:k])
    st = np.array([o[0] for o in enc["offset_mapping"][:n]])
    lab = np.where((st >= a) & (st < end), 1, np.where(st >= q, 2, 0))       # 0 текст, 1 справочник, 2 вопросы
    labels[i] = lab
names = ["текст", "справочник", "вопросы"]
base = np.mean([np.bincount(l, minlength=3) / n for l in labels.values()], 0)
hits = []
for layer in meta["layers"]:
    k = torch.from_numpy(np.load(d / f"L{layer:02d}.k.npy", mmap_mode="r")[phone]).double()
    v = torch.from_numpy(np.load(d / f"L{layer:02d}.v.npy", mmap_mode="r")[phone]).double()
    K, V = k.permute(0, 2, 1, 3).contiguous(), v.permute(0, 2, 1, 3).contiguous()   # [T, H, n, d]
    P = K.transpose(-1, -2) @ K + LAM * torch.eye(K.shape[-1], dtype=K.dtype)
    S = torch.cholesky_solve(K.transpose(-1, -2) @ V, torch.linalg.cholesky(P))
    e2 = ((V - K @ S) ** 2).sum(-1)                                          # [T, H, n]
    top = e2.topk(M, -1).indices.numpy()
    for ti, i in enumerate(phone):
        for h in range(top.shape[1]):
            hits.append(np.bincount(labels[i][top[ti, h]], minlength=3) / M)
hits = np.array(hits)
print(f"{model}: доля токенов в окне — " + ", ".join(f"{a} {b:.2f}" for a, b in zip(names, base)))
print("доля среди 32 пар с наибольшей невязкой (медиана по головам и текстам) — "
      + ", ".join(f"{a} {b:.2f}" for a, b in zip(names, np.median(hits, 0))))
print("во сколько раз чаще, чем случайно (среднее) — " + ", ".join(f"{a} {b:.2f}" for a, b in zip(names, hits.mean(0) / base)))
