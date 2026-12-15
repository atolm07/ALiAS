"""Этап 1, шаг 2: выгрузка q, k, v, β, log α всех дельта-слоёв модели на текстах этапа.

Запуск: PYTHONPATH=src .venv/bin/python scripts/stage1_dump.py gdn-340m [--texts 32]

Пишет в data/dumps/<модель>/:
    L{блок:02d}.{q,k,v}.npy — fp16 [тексты, n, головы, d];  L{блок:02d}.{beta,log_alpha}.npy — fp32 [тексты, n, головы];
    ids.npy — токены [тексты, n];  meta.json — модель, ревизия, тексты, размеры, проверка, потери по текстам.
Список текстов — в results/stage1/corpus_{short,long}.json (в git).

Проверка: на первом тексте каждого вида (книга, код, телефонная книга) выход ядра пересчитывается по выгрузке
эталонной рекурсией exactcache.gdn в fp64 и сравнивается с выходом модели. Допуск по относительной ошибке —
5e-3 для моделей в fp32 и 2e-2 в bf16 (точность ядер fla на нашей видеокарте).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap

from exactcache.data import SETS, build_corpus, tokenize
from exactcache.dump import family, record
from exactcache.gdn import gdn_recurrent
from exactcache.models import MODELS, load_model

ROOT = Path(__file__).resolve().parents[1]
TOL = {torch.float32: 5e-3, torch.bfloat16: 2e-2}


def lm_loss(model, x: torch.Tensor, chunk: int = 1024) -> float:
    """Средняя потеря предсказания следующего токена. Логиты считаем кусками: у Qwen3.5 словарь 248 тыс.,
    и полные логиты на 8192 токена в fp32 заняли бы 8 ГБ."""
    h = model.get_decoder()(input_ids=x).last_hidden_state[0, :-1]
    head, y = model.get_output_embeddings(), x[0, 1:]
    tot = sum(torch.nn.functional.cross_entropy(head(h[i:i + chunk]).float(), y[i:i + chunk], reduction="sum")
              for i in range(0, len(y), chunk))
    return (tot / len(y)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--texts", type=int, default=None, help="первые N текстов (для пробы)")
    ap.add_argument("--out", default=str(ROOT / "data" / "dumps"))
    args = ap.parse_args()

    corpus_name = "long" if args.model.startswith("qwen") else "short"
    n = SETS[corpus_name]["tokens"]
    texts = build_corpus(corpus_name)[: args.texts]
    man = ROOT / "results" / "stage1" / f"corpus_{corpus_name}.json"
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps([dict(id=t.id, kind=t.kind, source=t.source, chars=len(t.text), sha256=t.sha256)
                               for t in build_corpus(corpus_name)], ensure_ascii=False, indent=1) + "\n")

    model, tok = load_model(args.model)
    dtype = next(model.parameters()).dtype
    ids = tokenize(texts, tok, n)
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ids.npy", ids)
    check_texts = {next(j for j, t in enumerate(texts) if t.kind == kind) for kind in {t.kind for t in texts}}

    arrays, check, losses, shapes = {}, {}, [], {}
    t0 = time.time()
    for ti, t in enumerate(texts):
        def sink(layer, d):
            if layer not in arrays:
                H, dk, dv = d["k"].shape[2], d["k"].shape[3], d["v"].shape[3]
                shapes[layer] = (H, dk, dv)
                arrays[layer] = {
                    name: open_memmap(out / f"L{layer:02d}.{name}.npy", mode="w+",
                                      dtype=np.float16 if name in "qkv" else np.float32,
                                      shape=(len(texts), n, H) + ((dv if name == "v" else dk,) if name in "qkv" else ()))
                    for name in ("q", "k", "v", "beta", "log_alpha")}
            for name, a in arrays[layer].items():
                a[ti] = d[name][0].to(torch.float16 if name in "qkv" else torch.float32).cpu().numpy()
            if ti in check_texts:
                q, k, v = (torch.from_numpy(np.asarray(arrays[layer][x][ti])).cuda()[None] for x in "qkv")
                la, b = (torch.from_numpy(np.asarray(arrays[layer][x][ti])).cuda()[None] for x in ("log_alpha", "beta"))
                o, _ = gdn_recurrent(q, k, v, la, b, normalize_qk=False)
                ref = d["o"].double()
                check.setdefault(t.id, {})[layer] = ((o - ref).norm() / ref.norm()).item()

        x = torch.tensor(ids[ti: ti + 1], device="cuda")
        with record(model, family(args.model), sink), torch.no_grad():
            loss = lm_loss(model, x)
        losses.append(loss)
        print(f"{t.id}: потеря {loss:.3f}, {time.time() - t0:.0f} с, пик {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ",
              flush=True)

    for a in arrays.values():
        for m in a.values():
            m.flush()
    worst = max(e for c in check.values() for e in c.values())
    layers = sorted(arrays)
    H, dk, dv = shapes[layers[0]]
    meta = dict(model=args.model, repo=MODELS[args.model].repo, revision=MODELS[args.model].revision,
                dtype=str(dtype), corpus=corpus_name, n=n, layers=layers, heads=H, d_k=dk, d_v=dv,
                texts=[dict(id=t.id, kind=t.kind, sha256=t.sha256) for t in texts], loss=losses,
                check=dict(tol=TOL[dtype], worst=worst, rel_err=check))
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print(f"слоёв {len(layers)}, голов {H}, d_k {dk}; проверка: худшая относительная ошибка {worst:.1e} "
          f"(допуск {TOL[dtype]:.0e}); всего {time.time() - t0:.0f} с")
    assert worst <= TOL[dtype], "выгрузка не совпадает с выходом модели"


if __name__ == "__main__":
    main()
