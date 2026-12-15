"""Этап 0: модели загружаются и разумно предсказывают текст.

Для каждой модели:
  - слои с правилом дельты, их головы и d_k — по самим модулям (сверяем с описанием моделей);
  - перплексия на коротком учебном тексте (как FineWeb-Edu): ожидаем десятки;
  - она же на перемешанных токенах: должна быть в разы выше;
  - перплексия второй копии текста, повторённого дважды: должна резко упасть (копирование из контекста).

Запуск: .venv/bin/python scripts/check_models.py [имя ...]   (без имён — все модели)
"""
import sys
import time

import torch
import torch.nn.functional as F

from exactcache.models import MODELS, load_model

TEXT = (
    "The water cycle describes how water moves between the oceans, the atmosphere and the land. "
    "When the sun heats the surface of a lake or the sea, some of the water evaporates and rises as "
    "vapour. As the warm, moist air climbs higher, it cools, and the vapour condenses into tiny droplets "
    "that form clouds. When the droplets grow heavy enough, they fall back to the ground as rain, snow "
    "or hail. Some of this water soaks into the soil and becomes groundwater, which can stay underground "
    "for thousands of years. The rest flows over the surface into streams and rivers, and eventually "
    "returns to the ocean, where the cycle begins again. Plants also play an important role: they draw "
    "water from the soil through their roots and release it through small pores in their leaves, a "
    "process called transpiration. Scientists estimate that a single molecule of water may spend about "
    "nine days in the atmosphere, but thousands of years in a deep ocean or a glacier. Understanding "
    "the water cycle helps farmers plan their crops, helps engineers design dams and drainage systems, "
    "and helps climate researchers predict how droughts and floods may change in the future."
)


def nll(model, ids):
    """Потеря на каждом предсказанном токене: [L − 1]."""
    with torch.no_grad():
        logits = model(input_ids=ids).logits.float()
    return F.cross_entropy(logits[0, :-1], ids[0, 1:], reduction="none")


def delta_layers(model):
    """Слои с правилом дельты: (класс, головы ключей, головы значений, d_k, d_v)."""
    out = []
    for m in model.modules():
        cls = type(m).__name__
        if cls in ("GatedDeltaNet", "DeltaNet") or cls.endswith("GatedDeltaNet"):
            hk = getattr(m, "num_heads", None) or getattr(m, "num_k_heads", None)
            hv = getattr(m, "num_v_heads", None) or hk
            dk = getattr(m, "head_k_dim", None)
            dv = getattr(m, "head_v_dim", None)
            out.append((cls, hk, hv, dk, dv))
    return out


def main():
    names = sys.argv[1:] or list(MODELS)
    for name in names:
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        model, tok = load_model(name)
        dtype = next(model.parameters()).dtype
        layers = delta_layers(model)
        ids = tok(TEXT, return_tensors="pt").input_ids.cuda()
        base = nll(model, ids)
        g = torch.Generator().manual_seed(42)
        perm = torch.cat([torch.zeros(1, dtype=torch.long), 1 + torch.randperm(ids.shape[1] - 1, generator=g)])
        shuffled = nll(model, ids[:, perm.cuda()])
        skip = 1 if tok.bos_token_id is not None and ids[0, 0].item() == tok.bos_token_id else 0
        twice = torch.cat([ids, ids[:, skip:]], 1)
        second = nll(model, twice)[ids.shape[1] - 1:]          # предсказания токенов второй копии
        kinds = sorted({l[1:] for l in layers})
        print(f"{name}: {MODELS[name].repo}, веса {dtype}, слоёв с дельтой {len(layers)} "
              f"({layers[0][0] if layers else '—'}), (голов k, голов v, d_k, d_v) = {kinds}")
        print(f"   токенов {ids.shape[1]}; перплексия: текст {base.mean().exp():.1f}, "
              f"перемешанный {shuffled.mean().exp():.0f}, вторая копия {second.mean().exp():.2f}; "
              f"пик видеопамяти {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ, {time.time() - t0:.0f} с",
              flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
