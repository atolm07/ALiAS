"""Готовые модели для этапов 1–2: короткие имена, ревизии на Hugging Face Hub, загрузка.

Ревизии закреплены (полный sha коммита), чтобы выгрузки воспроизводились.
Модели m-a-p (arXiv 2507.06457) обучены через flash-linear-attention: классы моделей
регистрирует `import fla`. Qwen3.5 поддерживается самим transformers.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    note: str
    dtype: str | None = None    # тип весов при загрузке; None — как в чекпойнте


MODELS: dict[str, ModelSpec] = {
    "gdn-340m": ModelSpec("m-a-p/340M-20B-GatedDeltaNet-pure-baseline",
                          "14661a98768e1f5d5493ff7b18f2d6809717a4c8", "основная модель"),
    "gdn-1.3b": ModelSpec("m-a-p/1.3B-100B-GatedDeltaNet-pure",
                          "930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa", "масштаб"),
    "gdn-340m-hybrid": ModelSpec("m-a-p/340M-20B-GatedDeltaNet-hybrid-3-1",
                                 "417aec685e4881724affeaa7e041183299afbbb2", "с полным вниманием в части слоёв"),
    # блочное ядро fla chunk_delta_rule не принимает fp32, поэтому DeltaNet считаем в bf16
    "deltanet-340m": ModelSpec("m-a-p/340M-20B-DeltaNet-pure",
                               "4edf29918078180663848a09d60720974b56f7d3", "без затухания", "bfloat16"),
    "qwen3.5-0.8b": ModelSpec("Qwen/Qwen3.5-0.8B",
                              "2fc06364715b967f1860aea9cf38778875588b17", "промышленная модель"),
}


def load_model(name: str, device: str = "cuda", dtype=None):
    """Модель и токенизатор по короткому имени; веса — из кэша Hugging Face."""
    import fla  # noqa: F401  регистрирует классы моделей fla в transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from exactcache.compat import patch_fla_attention
    patch_fla_attention()          # полное внимание гибридов fla без пакета flash-attn
    spec = MODELS[name]
    tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
    dtype = dtype if dtype is not None else spec.dtype
    kw = {} if dtype is None else {"dtype": getattr(torch, dtype) if isinstance(dtype, str) else dtype}
    model = AutoModelForCausalLM.from_pretrained(spec.repo, revision=spec.revision, **kw)
    return model.to(device).eval(), tok
