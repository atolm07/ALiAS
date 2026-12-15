"""Выгрузка q, k, v, β, log α всех голов дельта-слоёв (этап 1).

Перехватываем вызов ядра в модуле слоя и сохраняем то, что ядро реально использует:
    q, k — после L2-нормировки (её делает ядро, повторяем её сами);
    v    — как есть;
    β, log α — после преобразований внутри ядра:
        модели m-a-p GDN (fla.layers.gated_deltanet): в ядро идут сырые a = a_proj(x), b = b_proj(x) и
            A_log, dt_bias; β = sigmoid(b), log α = −exp(A_log)·softplus(a + dt_bias) (`gdn.gdn_gates`);
        DeltaNet (fla.layers.delta_net): β = sigmoid(b) посчитан до вызова, затухания нет (log α = 0);
        Qwen3.5 (transformers): β = sigmoid(b) и g = log α посчитаны до вызова.
Кроме того, для проверки сохраняем выход ядра o.

Какой слой вызвал ядро, узнаём из forward_pre_hook на модулях слоёв.
"""
from contextlib import contextmanager

import torch

from exactcache.gdn import gdn_gates, l2norm

FAMILIES = {
    # имя семейства: (модуль, где ищется имя функции ядра; имя функции; класс слоя — модуль и имя)
    "gdn": ("fla.layers.gated_deltanet", "chunk_gated_delta_rule", "fla.layers.gated_deltanet", "GatedDeltaNet"),
    "deltanet": ("fla.layers.delta_net", "chunk_delta_rule", "fla.layers.delta_net", "DeltaNet"),
    "qwen": ("transformers.models.qwen3_5.modeling_qwen3_5", "torch_chunk_gated_delta_rule",
             "transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5GatedDeltaNet"),
}


def family(model_name: str) -> str:
    return "qwen" if model_name.startswith("qwen") else "deltanet" if model_name.startswith("deltanet") else "gdn"


def delta_layers(model, fam: str) -> list[tuple[int, torch.nn.Module]]:
    """Дельта-слои модели по порядку: (номер блока модели, модуль)."""
    import importlib
    _, _, mod, cls = FAMILIES[fam]
    cls = getattr(importlib.import_module(mod), cls)
    out = []
    for name, m in model.named_modules():
        if isinstance(m, cls):
            idx = [int(p) for p in name.split(".") if p.isdigit()]
            out.append((idx[-1], m))
    return out


def _arg(args, kwargs, i, name, default=None):
    return kwargs[name] if name in kwargs else args[i] if len(args) > i else default


@contextmanager
def record(model, fam: str, sink):
    """Пока открыт контекст, каждый вызов ядра отдаёт sink(layer, dict(q, k, v, beta, log_alpha, o)).

    Тензоры [B, n, H, ·] на устройстве модели: q, k, v — в типе модели, beta и log_alpha — fp32, o — как у ядра.
    """
    import importlib
    modname, fname, _, _ = FAMILIES[fam]
    module = importlib.import_module(modname)
    orig = getattr(module, fname)
    layers = delta_layers(model, fam)
    current = {"layer": None}
    hooks = [m.register_forward_pre_hook(lambda m, a, i=i: current.update(layer=i)) for i, m in layers]

    def wrapped(*args, **kwargs):
        q, k, v = (_arg(args, kwargs, i, n) for i, n in enumerate(("q", "k", "v")))
        if fam == "qwen":
            q, k, v = (_arg(args, kwargs, i, n) for i, n in enumerate(("query", "key", "value")))
            beta = _arg(args, kwargs, 4, "beta").float()
            log_alpha = _arg(args, kwargs, 3, "g").float()
            norm = _arg(args, kwargs, 8, "use_qk_l2norm_in_kernel", False)
        elif fam == "gdn":
            assert kwargs.get("use_gate_in_kernel") and kwargs.get("use_beta_sigmoid_in_kernel"), "ожидаем сырые a, b"
            log_alpha, beta = gdn_gates(kwargs["g"], kwargs["beta"], kwargs["A_log"], kwargs["dt_bias"],
                                        kwargs.get("allow_neg_eigval", False))
            norm = kwargs.get("use_qk_l2norm_in_kernel", False)
        else:
            beta = _arg(args, kwargs, 3, "beta").float()
            log_alpha = torch.zeros_like(beta)
            norm = kwargs.get("use_qk_l2norm_in_kernel", False)
        assert norm, "ожидаем L2-нормировку q, k внутри ядра"
        o, state = orig(*args, **kwargs)
        sink(current["layer"], dict(q=l2norm(q.float()).to(q.dtype), k=l2norm(k.float()).to(k.dtype), v=v,
                                    beta=beta, log_alpha=log_alpha, o=o))
        return o, state

    setattr(module, fname, wrapped)
    try:
        yield layers
    finally:
        setattr(module, fname, orig)
        for h in hooks:
            h.remove()
