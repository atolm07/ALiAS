"""Совместимость с нашим окружением (RTX 50xx, sm_120, torch 2.14 + CUDA 13).

Полное внимание в fla (fla.layers.attn.Attention, гибриды m-a-p) вызывает flash_attn_func из пакета
flash-attn. Готовых сборок flash-attn под sm_120 и CUDA 13 нет, поэтому подставляем то же вычисление
через torch.nn.functional.scaled_dot_product_attention. Поддерживаем только плотный путь
(батч без паддинга, без cu_seqlens, без окна) — его и используют наши прогоны.
"""
import torch
import torch.nn.functional as F


def sdpa_flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                         window_size=(-1, -1), **kwargs):
    """Замена flash_attn.flash_attn_func: q [B, L, H, D], k, v [B, L, H_kv, D] → [B, L, H, D]."""
    if tuple(window_size) != (-1, -1):
        raise NotImplementedError("окно внимания в замене flash_attn не поддержано")
    if dropout_p:
        raise NotImplementedError("dropout в замене flash_attn не поддержан")
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                       is_causal=causal, scale=softmax_scale,
                                       enable_gqa=k.shape[2] != q.shape[2])
    return o.transpose(1, 2)


def _unsupported(*args, **kwargs):
    raise NotImplementedError("варьируемая длина (flash_attn_varlen_func) в замене flash_attn не поддержана: "
                              "подавайте батч без паддинга и без attention_mask")


def patch_fla_attention() -> bool:
    """Подставить замену в fla.layers.attn, если flash-attn не установлен. True — замена подставлена."""
    import fla.layers.attn as attn
    if attn.flash_attn_func is not None:
        return False
    attn.flash_attn_func = sdpa_flash_attn_func
    attn.flash_attn_varlen_func = _unsupported
    return True


def reference_attention(q, k, v, causal=True):
    """Явная формула softmax(QKᵀ/√d + маска)V для проверки замены; раскладка как у flash_attn."""
    B, L, H, D = q.shape
    k = k.repeat_interleave(H // k.shape[2], dim=2)
    v = v.repeat_interleave(H // v.shape[2], dim=2)
    s = torch.einsum("blhd,bmhd->bhlm", q.float(), k.float()) / D ** 0.5
    if causal:
        s = s.masked_fill(torch.ones(L, L, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    return torch.einsum("bhlm,bmhd->blhd", s.softmax(-1), v.float()).to(q.dtype)
