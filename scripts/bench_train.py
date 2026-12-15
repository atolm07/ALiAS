"""Скорость обучения Gated DeltaNet на нашей видеокарте (этап 0, оценка для этапа 6).

Случайные токены, длина 2048, AdamW (fused), веса fp32 + autocast bf16, слои и ядра fla.
340M — конфигурация m-a-p (24 слоя, 4 головы по 256); 125M — та же схема с 12 слоями по 768.
Для каждой конфигурации пробуем батчи и контрольные точки активаций; печатаем токены в секунду,
токены в сутки и пиковую видеопамять. Нехватка памяти — тоже результат.

Запуск: .venv/bin/python scripts/bench_train.py
"""
import time

import torch
from fla.models import GatedDeltaNetConfig, GatedDeltaNetForCausalLM

SEQ = 2048
COMMON = dict(vocab_size=32000, max_position_embeddings=SEQ, head_dim=256, expand_v=1, hidden_ratio=4,
              use_gate=True, use_short_conv=True, conv_size=4, fuse_cross_entropy=True, fuse_norm=True,
              fuse_swiglu=True, tie_word_embeddings=False)
CONFIGS = {
    "125M": dict(hidden_size=768, num_hidden_layers=12, num_heads=3),
    "340M": dict(hidden_size=1024, num_hidden_layers=24, num_heads=4),
}


def bench(name, batch, ckpt, steps=6, warmup=3):
    torch.manual_seed(42)
    model = GatedDeltaNetForCausalLM(GatedDeltaNetConfig(**COMMON, **CONFIGS[name])).cuda()
    if ckpt:
        model.gradient_checkpointing_enable()
    model.train()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    ids = torch.randint(0, 32000, (batch, SEQ), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(warmup + steps):
            if i == warmup:
                torch.cuda.synchronize()
                t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tok_s = batch * SEQ * steps / (time.time() - t0)
        res = (f"{tok_s:8.0f} ток/с  {tok_s * 86400 / 1e9:5.2f} млрд/сутки  "
               f"пик {torch.cuda.max_memory_allocated() / 2**30:4.1f} ГБ")
    except torch.OutOfMemoryError:
        res = "не хватает памяти"
    print(f"{name} ({params:.0f}M параметров), батч {batch}×{SEQ}, "
          f"{'с контрольными точками' if ckpt else 'без контрольных точек'}: {res}", flush=True)
    del model, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for name, batch, ckpt in [("125M", 4, False), ("125M", 8, True), ("340M", 1, False),
                              ("340M", 2, True), ("340M", 4, True)]:
        bench(name, batch, ckpt)
