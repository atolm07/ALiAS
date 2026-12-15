"""Скачивает модели из exactcache.models.MODELS в кэш Hugging Face (закреплённые ревизии).

Запуск: .venv/bin/python scripts/download_models.py [имя ...]   (без имён — все модели)
"""
import sys

from huggingface_hub import snapshot_download

from exactcache.models import MODELS

names = sys.argv[1:] or list(MODELS)
for name in names:
    spec = MODELS[name]
    path = snapshot_download(spec.repo, revision=spec.revision)
    print(f"{name}: {spec.repo}@{spec.revision[:8]} → {path}", flush=True)
