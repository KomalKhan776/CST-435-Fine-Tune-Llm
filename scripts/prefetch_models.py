"""Render build step.

1. Download both models into HF_HOME so the running service never downloads anything.
2. Quantize each to int8 once, here, and save the result, so the running service loads
   the small int8 model directly instead of loading full precision and shrinking it.
"""
import os

os.environ["HF_HUB_OFFLINE"] = "0"

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import T5ForConditionalGeneration  # noqa: E402

from app.models import prequantized_path  # noqa: E402

ROLES = {"fine_tuned": os.environ.get("FINE_TUNED_MODEL", ""), "zero_shot": os.environ.get("ZERO_SHOT_MODEL", "t5-small")}

for role, repo in ROLES.items():
    if not repo:
        raise SystemExit(f"{role}: model id not set")
    if not os.path.isdir(repo):
        snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
    if os.environ.get("QUANTIZE", "int8") == "int8":
        m = T5ForConditionalGeneration.from_pretrained(repo).eval()
        torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        out = prequantized_path(role)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(m, out)
        print(f"{role}: {repo} -> {out} ({out.stat().st_size / 1e6:.0f} MB)")
        del m
