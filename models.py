"""Model wrappers. Heavy imports (torch, transformers) happen only inside load()."""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Protocol

from app.text_utils import TASK_PREFIX, redact_pii

MAX_SOURCE_TOKENS = 256
GEN_KWARGS = {"num_beams": 4, "max_new_tokens": 24, "early_stopping": True}


def release_freed_memory() -> None:
    """Ask glibc to hand freed heap pages back to the OS, so RSS really drops after unload."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # not Linux/glibc: nothing to do
        pass


def prequantized_path(role: str) -> Path:
    return Path(os.environ.get("PREQUANTIZED_DIR", ".prequantized")) / f"{role}.pt"


@dataclass
class Summary:
    text: str
    latency_ms: float


class Summarizer(Protocol):
    name: str

    def summarize(self, texts: list[str]) -> list[Summary]: ...


class T5Summarizer:
    """t5-small (fine-tuned or not) on CPU, optionally with int8 dynamic quantization.

    int8 dynamic quantization of the Linear layers cuts the weight memory of each
    t5-small from about 240 MB to about 90 MB, which is what lets both models fit
    in Render's free 512 MB instance.
    """

    def __init__(self, name: str, model_path: str, quantize: str = "int8", tokenizer=None):
        self.name = name
        self.model_path = model_path
        self.quantize = quantize
        self._tok = tokenizer
        self._model = None

    @property
    def tokenizer(self):
        return self._tok

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> None:
        """Free the weights (the tokenizer stays). Used when only one model fits in memory."""
        self._model = None
        gc.collect()
        release_freed_memory()

    def load(self) -> "T5Summarizer":
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))  # Render free has a fraction of one CPU
        if self._tok is None:
            self._tok = AutoTokenizer.from_pretrained(self.model_path)
        pre = prequantized_path(self.name)
        if self.quantize == "int8" and pre.exists():
            # Built by scripts/prefetch_models.py at deploy time: loading it never holds the
            # full-precision weights in memory, which keeps the peak under the free plan's limit.
            # mmap: the file is mapped, not copied into memory; only repacked int8 layers use RAM.
            self._model = torch.load(pre, weights_only=False, mmap=True)
            self._model.eval()
            gc.collect()
            return self
        model = T5ForConditionalGeneration.from_pretrained(self.model_path, low_cpu_mem_usage=True)
        model.eval()
        if self.quantize == "int8":
            torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)  # in place: no second copy
        self._model = model
        gc.collect()
        return self

    def summarize(self, texts: list[str]) -> list[Summary]:
        import torch

        out: list[Summary] = []
        for t in texts:  # one at a time so each latency is per message, as a customer sees it
            t0 = time.perf_counter()
            enc = self._tok(TASK_PREFIX + t, max_length=MAX_SOURCE_TOKENS, truncation=True, return_tensors="pt")
            with torch.inference_mode():
                ids = self._model.generate(**enc, **GEN_KWARGS)
            text = self._tok.decode(ids[0], skip_special_tokens=True).strip()
            out.append(Summary(text=redact_pii(text), latency_ms=(time.perf_counter() - t0) * 1000))
        return out


class EchoSummarizer:
    """Deterministic stand-in used by offline tests: first `n` words of the input."""

    def __init__(self, name: str, n_words: int = 6):
        self.name = name
        self.n = n_words

    def summarize(self, texts: list[str]) -> list[Summary]:
        return [Summary(text=redact_pii(" ".join(t.split()[: self.n])), latency_ms=1.0) for t in texts]
