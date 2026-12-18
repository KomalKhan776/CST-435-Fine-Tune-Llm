"""Shared pieces for the baseline, the sweep and the final evaluation."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from app.text_utils import TASK_PREFIX

load_dotenv(encoding="utf-8-sig")

BASE_MODEL = os.environ.get("INBOXBRIEF_BASE_MODEL", "t5-small")  # Hugging Face id google-t5/t5-small
MAX_SOURCE_TOKENS = 256
MAX_TARGET_TOKENS = 24
GEN_KWARGS = {"num_beams": 4, "max_new_tokens": MAX_TARGET_TOKENS, "early_stopping": True}
SEED = 42
RESULTS_DIR = Path("results")
CHECKPOINT_DIR = Path("checkpoints")


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate(model, tokenizer, texts: list[str], batch_size: int = 32) -> list[str]:
    """Beam-search summaries for a list of e-mail bodies."""
    import torch

    dev = next(model.parameters()).device
    model.eval()
    outs: list[str] = []
    for i in range(0, len(texts), batch_size):
        chunk = [TASK_PREFIX + t for t in texts[i : i + batch_size]]
        enc = tokenizer(chunk, max_length=MAX_SOURCE_TOKENS, truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            ids = model.generate(**enc, **GEN_KWARGS)
        outs.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
    return [o.strip() for o in outs]


def save_local(name: str, payload: dict) -> Path:
    path = RESULTS_DIR / "experiments" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# Columns of public.experiments (supabase/migrations/0001_inboxbrief_schema.sql).
# Postgres folds unquoted identifiers to lower case, so the ROUGE-L column is `rougel`.
EXPERIMENT_COLUMNS = {
    "run_name", "base_model", "lr", "batch_size", "epochs", "headline_metric", "headline_metric_name",
    "ci_low", "ci_high", "rouge1", "rouge2", "rougel", "eval_split", "n_eval", "duration_seconds",
    "checkpoint_path", "kind", "is_served", "extra",
}


def to_db_row(row: dict) -> dict:
    """Map a result dict onto the experiments columns; fail loudly on anything unknown."""
    out = {("rougel" if k == "rougeL" else k): v for k, v in row.items() if k not in ("id", "created_at")}
    unknown = set(out) - EXPERIMENT_COLUMNS
    if unknown:
        raise ValueError(f"not columns of experiments: {sorted(unknown)}")
    return out


def record_experiment(row: dict) -> dict:
    """Write the row to results/experiments/ and, when configured, upsert it into Supabase."""
    row = to_db_row(row)
    save_local(row["run_name"], row)
    if not (os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")):
        print(f"[record] Supabase not configured; saved locally only: {row['run_name']}")
        return row
    from db.supabase_rest import SupabaseREST

    db = SupabaseREST.from_env()
    saved = db.insert("experiments", row, upsert_on="run_name")[0]
    print(f"[record] experiments.id={saved['id']} {row['run_name']} {row['headline_metric_name']}={row['headline_metric']:.4f}")
    return saved


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
