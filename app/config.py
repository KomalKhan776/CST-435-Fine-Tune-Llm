"""Runtime settings, read once from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from db.supabase_rest import clean_secret


def _int(name: str, default: int | None = None) -> int | None:
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    fine_tuned_model: str = field(default_factory=lambda: os.environ.get("FINE_TUNED_MODEL", "checkpoints/best"))
    zero_shot_model: str = field(default_factory=lambda: os.environ.get("ZERO_SHOT_MODEL", "t5-small"))
    quantize: str = field(default_factory=lambda: os.environ.get("QUANTIZE", "int8"))  # "int8" or "none"
    fine_tuned_experiment_id: int | None = field(default_factory=lambda: _int("FINE_TUNED_EXPERIMENT_ID"))
    zero_shot_experiment_id: int | None = field(default_factory=lambda: _int("ZERO_SHOT_EXPERIMENT_ID"))
    supabase_url: str = field(default_factory=lambda: clean_secret(os.environ.get("SUPABASE_URL", "")))
    supabase_key: str = field(default_factory=lambda: clean_secret(os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")))
    hash_secret: str = field(default_factory=lambda: os.environ.get("REQUEST_HASH_SECRET", "dev-only-secret"))
    max_input_chars: int = field(default_factory=lambda: _int("MAX_INPUT_CHARS", 4000))
    rate_limit_per_minute: int = field(default_factory=lambda: _int("RATE_LIMIT_PER_MINUTE", 60))
    git_commit: str = field(default_factory=lambda: os.environ.get("RENDER_GIT_COMMIT", os.environ.get("GIT_COMMIT", "local")))
    load_models_on_startup: bool = field(default_factory=lambda: os.environ.get("LOAD_MODELS", "1") == "1")


APP_VERSION = "1.0.0"
