"""Request and response models for the public API (the contract FleetDeck relies on)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_CHARS = 4000


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., description="Body of one short e-mail (plain text).", max_length=MAX_CHARS)
    client: str = Field("api", pattern=r"^[a-z0-9_-]{1,32}$", description="Caller tag stored with the log row.")

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain at least one non-space character")
        return v


class PredictRequest(_Input):
    include_baseline: bool = Field(False, description="Also run the zero-shot baseline on the same input.")


class ZeroShotRequest(_Input):
    pass


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[str] = Field(..., min_length=1, max_length=25)
    client: str = Field("api", pattern=r"^[a-z0-9_-]{1,32}$")

    @field_validator("texts")
    @classmethod
    def _each_ok(cls, v: list[str]) -> list[str]:
        for t in v:
            if not t.strip() or len(t) > MAX_CHARS:
                raise ValueError(f"each text must be 1-{MAX_CHARS} non-blank characters")
        return v


class ModelOutput(BaseModel):
    summary: str
    latency_ms: float
    experiment_id: int | None
    model: str


class PredictResponse(BaseModel):
    fine_tuned: ModelOutput
    zero_shot: ModelOutput | None = None
    request_hash: str
    logged: bool
    prediction_id: int | None = None
    warnings: list[str] = []


class ZeroShotResponse(BaseModel):
    zero_shot: ModelOutput
    request_hash: str
    logged: bool
    prediction_id: int | None = None
    warnings: list[str] = []


class BatchItem(BaseModel):
    fine_tuned: ModelOutput
    zero_shot: ModelOutput
    logged: bool


class BatchResponse(BaseModel):
    items: list[BatchItem]
    n: int
    fine_tuned_mean_ms: float
    zero_shot_mean_ms: float
    wall_ms: float


class Health(BaseModel):
    status: Literal["ok", "loading", "degraded", "error"]
    models_ready: bool
    supabase_configured: bool
    detail: str | None = None
