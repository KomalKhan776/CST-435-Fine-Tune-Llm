"""Regression: frozen reference inputs must keep producing the same outputs.

1. Always: preprocessing and request hashing are pinned to frozen values.
2. With the served model available (RUN_MODEL_TESTS=1): the fine-tuned model reproduces
   the outputs frozen in tests/fixtures/reference_cases.json by training/evaluate_final.py.
"""
import json
import os
from pathlib import Path

import pytest

from app.text_utils import clean_email, request_hash

FIXTURE = Path("tests/fixtures/reference_cases.json")


def test_preprocessing_is_frozen():
    raw = "Call me at (713) 555-0142 or mail  jeff.s@enron.com\n\nsee http://x.co/a  ﬁle"
    assert clean_email(raw) == "Call me at [PHONE] or mail [EMAIL] see [URL] file"


def test_request_hash_is_stable():
    assert request_hash("Lunch at noon?", "k") == "04da35018281a00a9fe0303a3d5290592ad5346013467539bc896c2969bb9675"
    h1, h2 = request_hash("Lunch at noon?", "k"), request_hash("Lunch at noon?", "k")
    assert h1 == h2 and h1 != request_hash("Lunch at noon?", "other-key")


@pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 with the model available")
def test_fine_tuned_model_reproduces_frozen_outputs():
    if not FIXTURE.exists():
        pytest.skip("run training/evaluate_final.py first to freeze reference outputs")
    from app.models import T5Summarizer

    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    model = T5Summarizer("fine_tuned", os.environ.get("FINE_TUNED_MODEL", "checkpoints/best"), quantize=fx["quantize"]).load()
    got = [s.text for s in model.summarize([c["text"] for c in fx["cases"]])]
    assert got == [c["expected"] for c in fx["cases"]]


def test_pasted_keys_are_cleaned():
    from db.supabase_rest import clean_secret

    assert clean_secret("\ufeff eyJabc.def\u200b \n") == "eyJabc.def"


def test_experiment_rows_match_migration_columns():
    """Every column the training code writes must exist in the SQL migration."""
    import re

    from training.common import EXPERIMENT_COLUMNS, to_db_row

    sql = Path("supabase/migrations/0001_inboxbrief_schema.sql").read_text(encoding="utf-8")
    block = sql[sql.index("create table if not exists public.experiments"):]
    block = block[: block.index(");")]
    cols = {m.group(1) for m in re.finditer(r"^\s{4}([a-z0-9_]+)\s", block, re.M)}
    assert EXPERIMENT_COLUMNS <= cols, EXPERIMENT_COLUMNS - cols
    assert "rougel" in to_db_row({"run_name": "x", "rougeL": 0.3})
    with pytest.raises(ValueError):
        to_db_row({"run_name": "x", "not_a_column": 1})
