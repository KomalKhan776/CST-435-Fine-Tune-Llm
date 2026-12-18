import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("INBOXBRIEF_NO_AUTOAPP", "1")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", encoding="utf-8-sig")

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import ServiceState, create_app  # noqa: E402
from app.models import EchoSummarizer  # noqa: E402
from app.store import Store  # noqa: E402
from db.supabase_rest import SupabaseError  # noqa: E402


class FakeDB:
    """In-memory stand-in for SupabaseREST. Set `.down = True` to simulate an outage."""

    def __init__(self):
        self.rows: dict[str, list[dict]] = {"predictions": [], "experiments": [
            {"id": 1, "run_name": "final_test_fine_tuned", "base_model": "t5-small", "headline_metric": 0.30,
             "ci_low": 0.28, "ci_high": 0.32, "eval_split": "test", "is_served": True},
            {"id": 2, "run_name": "final_test_zero_shot", "base_model": "zero_shot", "headline_metric": 0.12,
             "ci_low": 0.11, "ci_high": 0.13, "eval_split": "test", "is_served": True},
        ]}
        self.down = False

    def _check(self):
        if self.down:
            raise SupabaseError("simulated outage")

    def insert(self, table, row, upsert_on=None):
        self._check()
        row = {**row, "id": len(self.rows[table]) + 1}
        self.rows[table].append(row)
        return [row]

    def select(self, table, params=None):
        self._check()
        rows = list(self.rows.get(table, []))
        if params and params.get("is_served") == "eq.true":
            rows = [r for r in rows if r.get("is_served")]
        if params and params.get("order") == "headline_metric.desc":
            rows.sort(key=lambda r: r["headline_metric"], reverse=True)
        return rows


def make_state(db=None, ready=True):
    settings = Settings(fine_tuned_experiment_id=1, zero_shot_experiment_id=2, load_models_on_startup=False,
                        hash_secret="test-secret", rate_limit_per_minute=10_000)
    st = ServiceState(settings, Store(db))
    if ready:
        st.fine_tuned, st.zero_shot = EchoSummarizer("fine_tuned", 6), EchoSummarizer("zero_shot", 12)
    return st


@pytest.fixture
def fake_db():
    return FakeDB()


@pytest.fixture
def client(fake_db):
    st = make_state(fake_db)
    return TestClient(create_app(st)), st
