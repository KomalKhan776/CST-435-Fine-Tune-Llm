"""Supabase: every /predict call writes a predictions row joined to an experiments row.

Offline tests use an in-memory store (happy path and outage path). The live test runs
when SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are set (locally from .env, in CI from
repository secrets) and checks the join in the real database.
"""
import os

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.store import Store
from tests.conftest import make_state

EMAIL = "Reminder: the gas desk offsite is moved to Friday. Please confirm your seat by Wednesday."


def test_predict_writes_row_linked_to_served_experiment(client, fake_db):
    c, _ = client
    body = c.post("/predict", json={"text": EMAIL, "include_baseline": True, "client": "pytest"}).json()
    assert body["logged"] is True
    row = fake_db.rows["predictions"][-1]
    exp_ids = {e["id"] for e in fake_db.rows["experiments"]}
    assert row["served_by_experiment_id"] in exp_ids
    assert row["request_hash"] == body["request_hash"]
    assert row["fine_tuned_output"] == body["fine_tuned"]["summary"]
    assert row["zero_shot_output"] == body["zero_shot"]["summary"]
    assert EMAIL not in str(row)  # the input text itself is never stored


def test_outage_keeps_serving_flags_unlogged_and_recovers(client, fake_db):
    c, st = client
    fake_db.down = True
    r = c.post("/predict", json={"text": EMAIL})
    assert r.status_code == 200 and r.json()["logged"] is False
    assert c.get("/healthz").json()["status"] == "degraded"
    assert c.get("/metrics").json()["logging"]["outbox_pending"] == 1
    assert c.get("/experiments").status_code == 503
    fake_db.down = False
    st.store._lb_cache = None
    assert c.post("/predict", json={"text": EMAIL + " Thanks"}).json()["logged"] is True
    assert len(fake_db.rows["predictions"]) == 2  # queued row flushed
    assert c.get("/healthz").json()["status"] == "ok"


def test_leaderboard_flags_overlapping_intervals(client, fake_db):
    c, _ = client
    fake_db.rows["experiments"].append({"id": 3, "run_name": "close_second", "base_model": "t5-small",
                                        "headline_metric": 0.295, "ci_low": 0.27, "ci_high": 0.31, "eval_split": "test"})
    rows = {r["run_name"]: r for r in c.get("/experiments").json()["experiments"]}
    assert rows["close_second"]["ci_overlaps_best"] is True
    assert rows["final_test_zero_shot"]["ci_overlaps_best"] is False


live = pytest.mark.skipif(not (os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")),
                          reason="Supabase credentials not set")


@live
def test_live_predict_row_joins_experiments():
    from db.supabase_rest import SupabaseREST

    db = SupabaseREST.from_env()
    st = make_state(None)
    st.store = Store(db)
    served = st.store.served_experiment_ids()
    assert "fine_tuned" in served, "run training/evaluate_final.py so a served experiment exists"
    st.ft_exp_id, st.zs_exp_id = served["fine_tuned"], served.get("zero_shot")
    c = TestClient(create_app(st))
    body = c.post("/predict", json={"text": EMAIL + f" ref {os.getpid()}", "client": "pytest"}).json()
    assert body["logged"] is True
    rows = db.select("predictions", {"select": "id,request_hash,served_by_experiment_id,experiments(id,run_name,base_model)",
                                     "id": f"eq.{body['prediction_id']}"})
    assert len(rows) == 1
    assert rows[0]["request_hash"] == body["request_hash"]
    assert rows[0]["experiments"]["id"] == served["fine_tuned"]
    assert rows[0]["experiments"]["base_model"] != "zero_shot"


@live
def test_live_anon_key_cannot_read_predictions():
    from db.supabase_rest import SupabaseREST

    anon = os.environ.get("SUPABASE_ANON_KEY")
    if not anon:
        pytest.skip("SUPABASE_ANON_KEY not set")
    from db.supabase_rest import SupabaseError

    db = SupabaseREST(os.environ["SUPABASE_URL"], anon)
    # With the table privilege revoked, PostgREST refuses outright (401/403, code 42501);
    # with only RLS it would return zero rows. Either way the anon key sees no predictions.
    try:
        rows = db.select("predictions", {"select": "id", "limit": "1"})
    except SupabaseError as exc:
        assert "42501" in str(exc) or "401" in str(exc) or "403" in str(exc), exc
    else:
        assert rows == []
    assert len(db.select("experiments", {"select": "id", "limit": "1"})) >= 1
