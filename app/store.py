"""Supabase access for the API: prediction logging with an outage buffer, and the leaderboard."""
from __future__ import annotations

import threading
import time
from collections import deque

from db.supabase_rest import SupabaseError, SupabaseREST

LEADERBOARD_COLUMNS = (
    "id,run_name,base_model,lr,batch_size,epochs,headline_metric,headline_metric_name,"
    "ci_low,ci_high,rouge1,rouge2,rougel,eval_split,n_eval,duration_seconds,checkpoint_path,"
    "kind,is_served,extra,created_at"
)


class Store:
    """Wraps SupabaseREST.

    If a prediction row cannot be written (Supabase down, network error) the
    prediction is still returned to the caller with `logged=false`, and the row is
    kept in a bounded in-memory outbox that is flushed on the next successful write.
    This keeps the product usable during a database outage while making the gap
    visible in the response and in /metrics, instead of hiding it.
    """

    def __init__(self, db: SupabaseREST | None, outbox_size: int = 500):
        self.db = db
        self.outbox: deque[dict] = deque(maxlen=outbox_size)
        self.write_failures = 0
        self.rows_written = 0
        self._lock = threading.Lock()
        self._lb_cache: tuple[float, list[dict]] | None = None

    @property
    def configured(self) -> bool:
        return self.db is not None

    def log_prediction(self, row: dict) -> tuple[bool, int | None]:
        if self.db is None:
            self.outbox.append(row)
            return False, None
        with self._lock:
            try:
                saved = self.db.insert("predictions", row)
                self.rows_written += 1
                self._flush_outbox()
                return True, saved[0]["id"] if saved else None
            except SupabaseError:
                self.write_failures += 1
                self.outbox.append(row)
                return False, None

    def _flush_outbox(self) -> None:
        while self.outbox:
            row = self.outbox[0]
            self.db.insert("predictions", row)  # raises -> caller handles; row stays queued
            self.outbox.popleft()
            self.rows_written += 1

    def served_experiment_ids(self) -> dict[str, int]:
        """{'fine_tuned': id, 'zero_shot': id} from rows marked is_served."""
        if self.db is None:
            return {}
        rows = self.db.select("experiments", {"select": "id,base_model", "is_served": "eq.true"})
        out: dict[str, int] = {}
        for r in rows:
            out["zero_shot" if r["base_model"] == "zero_shot" else "fine_tuned"] = r["id"]
        return out

    def experiment(self, exp_id: int) -> dict | None:
        if self.db is None:
            return None
        rows = self.db.select("experiments", {"select": LEADERBOARD_COLUMNS, "id": f"eq.{exp_id}"})
        return rows[0] if rows else None

    def leaderboard(self, ttl: float = 30.0) -> list[dict]:
        if self.db is None:
            raise SupabaseError("Supabase is not configured")
        now = time.monotonic()
        if self._lb_cache and now - self._lb_cache[0] < ttl:
            return self._lb_cache[1]
        rows = self.db.select("experiments", {"select": LEADERBOARD_COLUMNS, "order": "headline_metric.desc"})
        self._lb_cache = (now, rows)
        return rows

    def latency_summary(self) -> list[dict]:
        if self.db is None:
            return []
        return self.db.select("prediction_latency_summary", {"select": "*"})
