"""Behavioral: the fine-tuned model strictly outperforms the zero-shot baseline on held-out data.

1. results/final_eval.json (committed by training/evaluate_final.py) holds per-example
   ROUGE-L on the full test split for both models. The fine-tuned mean must be strictly
   higher, and the paired-bootstrap 95% CI on the difference must exclude zero.
2. With RUN_MODEL_TESTS=1, both models are re-run live on 50 held-out test e-mails.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from training.metrics import paired_bootstrap_delta

FINAL = Path("results/final_eval.json")


@pytest.mark.skipif(not FINAL.exists(), reason="results/final_eval.json not produced yet")
def test_recorded_test_scores_fine_tuned_beats_zero_shot():
    d = json.loads(FINAL.read_text(encoding="utf-8"))["per_example_rougeL"]
    ft, zs = np.array(d["fine_tuned"]), np.array(d["zero_shot"])
    assert len(ft) == len(zs) >= 500
    assert ft.mean() > zs.mean()
    delta = paired_bootstrap_delta(ft, zs)
    assert delta["ci_low"] > 0, delta


@pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 with the model available")
def test_live_models_on_held_out_sample():
    from app.models import T5Summarizer
    from training.data import read_split
    from training.metrics import per_example_rouge

    rows = read_split("test")[:50]
    ft = T5Summarizer("fine_tuned", os.environ.get("FINE_TUNED_MODEL", "checkpoints/best")).load()
    zs = T5Summarizer("zero_shot", os.environ.get("ZERO_SHOT_MODEL", "t5-small"), tokenizer=ft.tokenizer).load()
    texts, refs = [r["text"] for r in rows], [r["label_or_summary"] for r in rows]
    ft_r = per_example_rouge([s.text for s in ft.summarize(texts)], refs)["rougeL"].mean()
    zs_r = per_example_rouge([s.text for s in zs.summarize(texts)], refs)["rougeL"].mean()
    assert ft_r > zs_r, (ft_r, zs_r)
