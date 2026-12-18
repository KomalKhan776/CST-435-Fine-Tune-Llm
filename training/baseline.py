"""Step 4: zero-shot baseline. t5-small with its pre-training "summarize:" prefix, no fine-tuning.

    python -m training.baseline
"""
from __future__ import annotations

import json

import numpy as np
from transformers import AutoTokenizer, T5ForConditionalGeneration

from training.common import BASE_MODEL, RESULTS_DIR, Timer, device, generate, record_experiment
from training.data import read_split
from training.metrics import bootstrap_ci, per_example_rouge, summarize


RUN_NAME = "zero_shot_t5_small_validation"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run even if a saved result exists")
    args = ap.parse_args()
    local = RESULTS_DIR / "experiments" / f"{RUN_NAME}.json"
    if local.exists() and not args.force:
        print("baseline already computed; publishing the saved result (use --force to re-run)")
        record_experiment(json.loads(local.read_text(encoding="utf-8")))
        return
    val = read_split("validation")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = T5ForConditionalGeneration.from_pretrained(BASE_MODEL).to(device())
    with Timer() as t:
        preds = generate(model, tok, [r["text"] for r in val])
    per_ex = per_example_rouge(preds, [r["label_or_summary"] for r in val])
    m = summarize(per_ex)
    lo, hi = bootstrap_ci(per_ex["rougeL"])
    row = {
        "run_name": RUN_NAME,
        "base_model": "zero_shot",
        "lr": None, "batch_size": None, "epochs": 0,
        "headline_metric": m["rougeL"], "headline_metric_name": "rougeL",
        "ci_low": lo, "ci_high": hi, **m,
        "eval_split": "validation", "n_eval": len(val),
        "duration_seconds": round(t.seconds, 2),  # inference time: there is no training
        "checkpoint_path": BASE_MODEL,
        "kind": "zero_shot",
        "extra": {"prompt_prefix": "summarize: ", "note": "no fine-tuning; inference time only", "device": device()},
    }
    record_experiment(row)
    out = RESULTS_DIR / "predictions" / "zero_shot_validation.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r, p, s in zip(val, preds, per_ex["rougeL"]):
            f.write(json.dumps({"source_id": r["source_id"], "pred": p, "ref": r["label_or_summary"], "rougeL": round(float(s), 4)}) + "\n")
    print(json.dumps({k: round(v, 4) for k, v in m.items()}), f"95% CI [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
