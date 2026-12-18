"""Step 6: final held-out evaluation, delta vs. zero-shot, publishing the served model.

  * Scores the best checkpoint and the zero-shot baseline on the untouched test split.
  * Reports ROUGE-1 / ROUGE-2 / ROUGE-L, a 95% bootstrap CI on ROUGE-L for each model,
    and a paired-bootstrap 95% CI on the ROUGE-L difference.
  * Checks that the int8 CPU copy served on Render matches the GPU model on 100 test e-mails.
  * Writes two `experiments` rows (kind='final_test') and marks them as served.
  * Freezes reference outputs for the regression test.
  * Optionally pushes the checkpoint to the Hugging Face Hub so Render can download it.

    python -m training.evaluate_final --push-to-hub <your-hf-username>/inboxbrief-t5-small
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from transformers import AutoTokenizer, T5ForConditionalGeneration

from app.models import T5Summarizer
from training.common import BASE_MODEL, CHECKPOINT_DIR, RESULTS_DIR, Timer, device, generate, record_experiment
from training.data import read_split
from training.metrics import bootstrap_ci, paired_bootstrap_delta, per_example_rouge, summarize

REFERENCE_FIXTURE = "tests/fixtures/reference_cases.json"


def score(model_path: str, tok, rows):
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device())
    with Timer() as t:
        preds = generate(model, tok, [r["text"] for r in rows])
    per_ex = per_example_rouge(preds, [r["label_or_summary"] for r in rows])
    return preds, per_ex, t.seconds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-to-hub", metavar="USER/REPO", help="Hugging Face model repo to publish the best checkpoint to")
    args = ap.parse_args()

    best_info = json.loads((RESULTS_DIR / "best_run.json").read_text(encoding="utf-8"))
    best_dir = str(CHECKPOINT_DIR / "best")
    test = read_split("test")
    refs = [r["label_or_summary"] for r in test]
    tok = AutoTokenizer.from_pretrained(best_dir)

    ft_preds, ft_ex, ft_s = score(best_dir, tok, test)
    zs_preds, zs_ex, zs_s = score(BASE_MODEL, tok, test)
    ft_m, zs_m = summarize(ft_ex), summarize(zs_ex)
    ft_ci, zs_ci = bootstrap_ci(ft_ex["rougeL"]), bootstrap_ci(zs_ex["rougeL"])
    delta = {k: paired_bootstrap_delta(ft_ex[k], zs_ex[k]) for k in ("rouge1", "rougeL")}

    # int8 CPU copy (what Render serves) vs. the full-precision model, on 100 test e-mails.
    sub = test[:100]
    served = T5Summarizer("fine_tuned", best_dir, quantize="int8").load()
    int8_out = served.summarize([r["text"] for r in sub])
    int8_preds = [s.text for s in int8_out]
    int8_ex = per_example_rouge(int8_preds, [r["label_or_summary"] for r in sub])
    int8_check = {
        "n": len(sub),
        "rougeL_fp32": float(ft_ex["rougeL"][:100].mean()),
        "rougeL_int8": float(int8_ex["rougeL"].mean()),
        "identical_outputs": int(sum(a == b for a, b in zip(int8_preds, ft_preds[:100]))),
        "mean_cpu_latency_ms": float(np.mean([s.latency_ms for s in int8_out])),
    }

    checkpoint_ref = best_dir
    if args.push_to_hub:
        model = T5ForConditionalGeneration.from_pretrained(best_dir)
        commit = model.push_to_hub(args.push_to_hub, commit_message=f"InboxBrief best run {best_info['run_name']}")
        tok.push_to_hub(args.push_to_hub)
        checkpoint_ref = f"hf://{args.push_to_hub}@{getattr(commit, 'oid', 'main')}"

    # Only the rows written here are served; clear any older flag first.
    if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY"):
        from db.supabase_rest import SupabaseREST
        SupabaseREST.from_env().update("experiments", {"is_served": "true"}, {"is_served": False})

    ft_row = record_experiment({
        "run_name": "final_test_fine_tuned", "base_model": BASE_MODEL,
        "lr": None, "batch_size": None, "epochs": None,
        "headline_metric": ft_m["rougeL"], "headline_metric_name": "rougeL",
        "ci_low": ft_ci[0], "ci_high": ft_ci[1], **ft_m,
        "eval_split": "test", "n_eval": len(test), "duration_seconds": round(ft_s, 2),
        "checkpoint_path": checkpoint_ref, "kind": "final_test", "is_served": True,
        "extra": {"source_run": best_info["run_name"], "delta_vs_zero_shot": delta, "int8_check": int8_check},
    })
    zs_row = record_experiment({
        "run_name": "final_test_zero_shot", "base_model": "zero_shot",
        "lr": None, "batch_size": None, "epochs": 0,
        "headline_metric": zs_m["rougeL"], "headline_metric_name": "rougeL",
        "ci_low": zs_ci[0], "ci_high": zs_ci[1], **zs_m,
        "eval_split": "test", "n_eval": len(test), "duration_seconds": round(zs_s, 2),
        "checkpoint_path": BASE_MODEL, "kind": "final_test", "is_served": True,
        "extra": {"prompt_prefix": "summarize: "},
    })

    # Copy the training-run hyperparameters onto the served row for the leaderboard.
    src = json.loads((RESULTS_DIR / "experiments" / f"{best_info['run_name']}.json").read_text(encoding="utf-8"))
    if "id" in ft_row and os.environ.get("SUPABASE_URL"):
        from db.supabase_rest import SupabaseREST
        SupabaseREST.from_env().update("experiments", {"id": ft_row["id"]},
                                       {"lr": src["lr"], "batch_size": src["batch_size"], "epochs": src["epochs"]})

    final = {
        "best_run": best_info["run_name"], "n_test": len(test),
        "fine_tuned": {**ft_m, "rougeL_ci": ft_ci}, "zero_shot": {**zs_m, "rougeL_ci": zs_ci},
        "delta": delta, "int8_check": int8_check,
        "experiment_ids": {"fine_tuned": ft_row.get("id"), "zero_shot": zs_row.get("id")},
        "per_example_rougeL": {"source_id": [r["source_id"] for r in test],
                               "fine_tuned": [round(float(x), 5) for x in ft_ex["rougeL"]],
                               "zero_shot": [round(float(x), 5) for x in zs_ex["rougeL"]]},
    }
    (RESULTS_DIR / "final_eval.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (RESULTS_DIR / "predictions").mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "predictions" / "test_side_by_side.jsonl", "w", encoding="utf-8") as f:
        for r, a, b in zip(test, ft_preds, zs_preds):
            f.write(json.dumps({"source_id": r["source_id"], "reference": r["label_or_summary"],
                                "fine_tuned": a, "zero_shot": b}) + "\n")

    # Frozen reference cases for tests/test_regression.py (outputs of the served int8 model).
    cases = [{"text": r["text"], "expected": p} for r, p in zip(sub[:5], int8_preds[:5])]
    with open(REFERENCE_FIXTURE, "w", encoding="utf-8") as f:
        json.dump({"model": best_info["run_name"], "quantize": "int8", "cases": cases}, f, indent=2)

    print(json.dumps({k: final[k] for k in ("best_run", "fine_tuned", "zero_shot", "delta", "int8_check", "experiment_ids")}, indent=2))
    print("\nRender environment values:")
    print(f"  FINE_TUNED_MODEL={args.push_to_hub or best_dir}")
    print(f"  FINE_TUNED_EXPERIMENT_ID={ft_row.get('id')}")
    print(f"  ZERO_SHOT_EXPERIMENT_ID={zs_row.get('id')}")


if __name__ == "__main__":
    main()
