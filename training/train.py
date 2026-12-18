"""Step 5: fine-tune t5-small with the Hugging Face Trainer API over three configurations.

Each configuration is trained on the train split, scored on the validation split with
beam-search ROUGE, and recorded as one `experiments` row. The run with the best
validation ROUGE-L is copied to checkpoints/best.

    python -m training.train                 # all three configurations
    python -m training.train --only cfg_b    # one configuration
"""
from __future__ import annotations

import argparse
import json
import shutil

import torch
from datasets import Dataset
from transformers import (AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          T5ForConditionalGeneration, set_seed)

from app.text_utils import TASK_PREFIX
from training.common import (BASE_MODEL, CHECKPOINT_DIR, MAX_SOURCE_TOKENS, MAX_TARGET_TOKENS, RESULTS_DIR, SEED,
                             Timer, device, generate, record_experiment)
from training.data import read_split
from training.metrics import bootstrap_ci, per_example_rouge, summarize

# Pre-registered before any run: vary learning rate, batch size and epochs.
CONFIGS = {
    "cfg_a": {"lr": 1e-4, "batch_size": 16, "epochs": 3},
    "cfg_b": {"lr": 3e-4, "batch_size": 16, "epochs": 3},
    "cfg_c": {"lr": 5e-4, "batch_size": 32, "epochs": 4},
}


def tokenize(tok, rows: list[dict]) -> Dataset:
    ds = Dataset.from_list([{"text": r["text"], "summary": r["label_or_summary"]} for r in rows])

    def _map(batch):
        enc = tok([TASK_PREFIX + t for t in batch["text"]], max_length=MAX_SOURCE_TOKENS, truncation=True)
        enc["labels"] = tok(text_target=batch["summary"], max_length=MAX_TARGET_TOKENS, truncation=True)["input_ids"]
        return enc

    return ds.map(_map, batched=True, remove_columns=["text", "summary"])


def run_name_for(name: str, cfg: dict) -> str:
    return f"ft_t5_small_{name}_lr{cfg['lr']:g}_bs{cfg['batch_size']}_ep{cfg['epochs']}"


def check_tied_weights(model) -> None:
    """t5-small shares one embedding matrix between encoder, decoder and output layer.
    Checkpoints store it once (as `shared.weight`), which is why reloading the best epoch
    reports the three aliases as "missing keys". Re-tie and prove they point at the
    trained matrix, so nothing is left at random initialisation."""
    model.tie_weights()
    shared = model.shared.weight
    assert model.encoder.embed_tokens.weight.data_ptr() == shared.data_ptr()
    assert model.decoder.embed_tokens.weight.data_ptr() == shared.data_ptr()
    if model.config.tie_word_embeddings:
        assert model.lm_head.weight.data_ptr() == shared.data_ptr()


def check_saved_checkpoint(final_dir, model) -> None:
    """Reload the saved checkpoint and confirm it holds the same trained weights."""
    reloaded = T5ForConditionalGeneration.from_pretrained(str(final_dir))
    check_tied_weights(reloaded)
    a, b = model.shared.weight.detach().float().cpu(), reloaded.shared.weight.detach().float().cpu()
    assert torch.allclose(a, b, atol=1e-2), "saved embeddings differ from the trained ones"
    assert torch.allclose(model.lm_head.weight.detach().float().cpu(), reloaded.lm_head.weight.detach().float().cpu(), atol=1e-2)


def run(name: str, cfg: dict, train_rows, val_rows, tok, force: bool = False) -> dict:
    set_seed(SEED)
    run_name = run_name_for(name, cfg)
    out_dir = CHECKPOINT_DIR / run_name
    local = RESULTS_DIR / "experiments" / f"{run_name}.json"
    if not force and local.exists() and (out_dir / "final" / "config.json").exists():
        print(f"{run_name}: already trained; publishing the saved result instead of training again (use --force to retrain)")
        return record_experiment(json.loads(local.read_text(encoding="utf-8")))
    model = T5ForConditionalGeneration.from_pretrained(BASE_MODEL)
    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir / "trainer"),
        learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=64,
        num_train_epochs=cfg["epochs"],
        weight_decay=0.01,
        warmup_ratio=0.05,
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,      # keeps the epoch with the lowest validation loss
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=25,
        seed=SEED,
        report_to=[],
        fp16=False,  # t5 overflows in fp16
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args,
        train_dataset=tokenize(tok, train_rows), eval_dataset=tokenize(tok, val_rows),
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
        processing_class=tok,
    )
    with Timer() as t:
        trainer.train()

    final_model = trainer.model.float()
    check_tied_weights(final_model)
    preds = generate(final_model, tok, [r["text"] for r in val_rows])
    per_ex = per_example_rouge(preds, [r["label_or_summary"] for r in val_rows])
    m = summarize(per_ex)
    lo, hi = bootstrap_ci(per_ex["rougeL"])

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))
    check_saved_checkpoint(final_dir, final_model)
    shutil.rmtree(out_dir / "trainer", ignore_errors=True)  # keep only the best (loaded) weights

    log_path = RESULTS_DIR.parent / "logs" / "trainer" / f"{run_name}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps({"config": cfg, "log_history": trainer.state.log_history}, indent=2), encoding="utf-8")

    row = {
        "run_name": run_name, "base_model": BASE_MODEL,
        "lr": cfg["lr"], "batch_size": cfg["batch_size"], "epochs": cfg["epochs"],
        "headline_metric": m["rougeL"], "headline_metric_name": "rougeL",
        "ci_low": lo, "ci_high": hi, **m,
        "eval_split": "validation", "n_eval": len(val_rows),
        "duration_seconds": round(t.seconds, 2),
        "checkpoint_path": str(final_dir),
        "kind": "sweep",
        "extra": {"device": device(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "best_epoch_by_val_loss": trainer.state.best_model_checkpoint,
                  "best_val_loss": trainer.state.best_metric, "train_rows": len(train_rows), "seed": SEED,
                  "tied_weights_checked": True},
    }
    record_experiment(row)
    print(f"{run_name}: rougeL={m['rougeL']:.4f} [{lo:.4f}, {hi:.4f}] in {t.seconds:.0f}s")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(CONFIGS))
    ap.add_argument("--force", action="store_true", help="retrain runs that already finished")
    args = ap.parse_args()
    print(f"device: {device()}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " -- no GPU found"))

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    train_rows, val_rows = read_split("train"), read_split("validation")
    names = [args.only] if args.only else list(CONFIGS)
    rows = [run(n, CONFIGS[n], train_rows, val_rows, tok, force=args.force) for n in names]

    # Choose the best of every sweep result saved so far (also covers --only runs).
    all_rows = [json.loads(p.read_text(encoding="utf-8")) for p in (RESULTS_DIR / "experiments").glob("ft_t5_small_*.json")
                if (CHECKPOINT_DIR / p.stem / "final" / "config.json").exists()]
    best = max(all_rows or rows, key=lambda r: r["headline_metric"])
    dest = CHECKPOINT_DIR / "best"
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(best["checkpoint_path"], dest)
    best_info = {"run_name": best["run_name"], "checkpoint": str(dest), "val_rougeL": best["headline_metric"]}
    (RESULTS_DIR / "best_run.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
    print(f"best: {best['run_name']} (val rougeL {best['headline_metric']:.4f}) -> {dest}")


if __name__ == "__main__":
    main()
