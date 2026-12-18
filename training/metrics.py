"""ROUGE scoring and bootstrap confidence intervals.

`rouge_score` is used directly (not `evaluate.load("rouge")`, which downloads a
metric script at run time). Scores are per-example F1 values; the corpus score is
their mean, so the bootstrap resamples examples and recomputes that mean.
"""
from __future__ import annotations

import numpy as np
from rouge_score import rouge_scorer

_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def per_example_rouge(preds: list[str], refs: list[str]) -> dict[str, np.ndarray]:
    out = {"rouge1": [], "rouge2": [], "rougeL": []}
    for p, r in zip(preds, refs, strict=True):
        s = _SCORER.score(r, p)
        for k in out:
            out[k].append(s[k].fmeasure)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def summarize(per_ex: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(v.mean()) for k, v in per_ex.items()}


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of per-example scores."""
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_delta(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    """Mean(a) - mean(b) on the same examples, with a 95% CI from resampling pairs."""
    diff = a - b
    lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    p_not_better = float((diff[idx].mean(axis=1) <= 0).mean())
    return {"delta": float(diff.mean()), "ci_low": lo, "ci_high": hi, "p_not_better": p_not_better}
