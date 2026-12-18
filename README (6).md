# Product 6A: InboxBrief, a fine-tuned e-mail summarizer as a service

AIT-204, Topic 6 · Product 6 "FineTuneFleet" (variant B: short-email summarization from `t5-small`) · Product 6B "FleetDeck" dashboard in [`ui/`](ui/)

> This is the **6A README**. The **6B README** (FleetDeck dashboard and reflection) is [README_6B.md](README_6B.md).

**Team:** Komal Khan (individual submission; sole contributor to every task listed below).

## Deliverables

| Item | Link |
|---|---|
| GitHub repository | https://github.com/KomalKhan776/CST-435-Fine-Tune-Llm |
| Render API (FastAPI) | https://inboxbrief-api.onrender.com · [interactive docs](https://inboxbrief-api.onrender.com/docs) |
| Supabase project reference | `wpsmplltbfrxxjehbxwl` |
| FleetDeck dashboard (6B) | https://xlrj6kx2gni3g2brmvlxn9.streamlit.app · [FleetDeck README and reflection](README_6B.md) |
| Product presentation video | https://www.loom.com/share/8d22b5627f584394afb154a7459bf643 |
| Engineering report | [docs/ENGINEERING_REPORT.md](docs/ENGINEERING_REPORT.md) |
| Model card | [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| CI | [GitHub Actions](https://github.com/KomalKhan776/CST-435-Fine-Tune-Llm/actions) |

## Pitch

A small communications team starts each day with 150 or so short e-mails: schedule changes, vendor updates, requests from other departments. They want a **morning digest with one clear line per e-mail**, so they can see what matters before opening anything. Frontier LLM APIs can write those lines, but every e-mail would then leave the organization and every line would be billed.

**InboxBrief** is a 60-million-parameter `t5-small` fine-tuned on real work e-mails paired with the subject lines their authors wrote. It runs on a single CPU web service, keeps no copy of the e-mails it reads, and records every training run so the choice can be checked and repeated.

**Answer, from the recorded numbers** (details in the [engineering report](docs/ENGINEERING_REPORT.md)):
- **Good enough:** held-out ROUGE-L 0.332 [0.303, 0.358] vs. 0.110 [0.100, 0.119] for zero-shot; paired gain +0.222 [+0.196, +0.246].
- **Faster:** 1071 ms per e-mail on the deployed service. Frontier latency was not measured.
- **Cheaper: not in fees at this volume.** The deployed service runs on Render Standard at $25/month (the PyTorch build needs more than the 512 MB of the free and $7 plans), vs. about $1.85/month for Claude Sonnet 5.5 at 150 e-mails a day and $0.09 for Claude Haiku 5.5. It breaks even with Sonnet above ~2,029 e-mails a day. It wins on privacy at any volume, and the included ONNX build (about 280 MB, not deployed) would fit the free plan.

## Architecture

```
 Training (my laptop GPU)                  Render (FastAPI, ONNX int8)             Supabase (Postgres + RLS)
 ───────────────────────                   ────────────────────────────             ─────────────────────────
 db/load.py ── HF datasets ─────────────────────────────────────────────────────►  documents
 training/baseline.py  ─┐                                                           experiments  ◄── anon SELECT
 training/train.py      ├─ one row per run ────────────────────────────────────►   predictions  (hash only)
 training/evaluate_final.py ─► HF Hub ◄─ scripts/export_onnx.py (int8 ONNX)  ─► build: download           prediction_latency_summary
                                              POST /predict ─────── service key ──►  (view, anon SELECT)
                                              POST /predict_zero_shot
                                              POST /predict_batch
                                              GET  /experiments ◄──────────────────
                                              GET  /healthz /version /metrics
                                                      ▲ HTTPS
                                       FleetDeck (Streamlit Cloud, ui/) ── anon key, GET only ──► Supabase
```

### API

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | `{"text": "...", "include_baseline": false}` → fine-tuned summary, latency, experiment id. Writes one `predictions` row. With `include_baseline: true`, the zero-shot summary is computed and stored in the same row. |
| POST | `/predict_zero_shot` | Zero-shot baseline only. Writes one row with the zero-shot experiment id. |
| POST | `/predict_batch` | Up to 25 e-mails through both models (used by FleetDeck's Cost & Latency tab). |
| GET | `/experiments` | Leaderboard from Supabase, sorted by ROUGE-L, with CIs and a `ci_overlaps_best` flag. |
| GET | `/healthz` | `ok`, `loading` (cold start), `degraded` (logging paused) or `error`. |
| GET | `/version` | Build commit, model ids, quantization, served experiment ids. |
| GET | `/metrics` | Per-endpoint request counts and p50/p95 latency, logging health, 30-day latency from `predictions`, peak memory. |

## Data

- **Corpus:** AESLC, `Yale-LILY/aeslc` on Hugging Face (Zhang & Tetreault, ACL 2019): Enron e-mail bodies with the subject line each author wrote.
- **Cleaning** (`training/data.py`): e-mail addresses, phone numbers and URLs replaced by `[EMAIL]`, `[PHONE]`, `[URL]`; Unicode NFKC and whitespace normalization; `RE:`/`FW:` stripped from subjects; content-free subjects ("Hi", "FYI", ...) dropped; bodies kept at 5 to 250 words and subjects at 1 to 12 words; exact duplicates removed; any validation or test e-mail also present in train removed.
- **Split:** the dataset's official train / validation / test splits, capped at the first 6000 / 600 / 600 kept rows so each run takes minutes. Counts per filter and a content hash are in `data/manifest.json`.
- **Tokenization:** the `t5-small` SentencePiece tokenizer; input `summarize: <body>` truncated at 256 tokens; targets at 24 tokens. Generation uses beam search (4 beams, up to 24 new tokens) for both models.
- **Loading:** `python -m db.load` upserts every row into `documents` on `source_id`, so re-running is safe.

## Experiments

All runs: seed 42, AdamW with linear decay, 5% warm-up, weight decay 0.01, best epoch kept by validation loss. Each writes a row to `experiments` and a JSON copy to `results/experiments/`; Trainer logs are in `logs/trainer/`.

| Run | Configuration | Validation ROUGE-L [95% CI] | Train time (s) |
|---|---|---|---|
| zero-shot `t5-small` | no training | 0.108 | – |
| ft_t5_small_cfg_c_lr0.0005_bs32_ep4 | lr 0.0005, batch 32, 4 epochs | 0.324 [0.298, 0.349] | 132 |
| ft_t5_small_cfg_b_lr0.0003_bs16_ep3 | lr 0.0003, batch 16, 3 epochs | 0.319 [0.293, 0.344] | 177 |
| ft_t5_small_cfg_a_lr0.0001_bs16_ep3 | lr 0.0001, batch 16, 3 epochs | 0.297 [0.270, 0.322] | 160 |

Hardware: NVIDIA GeForce RTX 3070 Ti Laptop GPU; whole sweep about 8 minutes.

**Final test** (600 e-mails, scored once, after choosing on validation):

| Model | ROUGE-1 | ROUGE-L [95% CI] |
|---|---|---|
| Fine-tuned `ft_t5_small_cfg_c_lr0.0005_bs32_ep4` (experiment 5) | 0.339 | 0.332 [0.303, 0.358] |
| Zero-shot `t5-small` (experiment 6) | 0.123 | 0.110 [0.100, 0.119] |
| **Δ fine-tuned − zero-shot (paired bootstrap)** | +0.216 [+0.190, +0.241] | **+0.222** [+0.196, +0.246] |

CIs: percentile bootstrap, 2,000 resamples of the per-e-mail scores. **Serving on 512 MB:** PyTorch alone fills most of Render's free instance, so the service runs both models on ONNX Runtime instead (`app/onnx_t5.py`, exported and int8-quantized by `scripts/export_onnx.py`, with a NumPy beam search checked token-for-token against `transformers.generate`). One model is held in memory at a time and the other is swapped in when needed (about 0.25 s); peak memory is about 280 MB. Served-model ROUGE-L on 200 test e-mails is in `results/onnx_check.json`. The served copy is int8-quantized for CPU; on 100 test e-mails it scores 0.330 vs. 0.341 in full precision (49/100 identical outputs).

## What is persisted, and what is not

| Persisted in Supabase | Never persisted |
|---|---|
| `documents`: the public AESLC corpus after redaction. Not readable with the anon key. | The text of any e-mail sent to the API or the dashboard (not in the database, not in application logs). |
| `experiments`: hyperparameters, metrics, CIs, durations, checkpoint references. Anon-readable. | Sender, recipient or any other identity: the API has no such fields. |
| `predictions`: HMAC-SHA256 of the input (server-side secret), both summaries after redaction, latency, input length, caller tag, serving `experiment_id`. Not readable with the anon key. | Model weights (they live on the Hugging Face Hub and on the Render disk). |

If Supabase is down, the API still answers but returns `logged: false`, keeps the row in a bounded in-memory queue, reports it in `/healthz` and `/metrics`, and writes it when the database returns.

## Running it

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for the full step-by-step. In short:

```bash
pip install -r requirements-train.txt        # after installing CUDA torch
python -m scripts.check_env                   # keys and permissions OK?
python -m db.load                            # data -> Supabase documents
python -m training.baseline                  # zero-shot row
python -m training.train                     # three Trainer runs
python -m training.evaluate_final --push-to-hub <hf-user>/inboxbrief-t5-small
python -m pytest -q -rs                      # tests
```

## Tests

| File | Covers |
|---|---|
| `tests/test_schema.py` | `/predict` request and response schema; 422 on bad input; 503 (not a fake answer) during cold start; non-English warning |
| `tests/test_regression.py` | Frozen preprocessing and hashing; frozen reference e-mails reproduce frozen summaries (with the model) |
| `tests/test_behavioral.py` | Fine-tuned strictly beats zero-shot on held-out test, with the paired CI above zero |
| `tests/test_supabase.py` | Each `/predict` writes a row joined to an `experiments` row (in memory and live); outage path; anon key cannot read predictions |

## Individual contribution (Komal Khan)

I was the only team member and was responsible for every task below. AI assistance (Claude) was used to scaffold code and draft documents; I ran all training, deployment and testing myself and checked every number against the experiment store.
- Chose variant B and wrote the customer pitch.
- Wrote the SQL migration (three tables, a summary view, row-level security) and applied it to Supabase.
- Prepared and cleaned the AESLC data and loaded it into `documents` with `db/load.py`.
- Ran the zero-shot baseline and recorded it as an experiments row.
- Ran three fine-tuning configurations with the Trainer API, kept the best checkpoint, and logged every run.
- Evaluated on held-out test with ROUGE-1/ROUGE-L, Δ vs. baseline and 95% bootstrap CIs.
- Built the FastAPI service (7 endpoints), the logging with outage handling, and int8 serving.
- Wrote the pytest suite and the CI workflow.
- Deployed to Render and Supabase.
- Built and deployed the FleetDeck dashboard (6B).
- Wrote the engineering report, model card and reflections, and recorded the video.

**All project tasks:** (1) fork template and choose variant, (2) SQL migration, (3) dataset and loader, (4) zero-shot baseline, (5) three-configuration fine-tuning, (6) evaluation with Δ and CI, (7) FastAPI endpoints, (8) pytest tests, (9) Render and Supabase deployment, (10) engineering report, (11) presentation video, (12) FleetDeck dashboard.
