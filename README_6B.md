# Product 6B: FleetDeck, the InboxBrief dashboard

**Author:** Komal Khan

| Deliverable | Link |
|---|---|
| GitHub (fork or branch with `ui/`) | https://github.com/KomalKhan776/CST-435-Fine-Tune-Llm |
| Streamlit Community Cloud app | https://xlrj6kx2gni3g2brmvlxn9.streamlit.app |
| Render API this dashboard targets | https://inboxbrief-api.onrender.com |
| Supabase project reference | `wpsmplltbfrxxjehbxwl` |
| FleetDeck demo video | https://www.loom.com/share/8d22b5627f584394afb154a7459bf643 |
| Team repository and service | This dashboard targets my own Product 6 repository (https://github.com/KomalKhan776/CST-435-Fine-Tune-Llm) and its Render service (https://inboxbrief-api.onrender.com). |

## What it shows

| Tab | What the customer gets |
|---|---|
| Concepts | LaTeX for masked LM, causal LM, span corruption and contrastive pre-training, a task-suitability matrix, and an honest list of when a large zero-shot model would beat this one. |
| Try It | Paste an e-mail; the fine-tuned and zero-shot one-liners appear side by side, each with its server-side latency, and the predictions row number that logged the call. |
| Experiment Leaderboard | The `experiments` table read live with the anon key, sortable, with the 95% bootstrap CI beside every ROUGE-L, an interval chart, and a plain warning when runs are not distinguishable. |
| Cost & Latency | Posts a fixed 10-e-mail batch to `/predict_batch`, reports server-side latency, shows 30-day latency from `predictions`, and compares monthly cost with frontier APIs. Every assumption is an editable input on the same screen. |
| Model Card | The served experiment rows (live) and the model card: intended use, training data, limitations, foreseeable misuse. |

## Secrets and the tier boundary

- Secrets are read with `st.secrets`: `API_BASE_URL`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`. Locally they live in `ui/.streamlit/secrets.toml` (git-ignored); on Streamlit Cloud in the app's Secrets manager. No key is committed (see `.gitignore` and `ui/.streamlit/secrets.toml.example`).
- The Supabase **service-role key never appears in this tier.** Row-level security lets the anon key `SELECT` from `experiments` and the aggregate `prediction_latency_summary` view only; it cannot read raw `predictions` or `documents`, and cannot write anything (verified by `tests/test_supabase.py::test_live_anon_key_cannot_read_predictions`).
- **No model weights load here.** `ui/requirements.txt` contains only `streamlit`, `httpx`, `pandas` and `altair`: no `torch`, no `transformers`. Every prediction crosses the network to FastAPI (`ui/backend.py`).
- **No SQL writes happen here.** `ui/backend.py` sends only `GET` requests to Supabase. Every `predictions` row is written by the API on Render with the service-role key.

## Failing honestly

- The sidebar checks `/healthz` every 20 seconds and shows one of: ready, degraded (logging paused), **waking up** (Render cold start or models loading), or **unreachable** (connection refused, DNS, model load failed).
- A cold start is detected by a timeout, a 502/504 from Render, or the API's own `503 models_loading`. The dashboard says so, polls `/healthz` for up to two minutes, and retries automatically once the service answers, with no page reload.
- An outage is reported as an outage with the reason, not as a cold start.
- A failed request clears the previous result first, so an old summary is never shown as if it were the answer to the new input. Every live result shows the time it arrived and its predictions row id.

## Deployment reflection

**The customer's question.** Good enough and private, but not cheaper in fees at this volume: on the held-out test e-mails the fine-tuned model scores ROUGE-L 0.332 [0.303, 0.358] against 0.110 for zero-shot, a paired gain of +0.222 [+0.196, +0.246], and it answers in about 1071 ms per e-mail on the deployed service. At 150 e-mails a day its Render Standard plan costs $25 a month, against about $1.85 for Claude Sonnet 5.5 and $0.09 for Claude Haiku 5.5, so it only saves money above about 2,029 e-mails a day.

**Presentation choice.** The leaderboard draws every run as an interval, with the best run's interval shaded, rather than as a bar chart of point scores. Bars would make a 0.005 gap look like a winner. Intervals make it obvious when two configurations cannot be told apart, which is less impressive but true.

**Worldview reflection.** I was tempted to leave Claude Haiku's monthly cost off the Cost tab, because at $0.09 a month it is a small fraction of my $25 hosting and weakens the "cheaper" story. Jesus asks in Luke 14:28 who would build a tower without first counting the cost. A dashboard that counts only the costs that flatter its builder has not counted the cost at all, so the number stays, next to the privacy reason that still makes the small model worth choosing.
