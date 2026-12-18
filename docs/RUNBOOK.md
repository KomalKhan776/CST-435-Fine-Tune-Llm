# Runbook: from this repo to a deployed product (about 3 to 4 hours)

Commands are for **Windows PowerShell**, run inside the repo folder. Never paste keys through a chat app: copy each one with the copy button in the Supabase dashboard and paste it straight into a file in Notepad. That avoids the hidden characters that break keys.

## 1. GitHub (10 min)
1. Fork the course's Three-Cloud Product Template on GitHub.
2. Copy everything from this folder into your fork (keep the template's files unless these replace them), then commit and push.

## 2. Supabase (15 min)
1. Create a free project at supabase.com. Note the **project reference** (the `xxxx` in `https://xxxx.supabase.co`).
2. SQL Editor → New query → paste the whole of `supabase/migrations/0001_inboxbrief_schema.sql` → Run. It is safe to run again on a project where you already ran an older version; it now also grants the table permissions new projects need.
3. Create your `.env` file and open it in Notepad:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
4. In Supabase, Project Settings → API keys: copy the **Project URL**, the **anon / publishable** key and the **service_role / secret** key one at a time with the copy button, and paste each after its `=` in Notepad (no quotes, no spaces). Set `REQUEST_HASH_SECRET` to any long random string. Save with File → Save (encoding **UTF-8**).

## 3. Laptop GPU setup (15 min)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-train.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m scripts.check_env
```
- If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.
- The torch check must print `True` and your GPU name. If it prints `False`, your NVIDIA driver is older than CUDA 12.4: reinstall torch with `cu121` or `cu118` in place of `cu124`.
- `check_env` must end with **All good.** It checks every key, that the service key can read all three tables, and that the anon key can read only what the dashboard needs. If it says permission denied, run the migration again (step 2.2).

Create a free Hugging Face account, make a **write** token (Settings → Access Tokens), then run `huggingface-cli login` and paste the token when asked (the paste is invisible; press Enter once).

## 4. Data, baseline, training, evaluation (about 45 min, mostly waiting)
```powershell
python -m db.load
python -m training.baseline
python -m training.train
python -m training.evaluate_final --push-to-hub <your-hf-username>/inboxbrief-t5-small
```
`db.load` downloads AESLC and fills `documents`; the baseline takes a few minutes; each of the three training runs takes about 5 to 10 minutes on a laptop GPU. The last command prints three values for Render: `FINE_TUNED_MODEL`, `FINE_TUNED_EXPERIMENT_ID`, `ZERO_SHOT_EXPERIMENT_ID`. Keep them.

Then run the tests with the real model and database:
```powershell
$env:RUN_MODEL_TESTS = "1"
python -m pytest -q -rs
```
All tests should pass. Commit `results/`, `logs/`, `data/manifest.json` and `tests/fixtures/` (not `checkpoints/`, not `.env`) and push.

In GitHub → Settings → Secrets and variables → Actions, add `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` and `SUPABASE_ANON_KEY` so CI also runs the live database tests. Copy each value from your `.env` in Notepad, not from chat.

## 5. Render (20 min)
1. render.com → New → Blueprint → pick your repo. It reads `render.yaml`.
2. Fill in the variables it asks for: `FINE_TUNED_MODEL`, the two experiment ids, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`.
3. Wait for the build (it downloads and quantizes both models; about 5 to 10 minutes).
4. Open `https://<service>.onrender.com/healthz`. It says `loading` for up to a minute after each start, then `ok`. Try `/docs` and send one `/predict`.
5. If the logs show the instance ran out of memory, change the plan to **Starter** ($7/month) and redeploy; say so in the report.

## 6. Fill in the numbers (10 min)
```powershell
python -m scripts.fill_numbers --api https://<service>.onrender.com
```
This writes your real results into the README, report, model card and FleetDeck README. Then replace the remaining link placeholders by hand: `{{github_url}}`, `{{render_url}}`, `wpsmplltbfrxxjehbxwl`, `{{streamlit_url}}`, `{{video_url}}`. Read the report once and adjust any sentence your numbers no longer support.

## 7. FleetDeck on Streamlit Community Cloud (20 min)
1. share.streamlit.io → Create app → your repo and branch → main file `ui/app.py`. Under Advanced settings choose Python 3.11.
2. Secrets: run `Copy-Item ui\.streamlit\secrets.toml.example ui\.streamlit\secrets.toml` and `notepad ui\.streamlit\secrets.toml`, fill in the three values (copy them from your `.env`), save, then copy the whole file's text into the app's Secrets box. Use the **anon** key here, never the service_role key. The secrets file is git-ignored.
3. Deploy, then test each tab against the deployed Render service, including once while Render is asleep (wait 15 minutes) to see the "waking up" message.

## 8. Video (3 to 5 min, about 1 hour with retakes)
1. **Product (90 s):** FleetDeck → Try It on one sample e-mail; show both summaries and latencies; open Supabase and show the new `predictions` row with only a hash; show the leaderboard and the Cost tab.
2. **Concepts (90 s):** why span corruption suits summarization; transfer learning from pre-training; the three hyperparameter runs; ROUGE and bootstrap CIs; why int8 quantization fits the free host.
3. **Your contribution (30 to 60 s):** what you built and ran, end to end.
