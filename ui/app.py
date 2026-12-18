"""FleetDeck: the customer-facing dashboard for the InboxBrief e-mail summarizer.

Run locally:   streamlit run ui/app.py     (secrets in ui/.streamlit/secrets.toml)
Deployed on:   Streamlit Community Cloud   (secrets in the app's Secrets manager)

Tier boundary: this file imports no ML library and loads no weights. Predictions go to
the FastAPI service on Render; Supabase is read with the anon key (GET only).
"""
from __future__ import annotations

import datetime as dt
import statistics
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app_constants import FIXED_BATCH, PRICE_PRESETS, SAMPLES  # noqa: E402
from backend import FleetBackend, Result  # noqa: E402

st.set_page_config(page_title="FleetDeck · InboxBrief", page_icon="📬", layout="wide")

ROOT = Path(__file__).resolve().parent
API_BASE = st.secrets.get("API_BASE_URL", "")
SB_URL = st.secrets.get("SUPABASE_URL", "")
SB_ANON = st.secrets.get("SUPABASE_ANON_KEY", "")

if not (API_BASE and SB_URL and SB_ANON):
    st.error("Missing secrets: set API_BASE_URL, SUPABASE_URL and SUPABASE_ANON_KEY in the Streamlit secrets manager.")
    st.stop()

be = FleetBackend(API_BASE, SB_URL, SB_ANON)

# --------------------------------------------------------------------------- helpers
def explain_failure(res: Result) -> None:
    """One place that turns a failed call into a message the user can act on."""
    if res.state == "cold_start":
        st.warning(f"**The service is waking up.** {res.message} "
                   "Wait about a minute, then press the button again. Nothing is shown below until a live answer arrives.")
    elif res.state == "outage":
        st.error(f"**The service is unreachable.** {res.message} "
                 "This is not a cold start. Check the status in the sidebar, or try again later.")
    elif res.state == "rejected":
        st.info(res.message)
    else:
        st.error(f"**Something went wrong.** {res.message}")


def wait_for_service(max_seconds: int = 120) -> bool:
    with st.status("Waking the service…", expanded=True) as box:
        start = dt.datetime.now()
        while (dt.datetime.now() - start).seconds < max_seconds:
            h = be.health(timeout=10)
            if h.ok:
                box.update(label="Service is ready", state="complete")
                return True
            st.write(f"{(dt.datetime.now() - start).seconds}s: {h.message}")
            time.sleep(8)
        box.update(label="The service did not come up in time", state="error")
        return False


def fmt_ci(lo, hi) -> str:
    return "–" if lo is None or hi is None or pd.isna(lo) or pd.isna(hi) else f"[{lo:.3f}, {hi:.3f}]"


@st.cache_data(ttl=60, show_spinner=False)
def load_experiments() -> tuple[pd.DataFrame | None, str]:
    res = be.experiments()
    if not res.ok:
        return None, res.message
    return pd.DataFrame(res.data), dt.datetime.now().strftime("%H:%M:%S")


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📬 FleetDeck")
    st.caption("InboxBrief: one-line e-mail summaries for a daily digest.\n\n"
               "Fine-tuned t5-small vs. the same model zero-shot.")

    @st.fragment(run_every="20s")
    def status_badge():
        h = be.health(timeout=6)
        now = dt.datetime.now().strftime("%H:%M:%S")
        if h.ok and h.data.get("status") == "ok":
            st.success(f"Service ready · checked {now}")
        elif h.ok:
            st.warning(f"Service up, degraded: {h.data.get('detail')} · {now}")
        elif h.state == "cold_start":
            st.warning(f"Service waking up · {now}\n\nPredictions will work in about a minute. This badge refreshes by itself.")
        else:
            st.error(f"Service unreachable · {now}\n\n{h.message}")

    status_badge()
    st.caption(f"API: `{API_BASE}`")

tabs = st.tabs(["Concepts", "Try It", "Experiment Leaderboard", "Cost & Latency", "Model Card"])

# --------------------------------------------------------------------------- Concepts
with tabs[0]:
    st.header("How the four pre-training objectives differ")
    st.write("Every model here starts from a pre-trained transformer. What it was pre-trained to do "
             "decides what it is good at before any fine-tuning.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Masked language modeling (BERT, DistilBERT)")
        st.latex(r"\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log p_\theta\left(x_i \mid x_{\setminus \mathcal{M}}\right)")
        st.caption("About 15% of tokens are hidden; the model sees both sides of each gap. "
                   "Bidirectional context gives strong representations for classification and extraction, "
                   "but there is no decoder that writes new text.")
        st.subheader("Causal language modeling (GPT family)")
        st.latex(r"\mathcal{L}_{\text{CLM}} = -\sum_{t=1}^{T} \log p_\theta\left(x_t \mid x_{<t}\right)")
        st.caption("Predict the next token from the left context only. Natural for open-ended generation and for "
                   "zero-shot prompting at large scale; a small CLM model follows instructions poorly.")
    with c2:
        st.subheader("Span corruption (T5, used here)")
        st.latex(r"\mathcal{L}_{\text{span}} = -\sum_{j=1}^{|y|} \log p_\theta\left(y_j \mid y_{<j},\, \tilde{x}\right)")
        st.caption(r"Random spans of the input are replaced by sentinels to give $\tilde{x}$; the decoder writes the "
                   "missing spans $y$. Encoder reads, decoder writes: the same text-to-text shape as summarization, "
                   "which is why t5-small fits this task.")
        st.subheader("Contrastive pre-training (SimCSE, CLIP, sentence encoders)")
        st.latex(r"\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\mathrm{sim}(q, k^{+})/\tau)}{\sum_{i=0}^{N} \exp(\mathrm{sim}(q, k_i)/\tau)}")
        st.caption("Pull matching pairs together and push others apart in embedding space. Excellent for search, "
                   "clustering and de-duplication; it produces vectors, not text.")

    st.subheader("Which objective suits which task")
    matrix = pd.DataFrame({
        "Task": ["Spam / intent classification", "Pull a field out of text", "Short summary or subject line",
                 "Open-ended drafting or chat", "Semantic search, de-duplication"],
        "MLM": ["Strong", "Strong", "Weak (no decoder)", "Weak", "Fair"],
        "CLM": ["Fair", "Fair", "Fair (needs scale)", "Strong", "Fair"],
        "Span corruption": ["Fair", "Strong", "Strong", "Fair", "Weak"],
        "Contrastive": ["Fair (with a head)", "Weak", "Weak (no decoder)", "Weak", "Strong"],
    })
    st.dataframe(matrix, hide_index=True, use_container_width=True)

    st.subheader("When a large zero-shot model would beat this one")
    st.markdown(
        "- **Long or tangled threads.** InboxBrief reads only the first 256 tokens and was trained on e-mails under 250 words.\n"
        "- **Other languages or very informal text.** The training data is English corporate e-mail from one company.\n"
        "- **Summaries that need reasoning or a different format**, such as action items with owners and dates.\n"
        "- **Very low volume.** At a few dozen e-mails a day, a small frontier model costs cents per month, "
        "so hosting your own model saves nothing.\n"
        "- **No labeled data.** Fine-tuning needed thousands of e-mail and subject pairs; a prompt needs none.")

# --------------------------------------------------------------------------- Try It
with tabs[1]:
    st.header("Try it on your own e-mail")
    st.write("Paste the body of a short e-mail. Both models write the one-line summary that would appear in the "
             "daily digest. The **fine-tuned** model learned from 6,000 real work e-mails and their subject lines; "
             "the **zero-shot** model is the same network before that training.")
    pick = st.selectbox("Start from an example, or write your own", ["(write my own)"] + list(SAMPLES))
    default = SAMPLES.get(pick, "")
    text = st.text_area("E-mail body", value=default, height=160, max_chars=4000,
                        help="The text is sent to the API and summarized. Only a keyed hash of it is stored.")
    go = st.button("Summarize with both models", type="primary", disabled=not text.strip())

    if go:
        st.session_state.pop("try_result", None)  # never keep showing an older answer after a new request
        with st.spinner("Asking the service…"):
            res = be.predict(text)
        if not res.ok and res.state == "cold_start" and wait_for_service():
            with st.spinner("Service is up. Asking again…"):
                res = be.predict(text)
        if res.ok:
            st.session_state["try_result"] = {"input": text, "res": res}
        else:
            explain_failure(res)

    saved = st.session_state.get("try_result")
    if saved and saved["input"] == text:
        d = saved["res"].data
        when = dt.datetime.fromtimestamp(saved["res"].fetched_at).strftime("%H:%M:%S")
        a, b = st.columns(2)
        with a:
            st.markdown("#### Fine-tuned (InboxBrief)")
            st.success(d["fine_tuned"]["summary"] or "(empty)")
            st.metric("Server-side latency", f"{d['fine_tuned']['latency_ms']:.0f} ms")
            st.caption(f"Experiment #{d['fine_tuned']['experiment_id']}")
        with b:
            st.markdown("#### Zero-shot baseline")
            st.info(d["zero_shot"]["summary"] or "(empty)")
            st.metric("Server-side latency", f"{d['zero_shot']['latency_ms']:.0f} ms")
            st.caption(f"Experiment #{d['zero_shot']['experiment_id']}")
        st.caption("What to look for: a digest line should be short and say what the e-mail is *about*, like a "
                   "subject line. The zero-shot model tends to copy the first sentence instead.")
        for w in d.get("warnings", []):
            st.warning(w.split(": ", 1)[-1])
        if d["logged"]:
            st.caption(f"✅ Live answer received at {when}. Logged server-side as predictions row "
                       f"#{d['prediction_id']} (request hash `{d['request_hash'][:12]}…`).")
        else:
            st.warning(f"Live answer received at {when}, but the service could not write the log row "
                       "(database unreachable). It is queued on the server and will be written when the database returns.")
    elif saved:
        st.caption("The text changed since the last summary, so that result is hidden. Press the button for a new one.")

# --------------------------------------------------------------------------- Leaderboard
with tabs[2]:
    st.header("Experiment leaderboard")
    st.write("Every training run and baseline, read live from the `experiments` table with a read-only key. "
             "The headline metric is **ROUGE-L** (word overlap with the subject line the author wrote; 0 to 1). "
             "The bracket is the **95% bootstrap confidence interval**: the range the score would likely fall in "
             "on a different sample of e-mails.")
    df, when = load_experiments()
    if df is None:
        st.error(f"Could not read the experiment store: {when}. The table below is empty rather than out of date. "
                 "Try again in a minute.")
    elif df.empty:
        st.info("No experiments recorded yet.")
    else:
        if st.button("Refresh from Supabase"):
            load_experiments.clear()
            st.rerun()
        st.caption(f"Read at {when}.")
        split = st.radio("Scored on", ["validation", "test"], horizontal=True,
                         format_func=lambda s: {"validation": "Validation (choosing a configuration)",
                                                "test": "Held-out test (final answer)"}[s])
        view = df[df["eval_split"] == split].copy()
        if view.empty:
            st.info(f"No rows scored on the {split} split yet.")
        else:
            best = view.loc[view["headline_metric"].idxmax()]
            view["Model"] = view["base_model"].where(view["base_model"] != "zero_shot", "zero-shot t5-small")
            view["ROUGE-L"] = view["headline_metric"].round(4)
            view["95% CI"] = [fmt_ci(l, h) for l, h in zip(view["ci_low"], view["ci_high"])]
            view["vs. best"] = ["best" if r.id == best.id else
                                ("≈ not distinguishable" if pd.notna(r.ci_high) and r.ci_high >= best.ci_low
                                 else "clearly lower") for r in view.itertuples()]
            view["Train time (s)"] = view["duration_seconds"].round(0)
            cols = ["run_name", "Model", "lr", "batch_size", "epochs", "ROUGE-L", "95% CI", "vs. best",
                    "rouge1", "rouge2", "Train time (s)", "n_eval", "is_served", "created_at"]
            sort_by = st.selectbox("Sort by", ["ROUGE-L", "Train time (s)", "rouge1", "created_at"])
            view = view.sort_values(sort_by, ascending=(sort_by == "Train time (s)"))
            st.dataframe(view[cols], hide_index=True, use_container_width=True,
                         column_config={"run_name": "Run", "lr": st.column_config.NumberColumn("LR", format="%.0e"),
                                        "batch_size": "Batch", "epochs": "Epochs", "rouge1": "ROUGE-1",
                                        "rouge2": "ROUGE-2", "n_eval": "E-mails scored", "is_served": "Served now"})

            base = alt.Chart(view).encode(y=alt.Y("run_name:N", sort="-x", title=None))
            band = alt.Chart(pd.DataFrame({"lo": [best.ci_low], "hi": [best.ci_high]})).mark_rect(opacity=0.15, color="#2E7D32") \
                .encode(x="lo:Q", x2="hi:Q")
            bars = base.mark_rule(strokeWidth=3).encode(x=alt.X("ci_low:Q", title="ROUGE-L with 95% CI"), x2="ci_high:Q",
                                                       color=alt.Color("vs. best:N", scale=alt.Scale(
                                                           domain=["best", "≈ not distinguishable", "clearly lower"],
                                                           range=["#2E7D32", "#F9A825", "#9E9E9E"])))
            pts = base.mark_point(filled=True, size=80, color="black").encode(
                x="headline_metric:Q", tooltip=["run_name", "ROUGE-L", "95% CI", "vs. best"])
            st.altair_chart(band + bars + pts, use_container_width=True)
            close = view[view["vs. best"] == "≈ not distinguishable"]["run_name"].tolist()
            if close:
                st.warning(f"**Not meaningfully different from the best run:** {', '.join(close)}. "
                           "Their intervals overlap the best run's interval (shaded), so this sample of e-mails cannot "
                           "tell them apart. Choosing among them on ROUGE-L alone would be over-reading the data.")
            else:
                st.success("Every other row's interval sits below the best run's interval.")

        final_ft = df[(df["kind"] == "final_test") & (df["base_model"] != "zero_shot")]
        if not final_ft.empty and isinstance(final_ft.iloc[0]["extra"], dict):
            dl = final_ft.iloc[0]["extra"].get("delta_vs_zero_shot", {}).get("rougeL")
            if dl:
                st.metric("Fine-tuned minus zero-shot, ROUGE-L on held-out test (paired bootstrap)",
                          f"{dl['delta']:+.3f}", help=f"95% CI {fmt_ci(dl['ci_low'], dl['ci_high'])}")
                st.caption(f"95% CI {fmt_ci(dl['ci_low'], dl['ci_high'])}. If this interval excluded zero only barely, "
                           "the improvement would be fragile; here is the exact interval so you can judge.")

# --------------------------------------------------------------------------- Cost & Latency
with tabs[3]:
    st.header("Cost and latency: is it cheaper and faster?")
    left, right = st.columns([3, 2])
    with right:
        st.subheader("Assumptions (change them)")
        per_day = st.number_input("E-mails summarized per working day", 10, 100_000, 150, step=10)
        days = st.number_input("Working days per month", 1, 31, 22)
        in_tokens = st.number_input("Tokens per e-mail sent to the frontier model (prompt + e-mail)", 20, 4000, 180,
                                    help="About 100 tokens of e-mail (roughly 4 characters per token) plus about 80 "
                                         "tokens of instructions.")
        out_tokens = st.number_input("Tokens per summary returned", 5, 200, 20)
        preset = st.selectbox("Frontier model to compare with", list(PRICE_PRESETS))
        p_in, p_out = PRICE_PRESETS[preset]
        plans = {"Render Standard ($25/month, 2 GB: what this service runs on)": 25.0,
                 "Render Starter ($7/month, 512 MB: needs the ONNX build)": 7.0,
                 "Render Free ($0, 512 MB, sleeps: needs the ONNX build)": 0.0}
        hosting = st.radio("InboxBrief hosting plan", list(plans), index=0)
        st.caption("Prices are published list prices per million tokens, checked 18 Dec 2026: "
                   "[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing), "
                   "[OpenAI](https://developers.openai.com/api/docs/pricing). No batch or caching discounts. "
                   "Frontier latency was **not measured** here; quality of the frontier model was **not measured** either.")
    monthly = per_day * days
    frontier = monthly * (in_tokens * p_in + out_tokens * p_out) / 1_000_000
    ours = plans[hosting]
    with left:
        st.subheader("Monthly cost at your volume")
        k1, k2, k3 = st.columns(3)
        k1.metric("E-mails per month", f"{monthly:,}")
        k2.metric(f"Frontier: {preset.split(' (')[0]}", f"${frontier:,.2f}")
        k3.metric("InboxBrief on Render", f"${ours:,.2f}")
        rows = [{"Model": name, "Input $/M": pi, "Output $/M": po,
                 "Monthly cost": round(monthly * (in_tokens * pi + out_tokens * po) / 1e6, 2)} for name, (pi, po) in PRICE_PRESETS.items()]
        rows.append({"Model": f"InboxBrief ({hosting.split(' (')[0]})", "Input $/M": 0, "Output $/M": 0, "Monthly cost": ours})
        st.dataframe(pd.DataFrame(rows).sort_values("Monthly cost"), hide_index=True, use_container_width=True)
        breakeven = ours / ((in_tokens * p_in + out_tokens * p_out) / 1e6) / days if (p_in or p_out) else float("inf")
        st.write(f"With these assumptions, a ${ours:,.0f}/month InboxBrief is cheaper than **{preset.split(' (')[0]}** "
                 f"above about **{breakeven:,.0f} e-mails per working day**. Below that, the API is cheaper in fees, "
                 "though every e-mail then leaves your systems for a third party.")

        st.subheader("Measured latency on the deployed service")
        st.caption("Sends the same 10 short e-mails every time, so runs are comparable. Each call is logged to "
                   "`predictions` like any other.")
        if st.button("Run the fixed 10-e-mail batch"):
            st.session_state.pop("batch", None)
            with st.spinner("Running 10 e-mails through both models…"):
                res = be.predict_batch(FIXED_BATCH)
            if not res.ok and res.state == "cold_start" and wait_for_service():
                res = be.predict_batch(FIXED_BATCH)
            if res.ok:
                st.session_state["batch"] = res
            else:
                explain_failure(res)
        b = st.session_state.get("batch")
        if b:
            items = b.data["items"]
            ft = [i["fine_tuned"]["latency_ms"] for i in items]
            zs = [i["zero_shot"]["latency_ms"] for i in items]
            m1, m2, m3 = st.columns(3)
            m1.metric("Fine-tuned, mean per e-mail", f"{statistics.fmean(ft):.0f} ms", help=f"max {max(ft):.0f} ms")
            m2.metric("Zero-shot, mean per e-mail", f"{statistics.fmean(zs):.0f} ms", help=f"max {max(zs):.0f} ms")
            m3.metric("Whole batch, wall clock", f"{b.data['wall_ms'] / 1000:.1f} s")
            st.caption(f"Run at {dt.datetime.fromtimestamp(b.fetched_at).strftime('%H:%M:%S')} on the deployed service.")
            with st.expander("Batch outputs"):
                st.dataframe(pd.DataFrame({"E-mail": FIXED_BATCH, "Fine-tuned": [i["fine_tuned"]["summary"] for i in items],
                                           "Zero-shot": [i["zero_shot"]["summary"] for i in items]}), hide_index=True)

        st.subheader("All logged calls, last 30 days (from `predictions`)")
        summ = be.latency_summary()
        if summ.ok and summ.data:
            s = pd.DataFrame(summ.data)
            st.dataframe(s, hide_index=True, use_container_width=True)
            total = int(s["n_calls"].sum())
            st.caption(f"{total} logged calls. p95 is the time 95% of calls finish within.")
        elif summ.ok:
            st.info("No calls logged yet.")
        else:
            st.error(f"Could not read the latency summary: {summ.message}")

# --------------------------------------------------------------------------- Model Card
with tabs[4]:
    st.header("Model card")
    df, _ = load_experiments()
    if df is not None and not df.empty:
        served = df[df["is_served"] == True]  # noqa: E712
        if not served.empty:
            st.write("**Currently served (live from the experiment store):**")
            show = served[["id", "run_name", "base_model", "headline_metric", "ci_low", "ci_high", "eval_split", "checkpoint_path"]]
            st.dataframe(show, hide_index=True, use_container_width=True)
    card = ROOT.parent / "docs" / "MODEL_CARD.md"
    st.markdown(card.read_text(encoding="utf-8") if card.exists() else "Model card file not found.")
