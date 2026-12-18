"""Fill the {{placeholders}} in the README and reports with your real results.

Reads results/final_eval.json, results/experiments/*.json and (optionally) measures
latency on the deployed API with the same fixed batch FleetDeck uses.

    python -m scripts.fill_numbers --api https://<your-service>.onrender.com
    python -m scripts.fill_numbers            # without latency; those placeholders stay

Files are edited in place. Anything left as {{...}} afterwards still needs a value.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import httpx

FILES = ["README.md", "docs/ENGINEERING_REPORT.md", "docs/FLEETDECK.md", "docs/MODEL_CARD.md"]
PER_DAY, DAYS, IN_TOK, OUT_TOK = 150, 22, 180, 20
SONNET = (2.00, 10.00)
HAIKU = (0.10, 0.50)
HOSTING = 25.0  # Render Standard, $/month


def money(p):
    return f"${PER_DAY * DAYS * (IN_TOK * p[0] + OUT_TOK * p[1]) / 1e6:,.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", help="deployed API base URL, to measure latency")
    args = ap.parse_args()

    final = json.loads(Path("results/final_eval.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
    sweep = sorted((json.loads(p.read_text(encoding="utf-8")) for p in Path("results/experiments").glob("ft_t5_small_*.json")),
                   key=lambda r: -r["headline_metric"])
    zs_val = json.loads(Path("results/experiments/zero_shot_t5_small_validation.json").read_text(encoding="utf-8"))
    ft, zs, d = final["fine_tuned"], final["zero_shot"], final["delta"]

    v = {
        "best_run": final["best_run"],
        "n_test": final["n_test"],
        "ft_test_rougeL": f"{ft['rougeL']:.3f}", "ft_test_rouge1": f"{ft['rouge1']:.3f}",
        "ft_test_ci": f"[{ft['rougeL_ci'][0]:.3f}, {ft['rougeL_ci'][1]:.3f}]",
        "zs_test_rougeL": f"{zs['rougeL']:.3f}", "zs_test_rouge1": f"{zs['rouge1']:.3f}",
        "zs_test_ci": f"[{zs['rougeL_ci'][0]:.3f}, {zs['rougeL_ci'][1]:.3f}]",
        "delta_rougeL": f"{d['rougeL']['delta']:+.3f}",
        "delta_rougeL_ci": f"[{d['rougeL']['ci_low']:+.3f}, {d['rougeL']['ci_high']:+.3f}]",
        "delta_rouge1": f"{d['rouge1']['delta']:+.3f}",
        "delta_rouge1_ci": f"[{d['rouge1']['ci_low']:+.3f}, {d['rouge1']['ci_high']:+.3f}]",
        "int8_rougeL": f"{final['int8_check']['rougeL_int8']:.3f}",
        "fp32_rougeL_100": f"{final['int8_check']['rougeL_fp32']:.3f}",
        "int8_identical": f"{final['int8_check']['identical_outputs']}/{final['int8_check']['n']}",
        "zs_val_rougeL": f"{zs_val['headline_metric']:.3f}",
        "train_rows": manifest["splits"]["train"]["kept"],
        "val_rows": manifest["splits"]["validation"]["kept"],
        "test_rows": manifest["splits"]["test"]["kept"],
        "sonnet_month": money(SONNET), "haiku_month": money(HAIKU),
        "breakeven_per_day": f"{HOSTING / ((IN_TOK * SONNET[0] + OUT_TOK * SONNET[1]) / 1e6) / DAYS:,.0f}",
        "ft_exp_id": final["experiment_ids"]["fine_tuned"], "zs_exp_id": final["experiment_ids"]["zero_shot"],
    }
    for i, r in enumerate(sweep[:3], 1):
        v[f"run{i}_name"] = r["run_name"]
        v[f"run{i}_cfg"] = f"lr {r['lr']:g}, batch {r['batch_size']}, {r['epochs']:g} epochs"
        v[f"run{i}_rougeL"] = f"{r['headline_metric']:.3f}"
        v[f"run{i}_ci"] = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        v[f"run{i}_secs"] = f"{r['duration_seconds']:.0f}"
    v["gpu"] = sweep[0]["extra"].get("gpu") or "CPU"
    v["sweep_total_min"] = f"{sum(r['duration_seconds'] for r in sweep) / 60:.0f}"

    if args.api:
        from ui.app_constants import FIXED_BATCH  # same 10 e-mails as the dashboard

        r = httpx.post(args.api.rstrip("/") + "/predict_batch", json={"texts": FIXED_BATCH, "client": "report"}, timeout=300)
        r.raise_for_status()
        items = r.json()["items"]
        f_ms = [i["fine_tuned"]["latency_ms"] for i in items]
        z_ms = [i["zero_shot"]["latency_ms"] for i in items]
        v["ft_ms"], v["zs_ms"] = f"{statistics.fmean(f_ms):.0f}", f"{statistics.fmean(z_ms):.0f}"
        v["ft_ms_max"] = f"{max(f_ms):.0f}"
        m = httpx.get(args.api.rstrip("/") + "/metrics", timeout=30).json()
        v["peak_mb"] = f"{m['peak_memory_mb']:.0f}"

    for f in FILES:
        p = Path(f)
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        for k, val in v.items():
            text = text.replace("{{" + k + "}}", str(val))
        p.write_text(text, encoding="utf-8")
        left = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)))
        print(f"{f}: " + ("all filled" if not left else f"still to fill: {', '.join(left)}"))


if __name__ == "__main__":
    main()
