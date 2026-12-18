"""Load the prepared corpus into the Supabase `documents` table.

Builds the splits with Hugging Face `datasets` (training/data.py), writes the
local JSONL copies used by training, then upserts every row on `source_id`, so
running it twice changes nothing.

    python -m db.load            # prepare + upload
    python -m db.load --dry-run  # prepare only, print the split counts
"""
from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from db.supabase_rest import SupabaseREST
from training.data import build, load_raw, write


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    load_dotenv(encoding="utf-8-sig")

    out, manifest = build(load_raw())
    write(out, manifest)
    print(json.dumps(manifest["splits"], indent=2))
    if args.dry_run:
        return

    db = SupabaseREST.from_env()
    total = 0
    for split, rows in out.items():
        n = db.insert_batched("documents", rows, batch=500, upsert_on="source_id")
        print(f"{split}: upserted {n} rows")
        total += n
    print(f"done: {total} documents")


if __name__ == "__main__":
    main()
