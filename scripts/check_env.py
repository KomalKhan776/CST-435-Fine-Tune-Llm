"""Check .env before running anything: keys present, no hidden characters, Supabase reachable,
and the migration's permissions in place.

    python -m scripts.check_env
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from db.supabase_rest import SupabaseError, SupabaseREST, clean_secret

OK, BAD = "[ok]  ", "[FIX] "


def main() -> int:
    env = Path(".env")
    if not env.exists():
        print(BAD + ".env not found in this folder. Copy .env.example to .env first.")
        return 1
    raw = env.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        print(OK + ".env has a byte-order mark (Windows 'UTF-8 with BOM'); that is handled.")
    load_dotenv(dotenv_path=env, override=True, encoding="utf-8-sig")
    problems = 0
    for name in ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_ANON_KEY", "REQUEST_HASH_SECRET"):
        v = os.environ.get(name, "")
        if not v or "<" in v:
            print(BAD + f"{name} is empty or still a placeholder")
            problems += 1
        elif clean_secret(v) != v:
            print(BAD + f"{name} contains spaces or invisible characters; they are ignored, but re-copy it from the Supabase dashboard to be safe")
        else:
            print(OK + f"{name} set ({len(v)} characters)")
    url = os.environ.get("SUPABASE_URL", "")
    if url and not clean_secret(url).startswith("https://"):
        print(BAD + "SUPABASE_URL should look like https://<project-ref>.supabase.co")
        problems += 1
    if problems:
        return 1

    svc = SupabaseREST.from_env()
    for table in ("documents", "experiments", "predictions"):
        try:
            svc.select(table, {"select": "id", "limit": "1"})
            print(OK + f"service_role can read {table}")
        except SupabaseError as e:
            problems += 1
            hint = " -> run the migration in the SQL editor again (it now includes the grants)" if "42501" in str(e) or "403" in str(e) else ""
            print(BAD + f"service_role cannot read {table}: {e}{hint}")
    anon = SupabaseREST(url, os.environ["SUPABASE_ANON_KEY"])
    try:
        anon.select("experiments", {"select": "id", "limit": "1"})
        anon.select("prediction_latency_summary", {"select": "*", "limit": "1"})
        print(OK + "anon key can read experiments and the latency view (what the dashboard needs)")
    except SupabaseError as e:
        problems += 1
        print(BAD + f"anon key cannot read what the dashboard needs: {e}")
    try:
        rows = anon.select("predictions", {"select": "id", "limit": "1"})
        print(OK + "anon key sees no prediction rows" if rows == [] else BAD + "anon key can read predictions; re-run the migration")
    except SupabaseError:
        print(OK + "anon key is refused on predictions")
    print("\nAll good." if not problems else f"\n{problems} problem(s) to fix.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
