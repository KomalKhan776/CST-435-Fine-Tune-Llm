"""Dataset preparation for InboxBrief.

Corpus: AESLC (Annotated Enron Subject Line Corpus, Zhang & Tetreault, ACL 2019),
Hugging Face id `Yale-LILY/aeslc`. Each row is a work e-mail body and the subject
line its author wrote. A subject line is a one-line, author-written summary of a
short e-mail, which is exactly what a daily-digest entry needs.

Pipeline (deterministic, no randomness):
  1. Load the official train / validation / test splits through `datasets`.
  2. Clean the body and subject: redact e-mail addresses, phone numbers and URLs,
     NFKC-normalize, collapse whitespace; strip reply/forward prefixes from subjects.
  3. Keep "short" e-mails only: 5-250 words in the body, 1-12 words in the subject.
  4. Keep the first 6,000 / 600 / 600 surviving rows of train / validation / test.
  5. Drop exact duplicates (after lower-casing) inside a split, and drop any
     validation/test e-mail whose body also appears in train, so no test item was seen
     in training.

Run:  python -m training.data            # writes data/processed/*.jsonl and data/manifest.json
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from app.text_utils import clean_email, normalize, redact_pii

HF_DATASET = "Yale-LILY/aeslc"
OUT_DIR = Path("data/processed")
MANIFEST = Path("data/manifest.json")

MIN_BODY_WORDS, MAX_BODY_WORDS = 5, 250
MIN_SUBJ_WORDS, MAX_SUBJ_WORDS = 1, 12
# Lean sizes so each training run takes minutes on one laptop GPU. The first N kept
# rows of each official split are used (no random sampling, so it is reproducible).
MAX_ROWS = {"train": 6000, "validation": 600, "test": 600}

_PREFIX_RE = re.compile(r"^\s*((re|fw|fwd)\s*:\s*)+", re.IGNORECASE)
# Subjects that carry no summary of the body ("Hi", "Question", "FYI", ...).
_EMPTY_SUBJECTS = {"", "hi", "hello", "fyi", "question", "questions", "update", "info", "test", "thanks", "none", "no subject"}


def clean_subject(s: str) -> str:
    return normalize(redact_pii(_PREFIX_RE.sub("", s or "")))


def _key(text: str) -> str:
    return text.lower()


def load_raw():
    from datasets import load_dataset  # heavy import kept local

    return load_dataset(HF_DATASET)


def build(raw) -> tuple[dict[str, list[dict]], dict]:
    stats: dict[str, Counter] = {}
    out: dict[str, list[dict]] = {}
    train_keys: set[str] = set()

    for split in ("train", "validation", "test"):
        c = Counter()
        seen: set[str] = set()
        rows: list[dict] = []
        for i, ex in enumerate(raw[split]):
            c["raw"] += 1
            body = clean_email(ex["email_body"] or "")
            subj = clean_subject(ex["subject_line"] or "")
            nb, ns = len(body.split()), len(subj.split())
            if not (MIN_BODY_WORDS <= nb <= MAX_BODY_WORDS):
                c["dropped_length"] += 1
                continue
            if not (MIN_SUBJ_WORDS <= ns <= MAX_SUBJ_WORDS) or subj.lower().strip(" .!?") in _EMPTY_SUBJECTS:
                c["dropped_subject"] += 1
                continue
            k = _key(body)
            if k in seen:
                c["dropped_duplicate"] += 1
                continue
            if split != "train" and k in train_keys:
                c["dropped_leak"] += 1
                continue
            seen.add(k)
            if len(rows) >= MAX_ROWS[split]:
                c["dropped_cap"] += 1
                continue
            rows.append({
                "source_id": f"{split}-{i}",
                "text": body,
                "label_or_summary": subj,
                "split": split,
                "char_len": len(body),
            })
        if split == "train":
            train_keys = seen
        c["kept"] = len(rows)
        stats[split] = c
        out[split] = rows

    manifest = {
        "dataset": HF_DATASET,
        "filters": {
            "body_words": [MIN_BODY_WORDS, MAX_BODY_WORDS],
            "subject_words": [MIN_SUBJ_WORDS, MAX_SUBJ_WORDS],
            "pii_redaction": ["email", "phone", "url"],
            "max_rows": MAX_ROWS,
        },
        "splits": {s: dict(c) for s, c in stats.items()},
    }
    digest = hashlib.sha256()
    for s in ("train", "validation", "test"):
        for r in out[s]:
            digest.update((r["source_id"] + "\x1f" + r["text"] + "\x1f" + r["label_or_summary"]).encode())
    manifest["content_sha256"] = digest.hexdigest()
    return out, manifest


def write(out: dict[str, list[dict]], manifest: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, rows in out.items():
        with open(OUT_DIR / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_split(split: str) -> list[dict]:
    path = OUT_DIR / f"{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    out, manifest = build(load_raw())
    write(out, manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
