"""Text handling shared by the data pipeline, the training code and the API.

Kept free of heavy imports (no torch, no transformers) so the API's request
validation and the offline tests can use it without model weights.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata

# t5 was pre-trained with task prefixes; the same prefix is used for the zero-shot
# baseline and for fine-tuning, so the only difference between the two models is
# what fine-tuning changed in the weights.
TASK_PREFIX = "summarize: "

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
_URL_RE = re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def redact_pii(text: str) -> str:
    """Replace e-mail addresses, phone numbers and URLs with placeholder tokens.

    Applied to the corpus before it is stored or trained on, and to every model
    output before it is returned or logged.
    """
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _URL_RE.sub("[URL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    return text


def normalize(text: str) -> str:
    """Unicode NFKC plus whitespace collapsing. Case and punctuation are kept."""
    text = unicodedata.normalize("NFKC", text)
    return _WS_RE.sub(" ", text).strip()


def clean_email(text: str) -> str:
    return normalize(redact_pii(text))


def request_hash(text: str, secret: str) -> str:
    """Keyed hash of the raw request text.

    A plain SHA-256 of a short email could be reversed by guessing likely texts;
    the server-side secret prevents that, while equal inputs still hash equally
    so repeat submissions can be audited.
    """
    return hmac.new(secret.encode("utf-8"), text.encode("utf-8"), hashlib.sha256).hexdigest()
