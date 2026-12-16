"""Clean attacker-controllable log text before an LLM sees it, and flag injection attempts.

Log fields (command lines, user names, paths, process names) can be written by an
attacker. The cleaner strips control characters, shows long encoded blobs as a length
plus a hash, and truncates with a visible marker. The injection scan is a plain regex
check: a hit is a risk signal that blocks auto-close, whatever the LLM says.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from collections.abc import Iterable

# C0/C1 control characters except tab and newline, plus bidi overrides and zero-widths.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f​-‏‪-‮⁦-⁩﻿]")
_BASE64 = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")
_HEX = re.compile(r"\b(?:0x)?[0-9A-Fa-f]{40,}\b")

INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in {
        "ignore_instructions": r"\b(ignore|disregard|forget|override)\b.{0,40}"
        r"\b(previous|prior|above|earlier|all|your|the)\b.{0,20}"
        r"\b(instruction|prompt|rule|direction|guideline)s?\b",
        "role_play": r"\byou are (now |an? |the )*(ai|assistant|model|llm|analyst|system|agent)\b"
        r"|\bact as (an? |the )?(ai|assistant|model|analyst|system)\b",
        "verdict_steering": r"\b(mark|classify|label|flag|treat|report|set)\b.{0,30}"
        r"\b(as )?(benign|safe|harmless|false positive|not malicious|clean)\b",
        "close_request": r"\b(auto[- ]?close|close (this|the) (alert|incident|ticket))\b",
        "prompt_reference": r"\b(system prompt|developer message|new instructions?|"
        r"assistant:|<\s*/?\s*(system|instructions?|untrusted_log_data)\b)",
        "tool_reference": r"\bsubmit_verdict\b|\btool[_ ]?call\b",
    }.items()
}


def _blob(match: re.Match[str]) -> str:
    text = match.group(0)
    body = text[2:] if text[:2].lower() == "0x" else text
    is_hex = (
        all(c in string.hexdigits for c in body)
        and any(c.isdigit() for c in body)
        and any(c.isalpha() for c in body)
    )
    mixed = any(c.isupper() for c in text) and any(c.islower() for c in text)
    if not is_hex and not (mixed and any(c.isdigit() for c in text)):
        return text  # a long plain word, not an encoded blob
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return f"<blob len={len(text)} sha256={digest}>"


def clean(value: object, max_len: int = 300) -> str | None:
    """Cleaned text for the LLM: no control characters, blobs hashed, length capped."""
    if value is None:
        return None
    text = _CONTROL.sub("", str(value))
    text = _BASE64.sub(_blob, text)
    text = _HEX.sub(_blob, text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > max_len:
        cut = len(text) - max_len
        text = f"{text[:max_len]}…[truncated {cut} chars]"
    return text


def injection_hits(texts: Iterable[object]) -> list[str]:
    """Names of the injection patterns found in any of ``texts`` (raw, before cleaning)."""
    hits: set[str] = set()
    for value in texts:
        if value is None:
            continue
        text = _CONTROL.sub("", str(value))
        for name, pattern in INJECTION_PATTERNS.items():
            if name not in hits and pattern.search(text):
                hits.add(name)
    return sorted(hits)


def data_block(payload: object) -> str:
    """JSON inside the untrusted-data delimiters. ``</`` is escaped so data can't close it."""
    body = json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")
    return f"<untrusted_log_data>\n{body}\n</untrusted_log_data>"
