"""Deterministic GDPR / PCI-DSS PII redaction layer (0 LLM calls, <1 ms).

Scrubs sensitive financial & personal identifiers from customer text and telemetry
payloads BEFORE they leave our VPC for Vertex AI or Langfuse Cloud:
  - Payment card numbers (PAN, 13-19 digits) validated via the Luhn algorithm so
    order IDs or reference numbers are never falsely masked (`[REDACTED_CARD_****1234]`).
  - European / Spanish IBANs (`[REDACTED_IBAN]`).
  - Spanish DNI / NIE validated with the official modulo-23 control letter (`[REDACTED_DNI_NIE]`).
  - Email addresses (`[REDACTED_EMAIL]`).
  - Spanish / EU phone numbers (`[REDACTED_PHONE]`).

Why deterministic Python instead of an LLM?
- Sending raw PII to an LLM to ask it to redact PII defeats the entire purpose of GDPR
  data minimization. A pure-Python regex + checksum layer runs in microseconds with zero
  external calls and deterministic auditability.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Official Spanish NIF/NIE control letter table (modulo 23)
_DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"

# Matches candidate card numbers (13-19 digits with optional spaces or hyphens)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\w)(?:\d[ -]?){12,18}\d(?!\w)")

# Matches European IBANs (e.g. ES91 2100 0418 4502 0005 1332, DE89 3704 0044 0532 0130 00)
# No IGNORECASE on the body so trailing lowercase words (e.g. "... 1332 tienen") are never swallowed.
_IBAN_RE = re.compile(
    r"\b[A-Za-z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,4})?\b"
)

# Matches Spanish DNI (8 digits + letter) or NIE (X/Y/Z + 7 digits + letter)
_DNI_NIE_RE = re.compile(r"\b([XYZxyz]?\d{7,8})[- ]?([A-Za-z])\b")

# Standard email address
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Spanish / EU phone numbers (+34 6XX XXX XXX, +34-612345678, 612 345 678, 712-345-678)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+34[\s-]?|0034[\s-]?)?[6789]\d{2}[\s-]?\d{3}[\s-]?\d{3}(?!\w)"
)


@dataclass(frozen=True)
class RedactionResult:
    """Result of PII redaction, recording only counts (never raw sensitive values)."""

    redacted_text: str
    findings: dict[str, int]

    @property
    def had_pii(self) -> bool:
        return bool(self.findings)


def _passes_luhn(digits: str) -> bool:
    """Verify a candidate payment card PAN against the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _is_valid_spanish_dni_nie(body: str, letter: str) -> bool:
    """Verify Spanish DNI/NIE checksum letter to avoid masking arbitrary alphanumeric codes."""
    upper_body = body.upper()
    prefix_map = {"X": "0", "Y": "1", "Z": "2"}
    if upper_body[0] in prefix_map:
        if len(upper_body) != 8:
            return False
        numeric = prefix_map[upper_body[0]] + upper_body[1:]
    else:
        if len(upper_body) != 8:
            return False
        numeric = upper_body
    if not numeric.isdigit():
        return False
    expected = _DNI_LETTERS[int(numeric) % 23]
    return letter.upper() == expected


def _is_valid_iban(raw: str) -> bool:
    """Basic structural + mod-97 IBAN check so codes like 'ES2026' are never masked."""
    compact = re.sub(r"[ -]", "", raw).upper()
    if not (15 <= len(compact) <= 34):
        return False
    # Spanish IBANs are always 24 characters
    if compact.startswith("ES") and len(compact) != 24:
        return False
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return expanded.isdigit() and int(expanded) % 97 == 1


def redact_pii(text: str) -> RedactionResult:
    """Scrub sensitive financial/personal PII from `text` while preserving non-PII facts."""
    if not text:
        return RedactionResult(redacted_text=text, findings={})

    findings: dict[str, int] = {}

    def _bump(kind: str) -> None:
        findings[kind] = findings.get(kind, 0) + 1

    # 1. IBANs (run before card/phone regexes so 22-digit IBANs aren't partially matched)
    def _replace_iban(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _is_valid_iban(raw):
            _bump("iban")
            return "[REDACTED_IBAN]"
        return raw

    out = _IBAN_RE.sub(_replace_iban, text)

    # 2. Luhn-validated Payment Card PANs (keep last 4 digits per PCI-DSS display rules)
    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits):
            _bump("card")
            return f"[REDACTED_CARD_****{digits[-4:]}]"
        return raw

    out = _CARD_CANDIDATE_RE.sub(_replace_card, out)

    # 3. Emails
    def _replace_email(match: re.Match[str]) -> str:
        _bump("email")
        return "[REDACTED_EMAIL]"

    out = _EMAIL_RE.sub(_replace_email, out)

    # 4. Spanish DNI / NIE (checksum-verified)
    def _replace_dni(match: re.Match[str]) -> str:
        body, letter = match.group(1), match.group(2)
        if _is_valid_spanish_dni_nie(body, letter):
            _bump("dni_nie")
            return "[REDACTED_DNI_NIE]"
        return match.group(0)

    out = _DNI_NIE_RE.sub(_replace_dni, out)

    # 5. Spanish / EU phone numbers
    def _replace_phone(match: re.Match[str]) -> str:
        _bump("phone")
        return "[REDACTED_PHONE]"

    out = _PHONE_RE.sub(_replace_phone, out)

    return RedactionResult(redacted_text=out, findings=findings)


def redact_value(value: Any) -> Any:
    """Recursively redact PII strings inside dicts/lists (safe for Langfuse trace inputs)."""
    if isinstance(value, str):
        return redact_pii(value).redacted_text
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    return value
