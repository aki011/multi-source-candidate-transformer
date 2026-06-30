"""
normalize.py
============
Pure normalization functions. Every function here follows the same
contract: given a messy raw value, return EITHER a clean canonical value
OR None. They never raise on bad input -- "a missing or garbage source
must not crash the run; unknown values become null, never invented."
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional

try:
    import phonenumbers
except ImportError:  # pragma: no cover - defensive; phonenumbers is a declared dependency
    phonenumbers = None

try:
    import pycountry
except ImportError:  # pragma: no cover
    pycountry = None

from dateutil import parser as dateutil_parser


DEFAULT_REGION = "IN"  # fallback region used for phone parsing when no country is known

# A handful of common country aliases that don't exactly match pycountry's
# official short name, kept small and explicit rather than guessed.
_COUNTRY_ALIASES = {
    "usa": "US",
    "u.s.a.": "US",
    "u.s.": "US",
    "united states": "US",
    "united states of america": "US",
    "uk": "GB",
    "u.k.": "GB",
    "united kingdom": "GB",
    "england": "GB",
    "india": "IN",
    "bharat": "IN",
    "uae": "AE",
    "united arab emirates": "AE",
}

# Canonical skill alias map: messy/alternate spellings -> one canonical token.
_SKILL_ALIASES = {
    "reactjs": "react",
    "react.js": "react",
    "react js": "react",
    "nodejs": "node.js",
    "node js": "node.js",
    "node": "node.js",
    "py": "python",
    "py3": "python",
    "tensor flow": "tensorflow",
    "tf": "tensorflow",
    "ml": "machine learning",
    "machine-learning": "machine learning",
    "nlp": "natural language processing",
    "postgres": "postgresql",
    "js": "javascript",
    "golang": "go",
}


def clean_str(value) -> Optional[str]:
    """Trim whitespace, collapse internal whitespace, drop empty -> None."""
    if value is None:
        return None
    s = str(value).strip()
    s = re.sub(r"\s+", " ", s)
    return s or None


def normalize_email(value) -> Optional[str]:
    s = clean_str(value)
    if not s:
        return None
    s = s.lower()
    # Minimal sanity check -- one '@', something on both sides, a dot in the domain.
    if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", s):
        return s
    return None


def normalize_phone_e164(value, region_hint: Optional[str] = None) -> Optional[str]:
    """
    Format a messy phone string into E.164 (e.g. +919876543210).
    Returns None if the number cannot be parsed/validated -- we never guess
    a digit, per the "Robust" constraint.
    """
    s = clean_str(value)
    if not s:
        return None
    if phonenumbers is None:
        # Extremely defensive fallback if the dependency is somehow missing:
        # only emit a value if it already looks like clean E.164.
        return s if re.fullmatch(r"\+\d{8,15}", s) else None

    region = region_hint or DEFAULT_REGION
    candidates = [region, DEFAULT_REGION, None]
    for r in candidates:
        try:
            parsed = phonenumbers.parse(s, r)
        except phonenumbers.NumberParseException:
            continue
        if phonenumbers.is_valid_number(parsed):
            return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
    return None


def normalize_country_iso2(value) -> Optional[str]:
    """Map a free-text country/location string to ISO-3166 alpha-2."""
    s = clean_str(value)
    if not s:
        return None

    # Already a valid 2-letter code?
    if re.fullmatch(r"[A-Za-z]{2}", s):
        upper = s.upper()
        if pycountry is not None and pycountry.countries.get(alpha_2=upper):
            return upper
        if upper in {v for v in _COUNTRY_ALIASES.values()}:
            return upper

    lowered = s.lower()
    if lowered in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[lowered]

    if pycountry is not None:
        try:
            match = pycountry.countries.lookup(s)
            return match.alpha_2
        except LookupError:
            pass

    return None  # unmatched -> null, never guessed


_MONTHS_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.IGNORECASE
)


def normalize_date_yyyymm(value) -> Optional[str]:
    """
    Accepts ISO-8601, 'Mon YYYY', 'MM/YYYY', 'YYYY', or messy free text and
    returns 'YYYY-MM'. Returns the sentinel-free None on failure (no guessing).
    Recognizes 'present'/'current'/'ongoing' explicitly as a pass-through token
    handled by the caller (experience end dates) -- this function itself only
    deals with literal dates and returns None for those tokens so the caller
    can decide whether 'present' is acceptable for that field.
    """
    s = clean_str(value)
    if not s:
        return None

    if re.fullmatch(r"\d{4}-\d{2}", s):
        return s
    if re.fullmatch(r"\d{4}", s):
        return f"{s}-01"

    try:
        # default day=1 avoids dateutil guessing today's day-of-month
        dt = dateutil_parser.parse(s, default=datetime(1900, 1, 1))
        return f"{dt.year:04d}-{dt.month:02d}"
    except (ValueError, OverflowError, TypeError):
        return None


def is_present_token(value) -> bool:
    s = clean_str(value)
    if not s:
        return False
    return s.lower() in {"present", "current", "currently", "ongoing", "now", "to date"}


def _yyyymm_to_month_index(yyyymm: str) -> Optional[int]:
    """Converts 'YYYY-MM' into an absolute month index (year*12 + month) for duration math."""
    m = re.fullmatch(r"(\d{4})-(\d{2})", yyyymm or "")
    if not m:
        return None
    year, month = int(m.group(1)), int(m.group(2))
    if not (1 <= month <= 12):
        return None
    return year * 12 + month


def compute_years_experience(experience_entries, as_of: Optional[datetime] = None) -> Optional[float]:
    """
    Computes total years of professional experience from a list of
    experience entries (objects/dicts exposing .start / .end in 'YYYY-MM'
    form, or the literal token 'present' for an ongoing role).

    Policy (kept simple and explicit, documented in the design doc):
      - Each entry with a parseable `start` contributes max(end, start) - start
        in months, converted to years.
      - `end == "present"` (or missing) uses `as_of` (default: now) as the end.
      - Overlapping roles are summed as-is (no de-overlap merge) -- this is a
        deliberate, documented simplification; a stricter implementation
        would merge overlapping [start, end) intervals first.
      - Entries with no parseable `start` are skipped, never guessed.
      - Returns None (not 0.0) when there is no usable experience data at all,
        so callers can distinguish "no experience info" from "zero experience".
    """
    if not experience_entries:
        return None

    as_of = as_of or datetime.now(timezone.utc).replace(tzinfo=None)
    as_of_idx = as_of.year * 12 + as_of.month

    total_months = 0
    counted_any = False

    for entry in experience_entries:
        start = getattr(entry, "start", None) if not isinstance(entry, dict) else entry.get("start")
        end = getattr(entry, "end", None) if not isinstance(entry, dict) else entry.get("end")

        start_idx = _yyyymm_to_month_index(start)
        if start_idx is None:
            continue  # no usable start date -> skip this entry, never guess

        if end is None or (isinstance(end, str) and end.lower() == "present"):
            end_idx = as_of_idx
        else:
            end_idx = _yyyymm_to_month_index(end)
            if end_idx is None:
                end_idx = as_of_idx  # unparseable end token treated as ongoing, not dropped

        span = max(end_idx - start_idx, 0)
        total_months += span
        counted_any = True

    if not counted_any:
        return None

    return round(total_months / 12.0, 2)


def normalize_skill_name(value) -> Optional[str]:
    s = clean_str(value)
    if not s:
        return None
    s = s.lower()
    s = re.sub(r"[^a-z0-9+.# ]", " ", s)   # keep '+', '.', '#' for things like "c++", "node.js", "c#"
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None
    return _SKILL_ALIASES.get(s, s)


def normalize_name(value) -> Optional[str]:
    """Title-case a person's name while preserving already-capitalized acronyms."""
    s = clean_str(value)
    if not s:
        return None
    parts = []
    for token in s.split(" "):
        if token.isupper() and len(token) <= 4:
            parts.append(token)          # keep initials/acronyms as-is
        else:
            parts.append(token[:1].upper() + token[1:].lower() if token else token)
    return " ".join(parts)


def fold_for_match(value) -> str:
    """Case/space-insensitive folded form used for fuzzy match keys (not for display)."""
    s = clean_str(value) or ""
    s = s.lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    return s
