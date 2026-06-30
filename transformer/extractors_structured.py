"""
extractors_structured.py
=========================
Parsers for the two structured source types:
  - Recruiter CSV export (name, email, phone, current_company, title)
  - ATS JSON blob (semi-structured, field names that do NOT match ours)

Each extractor returns a list[ExtractedRecord]; extraction never normalizes
values -- it only renames/relocates fields onto our canonical field names.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from .models import ExtractedRecord


def extract_recruiter_csv(csv_text: str, source_label: str = "recruiter_csv") -> list[ExtractedRecord]:
    """
    Recruiter CSV export -- structured rows of name, email, phone,
    current_company, title. Robust to extra/missing columns and blank rows.
    """
    records: list[ExtractedRecord] = []
    if not csv_text or not csv_text.strip():
        return records

    reader = csv.DictReader(io.StringIO(csv_text))
    for idx, row in enumerate(reader):
        if row is None or all((v is None or str(v).strip() == "") for v in row.values()):
            continue  # skip fully blank rows rather than emitting a junk record

        # Defensive header normalization: tolerate header casing/whitespace drift.
        norm_row = {(k or "").strip().lower(): v for k, v in row.items()}

        raw = {
            "full_name": norm_row.get("name") or norm_row.get("full_name"),
            "emails": [norm_row["email"]] if norm_row.get("email") else [],
            "phones": [norm_row["phone"]] if norm_row.get("phone") else [],
            "experience": (
                [{
                    "company": norm_row.get("current_company"),
                    "title": norm_row.get("title"),
                    "start": None,
                    "end": None,
                    "summary": None,
                }]
                if (norm_row.get("current_company") or norm_row.get("title"))
                else []
            ),
        }
        records.append(
            ExtractedRecord(
                source_name=f"{source_label}:row_{idx + 2}",  # +2 -> 1-indexed + header row
                source_type="structured",
                source_weight=0.9,
                raw=raw,
            )
        )
    return records


def _walk_json_for_cycles(obj: Any, depth: int = 0, seen: set[int] | None = None, max_depth: int = 12) -> Any:
    """
    Defensive deep-copy walk that breaks self-referential / pathologically
    deep JSON structures instead of recursing forever. Returns a sanitized
    copy of `obj` truncating any branch that cycles or exceeds max_depth.
    """
    if seen is None:
        seen = set()

    if depth > max_depth:
        return "<max_depth_truncated>"

    if isinstance(obj, dict):
        oid = id(obj)
        if oid in seen:
            return "<cycle_truncated>"
        seen = seen | {oid}
        return {k: _walk_json_for_cycles(v, depth + 1, seen, max_depth) for k, v in obj.items()}

    if isinstance(obj, list):
        oid = id(obj)
        if oid in seen:
            return "<cycle_truncated>"
        seen = seen | {oid}
        return [_walk_json_for_cycles(v, depth + 1, seen, max_depth) for v in obj]

    return obj


def extract_ats_json(json_text: str, source_label: str = "ats_json") -> list[ExtractedRecord]:
    """
    ATS JSON blob -- semi-structured, with field names that do NOT match
    ours (e.g. 'candidate_name', 'contact.email_address', 'skill_tags').
    Accepts either a single object or a list of candidate objects.
    Malformed JSON is caught and surfaced as a single warning-only record
    so the rest of the pipeline keeps running.
    """
    if not json_text or not json_text.strip():
        return []

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as e:
        return [
            ExtractedRecord(
                source_name=source_label,
                source_type="structured",
                source_weight=0.0,
                raw={},
                parse_warnings=[f"parse_error: invalid JSON ({e.msg} at line {e.lineno})"],
            )
        ]

    data = _walk_json_for_cycles(data)
    items = data if isinstance(data, list) else [data]

    records: list[ExtractedRecord] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue

        contact = item.get("contact") if isinstance(item.get("contact"), dict) else {}
        skills_raw = item.get("skill_tags") or item.get("skills") or []
        if isinstance(skills_raw, str):
            skills_raw = [t.strip() for t in skills_raw.split(",") if t.strip()]

        raw = {
            "full_name": item.get("candidate_name") or item.get("name"),
            "emails": [e for e in [contact.get("email_address") or item.get("email")] if e],
            "phones": [p for p in [contact.get("phone_number") or item.get("phone")] if p],
            "headline": item.get("current_title") or item.get("headline"),
            "location_raw": item.get("location") or item.get("address"),
            "skills": list(skills_raw) if isinstance(skills_raw, list) else [],
            "links": {"linkedin": item.get("linkedin_url")},
        }
        records.append(
            ExtractedRecord(
                source_name=f"{source_label}:item_{idx}",
                source_type="structured",
                source_weight=0.9,
                raw=raw,
            )
        )
    return records
