"""
project.py
==========
The Projector takes a fully-merged CandidateProfile (never mutated) plus an
optional ProjectionConfig, and produces the final output dict to be
validated and emitted. If no config is supplied, the canonical record's
default `to_dict()` shape passes through unchanged.

validate.py-equivalent logic (schema check) lives at the bottom of this
file as `validate_default_schema` / `validate_projected` since both are
small and tightly coupled to the same path-resolution helpers.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from .models import CandidateProfile, ProjectionConfig, FieldSpec, ProjectionError
from . import normalize as N

_INDEX_RE = re.compile(r"([^\[\]]+)\[(\d+)\]$")
_WILDCARD_RE = re.compile(r"([^\[\]]+)\[\]$")


def _resolve_path(obj: dict, path: str) -> tuple[Any, bool]:
    """
    Resolves a dotted / indexed path against a plain dict (the canonical
    record's .to_dict() form). Supports three segment shapes:
      - "field"          -> dict key lookup
      - "field[N]"        -> dict key lookup, then list index N
      - "field[]"         -> dict key lookup, then MAPS the remaining path
                             over every element of the list (e.g.
                             "skills[].name" -> [s["name"] for s in skills]).
                             A "[]" segment must be the final wildcard in the
                             path; everything after it is resolved per-element.

    Returns (value, found) where found=False means "path did not resolve",
    distinguishing a genuinely-missing path from a present-but-None value.
    """
    segments = path.split(".")
    return _resolve_segments(obj, segments)


def _resolve_segments(current: Any, segments: list[str]) -> tuple[Any, bool]:
    if not segments:
        return current, True

    seg = segments[0]
    rest = segments[1:]

    m_wild = _WILDCARD_RE.match(seg)
    if m_wild:
        key = m_wild.group(1)
        if not isinstance(current, dict) or key not in current:
            return None, False
        lst = current[key]
        if not isinstance(lst, list):
            return None, False
        if not rest:
            return lst, True
        results = []
        for item in lst:
            val, found = _resolve_segments(item, rest)
            if found:
                results.append(val)
        return results, True

    m_idx = _INDEX_RE.match(seg)
    if m_idx:
        key, idx_str = m_idx.group(1), int(m_idx.group(2))
        if not isinstance(current, dict) or key not in current:
            return None, False
        lst = current[key]
        idx = int(idx_str)
        if not isinstance(lst, list) or idx >= len(lst):
            return None, False
        return _resolve_segments(lst[idx], rest)

    if not isinstance(current, dict) or seg not in current:
        return None, False
    return _resolve_segments(current[seg], rest)


def _apply_normalize(value: Any, kind: str) -> Any:
    """Defensive second-pass normalization at the projection boundary."""
    if value is None or kind in ("none", None):
        return value
    if kind == "E164":
        if isinstance(value, list):
            return [N.normalize_phone_e164(v) for v in value]
        return N.normalize_phone_e164(value)
    if kind == "canonical":
        if isinstance(value, list):
            return [N.normalize_skill_name(v) for v in value]
        return N.normalize_skill_name(value)
    if kind == "ISO3166":
        return N.normalize_country_iso2(value)
    if kind == "YYYY-MM":
        return N.normalize_date_yyyymm(value)
    if kind == "string":
        return N.clean_str(value) if not isinstance(value, str) else value
    if kind == "string[]":
        if isinstance(value, list):
            return [N.clean_str(v) for v in value]
        return [N.clean_str(value)] if value is not None else []
    return value


def _set_output_path(output: dict, path: str, value: Any) -> None:
    """Writes `value` into `output` at a dotted output path, creating nested dicts as needed."""
    segments = path.split(".")
    current = output
    for seg in segments[:-1]:
        current = current.setdefault(seg, {})
    current[segments[-1]] = value


def _field_confidence_lookup(profile: CandidateProfile, canonical_field_root: str) -> Optional[float]:
    matches = [p.confidence for p in profile.provenance if p.field == canonical_field_root]
    return round(max(matches), 3) if matches else None


def project(profile: CandidateProfile, config: Optional[ProjectionConfig]) -> dict:
    """
    Returns the final JSON-serializable dict for this profile, honoring the
    runtime config if provided. Raises ProjectionError only when the config
    explicitly demands "error" semantics (required field missing, or global
    on_missing == "error") -- callers (the CLI) catch this and report a
    structured error rather than crashing.
    """
    canonical_dict = profile.to_dict()

    if config is None:
        return canonical_dict

    output: dict = {}
    for spec in config.fields:
        from_path = spec.from_ or spec.path
        value, found = _resolve_path(canonical_dict, from_path)

        if found and value is not None:
            value = _apply_normalize(value, spec.normalize)

        is_missing = (not found) or value is None or value == [] or value == ""

        if is_missing:
            effective_policy = "error" if spec.required else config.on_missing
            if effective_policy == "omit":
                continue
            if effective_policy == "error":
                raise ProjectionError(
                    f"Required/missing field '{spec.path}' (from='{from_path}') could not be resolved."
                )
            # "null" (default)
            _set_output_path(output, spec.path, None)
        else:
            _set_output_path(output, spec.path, value)

        if config.include_confidence:
            root_field = from_path.split("[")[0].split(".")[0]
            conf = _field_confidence_lookup(profile, root_field)
            _set_output_path(output, f"{spec.path}__confidence", conf)

    return output


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class ValidationResult:
    def __init__(self, valid: bool, warnings: list[str]):
        self.valid = valid
        self.warnings = warnings


_DEFAULT_REQUIRED_TOP_LEVEL = {"candidate_id", "overall_confidence"}


def validate_default_schema(record: dict) -> ValidationResult:
    """
    Lightweight structural validation for the DEFAULT (unprojected) schema:
    checks required top-level keys exist and the well-known list/number
    fields have the right Python type. This intentionally degrades to
    warnings, never exceptions -- "validate output before returning it;
    degrade gracefully" -- callers may still choose to treat warnings as
    fatal via --strict.
    """
    warnings: list[str] = []

    for key in _DEFAULT_REQUIRED_TOP_LEVEL:
        if key not in record:
            warnings.append(f"missing required field: {key}")

    list_fields = ["emails", "phones", "skills", "experience", "education", "provenance"]
    for f in list_fields:
        if f in record and not isinstance(record[f], list):
            warnings.append(f"field '{f}' should be a list, got {type(record[f]).__name__}")

    if "overall_confidence" in record:
        oc = record["overall_confidence"]
        if not isinstance(oc, (int, float)) or not (0.0 <= float(oc) <= 1.0):
            warnings.append(f"overall_confidence out of range or non-numeric: {oc!r}")

    for p in record.get("phones", []) or []:
        if isinstance(p, str) and not p.startswith("+"):
            warnings.append(f"phone '{p}' is not in E.164 format")

    return ValidationResult(valid=(len(warnings) == 0), warnings=warnings)


def validate_projected(record: dict, config: ProjectionConfig) -> ValidationResult:
    """Checks the projected output actually contains every non-omitted required field."""
    warnings: list[str] = []
    for spec in config.fields:
        value, found = _resolve_path(record, spec.path)
        if spec.required and (not found or value is None):
            warnings.append(f"required projected field '{spec.path}' is missing in output")
    return ValidationResult(valid=(len(warnings) == 0), warnings=warnings)
