"""
pipeline.py
===========
Wires the seven stages together: Ingest -> Extract -> Normalize -> Merge ->
Confidence -> Project -> Validate/Emit. `run_pipeline` is the single
function the CLI (and tests) call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .models import ExtractedRecord, ProjectionConfig, ProjectionError
from .extractors_structured import extract_recruiter_csv, extract_ats_json
from .extractors_unstructured import extract_resume_text, extract_github_profile, extract_linkedin_text, extract_resume_pdf
from .merge import merge_records
from .project import project, validate_default_schema, validate_projected


@dataclass
class SourceInputs:
    """Raw input payloads. Any of these may be None/empty -- the pipeline must not crash."""
    recruiter_csv_text: Optional[str] = None
    ats_json_text: Optional[str] = None
    resume_text: Optional[str] = None
    linkedin_text: Optional[str] = None
    resume_pdf_path: Optional[str] = None
    github_username_or_url: Optional[str] = None


@dataclass
class PipelineResult:
    profiles: list[dict] = field(default_factory=list)          # default-schema canonical dicts
    projected: list[dict] = field(default_factory=list)         # projected views (== profiles if no config)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _ingest_and_extract(inputs: SourceInputs) -> list[ExtractedRecord]:
    """Ingest + Extract stages combined: every source type is independently
    fault-isolated so one bad source never blocks the others."""
    records: list[ExtractedRecord] = []

    if inputs.recruiter_csv_text:
        records.extend(extract_recruiter_csv(inputs.recruiter_csv_text))

    if inputs.ats_json_text:
        records.extend(extract_ats_json(inputs.ats_json_text))

    if inputs.resume_text:
        records.extend(extract_resume_text(inputs.resume_text))

    if inputs.linkedin_text:
        records.extend(extract_linkedin_text(inputs.linkedin_text))

    if inputs.resume_pdf_path:
        records.extend(extract_resume_pdf(inputs.resume_pdf_path))

    if inputs.github_username_or_url:
        records.extend(extract_github_profile(inputs.github_username_or_url))

    return records


def run_pipeline(inputs: SourceInputs, config: Optional[ProjectionConfig] = None, strict: bool = False) -> PipelineResult:
    """
    Runs the full pipeline end-to-end and returns a PipelineResult containing
    schema-valid JSON-ready dicts for every detected candidate cluster, plus
    any warnings/errors collected along the way.

    `strict=True` turns validation warnings on the default schema into
    pipeline errors (useful for CI); default is to degrade gracefully.
    """
    result = PipelineResult()

    # Ingest + Extract
    extracted = _ingest_and_extract(inputs)
    for rec in extracted:
        for w in rec.parse_warnings:
            result.warnings.append(f"[{rec.source_name}] {w}")

    # Normalize + Merge + Confidence (merge.py owns normalize-then-cluster-then-score)
    candidate_profiles = merge_records(extracted)

    for profile in candidate_profiles:
        for p in profile.provenance:
            if p.field == "_source":
                result.warnings.append(f"[{profile.candidate_id}] {p.method}")
        default_dict = profile.to_dict()
        v = validate_default_schema(default_dict)
        if not v.valid:
            for w in v.warnings:
                result.warnings.append(f"[{profile.candidate_id}] {w}")
            if strict:
                result.errors.append(f"[{profile.candidate_id}] validation failed in strict mode: {v.warnings}")
                continue

        result.profiles.append(default_dict)

        # Project
        try:
            projected_dict = project(profile, config)
        except ProjectionError as e:
            result.errors.append(f"[{profile.candidate_id}] {e}")
            continue

        if config is not None:
            pv = validate_projected(projected_dict, config)
            if not pv.valid:
                for w in pv.warnings:
                    result.warnings.append(f"[{profile.candidate_id}] {w}")
                if strict:
                    result.errors.append(f"[{profile.candidate_id}] projected validation failed in strict mode: {pv.warnings}")
                    continue

        result.projected.append(projected_dict)

    return result
