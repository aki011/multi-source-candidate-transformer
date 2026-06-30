#!/usr/bin/env python3
"""
cli.py
======
Thin command-line surface for the Multi-Source Candidate Data Transformer.

Usage examples
--------------
# Default schema, structured-only:
python -m transformer.cli --csv sample_data/recruiter_export.csv

# Both source groups + a custom projection config:
python -m transformer.cli \
    --csv sample_data/recruiter_export.csv \
    --resume-txt sample_data/recruiter_notes.txt \
    --config sample_data/example_config.json

# ATS JSON + GitHub:
python -m transformer.cli --ats-json sample_data/ats_blob.json --github octocat
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import ProjectionConfig
from .pipeline import SourceInputs, run_pipeline


def _read_optional(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        print(f"warning: input file not found, skipping source: {path_str}", file=sys.stderr)
        return None
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        print(f"warning: could not read {path_str}: {e}", file=sys.stderr)
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transform messy multi-source candidate data into one clean canonical profile per candidate."
    )
    parser.add_argument("--csv", dest="csv_path", help="Path to a recruiter CSV export (structured source).")
    parser.add_argument("--ats-json", dest="ats_json_path", help="Path to an ATS JSON blob (structured source).")
    parser.add_argument("--resume-txt", dest="resume_txt_path", help="Path to free-text resume/recruiter notes (unstructured source).")
    parser.add_argument("--linkedin-text", dest="linkedin_text_path", help="Path to LinkedIn profile text/HTML export (unstructured source).")
    parser.add_argument("--resume-pdf", dest="resume_pdf_path", help="Path to a PDF resume (unstructured source).")
    parser.add_argument("--github", dest="github_username", help="GitHub username or profile URL (unstructured source).")
    parser.add_argument("--config", dest="config_path", help="Path to a runtime projection config JSON file (optional).")
    parser.add_argument("--strict", action="store_true", help="Treat validation warnings as pipeline errors.")
    parser.add_argument("--pretty", action="store_true", default=True, help="Pretty-print JSON output (default: on).")
    parser.add_argument("--out", dest="out_path", help="Write JSON output to this file instead of stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    resume_pdf_path = None
    if args.resume_pdf_path:
        if Path(args.resume_pdf_path).exists():
            resume_pdf_path = args.resume_pdf_path
        else:
            print(f"warning: input file not found, skipping source: {args.resume_pdf_path}", file=sys.stderr)

    inputs = SourceInputs(
        recruiter_csv_text=_read_optional(args.csv_path),
        ats_json_text=_read_optional(args.ats_json_path),
        resume_text=_read_optional(args.resume_txt_path),
        linkedin_text=_read_optional(args.linkedin_text_path),
        resume_pdf_path=resume_pdf_path,
        github_username_or_url=args.github_username,
    )

    config = None
    if args.config_path:
        config_text = _read_optional(args.config_path)
        if config_text:
            try:
                config = ProjectionConfig.from_dict(json.loads(config_text))
            except json.JSONDecodeError as e:
                print(f"error: --config file is not valid JSON: {e}", file=sys.stderr)
                return 2

    if not any([
        inputs.recruiter_csv_text, inputs.ats_json_text, inputs.resume_text,
        inputs.linkedin_text, inputs.resume_pdf_path, inputs.github_username_or_url,
    ]):
        print("warning: no usable sources provided; emitting an empty placeholder profile.", file=sys.stderr)

    result = run_pipeline(inputs, config=config, strict=args.strict)

    output_records = result.projected if config is not None else result.profiles
    payload = {
        "candidates": output_records,
        "warnings": result.warnings,
        "errors": result.errors,
    }

    text = json.dumps(payload, indent=2 if args.pretty else None, ensure_ascii=False)
    if args.out_path:
        Path(args.out_path).write_text(text, encoding="utf-8")
        print(f"Wrote {len(output_records)} candidate(s) to {args.out_path}", file=sys.stderr)
    else:
        print(text)

    for w in result.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    for e in result.errors:
        print(f"ERROR: {e}", file=sys.stderr)

    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
