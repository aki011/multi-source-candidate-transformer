# Multi-Source Candidate Data Transformer

Eightfold Engineering Intern (Jul-Dec 2026) — Assignment submission.

Turns messy candidate data from multiple recruiter/ATS/social sources into
one clean, deduplicated, confidence-scored canonical profile per candidate,
with full field-level provenance and an optional runtime projection config.

## Install

```bash
cd eightfold_transformer
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Python 3.10+ required (uses `list[...]`/`X | Y` typing syntax).

## Run — default schema, all five source types

```bash
python3 -m transformer.cli \
  --csv sample_data/recruiter_export.csv \
  --ats-json sample_data/ats_blob.json \
  --resume-txt sample_data/recruiter_notes.txt \
  --linkedin-text sample_data/linkedin_profile.txt \
  --resume-pdf sample_data/resume_sample.pdf
```

This covers **all four listed unstructured source types** (GitHub profile,
LinkedIn profile text/HTML, PDF resume, and free-text resume/recruiter notes)
plus **both structured source types** (Recruiter CSV, ATS JSON) -- satisfying
"at least one from each group" several times over. `extract_resume_pdf`
extracts text via `pypdf` and reuses `extract_resume_text`'s heuristics
directly, since the container format (.txt vs .pdf) never changes how the
content itself should be read. `extract_linkedin_text` accepts either plain
exported profile text or simple profile HTML (tags are stripped first) and
layers LinkedIn-specific line-order conventions (name, then headline, then
location, then an "X at Y (Mon YYYY - Mon YYYY)" experience pattern) on top
of the same base heuristics.

GitHub extraction also works (`--github <username>`) and requires outbound
internet to `api.github.com`; it degrades to a warning, not a crash, if the
network/API is unavailable.

## Run — with a custom runtime projection config

```bash
python3 -m transformer.cli \
  --csv sample_data/recruiter_export.csv \
  --ats-json sample_data/ats_blob.json \
  --resume-txt sample_data/recruiter_notes.txt \
  --config sample_data/example_config.json
```

`sample_data/example_config.json` is the exact config shape from the
assignment brief (field subset, renaming via `from`, per-field `normalize`,
`include_confidence`, `on_missing`).

## Run — edge cases

```bash
# Malformed JSON source: pipeline keeps running, reports a warning, no crash.
python3 -m transformer.cli --ats-json sample_data/ats_blob_malformed.json

# Completely empty input set: emits one schema-valid all-null placeholder.
python3 -m transformer.cli
```

## Output

JSON is printed to stdout (or written to `--out path.json`) as:

```json
{
  "candidates": [ ...one object per detected candidate, default or projected shape... ],
  "warnings": [ "...non-fatal issues encountered..." ],
  "errors": [ "...only present if --strict or a required projected field could not resolve..." ]
}
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

`tests/test_pipeline.py` covers: end-to-end merge of the three same-person
sample sources into one cluster, the default-config example, the custom
projection config from the brief, the malformed-JSON edge case, the
empty-input edge case, and unit-level checks on the normalization functions
(E.164, ISO-3166, YYYY-MM dates, skill canonicalization).

## Design decisions & scope

See the accompanying one-page design document
(`AkshayMakhija_akshay.makhija343@gmail.com_Eightfold.pdf`) for the full
architecture, schema/normalization rules, merge/confidence policy,
projection-layer mechanics, and edge-case handling rationale.

**Design decisions worth knowing:** `years_experience` is a derived field
(see `normalize.compute_years_experience`), not extracted directly -- it sums
month-spans across the merged, deduplicated experience list, treating
"present" as the run's current date, and returns `null` (never `0.0`) when no
entry has a parseable start date, so "unknown" is never confused with "zero
experience." The CLI omits the optional minimal UI in favor of a clean CLI,
per the brief's stated lower priority on that surface.
