"""
extractors_unstructured.py
============================
Parsers for unstructured/semi-unstructured source types:
  - Recruiter notes / resume free text (.txt)
  - GitHub profile (public REST API: name, bio, repos, languages)

(LinkedIn profile URL and PDF/DOCX resume parsing follow the same shape as
ResumeTextExtractor below; .txt and GitHub are implemented fully here to
satisfy "at least one unstructured source" with working, testable code --
the same regex/heuristic approach generalizes directly to LinkedIn HTML or
docx-extracted text, which is why ResumeTextExtractor is written to accept
*any* plain-text blob regardless of its original file format.)
"""

from __future__ import annotations

import json
import re
import urllib.request
import urllib.error
from typing import Any, Optional

from .models import ExtractedRecord

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(\+?\d[\d \-\(\)]{8,15}\d)")
GITHUB_URL_RE = re.compile(r"github\.com/([A-Za-z0-9-]+)", re.IGNORECASE)
LINKEDIN_URL_RE = re.compile(r"linkedin\.com/in/[A-Za-z0-9-_/]+", re.IGNORECASE)

# A small controlled vocabulary used to spot skills inside free text. Real
# deployments would use a much larger curated/learned skill taxonomy; this
# keeps the demo deterministic and dependency-free.
KNOWN_SKILL_TOKENS = [
    "python", "java", "javascript", "typescript", "react", "react.js", "reactjs",
    "node.js", "nodejs", "sql", "postgresql", "postgres", "mysql", "mongodb",
    "aws", "gcp", "azure", "docker", "kubernetes", "tensorflow", "pytorch",
    "machine learning", "nlp", "langchain", "langgraph", "fastapi", "flask",
    "django", "pandas", "numpy", "redis", "git", "c++", "c#", "go", "golang",
]


def extract_resume_text(text: str, source_label: str = "resume_txt") -> list[ExtractedRecord]:
    """
    Free-text resume / recruiter notes extractor. Uses conservative regex
    heuristics: first plausible "Name-looking" line, the first email/phone
    found, a github/linkedin URL if present, and any known skill tokens that
    literally appear in the text. Anything not confidently found is left
    None/empty rather than guessed.
    """
    if not text or not text.strip():
        return []

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    full_name = None
    for ln in lines[:5]:  # a name is almost always near the top of a resume/notes blob
        if EMAIL_RE.search(ln) or PHONE_RE.search(ln):
            continue
        words = ln.split()
        if 1 < len(words) <= 4 and all(w[:1].isalpha() for w in words) and not ln.endswith(":"):
            full_name = ln
            break

    email_match = EMAIL_RE.search(text)
    phone_match = PHONE_RE.search(text)
    github_match = GITHUB_URL_RE.search(text)
    linkedin_match = LINKEDIN_URL_RE.search(text)

    lower_text = text.lower()
    found_skills = sorted({tok for tok in KNOWN_SKILL_TOKENS if tok in lower_text})

    headline = None
    headline_keywords = ("engineer", "developer", "scientist", "intern", "analyst", "manager")
    for ln in lines[:8]:
        if any(k in ln.lower() for k in headline_keywords) and len(ln) < 80:
            headline = ln
            break

    raw = {
        "full_name": full_name,
        "emails": [email_match.group(0)] if email_match else [],
        "phones": [phone_match.group(0)] if phone_match else [],
        "headline": headline,
        "skills": found_skills,
        "links": {
            "github": f"https://github.com/{github_match.group(1)}" if github_match else None,
            "linkedin": f"https://{linkedin_match.group(0)}" if linkedin_match else None,
        },
    }

    return [
        ExtractedRecord(
            source_name=source_label,
            source_type="unstructured",
            source_weight=0.6,
            raw=raw,
        )
    ]


def extract_linkedin_text(text: str, source_label: str = "linkedin") -> list[ExtractedRecord]:
    """
    LinkedIn profile extractor. Accepts either raw exported/copy-pasted
    profile text (the common case when a recruiter pastes a profile into
    a notes field) or simple LinkedIn profile HTML. We strip HTML tags if
    present, then apply LinkedIn-specific heuristics on top of the same
    line-based parsing used for resumes: LinkedIn text exports conventionally
    start with "Name", then "Headline", then "Location", in that order, which
    lets us extract more confidently than a generic resume blob.
    """
    if not text or not text.strip():
        return []

    # Strip simple HTML tags/entities if this looks like an HTML export rather
    # than already-plain text, so the same line-based heuristics work on both.
    if "<" in text and ">" in text:
        text = re.sub(r"<script.*?</script>", " ", text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<style.*?</style>", " ", text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<[^>]+>", "\n", text)
        text = re.sub(r"&amp;", "&", text)
        text = re.sub(r"&nbsp;", " ", text)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    # LinkedIn convention: name is line 1, headline is line 2 (when both look plausible).
    full_name = None
    headline = None
    if lines:
        candidate_name = lines[0]
        words = candidate_name.split()
        if 1 < len(words) <= 5 and not EMAIL_RE.search(candidate_name) and not PHONE_RE.search(candidate_name):
            full_name = candidate_name
    if len(lines) > 1:
        candidate_headline = lines[1]
        if len(candidate_headline) < 120 and not EMAIL_RE.search(candidate_headline):
            headline = candidate_headline

    email_match = EMAIL_RE.search(text)
    phone_match = PHONE_RE.search(text)
    github_match = GITHUB_URL_RE.search(text)

    # LinkedIn "Location" line: look for a short line containing a known
    # country-ish token or matching "City, Region, Country" comma pattern.
    location_raw = None
    for ln in lines[2:6]:
        if "," in ln and len(ln) < 60 and not EMAIL_RE.search(ln) and not PHONE_RE.search(ln):
            location_raw = ln
            break

    lower_text = text.lower()
    found_skills = sorted({tok for tok in KNOWN_SKILL_TOKENS if tok in lower_text})

    # "Experience" section heuristic: lines of the form "Title at Company (Mon YYYY - Mon YYYY)"
    experience = []
    exp_line_re = re.compile(
        r"^(?P<title>.+?)\s+at\s+(?P<company>.+?)\s*\(?\s*(?P<start>[A-Za-z]{3,9}\.?\s*\d{4})\s*[-–to]+\s*(?P<end>[A-Za-z]{3,9}\.?\s*\d{4}|[Pp]resent)\)?$",
        re.IGNORECASE,
    )
    for ln in lines:
        m = exp_line_re.match(ln)
        if m:
            experience.append({
                "company": m.group("company").strip(),
                "title": m.group("title").strip(),
                "start": m.group("start").strip(),
                "end": m.group("end").strip(),
                "summary": None,
            })

    raw = {
        "full_name": full_name,
        "emails": [email_match.group(0)] if email_match else [],
        "phones": [phone_match.group(0)] if phone_match else [],
        "headline": headline,
        "location_raw": location_raw,
        "skills": found_skills,
        "experience": experience,
        "links": {"linkedin": source_label, "github": f"https://github.com/{github_match.group(1)}" if github_match else None},
    }

    return [
        ExtractedRecord(
            source_name=source_label,
            source_type="unstructured",
            source_weight=0.65,  # slightly higher than free-text resume notes; LinkedIn fields are semi-structured
            raw=raw,
        )
    ]


def extract_resume_pdf(pdf_path: str, source_label: str = "resume_pdf") -> list[ExtractedRecord]:
    """
    Resume PDF extractor. Extracts raw text from the PDF using pypdf (a
    standard, lightweight, pure-Python dependency already required by the
    `pdf` toolchain) and then reuses the exact same heuristics as
    extract_resume_text -- a PDF resume and a .txt resume differ only in
    their container format, not in how we should read their content.

    Robustness: if the file is missing, not a real PDF, encrypted, or has
    no extractable text (e.g. a scanned image with no OCR layer), this
    degrades to a warning-only record rather than raising -- "a missing or
    garbage source must not crash the run."
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return [
            ExtractedRecord(
                source_name=source_label,
                source_type="unstructured",
                source_weight=0.0,
                raw={},
                parse_warnings=["parse_error: pypdf is not installed; cannot read PDF resumes"],
            )
        ]

    try:
        reader = PdfReader(pdf_path)
        if reader.is_encrypted:
            try:
                reader.decrypt("")  # try an empty password; common for non-secured-but-flagged PDFs
            except Exception:
                return [
                    ExtractedRecord(
                        source_name=source_label,
                        source_type="unstructured",
                        source_weight=0.0,
                        raw={},
                        parse_warnings=["parse_error: PDF is encrypted and could not be decrypted"],
                    )
                ]
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:  # noqa: BLE001 - any pypdf/file-system failure must degrade, not crash
        return [
            ExtractedRecord(
                source_name=source_label,
                source_type="unstructured",
                source_weight=0.0,
                raw={},
                parse_warnings=[f"parse_error: could not read PDF ({e})"],
            )
        ]

    if not text or not text.strip():
        return [
            ExtractedRecord(
                source_name=source_label,
                source_type="unstructured",
                source_weight=0.0,
                raw={},
                parse_warnings=["parse_error: PDF contained no extractable text (likely a scanned image with no OCR layer)"],
            )
        ]

    # Reuse the exact same plain-text heuristics; just relabel the source.
    records = extract_resume_text(text, source_label=source_label)
    for r in records:
        r.source_weight = 0.6  # same trust level as a free-text resume; format doesn't change reliability
    return records


def extract_github_profile(username_or_url: str, source_label: str = "github", timeout: float = 6.0) -> list[ExtractedRecord]:
    """
    GitHub profile extractor using the public REST API (no auth token
    required for low-volume, unauthenticated requests). Network or API
    failures degrade to a single warning-only record rather than crashing
    the pipeline -- "a missing or garbage source must not crash the run."
    """
    m = GITHUB_URL_RE.search(username_or_url)
    username = m.group(1) if m else username_or_url.strip().strip("/")

    if not username:
        return []

    try:
        profile = _github_get(f"https://api.github.com/users/{username}", timeout)
        repos = _github_get(f"https://api.github.com/users/{username}/repos?per_page=100", timeout)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as e:
        return [
            ExtractedRecord(
                source_name=f"{source_label}:{username}",
                source_type="unstructured",
                source_weight=0.0,
                raw={},
                parse_warnings=[f"parse_error: github fetch failed ({e})"],
            )
        ]

    if not isinstance(profile, dict) or profile.get("message") == "Not Found":
        return [
            ExtractedRecord(
                source_name=f"{source_label}:{username}",
                source_type="unstructured",
                source_weight=0.0,
                raw={},
                parse_warnings=["parse_error: github user not found"],
            )
        ]

    languages = set()
    if isinstance(repos, list):
        for r in repos:
            lang = r.get("language") if isinstance(r, dict) else None
            if lang:
                languages.add(lang)

    raw = {
        "full_name": profile.get("name"),
        "headline": profile.get("bio"),
        "location_raw": profile.get("location"),
        "links": {"github": profile.get("html_url"), "portfolio": profile.get("blog") or None},
        "skills": sorted(languages),
        "emails": [profile.get("email")] if profile.get("email") else [],
    }

    return [
        ExtractedRecord(
            source_name=f"{source_label}:{username}",
            source_type="unstructured",
            source_weight=0.85,
            raw=raw,
        )
    ]


def _github_get(url: str, timeout: float) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "eightfold-transformer/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return json.loads(body)
