"""
merge.py
========
Takes the full list of ExtractedRecord objects from every source, runs each
through normalization, groups them into candidate clusters using the match
key cascade, and merges each cluster into one CandidateProfile with
provenance + confidence populated.
"""

from __future__ import annotations

from typing import Optional
from rapidfuzz import fuzz

from .models import (
    CandidateProfile, ExtractedRecord, ProvenanceEntry, SkillEntry,
    ExperienceEntry, EducationEntry, Location, Links,
)
from . import normalize as N

NAME_MATCH_THRESHOLD = 92  # token-sort ratio (0-100) for fuzzy name matching


# ---------------------------------------------------------------------------
# Step 1: normalize one ExtractedRecord's raw dict into a "clean" dict, while
# recording per-field provenance entries and per-field confidence.
# ---------------------------------------------------------------------------

def _normalize_record(rec: ExtractedRecord) -> tuple[dict, list[ProvenanceEntry]]:
    raw = rec.raw or {}
    prov: list[ProvenanceEntry] = []
    clean: dict = {}

    def add_prov(field_name: str, method: str, confidence: float):
        prov.append(ProvenanceEntry(field=field_name, source=rec.source_name, method=method, confidence=round(confidence, 3)))

    base_conf = rec.source_weight

    # full_name
    name = N.normalize_name(raw.get("full_name"))
    if name:
        clean["full_name"] = name
        add_prov("full_name", "title_case_normalize", base_conf)

    # emails
    emails = [e for e in (N.normalize_email(x) for x in raw.get("emails", [])) if e]
    if emails:
        clean["emails"] = emails
        for _ in emails:
            add_prov("emails", "lowercase_normalize", base_conf)

    # phones -- region hint comes from a country if we already extracted one for this source
    location_raw = raw.get("location_raw")
    country_hint = N.normalize_country_iso2(location_raw) if location_raw else None
    phones = []
    for p in raw.get("phones", []):
        formatted = N.normalize_phone_e164(p, region_hint=country_hint)
        if formatted:
            phones.append(formatted)
            add_prov("phones", "e164_normalize", base_conf)
        elif N.clean_str(p):
            add_prov("phones", "phone_unparseable_dropped", base_conf * 0.3)
    if phones:
        clean["phones"] = phones

    # location
    if location_raw:
        country = N.normalize_country_iso2(location_raw)
        clean["location"] = Location(city=None, region=None, country=country)
        add_prov("location.country", "iso3166_lookup" if country else "iso3166_unmatched", base_conf if country else base_conf * 0.4)
    elif isinstance(raw.get("location"), dict):
        loc = raw["location"]
        country = N.normalize_country_iso2(loc.get("country")) if loc.get("country") else None
        clean["location"] = Location(city=N.clean_str(loc.get("city")), region=N.clean_str(loc.get("region")), country=country)
        add_prov("location", "structured_copy", base_conf)

    # links
    links_raw = raw.get("links") or {}
    if any(links_raw.values()):
        clean["links"] = Links(
            linkedin=N.clean_str(links_raw.get("linkedin")),
            github=N.clean_str(links_raw.get("github")),
            portfolio=N.clean_str(links_raw.get("portfolio")),
            other=[o for o in (N.clean_str(x) for x in links_raw.get("other", [])) if o],
        )
        add_prov("links", "url_copy", base_conf)

    # headline
    headline = N.clean_str(raw.get("headline"))
    if headline:
        clean["headline"] = headline
        add_prov("headline", "trim_normalize", base_conf)

    # skills
    skills = [s for s in (N.normalize_skill_name(x) for x in raw.get("skills", [])) if s]
    if skills:
        clean["skills"] = skills
        for _ in skills:
            add_prov("skills", "canonical_alias_map", base_conf)

    # experience
    exp_list = []
    for e in raw.get("experience", []):
        if not isinstance(e, dict):
            continue
        company = N.clean_str(e.get("company"))
        title = N.clean_str(e.get("title"))
        if not (company or title):
            continue
        start = N.normalize_date_yyyymm(e.get("start"))
        end_raw = e.get("end")
        end = "present" if N.is_present_token(end_raw) else N.normalize_date_yyyymm(end_raw)
        exp_list.append(ExperienceEntry(company=company, title=title, start=start, end=end, summary=N.clean_str(e.get("summary"))))
        add_prov("experience", "structured_copy", base_conf)
    if exp_list:
        clean["experience"] = exp_list

    # education
    edu_list = []
    for e in raw.get("education", []):
        if not isinstance(e, dict):
            continue
        institution = N.clean_str(e.get("institution"))
        if not institution:
            continue
        end_year = None
        if e.get("end_year") is not None:
            try:
                end_year = int(e["end_year"])
            except (TypeError, ValueError):
                end_year = None
        edu_list.append(EducationEntry(
            institution=institution, degree=N.clean_str(e.get("degree")),
            field=N.clean_str(e.get("field")), end_year=end_year,
        ))
        add_prov("education", "structured_copy", base_conf)
    if edu_list:
        clean["education"] = edu_list

    # parse warnings from the extractor itself become low-confidence provenance
    for w in rec.parse_warnings:
        add_prov("_source", w, 0.0)

    return clean, prov


# ---------------------------------------------------------------------------
# Step 2: match-key cascade to decide which cleaned records belong together.
# ---------------------------------------------------------------------------

def _match_key_candidates(clean: dict) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Returns (email_key, phone_key, name_fold, company_fold) for clustering."""
    email_key = clean["emails"][0] if clean.get("emails") else None
    phone_key = clean["phones"][0] if clean.get("phones") else None
    name_fold = N.fold_for_match(clean.get("full_name")) or None
    company_fold = None
    if clean.get("experience"):
        company_fold = N.fold_for_match(clean["experience"][0].company) or None
    return email_key, phone_key, name_fold, company_fold


def _cluster_records(cleaned: list[dict]) -> list[list[int]]:
    """
    Groups indices of `cleaned` records into clusters using the priority
    cascade: exact email -> exact phone -> fuzzy name + matching company.
    Returns a list of clusters, each a list of indices into `cleaned`.
    """
    n = len(cleaned)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    keys = [_match_key_candidates(c) for c in cleaned]

    for i in range(n):
        for j in range(i + 1, n):
            email_i, phone_i, name_i, company_i = keys[i]
            email_j, phone_j, name_j, company_j = keys[j]

            if email_i and email_j and email_i == email_j:
                union(i, j)
                continue
            if phone_i and phone_j and phone_i == phone_j:
                union(i, j)
                continue
            if name_i and name_j and company_i and company_j and company_i == company_j:
                if fuzz.token_sort_ratio(name_i, name_j) >= NAME_MATCH_THRESHOLD:
                    union(i, j)
                    continue
            # Fallback: same name fold alone, very high bar, only when neither
            # record has any other identifying info to avoid false positives
            # on common names.
            if (name_i and name_j and name_i == name_j
                    and not (email_i or phone_i) and not (email_j or phone_j)):
                union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    return list(clusters.values())


# ---------------------------------------------------------------------------
# Step 3: merge one cluster's cleaned dicts + provenance into one CandidateProfile.
# ---------------------------------------------------------------------------

def _field_confidence(prov_entries: list[ProvenanceEntry], field_name: str) -> float:
    matching = [p.confidence for p in prov_entries if p.field == field_name]
    if not matching:
        return 0.0
    base = max(matching)
    corroboration_bonus = min(0.05 * (len(matching) - 1), 0.15)
    return min(base + corroboration_bonus, 1.0)


def _merge_cluster(cleaned_subset: list[dict], prov_subset: list[list[ProvenanceEntry]]) -> CandidateProfile:
    profile = CandidateProfile()
    all_prov: list[ProvenanceEntry] = [p for sub in prov_subset for p in sub]

    # --- scalar fields: highest-confidence source wins, ties -> latest write ---
    def best_scalar(field_name: str):
        best_val, best_conf = None, -1.0
        for clean, prov in zip(cleaned_subset, prov_subset):
            if field_name not in clean or clean[field_name] is None:
                continue
            conf = max((p.confidence for p in prov if p.field == field_name), default=0.0)
            if conf >= best_conf:  # >= -> "ties break toward most recently ingested"
                best_val, best_conf = clean[field_name], conf
        return best_val

    profile.full_name = best_scalar("full_name")
    profile.headline = best_scalar("headline")
    loc = best_scalar("location")
    profile.location = loc if isinstance(loc, Location) else Location()
    links = best_scalar("links")
    profile.links = links if isinstance(links, Links) else Links()

    # --- list fields: union + dedupe, best-confidence value moved to index 0 ---
    def union_list(field_name: str, key=lambda x: x):
        seen: dict = {}
        for clean, prov in zip(cleaned_subset, prov_subset):
            values = clean.get(field_name) or []
            field_confs = [p.confidence for p in prov if p.field == field_name]
            conf = max(field_confs) if field_confs else 0.0
            for v in values:
                k = key(v)
                if k not in seen or conf > seen[k][1]:
                    seen[k] = (v, conf)
        ordered = sorted(seen.values(), key=lambda vc: -vc[1])
        return [v for v, _ in ordered]

    profile.emails = union_list("emails")
    profile.phones = union_list("phones")

    skill_names = union_list("skills")
    skill_sources: dict[str, list[str]] = {}
    skill_conf: dict[str, float] = {}
    for clean, prov in zip(cleaned_subset, prov_subset):
        for v in clean.get("skills", []) or []:
            confs = [p.confidence for p in prov if p.field == "skills"]
            c = max(confs) if confs else 0.0
            skill_sources.setdefault(v, [])
            skill_conf[v] = max(skill_conf.get(v, 0.0), c)
        for prov_entry in prov:
            if prov_entry.field == "skills":
                for v in clean.get("skills", []) or []:
                    if prov_entry.source not in skill_sources.setdefault(v, []):
                        skill_sources[v].append(prov_entry.source)
    profile.skills = [
        SkillEntry(name=s, confidence=skill_conf.get(s, 0.0), sources=skill_sources.get(s, []))
        for s in skill_names
    ]

    exp_entries: list[ExperienceEntry] = []
    seen_exp = set()
    for clean in cleaned_subset:
        for e in clean.get("experience", []) or []:
            key = (N.fold_for_match(e.company), N.fold_for_match(e.title))
            if key in seen_exp:
                continue
            seen_exp.add(key)
            exp_entries.append(e)
    profile.experience = exp_entries

    edu_entries: list[EducationEntry] = []
    seen_edu = set()
    for clean in cleaned_subset:
        for e in clean.get("education", []) or []:
            key = (N.fold_for_match(e.institution), N.fold_for_match(e.degree))
            if key in seen_edu:
                continue
            seen_edu.add(key)
            edu_entries.append(e)
    profile.education = edu_entries

    profile.provenance = [p for p in all_prov if p.field != "_source"]

    # --- years_experience: derived from the merged, deduplicated experience list ---
    profile.years_experience = N.compute_years_experience(profile.experience)
    if profile.years_experience is not None:
        # Confidence mirrors the experience field's own confidence since this
        # is a pure derivation from already-normalized experience entries.
        add_years_conf = _field_confidence(all_prov, "experience")
        all_prov.append(ProvenanceEntry(field="years_experience", source="derived", method="sum_experience_durations", confidence=round(add_years_conf, 3)))
        profile.provenance.append(all_prov[-1])

    # --- overall_confidence ---
    populated_fields = ["full_name", "emails", "phones", "headline", "skills", "experience", "education", "location", "links"]
    field_confs = []
    for f in populated_fields:
        val = getattr(profile, f, None)
        if val:
            field_confs.append(_field_confidence(all_prov, f if f not in ("emails", "phones", "skills") else f))
    overall = (sum(field_confs) / len(field_confs)) if field_confs else 0.0
    required_missing = not (profile.full_name and (profile.emails or profile.phones))
    if required_missing:
        overall = max(overall - 0.1, 0.0)
    profile.overall_confidence = overall

    return profile


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def merge_records(records: list[ExtractedRecord]) -> list[CandidateProfile]:
    """
    Normalizes every ExtractedRecord, clusters them into the same-person
    groups, and returns one CandidateProfile per cluster.

    Robustness: if `records` is empty (every source missing/empty/garbage),
    returns a single all-null placeholder profile with overall_confidence=0
    rather than an empty list, so downstream projection/validation always
    has exactly one schema-valid record to work with.
    """
    if not records:
        placeholder = CandidateProfile()
        placeholder.provenance = [ProvenanceEntry(field="_source", source="none", method="no_sources", confidence=0.0)]
        placeholder.overall_confidence = 0.0
        return [placeholder]

    cleaned: list[dict] = []
    prov_per_record: list[list[ProvenanceEntry]] = []
    for rec in records:
        clean, prov = _normalize_record(rec)
        cleaned.append(clean)
        prov_per_record.append(prov)

    clusters = _cluster_records(cleaned)

    profiles = []
    for indices in clusters:
        subset_clean = [cleaned[i] for i in indices]
        subset_prov = [prov_per_record[i] for i in indices]
        profiles.append(_merge_cluster(subset_clean, subset_prov))
    return profiles
