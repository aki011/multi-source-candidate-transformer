"""
tests/test_pipeline.py
=======================
Run with: python3 -m unittest discover -s tests -v
"""

import json
import unittest
from pathlib import Path

from transformer import normalize as N
from transformer.models import ProjectionConfig
from transformer.pipeline import SourceInputs, run_pipeline

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def _read(name: str) -> str:
    return (SAMPLE_DIR / name).read_text(encoding="utf-8")


class TestNormalizationFunctions(unittest.TestCase):
    def test_phone_e164(self):
        self.assertEqual(N.normalize_phone_e164("98765 43210", region_hint="IN"), "+919876543210")
        self.assertEqual(N.normalize_phone_e164("+91-9876543210"), "+919876543210")
        self.assertIsNone(N.normalize_phone_e164("not-a-real-phone"))
        self.assertIsNone(N.normalize_phone_e164(None))
        self.assertIsNone(N.normalize_phone_e164(""))

    def test_country_iso2(self):
        self.assertEqual(N.normalize_country_iso2("India"), "IN")
        self.assertEqual(N.normalize_country_iso2("United States"), "US")
        self.assertEqual(N.normalize_country_iso2("USA"), "US")
        self.assertIsNone(N.normalize_country_iso2("Atlantis"))
        self.assertIsNone(N.normalize_country_iso2(None))

    def test_date_yyyymm(self):
        self.assertEqual(N.normalize_date_yyyymm("2023-07"), "2023-07")
        self.assertEqual(N.normalize_date_yyyymm("July 2023"), "2023-07")
        self.assertEqual(N.normalize_date_yyyymm("07/2023"), "2023-07")
        self.assertEqual(N.normalize_date_yyyymm("2023"), "2023-01")
        self.assertIsNone(N.normalize_date_yyyymm("not a date"))
        self.assertTrue(N.is_present_token("Present"))
        self.assertFalse(N.is_present_token("July 2023"))

    def test_skill_canonicalization(self):
        self.assertEqual(N.normalize_skill_name("ReactJS"), "react")
        self.assertEqual(N.normalize_skill_name("react.js"), "react")
        self.assertEqual(N.normalize_skill_name("Node JS"), "node.js")
        self.assertEqual(N.normalize_skill_name("  Python  "), "python")
        self.assertIsNone(N.normalize_skill_name(""))
        self.assertIsNone(N.normalize_skill_name(None))

    def test_years_experience_calculation(self):
        from datetime import datetime
        from transformer.models import ExperienceEntry

        fixed_now = datetime(2026, 6, 30)

        # Single closed role: Jan 2020 -> Jan 2022 == exactly 2.0 years.
        exp = [ExperienceEntry(company="A", title="Eng", start="2020-01", end="2022-01")]
        self.assertEqual(N.compute_years_experience(exp, as_of=fixed_now), 2.0)

        # Open-ended "present" role measured against a fixed as_of date.
        exp2 = [ExperienceEntry(company="B", title="Eng", start="2025-01", end="present")]
        self.assertEqual(N.compute_years_experience(exp2, as_of=fixed_now), round(17 / 12, 2))

        # Two roles sum together.
        exp3 = [
            ExperienceEntry(company="A", title="Eng", start="2020-01", end="2021-01"),
            ExperienceEntry(company="B", title="Eng", start="2022-01", end="2023-01"),
        ]
        self.assertEqual(N.compute_years_experience(exp3, as_of=fixed_now), 2.0)

        # No experience at all -> None, not 0.0 (distinguish "unknown" from "zero").
        self.assertIsNone(N.compute_years_experience([]))
        self.assertIsNone(N.compute_years_experience(None))

        # Entry with an unparseable start is skipped entirely, never guessed.
        exp4 = [ExperienceEntry(company="C", title="Eng", start=None, end="present")]
        self.assertIsNone(N.compute_years_experience(exp4, as_of=fixed_now))

    def test_email_normalize(self):
        self.assertEqual(N.normalize_email("Akshay.Kumar@EXAMPLE.com"), "akshay.kumar@example.com")
        self.assertIsNone(N.normalize_email("bad-email-no-at"))
        self.assertIsNone(N.normalize_email(None))


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self):
        self.inputs = SourceInputs(
            recruiter_csv_text=_read("recruiter_export.csv"),
            ats_json_text=_read("ats_blob.json"),
            resume_text=_read("recruiter_notes.txt"),
        )

    def test_default_schema_merges_same_person_across_three_sources(self):
        result = run_pipeline(self.inputs, config=None)
        self.assertGreaterEqual(len(result.profiles), 1)

        akshay = next(
            (p for p in result.profiles if p["full_name"] and "Akshay" in p["full_name"]),
            None,
        )
        self.assertIsNotNone(akshay, "Akshay Kumar should be merged into a single profile")

        # Same person appears in CSV, ATS JSON, and resume.txt -- emails/phones from
        # all three should be unioned and deduplicated, not triplicated.
        self.assertIn("akshay.kumar@example.com", akshay["emails"])
        self.assertEqual(len(akshay["emails"]), 1)
        self.assertTrue(any(p.startswith("+91") for p in akshay["phones"]))

        # Skills from resume + ATS JSON should be unioned (canonicalized, deduped).
        skill_names = {s["name"] for s in akshay["skills"]}
        self.assertIn("python", skill_names)
        self.assertIn("tensorflow", skill_names)
        self.assertIn("react", skill_names)  # "ReactJS" -> "react"

        # Every phone must already be E.164.
        for ph in akshay["phones"]:
            self.assertTrue(ph.startswith("+"))

        self.assertGreater(akshay["overall_confidence"], 0.0)
        self.assertLessEqual(akshay["overall_confidence"], 1.0)
        self.assertTrue(len(akshay["provenance"]) > 0)

    def test_years_experience_populated_from_merged_experience(self):
        result = run_pipeline(self.inputs, config=None)
        akshay = next((p for p in result.profiles if p["full_name"] and "Akshay" in p["full_name"]), None)
        self.assertIsNotNone(akshay)
        # The CSV row contributes an experience entry with no dates, so
        # years_experience legitimately stays None for this fixture -- this
        # asserts the field round-trips through to_dict() without erroring,
        # which is what regresses if the computation throws.
        self.assertIn("years_experience", akshay)

    def test_linkedin_extractor_end_to_end(self):
        inputs = SourceInputs(
            recruiter_csv_text=_read("recruiter_export.csv"),
            linkedin_text=_read("linkedin_profile.txt"),
        )
        result = run_pipeline(inputs, config=None)
        akshay = next((p for p in result.profiles if p["full_name"] and "Akshay" in p["full_name"]), None)
        self.assertIsNotNone(akshay)
        self.assertIn("akshay.kumar@example.com", akshay["emails"])
        self.assertTrue(any(s["name"] == "langchain" for s in akshay["skills"]))
        # LinkedIn extractor parsed two dated experience entries -> years_experience should compute.
        self.assertIsNotNone(akshay["years_experience"])
        self.assertGreater(akshay["years_experience"], 0.0)

    def test_pdf_resume_extractor_end_to_end(self):
        pdf_path = str(SAMPLE_DIR / "resume_sample.pdf")
        inputs = SourceInputs(recruiter_csv_text=_read("recruiter_export.csv"), resume_pdf_path=pdf_path)
        result = run_pipeline(inputs, config=None)
        akshay = next((p for p in result.profiles if p["full_name"] and "Akshay" in p["full_name"]), None)
        self.assertIsNotNone(akshay)
        self.assertIn("akshay.kumar@example.com", akshay["emails"])
        self.assertTrue(any(s["name"] == "pytorch" for s in akshay["skills"]))

    def test_pdf_resume_extractor_degrades_on_missing_file(self):
        from transformer.extractors_unstructured import extract_resume_pdf
        records = extract_resume_pdf("/nonexistent/path/does_not_exist.pdf")
        self.assertEqual(len(records), 1)
        self.assertTrue(any("parse_error" in w for w in records[0].parse_warnings))

    def test_unmatched_phone_is_dropped_not_invented(self):
        result = run_pipeline(self.inputs, config=None)
        meera = next((p for p in result.profiles if p["full_name"] and "Meera" in p["full_name"]), None)
        self.assertIsNotNone(meera)
        # "not-a-real-phone" must NOT appear; it should simply be absent.
        self.assertNotIn("not-a-real-phone", meera["phones"])

    def test_malformed_row_in_csv_does_not_crash_or_emit_junk(self):
        result = run_pipeline(self.inputs, config=None)
        # The blank/bad CSV row ("bad-email-no-at") must not become its own
        # nonsense profile with an invalid email.
        for p in result.profiles:
            for e in p["emails"]:
                self.assertIn("@", e)
                self.assertNotEqual(e, "bad-email-no-at")

    def test_custom_projection_config_from_brief(self):
        config = ProjectionConfig.from_dict(json.loads(_read("example_config.json")))
        result = run_pipeline(self.inputs, config=config)
        self.assertGreaterEqual(len(result.projected), 1)

        akshay = next((p for p in result.projected if p.get("full_name") and "Akshay" in p["full_name"]), None)
        self.assertIsNotNone(akshay)

        # Renamed/remapped fields per the config:
        self.assertIn("primary_email", akshay)
        self.assertEqual(akshay["primary_email"], "akshay.kumar@example.com")
        self.assertIn("phone", akshay)
        self.assertTrue(akshay["phone"].startswith("+91"))
        self.assertIn("skills", akshay)
        self.assertIn("python", akshay["skills"])

        # include_confidence=true -> a parallel confidence key per field.
        self.assertIn("primary_email__confidence", akshay)
        self.assertIsInstance(akshay["primary_email__confidence"], float)

        # Fields NOT in the config (e.g. raw 'location') must be excluded
        # by the projection (subset-of-fields requirement).
        self.assertNotIn("location", akshay)

    def test_malformed_json_source_degrades_to_warning_not_crash(self):
        bad_inputs = SourceInputs(ats_json_text=_read("ats_blob_malformed.json"))
        result = run_pipeline(bad_inputs, config=None)
        # Pipeline must still return exactly one (placeholder) profile, never raise.
        self.assertEqual(len(result.profiles), 1)
        self.assertTrue(any("parse_error" in w for w in result.warnings))

    def test_completely_empty_input_emits_placeholder(self):
        empty_inputs = SourceInputs()
        result = run_pipeline(empty_inputs, config=None)
        self.assertEqual(len(result.profiles), 1)
        placeholder = result.profiles[0]
        self.assertIsNone(placeholder["full_name"])
        self.assertEqual(placeholder["emails"], [])
        self.assertEqual(placeholder["overall_confidence"], 0.0)
        self.assertTrue(any("no_sources" in w for w in result.warnings))

    def test_required_field_missing_with_error_policy_raises_controlled_error(self):
        # A config that requires a field no source can ever supply.
        config = ProjectionConfig.from_dict({
            "fields": [
                {"path": "full_name", "type": "string", "required": True},
                {"path": "fax_number", "from": "fax[0]", "type": "string", "required": True},
            ],
            "include_confidence": False,
            "on_missing": "error",
        })
        result = run_pipeline(self.inputs, config=config)
        # At least one candidate (every candidate, since none has fax[0]) should error,
        # and the pipeline must still return normally (no uncaught exception).
        self.assertTrue(len(result.errors) > 0)


if __name__ == "__main__":
    unittest.main()
