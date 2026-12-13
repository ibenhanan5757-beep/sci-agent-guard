"""Offline unit tests for sci_agent_guard.provenance."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sci_agent_guard.provenance import (
    audit_claims_against_map,
    audit_verbatim_quotes,
    extract_numeric_tokens,
    normalize_number_token,
    query_crossref_doi,
    query_openalex_work,
    record_download,
    verify_manifest,
)


class _DummyResp:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None


class TestProvenance(unittest.TestCase):
    def test_record_and_verify_manifest_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "teks"
            src_dir.mkdir()
            fpath = src_dir / "paper1.md"
            fpath.write_text("A" * 120, encoding="utf-8")
            entry = record_download(src_dir, fpath, source_url="https://arxiv.org/abs/2605.02964", doi="10.48550/arxiv.2605.02964")
            self.assertEqual(len(entry["sha256"]), 64)
            res = verify_manifest(src_dir)
            self.assertTrue(res["ok"])
            self.assertEqual(res["verified_count"], 1)

    def test_verify_manifest_detects_unmanifested_and_tampered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "teks"
            src_dir.mkdir()
            p1 = src_dir / "good.md"
            p1.write_text("B" * 120, encoding="utf-8")
            record_download(src_dir, p1, source_url="https://example.org/good")

            # Tamper p1 and add unmanifested p2
            p1.write_text("C" * 120, encoding="utf-8")
            (src_dir / "fake.md").write_text("D" * 120, encoding="utf-8")

            res = verify_manifest(src_dir)
            self.assertFalse(res["ok"])
            self.assertEqual(res["unmanifested"], ["fake.md"])
            self.assertEqual(res["corrupted"][0]["filename"], "good.md")

    def test_verify_manifest_detects_missing_and_undersized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "teks"
            src_dir.mkdir()
            tiny = src_dir / "tiny.md"
            tiny.write_text("short", encoding="utf-8")
            record_download(src_dir, tiny, source_url="https://example.org/tiny")
            res = verify_manifest(src_dir, min_bytes=64)
            self.assertFalse(res["ok"])
            self.assertEqual(res["undersized"], ["tiny.md"])

            tiny.unlink()
            res2 = verify_manifest(src_dir)
            self.assertFalse(res2["ok"])
            self.assertEqual(res2["missing"], ["tiny.md"])

    def test_verify_manifest_rejects_html_challenge_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "teks"
            src_dir.mkdir()
            chal = src_dir / "blocked.md"
            chal.write_text(
                "<!DOCTYPE html><html><head><title>403 Forbidden - Cloudflare</title></head>"
                "<body>Just a moment... Verify you are human before continuing.</body></html>",
                encoding="utf-8",
            )
            record_download(src_dir, chal, source_url="https://example.org/blocked")
            res = verify_manifest(src_dir, min_bytes=64)
            self.assertFalse(res["ok"])
            self.assertEqual(res["html_challenges"], ["blocked.md"])

    def test_verify_manifest_rejects_abstract_only_stubs_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "teks"
            src_dir.mkdir()
            abs_file = src_dir / "abstract_stub.md"
            abs_file.write_text(("Short abstract summary of findings without body text. " * 20).strip(), encoding="utf-8")
            record_download(src_dir, abs_file, source_url="https://doi.org/10.1000/abs", fetcher="abstract-openalex")

            # Default mode permits legacy short files; strict FM2 mode rejects them
            self.assertTrue(verify_manifest(src_dir, reject_abstract_only=False)["ok"])
            strict = verify_manifest(src_dir, reject_abstract_only=True)
            self.assertFalse(strict["ok"])
            self.assertEqual(strict["abstract_only"], ["abstract_stub.md"])

            full_dir = Path(tmp) / "full"
            full_dir.mkdir()
            full_file = full_dir / "fulltext.md"
            full_file.write_text(("Verified experimental sentence with empirical telemetry. " * 45).strip(), encoding="utf-8")
            record_download(full_dir, full_file, source_url="https://doi.org/10.1000/full", fetcher="epmc-xml")
            self.assertTrue(verify_manifest(full_dir, reject_abstract_only=True)["ok"])

    def test_normalize_number_token(self) -> None:
        self.assertEqual(normalize_number_token("21.6 %"), "21.6%")
        self.assertEqual(normalize_number_token("1,200.5"), "1200.5")
        self.assertEqual(normalize_number_token("25 percent"), "25%")
        self.assertEqual(normalize_number_token("$4.5 million"), "$4.5million")

    def test_extract_numeric_tokens_skips_plain_citation_years(self) -> None:
        text = "Smith (2024) reported 42.5% accuracy in 2025 across 1,200 trials."
        tokens = extract_numeric_tokens(text)
        self.assertIn("42.5%", tokens)
        self.assertIn("2025", tokens)
        self.assertIn("1,200", tokens)
        self.assertNotIn("2024", tokens)

    def test_audit_claims_against_map_pass_and_failures(self) -> None:
        claim_map = (
            "| ID | Claim | Source | Quote | Status |\n"
            "|---|---|---|---|---|\n"
            "| K1 | Accuracy | S1 | \"achieves 91.96% accuracy in field trials\" | ✅ |\n"
            "| K2 | Pending | S2 | \"latency is 2.8 seconds\" | ⚠️ |\n"
        )
        ok_ms = "The system reaches 91.96% accuracy. <!--K1-->\n"
        self.assertTrue(audit_claims_against_map(ok_ms, claim_map)["ok"])

        bad_ms = (
            "The system reaches 91.96% accuracy. <!--K1-->\n"
            "Repeated ID here. <!--K1-->\n"
            "Unverified claim 2.8 seconds and 77.7% extra. <!--K2, K99-->\n"
        )
        res = audit_claims_against_map(bad_ms, claim_map)
        self.assertFalse(res["ok"])
        self.assertEqual(res["duplicate_ids"], ["K1"])
        self.assertEqual(res["missing_ids"], ["K99"])
        self.assertEqual(res["unverified_ids"], ["K2"])
        self.assertIn("77.7%", res["ungrounded_numbers"])

    def test_audit_verbatim_quotes_matches_disk_and_catches_fabrication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "teks"
            src_dir.mkdir()
            (src_dir / "paper.md").write_text(
                "Experiments demonstrate 91.96% accuracy across 400 meter links.", encoding="utf-8"
            )
            good_map = (
                "| ID | Claim | Source | Quote | Status |\n"
                "|---|---|---|---|---|\n"
                "| K1 | Acc | S1 | \"91.96% accuracy across 400 meter links\" | ✅ |\n"
            )
            self.assertTrue(audit_verbatim_quotes(good_map, src_dir)["ok"])

            bad_map = (
                "| ID | Claim | Source | Quote | Status |\n"
                "|---|---|---|---|---|\n"
                "| K1 | Acc | S1 | \"fabricated 99.9% LoRa 14-day battery backup\" | ✅ |\n"
            )
            res = audit_verbatim_quotes(bad_map, src_dir)
            self.assertFalse(res["ok"])
            self.assertEqual(res["missing_quotes"][0]["id"], "K1")

    @patch("urllib.request.urlopen")
    def test_query_crossref_doi_mocked(self, mock_urlopen) -> None:
        mock_urlopen.return_value = _DummyResp(
            {
                "message": {
                    "DOI": "10.18653/v1/2025.acl-long.71",
                    "title": ["HALoGEN: Fantastic LLM Hallucinations"],
                    "author": [{"given": "Abhilasha", "family": "Ravichander"}],
                    "published-print": {"date-parts": [[2025, 7]]},
                    "container-title": ["ACL"],
                    "update-to": [],
                }
            }
        )
        res = query_crossref_doi("https://doi.org/10.18653/v1/2025.acl-long.71")
        self.assertTrue(res["found"])
        self.assertEqual(res["year"], 2025)
        self.assertFalse(res["retracted"])

    @patch("urllib.request.urlopen")
    def test_query_openalex_work_mocked(self, mock_urlopen) -> None:
        mock_urlopen.return_value = _DummyResp(
            {
                "id": "https://openalex.org/W123",
                "title": "Test Work",
                "publication_year": 2026,
                "cited_by_count": 17,
                "is_retracted": False,
                "open_access": {"is_oa": True, "oa_url": "https://arxiv.org/pdf/2605.06978"},
            }
        )
        res = query_openalex_work("10.48550/arxiv.2605.06978")
        self.assertTrue(res["found"])
        self.assertTrue(res["is_oa"])
        self.assertEqual(res["cited_by_count"], 17)


if __name__ == "__main__":
    unittest.main()
