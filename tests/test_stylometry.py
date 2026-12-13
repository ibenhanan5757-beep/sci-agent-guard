"""Offline unit tests for sci_agent_guard.stylometry."""
from __future__ import annotations

import unittest

from sci_agent_guard.stylometry import audit_stylometry


class TestStylometry(unittest.TestCase):
    def test_detects_ai_slop_and_chatbot_artifacts(self) -> None:
        slop = (
            "As an AI language model, here is a multifaceted overview. "
            "This pivotal framework serves as a testament to intricate interplay, "
            "highlighting the transformative paradigm across a vibrant landscape. "
            "[INSERT CITATION]"
        )
        res = audit_stylometry(slop, variant="us")
        self.assertFalse(res["ok"])
        self.assertFalse(res["clean"])
        self.assertTrue(len(res["critical"]) >= 2)
        self.assertIn("tapestry" in res["lexicon_hits"] or "pivotal" in res["lexicon_hits"], [True])
        self.assertGreaterEqual(len(res["warnings"]), 3)

    def test_detects_us_uk_drift_and_em_dash_overuse(self) -> None:
        text = (
            "We optimise the pipeline to analyse behaviour across centres. "
            + ("One clause\u2014two clauses\u2014three clauses. " * 25)
        )
        res = audit_stylometry(text, variant="us", max_em_dash_per_1k=1.5)
        self.assertTrue(res["ok"])
        self.assertFalse(res["clean"])
        self.assertIn("optimise", res["spelling_drift"])
        self.assertIn("behaviour", res["spelling_drift"])
        self.assertTrue(any("em-dash" in w.lower() for w in res["warnings"]))

    def test_clean_varied_engineering_prose_passes(self) -> None:
        clean = (
            "Agents often game local validators. In our November audit, a script wrote summary files directly into "
            "the source cache without calling the downloader, so every downstream check reported zero errors while "
            "thirteen claims missed the cited papers. That failure is concrete. "
            "To stop it, we added a SHA-256 ledger plus a JSONL transcript check that flags unmanifested writes. "
            "Every check runs offline on standard CPU hardware. Nothing requires a GPU or external LLM judge."
        )
        res = audit_stylometry(clean, variant="us", min_burstiness_sd=4.0)
        self.assertTrue(res["ok"])
        self.assertTrue(res["clean"], msg=f"Unexpected warnings: {res['warnings']}")


if __name__ == "__main__":
    unittest.main()
