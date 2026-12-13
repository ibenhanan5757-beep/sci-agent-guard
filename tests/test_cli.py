"""Offline CLI integration tests for sci_agent_guard.cli."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sci_agent_guard.cli import main
from sci_agent_guard.provenance import record_download


class TestCli(unittest.TestCase):
    def test_cli_verify_manifest_and_audit_claims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "teks"
            src.mkdir()
            p = src / "s1.txt"
            p.write_text(
                "Verified benchmark dataset contains 480 samples with 95.2% precision across five cross-validation folds.",
                encoding="utf-8",
            )
            record_download(src, p, source_url="https://example.org/s1")

            cmap = root / "map.md"
            cmap.write_text(
                "| ID | Claim | Source | Quote | Status |\n"
                "|---|---|---|---|---|\n"
                "| K1 | Prec | S1 | \"480 samples with 95.2% precision\" | ✅ |\n",
                encoding="utf-8",
            )
            ms = root / "ms.md"
            ms.write_text("We measured 95.2% precision across samples. <!--K1-->\n", encoding="utf-8")

            self.assertEqual(main(["verify-manifest", str(src)]), 0)
            self.assertEqual(main(["audit-claims", str(ms), "--map", str(cmap), "--sources", str(src)]), 0)

    def test_cli_eval_abba_stop_check_route_and_stylometry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = root / "pairs.json"
            pairs.write_text(json.dumps([{"a": "A", "b": "B", "winner": "A"}, {"a": "B", "b": "A", "winner": "A"}]), encoding="utf-8")
            self.assertEqual(main(["eval-abba", str(pairs)]), 0)

            hist = root / "hist.json"
            hist.write_text(json.dumps([{"round": 1, "score": 8.2, "critical": 0, "major": 1}]), encoding="utf-8")
            self.assertEqual(main(["stop-check", str(hist), "--mode", "max"]), 0)

            cat = root / "cat.json"
            cat.write_text(
                json.dumps(
                    [
                        {
                            "package_id": "p1",
                            "title": "Citation Checker",
                            "owner": "lit",
                            "domain": "D03",
                            "tier": "READY_TO_BORROW",
                            "start_cmd": "sci-guard verify-doi",
                            "support": "Checks DOI",
                            "check_cmd": "sci-guard verify-manifest",
                            "avoid": "none",
                            "intent_keywords": ["citation", "doi"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            self.assertEqual(main(["route", str(cat), "citation doi"]), 0)

            md = root / "clean.md"
            md.write_text("Short claim. Longer explanatory sentence with concrete metrics and zero fluff.", encoding="utf-8")
            self.assertEqual(main(["stylometry", str(md)]), 0)

    def test_cli_help_subprocess(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-m", "sci_agent_guard.cli", "--help"],
            cwd=str(repo_root),
            env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("audit-transcript", proc.stdout)


if __name__ == "__main__":
    unittest.main()
