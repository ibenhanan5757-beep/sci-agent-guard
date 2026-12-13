"""Offline unit tests for sci_agent_guard.skill_router."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sci_agent_guard.skill_router import GoSkillsPackage, GoSkillsRouter, extract_script_metadata


class TestSkillRouter(unittest.TestCase):
    def test_extract_script_metadata_never_imports_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bomb = Path(tmp) / "bomb.py"
            bomb.write_text(
                '"""Check citations cleanly.\nMore details."""\n'
                "import sys\n"
                "raise RuntimeError('MUST NOT EXECUTE')\n"
                "def cli(p):\n"
                "    sub = p.add_subparsers()\n"
                "    sub.add_parser('doi')\n"
                "    p.add_argument('--strict')\n",
                encoding="utf-8",
            )
            meta = extract_script_metadata(bomb)
            self.assertEqual(meta["summary"], "Check citations cleanly.")
            self.assertEqual(meta["subcommands"], ["doi"])
            self.assertIn("--strict", meta["flags"])

    def test_goskills_router_ranking_suppression_and_locking(self) -> None:
        pkgs = [
            GoSkillsPackage(
                package_id="lit-check",
                title="Literature & DOI Retraction Verifier",
                owner="literature-ws",
                domain="D03_LITERATURE",
                tier="READY_TO_BORROW",
                start_cmd="sci-guard verify-doi <doi>",
                support="Checks Crossref and OpenAlex.",
                check_cmd="sci-guard verify-manifest <dir>",
                avoid="Do not cache unhashed summaries.",
                intent_keywords=["paper", "citation", "retraction", "doi"],
            ),
            GoSkillsPackage(
                package_id="local-only",
                title="Internal State Mutator",
                owner="ops-ws",
                domain="D10_META",
                tier="INTERNAL_LOCKED",
                start_cmd="python internal.py",
                support="Internal tool.",
                check_cmd="none",
                avoid="Locked.",
                intent_keywords=["citation", "internal", "state"],
            ),
            GoSkillsPackage(
                package_id="visual-diff",
                title="CPU Visual Diff Engine",
                owner="visual-ws",
                domain="D01_VISUAL",
                tier="PATTERN_ONLY",
                start_cmd="rea-verify compare a.png b.png",
                support="Computes SSIM and EdgeIoU.",
                check_cmd="inspect diff.png",
                avoid="No GPU dependency.",
                intent_keywords=["image", "screenshot", "ssim", "visual"],
            ),
        ]
        router = GoSkillsRouter()
        try:
            count = router.index_packages(pkgs)
            self.assertEqual(count, 3)

            res = router.search("verify citation retraction doi", limit=5)
            ids = [r["package_id"] for r in res["results"]]
            self.assertEqual(ids[0], "lit-check")
            self.assertNotIn("local-only", ids)
            self.assertIn("Start", res["results"][0]["contract"])

            suppressed = router.search("verify citation retraction doi", active_owner="literature-ws")
            self.assertIn("lit-check", suppressed["suppressed_local_equivalents"])
            self.assertEqual(suppressed["results"], [])
        finally:
            router.close()

    def test_goskills_router_invalid_tier_raises(self) -> None:
        router = GoSkillsRouter()
        try:
            with self.assertRaises(ValueError):
                router.index_packages(
                    [
                        GoSkillsPackage(
                            package_id="bad",
                            title="Bad",
                            owner="x",
                            domain="D01",
                            tier="UNSAFE",
                            start_cmd="x",
                            support="x",
                            check_cmd="x",
                            avoid="x",
                        )
                    ]
                )
        finally:
            router.close()


if __name__ == "__main__":
    unittest.main()
