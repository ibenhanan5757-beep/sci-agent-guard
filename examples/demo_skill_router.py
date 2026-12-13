"""Demonstration: zero-token AST script inspection and SQLite FTS5 GoSkills routing."""
from __future__ import annotations

import tempfile
from pathlib import Path

from sci_agent_guard.skill_router import GoSkillsPackage, GoSkillsRouter, extract_script_metadata


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "doi_checker.py"
        sample.write_text(
            '"""Verify DOIs against Crossref and OpenAlex."""\n'
            "import argparse\n"
            "def main():\n"
            "    p = argparse.ArgumentParser()\n"
            "    sub = p.add_subparsers()\n"
            "    sub.add_parser('doi')\n"
            "    p.add_argument('--timeout')\n",
            encoding="utf-8",
        )
        meta = extract_script_metadata(sample)
        print("AST metadata:", meta["summary"], meta["subcommands"], meta["flags"])

    router = GoSkillsRouter()
    try:
        router.index_packages(
            [
                GoSkillsPackage(
                    package_id="lit-doi-verify",
                    title="Crossref & OpenAlex DOI Verifier",
                    owner="literature-pipeline",
                    domain="D03_LITERATURE",
                    tier="READY_TO_BORROW",
                    start_cmd="sci-guard verify-doi <doi>",
                    support="Queries Crossref Works and OpenAlex retraction status.",
                    check_cmd="sci-guard verify-manifest <dir>",
                    avoid="Never write summaries directly into cached source directories.",
                    intent_keywords=["citation", "doi", "retraction", "openalex", "crossref"],
                ),
                GoSkillsPackage(
                    package_id="ab-eval",
                    title="Blind AB/BA Evaluator",
                    owner="eval-pipeline",
                    domain="D09_EVALUATION",
                    tier="READY_TO_BORROW",
                    start_cmd="sci-guard eval-abba comparisons.json",
                    support="Detects position bias by requiring two-way directional agreement.",
                    check_cmd="sci-guard stop-check history.json",
                    avoid="Do not compare raw scores across model families.",
                    intent_keywords=["judge", "position bias", "pairwise", "evaluation"],
                ),
            ]
        )
        res = router.search("check citation retraction doi", limit=3)
        print("Router top hit:", res["results"][0]["package_id"], f"({res['latency_ms']} ms)")
    finally:
        router.close()


if __name__ == "__main__":
    main()
