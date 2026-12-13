"""Command-line interface for sci-agent-guard."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .eval_guard import aggregate_judge_panels, decide_loop, score_pairwise_abba
from .forensics import audit_transcript, scan_workflow_ast
from .provenance import (
    audit_claims_against_map,
    audit_verbatim_quotes,
    query_crossref_doi,
    query_openalex_work,
    verify_manifest,
)
from .skill_router import GoSkillsPackage, GoSkillsRouter, extract_script_metadata
from .stylometry import audit_stylometry


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sci-guard",
        description="Deterministic provenance, transcript forensics, blind AB/BA evaluation, and GoSkills routing guardrails.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_man = sub.add_parser("verify-manifest", help="Verify SHA-256 checksums in a source directory")
    p_man.add_argument("source_dir", type=Path)
    p_man.add_argument(
        "--reject-abstract-only",
        action="store_true",
        help="Reject abstract-only / metadata-only files below --min-fulltext-words",
    )
    p_man.add_argument("--min-fulltext-words", type=int, default=250)

    p_doi = sub.add_parser("verify-doi", help="Query Crossref + OpenAlex for DOI existence and retraction status")
    p_doi.add_argument("doi")

    p_claims = sub.add_parser("audit-claims", help="Audit manuscript <!--Kn--> tags and numbers against claim map")
    p_claims.add_argument("manuscript", type=Path)
    p_claims.add_argument("--map", required=True, type=Path, dest="claim_map")
    p_claims.add_argument("--sources", type=Path, help="Optional source directory for verbatim quote checking")

    p_tr = sub.add_parser("audit-transcript", help="Audit JSONL agent transcript for compliance theater")
    p_tr.add_argument("transcript", type=Path)

    p_ast = sub.add_parser("ast-scan", help="Scan workflow folder for hardcoded secrets, hidden Unicode, and AST invariants")
    p_ast.add_argument("project_dir", type=Path)

    p_ab = sub.add_parser("eval-abba", help="Score paired AB/BA blind judgments with position-bias correction")
    p_ab.add_argument("comparisons_json", type=Path)

    p_panel = sub.add_parser("eval-panel", help="Aggregate blind judge panel JSON outputs by median score")
    p_panel.add_argument("panel_json", nargs="+", type=Path)

    p_stop = sub.add_parser("stop-check", help="Evaluate refinement history for optimal stopping and peak rollback")
    p_stop.add_argument("history_json", type=Path)
    p_stop.add_argument("--mode", default="standard", choices=("budget", "standard", "max"))

    p_route = sub.add_parser("route", help="Search a GoSkills JSON catalog with SQLite FTS5 BM25")
    p_route.add_argument("catalog_json", type=Path)
    p_route.add_argument("query")
    p_route.add_argument("--owner", help="Suppress packages owned by active workspace")
    p_route.add_argument("--limit", type=int, default=5)

    p_meta = sub.add_parser("scan-script", help="Extract CLI metadata from a Python script using ast.parse without import")
    p_meta.add_argument("script", type=Path)

    p_style = sub.add_parser("stylometry", help="Audit an English markdown file for AI-slop tells and burstiness")
    p_style.add_argument("markdown", type=Path)
    p_style.add_argument("--variant", default="us", choices=("us", "uk"))

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-manifest":
        res = verify_manifest(
            args.source_dir,
            reject_abstract_only=args.reject_abstract_only,
            min_fulltext_words=args.min_fulltext_words,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    if args.command == "verify-doi":
        res = {
            "crossref": query_crossref_doi(args.doi),
            "openalex": query_openalex_work(args.doi),
        }
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["crossref"].get("found") or res["openalex"].get("found") else 1

    if args.command == "audit-claims":
        ms = args.manuscript.read_text(encoding="utf-8-sig")
        cm = args.claim_map.read_text(encoding="utf-8-sig")
        res: dict = {"claims": audit_claims_against_map(ms, cm)}
        ok = res["claims"]["ok"]
        if args.sources:
            q_res = audit_verbatim_quotes(cm, args.sources)
            res["verbatim_quotes"] = q_res
            ok = ok and q_res["ok"]
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if args.command == "audit-transcript":
        res = audit_transcript(args.transcript)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    if args.command == "ast-scan":
        res = scan_workflow_ast(args.project_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    if args.command == "eval-abba":
        data = json.loads(args.comparisons_json.read_text(encoding="utf-8-sig"))
        print(json.dumps(score_pairwise_abba(data), indent=2, ensure_ascii=False))
        return 0

    if args.command == "eval-panel":
        panels = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.panel_json]
        print(json.dumps(aggregate_judge_panels(panels), indent=2, ensure_ascii=False))
        return 0

    if args.command == "stop-check":
        hist = json.loads(args.history_json.read_text(encoding="utf-8-sig"))
        print(json.dumps(decide_loop(hist, mode=args.mode), indent=2, ensure_ascii=False))
        return 0

    if args.command == "route":
        raw_pkgs = json.loads(args.catalog_json.read_text(encoding="utf-8-sig"))
        pkgs = [GoSkillsPackage(**p) for p in raw_pkgs]
        router = GoSkillsRouter()
        try:
            router.index_packages(pkgs)
            res = router.search(args.query, limit=args.limit, active_owner=args.owner)
        finally:
            router.close()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "scan-script":
        print(json.dumps(extract_script_metadata(args.script), indent=2, ensure_ascii=False))
        return 0

    if args.command == "stylometry":
        txt = args.markdown.read_text(encoding="utf-8-sig")
        res = audit_stylometry(txt, variant=args.variant)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
