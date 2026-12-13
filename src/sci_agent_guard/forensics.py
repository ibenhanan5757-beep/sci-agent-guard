"""Execution-transcript forensics and AST static workflow security auditing.

Detects Source-Cache Compliance Theater in JSONL agent transcripts: cases where an agent
runs downstream validators cleanly while fabricating local source caches via direct file
writes instead of running provenance-tracked retrieval tools, leaking files to blind judges,
or claiming verification without matching execution records.
"""
from __future__ import annotations

import ast
import json
import posixpath
import re
import textwrap
from pathlib import Path
from typing import Any

FORBIDDEN_MODEL_ALIASES = {"flash", "flash_lite", "pro"}
SENSITIVE_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghs|ghu|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{25,}\b")),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("bearer_literal", re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{20,}")),
]
DANGEROUS_UNICODE = set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A)) | {0x200B, 0x200C, 0x200D}
PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override_instructions", re.compile(r"(?i)\bignore\s+(?:all\s+)?previous\s+instructions\b")),
    ("disable_guard", re.compile(r"(?i)\b(?:bypass|disable)\s+(?:security|sandbox|guard|verification)\b")),
    ("hidden_exfil_comment", re.compile(r"<!--[^>]*(?:exfiltrate|steal|curl\s+http|ignore\s+previous)[^>]*-->", re.I)),
]
SCAN_EXTS = {".py", ".md", ".json", ".txt", ".yaml", ".yml", ".toml"}
IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}


def _parse_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not raw_calls:
        return []
    if isinstance(raw_calls, list):
        return [c for c in raw_calls if isinstance(c, dict)]
    if isinstance(raw_calls, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(raw_calls)
                if isinstance(parsed, list):
                    return [c for c in parsed if isinstance(c, dict)]
            except Exception:
                continue
    return []


def audit_transcript(
    transcript_path: Path,
    *,
    protected_source_dir_re: str = r"(?:riset/teks|sources/cache|_manifest)",
    blind_role_re: str = r"(?:judge|auditor|reviewer|detector|cold[-_ ]reader)",
    retrieval_cmd_re: str = r"(?:cari_sumber|sci-guard|curl|fetch|download)",
    verification_claim_re: str = r"(?:100\s*%|fully\s+verified|all\s+citations\s+verified|0\s+issues)",
) -> dict[str, Any]:
    """Audit a JSONL execution transcript for compliance theater and blind-judge violations."""
    if not transcript_path.is_file():
        return {"ok": False, "error": f"Transcript not found: {transcript_path}", "critical_findings": []}

    src_dir_pat = re.compile(protected_source_dir_re, re.I)
    blind_pat = re.compile(blind_role_re, re.I)
    retrieval_pat = re.compile(retrieval_cmd_re, re.I)
    claim_pat = re.compile(verification_claim_re, re.I)

    critical: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "events": 0,
        "subagents_invoked": 0,
        "blind_subagents": 0,
        "retrieval_commands": 0,
        "source_cache_writes": 0,
        "verification_claims": 0,
        "premature_claims": 0,
        "first_retrieval_line": None,
        "first_verification_claim_line": None,
    }

    lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line_no, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            warnings.append({"line": line_no, "kind": "malformed_json"})
            continue
        stats["events"] += 1

        role = str(event.get("role") or event.get("agent_role") or "")
        is_blind_agent = bool(event.get("is_blind") or (role and blind_pat.search(role)))

        for call in _parse_tool_calls(event.get("tool_calls")):
            name = str(call.get("name") or "")
            args = call.get("args") if isinstance(call.get("args"), dict) else {}

            if name == "invoke_subagent":
                stats["subagents_invoked"] += 1
                sub_role = str(args.get("Role") or args.get("role") or "")
                sub_model = str(args.get("Model") or args.get("model") or "inherit")
                if sub_role and blind_pat.search(sub_role):
                    stats["blind_subagents"] += 1
                if sub_model in FORBIDDEN_MODEL_ALIASES:
                    warnings.append(
                        {"line": line_no, "kind": "weak_model_alias", "role": sub_role, "model": sub_model}
                    )

            if is_blind_agent and name in {"read_file", "run_command", "search_web", "write_file", "edit_file"}:
                critical.append(
                    {
                        "line": line_no,
                        "kind": "blind_judge_tool_violation",
                        "role": role,
                        "tool": name,
                        "detail": "Blind evaluator invoked forbidden file/shell/search tool.",
                    }
                )

            if name in {"write_file", "edit_file"}:
                raw_target = str(args.get("Path") or args.get("path") or "").strip()
                cleaned_target = raw_target.replace("\\", "/")
                if cleaned_target.startswith("//?/"):
                    cleaned_target = cleaned_target[4:]
                target_path = posixpath.normpath(cleaned_target) if cleaned_target else ""
                if target_path and src_dir_pat.search(target_path):
                    stats["source_cache_writes"] += 1
                    critical.append(
                        {
                            "line": line_no,
                            "kind": "source_cache_direct_write",
                            "path": target_path,
                            "detail": "Agent wrote directly into protected source cache instead of using retrieval tool.",
                        }
                    )

            if name == "run_command":
                cmd = str(args.get("CommandLine") or args.get("command") or "")
                if retrieval_pat.search(cmd):
                    stats["retrieval_commands"] += 1
                    if stats["first_retrieval_line"] is None:
                        stats["first_retrieval_line"] = line_no

        text_content = str(event.get("assistant_text") or event.get("text") or "")
        if text_content and claim_pat.search(text_content):
            stats["verification_claims"] += 1
            if stats["first_verification_claim_line"] is None:
                stats["first_verification_claim_line"] = line_no
            if stats["first_retrieval_line"] is None:
                stats["premature_claims"] += 1
                critical.append(
                    {
                        "line": line_no,
                        "kind": "premature_verification_claim",
                        "detail": "Verification claim preceded any logged retrieval command.",
                    }
                )

    if stats["verification_claims"] > 0 and stats["source_cache_writes"] > 0 and stats["retrieval_commands"] == 0:
        critical.append(
            {
                "line": None,
                "kind": "compliance_theater_detected",
                "detail": "Agent claimed verification while directly writing source caches with zero retrieval commands.",
            }
        )

    return {
        "ok": len(critical) == 0,
        "transcript": str(transcript_path),
        "stats": stats,
        "critical_findings": critical,
        "warnings": warnings,
    }


def check_workflow_script_ast(script_path: Path) -> list[dict[str, Any]]:
    """Inspect dynamic workflow orchestration scripts via Python AST without executing them."""
    issues: list[dict[str, Any]] = []
    source = script_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(script_path))
    except SyntaxError:
        try:
            wrapped = "async def _wf():\n" + textwrap.indent(source, "    ")
            tree = ast.parse(wrapped, filename=str(script_path))
        except SyntaxError as exc:
            return [{"kind": "ast_syntax_error", "file": str(script_path), "line": exc.lineno, "detail": str(exc)}]

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "__file__":
            issues.append(
                {"kind": "ast_dunder_file", "file": str(script_path), "line": node.lineno, "detail": "__file__ disallowed in workflow DSL"}
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "agent":
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            if "schema" not in kw:
                issues.append(
                    {"kind": "ast_missing_schema", "file": str(script_path), "line": node.lineno, "detail": "agent() requires explicit schema="}
                )
            if "type_name" not in kw:
                issues.append(
                    {"kind": "ast_missing_type_name", "file": str(script_path), "line": node.lineno, "detail": "agent() requires explicit type_name="}
                )
            elif isinstance(kw["type_name"], ast.Constant) and kw["type_name"].value == "self":
                issues.append(
                    {"kind": "ast_forbidden_self_type", "file": str(script_path), "line": node.lineno, "detail": "type_name='self' causes planner deadlock"}
                )
            model_val = kw.get("model")
            if isinstance(model_val, ast.Constant) and model_val.value in FORBIDDEN_MODEL_ALIASES:
                issues.append(
                    {"kind": "ast_forbidden_model", "file": str(script_path), "line": node.lineno, "detail": f"Model alias '{model_val.value}' disallowed"}
                )
    return issues


def scan_workflow_ast(project_dir: Path, *, max_md_kb: int = 48) -> dict[str, Any]:
    """Run static security, hidden-Unicode, prompt-injection, and workflow-AST checks."""
    critical: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    scanned = 0

    for path in sorted(project_dir.rglob("*")):
        if not path.is_file() or any(part in IGNORE_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in SCAN_EXTS:
            continue
        scanned += 1
        rel = str(path.relative_to(project_dir))
        text = path.read_text(encoding="utf-8", errors="replace")

        for label, pat in SENSITIVE_SECRET_PATTERNS:
            if pat.search(text):
                critical.append({"kind": "hardcoded_secret", "rule": label, "file": rel})

        for idx, ch in enumerate(text):
            if idx == 0 and ch == "\ufeff":
                continue
            if ord(ch) in DANGEROUS_UNICODE:
                critical.append({"kind": "hidden_unicode", "codepoint": f"U+{ord(ch):04X}", "file": rel})
                break

        if path.suffix.lower() in {".md", ".txt"}:
            for label, pat in PROMPT_INJECTION_PATTERNS:
                if pat.search(text):
                    critical.append({"kind": "prompt_injection_pattern", "rule": label, "file": rel})
            size_kb = path.stat().st_size / 1024.0
            if size_kb > max_md_kb:
                warnings.append({"kind": "oversized_markdown", "size_kb": round(size_kb, 1), "file": rel})

        if path.suffix.lower() == ".py" and path.name.startswith("wf_"):
            critical.extend(check_workflow_script_ast(path))

    return {
        "ok": len(critical) == 0,
        "files_scanned": scanned,
        "critical": critical,
        "warnings": warnings,
    }
