"""sci-agent-guard: deterministic guardrails for agentic scientific workflows."""

from .eval_guard import (
    aggregate_judge_panels,
    blind_shuffle,
    decide_loop,
    normalize_score,
    score_pairwise_abba,
)
from .forensics import audit_transcript, scan_workflow_ast
from .provenance import (
    audit_claims_against_map,
    audit_verbatim_quotes,
    query_crossref_doi,
    query_openalex_work,
    record_download,
    verify_manifest,
)
from .skill_router import GoSkillsRouter, extract_script_metadata
from .stylometry import audit_stylometry

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "GoSkillsRouter",
    "aggregate_judge_panels",
    "audit_claims_against_map",
    "audit_stylometry",
    "audit_transcript",
    "audit_verbatim_quotes",
    "blind_shuffle",
    "decide_loop",
    "extract_script_metadata",
    "normalize_score",
    "query_crossref_doi",
    "query_openalex_work",
    "record_download",
    "scan_workflow_ast",
    "score_pairwise_abba",
    "verify_manifest",
]
