"""Zero-token AST-without-import tool scanner and SQLite FTS5 GoSkills router.

Implements progressive-disclosure tool discovery grounded in Xu et al. (2026) capability tiers,
Zeng et al. (2026) GoSkills 4-field contracts (Start / Support / Check / Avoid), and Kolluru et al.
(2026) non-echoing weighted BM25 ranking over flat/curated intent metadata.
"""
from __future__ import annotations

import ast
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PORTABILITY_TIERS = ("READY_TO_BORROW", "PATTERN_ONLY", "INTERNAL_LOCKED")


@dataclass(slots=True)
class GoSkillsPackage:
    """Structured skill/tool package following the GoSkills 4-field operational contract."""

    package_id: str
    title: str
    owner: str
    domain: str
    tier: str
    start_cmd: str
    support: str
    check_cmd: str
    avoid: str
    intent_keywords: list[str] = field(default_factory=list)
    equivalent_owners: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_id": self.package_id,
            "title": self.title,
            "owner": self.owner,
            "domain": self.domain,
            "tier": self.tier,
            "start": self.start_cmd,
            "support": self.support,
            "check": self.check_cmd,
            "avoid": self.avoid,
            "intent_keywords": self.intent_keywords,
            "equivalent_owners": self.equivalent_owners,
        }


def extract_script_metadata(script_path: Path) -> dict[str, Any]:
    """Extract docstring, CLI subcommands, and flags via `ast.parse()` without importing."""
    source = script_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(script_path))
    doc = (ast.get_docstring(tree) or "").strip()
    summary = doc.splitlines()[0].strip() if doc else ""

    subcommands: list[str] = []
    flags: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = ""
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id

        if func_name == "add_parser" and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                if first.value not in subcommands:
                    subcommands.append(first.value)
        elif func_name == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                    if arg.value not in flags:
                        flags.append(arg.value)

    return {
        "file": str(script_path),
        "name": script_path.name,
        "summary": summary,
        "docstring": doc[:600],
        "subcommands": subcommands,
        "flags": sorted(flags),
    }


class GoSkillsRouter:
    """In-memory or file-backed SQLite FTS5 BM25 router for cross-workflow tool packages."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            DROP TABLE IF EXISTS packages_meta;
            DROP TABLE IF EXISTS packages_fts;
            CREATE TABLE packages_meta (
                package_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                owner TEXT NOT NULL,
                domain TEXT NOT NULL,
                tier TEXT NOT NULL,
                start_cmd TEXT NOT NULL,
                support TEXT NOT NULL,
                check_cmd TEXT NOT NULL,
                avoid TEXT NOT NULL,
                equivalent_owners TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE packages_fts USING fts5(
                package_id UNINDEXED,
                title,
                intent_keywords,
                support,
                domain,
                tokenize='porter unicode61'
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def index_packages(self, packages: list[GoSkillsPackage]) -> int:
        """Index curated GoSkills packages into SQLite FTS5."""
        self._init_schema()
        for pkg in packages:
            if pkg.tier not in PORTABILITY_TIERS:
                raise ValueError(f"Invalid tier '{pkg.tier}' for {pkg.package_id}")
            self.conn.execute(
                """
                INSERT INTO packages_meta
                (package_id, title, owner, domain, tier, start_cmd, support, check_cmd, avoid, equivalent_owners)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pkg.package_id,
                    pkg.title,
                    pkg.owner,
                    pkg.domain,
                    pkg.tier,
                    pkg.start_cmd,
                    pkg.support,
                    pkg.check_cmd,
                    pkg.avoid,
                    ",".join(pkg.equivalent_owners),
                ),
            )
            self.conn.execute(
                """
                INSERT INTO packages_fts (package_id, title, intent_keywords, support, domain)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    pkg.package_id,
                    pkg.title,
                    " ".join(pkg.intent_keywords),
                    pkg.support,
                    pkg.domain,
                ),
            )
        self.conn.commit()
        return len(packages)

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        active_owner: str | None = None,
        include_locked: bool = False,
    ) -> dict[str, Any]:
        """Search packages using weighted BM25 with context-aware suppression."""
        t0 = time.perf_counter()
        tokens = [tok for tok in "".join(ch if ch.isalnum() else " " for ch in query.lower()).split() if len(tok) >= 2]
        if not tokens:
            return {"query": query, "latency_ms": 0.0, "results": []}

        fts_expr = " OR ".join(tokens)
        rows = self.conn.execute(
            """
            SELECT m.*, bm25(packages_fts, 0.0, 4.0, 5.0, 2.0, 1.5) AS rank
            FROM packages_fts f
            JOIN packages_meta m ON m.package_id = f.package_id
            WHERE packages_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
            """,
            (fts_expr, max(limit * 3, 15)),
        ).fetchall()

        results: list[dict[str, Any]] = []
        suppressed: list[str] = []
        for row in rows:
            tier = row["tier"]
            if not include_locked and tier == "INTERNAL_LOCKED":
                continue
            eq = {x.strip() for x in row["equivalent_owners"].split(",") if x.strip()}
            if active_owner and (row["owner"] == active_owner or active_owner in eq):
                suppressed.append(row["package_id"])
                continue
            results.append(
                {
                    "package_id": row["package_id"],
                    "title": row["title"],
                    "owner": row["owner"],
                    "domain": row["domain"],
                    "tier": tier,
                    "bm25_score": round(float(row["rank"]), 4),
                    "contract": {
                        "Start": row["start_cmd"],
                        "Support": row["support"],
                        "Check": row["check_cmd"],
                        "Avoid": row["avoid"],
                    },
                }
            )
            if len(results) >= limit:
                break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "query": query,
            "latency_ms": elapsed_ms,
            "suppressed_local_equivalents": suppressed,
            "results": results,
        }
