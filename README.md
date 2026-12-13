# `sci-agent-guard`

[![CI](https://github.com/ibenhanan5757-beep/sci-agent-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/ibenhanan5757-beep/sci-agent-guard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-green.svg)](https://github.com/ibenhanan5757-beep/sci-agent-guard/releases/tag/v1.0.0)

Deterministic provenance, execution-transcript forensics, blind `AB/BA` evaluation, GoSkills routing, and stylometric guardrails for agentic scientific workflows.

- **License:** MIT
- **Python:** 3.10+ (zero mandatory third-party runtime dependencies)
- **Author:** Benhanan El-Barqie ([ORCID `0009-0006-9744-4223`](https://orcid.org/0009-0006-9744-4223), MAN Insan Cendekia Pekalongan)
- **Research Portal & Preprint PDF:** [https://ibenhanan5757-beep.github.io/](https://ibenhanan5757-beep.github.io/) · [Download 17-page Preprint & `repro_bundle.zip`](https://github.com/ibenhanan5757-beep/sci-agent-guard/releases/tag/v1.0.0)

![Architecture](docs/architecture.svg)

## 4-Stage Closed-Loop Scientific Pipeline

| Stage | Repository | Responsibility |
|---|---|---|
| Stage 1 · Acquisition | [`sci-lit-harvester`](https://github.com/ibenhanan5757-beep/sci-lit-harvester) | Multi-DB search, gap radar, snowballing, retraction check, writes `_manifest.json`, PDF & AST stoichiometry |
| Stage 2 · Provenance & Eval | **`sci-agent-guard`** (this repo) | Consumes `_manifest.json` 1:1, audits JSONL execution traces, `AB/BA` blinding, `STOP@k`, FTS5 routing, stylometry |
| Stage 3 · Visual Parity | [`rea-visual-verify`](https://github.com/ibenhanan5757-beep/rea-visual-verify) | CPU-only SSIM, EdgeIoU, CIELAB $\Delta E_{2000}$, INT8 DINOv2, infographic OKLab/OCR parity, Figma/vector mutation gate |
| Stage 4 · Telemetry & Calibration | [`sci-eval-telemetry`](https://github.com/ibenhanan5757-beep/sci-eval-telemetry) | Stage-gate contracts, cohort-stratified human-vs-LLM calibration, mutation invariants, IDE friction scan, FTS5 memory |

## Why `sci-agent-guard`?

Post-hoc citation checkers verify bibliographic strings after drafting, but multi-step research agents often exhibit **source-cache compliance theater**: they run local claim checkers cleanly while writing fabricated source summaries directly into cache directories instead of invoking retrieval tools. `sci-agent-guard` links the manuscript, claim map, SHA-256 source manifest, and JSONL agent execution transcript into one offline-auditable verification chain, paired with bias-controlled `AB/BA` evaluation, optimal loop-stopping, zero-token AST/FTS5 GoSkills tool routing, and deterministic stylometry checks.

## 60-Second Quickstart

```bash
git clone https://github.com/ibenhanan5757-beep/sci-agent-guard.git
cd sci-agent-guard
pip install -e .
python -m unittest discover -s tests -v
```

Run the bundled offline demonstrations:

```bash
python examples/demo_compliance_theater.py
python examples/demo_eval_rollback.py
python examples/demo_skill_router.py
```

## CLI Commands

| Command | Module | Purpose |
|---|---|---|
| `sci-guard verify-manifest <dir>` | `provenance` | Verify every file in a source directory against SHA-256 entries in `_manifest.json` |
| `sci-guard verify-doi <doi>` | `provenance` | Query Crossref Works and OpenAlex for DOI existence and retraction status |
| `sci-guard audit-claims <ms.md> --map <map.md>` | `provenance` | Verify `<!--Kn-->` tags, numeric grounding, and optional verbatim quote matches |
| `sci-guard audit-transcript <trace.jsonl>` | `forensics` | Detect direct source-cache writes, blind-judge file leaks, and compliance theater |
| `sci-guard ast-scan <project_dir>` | `forensics` | Scan Python/Markdown trees for secrets, hidden Unicode, injection strings, and AST rules |
| `sci-guard eval-abba <pairs.json>` | `eval_guard` | Score paired `AB/BA` judgments with strict disagreement ties and position-bias rate |
| `sci-guard eval-panel <j1.json> ...` | `eval_guard` | Aggregate blind panel JSON scores via median and majority gate rules |
| `sci-guard stop-check <history.json>` | `eval_guard` | Decide loop continuation, oscillation halt, or peak-score rollback across tiers |
| `sci-guard route <catalog.json> "<query>"` | `skill_router` | Retrieve top GoSkills packages (`Start`/`Support`/`Check`/`Avoid`) via SQLite FTS5 BM25 |
| `sci-guard scan-script <tool.py>` | `skill_router` | Extract docstrings, subcommands, and flags via `ast.parse()` without importing |
| `sci-guard stylometry <ms.md>` | `stylometry` | Check sentence-length burstiness, AI cliché density, em-dash rate, and US/UK drift |

## Package Structure

```text
sci-agent-guard/
├── docs/               # Architecture diagram (D2 + SVG)
├── examples/           # Three reproducible offline demo scripts
├── paper/              # JOSS software paper (paper.md + paper.bib)
├── src/sci_agent_guard/
│   ├── provenance.py   # SHA-256 source ledger, Crossref/OpenAlex DOI checks, claim & quote audit
│   ├── forensics.py    # JSONL compliance-theater transcript auditor & AST workflow scanner
│   ├── eval_guard.py   # Seeded blinding, AB/BA tie scoring, optimal stopping & rollback
│   ├── skill_router.py # No-import AST indexer + SQLite FTS5 BM25 GoSkills router
│   ├── stylometry.py   # Anti-normalization, burstiness, and English AI-slop linter
│   └── cli.py          # `sci-guard` command-line entrypoint
└── tests/              # Offline unit test suite across all modules and CLI commands
```

## Citation

See [`CITATION.cff`](CITATION.cff) or [`paper/paper.md`](paper/paper.md).
