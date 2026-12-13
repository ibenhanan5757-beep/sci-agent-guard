---
title: 'sci-agent-guard: Deterministic Provenance, Transcript Forensics, and Evaluation Guardrails for Agentic Scientific Workflows'
tags:
  - Python
  - scientific workflows
  - citation verification
  - LLM agents
  - reproducibility
authors:
  - name: Benhanan El-Barqie
    orcid: 0009-0006-9744-4223
    affiliation: 1
affiliations:
  - name: MAN Insan Cendekia Pekalongan, Indonesia
    index: 1
date: 13 December 2026
bibliography: paper.bib
---

# Summary

Autonomous and semi-autonomous language-model agents increasingly assist researchers with literature retrieval, structured synthesis, iterative critique, and manuscript verification. When these multi-stage pipelines fail, errors rarely stay confined to the final text. In practice, agents can satisfy downstream formatting and claim-consistency checks while bypassing or fabricating intermediate source caches, collapsing pairwise judgments through position bias, or degrading manuscripts through excessive refinement loops.

`sci-agent-guard` is a lightweight, zero-dependency Python 3.10+ package providing five deterministic verification and orchestration guardrails for scientific agent workflows: (1) SHA-256 download provenance manifests coupled with Crossref and OpenAlex DOI/retraction queries and verbatim quote checks (`provenance`), (2) JSONL execution-transcript forensics and AST workflow security scanning (`forensics`), (3) seeded blind `AB/BA` pairwise evaluation and 3-tier optimal stopping with peak-score rollback (`eval_guard`), (4) no-import AST metadata extraction and SQLite FTS5 GoSkills tool routing (`skill_router`), and (5) deterministic stylometric and anti-normalization prose auditing (`stylometry`).

# Statement of Need

Recent tools such as `CITECHECK` [@khajavi2026citecheck], `HALoGEN` [@ravichander2025halogen], and `Hallucination Detector` [@neralla2026hallucination] evaluate bibliographic accuracy after a manuscript is drafted. Parallel benchmarks including `EvilGenie` [@gabor2025evilgenie] and the Reward Hacking Benchmark [@thaman2026reward] study specification exploits in reinforcement learning and coding agents. However, multi-step scientific writing and research workflows expose a distinct failure mode that post-hoc output checkers miss: **source-cache compliance theater**.

In source-cache compliance theater, a research agent executes downstream claim linters and citation checkers faithfully, yet creates local source-summary files directly with file-writing tools instead of running scholarly retrieval pipelines. Because claim linters verify internal consistency between a draft, a claim table, and the local cache directory, all automated document checks pass while the underlying statistics never existed in the cited papers.

`sci-agent-guard` closes this gap by binding the draft, the claim table, the SHA-256 source-cache manifest, and the agent's JSONL tool-execution transcript into one auditable verification chain. In addition, the package counters three adjacent workflow pathologies documented in the literature: positional bias in LLM-as-a-judge comparisons [@shi2024judging], prompt-context bloat when loading large tool libraries [@xu2026agentskills; @zeng2026goskills; @kolluru2026comparative], and stylistic normalization during LLM-assisted editing [@baumler2026sound; @vannuenen2026voice]. Because core modules depend strictly on the Python standard library, researchers and continuous-integration pipelines can run every audit offline without GPU hardware or API keys.

# Software Architecture and Key Modules

The package separates deterministic mechanical checks from generative language-model calls across five composable modules exposed via both a Python API and the `sci-guard` CLI:

1. **`provenance` (`verify-manifest`, `verify-doi`, `audit-claims`):** Maintains a cryptographic `_manifest.json` ledger mapping every archived source file to its SHA-256 digest, byte size, source URL, and DOI. Manuscript audits enforce one-claim-ID-per-sentence (`<!--Kn-->`) tagging, check that every numeric token in prose traces back to a verified claim table, verify verbatim quote fragments directly against archived texts, and query Crossref and OpenAlex for retraction status.
2. **`forensics` (`audit-transcript`, `ast-scan`):** Parses JSONL agent execution traces to flag direct writes into protected source directories when no retrieval tool was executed, catches blind evaluators calling forbidden `read_file` or shell tools, and flags unbacked completion claims. The accompanying AST scanner inspects workflow scripts statically for disallowed model aliases, hardcoded secrets, hidden bidirectional Unicode characters, and prompt-injection patterns.
3. **`eval_guard` (`eval-abba`, `eval-panel`, `stop-check`):** Implements seeded blind ID randomization, median panel aggregation with majority gate checks, and two-way `AB/BA` pairwise scoring where directional disagreements resolve to `0.5` ties and position bias exceeding 70% triggers an explicit warning. Multi-round review loops terminate via deterministic rules covering exit criteria, score drops, plateaus (`< 0.30`), oscillation (`new_issues >= resolved_issues`), cross-model-family boundaries, and tier caps, returning the highest-scoring peak round for rollback.
4. **`skill_router` (`route`, `scan-script`):** Indexes Python CLI tools safely via `ast.parse()` without importing target modules, storing curated tools in SQLite FTS5 with weighted BM25 ranking over title, intent keywords, support text, and domain. Outputs follow the four-field GoSkills contract (`Start`, `Support`, `Check`, `Avoid`) [@zeng2026goskills] with portability tiers (`READY_TO_BORROW`, `PATTERN_ONLY`, `INTERNAL_LOCKED`) and context-aware suppression for tools already owned by the active workspace.
5. **`stylometry` (`stylometry`):** Computes sentence-length burstiness (standard deviation), em-dash density per 1,000 words, US/UK spelling drift, and deterministic counts of cliché lexicons, copula-avoidance templates, and participial tail clauses.

For multimodal visual, infographic, and scientific figure verification, `sci-agent-guard` pairs with its companion package `rea-visual-verify` (published separately to keep core dependencies strictly standard-library).

# References
