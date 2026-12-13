# Standalone CPU Verification & Benchmark Suite

This directory packages the offline CPU benchmark and end-to-end validation harness used in *Compliance Theater in Agentic Scientific Workflows: Forensic Evidence and Deterministic Verification Guardrails* without requiring any private prompt logs or third-party competition datasets.

## Contents

- `run_benchmarks.py`: Offline fault-injection, convergence-loop, visual-parity, BM25 routing, stylometry, and chained Layer 1–4 end-to-end integration harness.
- `goskills_catalog_snapshot.json`: Sanitized 29-package GoSkills capability catalog (stripped of host-local paths) plus deterministic 500-package synthetic distractor scaling test.
- `cek_prosa_en.py`: Structural, rhetorical, and second-order humanizer gate for English scientific manuscripts.
- `cek_suara.py`: Sanitized Indonesian stylometry validator with built-in 6-case calibration (`precision = 1.0`, `recall = 1.0`).

## Reproducing Locally

```bash
# 1. Install and test sci-agent-guard
pip install -e .
python -m unittest discover -s tests -v

# 2. Install and test sibling package rea-visual-verify
git clone https://github.com/ibenhanan5757-beep/rea-visual-verify
(cd rea-visual-verify && pip install -e . && python -m unittest discover -s tests -v)

# 3. Run standalone CPU benchmark suite (optional: add pymupdf for PDF parity check)
python benchmarks/run_benchmarks.py --standalone --out benchmarks_cpu_repro.json
```
