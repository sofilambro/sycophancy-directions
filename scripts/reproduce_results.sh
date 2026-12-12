#!/bin/bash
# Workflow B (results reproduction): recompute every summary statistic and figure from the saved per-question
# outputs in runs/, on CPU, without loading the model. Original result files are never overwritten: all outputs
# go to $MS_RESULTS_OUT (default: ./reproduced), and are then compared with the originals.
#   bash scripts/reproduce_results.sh            # or: MS_RESULTS_OUT=/some/dir bash scripts/reproduce_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export MS_RESULTS_OUT="${MS_RESULTS_OUT:-$PWD/reproduced}"
mkdir -p "$MS_RESULTS_OUT"
# Integrity: runs/SHA256SUMS.public lists the frozen outputs included in the public release.
echo "[0/6] integrity of saved outputs (runs/SHA256SUMS.public)"; (cd runs && sha256sum --quiet -c SHA256SUMS.public)
echo "[1/6] step 5 summaries";                  for s in val test; do python scripts/05b_analyze_patching.py "$s" > /dev/null; done
echo "[2/6] step 10 summary";                   python scripts/10b_analyze_followups.py > /dev/null
echo "[3/6] steps 11-12 summary";               python scripts/11b_12b_analyze.py > /dev/null
echo "[4/6] step 13 recomputation (steps 6, 8)"; python scripts/13_recompute_summaries.py > /dev/null
echo "[5/6] figures";                           python scripts/render_paper_figures.py > /dev/null
echo "[6/6] comparison with the original files"; python scripts/verify_reproduction.py "$MS_RESULTS_OUT"
