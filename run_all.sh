#!/usr/bin/env bash
# Rebuild every table, figure, test and document from the recorded runs (results/runs) with one command.
# No model is trained here; use run_experiments.sh for that.
set -euo pipefail
cd "$(dirname "$0")"
export DYLD_FALLBACK_LIBRARY_PATH="${DYLD_FALLBACK_LIBRARY_PATH:-/opt/homebrew/lib}"
python src/download_data.py            # pinned commit + SHA-256 check
python src/eda.py                      # -> results/eda_summary.json
python src/baseline.py                 # pilot of the proposal -> results/baseline_*.csv
python src/pilot_figures.py            # -> figures/fig1_eda_pilot.*, results/pilot_stats.json
python src/analyze.py --allow-partial  # -> results/summary.json, results/tables/
python src/make_figures.py             # -> figures/
python report/build_proposal.py        # research proposal
python report/build_paper.py           # final paper
python report/build_docs.py            # interim report, project guide
python report/build_slides.py          # presentation
