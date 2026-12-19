#!/usr/bin/env bash
# Rebuild every deposited output from the survey export, then check it.
# Usage: bash run_all.sh            (about 40 minutes on one core)
set -euo pipefail
cd "$(dirname "$0")"
python analysis_pipeline.py --input Results.xlsx --outdir output
python s8_submitted_vs_observed.py --input Results.xlsx --outdir output
python export_analytic_dataset.py --input Results.xlsx --outdir data
python make_figures.py --outdir output --figdir figures --datadir figure_data
python verify_outputs.py --outdir output
