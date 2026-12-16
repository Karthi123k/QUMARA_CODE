#!/usr/bin/env bash
# Fast standalone verification & reproduction (no Kubernetes cluster required, <30 seconds):
#   1. Verifies Python dependencies, liboqs PQC verification, 1,723 calibration records, & all 70 RL checkpoints.
#   2. Runs full pytest suite (Dec-POMDP equations, PQC JWT grace windows, & all 8 Figure 1 banking microservices).
#   3. Recomputes Welch's ANOVA, Holm-Bonferroni p-values, Hedges' g bootstrap CIs, CSV tables, and Figs. 3-10.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

python3 scripts/verify_installation.py
PYTHONPATH=src:testbed:services python3 -m pytest -v tests/
python3 scripts/analyze_and_plot.py

echo ""
echo "Outputs regenerated:"
echo "  - Statistical tests : results/statistical_analysis.json"
echo "  - Per-seed CSV      : results/csv/per_seed_emulator_metrics.csv"
echo "  - Per-run live CSV  : results/csv/per_run_live_metrics.csv"
echo "  - Empirical figures : figures/*.jpg"
