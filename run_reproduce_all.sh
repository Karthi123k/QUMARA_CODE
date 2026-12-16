#!/usr/bin/env bash
# ==============================================================================
# QuMARA v3.1 — End-to-End Reproducibility Pipeline Runner
# ==============================================================================
# Modes:
#   ./run_reproduce_all.sh --quick
#       (<20 s, no Kubernetes required) Runs installation smoke checks, full
#       11-test pytest suite (including all 8 Figure 1 banking microservices),
#       Welch ANOVA / Holm-Bonferroni / Hedges' g statistics, CSVs, & Figs. 3-10.
#
#   ./run_reproduce_all.sh --emulator
#       (~10-15 min on multi-core CPU, no Kubernetes required) Re-executes PQC
#       key/signature microbenchmarks (Table 5), verifies the 1,723-record
#       calibration tensor from calib_main.json.gz, reruns all 6,600 held-out
#       emulator evaluation episodes (Tables 11-12) and diagnostic sweeps
#       (feature importance, weight perturbation, noise, load scaling), and
#       regenerates all statistical tables, CSV matrices, and Figs. 3-10.
#
#   ./run_reproduce_all.sh --train-from-scratch
#       Retrains all 70 RL checkpoints from scratch (FORCE_RETRAIN=1; override
#       TOTAL_STEPS=50000 or SEEDS=1,2,3 for a fast 5-minute reviewer run, or
#       leave default TOTAL_STEPS=1000000 for full paper reproduction), then
#       runs the complete emulator evaluation, diagnostics, and figure pipeline.
#
#   ./run_reproduce_all.sh --full-live-k8s
#       Requires Docker + k3d + kubectl on Linux. Deploys both the 5-pod
#       CPU-pinned 2-hop benchmark (namespace qumara-r31) and full 8-service
#       Figure 1 banking mesh (namespace qumara-banking) on a 3-node k3s
#       cluster, runs the live grace-window stress test (g=0s vs g=5s), executes
#       live Dolev-Yao security probes + paired closed-loop k3s runs (Tables
#       13-14), and regenerates all statistical analyses and Figs. 3-10.
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

MODE="${1:---quick}"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="src:testbed:services"

echo "======================================================================"
echo "QuMARA v3.1 Reproducibility Pipeline | Mode: ${MODE}"
echo "======================================================================"

case "${MODE}" in
  --quick)
    bash run_quick_verify.sh
    ;;

  --emulator)
    echo "[1/6] Running installation & checkpoint verification..."
    "${PYTHON}" scripts/verify_installation.py

    echo "[2/6] Running unit & 8-service Figure 1 banking E2E pytest suite..."
    "${PYTHON}" -m pytest -v tests/

    echo "[3/6] Rebuilding offline calibration tensor check from calib_main.json.gz..."
    "${PYTHON}" scripts/calibrate_cluster.py --build-only

    echo "[4/6] Running held-out emulator evaluation (11 methods x 3 intents x 10 seeds x 20 episodes = 6,600 episodes)..."
    "${PYTHON}" testbed/qeval_emu.py results/emulator_eval.json

    echo "[5/6] Running feature-importance, weight-sensitivity, noise & scaling diagnostics..."
    "${PYTHON}" scripts/diagnostics_eval.py

    echo "[6/6] Recomputing Welch ANOVA, Holm-Bonferroni matrices, Hedges' g CIs & Figs. 3-10..."
    "${PYTHON}" scripts/analyze_and_plot.py
    ;;

  --train-from-scratch)
    export FORCE_RETRAIN=1
    export TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
    export MAX_WORKERS="${MAX_WORKERS:-12}"
    echo "[1/5] Generating fresh liboqs PQC keys, JWTs, forgery tokens & Table 5 microbenchmarks..."
    "${PYTHON}" scripts/keygen_and_bench.py

    echo "[2/5] Training RL checkpoints from scratch (TOTAL_STEPS=${TOTAL_STEPS}, MAX_WORKERS=${MAX_WORKERS})..."
    "${PYTHON}" scripts/train_all.py --force

    echo "[3/5] Evaluating trained checkpoints across held-out emulator schedules..."
    "${PYTHON}" testbed/qeval_emu.py results/emulator_eval.json

    echo "[4/5] Running ablation, weight-sensitivity, noise & scaling diagnostics..."
    "${PYTHON}" scripts/diagnostics_eval.py

    echo "[5/5] Recomputing statistical matrices, CSVs & Figs. 3-10..."
    "${PYTHON}" scripts/analyze_and_plot.py
    ;;

  --full-live-k8s)
    LIVE_SEEDS="${LIVE_SEEDS:-1,2,3,4,5}"
    LIVE_DUR="${LIVE_DUR:-25}"
    echo "[1/6] Deploying full 8-service Figure 1 banking microservice mesh (namespace: qumara-banking)..."
    K8S_MANIFEST=k8s/qumara-banking-full.yaml bash scripts/deploy_k3d.sh

    echo "[2/6] Deploying CPU-pinned 2-hop Kubernetes benchmark topology (namespace: qumara-r31)..."
    K8S_MANIFEST=k8s/qumara-r31.yaml bash scripts/deploy_k3d.sh

    if [ "${RUN_LIVE_CALIBRATION:-0}" = "1" ]; then
      echo "[3/6] Running 108-run live k3s cluster load-sweep calibration (Table 7)..."
      "${PYTHON}" scripts/calibrate_cluster.py
    else
      echo "[3/6] Skipping 40-min calibration sweep (set RUN_LIVE_CALIBRATION=1 to rerun); using verified calib_table.npz."
    fi

    echo "[4/6] Running worst-case 10-s alternating transition grace-window stress test (g=0s vs g=5s)..."
    "${PYTHON}" scripts/switch_stress_bench.py --overwrite

    echo "[5/6] Running paired closed-loop live k3s evaluation & Dolev-Yao security probes (seeds=${LIVE_SEEDS}, dur=${LIVE_DUR}s)..."
    "${PYTHON}" testbed/qlive_eval.py results/live_eval.json qumara,mappo_nointent,ippo,ppo,rule,static,fixed "${LIVE_SEEDS}" "${LIVE_DUR}"

    echo "[6/6] Recomputing statistical matrices, CSVs & Figs. 3-10..."
    "${PYTHON}" scripts/analyze_and_plot.py
    ;;

  *)
    echo "Unknown mode '${MODE}'."
    echo "Usage: $0 [--quick | --emulator | --train-from-scratch | --full-live-k8s]"
    exit 1
    ;;
esac

echo ""
echo "======================================================================"
echo "Pipeline '${MODE}' completed successfully."
echo "  - Statistical JSON  : results/statistical_analysis.json"
echo "  - Per-seed CSV      : results/csv/per_seed_emulator_metrics.csv"
echo "  - Per-run live CSV  : results/csv/per_run_live_metrics.csv"
echo "  - All-pairs matrix  : results/csv/full_pairwise_matrix.csv"
echo "  - Empirical figures : figures/*.jpg"
echo "======================================================================"
