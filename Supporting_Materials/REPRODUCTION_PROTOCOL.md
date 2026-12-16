# QuMARA Revision 3.1 — Complete Reproduction Protocol and Artifact Inventory

This document provides a step-by-step reproduction protocol for every experimental measurement, trained reinforcement-learning checkpoint, statistical test, table, and empirical figure reported in **Revision 3.1** of the manuscript *"QuMARA: An Intent-Aware Multi-Agent Authentication Orchestration Framework for Quantum-Safe Cloud-Native Microservices"*.

---

## 1. Verified Artifact Inventory (Included in `Revision_3_1/`)

Every file listed below is present and verified in this revision package:

```text
Revision_3_1/
├── Manuscript/
│   ├── sn-article.tex                 # Revised manuscript source (all changes highlighted in yellow)
│   ├── sn-article.pdf                 # Compiled revised manuscript PDF
│   ├── sn-bibliography.bib            # BibTeX bibliography
│   ├── sn-jnl.cls, sn-mathphys-num.bst
│   └── figs/                          # Architectural (Figs. 1-2) & empirical figures (Figs. 3-10)
├── Reviewer_Response/
│   ├── Response_to_Reviewer_5.md      # Point-by-point response to Reviewer 5 (Markdown)
│   ├── Response_to_Reviewer_5.tex     # Point-by-point response to Reviewer 5 (LaTeX)
│   └── Response_to_Reviewer_5.pdf     # Compiled Reviewer 5 response PDF
├── Revision_Notes/
│   ├── Summary_of_Modifications.md    # Section-by-section & equation-by-equation change log
│   └── Unresolved_Issues_and_Limitations.md
├── Supporting_Materials/
│   ├── REPRODUCTION_PROTOCOL.md       # This reproduction guide
│   ├── per_seed_emulator_metrics.csv  # Raw per-seed means (11 methods x 3 intents x 10 seeds)
│   ├── per_run_live_metrics.csv       # Raw per-run live k3s cluster measurements
│   └── full_pairwise_matrix.csv       # Complete 55-pair x 3-intent x 7-metric Welch t-test & Holm-Bonferroni matrix (1,155 tests)
├── QuMARA_GitHub_Repository/          # Standalone GitHub-ready reproducibility repository (<50 MB max file size)
│   ├── README.md, Makefile, pyproject.toml, requirements.txt
│   ├── run_quick_verify.sh            # <20-s smoke check, 11-test pytest suite, statistical matrices & Figs. 3-10
│   ├── run_reproduce_all.sh           # Turnkey runner (--quick | --emulator | --train-from-scratch | --full-live-k8s)
│   ├── src/qumara/                    # Modular Python package (policy, intent, telemetry, reward, orchestrator, gateway, env, marl, statistics)
│   ├── services/                      # All 8 Figure 1 banking & control microservices (gateway, auth, customer, account, transaction, payment, fraud, audit)
│   ├── docker-compose*.yml, k8s/      # Docker Compose + Prometheus & Kubernetes manifests (qumara-banking-full.yaml & qumara-r31.yaml)
│   └── testbed/, scripts/, keys/, data/, results/, figures/, tests/
└── Experiments/
    ├── k8s/
    │   └── qumara-r31.yaml            # Namespace, Deployments, Services, and Traefik Ingress
    ├── testbed/
    │   ├── Dockerfile                 # Container image definition (Python 3.12 + aiohttp + liboqs 0.14)
    │   ├── liboqs.so.0.14.0           # Compiled liboqs 0.14 shared library
    │   ├── oqs_pkg/                   # Python liboqs bindings bundled into container image
    │   ├── qpolicies.py               # Six-policy PQC repository definitions & NIST categories
    │   ├── qgw.py                     # Unified data-plane (gateway/backend) & control-plane service
    │   ├── qcore.py                   # Dec-POMDP observations, vote, floor projection, AQS, hysteresis
    │   ├── qworkload.py               # Poisson + Pareto burst + forgery/downgrade schedule generator
    │   ├── qenv.py                    # Trace-driven Dec-POMDP emulator backed by calib_table.npz
    │   ├── qtrain.py                  # MAPPO, IPPO, and single-agent PPO trainer (PyTorch)
    │   ├── qtrain_sb3.py              # A2C and DQN baseline trainer (Stable-Baselines3)
    │   ├── qeval_emu.py               # Held-out emulator evaluation (20 unseen schedules x 10 seeds)
    │   ├── qlive_eval.py              # Live closed-loop k3s evaluation, stage timer & security checks
    │   └── loadgen.py                 # Open-loop async client load & attack generator
    ├── scripts/
    │   ├── keygen_and_bench.py        # Generates PQC keys/tokens & 2,000-iter verify microbenchmark
    │   ├── calibrate_cluster.py       # Runs 6x9x2 live load-sweep & builds calib_table.npz
    │   ├── switch_stress_bench.py     # Worst-case ML-DSA-44 <-> SLH-DSA-256s grace-window test
    │   ├── train_all.py               # Parallel training runner for all 70 (method, seed) checkpoints
    │   ├── diagnostics_eval.py        # Feature importance, weight sensitivity, noise & rate scaling
    │   └── analyze_and_plot.py        # Welch ANOVA, Holm-Bonferroni tests, Hedges' g & Figs. 3-10
    ├── keys/
    │   ├── public_keys.json           # Base64-encoded public keys mounted into Kubernetes ConfigMap
    │   ├── tokens.json                # Pre-signed valid JWT bearer tokens (48 clients x 6 policies)
    │   ├── bad_tokens.json            # Corrupted-signature tokens for forgery testing
    │   ├── sign_bench.json            # Measured token sizes, signature sizes & signing times
    │   └── control_secrets.env        # Separate CONTROLLER_KEY and ADMIN_KEY credentials
    ├── data/
    │   ├── calibration/
    │   │   ├── verify_bench.json      # Single-core verification timings (2,000 runs/policy)
    │   │   ├── calib_main.json        # Raw 108-run live k3s load-sweep dataset (1,723 1-s records)
    │   │   └── calib_table.npz        # Indexed calibration tensor driving QEnv
    │   ├── training/                  # 70 trained checkpoints (.pt / .zip) and learning logs (.json)
    │   └── live/                      # Raw live switching traces & per-epoch controller JSONL logs
    └── results/
        ├── emulator_eval.json         # Held-out evaluation across 11 methods x 3 intents x 10 seeds
        ├── live_eval.json             # Closed-loop live k3s runs + stage timings + security checks
        ├── switch_stress.json         # Grace-window g=0 s vs g=5 s stress test results
        ├── rate_scaling.json          # Stationary load-scaling curves (200..3,200 req/s)
        ├── noise_robustness.json      # Telemetry noise robustness (0%..30% Gaussian noise)
        ├── weight_sensitivity.json    # Evaluation-weight perturbation analysis (-20%..+20%)
        ├── feature_importance.json    # Permutation importance across all 10 trained QuMARA seeds
        └── statistical_analysis.json  # Complete Welch ANOVA, Holm-Bonferroni p-values & Hedges' g
```

---

## 2. Host Hardware and Software Prerequisites

The measurements packaged in `Revision_3_1/Experiments/` were collected on:

- **CPU / RAM:** Intel Core i7-13700 (16 physical cores, 24 hardware threads), 15 GiB DDR5 RAM
- **OS / Kernel:** Ubuntu 22.04.5 LTS, Linux kernel 6.8.0
- **Container & Cluster Runtime:** Docker 29.5.2, `k3d` v5.8.3 running `k3s` v1.31.5 (1 control-plane server node + 2 worker agent nodes, Traefik v2.11.18 ingress controller mapped to `localhost:8080`)
- **Cryptography:** `liboqs` 0.14.0 (`ML-DSA-44`, `ML-DSA-65`, `ML-DSA-87`, `SPHINCS+-SHA2-128s-simple`, `SPHINCS+-SHA2-192s-simple`, `SPHINCS+-SHA2-256s-simple`)
- **Host Python Environment:** Python 3.10.12, PyTorch 2.12.0 (CPU execution, 1 thread per process), Gymnasium 1.2.3, Stable-Baselines3 2.8.0, NumPy 2.2.6, SciPy 1.15.3, `aiohttp`, `uvloop`, Matplotlib 3.10.0

---

## 3. Step-by-Step Execution Protocol

All commands below assume the working directory is `Revision_3_1/Experiments/`.

### Step 3.1 — Generate PQC Keys, Bearer Tokens, and Single-Core Microbenchmarks (Table 5)

```bash
python3 scripts/keygen_and_bench.py
```

Outputs `keys/public_keys.json`, `keys/tokens.json`, `keys/bad_tokens.json`, `keys/sign_bench.json`, and `data/calibration/verify_bench.json`.

### Step 3.2 — Create the `k3d` Cluster and Deploy the Microservice Testbed

If creating a fresh `k3d` cluster on port `8080`:

```bash
k3d cluster create pqc-cluster --servers 1 --agents 2 -p "8080:80@loadbalancer"
```

Build and import the testbed service image (`qumara-r31:1.1`), create the read-only public-key `ConfigMap` and separated role credentials `Secret`, and deploy the pods:

```bash
docker build -t qumara-r31:1.1 testbed/
k3d image import qumara-r31:1.1 -c pqc-cluster

kubectl create namespace qumara-r31 --dry-run=client -o yaml | kubectl apply -f -
kubectl -n qumara-r31 create configmap qumara-pubkeys \
  --from-file=public_keys.json=keys/public_keys.json \
  --dry-run=client -o yaml | kubectl apply -f -

source keys/control_secrets.env
kubectl -n qumara-r31 create secret generic qumara-keys \
  --from-literal=controller="$CONTROLLER_KEY" \
  --from-literal=admin="$ADMIN_KEY" \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f k8s/qumara-r31.yaml
kubectl -n qumara-r31 rollout status deploy/qumara-control deploy/qumara-backend deploy/qumara-gateway
curl -s http://localhost:8080/qc/policy
```

### Step 3.3 — Collect Live Calibration Sweep (Table 7) and Worst-Case Switching Benchmark

Ensure no CPU-heavy background training processes are running during live cluster measurements:

```bash
# 6 policies x 9 rates (200..3200 req/s) x 2 repetitions x 20 s (~38 minutes)
python3 scripts/calibrate_cluster.py
python3 scripts/calibrate_cluster.py --build-only

# Worst-case 10-s alternating ML-DSA-44 <-> SLH-DSA-256s at 1,200 req/s (grace=0s vs grace=5s)
python3 scripts/switch_stress_bench.py
```

### Step 3.4 — Train QuMARA, Ablation Variants, and All Learning Baselines (`70` Checkpoints)

Train all 7 learning methods (`qumara`, `qumara_noshape`, `mappo_nointent`, `ippo`, `ppo`, `a2c`, `dqn`) across seeds `1..10` for `1,000,000` environment steps each:

```bash
MAX_WORKERS=14 TOTAL_STEPS=1000000 python3 scripts/train_all.py
```

Checkpoints (`.pt` / `.zip`) and training trajectories (`.json`) are written to `data/training/`.

### Step 3.5 — Run Held-Out Emulator Evaluation and Diagnostic Benchmarks

Evaluate all 11 methods across 10 seeds and 3 intents on 20 unseen held-out schedules (`sched_seed = 20000..20019`), followed by rate-scaling, noise-robustness, weight-sensitivity, and permutation feature-importance evaluations:

```bash
python3 testbed/qeval_emu.py results/emulator_eval.json
python3 scripts/diagnostics_eval.py
```

### Step 3.6 — Run Live Closed-Loop Kubernetes Evaluation and Security Verification

With training idle so host CPU cores are uncontested, run the live out-of-band controller and open-loop load/attack generator against `http://localhost:8080`:

```bash
python3 testbed/qlive_eval.py results/live_eval.json qumara,mappo_nointent,ippo,ppo,rule,static,fixed 1,2,3,4,5 25
```

This executes live security checks (forged token rejection, below-floor token downgrade rejection, HTTP 403/409 unauthorized control-plane rejection) followed by paired closed-loop runs across all three operator intents, recording end-to-end client metrics, per-stage control-loop latencies, and pod synchronization lags.

### Step 3.7 — Compute Statistical Tests, Export CSVs, Regenerate Figures, and Compile PDF

```bash
python3 scripts/analyze_and_plot.py

cd ../Manuscript
pdflatex -interaction=nonstopmode sn-article.tex
bibtex sn-article
pdflatex -interaction=nonstopmode sn-article.tex
pdflatex -interaction=nonstopmode sn-article.tex
```

---

## 4. Explicitly Identified Artifacts and Conditions Not Available or Out of Scope

In accordance with transparent scientific reporting, the following limitations and unavailable artifacts are explicitly documented:

1. **Multi-Server Physical Cluster Hardware:** All Kubernetes nodes (`1` server, `2` agents) run as `k3d` (`k3s` v1.31.5) Docker containers sharing a single Intel Core i7-13700 host rather than separate physical servers connected over external Ethernet switches. Consequently, physical NIC wire-serialization delays and multi-rack switch propagation latencies are not measured; packet fragmentation is accounted for deterministically via Eq. (12) (`MTU = 1,500` bytes) and local virtual-bridge TCP segmentation.
2. **Third-Party Literature Baselines (`RLAuth`, `KMPS`, `DRKC`, `D3RA`):** Source deployments and domain-specific workloads for these external publications (human IAM MFA login prompts, cluster pod scheduling, cloud-edge placement, and distributed GPU job scheduling) are not bundled or re-executed on our testbed. Their published values in Figure 8 are presented strictly as uncontrolled literature context across distinct problem domains.
3. **FIPS 205 Validated Cryptographic Module:** Hash-based policies are benchmarked using `liboqs` 0.14 `SPHINCS+-SHA2-{128,192,256}s-simple` (identical signature sizes, public-key sizes, and NIST categories to `SLH-DSA-SHA2-{128,192,256}s`), not a CMVP-validated FIPS 205 module with context-string domain separation.
4. **External Public Archival DOI/URL:** All code, manifests, keys, raw calibration logs, trained checkpoints, evaluation JSON/CSV files, and plotting scripts are included locally inside `Revision_3_1/`. No external public repository URL or archival DOI has been minted prior to manuscript acceptance.
