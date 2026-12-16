# QuMARA: Intent-Aware Multi-Agent Authentication Orchestration for Quantum-Safe Cloud-Native Microservices

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![liboqs 0.14.0](https://img.shields.io/badge/liboqs-0.14.0%20(FIPS%20204%2F205)-success.svg)](configs/policies.yaml)
[![Kubernetes k3s/k3d](https://img.shields.io/badge/Kubernetes-k3s%20%2F%20k3d-326ce5.svg)](k8s/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code, cloud-native banking microservices, trained reinforcement learning checkpoints, trace-driven Dec-POMDP emulator, live Kubernetes (`k3s`/`k3d`) testbed, and statistical reproduction artifacts for the manuscript:

> **QuMARA: An Intent-Aware Multi-Agent Authentication Orchestration Framework for Quantum-Safe Cloud-Native Microservices**
> *Thurbilli Karthik and Vinay Raj* — Department of Computer Applications, National Institute of Technology Tiruchirappalli, India.

---

## Highlights & Reproducibility Guarantees

- **Zero Synthetic / Mock Data:** Every artifact in this repository is grounded in genuine native C [`liboqs` 0.14.0](https://github.com/open-quantum-safe/liboqs) post-quantum signature operations (`ML-DSA-44/65/87` per NIST FIPS 204 and `SLH-DSA-128s/192s/256s` via `SPHINCS+-SHA2-*s-simple` per NIST FIPS 205), 1,723 live Kubernetes calibration windows, 70 independently trained RL checkpoints ($7 \text{ methods} \times 10 \text{ seeds} \times 10^6 \text{ steps}$), and 105 paired closed-loop live Kubernetes runs processing **3,867,764** two-hop PQC-authenticated HTTP requests.
- **Complete Figure 1 Banking Microservice Graph:** Ships all 8 containerized microservices depicted in Figure 1 (`Auth Gateway`, `Customer`, `Account`, `Transaction`, `Payment`, `Fraud`, `Audit Logs & Cache`, and `Policy Repo / Policy Orchestrator / PQC JWT Issuer`), runnable via **Docker Compose + Prometheus** (`make docker-up`), **Kubernetes (`k3d`/`k3s`)** (`make deploy-k8s-banking`), or **in-process `pytest`** (`make test`).
- **Modular Figure 2 `qumara` Python Package (`src/qumara/`):** Cleanly implements the 6-policy PQC repository, Intent Engine, 12-feature telemetry normalizer, 5 specialized Dec-POMDP agent observations ($\mathbf{o}_t^{\mathrm{sec..orch}}$), centralized CTDE MAPPO critic, intent-weighted plurality vote, CPU-independent hard security-floor projection $\Pi_{\mathrm{floor}}$, dynamic hysteresis (Algorithm 3), and invariant Evaluation AQS vs. shaped training reward (Algorithm 1).
- **GitHub-Ready File Sizes:** Every file in this repository is `< 50 MB` (`data/calibration/calib_main.json.gz` is compressed to `47 MB`), so `git push` works directly without Git LFS.

---

## Architecture-to-Code Mapping (Figures 1 & 2)

### Figure 1 — Cloud-Native Banking Application & Control Plane

| Figure 1 Component | Microservice / File | Role & Verified Call-Graph Edges |
| :--- | :--- | :--- |
| **Ingress / Load Balancer** | [`k8s/qumara-banking-full.yaml`](k8s/qumara-banking-full.yaml), [`k8s/qumara-r31.yaml`](k8s/qumara-r31.yaml) | Kubernetes Traefik Ingress routing `/banking/qg`, `/banking/qc`, `/qg`, `/qc` |
| **Auth Gateway** | [`services/gateway/main.py`](services/gateway/main.py) | Ingress PQC JWT verification (`liboqs`), $5.0~\text{s}$ dual-accept grace window, routes to `Customer`, `Account`, `Transaction`, `Payment`, `Fraud`, `Logs`, `Cache` |
| **Customer Service** | [`services/customer/main.py`](services/customer/main.py) | Zero-trust PQC re-verification; calls `Customer -> Account` & `Customer -> Transaction` (`/customer/overview`) |
| **Account Service** | [`services/account/main.py`](services/account/main.py) | Zero-trust PQC re-verification; calls `Account -> Transaction` & `Account -> Payment` (`/account/transfer`) |
| **Transaction Service** | [`services/transaction/main.py`](services/transaction/main.py) | Zero-trust PQC re-verification; ledger persistence & `Transaction -> Cache` statement snapshot writes |
| **Payment Service** | [`services/payment/main.py`](services/payment/main.py) | Zero-trust PQC re-verification; synchronous risk check `Payment -> Fraud` & settlement `Payment -> Transaction` |
| **Fraud Service** | [`services/fraud/main.py`](services/fraud/main.py) | Zero-trust PQC re-verification; anomaly scoring & `Fraud -> Audit Logs` event persistence |
| **Audit Logs & Cache** | [`services/audit/main.py`](services/audit/main.py) | Structured security/fraud/policy event store (`/audit/logs`) and ephemeral KV store (`/cache/{key}`) |
| **Policy Repo, Policy Orchestrator & PQC Issuer** | [`services/auth/main.py`](services/auth/main.py) | Issues real `liboqs` PQC JWTs (`/auth/login`), serves versioned policy catalog (`/qc/catalog`, `/qc/policy`), enforces separated `X-Controller-Key` / `X-Admin-Key` roles & forgery threat floor $S_{\mathrm{threat}}(t)$ |
| **Prometheus Telemetry** | [`services/common/runtime.py`](services/common/runtime.py), [`configs/prometheus.yaml`](configs/prometheus.yaml) | Exposes `/metrics` on all 8 services + `1 s` `cgroup v2` window push to `/qc/telemetry` |

### Figure 2 — QuMARA Multi-Agent Orchestration Framework (`src/qumara/`)

| Manuscript Methodology Component | Package Module | Equations & Algorithms |
| :--- | :--- | :--- |
| **6-Policy NIST PQC Repository** | [`src/qumara/policy/repository.py`](src/qumara/policy/repository.py) | Table 5, Eq. (2) $S_{\min}(t)$, Eq. (3) $\mathcal{P}_{\mathrm{adm}}(t)$, Eqs. (12)–(13) $n_{\mathrm{frag}}, N(p) \in [0,1]$ |
| **Operator Intent Engine** | [`src/qumara/intent/engine.py`](src/qumara/intent/engine.py) | Table 3 (`normal`, `sensitive`, `high_risk`) vs. invariant $\mathbf{w}_{\mathrm{eval}} = (0.30, 0.25, 0.25, 0.10, 0.10)$ |
| **Telemetry & Dec-POMDP Projections** | [`src/qumara/telemetry/observations.py`](src/qumara/telemetry/observations.py) | Table 4 (12 features) & Eq. (9): $\mathbf{o}^{\mathrm{sec}}$ (7-D), $\mathbf{o}^{\mathrm{perf}}$ (10-D), $\mathbf{o}^{\mathrm{res}}$ (11-D), $\mathbf{o}^{\mathrm{int}}$ (12-D), $\mathbf{o}^{\mathrm{orch}}$ (16-D), union $\mathbf{o}_t$ (26-D), CTDE critic $\mathbf{z}_t$ (33-D) |
| **Evaluation AQS vs. Shaped Reward** | [`src/qumara/reward/aqs.py`](src/qumara/reward/aqs.py) | Eq. (15) Fixed-Weight Evaluation AQS, Eq. (16) & Algorithm 1 Shaped Intent Reward, Eq. (17) Intent Satisfaction $IS$ |
| **Plurality Vote, Floor Filter & Hysteresis** | [`src/qumara/orchestrator/controller.py`](src/qumara/orchestrator/controller.py) | Eq. (10) Intent-Weighted Plurality Vote, Eq. (11) Hard Floor Projection $\Pi_{\mathrm{floor}}$, Algorithm 2 & Algorithm 3 Dynamic Hysteresis |
| **CTDE MAPPO & RL Baselines** | [`src/qumara/marl/agents.py`](src/qumara/marl/agents.py), [`testbed/qtrain.py`](testbed/qtrain.py) | Table 9 (`QuMARA`, `QuMARA w/o Shape`, `MAPPO w/o Intent`, `IPPO`, `PPO`, `A2C`, `DQN`) — 70 checkpoints |
| **Trace-Driven Dec-POMDP Emulator** | [`src/qumara/env/decpomdp_env.py`](src/qumara/env/decpomdp_env.py), [`testbed/qenv.py`](testbed/qenv.py) | Linear interpolation over 1,723 empirical per-second `k3s` records (no synthetic latency equation) |
| **Statistical Analysis & Plotting** | [`src/qumara/statistics/analysis.py`](src/qumara/statistics/analysis.py), [`scripts/analyze_and_plot.py`](scripts/analyze_and_plot.py) | Welch's ANOVA, Holm–Bonferroni step-down $p$-values, bias-corrected Hedges' $g$ (10,000-bootstrap 95% CIs), Figs. 3–10 |

---

## Repository Structure

```text
.
├── Makefile                          # One-command targets for verify, test, Docker, Kubernetes, train, eval & figures
├── pyproject.toml                    # Editable Python package metadata & pytest configuration
├── requirements.txt                  # Pinned Python dependencies
├── run_quick_verify.sh               # <20-s standalone smoke check, pytest suite, statistical tests & Figs. 3-10
├── run_reproduce_all.sh              # Turnkey end-to-end reproduction script (--quick | --emulator | --train-from-scratch | --full-live-k8s)
├── Dockerfile.service                # Unified container image for all 8 Figure 1 banking & control microservices
├── docker-compose.yml                # Local Docker Compose deployment of all 8 Figure 1 banking microservices
├── docker-compose.observability.yml  # Prometheus scraping overlay (:9090) for all 8 services
├── configs/
│   ├── policies.yaml                 # 6 NIST PQC policies, FIPS categories, wire byte sizes & microbenchmarks (Table 5)
│   ├── intents.yaml                  # 3 operator intents, security floors & fixed Evaluation AQS weights (Table 3)
│   ├── hyperparameters.yaml          # Unified RL & hysteresis hyperparameters (Table 9)
│   └── prometheus.yaml               # 1-second Prometheus scrape configuration
├── src/qumara/                       # Modular Python package implementing Equations (1)-(19) & Algorithms 1-3
│   ├── policy/                       # PolicyRepository, security floor, Ethernet fragmentation & network efficiency
│   ├── intent/                       # IntentEngine & W_EVAL
│   ├── telemetry/                    # 12-feature normalizer & 5 specialized Dec-POMDP agent observation builders
│   ├── reward/                       # Fixed-weight Evaluation AQS, shaped training reward & Intent Satisfaction
│   ├── orchestrator/                 # Plurality vote, floor filter, DynamicHysteresis & QuMARAController
│   ├── gateway/                      # liboqs PQC key generation, JWT issuance & grace-window PQCVerifier
│   ├── env/                          # Trace-driven Dec-POMDP calibration environment
│   ├── marl/                         # PyTorch Actor/Critic networks & loader for all 70 trained checkpoints
│   ├── statistics/                   # Welch ANOVA, Holm-Bonferroni & Hedges' g bootstrap CI utilities
│   └── visualization/                # Publication figure regeneration wrapper
├── services/                         # All 8 Figure 1 cloud-native banking & orchestration microservices
│   ├── common/runtime.py             # Shared zero-trust PQC JWT middleware, cgroup v2 push & Prometheus /metrics
│   ├── auth/main.py                  # Policy Repo, Policy Orchestrator & PQC JWT Issuer (/auth/login, /qc/*)
│   ├── gateway/main.py               # Auth Gateway routing across all downstream banking microservices
│   ├── customer/main.py              # Customer Service (Customer -> Account & Transaction)
│   ├── account/main.py               # Account Service (Account -> Transaction & Payment)
│   ├── transaction/main.py           # Transaction Service (Transaction -> Cache)
│   ├── payment/main.py               # Payment Service (Payment -> Fraud & Transaction)
│   ├── fraud/main.py                 # Fraud Detection Service (Fraud -> Audit Logs)
│   └── audit/main.py                 # Audit Logs (/audit/logs) & Ephemeral Cache (/cache/{key})
├── testbed/                          # High-throughput benchmark pod server, async load generator & RL runners
│   ├── qpolicies.py, qcore.py        # Shared 6-policy definitions & core control equations
│   ├── qgw.py, loadgen.py            # CPU-pinned 2-hop benchmark service & open-loop Poisson load generator
│   ├── qenv.py, qworkload.py         # Trace-driven emulator & non-stationary workload/attack schedule generator
│   ├── qtrain.py, qtrain_sb3.py      # MAPPO/IPPO/PPO (PyTorch) & A2C/DQN (Stable-Baselines3) trainers
│   ├── qeval_emu.py, qlive_eval.py   # 6,600-episode emulator evaluator & 105-run live k3s closed-loop evaluator
│   └── liboqs.so.0.14.0, oqs/        # Native C liboqs 0.14.0 shared library & Python ctypes bindings
├── k8s/
│   ├── qumara-banking-full.yaml      # Full 8-service Figure 1 banking mesh manifest (namespace: qumara-banking)
│   ├── qumara-r31.yaml               # 5-pod CPU-pinned 2-hop benchmark manifest (namespace: qumara-r31)
│   └── monitoring/prometheus.yaml    # In-cluster Prometheus deployment for qumara-banking
├── scripts/                          # End-to-end automation scripts (keygen, deploy, calibrate, train, plot)
├── keys/                             # Pre-generated liboqs public keys, signed JWTs, forged tokens & microbenchmarks
├── data/
│   ├── calibration/                  # calib_table.npz (1,723 records), calib_main.json.gz (47 MB), verify_bench.json
│   ├── training/                     # All 70 trained RL checkpoints (.pt / .zip) + training curve JSON logs
│   └── live/ctrl_logs/               # Per-epoch live Kubernetes controller logs
├── results/                          # JSON & raw per-seed / per-run CSV results matching Tables 5-15
├── figures/                          # 300-DPI empirical figures (Figs. 3-10)
└── tests/                            # Automated pytest suite (Dec-POMDP, checkpoints, & live 8-service E2E tests)
```

---

## 1. Installation & 30-Second Quick Verification (No Kubernetes Required)

### Prerequisites
- Linux (`x86_64` ships precompiled `testbed/liboqs.so.0.14.0`; `aarch64` or custom platforms can compile `liboqs` 0.14.0 via `testbed/Dockerfile.from-source`)
- Python `3.10+` (`3.10`–`3.12` tested)

### Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Run Full Unit & 8-Microservice Integration Test Suite (`~1.2 s`)
```bash
make test
```
This runs `11` comprehensive `pytest` suites verifying:
1. All Dec-POMDP dimensions ($7, 10, 11, 12, 16$, global $26$, critic $33$), plurality vote, CPU-independent security floor, dynamic hysteresis, and fixed-weight Evaluation AQS vs. shaped training reward.
2. Native `liboqs` PQC key generation, JWT signing, signature verification, and $5.0~\text{s}$ dual-accept transition grace windows.
3. All `70` trained RL checkpoints, `1,723` calibration records, YAML configs, and Welch ANOVA / Holm–Bonferroni / Hedges' $g$ statistical utilities.
4. **Full 8-service Figure 1 banking microservice mesh in-process**: `/auth/login` $\to$ `Auth Gateway` $\to$ `Customer -> Account` & `Transaction -> Cache`, `Payment -> Fraud -> Audit Logs`, `Account -> Payment` settlement, live `ML-DSA-65 -> ML-DSA-87 -> SLH-DSA-256s` (`39.9 KB` header) policy transitions, Dolev-Yao `401`/`403`/`409` defenses, and Prometheus `/metrics` scraping.

### Regenerate All Statistical Tests, CSVs & Figures 3–10 (`<20 s`)
```bash
./run_quick_verify.sh
# or equivalently:
./run_reproduce_all.sh --quick
```
Runs `scripts/verify_installation.py`, `pytest`, and `scripts/analyze_and_plot.py` to regenerate [`results/statistical_analysis.json`](results/statistical_analysis.json), [`results/csv/per_seed_emulator_metrics.csv`](results/csv/per_seed_emulator_metrics.csv), [`results/csv/per_run_live_metrics.csv`](results/csv/per_run_live_metrics.csv), [`results/csv/full_pairwise_matrix.csv`](results/csv/full_pairwise_matrix.csv) (`1,155` all-pairs Welch $t$-tests + 50-test multi-metric Holm–Bonferroni correction), and all 300-DPI figures in [`figures/`](figures/).

---

## 2. Running the Full Figure 1 Banking Microservice Stack

### Option A — Docker Compose + Prometheus (`make docker-up`)

Starts all 8 Figure 1 microservices (`policy-control` on `:8081`, `auth-gateway` on `:8080`, `customer-service`, `account-service`, `transaction-service`, `payment-service`, `fraud-service`, `audit-service`) plus `prometheus` on `:9090`:

```bash
make docker-up
```

Interact with the live post-quantum banking call graph:
```bash
# 1. Authenticate and obtain a real liboqs ML-DSA-65 PQC bearer JWT
TOKEN=$(curl -s -X POST http://localhost:8081/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"acct-client-000"}' | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

# 2. Traverse Auth Gateway -> Customer -> Account & Transaction
curl -s http://localhost:8080/qg/api/customer/overview \
  -H "Authorization: Bearer ${TOKEN}" | python3 -m json.tool

# 3. Execute payment transfer (Auth Gateway -> Payment -> Fraud -> Audit Logs & Transaction -> Cache)
curl -s -X POST http://localhost:8080/qg/api/payments \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"destination":"merchant-quantum-01","amount":450.0}' | python3 -m json.tool

# 4. Trigger a live zero-downtime PQC policy switch (ML-DSA-65 -> ML-DSA-87, 5.0 s grace window)
curl -s -X POST http://localhost:8081/qc/policy \
  -H "X-Controller-Key: qumara-ctrl-secret" \
  -H "Content-Type: application/json" \
  -d '{"policy":"ML-DSA-87"}' | python3 -m json.tool

# 5. Inspect Prometheus metrics (:9090 UI or raw /metrics)
curl -s http://localhost:8080/metrics
```

Tear down when finished:
```bash
make docker-down
```

### Option B — Kubernetes (`k3d` / `k3s`) Full Figure 1 Banking Mesh

Deploys all 8 Figure 1 microservices and Traefik Ingress into namespace `qumara-banking` on a 3-node `k3d` (`k3s`) cluster:
```bash
make deploy-k8s-banking
kubectl -n qumara-banking get pods,svc,ingress
curl -fsS http://localhost:8080/banking/qc/policy
```
*(Optional)* Deploy in-cluster Prometheus:
```bash
kubectl apply -f k8s/monitoring/prometheus.yaml
```

---

## 3. Reproducing All Experiments From Scratch (`.sh` Automation)

You can rerun the entire experimental pipeline via [`run_reproduce_all.sh`](run_reproduce_all.sh) in four self-contained modes depending on available hardware and time budget:

```bash
# Mode 1 (<20 s, no Kubernetes): Smoke check + 11-test pytest + statistical matrices + Figs. 3-10
./run_reproduce_all.sh --quick

# Mode 2 (~10-15 min on multi-core CPU, no Kubernetes): Rerun all 6,600 held-out emulator episodes,
# feature-importance/sensitivity/noise/scaling diagnostics, all-pairs CSV matrices & Figs. 3-10
./run_reproduce_all.sh --emulator

# Mode 3 (Retrain RL models from scratch + evaluate):
#   Fast 5-min reviewer training verification (e.g., 50k steps across seeds 1..3):
SEEDS=1,2,3 TOTAL_STEPS=50000 MAX_WORKERS=8 ./run_reproduce_all.sh --train-from-scratch
#   Full paper 70-checkpoint training budget (7 methods x 10 seeds x 1,000,000 steps):
MAX_WORKERS=12 TOTAL_STEPS=1000000 ./run_reproduce_all.sh --train-from-scratch

# Mode 4 (Live 3-node k3s/k3d Kubernetes cluster): Deploy both full 8-service Figure 1 banking mesh
# and 5-pod CPU-pinned 2-hop benchmark, run grace-window stress test + 105 paired live runs + security probes
./run_reproduce_all.sh --full-live-k8s
```

