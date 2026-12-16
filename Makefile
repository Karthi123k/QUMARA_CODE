.PHONY: help verify test keys deploy-k8s-bench deploy-k8s-banking undeploy-k8s docker-up docker-down calibrate switch-stress train eval-emulator diagnostics eval-live figures clean

PYTHON ?= python3
PYTHONPATH := src:testbed:services

help:
	@echo "QuMARA v3.1 — Reproducible Cloud-Native PQC Orchestration Pipeline"
	@echo "=================================================================="
	@echo "Quick Verification & Tests (No Kubernetes required):"
	@echo "  make verify             - Run 30-s smoke check, statistical tests, CSVs & Figs. 3-10"
	@echo "  make test               - Run full pytest suite (Dec-POMDP, PQC JWT, Banking Microservices)"
	@echo ""
	@echo "Cryptographic Keys & Microservice Deployment:"
	@echo "  make keys               - Generate liboqs PQC key pairs, JWTs & Table 5 microbenchmarks"
	@echo "  make deploy-k8s-banking - Deploy full Figure 1 banking microservice graph on k3d/k3s"
	@echo "  make deploy-k8s-bench   - Deploy CPU-pinned 2-hop Kubernetes benchmark topology (Tables 7 & 13)"
	@echo "  make undeploy-k8s       - Remove QuMARA namespaces from Kubernetes"
	@echo "  make docker-up          - Start full Figure 1 banking microservices + Prometheus via Docker Compose"
	@echo "  make docker-down        - Stop Docker Compose stack"
	@echo ""
	@echo "Training, Benchmarking & Statistical Analysis:"
	@echo "  make calibrate          - Run 108-run live k3s load sweep (Table 7 -> calib_table.npz)"
	@echo "  make switch-stress      - Run worst-case 10-s alternating grace-window test (g=0s vs g=5s)"
	@echo "  make train              - Train all 70 RL checkpoints (7 methods x 10 seeds x 10^6 steps)"
	@echo "  make eval-emulator      - Run 6,600-episode held-out emulator evaluation (Tables 11-12)"
	@echo "  make diagnostics        - Run feature importance, weight sensitivity, noise & rate scaling"
	@echo "  make eval-live          - Run 105-episode paired closed-loop k3s benchmark & security probes (Tables 13-14)"
	@echo "  make figures            - Compute Welch ANOVA, Holm-Bonferroni p-values, Hedges' g & Figs. 3-10"
	@echo "  make clean              - Remove __pycache__ and temporary logs"

verify:
	bash run_quick_verify.sh

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -v tests/

keys:
	$(PYTHON) scripts/keygen_and_bench.py

deploy-k8s-bench:
	K8S_MANIFEST=k8s/qumara-r31.yaml bash scripts/deploy_k3d.sh

deploy-k8s-banking:
	K8S_MANIFEST=k8s/qumara-banking-full.yaml bash scripts/deploy_k3d.sh

undeploy-k8s:
	kubectl delete namespace qumara-r31 qumara-banking --ignore-not-found=true

docker-up:
	docker compose -f docker-compose.yml -f docker-compose.observability.yml up --build -d

docker-down:
	docker compose -f docker-compose.yml -f docker-compose.observability.yml down -v

calibrate:
	$(PYTHON) scripts/calibrate_cluster.py

switch-stress:
	$(PYTHON) scripts/switch_stress_bench.py

train:
	MAX_WORKERS=12 TOTAL_STEPS=1000000 $(PYTHON) scripts/train_all.py

eval-emulator:
	$(PYTHON) testbed/qeval_emu.py results/emulator_eval.json

diagnostics:
	$(PYTHON) scripts/diagnostics_eval.py

eval-live:
	$(PYTHON) testbed/qlive_eval.py results/live_eval.json qumara,mappo_nointent,ippo,ppo,rule,static,fixed 1,2,3,4,5 25

figures:
	$(PYTHON) scripts/analyze_and_plot.py

clean:
	find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache 2>/dev/null || true
