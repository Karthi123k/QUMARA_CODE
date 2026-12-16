#!/usr/bin/env bash
# Automated deployment of QuMARA on k3d (k3s).
# Supports two deployment modes via K8S_MANIFEST:
#   1) K8S_MANIFEST=k8s/qumara-r31.yaml          (default: 5-pod CPU-pinned 2-hop benchmark topology in namespace qumara-r31)
#   2) K8S_MANIFEST=k8s/qumara-banking-full.yaml (full 8-service Figure 1 banking microservice graph in namespace qumara-banking)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

CLUSTER_NAME="${CLUSTER_NAME:-pqc-cluster}"
K8S_MANIFEST="${K8S_MANIFEST:-k8s/qumara-r31.yaml}"
ARCH="$(uname -m)"

echo "[1/5] Checking k3d cluster '${CLUSTER_NAME}'..."
if ! k3d cluster list | awk '{print $1}' | grep -qx "${CLUSTER_NAME}"; then
    echo "Creating 3-node k3d cluster (1 server, 2 agents) mapped to localhost:8080..."
    k3d cluster create "${CLUSTER_NAME}" --servers 1 --agents 2 -p "8080:80@loadbalancer"
else
    echo "k3d cluster '${CLUSTER_NAME}' already exists."
fi

if [ ! -f keys/public_keys.json ]; then
    python3 scripts/keygen_and_bench.py
fi
if [ ! -f keys/control_secrets.env ]; then
    printf "CONTROLLER_KEY=%s\nADMIN_KEY=%s\n" "$(openssl rand -hex 16)" "$(openssl rand -hex 16)" > keys/control_secrets.env
fi
# shellcheck disable=SC1091
source keys/control_secrets.env

if [[ "${K8S_MANIFEST}" == *"banking-full"* ]]; then
    IMAGE_TAG="${IMAGE_TAG:-qumara-banking:3.1}"
    NS="qumara-banking"
    echo "[2/5] Building Figure 1 banking microservice image '${IMAGE_TAG}'..."
    docker build -t "${IMAGE_TAG}" -f Dockerfile.service .

    echo "[3/5] Importing '${IMAGE_TAG}' into k3d cluster '${CLUSTER_NAME}'..."
    k3d image import "${IMAGE_TAG}" -c "${CLUSTER_NAME}"

    echo "[4/5] Provisioning namespace '${NS}', public-key ConfigMap, and role Secrets..."
    kubectl create namespace "${NS}" --dry-run=client -o yaml | kubectl apply -f -
    kubectl -n "${NS}" create configmap qumara-pubkeys \
      --from-file=public_keys.json=keys/public_keys.json \
      --dry-run=client -o yaml | kubectl apply -f -
    kubectl -n "${NS}" create secret generic qumara-keys \
      --from-literal=controller="${CONTROLLER_KEY}" \
      --from-literal=admin="${ADMIN_KEY}" \
      --dry-run=client -o yaml | kubectl apply -f -

    echo "[5/5] Deploying all 8 Figure 1 banking microservices + Traefik Ingress..."
    kubectl apply -f "${K8S_MANIFEST}"
    kubectl -n "${NS}" rollout status \
      deploy/policy-control deploy/audit-service deploy/fraud-service \
      deploy/transaction-service deploy/payment-service deploy/account-service \
      deploy/customer-service deploy/auth-gateway --timeout=180s

    sleep 2
    echo "Verifying live banking control-plane endpoint (http://localhost:8080/banking/qc/policy):"
    curl -fsS http://localhost:8080/banking/qc/policy && echo ""
    echo "QuMARA Full Figure 1 Banking Microservice Mesh is READY."
else
    IMAGE_TAG="${IMAGE_TAG:-qumara-r31:1.1}"
    NS="qumara-r31"
    echo "[2/5] Building 2-hop benchmark container image '${IMAGE_TAG}' (arch=${ARCH})..."
    if [ "${ARCH}" = "x86_64" ] && [ "${BUILD_LIBOQS_FROM_SOURCE:-0}" != "1" ]; then
        docker build -t "${IMAGE_TAG}" -f testbed/Dockerfile testbed/
    else
        echo "Compiling liboqs 0.14.0 from source inside Docker (Dockerfile.from-source)..."
        docker build -t "${IMAGE_TAG}" -f testbed/Dockerfile.from-source testbed/
    fi

    echo "[3/5] Importing '${IMAGE_TAG}' into k3d cluster '${CLUSTER_NAME}'..."
    k3d image import "${IMAGE_TAG}" -c "${CLUSTER_NAME}"

    echo "[4/5] Provisioning namespace '${NS}', read-only public-key ConfigMap, and separated role Secrets..."
    kubectl create namespace "${NS}" --dry-run=client -o yaml | kubectl apply -f -
    kubectl -n "${NS}" create configmap qumara-pubkeys \
      --from-file=public_keys.json=keys/public_keys.json \
      --dry-run=client -o yaml | kubectl apply -f -
    kubectl -n "${NS}" create secret generic qumara-keys \
      --from-literal=controller="${CONTROLLER_KEY}" \
      --from-literal=admin="${ADMIN_KEY}" \
      --dry-run=client -o yaml | kubectl apply -f -

    echo "[5/5] Deploying qumara-control (1), qumara-backend (2), qumara-gateway (2), and Traefik Ingress..."
    kubectl apply -f "${K8S_MANIFEST}"
    kubectl -n "${NS}" rollout status deploy/qumara-control deploy/qumara-backend deploy/qumara-gateway --timeout=120s

    sleep 2
    echo "Verifying live control-plane health endpoint (http://localhost:8080/qc/policy):"
    curl -fsS http://localhost:8080/qc/policy && echo ""
    echo "QuMARA Kubernetes benchmark testbed is READY."
fi
