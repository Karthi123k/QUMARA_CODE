"""QuMARA Policy Repository (Section 3.3, Table 5, Eqs. 2-5, Eqs. 12-13).

Exposes the 6 standardized NIST post-quantum digital signature authentication policies
(ML-DSA-44/65/87 per FIPS 204 and SLH-DSA-128s/192s/256s via liboqs 0.14 SPHINCS+-SHA2-*s-simple),
security-floor computation, Ethernet frame fragmentation, and normalized network efficiency.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT / "testbed"), str(REPO_ROOT / "services")):
    if p not in sys.path:
        sys.path.insert(0, p)

from qpolicies import POLICIES, LABELS, MECH, CATEGORY, INDEX, N_POLICIES
import qcore as C


@dataclass(frozen=True)
class PolicySpec:
    index: int
    label: str
    mechanism: str
    nist_category: int
    bearer_header_bytes: int
    ethernet_frames: int
    network_efficiency: float


class PolicyRepository:
    """Repository of the 6 NIST PQC authentication policies and their measured wire costs."""

    def __init__(self, sign_bench_path: str | Path | None = None):
        bench_path = Path(sign_bench_path or (REPO_ROOT / "keys" / "sign_bench.json"))
        tb = json.loads(bench_path.read_text())
        token_bytes = {label: int(tb[label]["token_bytes"]) + 7 for label in LABELS}
        self.costs = C.PolicyCosts(token_bytes)
        self.specs: list[PolicySpec] = [
            PolicySpec(
                index=i,
                label=label,
                mechanism=MECH[label],
                nist_category=CATEGORY[label],
                bearer_header_bytes=int(self.costs.b[i]),
                ethernet_frames=int(self.costs.n_frag(i)),
                network_efficiency=float(self.costs.net_score(i)),
            )
            for i, label in enumerate(LABELS)
        ]

    def __len__(self) -> int:
        return N_POLICIES

    def get(self, policy: int | str) -> PolicySpec:
        idx = INDEX[policy] if isinstance(policy, str) else int(policy)
        return self.specs[idx]

    def admissible_policies(self, floor: int) -> list[PolicySpec]:
        """Admissible policy subset P_adm(t) = {p in P : s(p) >= S_min(t)} (Eq. 3)."""
        return [spec for spec in self.specs if spec.nist_category >= floor]

    def cheapest_admissible(self, floor: int) -> PolicySpec:
        """Smallest wire-footprint policy satisfying s(p) >= S_min(t) (Eq. 11)."""
        return self.specs[self.costs.cheapest_allowed(floor)]

    @classmethod
    def load_config_yaml(cls, yaml_path: str | Path | None = None) -> dict:
        """Load declarative policy repository configuration from configs/policies.yaml."""
        import yaml
        path = Path(yaml_path or (REPO_ROOT / "configs" / "policies.yaml"))
        return yaml.safe_load(path.read_text())


def compute_security_floor(intent: str, threat_flag: bool) -> int:
    """CPU-independent security floor S_min(t) = max(S_admin(I_t), S_threat(theta_t)) (Eq. 2)."""
    return int(C.floor_of(intent, threat_flag))


def ethernet_frames(header_bytes: int, mtu_payload: int = C.MTU_PAYLOAD) -> int:
    """n_frag(p) = ceil(B(p) / 1460) (Eq. 12)."""
    return math.ceil(float(header_bytes) / float(mtu_payload))
