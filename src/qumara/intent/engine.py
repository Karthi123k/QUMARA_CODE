"""Intent Engine (Section 3.3.2, Table 3).

Translates high-level operator security intents ('normal', 'sensitive', 'high_risk')
into normalized preference weight vectors w(I_t) in Delta^5 and administrative NIST
security floors S_admin(I_t), strictly separated from the fixed evaluation reference
vector w_eval = (0.30, 0.25, 0.25, 0.10, 0.10).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "testbed") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "testbed"))

import qcore as C

W_EVAL: np.ndarray = C.W_EVAL.copy()
INTENT_NAMES: list[str] = list(C.INTENT_NAMES)


@dataclass(frozen=True)
class IntentProfile:
    name: str
    index: int
    weights: np.ndarray
    admin_floor: int


class IntentEngine:
    """Deterministic operator-intent translator (Table 3)."""

    def __init__(self):
        self.profiles: dict[str, IntentProfile] = {
            name: IntentProfile(
                name=name,
                index=idx,
                weights=C.INTENTS[name]["w"].copy(),
                admin_floor=int(C.INTENTS[name]["floor"]),
            )
            for idx, name in enumerate(INTENT_NAMES)
        }

    def resolve(self, intent: str) -> IntentProfile:
        if intent not in self.profiles:
            raise ValueError(f"Unknown intent '{intent}'. Expected one of {INTENT_NAMES}.")
        return self.profiles[intent]

    def one_hot(self, intent: str) -> np.ndarray:
        prof = self.resolve(intent)
        vec = np.zeros(len(INTENT_NAMES), dtype=np.float64)
        vec[prof.index] = 1.0
        return vec

    def effective_floor(self, intent: str, threat_flag: bool = False) -> int:
        return int(C.floor_of(intent, threat_flag))

    @classmethod
    def load_config_yaml(cls, yaml_path: str | Path | None = None) -> dict:
        """Load declarative operator intent & evaluation weight profiles from configs/intents.yaml."""
        import yaml
        path = Path(yaml_path or (REPO_ROOT / "configs" / "intents.yaml"))
        return yaml.safe_load(path.read_text())
