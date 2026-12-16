"""Telemetry Normalization & Dec-POMDP Specialized Agent Observation Projections
(Section 3.3.3, Table 4, Eq. 9).

Projects the 12 normalized server-side telemetry features x_t and control state into:
  - o_t^sec  (7-D)  : Security Agent
  - o_t^perf (10-D) : Performance Agent
  - o_t^res  (11-D) : Resource Agent
  - o_t^int  (12-D) : Intent / Bandwidth Agent
  - o_t^orch (16-D) : Orchestrator Agent
  - o_t      (26-D) : Deduplicated global union vector for single-agent baselines
  - z_t      (33-D) : Centralized CTDE training critic state (o_t || w(I_t) || lam || rho)
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "testbed") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "testbed"))

import qcore as C

AGENTS = list(C.AGENTS)
OBS_DIMS = dict(C.OBS_DIMS)
GLOBAL_DIM = int(C.GLOBAL_DIM)
CRITIC_STATE_DIM = GLOBAL_DIM + 5 + 2


def compute_telemetry_features(
    measurement: dict,
    costs: C.PolicyCosts,
    p_prev: int,
    rate_ref: float = 3200.0,
    tau_ms: float = 25.0,
) -> dict[str, float]:
    """Normalize raw 1-s server pod telemetry into the 12 dimensionless Table 4 features."""
    return C.telemetry_features(measurement, costs, p_prev, rate_ref, tau_ms)


def build_specialized_observations(
    telemetry_x: dict[str, float],
    ctrl_state: dict,
    intent_aware: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Build local Dec-POMDP observations o_t^i for i in {sec, perf, res, int, orch} and union o_t (Eq. 9)."""
    return C.build_obs(telemetry_x, ctrl_state, intent_aware=intent_aware)


def build_critic_state(
    global_obs: np.ndarray,
    weights: np.ndarray,
    offered_rate_rps: float,
    attack_fraction: float,
    rate_ref: float = 3200.0,
) -> np.ndarray:
    """Construct the 33-D centralized CTDE critic state z_t used exclusively during training."""
    return np.concatenate([
        global_obs,
        weights,
        np.array([offered_rate_rps / rate_ref, attack_fraction * 10.0], dtype=np.float64),
    ])
