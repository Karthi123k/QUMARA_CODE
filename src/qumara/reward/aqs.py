"""Authentication Quality Score (AQS), Shaped Intent Reward, and Intent Satisfaction
(Section 3.3.4, Eqs. 12-17, Algorithm 1).

Separates:
  - Fixed-Weight Evaluation AQS (Eq. 15) evaluated on invariant w_eval = (0.30, 0.25, 0.25, 0.10, 0.10)
  - Intent-Weighted Shaped Training Reward R_t (Eq. 16, Algorithm 1) evaluated on w(I_t)
  - Intent Satisfaction IS_t (Eq. 17) measuring operational alignment with w(I_t)
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "testbed") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "testbed"))

import qcore as C


def compute_aqs_components(
    costs: C.PolicyCosts,
    policy_idx: int,
    prev_policy_idx: int,
    p95_ms: float,
    sla_compliance_frac: float,
    tau_ms: float,
) -> np.ndarray:
    """Compute dimensionless component vector g_t = [S_t, P_t, N_t, A_t, W_t] in [0, 1]^5."""
    return C.components(costs, policy_idx, prev_policy_idx, p95_ms, sla_compliance_frac, tau_ms)


def evaluation_aqs(g: np.ndarray, w_eval: np.ndarray | None = None) -> float:
    """Invariant Evaluation AQS evaluated on fixed reference weights w_eval (Eq. 15)."""
    return float(C.aqs(g, C.W_EVAL if w_eval is None else w_eval))


def intent_aqs(g: np.ndarray, w_intent: np.ndarray) -> float:
    """Unshaped intent-weighted AQS(g_t; w(I_t))."""
    return float(C.aqs(g, w_intent))


def shaped_intent_reward(
    g_server: np.ndarray,
    w_intent: np.ndarray,
    server_p95_ms: float,
    tau_ms: float,
    dwell_epochs: int,
    shaping: bool = True,
) -> float:
    """Algorithm 1 shaped cooperative MARL training reward R_t in [-1, 1] (Eq. 16)."""
    return float(C.shaped_reward(g_server, w_intent, server_p95_ms, tau_ms, dwell_epochs, shaping=shaping))


def intent_satisfaction(g: np.ndarray, w_intent: np.ndarray) -> float:
    """Intent Satisfaction IS_t in [0, 1] (Eq. 17)."""
    return float(C.intent_satisfaction(g, w_intent))
