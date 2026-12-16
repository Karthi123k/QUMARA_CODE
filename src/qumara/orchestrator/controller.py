"""QuMARA Multi-Agent Orchestration Pipeline (Section 3.3.5, Eqs. 10-11, Algorithms 2 & 3).

Coordinates:
  1. Intent-weighted plurality vote over the 5 specialized agent proposals (Eq. 10)
  2. Hard NIST security-floor projection Pi_floor (Eq. 11)
  3. Confidence-based deployment hysteresis H (Algorithm 3)
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "testbed") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "testbed"))

import qcore as C
from qpolicies import LABELS, N_POLICIES


def intent_weighted_plurality_vote(
    agent_actions: dict[str, int],
    intent_weights: np.ndarray,
    costs: C.PolicyCosts,
) -> int:
    """Aggregate 5 agent proposals via intent-weighted plurality vote with wire-size tie breaking (Eq. 10)."""
    return int(C.aggregate(agent_actions, intent_weights, costs))


def project_security_floor(proposed_policy: int, floor: int, costs: C.PolicyCosts) -> int:
    """Hard security-floor projection Pi_floor(p~_t) (Eq. 11)."""
    return int(C.floor_filter(proposed_policy, floor, costs))


class DynamicHysteresis(C.Hysteresis):
    """Confidence-based switching stabilizer (Algorithm 3) with immediate security-floor bypass."""


class QuMARAController:
    """Deployment-time decentralized QuMARA inference controller (CTDE execution phase)."""

    def __init__(
        self,
        actors: dict[str, torch.nn.Module],
        costs: C.PolicyCosts,
        use_hysteresis: bool = True,
        intent_aware: bool = True,
    ):
        self.actors = actors
        self.costs = costs
        self.use_hysteresis = use_hysteresis
        self.intent_aware = intent_aware
        self.hysteresis = DynamicHysteresis(costs)

    def reset(self):
        self.hysteresis.reset()

    def decide(
        self,
        local_obs: dict[str, np.ndarray],
        telemetry_x: dict[str, float],
        prev_policy: int,
        intent: str,
        threat_flag: bool = False,
    ) -> dict:
        floor = C.floor_of(intent, threat_flag)
        weights = C.INTENTS[intent]["w"] if self.intent_aware else C.W_EVAL
        proposals: dict[str, int] = {}
        with torch.no_grad():
            for ag in C.AGENTS:
                t_obs = torch.as_tensor(local_obs[ag], dtype=torch.float32).unsqueeze(0)
                logits = self.actors[ag].net(t_obs)
                proposals[ag] = int(torch.argmax(logits, dim=-1).item())
        voted = intent_weighted_plurality_vote(proposals, weights, self.costs)
        projected = project_security_floor(voted, floor, self.costs)
        enforced = (
            int(self.hysteresis(projected, prev_policy, telemetry_x, floor))
            if self.use_hysteresis
            else projected
        )
        return {
            "proposals": proposals,
            "voted_policy": voted,
            "floor_projected_policy": projected,
            "enforced_policy": enforced,
            "enforced_label": LABELS[enforced],
            "security_floor": floor,
        }
