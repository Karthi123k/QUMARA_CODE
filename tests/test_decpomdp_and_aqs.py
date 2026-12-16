"""Unit tests for QuMARA Revision 3.1 Dec-POMDP formulation, AQS vs Shaped Reward,
Intent Engine, Plurality Vote, Security-Floor Projection, Hysteresis, and liboqs PQC JWTs."""
from __future__ import annotations

import time
import numpy as np
import pytest

from qumara.policy import (
    POLICIES,
    LABELS,
    CATEGORY,
    PolicyRepository,
    compute_security_floor,
)
from qumara.intent import W_EVAL, INTENT_NAMES, IntentEngine
from qumara.telemetry import (
    OBS_DIMS,
    GLOBAL_DIM,
    CRITIC_STATE_DIM,
    compute_telemetry_features,
    build_specialized_observations,
    build_critic_state,
)
from qumara.reward import (
    compute_aqs_components,
    evaluation_aqs,
    intent_aqs,
    shaped_intent_reward,
    intent_satisfaction,
)
from qumara.orchestrator import (
    intent_weighted_plurality_vote,
    project_security_floor,
    DynamicHysteresis,
)
from qumara.gateway import generate_pqc_keypair, issue_pqc_jwt, PQCVerifier
from qumara.env import CalibModel, QuMARADecPOMDPEnv


def test_policy_repository_and_network_efficiency():
    repo = PolicyRepository()
    assert len(repo) == 6
    assert LABELS == ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87", "SLH-DSA-128s", "SLH-DSA-192s", "SLH-DSA-256s"]
    assert [CATEGORY[l] for l in LABELS] == [2, 3, 5, 1, 3, 5]

    effs = [s.network_efficiency for s in repo.specs]
    assert all(0.0 <= n <= 1.0 for n in effs)
    # ML-DSA-44 has smallest token -> N = 1.0; SLH-DSA-256s has largest token -> N = 0.0
    assert np.isclose(repo.get("ML-DSA-44").network_efficiency, 1.0)
    assert np.isclose(repo.get("SLH-DSA-256s").network_efficiency, 0.0)
    assert repo.get("SLH-DSA-256s").ethernet_frames == 28


def test_intent_engine_and_cpu_independent_security_floor():
    ie = IntentEngine()
    assert INTENT_NAMES == ["normal", "sensitive", "high_risk"]
    assert np.isclose(W_EVAL.sum(), 1.0)
    for name in INTENT_NAMES:
        prof = ie.resolve(name)
        assert np.isclose(prof.weights.sum(), 1.0)

    # Eq. 2: floor depends strictly on intent and threat flag, never CPU/latency
    assert compute_security_floor("normal", False) == 1
    assert compute_security_floor("normal", True) == 3
    assert compute_security_floor("sensitive", False) == 3
    assert compute_security_floor("high_risk", False) == 5
    assert compute_security_floor("high_risk", True) == 5


def test_decpomdp_observation_dimensions_and_critic_state():
    repo = PolicyRepository()
    sample_m = {
        "s_rate": 1600.0,
        "s_p95": 1.4,
        "s_mean": 0.9,
        "s_ver_ms": 0.35,
        "cpu_gw": 0.42,
        "cpu_be": 0.38,
        "mem_mb": 95.0,
        "inflight": 24,
        "theta": 0.0,
    }
    x = compute_telemetry_features(sample_m, repo.costs, p_prev=1, rate_ref=3200.0, tau_ms=2.094254)
    assert len(x) == 12

    ctrl = {"p_prev": 1, "floor": 3, "intent_idx": 1, "h": 5, "W_prev": 0.0, "threat_flag": False}
    local_obs, glob_obs = build_specialized_observations(x, ctrl, intent_aware=True)
    assert OBS_DIMS == {"sec": 7, "perf": 10, "res": 11, "int": 12, "orch": 16}
    for agent_name, dim in OBS_DIMS.items():
        assert local_obs[agent_name].shape == (dim,)
    assert glob_obs.shape == (GLOBAL_DIM,)
    assert GLOBAL_DIM == 26

    z = build_critic_state(glob_obs, W_EVAL, offered_rate_rps=1600.0, attack_fraction=0.05)
    assert z.shape == (CRITIC_STATE_DIM,)
    assert CRITIC_STATE_DIM == 33


def test_plurality_vote_floor_projection_and_hysteresis():
    repo = PolicyRepository()
    ie = IntentEngine()
    w_hr = ie.resolve("high_risk").weights  # w_S = 0.50 dominates

    # Security agent proposes ML-DSA-87 (idx 2), others split across ML-DSA-44 (0) and ML-DSA-65 (1)
    proposals = {"sec": 2, "perf": 0, "int": 0, "res": 1, "orch": 1}
    voted = intent_weighted_plurality_vote(proposals, w_hr, repo.costs)
    assert voted == 2  # 0.50 > 0.25 (0.15+0.10) and > 0.25 (0.15+0.10)

    # Hard security-floor projection (Eq. 11) upgrades SLH-DSA-128s (cat 1) -> ML-DSA-65 (cat 3, cheapest >= 3)
    assert project_security_floor(3, floor=3, costs=repo.costs) == 1
    assert project_security_floor(1, floor=5, costs=repo.costs) == 2  # ML-DSA-87 is cheaper than SLH-DSA-256s

    # Algorithm 3 hysteresis immediately bypasses smoothing when p_prev violates elevated floor
    hyst = DynamicHysteresis(repo.costs)
    x = {"lp95": 0.5, "cpu_gw": 0.3, "lam": 0.5, "theta": 0.0}
    hyst(1, 1, x, floor=3)
    hyst(1, 1, x, floor=3)
    enforced = hyst(p_new=2, p_prev=1, x=x, floor=5)
    assert enforced == 2


def test_invariant_evaluation_aqs_vs_shaped_reward():
    repo = PolicyRepository()
    ie = IntentEngine()
    g = compute_aqs_components(repo.costs, policy_idx=2, prev_policy_idx=2, p95_ms=0.9, sla_compliance_frac=0.99, tau_ms=2.094254)
    # Evaluation AQS uses fixed W_EVAL regardless of active intent
    aqs_eval = evaluation_aqs(g)
    aqs_norm = intent_aqs(g, ie.resolve("normal").weights)
    aqs_hr = intent_aqs(g, ie.resolve("high_risk").weights)
    assert aqs_hr != aqs_norm
    assert -1.0 <= aqs_eval <= 1.0

    # SLA breach override in Algorithm 1 sets shaped training reward to -1.0
    g_breach = compute_aqs_components(repo.costs, 2, 2, p95_ms=3.5, sla_compliance_frac=0.40, tau_ms=2.094254)
    r_breach = shaped_intent_reward(g_breach, ie.resolve("sensitive").weights, server_p95_ms=3.5, tau_ms=2.094254, dwell_epochs=4, shaping=True)
    assert r_breach == -1.0
    assert 0.0 <= intent_satisfaction(g, ie.resolve("high_risk").weights) <= 1.0


def test_liboqs_jwt_roundtrip_and_grace_window():
    verifier = PQCVerifier()
    import json
    from pathlib import Path
    tokens = json.loads((Path(__file__).resolve().parents[1] / "keys" / "tokens.json").read_text())

    # Active = ML-DSA-65, Floor = 3
    now = time.time()
    verifier.state = {
        "version": 1,
        "active": "ML-DSA-87",
        "previous": "ML-DSA-65",
        "prev_valid_until": now + 5.0,
        "floor": 3,
    }
    ok_new, _, _, _ = verifier.verify(tokens["ML-DSA-87"][0], now=now)
    ok_grace, _, _, _ = verifier.verify(tokens["ML-DSA-65"][0], now=now + 2.0)
    expired_grace, why_exp, _, _ = verifier.verify(tokens["ML-DSA-65"][0], now=now + 6.0)
    below_fl, why_fl, _, _ = verifier.verify(tokens["ML-DSA-44"][0], now=now)
    assert ok_new is True
    assert ok_grace is True
    assert expired_grace is False and why_exp == "not_accepted"
    assert below_fl is False and why_fl == "below_floor"

    # Fresh keypair generation & signing via liboqs
    pk, sk = generate_pqc_keypair("ML-DSA-65")
    jwt_tok = issue_pqc_jwt("ML-DSA-65", sk, subject="unit-test-user")
    assert len(jwt_tok.split(".")) == 3 and len(pk) > 0


def test_decpomdp_emulator_episode_rollout():
    cm = CalibModel()
    env = QuMARADecPOMDPEnv(cm, mode="multi", intent_aware=True, shaping=True, hysteresis=True, T=10, seed=42)
    local_obs, glob_obs = env.reset(intent="sensitive", sched_seed=20001)
    assert glob_obs.shape == (26,)
    for _ in range(10):
        local_obs, glob_obs, reward, done, info = env.step({ag: 1 for ag in OBS_DIMS})
        assert info["floor_ok"] == 1.0
        assert -1.0 <= reward <= 1.0
    assert done is True
