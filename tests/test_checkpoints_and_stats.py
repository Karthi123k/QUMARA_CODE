"""Verification tests for YAML configurations, 1,723-record calibration dataset,
all 70 trained RL checkpoints, QuMARAController inference, and statistical analysis functions."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import yaml

from qumara.env import CalibModel
from qumara.intent import IntentEngine
from qumara.marl import load_trained_checkpoint, load_hyperparameters_yaml
from qumara.orchestrator import QuMARAController
from qumara.policy import PolicyRepository
from qumara.telemetry import compute_telemetry_features, build_specialized_observations
from qumara.statistics import welch_anova, holm_bonferroni, effect_size_hedges_g, ci95_t

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_yaml_configurations_match_manuscript():
    pol_cfg = PolicyRepository.load_config_yaml()
    int_cfg = IntentEngine.load_config_yaml()
    hp_cfg = load_hyperparameters_yaml()

    assert len(pol_cfg["policies"]) == 6
    assert set(int_cfg["intents"].keys()) == {"normal", "sensitive", "high_risk"}
    assert np.isclose(sum(int_cfg["evaluation_aqs_weights"].values()), 1.0)
    assert hp_cfg["training"]["total_steps"] == 1000000
    assert len(hp_cfg["training"]["seeds"]) == 10


def test_calibration_dataset_and_all_70_trained_checkpoints():
    cm = CalibModel()
    assert int(cm.cnt.sum()) == 1723
    assert len(cm.rates) == 9
    assert np.isclose(cm.tau, 25.0, atol=1e-4)

    tr_dir = REPO_ROOT / "data" / "training"
    for method in ("qumara", "qumara_noshape", "mappo_nointent", "ippo", "ppo"):
        for seed in range(1, 11):
            assert (tr_dir / f"{method}_s{seed}.pt").exists()
    for method in ("a2c", "dqn"):
        for seed in range(1, 11):
            assert (tr_dir / f"{method}_s{seed}.zip").exists()

    # Load seed-1 QuMARA checkpoint and execute closed-loop QuMARAController decision
    ckpt = load_trained_checkpoint("qumara", seed=1)
    ctrl = QuMARAController(ckpt["actors"], cm.costs, use_hysteresis=True, intent_aware=True)
    m = cm.sample(p=1, lam=1600.0, rng=np.random.default_rng(7))
    m["theta"] = 0.0
    x = compute_telemetry_features(m, cm.costs, p_prev=1, rate_ref=3200.0, tau_ms=cm.tau)
    local_obs, _ = build_specialized_observations(
        x,
        {"p_prev": 1, "floor": 3, "intent_idx": 1, "h": 4, "W_prev": 0.0, "threat_flag": False},
        intent_aware=True,
    )
    decision = ctrl.decide(local_obs, x, prev_policy=1, intent="sensitive", threat_flag=False)
    assert decision["security_floor"] == 3
    assert cm.costs.cat[decision["enforced_policy"]] >= 3


def test_statistical_inference_utilities():
    g1 = np.array([0.558, 0.560, 0.559, 0.557, 0.561, 0.559, 0.560, 0.558, 0.559, 0.560])
    g2 = np.array([0.506, 0.509, 0.504, 0.507, 0.508, 0.505, 0.506, 0.507, 0.505, 0.508])
    g3 = np.array([0.489, 0.487, 0.491, 0.488, 0.490, 0.486, 0.489, 0.490, 0.488, 0.487])

    anova = welch_anova([g1, g2, g3])
    assert anova["F"] > 100.0 and anova["p"] < 1e-10

    adj = holm_bonferroni([0.001, 0.020, 0.040])
    assert np.allclose(adj, [0.003, 0.040, 0.040])

    es = effect_size_hedges_g(g1, g2, n_boot=2000, seed=42)
    assert es["hedges_g"] > 10.0 and es["ci95_low"] > 5.0

    mean, sd, hw = ci95_t(g1)
    assert 0.558 < mean < 0.561 and sd > 0 and hw > 0
