"""Multi-Agent Reinforcement Learning (MAPPO CTDE, IPPO, PPO, A2C, DQN) Models & Checkpoints
(Section 3.3.5, Table 9, Algorithm 2).

Exposes the specialized PyTorch Actor [256, 128] and Centralized Critic [512, 256, 128]
architectures (with LayerNorm), training configuration dictionary, and checkpoint loader
for all 70 trained models in data/training/.
"""
from __future__ import annotations

import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "testbed") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "testbed"))

import qcore as C
from qtrain import Actor, mlp as build_mlp, make_models, HP as HYPERPARAMETERS, METHODS, STATE_DIM, train as train_marl


def load_trained_checkpoint(method: str, seed: int = 1, train_dir: str | Path | None = None):
    """Load any of the 70 shipped RL checkpoints (qumara, qumara_noshape, mappo_nointent, ippo, ppo, a2c, dqn)."""
    tr = Path(train_dir or (REPO_ROOT / "data" / "training"))
    base = {"qumara_nohyst": "qumara"}.get(method, method)
    if base in ("qumara", "qumara_noshape", "mappo_nointent", "ippo", "ppo"):
        ck = torch.load(tr / f"{base}_s{seed}.pt", map_location="cpu", weights_only=False)
        actors = {}
        for k, sd in ck["actors"].items():
            dim = C.OBS_DIMS[k] if k != "single" else C.GLOBAL_DIM
            actor = Actor(dim)
            actor.load_state_dict(sd)
            actor.eval()
            actors[k] = actor
        return {"backend": "torch", "method": method, "seed": seed, "actors": actors}
    if base in ("a2c", "dqn"):
        from stable_baselines3 import A2C, DQN
        cls = A2C if base == "a2c" else DQN
        model = cls.load(str(tr / f"{base}_s{seed}.zip"), device="cpu")
        return {"backend": "sb3", "method": method, "seed": seed, "model": model}
    raise ValueError(f"Unknown RL method '{method}'.")


def load_hyperparameters_yaml(yaml_path: str | Path | None = None) -> dict:
    """Load unified RL training & hysteresis hyperparameters from configs/hyperparameters.yaml."""
    import yaml
    path = Path(yaml_path or (REPO_ROOT / "configs" / "hyperparameters.yaml"))
    return yaml.safe_load(path.read_text())
