"""A2C and DQN baselines (Stable-Baselines3) on the same emulator, observation (global
vector o_t), shaped intent-weighted reward, security floor filter and step budget.
Usage: python qtrain_sb3.py <a2c|dqn> <seed> <total_steps>
"""
import json, os, sys, time
import numpy as np
import gymnasium as gym
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcore as C
from qenv import QEnv, CalibModel
from qpolicies import N_POLICIES

torch.set_num_threads(1)
OUT = os.path.join(HERE, "..", "data", "training")


class GymQ(gym.Env):
    def __init__(self, cm, seed):
        self.e = QEnv(cm, mode="single", intent_aware=True, shaping=True, seed=seed)
        self.observation_space = gym.spaces.Box(-5, 5, (C.GLOBAL_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(N_POLICIES)

    def reset(self, seed=None, options=None):
        o, g = self.e.reset()
        return g.astype(np.float32), {}

    def step(self, a):
        o, g, r, done, info = self.e.step(int(a))
        return g.astype(np.float32), r, False, done, info


def main(algo, seed, total):
    from stable_baselines3 import A2C, DQN
    from stable_baselines3.common.vec_env import DummyVecEnv
    cm = CalibModel()
    t0 = time.time()
    kw = dict(learning_rate=3e-4, gamma=0.99, seed=seed, verbose=0, policy_kwargs=dict(net_arch=[256, 128]), device="cpu")
    if algo == "a2c":
        env = DummyVecEnv([lambda k=k: GymQ(cm, seed * 100 + k) for k in range(8)])
        model = A2C("MlpPolicy", env, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, gae_lambda=0.95, n_steps=16, **kw)
    else:
        env = GymQ(cm, seed * 100)
        model = DQN("MlpPolicy", env, buffer_size=50000, learning_starts=1000, batch_size=64,
                    target_update_interval=1000, exploration_fraction=0.2, exploration_final_eps=0.02, **kw)
    model.learn(total_timesteps=total)
    os.makedirs(OUT, exist_ok=True)
    model.save(f"{OUT}/{algo}_s{seed}")
    json.dump({"method": algo, "seed": seed, "total_steps": total, "wall_s": time.time() - t0},
              open(f"{OUT}/{algo}_s{seed}.json", "w"))
    print(algo, seed, "done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
