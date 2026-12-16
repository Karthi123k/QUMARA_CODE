"""Evaluate all methods in the trace-driven emulator on held-out schedules.

Held-out schedule seeds 20000+k (never used in training, which draws random seeds).
For each method, model seed (1..10) and intent: 20 episodes of 90 epochs.
Per-episode means are stored; the model seed is the unit of statistical analysis.
Usage: python qeval_emu.py <out.json>
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcore as C
from qenv import QEnv, CalibModel
from qpolicies import INDEX
from qtrain import Actor

torch.set_num_threads(1)
TR = os.environ.get("TRAIN_DIR", os.path.join(HERE, "..", "data", "training"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3,4,5,6,7,8,9,10").split(",")]
N_EP = int(os.environ.get("N_EP", "20"))
METHODS = ["qumara", "qumara_nohyst", "qumara_noshape", "mappo_nointent", "ippo", "ppo", "a2c", "dqn", "rule", "static", "fixed"]
KEYS = ["aqs_eval", "aqs_intent", "is", "p95", "p50", "sla", "tput", "cpu", "bytes", "switch", "floor_ok"]


def load(method, seed):
    base = {"qumara_nohyst": "qumara"}.get(method, method)
    if base in ("qumara", "qumara_noshape", "mappo_nointent", "ippo", "ppo"):
        ck = torch.load(f"{TR}/{base}_s{seed}.pt", weights_only=False)
        acts = {}
        for k, sd in ck["actors"].items():
            a = Actor(C.OBS_DIMS[k] if k != "single" else C.GLOBAL_DIM)
            a.load_state_dict(sd)
            a.eval()
            acts[k] = a
        return "torch", acts
    if base in ("a2c", "dqn"):
        from stable_baselines3 import A2C, DQN
        return "sb3", (A2C if base == "a2c" else DQN).load(f"{TR}/{base}_s{seed}.zip", device="cpu")
    return "rule", None


def run(method, seed, intent, cm):
    kind, model = load(method, seed)
    multi = (kind == "torch") and ("single" not in model)
    env = QEnv(
        cm,
        mode="multi" if multi else "single",
        intent_aware=(method != "mappo_nointent"),
        hysteresis=(method in ("qumara", "qumara_noshape")),
        T=90,
        intent=intent,
        seed=seed * 7919,
    )
    eps = []
    pol_counts = np.zeros(6, dtype=int)
    prop_changes = 0
    acc_changes = 0
    comp_sums = np.zeros(5, dtype=float)
    comp_n = 0
    for k in range(N_EP):
        o, g = env.reset(intent=intent, sched_seed=20000 + k)
        if method in ("static", "fixed"):
            env.p_prev = INDEX["ML-DSA-65"] if method == "static" else INDEX["SLH-DSA-256s"]
        acc = {key: [] for key in KEYS}
        done = False
        while not done:
            p_before = env.p_prev
            if kind == "torch":
                with torch.no_grad():
                    if multi:
                        a = {ag: int(model[ag].net(torch.as_tensor(o[ag], dtype=torch.float32)).argmax()) for ag in C.AGENTS}
                    else:
                        a = int(model["single"].net(torch.as_tensor(g, dtype=torch.float32)).argmax())
            elif kind == "sb3":
                a = int(model.predict(g.astype(np.float32), deterministic=True)[0])
            else:
                fl = C.floor_of(env.intent, env.threat_flag)
                if method == "static":
                    a = INDEX["ML-DSA-65"]
                elif method == "fixed":
                    a = INDEX["SLH-DSA-256s"]
                else:
                    a = env.costs.cheapest_allowed(fl) if env.m["cpu_gw"] > 0.7 else C.floor_filter(INDEX["ML-DSA-87"], fl, env.costs)
            if method in ("static", "fixed"):
                o, g, r, done, info = step_forced(env, a)
                cand_after_floor = a
            else:
                fl_now = C.floor_of(env.intent, env.threat_flag)
                prop_now = C.aggregate(a, env.w_agg, env.costs) if multi else int(a)
                cand_after_floor = C.floor_filter(prop_now, fl_now, env.costs)
                o, g, r, done, info = env.step(a)
            if cand_after_floor != p_before:
                prop_changes += 1
                if info["p"] != p_before:
                    acc_changes += 1
            pol_counts[info["p"]] += 1
            comp_sums += np.array([info.get("gS", 0.0), info.get("gP", 0.0), info.get("gN", 0.0), info.get("gA", 0.0), info.get("gW", 0.0)])
            comp_n += 1
            for key in KEYS:
                acc[key].append(info[key])
        eps.append({key: float(np.mean(v)) for key, v in acc.items()})
    return {
        "episodes": eps,
        "pol_counts": pol_counts.tolist(),
        "prop_changes": int(prop_changes),
        "acc_changes": int(acc_changes),
        "comp_means": (comp_sums / max(1, comp_n)).tolist(),
    }


def step_forced(env, p):
    floor = C.floor_of(env.intent, env.threat_flag)
    env.t += 1
    lam, rho = env.lam[env.t], env.rho[env.t]
    m = env._measure(p, lam, rho)
    g_cli = C.components(env.costs, p, env.p_prev, m["c_p95"], m["c_sla_frac"], env.tau)
    info = {
        "p": p,
        "aqs_eval": C.aqs(g_cli, C.W_EVAL),
        "aqs_intent": C.aqs(g_cli, env.w_int),
        "is": C.intent_satisfaction(g_cli, env.w_int),
        "p95": m["c_p95"], "p50": m["c_p50"],
        "sla": m["c_sla_frac"], "tput": m["c_ok_frac"] * lam,
        "cpu": m["cpu_gw"] + m["cpu_be"],
        "bytes": env.costs.b[p], "switch": g_cli[4],
        "floor_ok": float(env.costs.cat[p] >= floor),
        "gS": g_cli[0], "gP": g_cli[1], "gN": g_cli[2], "gA": g_cli[3], "gW": g_cli[4],
    }
    env.W_prev, env.h, env.p_prev, env.m = g_cli[4], env.h + 1, p, m
    env._update_threat()
    o, g = env._obs()
    return o, g, 0.0, env.t >= env.T, info


def main():
    out = sys.argv[1]
    cm = CalibModel()
    res = {}
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else METHODS
    for m in methods:
        res[m] = {}
        for it in C.INTENT_NAMES:
            res[m][it] = {}
            for s in SEEDS:
                res[m][it][str(s)] = run(m, s, it, cm)
        print("done", m, flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
