#!/usr/bin/env python3
"""Controlled diagnostic evaluations on the 10 trained checkpoints:
  1. Permutation feature importance across all 10 QuMARA seeds (with 95% CI).
  2. Evaluation-weight sensitivity analysis (-20% to +20% perturbations).
  3. Telemetry observation noise robustness (0% to 30% multiplicative Gaussian noise),
     comparing QuMARA (with hysteresis) vs QuMARA w/o hysteresis, PPO, Rule-Based, Static, Fixed.
  4. Stationary rate-scaling evaluation across 200..3,200 req/s offered loads.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

EXP = Path(__file__).resolve().parent.parent
TESTBED = EXP / "testbed"
sys.path.insert(0, str(TESTBED))

import qcore as C
from qenv import QEnv, CalibModel
from qpolicies import INDEX, LABELS
from qeval_emu import load as load_model, step_forced

torch.set_num_threads(1)
SEEDS = list(range(1, 11))


def eval_rate_scaling(cm):
    """Evaluate methods across each stationary calibration rate 200..3200 req/s."""
    rates = [float(r) for r in cm.rates]
    methods = ["qumara", "mappo_nointent", "ppo", "rule", "static", "fixed"]
    out = {"rates": rates, "methods": {}}
    for m in methods:
        out["methods"][m] = {}
        for intent in ["normal", "sensitive"]:
            per_rate = {str(int(r)): [] for r in rates}
            for s in SEEDS:
                kind, model = load_model(m, s)
                multi = (kind == "torch") and ("single" not in model)
                for r_val in rates:
                    env = QEnv(
                        cm,
                        mode="multi" if multi else "single",
                        intent_aware=(m != "mappo_nointent"),
                        hysteresis=(m == "qumara"),
                        T=40,
                        intent=intent,
                        seed=s * 313 + int(r_val),
                    )
                    o, g = env.reset(intent=intent, sched_seed=30000 + s)
                    # Override schedule with constant stationary rate r_val and zero attack
                    env.lam[:] = r_val
                    env.rho[:] = 0.0
                    if m in ("static", "fixed"):
                        env.p_prev = INDEX["ML-DSA-65"] if m == "static" else INDEX["SLH-DSA-256s"]
                    env.m = env._measure(env.p_prev, r_val, 0.0)
                    o, g = env._obs()
                    acc = {"p95": [], "p50": [], "tput": [], "cpu": [], "bytes": [], "aqs_eval": [], "sla": []}
                    done = False
                    step_idx = 0
                    while not done:
                        if kind == "torch":
                            with torch.no_grad():
                                if multi:
                                    a = {ag: int(model[ag].net(torch.as_tensor(o[ag], dtype=torch.float32)).argmax()) for ag in C.AGENTS}
                                else:
                                    a = int(model["single"].net(torch.as_tensor(g, dtype=torch.float32)).argmax())
                        else:
                            fl = C.floor_of(env.intent, env.threat_flag)
                            if m == "static":
                                a = INDEX["ML-DSA-65"]
                            elif m == "fixed":
                                a = INDEX["SLH-DSA-256s"]
                            else:
                                a = env.costs.cheapest_allowed(fl) if env.m["cpu_gw"] > 0.7 else INDEX["ML-DSA-87"]
                        if m in ("static", "fixed"):
                            o, g, _, done, info = step_forced(env, a)
                        else:
                            o, g, _, done, info = env.step(a)
                        step_idx += 1
                        if step_idx > 5:  # discard initial 5 transient steps
                            for k in acc:
                                acc[k].append(info[k])
                    per_rate[str(int(r_val))].append({k: float(np.mean(v)) for k, v in acc.items()})
            out["methods"][m][intent] = {}
            for r_key, seed_list in per_rate.items():
                out["methods"][m][intent][r_key] = {
                    k: {
                        "mean": float(np.mean([d[k] for d in seed_list])),
                        "sd": float(np.std([d[k] for d in seed_list], ddof=1)),
                    }
                    for k in ["p95", "p50", "tput", "cpu", "bytes", "aqs_eval", "sla"]
                }
        print("rate_scaling done:", m, flush=True)
    return out


def eval_noise_robustness(cm):
    """Inject multiplicative Gaussian noise into normalized telemetry features x_t."""
    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    methods = ["qumara", "qumara_nohyst", "ppo", "rule", "static", "fixed"]
    telemetry_keys = ["lam", "lp95", "lmean", "ver", "cpu_gw", "cpu_be", "mem", "infl", "theta", "bw"]
    out = {"noise_levels": noise_levels, "methods": {}}

    for m in methods:
        out["methods"][m] = {}
        for nl in noise_levels:
            seed_aqs, seed_sw = [], []
            for s in SEEDS:
                kind, model = load_model(m, s)
                multi = (kind == "torch") and ("single" not in model)
                noise_rng = np.random.default_rng(90000 + s * 97 + int(nl * 1000))
                ep_aqs, ep_sw = [], []
                for it in C.INTENT_NAMES:
                    env = QEnv(
                        cm,
                        mode="multi" if multi else "single",
                        intent_aware=True,
                        hysteresis=(m == "qumara"),
                        T=90,
                        intent=it,
                        seed=s * 7919,
                    )
                    for k in range(10):
                        o, g = env.reset(intent=it, sched_seed=20000 + k)
                        if m in ("static", "fixed"):
                            env.p_prev = INDEX["ML-DSA-65"] if m == "static" else INDEX["SLH-DSA-256s"]
                        aqs_l, sw_l = [], []
                        done = False
                        while not done:
                            # Perturb observed telemetry x_t (not underlying physical state!)
                            if nl > 0:
                                x_noisy = dict(env.x)
                                for tk in telemetry_keys:
                                    x_noisy[tk] = float(np.clip(x_noisy[tk] * (1.0 + noise_rng.normal(0.0, nl)), 0.0, 4.0))
                                env.x = x_noisy
                                o, g = C.build_obs(x_noisy, env.ctrl(), env.intent_aware)
                            if kind == "torch":
                                with torch.no_grad():
                                    if multi:
                                        a = {ag: int(model[ag].net(torch.as_tensor(o[ag], dtype=torch.float32)).argmax()) for ag in C.AGENTS}
                                    else:
                                        a = int(model["single"].net(torch.as_tensor(g, dtype=torch.float32)).argmax())
                            else:
                                fl = C.floor_of(env.intent, env.threat_flag)
                                if m == "static":
                                    a = INDEX["ML-DSA-65"]
                                elif m == "fixed":
                                    a = INDEX["SLH-DSA-256s"]
                                else:
                                    cpu_obs = env.x["cpu_gw"]
                                    a = env.costs.cheapest_allowed(fl) if cpu_obs > 0.7 else INDEX["ML-DSA-87"]
                            if m in ("static", "fixed"):
                                o, g, _, done, info = step_forced(env, a)
                            else:
                                o, g, _, done, info = env.step(a)
                            aqs_l.append(info["aqs_eval"])
                            sw_l.append(info["switch"] * 60.0)
                        ep_aqs.append(float(np.mean(aqs_l)))
                        ep_sw.append(float(np.mean(sw_l)))
                seed_aqs.append(float(np.mean(ep_aqs)))
                seed_sw.append(float(np.mean(ep_sw)))
            out["methods"][m][f"{nl:.2f}"] = {
                "aqs_mean": float(np.mean(seed_aqs)),
                "aqs_sd": float(np.std(seed_aqs, ddof=1)),
                "sw_mean": float(np.mean(seed_sw)),
                "sw_sd": float(np.std(seed_sw, ddof=1)),
            }
        print("noise_robustness done:", m, flush=True)
    return out


def eval_weight_sensitivity(emu_data):
    """Evaluate sensitivity of Evaluation AQS across -20%..+20% perturbations of W_EVAL."""
    # Recompute AQS from per-method mean component vectors [S, P, N, A, W] stored in emu_data
    deltas = [-0.20, -0.10, 0.0, 0.10, 0.20]
    comp_names = ["alpha_sec", "beta_perf", "kappa_net", "delta_avail", "mu_switch"]
    methods = ["qumara", "mappo_nointent", "ippo", "ppo", "rule", "static", "fixed"]
    out = {"deltas": deltas, "components": {}}
    for ci, cname in enumerate(comp_names):
        out["components"][cname] = {}
        for m in methods:
            vals_by_delta = []
            for d in deltas:
                w = C.W_EVAL.copy()
                w[ci] = max(0.01, w[ci] * (1.0 + d))
                # Normalize positive weights + switching penalty proportionally so sum(w) == 1.0
                w = w / np.sum(w)
                seed_scores = []
                for s in SEEDS:
                    it_scores = []
                    for it in C.INTENT_NAMES:
                        g = np.array(emu_data[m][it][str(s)]["comp_means"])
                        it_scores.append(C.aqs(g, w))
                    seed_scores.append(float(np.mean(it_scores)))
                vals_by_delta.append({
                    "delta": d,
                    "mean": float(np.mean(seed_scores)),
                    "sd": float(np.std(seed_scores, ddof=1)),
                })
            out["components"][cname][m] = vals_by_delta
    return out


def eval_feature_importance(cm):
    """Permutation importance across all 10 trained QuMARA seeds on held-out trajectories."""
    # Feature groups in (x, ctrl)
    groups = {
        "Operator Intent & Floor": ("ctrl", ["intent_idx", "floor"]),
        "Gateway Latency (p95 & mean)": ("x", ["lp95", "lmean"]),
        "Gateway & Service CPU": ("x", ["cpu_gw", "cpu_be"]),
        "Offered Rate & Queue": ("x", ["lam", "infl"]),
        "Token Size & Fragmentation": ("x", ["hdr", "nfrag", "bw"]),
        "Signature Verification Time": ("x", ["ver"]),
        "Forgery Rate & Policy History": ("both", ["theta", "threat_flag", "p_prev", "h", "W_prev"]),
    }

    # First collect a clean reference trajectory dataset of (x, ctrl, intent) across held-out episodes
    seed_raw_imp = {g: [] for g in groups}
    seed_disagree = {g: [] for g in groups}

    for s in SEEDS:
        _, actors = load_model("qumara", s)
        rng = np.random.default_rng(5000 + s)
        traj_x, traj_ctrl, traj_w, base_votes = [], [], [], []

        for it in C.INTENT_NAMES:
            env = QEnv(cm, mode="multi", intent_aware=True, hysteresis=False, T=90, intent=it, seed=s * 7919)
            w_agg = C.INTENTS[it]["w"]
            for k in range(10):
                o, _ = env.reset(intent=it, sched_seed=20000 + k)
                done = False
                while not done:
                    traj_x.append(dict(env.x))
                    traj_ctrl.append(dict(env.ctrl()))
                    traj_w.append(w_agg)
                    with torch.no_grad():
                        a = {ag: int(actors[ag].net(torch.as_tensor(o[ag], dtype=torch.float32)).argmax()) for ag in C.AGENTS}
                    vote = C.aggregate(a, w_agg, cm.costs)
                    base_votes.append(vote)
                    o, _, _, done, _ = env.step(a)

        N = len(traj_x)
        base_votes = np.array(base_votes)

        # For each feature group, permute its entries across the N states (15 repeats) and measure vote flip rate & logit shift
        for gname, (kind, fkeys) in groups.items():
            flips = []
            kl_shifts = []
            # Compute baseline aggregated action probabilities
            for rep in range(10):
                perm = rng.permutation(N)
                diff_cnt = 0
                prob_l1 = 0.0
                for idx_i in range(N):
                    j = int(perm[idx_i])
                    x_p = dict(traj_x[idx_i])
                    c_p = dict(traj_ctrl[idx_i])
                    for fk in fkeys:
                        if fk in x_p:
                            x_p[fk] = traj_x[j][fk]
                        if fk in c_p:
                            c_p[fk] = traj_ctrl[j][fk]
                    o_orig, _ = C.build_obs(traj_x[idx_i], traj_ctrl[idx_i], True)
                    o_perm, _ = C.build_obs(x_p, c_p, True)
                    w_cur = traj_w[idx_i]
                    with torch.no_grad():
                        a_p = {}
                        p_orig_vec = np.zeros(6)
                        p_perm_vec = np.zeros(6)
                        for ag in C.AGENTS:
                            lg0 = actors[ag].net(torch.as_tensor(o_orig[ag], dtype=torch.float32))
                            lg1 = actors[ag].net(torch.as_tensor(o_perm[ag], dtype=torch.float32))
                            pr0 = torch.softmax(lg0, dim=-1).numpy()
                            pr1 = torch.softmax(lg1, dim=-1).numpy()
                            a_p[ag] = int(lg1.argmax())
                            wi = w_cur[C.AGENT_COMPONENT[ag]]
                            p_orig_vec += wi * pr0
                            p_perm_vec += wi * pr1
                    v_p = C.aggregate(a_p, w_cur, cm.costs)
                    if v_p != base_votes[idx_i]:
                        diff_cnt += 1
                    prob_l1 += float(0.5 * np.sum(np.abs(p_orig_vec - p_perm_vec)))
                flips.append(diff_cnt / N)
                kl_shifts.append(prob_l1 / N)
            seed_disagree[gname].append(float(np.mean(flips)))
            seed_raw_imp[gname].append(float(np.mean(kl_shifts)))
        print(f"feature_importance done: seed {s}", flush=True)

    # Normalize per-seed total variation importance across groups so each seed sums to 1.0
    per_seed_norm = {g: [] for g in groups}
    for si in range(len(SEEDS)):
        tot = sum(seed_raw_imp[g][si] for g in groups)
        for g in groups:
            per_seed_norm[g].append(seed_raw_imp[g][si] / max(1e-9, tot))

    summary = {}
    for g in groups:
        arr = np.array(per_seed_norm[g])
        fl = np.array(seed_disagree[g])
        ci95 = 2.262 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr))
        summary[g] = {
            "norm_importance_mean": float(np.mean(arr)),
            "norm_importance_sd": float(np.std(arr, ddof=1)),
            "norm_importance_ci95": float(ci95),
            "vote_flip_rate_mean": float(np.mean(fl)),
            "vote_flip_rate_sd": float(np.std(fl, ddof=1)),
        }
    return dict(sorted(summary.items(), key=lambda kv: kv[1]["norm_importance_mean"], reverse=True))


def main():
    res_dir = EXP / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    cm = CalibModel()

    emu_path = res_dir / "emulator_eval.json"
    if emu_path.exists():
        emu_data = json.loads(emu_path.read_text())
        ws = eval_weight_sensitivity(emu_data)
        (res_dir / "weight_sensitivity.json").write_text(json.dumps(ws, indent=1))
        print("Saved weight_sensitivity.json", flush=True)

    rs = eval_rate_scaling(cm)
    (res_dir / "rate_scaling.json").write_text(json.dumps(rs, indent=1))
    print("Saved rate_scaling.json", flush=True)

    nr = eval_noise_robustness(cm)
    (res_dir / "noise_robustness.json").write_text(json.dumps(nr, indent=1))
    print("Saved noise_robustness.json", flush=True)

    fi = eval_feature_importance(cm)
    (res_dir / "feature_importance.json").write_text(json.dumps(fi, indent=1))
    print("Saved feature_importance.json", flush=True)


if __name__ == "__main__":
    main()
