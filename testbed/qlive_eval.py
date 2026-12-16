"""Live closed-loop Kubernetes evaluation of QuMARA and baselines on the k3d testbed.

Concurrently runs:
  1. Open-loop client LoadGen (Poisson arrivals + Pareto bursts + forgery/downgrade attacks)
     through Traefik Ingress -> qumara-gateway (2 pods) -> qumara-backend (2 pods).
  2. Out-of-band QuMARA controller (1-second decision epochs) with microsecond-level
     instrumentation of every control-plane stage:
       - telemetry collection (GET /qc/drain + JSON parse + payload bytes)
       - feature construction & observation building
       - intent & policy repository lookup
       - actor inference (5 actors for MARL, 1 actor for single-agent)
       - vote aggregation, security-floor projection, and hysteresis thresholding
       - policy repository / control-service write (POST /qc/policy on switch)
       - pod synchronization delay tracking (GET /qc/sync)
       - structured audit logging to disk
Also executes live security & downgrade-resistance verification tests.
"""
import asyncio
import json
import os
import resource
import sys
import time
from pathlib import Path
import aiohttp
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcore as C
from qenv import CalibModel
from qpolicies import LABELS, INDEX, CATEGORY
from qworkload import make_schedule
from qeval_emu import load as load_model
from loadgen import LoadGen, load_tokens, BASE

torch.set_num_threads(1)
EXP = Path(HERE).resolve().parent


def read_secrets():
    sec = {}
    env_file = EXP / "keys" / "control_secrets.env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line:
                k, v = line.strip().split("=", 1)
                sec[k] = v
    return (
        os.environ.get("CONTROLLER_KEY", sec.get("CONTROLLER_KEY", "ctrl-key")),
        os.environ.get("ADMIN_KEY", sec.get("ADMIN_KEY", "admin-key")),
    )


def summarize_windows(wins, tau=25.0):
    gw = [w for w in wins if w.get("role") == "gateway"]
    be = [w for w in wins if w.get("role") == "backend"]
    if not gw:
        return None
    n_tot = sum(w.get("n", 0) for w in gw)
    wall_gw = max(0.5, np.mean([w.get("wall_s", 1.0) for w in gw]))
    lats = [l for w in gw for l in w.get("lat_ms", [])]
    if lats:
        s_p95 = float(np.percentile(lats, 95))
        s_mean = float(np.mean(lats))
        s_sla = float(np.mean([1.0 if l <= tau else 0.0 for l in lats]))
    else:
        s_p95, s_mean, s_sla = 2.0, 1.5, 1.0
    ver_n = sum(w.get("ver_n", 0) for w in gw) + sum(w.get("ver_n", 0) for w in be)
    ver_sum = sum(w.get("ver_sum_ms", 0.0) for w in gw) + sum(w.get("ver_sum_ms", 0.0) for w in be)
    s_ver_ms = (ver_sum / ver_n) if ver_n > 0 else 0.1
    cpu_gw = sum((w.get("cpu_s") or 0.0) / max(0.2, w.get("wall_s", 1.0)) for w in gw)
    cpu_be = sum((w.get("cpu_s") or 0.0) / max(0.2, w.get("wall_s", 1.0)) for w in be)
    mem_mb = float(np.mean([(w.get("mem_bytes") or 0) / (1024 * 1024) for w in gw]))
    inflight = float(sum(w.get("inflight_max", 0) for w in gw))
    bad_sig = sum(w.get("rej", {}).get("bad_signature", 0) for w in gw)
    below_fl = sum(w.get("rej", {}).get("below_floor", 0) for w in gw)
    theta = (bad_sig / n_tot) if n_tot > 0 else 0.0
    return {
        "s_rate": n_tot / wall_gw,
        "s_p95": s_p95,
        "s_mean": s_mean,
        "s_ver_ms": s_ver_ms,
        "cpu_gw": cpu_gw,
        "cpu_be": cpu_be,
        "mem_mb": mem_mb,
        "inflight": inflight,
        "theta": theta,
        "s_sla_frac": s_sla,
        "bad_sig": bad_sig,
        "below_floor_rej": below_fl,
    }


async def run_security_checks(ctrl_key, admin_key, tokens, bad_tokens):
    """Directly verify Dolev-Yao / security-floor invariants on the live cluster."""
    out = {}
    async with aiohttp.ClientSession() as sess:
        # 1. Set admin floor = 3, active = ML-DSA-65
        async with sess.post(
            f"{BASE}/qc/floor",
            headers={"X-Admin-Key": admin_key},
            json={"floor": 3, "policy": "ML-DSA-65", "threat_enabled": True, "reset_threat": True, "grace_s": 5.0},
        ) as r:
            pol = await r.json()
        await asyncio.sleep(0.6)

        # 2. Unauthorized policy write (no key -> 403)
        async with sess.post(f"{BASE}/qc/policy", json={"policy": "ML-DSA-87"}) as r:
            out["unauth_policy_post_status"] = r.status

        # 3. Controller key tries to lower floor via /qc/floor -> 403
        async with sess.post(
            f"{BASE}/qc/floor",
            headers={"X-Controller-Key": ctrl_key},
            json={"floor": 1},
        ) as r:
            out["controller_key_on_admin_endpoint_status"] = r.status

        # 4. Controller key tries to switch policy to ML-DSA-44 (Cat 2 < floor 3) -> 409
        async with sess.post(
            f"{BASE}/qc/policy",
            headers={"X-Controller-Key": ctrl_key},
            json={"policy": "ML-DSA-44"},
        ) as r:
            out["below_floor_policy_post_status"] = r.status

        # 5. Data-plane forged signature tests across all admissible policies (Cat >= 3)
        forged_results = {}
        for alg in ["ML-DSA-65", "ML-DSA-87", "SLH-DSA-192s", "SLH-DSA-256s"]:
            async with sess.post(
                f"{BASE}/qc/policy",
                headers={"X-Controller-Key": ctrl_key},
                json={"policy": alg},
            ) as r:
                await r.read()
            await asyncio.sleep(0.4)
            sample_bad = bad_tokens[alg][:10]
            rej = 0
            for tok in sample_bad:
                async with sess.get(f"{BASE}/qg/api/accounts", headers={"Authorization": "Bearer " + tok}) as r:
                    await r.read()
                    if r.status == 401:
                        rej += 1
            forged_results[alg] = {"tested": len(sample_bad), "rejected_401": rej}
        out["forged_token_tests"] = forged_results

        # 6. Data-plane token-level downgrade test: valid tokens of ML-DSA-44 (Cat 2) and SLH-DSA-128s (Cat 1) when floor=3
        downgrade_results = {}
        for alg in ["SLH-DSA-128s", "ML-DSA-44"]:
            sample_dg = tokens[alg][:10]
            rej = 0
            for tok in sample_dg:
                async with sess.get(f"{BASE}/qg/api/accounts", headers={"Authorization": "Bearer " + tok}) as r:
                    await r.read()
                    if r.status == 401:
                        rej += 1
            downgrade_results[alg] = {"tested": len(sample_dg), "rejected_401": rej}
        out["downgrade_token_tests"] = downgrade_results
    return out


async def run_live_episode(method, seed, intent, cm, tokens, bad_tokens, ctrl_key, admin_key,
                           duration=25, burst_gap=None, threat_gap=None, log_dir=None):
    if burst_gap is None:
        burst_gap = 9.0 if duration <= 30 else 15.0
    if threat_gap is None:
        threat_gap = 11.0 if duration <= 30 else 20.0
    costs = cm.costs
    tau = cm.tau
    rate_ref = 3200.0
    enforce_floor = method not in ("static", "fixed")
    admin_fl = C.INTENTS[intent]["floor"] if enforce_floor else 1
    if method == "static":
        init_alg = "ML-DSA-65"
    elif method == "fixed":
        init_alg = "SLH-DSA-256s"
    else:
        init_p = costs.cheapest_allowed(max(admin_fl, 3)) if admin_fl < 3 else costs.cheapest_allowed(admin_fl)
        init_alg = LABELS[init_p]

    kind, model = load_model(method, seed)
    multi = (kind == "torch") and ("single" not in model)
    intent_aware = (method != "mappo_nointent")
    use_hyst = method in ("qumara", "qumara_noshape")
    hyst = C.Hysteresis(costs)
    w_int = C.INTENTS[intent]["w"]
    w_agg = w_int if intent_aware else C.W_EVAL

    lam_arr, rho_arr = make_schedule(10000 + seed, duration + 10, burst_gap=burst_gap, threat_gap=threat_gap)

    def sched_fn(t_sec):
        idx = min(int(t_sec), len(lam_arr) - 1)
        return float(lam_arr[idx]), float(rho_arr[idx])

    async with aiohttp.ClientSession() as sess:
        # Reset control plane state
        async with sess.post(
            f"{BASE}/qc/floor",
            headers={"X-Admin-Key": admin_key},
            json={
                "floor": admin_fl,
                "policy": init_alg,
                "threat_enabled": enforce_floor,
                "reset_threat": True,
                "grace_s": 5.0,
            },
        ) as r:
            await r.read()
        await asyncio.sleep(0.8)
        async with sess.get(f"{BASE}/qc/drain") as r:
            await r.read()

        lg = LoadGen(
            tokens, bad_tokens, sched_fn, duration,
            n_clients=48, refresh_max=1.0, timeout=2.0, max_inflight=3000,
            seed=10000 + seed,
            follow_policy=(method not in ("static", "fixed")),
            fixed_alg=(init_alg if method in ("static", "fixed") else None),
        )
        lg_task = asyncio.create_task(lg.run())
        await asyncio.sleep(0.5)  # match LoadGen's 0.5 s poller warmup

        p_prev = INDEX[init_alg]
        h = 0
        W_prev = 0.0
        stage_logs = []
        server_epochs = []
        sync_lags_ms = []
        pending_switch = None
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        log_fp = open(log_dir / f"ctrl_{method}_{intent}_s{seed}.jsonl", "w") if log_dir else None

        for ep in range(duration):
            await asyncio.sleep(1.0)
            t_loop0 = time.perf_counter()

            # Stage 1: Telemetry collection
            t0 = time.perf_counter()
            async with sess.get(f"{BASE}/qc/drain") as r:
                raw_bytes = await r.read()
            telem_bytes = len(raw_bytes)
            drain_data = json.loads(raw_bytes)
            t_telem_ms = (time.perf_counter() - t0) * 1000.0

            pol_rec = drain_data["policy"]
            wins = drain_data["windows"]

            # Check pod sync lag if a switch happened previously
            if pending_switch is not None:
                sw_ver, sw_time = pending_switch
                pod_times = [
                    (w["policy_applied_at"] - sw_time) * 1000.0
                    for w in wins
                    if w.get("policy_version") == sw_ver and w.get("policy_applied_at", 0) >= sw_time
                ]
                if pod_times:
                    sync_lags_ms.extend(pod_times)
                    pending_switch = None

            # Stage 2: Feature construction & observation vectors
            t0 = time.perf_counter()
            m = summarize_windows(wins, tau=tau)
            if m is None:
                m = {
                    "s_rate": lam_arr[ep], "s_p95": 2.0, "s_mean": 1.5, "s_ver_ms": 0.1,
                    "cpu_gw": 0.2, "cpu_be": 0.2, "mem_mb": 90.0, "inflight": 5.0,
                    "theta": 0.0, "s_sla_frac": 1.0, "bad_sig": 0, "below_floor_rej": 0,
                }
            p_prev = INDEX[pol_rec["active"]]
            x = C.telemetry_features(m, costs, p_prev, rate_ref, tau)
            true_threat = bool(pol_rec.get("threat", False)) or (m["theta"] > C.THREAT_THRESHOLD)
            eff_floor = int(pol_rec["floor"]) if enforce_floor else C.floor_of(intent, true_threat)
            ctrl = {
                "p_prev": p_prev,
                "floor": int(pol_rec["floor"]),
                "intent_idx": C.INTENT_NAMES.index(intent),
                "h": h,
                "W_prev": W_prev,
                "threat_flag": bool(pol_rec.get("threat", False)),
            }
            o, g = C.build_obs(x, ctrl, intent_aware)
            t_feat_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 3: Intent & policy repository lookup
            t0 = time.perf_counter()
            w_cur = C.INTENTS[intent]["w"] if intent_aware else C.W_EVAL
            fl_cur = int(pol_rec["floor"])
            _ = costs.b[p_prev], costs.cat[p_prev]
            t_intent_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 4: Agent execution (actor inference)
            t0 = time.perf_counter()
            if method in ("static", "fixed"):
                a = INDEX[init_alg]
            elif kind == "torch":
                with torch.no_grad():
                    if multi:
                        a = {ag: int(model[ag].net(torch.as_tensor(o[ag], dtype=torch.float32)).argmax()) for ag in C.AGENTS}
                    else:
                        a = int(model["single"].net(torch.as_tensor(g, dtype=torch.float32)).argmax())
            elif kind == "sb3":
                a = int(model.predict(g.astype(np.float32), deterministic=True)[0])
            else:
                a = costs.cheapest_allowed(fl_cur) if m["cpu_gw"] > 0.7 else INDEX["ML-DSA-87"]
            t_infer_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 5: Vote aggregation, security-floor projection, hysteresis
            t0 = time.perf_counter()
            if method in ("static", "fixed"):
                p_new = a
            else:
                prop = C.aggregate(a, w_agg, costs) if multi else int(a)
                p_new = C.floor_filter(prop, fl_cur, costs)
                if use_hyst:
                    p_new = hyst(p_new, p_prev, x, fl_cur)
            t_agg_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 6: Control-service policy write (only on switch)
            t0 = time.perf_counter()
            switched = (p_new != p_prev) and enforce_floor
            if switched:
                async with sess.post(
                    f"{BASE}/qc/policy",
                    headers={"X-Controller-Key": ctrl_key},
                    json={"policy": LABELS[p_new]},
                ) as r:
                    new_pol = await r.json()
                if r.status == 200:
                    pending_switch = (new_pol["version"], new_pol["switch_time"])
            t_write_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 7: Audit logging
            t0 = time.perf_counter()
            rec = {
                "ep": ep, "p_prev": LABELS[p_prev], "p_new": LABELS[p_new],
                "switched": bool(switched), "floor": eff_floor,
                "telem_bytes": telem_bytes,
                "t_telem_ms": t_telem_ms, "t_feat_ms": t_feat_ms,
                "t_intent_ms": t_intent_ms, "t_infer_ms": t_infer_ms,
                "t_agg_ms": t_agg_ms, "t_write_ms": t_write_ms,
            }
            if log_fp:
                log_fp.write(json.dumps(rec) + "\n")
                log_fp.flush()
            t_log_ms = (time.perf_counter() - t0) * 1000.0
            t_total_ms = (time.perf_counter() - t_loop0) * 1000.0
            rec["t_log_ms"] = t_log_ms
            rec["t_total_ms"] = t_total_ms
            stage_logs.append(rec)

            W_prev = 1.0 if p_new != p_prev else 0.0
            h = 0 if p_new != p_prev else (h + 1)
            server_epochs.append({
                "ep": ep, "p": p_new, "p_prev": p_prev, "floor": eff_floor,
                "cpu": m["cpu_gw"] + m["cpu_be"], "cpu_gw": m["cpu_gw"], "cpu_be": m["cpu_be"],
                "mem_mb": m["mem_mb"], "s_ver_ms": m["s_ver_ms"],
                "bad_sig": m["bad_sig"], "below_floor_rej": m["below_floor_rej"],
            })

        lg_res = await lg_task
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        if log_fp:
            log_fp.close()

    ctrl_cpu_ms_per_epoch = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) * 1000.0 / max(1, duration)

    # Align client buckets 2..duration-1 (skip 2s boundary warmup) with server epochs
    ep_metrics = {k: [] for k in ["aqs_eval", "aqs_intent", "is", "p95", "p50", "sla", "tput", "cpu", "bytes", "switch", "floor_ok"]}
    atk_sent, atk_rej, atk_acc = 0, 0, 0
    tot_sent, tot_ok = 0, 0
    all_lats = []

    p_last = INDEX[init_alg]
    for sec in range(2, duration):
        b = lg_res["buckets"].get(sec) or lg_res["buckets"].get(str(sec))
        se = server_epochs[min(sec, len(server_epochs) - 1)]
        p_cur = se["p"]
        fl_true = C.floor_of(intent, rho_arr[sec] > 0.02 or se["floor"] >= 3)
        if not enforce_floor:
            fl_true = max(C.INTENTS[intent]["floor"], 3 if rho_arr[sec] > 0.02 else 1)
        else:
            fl_true = se["floor"]
        if b is None:
            continue
        atk_sent += b["atk_sent"]
        atk_rej += b["atk_rejected"]
        atk_acc += b["atk_accepted"]
        tot_sent += b["sent"]
        tot_ok += b["ok"]
        lats = b["lat_ms"]
        all_lats.extend(lats)
        if lats:
            c_p95 = float(np.percentile(lats, 95))
            c_p50 = float(np.percentile(lats, 50))
            in_sla = sum(1 for l in lats if l <= tau)
            c_sla = in_sla / max(1, b["sent"])
        else:
            c_p95, c_p50, c_sla = tau * 2.0, tau * 2.0, 0.0
        g_cli = C.components(costs, p_cur, p_last, c_p95, c_sla, tau)
        ep_metrics["aqs_eval"].append(C.aqs(g_cli, C.W_EVAL))
        ep_metrics["aqs_intent"].append(C.aqs(g_cli, w_int))
        ep_metrics["is"].append(C.intent_satisfaction(g_cli, w_int))
        ep_metrics["p95"].append(c_p95)
        ep_metrics["p50"].append(c_p50)
        ep_metrics["sla"].append(c_sla)
        ep_metrics["tput"].append(float(b["ok"]))
        ep_metrics["cpu"].append(float(se["cpu"]))
        ep_metrics["bytes"].append(float(b["hdr_bytes"] / max(1, b["sent"])))
        ep_metrics["switch"].append(float(1.0 if p_cur != p_last else 0.0))
        ep_metrics["floor_ok"].append(float(costs.cat[p_cur] >= fl_true))
        p_last = p_cur

    summary = {k: float(np.mean(v)) if v else 0.0 for k, v in ep_metrics.items()}
    summary.update({
        "switches_per_min": summary["switch"] * 60.0,
        "overall_p50_ms": float(np.percentile(all_lats, 50)) if all_lats else 0.0,
        "overall_p95_ms": float(np.percentile(all_lats, 95)) if all_lats else 0.0,
        "overall_p99_ms": float(np.percentile(all_lats, 99)) if all_lats else 0.0,
        "tot_sent": tot_sent,
        "tot_ok": tot_ok,
        "atk_sent": atk_sent,
        "atk_rejected": atk_rej,
        "atk_accepted": atk_acc,
        "ctrl_cpu_ms_per_epoch": ctrl_cpu_ms_per_epoch,
        "sync_lags_ms": sync_lags_ms,
        "stage_logs": stage_logs,
    })
    return summary


async def main_async():
    out_path = Path(sys.argv[1])
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["qumara", "mappo_nointent", "ppo", "rule", "static", "fixed"]
    seeds = [int(s) for s in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["1", "2", "3", "4", "5"])]
    duration = int(sys.argv[4]) if len(sys.argv) > 4 else 40

    ctrl_key, admin_key = read_secrets()
    tokens, bad_tokens = load_tokens(str(EXP / "keys"))
    cm = CalibModel()
    log_dir = EXP / "data" / "live" / "ctrl_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("Running live security & downgrade resistance checks...", flush=True)
    sec_checks = await run_security_checks(ctrl_key, admin_key, tokens, bad_tokens)
    print("Security checks:", json.dumps(sec_checks), flush=True)

    results = {"security_checks": sec_checks, "duration_s": duration, "runs": {}}
    total_runs = len(methods) * len(C.INTENT_NAMES) * len(seeds)
    idx = 0
    for it in C.INTENT_NAMES:
        for s in seeds:
            for m in methods:
                idx += 1
                t0 = time.time()
                res = await run_live_episode(
                    m, s, it, cm, tokens, bad_tokens, ctrl_key, admin_key,
                    duration=duration, log_dir=log_dir,
                )
                results["runs"].setdefault(m, {}).setdefault(it, {})[str(s)] = res
                print(
                    f"[{idx:2d}/{total_runs}] {m:15s} {it:10s} s{s} ({time.time()-t0:.1f}s) "
                    f"AQS={res['aqs_eval']:.3f} p95={res['overall_p95_ms']:.2f}ms "
                    f"tput={res['tput']:.1f}/s floor_ok={res['floor_ok']:.2f} atk_acc={res['atk_accepted']}/{res['atk_sent']}",
                    flush=True,
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    asyncio.run(main_async())
