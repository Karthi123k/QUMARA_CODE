#!/usr/bin/env python3
"""Worst-case policy-switching stress test on the live k3d Kubernetes deployment.
Alternates every 10 s between ML-DSA-44 (3.5 KB) and SLH-DSA-256s (40.0 KB) at 1,200 req/s
for 60 s, comparing grace_s = 0.0 s (immediate rejection of previous policy) vs grace_s = 5.0 s.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path
import aiohttp
import numpy as np

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "testbed"))
from loadgen import LoadGen, load_tokens, BASE


def read_secrets():
    sec = {}
    for line in (EXP / "keys" / "control_secrets.env").read_text().splitlines():
        if "=" in line:
            k, v = line.strip().split("=", 1)
            sec[k] = v
    return sec["CONTROLLER_KEY"], sec["ADMIN_KEY"]


async def run_one_grace(grace_s: float, rate=1200.0, period=10.0, dur=60):
    ctrl_key, admin_key = read_secrets()
    tokens, bad = load_tokens(str(EXP / "keys"))
    switches = []
    telem_sizes = []

    async with aiohttp.ClientSession() as sess:
        async with sess.post(
            f"{BASE}/qc/floor",
            headers={"X-Admin-Key": admin_key},
            json={"floor": 1, "policy": "ML-DSA-44", "threat_enabled": False, "reset_threat": True, "grace_s": grace_s},
        ) as r:
            await r.read()
        await asyncio.sleep(1.0)
        async with sess.get(f"{BASE}/qc/drain") as r:
            await r.read()

        lg = LoadGen(tokens, bad, lambda t: (rate, 0.0), dur, follow_policy=True, seed=777)
        lg_task = asyncio.create_task(lg.run())
        await asyncio.sleep(0.5)

        cur = "ML-DSA-44"
        for sec in range(1, dur + 1):
            await asyncio.sleep(1.0)
            async with sess.get(f"{BASE}/qc/drain") as r:
                raw = await r.read()
            telem_sizes.append(len(raw))
            if sec % int(period) == 0 and sec <= dur:
                cur = "SLH-DSA-256s" if cur == "ML-DSA-44" else "ML-DSA-44"
                t0 = time.perf_counter()
                async with sess.post(
                    f"{BASE}/qc/policy",
                    headers={"X-Controller-Key": ctrl_key},
                    json={"policy": cur},
                ) as r:
                    pol = await r.json()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                switches.append({"t_abs": time.time(), "policy": cur, "version": pol["version"], "post_ms": dt_ms})

        res = await lg_task

    tot_sent = sum(b["sent"] for b in res["buckets"].values())
    tot_ok = sum(b["ok"] for b in res["buckets"].values())
    tot_fail = sum(b["fail"] for b in res["buckets"].values())
    status = {}
    lats = []
    for b in res["buckets"].values():
        lats.extend(b["lat_ms"])
        for k, v in b["status"].items():
            status[str(k)] = status.get(str(k), 0) + v

    return {
        "grace_s": grace_s,
        "rate": rate,
        "period": period,
        "sent": tot_sent,
        "ok": tot_ok,
        "fail": tot_fail,
        "status": status,
        "p50": float(np.percentile(lats, 50)) if lats else 0.0,
        "p95": float(np.percentile(lats, 95)) if lats else 0.0,
        "p99": float(np.percentile(lats, 99)) if lats else 0.0,
        "n_switches": len(switches),
        "post_ms_median": float(np.median([s["post_ms"] for s in switches])) if switches else 0.0,
        "telemetry_window_bytes_median": float(np.median(telem_sizes)) if telem_sizes else 0.0,
        "switches": switches,
        "t0": res["t0"],
    }


async def main():
    g5 = await run_one_grace(5.0)
    g0 = await run_one_grace(0.0)
    out = {"grace0": g0, "grace5": g5}
    default_name = "switch_stress.json" if "--overwrite" in sys.argv else "switch_stress_rerun.json"
    custom = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_path = Path(custom[0]) if custom else (EXP / "results" / default_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print("Done switch stress test:", json.dumps({k: {sk: g[sk] for sk in ["sent", "ok", "fail", "status", "p95"]} for k, g in out.items()}))


if __name__ == "__main__":
    asyncio.run(main())
