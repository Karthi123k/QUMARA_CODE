#!/usr/bin/env python3
"""Pin each of the 6 policies across 9 offered rates (200..3200 req/s) x 2 repetitions
for 20 s on the live k3d Kubernetes deployment, aligning client 1-s buckets with
server cgroup & verification telemetry to build calib_main.json and calib_table.npz.
"""
import asyncio
import gzip
import json
import os
import sys
import time
from pathlib import Path
import aiohttp
import numpy as np

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "testbed"))
from qpolicies import LABELS
from loadgen import LoadGen, load_tokens, BASE

RATES = [200.0, 400.0, 800.0, 1200.0, 1600.0, 2000.0, 2400.0, 2800.0, 3200.0]
FIELDS = [
    "c_ok_frac", "c_p50", "c_p95", "c_mean", "c_sla_frac", "c_tput",
    "s_p95", "s_mean", "s_ver_ms", "cpu_gw", "cpu_be", "mem_mb",
    "inflight", "s_rate", "hdr_bytes", "s_sla_frac",
]
TAU = 25.0


def read_admin_key():
    for line in (EXP / "keys" / "control_secrets.env").read_text().splitlines():
        if line.startswith("ADMIN_KEY="):
            return line.split("=", 1)[1].strip()
    return os.environ.get("ADMIN_KEY", "admin-key")


async def run_grid(reps=2, dur=20):
    admin_key = read_admin_key()
    tokens, bad = load_tokens(str(EXP / "keys"))
    runs = []
    async with aiohttp.ClientSession() as sess:
        for rep in range(reps):
            for alg in LABELS:
                for rate in RATES:
                    async with sess.post(
                        f"{BASE}/qc/floor",
                        headers={"X-Admin-Key": admin_key},
                        json={"floor": 1, "policy": alg, "threat_enabled": False, "reset_threat": True},
                    ) as r:
                        await r.read()
                    await asyncio.sleep(1.0)
                    async with sess.get(f"{BASE}/qc/drain") as r:
                        await r.read()

                    lg = LoadGen(tokens, bad, lambda t, rv=rate: (rv, 0.0), dur, follow_policy=False, fixed_alg=alg, seed=rep * 1000 + int(rate))
                    client_res = await lg.run()
                    await asyncio.sleep(0.5)
                    async with sess.get(f"{BASE}/qc/drain") as r:
                        srv = await r.json()
                    runs.append({"rep": rep, "policy": alg, "rate": rate, "client": client_res, "server": srv["windows"]})
                    tot = sum(b["sent"] for b in client_res["buckets"].values())
                    ok = sum(b["ok"] for b in client_res["buckets"].values())
                    lats = sorted(l for b in client_res["buckets"].values() for l in b["lat_ms"])
                    p50 = lats[len(lats) // 2] if lats else 999.0
                    p95 = lats[int(0.95 * len(lats))] if lats else 999.0
                    print(f"rep={rep} {alg:13s} rate={int(rate):5d} sent={tot} ok={ok} ok/s={ok/dur:7.1f} p50={p50:6.2f} p95={p95:7.2f}", flush=True)
    out_dir = EXP / "data" / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "calib_main.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(runs, gz)
    return runs


def build_table(calib_json_path, out_npz_path):
    p = Path(calib_json_path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as gz:
            runs = json.load(gz)
    else:
        runs = json.loads(p.read_text())
    max_rec = 40
    arr = np.zeros((len(LABELS), len(RATES), max_rec, len(FIELDS)), dtype=np.float64)
    cnt = np.zeros((len(LABELS), len(RATES)), dtype=np.int64)

    for run in runs:
        pi = LABELS.index(run["policy"])
        ri = RATES.index(float(run["rate"]))
        t0 = run["client"]["t0"]
        dur = int(run["client"]["duration"])
        wins = run["server"]
        for sec in range(3, dur):  # discard first 3 s warmup
            b = run["client"]["buckets"].get(str(sec)) or run["client"]["buckets"].get(sec)
            if not b or b["sent"] == 0:
                continue
            ts = t0 + sec
            gw = [w for w in wins if w["role"] == "gateway" and abs(0.5 * (w["t_start"] + w["t_end"]) - (ts + 0.5)) < 1.0]
            be = [w for w in wins if w["role"] == "backend" and abs(0.5 * (w["t_start"] + w["t_end"]) - (ts + 0.5)) < 1.0]
            if not gw:
                continue
            idx = cnt[pi, ri]
            if idx >= max_rec:
                continue
            lats = b["lat_ms"]
            c_ok_frac = b["ok"] / b["sent"]
            c_p50 = float(np.percentile(lats, 50)) if lats else TAU * 40.0
            c_p95 = float(np.percentile(lats, 95)) if lats else TAU * 40.0
            c_mean = float(np.mean(lats)) if lats else TAU * 40.0
            c_sla_frac = sum(1 for l in lats if l <= TAU) / b["sent"]
            c_tput = float(b["ok"])

            slats = [l for w in gw for l in w.get("lat_ms", [])]
            s_p95 = float(np.percentile(slats, 95)) if slats else c_p95
            s_mean = float(np.mean(slats)) if slats else c_mean
            s_sla_frac = float(np.mean([1.0 if l <= TAU else 0.0 for l in slats])) if slats else c_sla_frac
            ver_n = sum(w.get("ver_n", 0) for w in gw + be)
            ver_sum = sum(w.get("ver_sum_ms", 0.0) for w in gw + be)
            s_ver_ms = (ver_sum / ver_n) if ver_n > 0 else 0.1
            cpu_gw = sum((w.get("cpu_s") or 0.0) / max(0.2, w.get("wall_s", 1.0)) for w in gw)
            cpu_be = sum((w.get("cpu_s") or 0.0) / max(0.2, w.get("wall_s", 1.0)) for w in be)
            mem_mb = float(np.mean([(w.get("mem_bytes") or 0) / (1024 * 1024) for w in gw]))
            inflight = float(sum(w.get("inflight_max", 0) for w in gw))
            s_rate = sum(w.get("n", 0) for w in gw) / max(0.5, np.mean([w.get("wall_s", 1.0) for w in gw]))
            hdr_bytes = float(b["hdr_bytes"] / b["sent"])

            arr[pi, ri, idx] = [
                c_ok_frac, c_p50, c_p95, c_mean, c_sla_frac, c_tput,
                s_p95, s_mean, s_ver_ms, cpu_gw, cpu_be, mem_mb,
                inflight, s_rate, hdr_bytes, s_sla_frac,
            ]
            cnt[pi, ri] += 1

    np.savez(
        out_npz_path,
        arr=arr[:, :, :cnt.max()],
        cnt=cnt,
        rates=np.array(RATES),
        fields=np.array(FIELDS),
        labels=np.array(LABELS),
        tau=np.array(TAU),
    )
    print(f"Saved {out_npz_path} with {int(cnt.sum())} aligned 1-s records.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--build-only":
        gz_path = EXP / "data/calibration/calib_main.json.gz"
        raw_path = EXP / "data/calibration/calib_main.json"
        src_path = gz_path if gz_path.exists() else raw_path
        out_name = "calib_table.npz" if "--overwrite" in sys.argv else "calib_table_rebuilt.npz"
        build_table(src_path, EXP / "data/calibration" / out_name)
    else:
        asyncio.run(run_grid())
        build_table(EXP / "data/calibration/calib_main.json.gz", EXP / "data/calibration/calib_table.npz")
