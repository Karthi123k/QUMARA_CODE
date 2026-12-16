#!/usr/bin/env python3
"""Parallel training orchestrator for all 70 runs (7 learning methods x 10 seeds x 1,000,000 steps).
Skips any (method, seed) whose checkpoint (.pt or .zip) and metadata (.json) already exist.
"""
import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
TESTBED = EXP / "testbed"
TR = EXP / "data" / "training"
LOGS = TR / "logs"

TORCH_METHODS = ["qumara", "qumara_noshape", "mappo_nointent", "ippo", "ppo"]
SB3_METHODS = ["a2c", "dqn"]
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3,4,5,6,7,8,9,10").split(",")]
TOTAL_STEPS = int(os.environ.get("TOTAL_STEPS", "1000000"))
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "12"))
FORCE_RETRAIN = os.environ.get("FORCE_RETRAIN", "0") == "1" or "--force" in sys.argv


def is_done(method: str, seed: int) -> bool:
    if FORCE_RETRAIN:
        return False
    ext = ".pt" if method in TORCH_METHODS else ".zip"
    ck = TR / f"{method}_s{seed}{ext}"
    js = TR / f"{method}_s{seed}.json"
    return ck.exists() and ck.stat().st_size > 1000 and js.exists() and js.stat().st_size > 20


def run_one(job):
    method, seed = job
    script = "qtrain.py" if method in TORCH_METHODS else "qtrain_sb3.py"
    log_path = LOGS / f"{method}_s{seed}.log"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.time()
    with open(log_path, "w") as lf:
        p = subprocess.run(
            [sys.executable, str(TESTBED / script), method, str(seed), str(TOTAL_STEPS)],
            cwd=str(TESTBED),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    dt = time.time() - t0
    return method, seed, p.returncode, dt


def main():
    TR.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    jobs = []
    # Prioritize seeds 1..5 first across all methods (so live evaluation can start immediately if needed), then 6..10
    for s in SEEDS:
        for m in TORCH_METHODS + SB3_METHODS:
            if not is_done(m, s):
                jobs.append((m, s))
    print(f"Total jobs remaining: {len(jobs)} / 70 (workers={MAX_WORKERS}, steps={TOTAL_STEPS})", flush=True)
    if not jobs:
        return
    t0 = time.time()
    done_cnt = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for f in concurrent.futures.as_completed(futs):
            m, s, rc, dt = f.result()
            done_cnt += 1
            elapsed = time.time() - t0
            print(f"[{done_cnt:2d}/{len(jobs)}] rc={rc} {m:16s} s{s:<2d} {dt:5.0f}s (elapsed {elapsed:5.0f}s)", flush=True)
            if rc != 0:
                print(f"ERROR in {m} s{s}! Check {LOGS / f'{m}_s{s}.log'}", flush=True)


if __name__ == "__main__":
    main()
