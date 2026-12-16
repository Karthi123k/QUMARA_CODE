"""Workload and threat schedules shared by the emulator and the live evaluation.

lambda_t = base Poisson rate + superimposed heavy-tailed bursts.
  base       ~ U(400, 1200) req/s, slowly varying (+-10 % random walk)
  bursts     start as a Poisson process (mean gap 30 s); duration = 8 + Pareto(alpha=1.5, x_m=4) s,
             capped at 30 s; burst level ~ U(2000, 3200) req/s (near or above capacity of heavy policies)
rho_t = fraction of attack requests (forged signatures and downgrade attempts).
  threat episodes start as a Poisson process (mean gap 45 s), last U(8, 20) s, rho ~ U(0.03, 0.10)
"""
import numpy as np

RATE_MIN, RATE_MAX = 200.0, 3200.0


def make_schedule(seed: int, T: int, burst_gap=30.0, threat_gap=45.0):
    rng = np.random.default_rng(seed)
    lam = np.zeros(T)
    rho = np.zeros(T)
    base = rng.uniform(400, 1200)
    t = 0
    burst_left, burst_level = 0, 0.0
    threat_left, threat_level = 0, 0.0
    for t in range(T):
        base = float(np.clip(base * (1 + rng.normal(0, 0.03)), 400, 1200))
        if burst_left == 0 and rng.random() < 1.0 / burst_gap:
            burst_left = int(min(30, 8 + 4 * (rng.pareto(1.5) + 1)))
            burst_level = rng.uniform(2000, 3200)
        if threat_left == 0 and rng.random() < 1.0 / threat_gap:
            threat_left = int(rng.uniform(8, 20))
            threat_level = rng.uniform(0.03, 0.10)
        lam[t] = burst_level if burst_left > 0 else base
        rho[t] = threat_level if threat_left > 0 else 0.0
        burst_left = max(0, burst_left - 1)
        threat_left = max(0, threat_left - 1)
    return np.clip(lam, RATE_MIN, RATE_MAX), rho
