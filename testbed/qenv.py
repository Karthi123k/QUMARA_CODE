"""Trace-driven emulator of the QuMARA testbed (Dec-POMDP used for training).

Each step is one 1-second decision epoch. Given the enforced policy p_t and the
offered load lambda_t (including attack traffic), all measurable quantities are
obtained by resampling real per-second records measured on the k3d testbed for
that policy at the two neighbouring calibration rates and interpolating linearly.
No analytical latency model is used.
"""
import json
import os
import numpy as np

from qpolicies import LABELS, N_POLICIES
import qcore as C
from qworkload import make_schedule

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..")


class CalibModel:
    def __init__(self, path=None):
        d = np.load(path or os.environ.get("CALIB_TABLE", f"{EXP}/data/calibration/calib_table.npz"))
        self.arr, self.cnt, self.rates = d["arr"], d["cnt"], d["rates"].astype(float)
        self.fields = [str(f) for f in d["fields"]]
        self.tau = float(d["tau"])
        self.fi = {f: i for i, f in enumerate(self.fields)}
        tb = json.load(open(f"{EXP}/keys/sign_bench.json"))
        self.costs = C.PolicyCosts({l: tb[l]["token_bytes"] + 7 for l in LABELS})

    def sample(self, p, lam, rng):
        r = self.rates
        lam = float(np.clip(lam, r[0], r[-1]))
        j = int(np.clip(np.searchsorted(r, lam) - 1, 0, len(r) - 2))
        f = (lam - r[j]) / (r[j + 1] - r[j])
        a = self.arr[p, j, rng.integers(self.cnt[p, j])]
        b = self.arr[p, j + 1, rng.integers(self.cnt[p, j + 1])]
        v = (1.0 - f) * a + f * b
        return {k: float(v[i]) for k, i in self.fi.items()}


class QEnv:
    def __init__(self, calib, mode="multi", intent_aware=True, shaping=True,
                 hysteresis=False, agg="intent", T=90, intent=None, seed=0):
        self.cm, self.costs, self.tau = calib, calib.costs, calib.tau
        self.mode, self.intent_aware, self.shaping = mode, intent_aware, shaping
        self.use_hyst, self.agg, self.T, self.fixed_intent = hysteresis, agg, T, intent
        self.rng = np.random.default_rng(seed)
        self.hyst = C.Hysteresis(self.costs)
        self.rate_ref = 3200.0

    def _measure(self, p, lam, rho):
        m = self.cm.sample(p, lam * (1 + rho), self.rng)
        # Half of attack traffic carries forged signatures (the other half are downgrade attempts)
        m["theta"] = float(np.clip((0.5 * rho) / (1 + rho) + self.rng.normal(0, 0.002), 0, 1))
        return m

    def reset(self, intent=None, sched_seed=None):
        self.intent = intent or self.fixed_intent or C.INTENT_NAMES[self.rng.integers(3)]
        self.w_int = C.INTENTS[self.intent]["w"]
        self.w_train = self.w_int if self.intent_aware else C.W_EVAL
        self.w_agg = self.w_int if (self.agg == "intent" and self.intent_aware) else C.W_EVAL
        s = int(self.rng.integers(1 << 30)) if sched_seed is None else sched_seed
        self.lam, self.rho = make_schedule(s, self.T + 1)
        self.t = 0
        self.threat_flag = False
        fl = C.floor_of(self.intent, False)
        self.p_prev = self.costs.cheapest_allowed(max(fl, 3)) if fl < 3 else self.costs.cheapest_allowed(fl)
        self.h, self.W_prev = 0, 0.0
        self.hyst.reset()
        self.m = self._measure(self.p_prev, self.lam[0], self.rho[0])
        self.threat_hold = 0
        self._update_threat()
        return self._obs()

    def _update_threat(self):
        if self.m["theta"] > C.THREAT_THRESHOLD:
            self.threat_hold = C.THREAT_HOLD_S
        else:
            self.threat_hold = max(0, self.threat_hold - 1)
        self.threat_flag = self.threat_hold > 0

    def ctrl(self):
        return {
            "p_prev": self.p_prev,
            "floor": C.floor_of(self.intent, self.threat_flag),
            "intent_idx": C.INTENT_NAMES.index(self.intent),
            "h": self.h,
            "W_prev": self.W_prev,
            "threat_flag": self.threat_flag,
        }

    def _obs(self):
        self.x = C.telemetry_features(self.m, self.costs, self.p_prev, self.rate_ref, self.tau)
        o, g = C.build_obs(self.x, self.ctrl(), self.intent_aware)
        w = self.w_train if self.intent_aware else C.W_EVAL
        self.state = np.concatenate([g, w, [self.lam[self.t] / self.rate_ref, self.rho[self.t] * 10]])
        return o, g

    def step(self, action):
        floor = C.floor_of(self.intent, self.threat_flag)
        if self.mode == "multi":
            prop = C.aggregate(action, self.w_agg, self.costs)
        else:
            prop = int(action)
        p = C.floor_filter(prop, floor, self.costs)
        if self.use_hyst:
            p = self.hyst(p, self.p_prev, self.x, floor)
        self.t += 1
        lam, rho = self.lam[self.t], self.rho[self.t]
        m = self._measure(p, lam, rho)
        g_srv = C.components(self.costs, p, self.p_prev, m["s_p95"], m["s_sla_frac"], self.tau)
        g_cli = C.components(self.costs, p, self.p_prev, m["c_p95"], m["c_sla_frac"], self.tau)
        h_next = (self.h + 1) if p == self.p_prev else 0
        r = C.shaped_reward(g_srv, self.w_train, m["s_p95"], self.tau, h_next, self.shaping)
        info = {
            "p": p, "prop": prop, "floor": floor, "lam": lam, "rho": rho,
            "aqs_eval": C.aqs(g_cli, C.W_EVAL),
            "aqs_intent": C.aqs(g_cli, self.w_int),
            "is": C.intent_satisfaction(g_cli, self.w_int),
            "p95": m["c_p95"], "p50": m["c_p50"],
            "sla": m["c_sla_frac"], "tput": m["c_ok_frac"] * lam,
            "cpu": m["cpu_gw"] + m["cpu_be"],
            "pol": p, "bytes": self.costs.b[p], "switch": g_cli[4],
            "floor_ok": float(self.costs.cat[p] >= floor),
            "gS": g_cli[0], "gP": g_cli[1], "gN": g_cli[2], "gA": g_cli[3], "gW": g_cli[4],
        }
        self.W_prev, self.h, self.p_prev, self.m = g_cli[4], h_next, p, m
        self._update_threat()
        done = self.t >= self.T
        o, gobs = self._obs()
        return o, gobs, r, done, info
