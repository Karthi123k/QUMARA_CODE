"""Shared QuMARA decision logic (Revision 3.1). Used identically by the trace-driven
emulator (training) and by the live controller on the Kubernetes testbed.

Notation (matches the revised manuscript):
  p_{t-1}   policy enforced during epoch t-1 (part of the observation)
  a_{i,t}   action (policy proposal) of agent i at epoch t
  p~_t      aggregated proposal  = argmax_p sum_i omega_i * 1[a_{i,t} = p]
  p_t       enforced policy      = H( Pi_floor(p~_t) )  (floor filter, then hysteresis)
"""
import math
import numpy as np

from qpolicies import LABELS, CATEGORY, N_POLICIES

AGENTS = ["sec", "perf", "res", "int", "orch"]

# Map agent -> component index in w = [w_sec, w_perf, w_net, w_avail, w_switch]
AGENT_COMPONENT = {"sec": 0, "perf": 1, "int": 2, "res": 3, "orch": 4}
W_EVAL = np.array([0.30, 0.25, 0.25, 0.10, 0.10])

INTENTS = {
    "normal":    {"w": np.array([0.15, 0.35, 0.25, 0.15, 0.10]), "floor": 1},
    "sensitive": {"w": np.array([0.35, 0.25, 0.15, 0.15, 0.10]), "floor": 3},
    "high_risk": {"w": np.array([0.50, 0.15, 0.10, 0.15, 0.10]), "floor": 5},
}
INTENT_NAMES = list(INTENTS)
THREAT_THRESHOLD = 0.01
THREAT_HOLD_S = 5
THREAT_FLOOR = 3
MTU_PAYLOAD = 1460


def floor_of(intent: str, threat_flag: bool) -> int:
    """Security floor S_min(t) = max(S_admin(intent), S_threat(theta_t)).
    It depends only on the administrator intent and on the observed forgery rate,
    never on load or latency telemetry."""
    return max(INTENTS[intent]["floor"], THREAT_FLOOR if threat_flag else 1)


class PolicyCosts:
    """Static per-policy properties measured on the testbed (token bytes)."""

    def __init__(self, token_bytes):
        self.b = np.array([token_bytes[l] for l in LABELS], dtype=float)
        self.bmin, self.bmax = float(self.b.min()), float(self.b.max())
        self.cat = np.array([CATEGORY[l] for l in LABELS], dtype=float)
        self._nfrag = [math.ceil(float(x) / MTU_PAYLOAD) for x in self.b]
        self._nfrag_max = self._nfrag[int(np.argmax(self.b))]
        self._net = [1.0 - (float(x) - self.bmin) / (self.bmax - self.bmin) for x in self.b]

    def n_frag(self, p):
        return self._nfrag[p]

    def net_score(self, p):
        return self._net[p]

    def cheapest_allowed(self, floor):
        allowed = [p for p in range(N_POLICIES) if self.cat[p] >= floor]
        return min(allowed, key=lambda p: self.b[p])


def components(costs, p, p_prev, p95_ms, sla_frac, tau):
    """g = [S, P, N, A, W]  (all in [0,1])."""
    S = costs.cat[p] / 5.0
    P = max(0.0, 1.0 - p95_ms / tau)
    N = costs.net_score(p)
    A = float(np.clip(sla_frac, 0.0, 1.0))
    W = 1.0 if p != p_prev else 0.0
    return np.array([S, P, N, A, W])


def aqs(g, w):
    """AQS = clip(w_S S + w_P P + w_N N + w_A A - w_W W, -1, 1)."""
    val = w[0] * g[0] + w[1] * g[1] + w[2] * g[2] + w[3] * g[3] - w[4] * g[4]
    return float(-1.0 if val < -1.0 else (1.0 if val > 1.0 else val))


def intent_satisfaction(g, w):
    """IS = 1 - sum_k w_k max(0, 1 - g~_k), with g~ = [S, P, N, A, 1 - W]."""
    gt = np.array([g[0], g[1], g[2], g[3], 1.0 - g[4]])
    return float(1.0 - np.sum(w * np.maximum(0.0, 1.0 - gt)))


def shaped_reward(g, w, p95_ms, tau, h, shaping=True):
    """Training reward (Algorithm 1): intent-weighted AQS plus shaping terms."""
    r = aqs(g, w)
    if shaping:
        if p95_ms < 0.5 * tau:
            r += 0.1
        elif h > 10:
            r += 0.05
        if p95_ms > tau:
            r = -1.0
    return float(-1.0 if r < -1.0 else (1.0 if r > 1.0 else r))


def telemetry_features(m, costs, p_prev, rate_ref, tau):
    """Normalized telemetry vector x_t built from server-side measurements of epoch t-1."""
    hdr = float(costs.b[p_prev])
    return {
        "lam":    min(m["s_rate"] / rate_ref, 1.5),
        "lp95":   min(m["s_p95"] / tau, 4.0),
        "lmean":  min(m["s_mean"] / tau, 4.0),
        "ver":    min(m["s_ver_ms"] / 2.0, 3.0),
        "cpu_gw": min(m["cpu_gw"], 1.5),
        "cpu_be": min(m["cpu_be"], 1.5),
        "mem":    m["mem_mb"] / 200.0,
        "infl":   min(m["inflight"] / 200.0, 1.0),
        "theta":  min(m["theta"] * 10.0, 1.0),
        "hdr":    hdr / costs.bmax,
        "nfrag":  costs._nfrag[p_prev] / costs._nfrag_max,
        "bw":     min((m["s_rate"] * hdr) / (rate_ref * costs.bmax), 1.5),
    }


def build_obs(x, ctrl, intent_aware=True):
    """Local observations o_t^i for the five agents and the global vector o_t.
    ctrl: dict with p_prev, floor, intent_idx, h, W_prev, threat_flag."""
    p_prev = ctrl["p_prev"]
    oh0 = 1.0 if p_prev == 0 else 0.0
    oh1 = 1.0 if p_prev == 1 else 0.0
    oh2 = 1.0 if p_prev == 2 else 0.0
    oh3 = 1.0 if p_prev == 3 else 0.0
    oh4 = 1.0 if p_prev == 4 else 0.0
    oh5 = 1.0 if p_prev == 5 else 0.0

    if intent_aware:
        idx = ctrl["intent_idx"]
        it0 = 1.0 if idx == 0 else 0.0
        it1 = 1.0 if idx == 1 else 0.0
        it2 = 1.0 if idx == 2 else 0.0
    else:
        it0 = it1 = it2 = 0.0

    cat_prev = CATEGORY[LABELS[p_prev]] / 5.0
    fl = ctrl["floor"] / 5.0
    tf = float(ctrl["threat_flag"])
    h = min(ctrl["h"], 30) / 30.0
    Wp = float(ctrl["W_prev"])

    th = x["theta"]
    lp95 = x["lp95"]
    lmean = x["lmean"]
    ver = x["ver"]
    lam = x["lam"]
    cgw = x["cpu_gw"]
    cbe = x["cpu_be"]
    mem = x["mem"]
    infl = x["infl"]
    hdr = x["hdr"]
    nfrag = x["nfrag"]
    bw = x["bw"]

    o = {
        "sec":  np.array([th, tf, cat_prev, fl, it0, it1, it2], dtype=np.float64),
        "perf": np.array([lp95, lmean, ver, lam, oh0, oh1, oh2, oh3, oh4, oh5], dtype=np.float64),
        "res":  np.array([cgw, cbe, mem, infl, lam, oh0, oh1, oh2, oh3, oh4, oh5], dtype=np.float64),
        "int":  np.array([hdr, nfrag, bw, it0, it1, it2, oh0, oh1, oh2, oh3, oh4, oh5], dtype=np.float64),
        "orch": np.array([h, Wp, lam, cgw, lp95, th, fl, it0, it1, it2, oh0, oh1, oh2, oh3, oh4, oh5], dtype=np.float64),
    }
    glob = np.array([
        th, tf, cat_prev, fl, it0, it1, it2,
        lp95, lmean, ver, lam, cgw, cbe, mem, infl, hdr, nfrag, bw, h, Wp,
        oh0, oh1, oh2, oh3, oh4, oh5,
    ], dtype=np.float64)
    return o, glob


OBS_DIMS = {"sec": 7, "perf": 10, "res": 11, "int": 12, "orch": 16}
GLOBAL_DIM = 26


def aggregate(actions, w, costs):
    """Weighted plurality vote over agent proposals; ties broken by smaller token size.
    actions: dict agent -> policy index; w: weight vector [S,P,N,A,W]."""
    score = np.zeros(N_POLICIES)
    for ag, a in actions.items():
        score[a] += w[AGENT_COMPONENT[ag]]
    best = np.flatnonzero(np.isclose(score, score.max()))
    return int(min(best, key=lambda p: costs.b[p]))


def floor_filter(p, floor, costs):
    """Pi_floor: replace a proposal below the security floor by the cheapest allowed policy."""
    if costs.cat[p] >= floor:
        return p
    return costs.cheapest_allowed(floor)


class Hysteresis:
    """Algorithm 3 (confidence-based switching control)."""

    def __init__(self, costs, K=10, kappa=2.0):
        self.costs, self.K, self.kappa = costs, K, kappa
        self.win = []
        self.c = 0.9

    def reset(self):
        self.win = []
        self.c = 0.9

    def __call__(self, p_new, p_prev, x, floor):
        v = np.array([x["lp95"], x["cpu_gw"], x["lam"], x["theta"]])
        if len(self.win) >= 2:
            W = np.array(self.win)
            mu, sd = W.mean(0), W.std(0)
            delta = float(min(1.0, np.max(np.abs(v - mu) / (self.kappa * sd + 0.05))))
        else:
            delta = 1.0
        self.win.append(v)
        self.win = self.win[-self.K:]
        if p_new == p_prev:
            self.c = min(self.c + 0.05, 0.9)
            return p_new
        if self.costs.cat[p_prev] < floor:
            self.c = 0.5
            return p_new
        dcost = 1.0 - abs(self.costs.b[p_new] - self.costs.b[p_prev]) / (self.costs.bmax - self.costs.bmin)
        sig = 0.7 * delta + 0.3 * dcost
        if sig > 0.8:
            self.c = 0.5
            return p_new
        if sig > 0.5 and self.c < 0.9:
            self.c *= 0.7
            return p_new
        self.c = min(self.c + 0.05, 0.9)
        return p_prev
