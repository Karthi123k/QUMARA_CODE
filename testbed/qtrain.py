"""Training of QuMARA and learning baselines on the trace-driven emulator.

Methods (identical emulator, observation information, reward and step budget):
  qumara          MAPPO: 5 specialised actors (local obs), centralised critic (global state),
                  intent features, intent-weighted vote, intent-weighted shaped reward
  qumara_noshape  as qumara, reward without shaping terms (raw intent-weighted AQS)
  mappo_nointent  MAPPO without the Intent Engine: no intent features, fixed weights in
                  reward and vote (the intent still sets the security floor)
  ippo            5 actors, each with its own critic on its local observation
  ppo             single agent, actor and critic on the global observation
  a2c, dqn        single agent (Stable-Baselines3), global observation
The security floor filter is applied to every method. Hysteresis is not used in
training for any method; it is applied to QuMARA only at deployment (and ablated).
Usage: python qtrain.py <method> <seed> <total_steps>
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

torch.distributions.Distribution.set_default_validate_args(False)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcore as C
from qenv import QEnv, CalibModel
from qpolicies import N_POLICIES

torch.set_num_threads(1)
OUT = os.path.join(HERE, "..", "data", "training")
HP = dict(
    lr=3e-4, gamma=0.99, lam=0.95, clip=0.20, ent=0.01, vf=0.50, max_grad=0.50,
    n_envs=8, n_steps=256, epochs=10, minibatch=512,
)
METHODS = {
    "qumara":         dict(mode="multi",  critic="central", intent_aware=True,  shaping=True),
    "qumara_noshape": dict(mode="multi",  critic="central", intent_aware=True,  shaping=False),
    "mappo_nointent": dict(mode="multi",  critic="central", intent_aware=False, shaping=True),
    "ippo":           dict(mode="multi",  critic="local",   intent_aware=True,  shaping=True),
    "ppo":            dict(mode="single", critic="central", intent_aware=True,  shaping=True),
}
STATE_DIM = C.GLOBAL_DIM + 5 + 2


def mlp(i, sizes, out):
    layers = []
    for s in sizes:
        layers += [nn.Linear(i, s), nn.ReLU(), nn.LayerNorm(s)]
        i = s
    layers.append(nn.Linear(i, out))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = mlp(d, [256, 128], N_POLICIES)

    def dist(self, x):
        return torch.distributions.Categorical(logits=self.net(x))


def make_models(cfg):
    if cfg["mode"] == "multi":
        actors = {a: Actor(C.OBS_DIMS[a]) for a in C.AGENTS}
        if cfg["critic"] == "central":
            critics = {"central": mlp(STATE_DIM, [512, 256, 128], 1)}
        else:
            critics = {a: mlp(C.OBS_DIMS[a], [512, 256, 128], 1) for a in C.AGENTS}
    else:
        actors = {"single": Actor(C.GLOBAL_DIM)}
        critics = {"central": mlp(STATE_DIM, [512, 256, 128], 1)}
    return actors, critics


def train(method, seed, total):
    cfg = METHODS[method]
    torch.manual_seed(seed)
    np.random.seed(seed)
    cm = CalibModel()
    envs = [
        QEnv(cm, mode=cfg["mode"], intent_aware=cfg["intent_aware"], shaping=cfg["shaping"], seed=seed * 100 + k)
        for k in range(HP["n_envs"])
    ]
    obs = [e.reset() for e in envs]
    actors, critics = make_models(cfg)
    params = [p for m in list(actors.values()) + list(critics.values()) for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=HP["lr"], eps=1e-8)
    keys = list(actors)
    T, E = HP["n_steps"], HP["n_envs"]
    log, ep_ret, ep_rets, ep_aqs, ep_aqs_l = [], np.zeros(E), [], np.zeros(E), []
    steps, t0 = 0, time.time()
    while steps < total:
        buf = {k: {"obs": [], "act": [], "logp": []} for k in keys}
        st_buf, rew_buf, done_buf, val_buf, lval_buf = [], [], [], [], {k: [] for k in critics if k != "central"}
        boot = np.zeros((T, E))
        for t in range(T):
            o_t = {k: np.stack([ob[0][k] if k != "single" else ob[1] for ob in obs]) for k in keys}
            s_t = np.stack([e.state for e in envs])
            acts = {}
            with torch.no_grad():
                for k in keys:
                    x = torch.as_tensor(o_t[k], dtype=torch.float32)
                    d = actors[k].dist(x)
                    a = d.sample()
                    buf[k]["obs"].append(o_t[k])
                    buf[k]["act"].append(a.numpy())
                    buf[k]["logp"].append(d.log_prob(a).numpy())
                    acts[k] = a.numpy()
                if "central" in critics:
                    val_buf.append(critics["central"](torch.as_tensor(s_t, dtype=torch.float32)).squeeze(-1).numpy())
                for k in lval_buf:
                    lval_buf[k].append(critics[k](torch.as_tensor(o_t[k], dtype=torch.float32)).squeeze(-1).numpy())
            st_buf.append(s_t)
            rs, ds = np.zeros(E), np.zeros(E)
            for i, e in enumerate(envs):
                a = {k: int(acts[k][i]) for k in keys} if cfg["mode"] == "multi" else int(acts["single"][i])
                o2, g2, r, done, info = e.step(a)
                rs[i], ds[i] = r, float(done)
                ep_ret[i] += r
                ep_aqs[i] += info["aqs_eval"]
                if done:
                    with torch.no_grad():
                        if "central" in critics:
                            boot[t, i] = critics["central"](torch.as_tensor(e.state, dtype=torch.float32)).item()
                        else:
                            boot[t, i] = np.mean([critics[k](torch.as_tensor(o2[k], dtype=torch.float32)).item() for k in keys])
                    ep_rets.append(ep_ret[i])
                    ep_aqs_l.append(ep_aqs[i] / e.T)
                    ep_ret[i] = 0
                    ep_aqs[i] = 0
                    o2, g2 = e.reset()
                obs[i] = (o2, g2)
            rew_buf.append(rs)
            done_buf.append(ds)
            steps += E
        R = np.array(rew_buf) + HP["gamma"] * boot * np.array(done_buf)
        D = np.array(done_buf)
        with torch.no_grad():
            s_last = torch.as_tensor(np.stack([e.state for e in envs]), dtype=torch.float32)

        def gae(V, v_last):
            adv, last = np.zeros((T, E)), 0
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else V[t + 1]
                delta = R[t] + HP["gamma"] * nv * (1 - D[t]) - V[t]
                last = delta + HP["gamma"] * HP["lam"] * (1 - D[t]) * last
                adv[t] = last
            return adv, adv + V

        advs, rets = {}, {}
        with torch.no_grad():
            if "central" in critics:
                V = np.array(val_buf)
                vl = critics["central"](s_last).squeeze(-1).numpy()
                a_, r_ = gae(V, vl)
                advs = {k: a_ for k in keys}
                rets["central"] = r_
            else:
                for k in keys:
                    V = np.array(lval_buf[k])
                    ol = torch.as_tensor(np.stack([ob[0][k] for ob in obs]), dtype=torch.float32)
                    a_, r_ = gae(V, critics[k](ol).squeeze(-1).numpy())
                    advs[k], rets[k] = a_, r_
        N = T * E
        flat = lambda x: torch.as_tensor(np.asarray(x).reshape(N, *np.asarray(x).shape[2:]), dtype=torch.float32)
        data = {
            k: (
                flat(buf[k]["obs"]),
                torch.as_tensor(np.array(buf[k]["act"]).reshape(N)),
                flat(buf[k]["logp"]),
                flat(advs[k]),
            )
            for k in keys
        }
        S = flat(st_buf)
        retT = {k: flat(v) for k, v in rets.items()}
        ep_pl, ep_vl, ep_el, n_mb = 0.0, 0.0, 0.0, 0
        for _ in range(HP["epochs"]):
            perm = torch.randperm(N)
            for i0 in range(0, N, HP["minibatch"]):
                idx = perm[i0:i0 + HP["minibatch"]]
                loss = 0.0
                mb_pg, mb_ent = 0.0, 0.0
                for k in keys:
                    ob, ac, lp_old, ad = (d[idx] for d in data[k])
                    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    dist = actors[k].dist(ob)
                    lp = dist.log_prob(ac)
                    ratio = torch.exp(lp - lp_old)
                    pg = -torch.min(ratio * ad, torch.clamp(ratio, 1 - HP["clip"], 1 + HP["clip"]) * ad).mean()
                    ent_v = dist.entropy().mean()
                    loss = loss + pg - HP["ent"] * ent_v
                    mb_pg += float(pg.detach())
                    mb_ent += float(ent_v.detach())
                if "central" in critics:
                    v = critics["central"](S[idx]).squeeze(-1)
                    vf_v = ((v - retT["central"][idx]) ** 2).mean()
                    loss = loss + HP["vf"] * vf_v
                    mb_vf = float(vf_v.detach())
                else:
                    mb_vf = 0.0
                    for k in keys:
                        v = critics[k](data[k][0][idx]).squeeze(-1)
                        vf_v = ((v - retT[k][idx]) ** 2).mean()
                        loss = loss + HP["vf"] * vf_v
                        mb_vf += float(vf_v.detach()) / len(keys)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, HP["max_grad"])
                opt.step()
                ep_pl += mb_pg / len(keys)
                ep_el += mb_ent / len(keys)
                ep_vl += mb_vf
                n_mb += 1
        if ep_rets:
            log.append({
                "steps": steps,
                "ep_return": float(np.mean(ep_rets[-40:])),
                "ep_aqs_eval": float(np.mean(ep_aqs_l[-40:])),
                "pg_loss": ep_pl / max(1, n_mb),
                "vf_loss": ep_vl / max(1, n_mb),
                "entropy": ep_el / max(1, n_mb),
                "wall_s": time.time() - t0,
            })
    os.makedirs(OUT, exist_ok=True)
    torch.save({"actors": {k: a.state_dict() for k, a in actors.items()}, "method": method, "cfg": cfg, "seed": seed},
               f"{OUT}/{method}_s{seed}.pt")
    json.dump({"method": method, "seed": seed, "hp": HP, "total_steps": steps, "log": log, "wall_s": time.time() - t0},
              open(f"{OUT}/{method}_s{seed}.json", "w"))
    print(method, seed, "done", f"{time.time() - t0:.0f}s", log[-1] if log else None, flush=True)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
