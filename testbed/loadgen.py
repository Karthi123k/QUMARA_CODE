"""Open-loop load generator for the QuMARA Revision 3.1 testbed.

* Poisson arrivals with a time-varying rate lambda(t) given by a schedule.
* A population of virtual clients holds bearer tokens. When the control plane
  announces a new policy version, each client refreshes its token after an
  independent delay U(0, REFRESH_MAX) s (token re-issuance), so old and new
  tokens coexist during the transition, as in a real deployment.
* Threat injection: with probability rho(t) a request carries a corrupted
  signature (forgery attempt) or a valid token of the weakest policy
  (downgrade attempt). Attack requests are excluded from goodput metrics.
* Results are aggregated into 1-second buckets and written as JSON.
"""
import asyncio, json, random, sys, time
import aiohttp

try:
    import uvloop
    uvloop.install()
except ImportError:
    pass

BASE = "http://localhost:8080"


class Client:
    __slots__ = ("alg", "refresh_at", "next_alg")

    def __init__(self, alg):
        self.alg = alg
        self.refresh_at = None
        self.next_alg = None


class LoadGen:
    def __init__(self, tokens, bad_tokens, schedule, duration,
                 n_clients=48, refresh_max=1.0, timeout=2.0, max_inflight=3000,
                 seed=0, follow_policy=True, fixed_alg=None, downgrade_alg="SLH-DSA-128s"):
        self.tokens, self.bad = tokens, bad_tokens
        self.schedule, self.duration = schedule, duration
        self.rng = random.Random(seed)
        self.refresh_max, self.timeout, self.max_inflight = refresh_max, timeout, max_inflight
        self.follow_policy, self.fixed_alg = follow_policy, fixed_alg
        self.downgrade_alg = downgrade_alg
        self.clients = [Client(fixed_alg or "ML-DSA-65") for _ in range(n_clients)]
        self.version = -1
        self.inflight = 0
        self.buckets = {}
        self.switch_events = []

    def bucket(self, sec):
        b = self.buckets.get(sec)
        if b is None:
            b = {
                "sent": 0, "ok": 0, "fail": 0, "timeout": 0, "client_drop": 0,
                "lat_ms": [], "hdr_bytes": 0, "status": {},
                "atk_sent": 0, "atk_rejected": 0, "atk_accepted": 0,
                "alg_mix": {}, "lambda": 0.0,
            }
            self.buckets[sec] = b
        return b

    async def poll_policy(self, sess):
        while not self.stop:
            try:
                async with sess.get(f"{BASE}/qc/policy") as r:
                    pol = await r.json()
                if pol["version"] != self.version:
                    now = time.time()
                    self.version = pol["version"]
                    self.switch_events.append({"t": now - self.t0, "version": pol["version"], "active": pol["active"]})
                    for c in self.clients:
                        if self.version == 0 or self.first_poll:
                            c.alg = pol["active"]
                            c.refresh_at = None
                        else:
                            c.next_alg = pol["active"]
                            c.refresh_at = now + self.rng.uniform(0, self.refresh_max)
                    self.first_poll = False
            except Exception:
                pass
            await asyncio.sleep(0.2)

    async def one(self, sess, sec, token, attack):
        b = self.bucket(sec)
        t0 = time.perf_counter()
        try:
            async with sess.get(f"{BASE}/qg/api/accounts", headers={"Authorization": "Bearer " + token}) as r:
                await r.read()
                st = r.status
            lat = (time.perf_counter() - t0) * 1000
            if attack:
                if st == 200:
                    b["atk_accepted"] += 1
                else:
                    b["atk_rejected"] += 1
            else:
                b["status"][st] = b["status"].get(st, 0) + 1
                if st == 200:
                    b["ok"] += 1
                    b["lat_ms"].append(lat)
                else:
                    b["fail"] += 1
        except asyncio.TimeoutError:
            if not attack:
                b["timeout"] += 1
                b["fail"] += 1
        except Exception:
            if not attack:
                b["fail"] += 1
        finally:
            self.inflight -= 1

    async def run(self):
        self.stop = False
        self.first_poll = True
        conn = aiohttp.TCPConnector(limit=0, force_close=False, keepalive_timeout=30)
        tmo = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(connector=conn, timeout=tmo, max_field_size=131072) as sess:
            self.t0 = time.time()
            poller = asyncio.create_task(self.poll_policy(sess)) if self.follow_policy else None
            await asyncio.sleep(0.5)
            self.t0 = time.time()
            tasks = set()
            t = 0.0
            while t < self.duration:
                lam, rho = self.schedule(t)
                lam = max(lam, 1.0)
                t += self.rng.expovariate(lam)
                delay = self.t0 + t - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                now = time.time()
                sec = int(now - self.t0)
                b = self.bucket(sec)
                b["lambda"] = lam
                if self.inflight >= self.max_inflight:
                    b["client_drop"] += 1
                    b["fail"] += 1
                    b["sent"] += 1
                    continue
                c = self.clients[self.rng.randrange(len(self.clients))]
                if c.refresh_at is not None and now >= c.refresh_at:
                    c.alg = c.next_alg
                    c.refresh_at = None
                attack = self.rng.random() < rho
                if attack:
                    b["atk_sent"] += 1
                    if self.rng.random() < 0.5:
                        tok = self.rng.choice(self.bad[c.alg])
                    else:
                        tok = self.rng.choice(self.tokens[self.downgrade_alg])
                else:
                    b["sent"] += 1
                    tok = self.rng.choice(self.tokens[c.alg])
                    b["hdr_bytes"] += len(tok) + 7
                    b["alg_mix"][c.alg] = b["alg_mix"].get(c.alg, 0) + 1
                self.inflight += 1
                task = asyncio.create_task(self.one(sess, sec, tok, attack))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
            if tasks:
                await asyncio.wait(tasks, timeout=self.timeout + 1)
            self.stop = True
            if poller:
                poller.cancel()
        return {"t0": self.t0, "duration": self.duration, "buckets": self.buckets, "switch_events": self.switch_events}


def load_tokens(keys_dir):
    with open(f"{keys_dir}/tokens.json") as f:
        tokens = json.load(f)
    with open(f"{keys_dir}/bad_tokens.json") as f:
        bad = json.load(f)
    return tokens, bad


if __name__ == "__main__":
    alg, rate, dur = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    tokens, bad = load_tokens(sys.argv[4] if len(sys.argv) > 4 else "../keys")
    lg = LoadGen(tokens, bad, lambda t: (rate, 0.0), dur, follow_policy=False, fixed_alg=alg)
    res = asyncio.run(lg.run())
    tot = sum(b["sent"] for b in res["buckets"].values())
    ok = sum(b["ok"] for b in res["buckets"].values())
    lats = sorted(l for b in res["buckets"].values() for l in b["lat_ms"])
    if lats:
        print(f"sent={tot} ok={ok} p50={lats[len(lats)//2]:.2f} p95={lats[int(0.95*len(lats))]:.2f}")
    else:
        print(f"sent={tot} ok={ok}")
