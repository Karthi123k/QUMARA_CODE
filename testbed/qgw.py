"""QuMARA Revision 3.1 testbed service (one image, three roles selected by ROLE).

ROLE=gateway  : API gateway. Verifies the PQC-signed bearer token, then forwards the
                request to the backend service (second verification hop).
ROLE=backend  : Banking backend microservice. Re-verifies the token (zero-trust hop).
ROLE=control  : Control-plane service. Holds the versioned authentication policy,
                the administrator-defined security floor, the transition grace window,
                and aggregates telemetry pushed by gateway/backend pods.

Security properties enforced here (see manuscript Sec. on threat model):
  * A token is accepted only if alg is in the accepted set {active} U {previous while
    the grace window is open} AND Category(alg) >= floor. Tokens below the floor are
    rejected even when the signature is valid (downgrade protection at the data plane).
  * POST /qc/policy requires the controller key and is rejected if the requested
    policy is below the floor. POST /qc/floor requires the separate administrator key.
    The learning controller never holds the administrator key, so it cannot lower the floor.
"""
import asyncio, base64, json, os, random, socket, time

from aiohttp import web, ClientSession, ClientTimeout, TCPConnector
import oqs

from qpolicies import MECH, CATEGORY, LABELS

ROLE = os.environ.get("ROLE", "gateway")
POD = os.environ.get("POD_NAME", socket.gethostname())
CONTROL_URL = os.environ.get("CONTROL_URL", "http://qumara-control:8080")
BACKEND_URL = os.environ.get("BACKEND_URL", "http://qumara-backend:8080")
CONTROLLER_KEY = os.environ.get("CONTROLLER_KEY", "ctrl-key")
ADMIN_KEY = os.environ.get("ADMIN_KEY", "admin-key")
PUBKEYS_PATH = os.environ.get("PUBKEYS", "/keys/public_keys.json")
POLL_S = float(os.environ.get("POLL_S", "0.25"))
THREAT_THRESHOLD = float(os.environ.get("THREAT_THRESHOLD", "0.01"))
THREAT_HOLD_S = float(os.environ.get("THREAT_HOLD_S", "5"))
THREAT_FLOOR = int(os.environ.get("THREAT_FLOOR", "3"))
PUSH_S = float(os.environ.get("PUSH_S", "1.0"))


def b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def read_cgroup():
    cpu_usec, mem = None, None
    try:
        with open("/sys/fs/cgroup/cpu.stat") as f:
            for line in f:
                if line.startswith("usage_usec"):
                    cpu_usec = int(line.split()[1])
        with open("/sys/fs/cgroup/memory.current") as f:
            mem = int(f.read().strip())
    except OSError:
        pass
    return cpu_usec, mem


# --------------------------------------------------------------------------- data plane
class Verifier:
    def __init__(self):
        with open(PUBKEYS_PATH) as f:
            raw = json.load(f)
        self.pk = {k: base64.b64decode(v) for k, v in raw.items()}
        self.sig = {k: oqs.Signature(MECH[k]) for k in self.pk}
        self.state = {"version": 0, "active": "ML-DSA-65", "previous": None, "prev_valid_until": 0.0, "floor": 1}
        self.applied_at = time.time()

    def accepted(self, alg: str, now: float):
        st = self.state
        if alg not in CATEGORY:
            return False, "unknown_alg"
        if CATEGORY[alg] < st["floor"]:
            return False, "below_floor"
        if alg == st["active"]:
            return True, ""
        if alg == st["previous"] and now < st["prev_valid_until"]:
            return True, ""
        return False, "not_accepted"

    def verify(self, token: str, now: float):
        try:
            h, p, s = token.split(".")
            hdr = json.loads(b64d(h))
            alg = hdr.get("alg", "")
        except Exception:
            return False, "malformed", 0.0
        ok, why = self.accepted(alg, now)
        if not ok:
            return False, why, 0.0
        t0 = time.perf_counter()
        good = self.sig[alg].verify(f"{h}.{p}".encode(), b64d(s), self.pk[alg])
        dt = time.perf_counter() - t0
        if not good:
            return False, "bad_signature", dt
        try:
            claims = json.loads(b64d(p))
            if claims.get("exp", 0) < now:
                return False, "expired", dt
        except Exception:
            return False, "malformed", dt
        return True, "", dt


class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0; self.ok = 0; self.rej = {}; self.upstream_err = 0
        self.lat = []; self.ver_sum = 0.0; self.ver_n = 0; self.hdr_bytes = 0
        self.inflight = 0; self.inflight_max = 0; self.t0 = time.time()


async def make_dataplane(app):
    v = Verifier(); st = Stats()
    app["v"], app["st"] = v, st
    app["sess"] = ClientSession(connector=TCPConnector(limit=0, keepalive_timeout=30), timeout=ClientTimeout(total=5))
    app["bg"] = [asyncio.create_task(poll_policy(app)), asyncio.create_task(push_telemetry(app))]


async def poll_policy(app):
    v = app["v"]
    while True:
        try:
            async with app["sess"].get(f"{CONTROL_URL}/qc/policy") as r:
                if r.status == 200:
                    new = await r.json()
                    if new["version"] != v.state["version"]:
                        v.state = new; v.applied_at = time.time()
        except Exception:
            pass
        await asyncio.sleep(POLL_S)


async def push_telemetry(app):
    st, v = app["st"], app["v"]
    last_cpu, _ = read_cgroup(); last_t = time.time()
    while True:
        await asyncio.sleep(PUSH_S)
        cpu, mem = read_cgroup(); now = time.time()
        lat = st.lat
        if len(lat) > 400:
            lat = random.sample(lat, 400)
        win = {"pod": POD, "role": ROLE, "t_start": st.t0, "t_end": now, "n": st.n, "ok": st.ok, "rej": st.rej,
               "upstream_err": st.upstream_err, "lat_ms": lat, "lat_sum_ms": sum(st.lat), "lat_n": len(st.lat),
               "ver_sum_ms": st.ver_sum * 1000, "ver_n": st.ver_n, "hdr_bytes": st.hdr_bytes,
               "inflight_max": st.inflight_max,
               "cpu_s": (cpu - last_cpu) / 1e6 if cpu is not None and last_cpu is not None else None,
               "wall_s": now - last_t, "mem_bytes": mem,
               "policy_version": v.state["version"], "policy_applied_at": v.applied_at}
        last_cpu, last_t = cpu, now
        st.reset()
        try:
            async with app["sess"].post(f"{CONTROL_URL}/qc/telemetry", json=win) as r:
                await r.read()
        except Exception:
            pass


async def handle_api(request):
    app = request.app; st, v = app["st"], app["v"]
    t0 = time.perf_counter(); now = time.time()
    st.n += 1; st.inflight += 1; st.inflight_max = max(st.inflight_max, st.inflight)
    try:
        auth = request.headers.get("Authorization", "")
        st.hdr_bytes += len(auth)
        if not auth.startswith("Bearer "):
            st.rej["missing"] = st.rej.get("missing", 0) + 1
            return web.json_response({"error": "missing token"}, status=401)
        ok, why, dt = v.verify(auth[7:], now)
        st.ver_sum += dt; st.ver_n += 1
        if not ok:
            st.rej[why] = st.rej.get(why, 0) + 1
            return web.json_response({"error": why}, status=401)
        if ROLE == "gateway":
            svc = request.match_info.get("svc", "accounts")
            try:
                async with app["sess"].get(f"{BACKEND_URL}/internal/{svc}", headers={"Authorization": auth}) as r:
                    body = await r.read(); status = r.status
            except Exception:
                st.upstream_err += 1
                return web.json_response({"error": "upstream"}, status=502)
            if status != 200:
                st.upstream_err += 1
                return web.Response(body=body, status=status, content_type="application/json")
            st.ok += 1
            return web.Response(body=body, content_type="application/json")
        st.ok += 1
        return web.json_response({"svc": request.match_info.get("svc", ""), "balance": 1024.5, "pod": POD})
    finally:
        st.inflight -= 1
        st.lat.append((time.perf_counter() - t0) * 1000)


# --------------------------------------------------------------------------- control plane
async def make_control(app):
    app["policy"] = {"version": 0, "active": "ML-DSA-65", "previous": None, "prev_valid_until": 0.0,
                     "floor": 1, "admin_floor": 1, "threat": False, "theta": 0.0, "threat_enabled": True,
                     "grace_s": 5.0, "switch_time": time.time()}
    app["threat_hist"] = []; app["threat_until"] = 0.0
    app["windows"] = []
    app["latest"] = {}
    app["log"] = []


async def get_policy(request):
    return web.json_response(request.app["policy"])


async def post_policy(request):
    if request.headers.get("X-Controller-Key") != CONTROLLER_KEY and request.headers.get("X-Admin-Key") != ADMIN_KEY:
        return web.json_response({"error": "unauthorized"}, status=403)
    body = await request.json(); pol = request.app["policy"]
    new = body.get("policy")
    if new not in CATEGORY:
        return web.json_response({"error": "unknown policy"}, status=400)
    if CATEGORY[new] < pol["floor"]:
        request.app["log"].append({"t": time.time(), "event": "rejected_below_floor", "policy": new})
        return web.json_response({"error": "below floor", "floor": pol["floor"]}, status=409)
    if new != pol["active"]:
        now = time.time()
        pol.update({"previous": pol["active"], "active": new, "prev_valid_until": now + pol["grace_s"],
                    "version": pol["version"] + 1, "switch_time": now})
    return web.json_response(pol)


async def post_floor(request):
    if request.headers.get("X-Admin-Key") != ADMIN_KEY:
        return web.json_response({"error": "unauthorized"}, status=403)
    body = await request.json(); pol = request.app["policy"]
    pol["admin_floor"] = int(body.get("floor", pol["admin_floor"]))
    if "threat_enabled" in body:
        pol["threat_enabled"] = bool(body["threat_enabled"])
    if body.get("reset_threat"):
        request.app["threat_until"] = 0.0; request.app["threat_hist"] = []; pol["threat"] = False
    floor = max(pol["admin_floor"], THREAT_FLOOR if pol["threat"] else 1)
    pol["floor"] = floor
    pol["grace_s"] = float(body.get("grace_s", pol["grace_s"]))
    if "policy" in body and body["policy"] in CATEGORY:  # admin may set an initial policy
        pol["active"] = body["policy"]; pol["previous"] = None
    if CATEGORY[pol["active"]] < floor:  # immediately lift the active policy to the floor
        cands = [l for l in LABELS if CATEGORY[l] >= floor]
        pol["previous"] = None; pol["active"] = cands[0]
    if pol["previous"] and CATEGORY[pol["previous"]] < floor:
        pol["previous"] = None  # floor raise also closes the grace window for weaker tokens
    pol["version"] += 1; pol["switch_time"] = time.time()
    return web.json_response(pol)


def apply_floor(pol, floor):
    """Raise/lower the effective floor; lift the active policy if it falls below it."""
    if floor == pol["floor"]:
        return
    pol["floor"] = floor
    if CATEGORY[pol["active"]] < floor:
        pol["previous"] = None
        pol["active"] = [l for l in LABELS if CATEGORY[l] >= floor][0]  # LABELS are in token-size order
    if pol["previous"] and CATEGORY[pol["previous"]] < floor:
        pol["previous"] = None
    pol["version"] += 1; pol["switch_time"] = time.time()


async def post_telemetry(request):
    app = request.app
    win = await request.json(); now = time.time(); win["recv"] = now
    app["windows"].append(win); app["latest"][win["pod"]] = win
    if win["role"] == "gateway":
        # threat detection by the trusted control service: forged-signature fraction over ~1.5 s
        app["threat_hist"].append((now, win["n"], win["rej"].get("bad_signature", 0)))
        app["threat_hist"] = [h for h in app["threat_hist"] if now - h[0] <= 1.5]
        n = sum(h[1] for h in app["threat_hist"]); bad = sum(h[2] for h in app["threat_hist"])
        pol = app["policy"]; pol["theta"] = bad / n if n else 0.0
        if n >= 50 and pol["theta"] > THREAT_THRESHOLD:
            app["threat_until"] = now + THREAT_HOLD_S
        pol["threat"] = pol["threat_enabled"] and now < app["threat_until"]
        apply_floor(pol, max(pol["admin_floor"], THREAT_FLOOR if pol["threat"] else 1))
    return web.json_response({"ok": True})


async def drain(request):
    wins = request.app["windows"]; request.app["windows"] = []
    return web.json_response({"t": time.time(), "windows": wins, "policy": request.app["policy"]})


async def sync_status(request):
    pol = request.app["policy"]
    return web.json_response({"policy": pol, "pods": {k: {"version": w["policy_version"], "applied_at": w["policy_applied_at"]}
                                                       for k, w in request.app["latest"].items()}})


async def health(request):
    return web.json_response({"role": ROLE, "pod": POD})


def main():
    app = web.Application(client_max_size=1 << 22, handler_args={"max_field_size": 1 << 17, "max_line_size": 1 << 17})
    app.router.add_get("/healthz", health)
    if ROLE == "control":
        app.on_startup.append(make_control)
        app.router.add_get("/qc/policy", get_policy)
        app.router.add_post("/qc/policy", post_policy)
        app.router.add_post("/qc/floor", post_floor)
        app.router.add_post("/qc/telemetry", post_telemetry)
        app.router.add_get("/qc/drain", drain)
        app.router.add_get("/qc/sync", sync_status)
    else:
        app.on_startup.append(make_dataplane)
        if ROLE == "gateway":
            app.router.add_get("/qg/api/{svc}", handle_api)
        else:
            app.router.add_get("/internal/{svc}", handle_api)
    web.run_app(app, port=8080, access_log=None)


if __name__ == "__main__":
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass
    main()
