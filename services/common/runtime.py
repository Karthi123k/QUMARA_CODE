"""Shared post-quantum JWT verification, cgroup v2 telemetry, and Prometheus exporter
for all QuMARA Figure 1 banking microservices."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import socket
import sys
import time
from pathlib import Path
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "testbed") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "testbed"))
if (REPO_ROOT / "testbed" / "lib" / "liboqs.so").exists():
    os.environ.setdefault("OQS_INSTALL_PATH", str(REPO_ROOT / "testbed"))

import oqs
from qpolicies import MECH, CATEGORY, LABELS


def b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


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


class PQCVerifier:
    """Real liboqs post-quantum JWT verifier enforcing versioned policy records,
    5.0 s dual-accept transition grace windows, and NIST security-floor projection."""

    def __init__(self, pubkeys_path: str | None = None, cache_enabled: bool = False):
        path = pubkeys_path or os.environ.get("PUBKEYS", str(REPO_ROOT / "keys" / "public_keys.json"))
        with open(path) as f:
            raw = json.load(f)
        self.pk = {k: base64.b64decode(v) for k, v in raw.items()}
        self.sig = {k: oqs.Signature(MECH[k]) for k in self.pk}
        self.state = {
            "version": 0,
            "active": "ML-DSA-65",
            "previous": None,
            "prev_valid_until": 0.0,
            "floor": 1,
        }
        self.applied_at = time.time()
        self.cache_enabled = cache_enabled
        self._cache: dict[str, tuple[dict, float]] = {}

    def accepted(self, alg: str, now: float) -> tuple[bool, str]:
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

    def verify(self, token: str, now: float | None = None) -> tuple[bool, str, float, dict]:
        now = time.time() if now is None else now
        try:
            h, p, s = token.split(".")
            hdr = json.loads(b64d(h))
            alg = hdr.get("alg", "")
        except Exception:
            return False, "malformed", 0.0, {}

        ok, why = self.accepted(alg, now)
        if not ok:
            return False, why, 0.0, {}

        if self.cache_enabled and token in self._cache:
            claims, exp = self._cache[token]
            if exp >= now:
                return True, "", 0.0, claims

        t0 = time.perf_counter()
        good = self.sig[alg].verify(f"{h}.{p}".encode(), b64d(s), self.pk[alg])
        dt = time.perf_counter() - t0
        if not good:
            return False, "bad_signature", dt, {}
        try:
            claims = json.loads(b64d(p))
            exp = float(claims.get("exp", 0))
            if exp < now:
                return False, "expired", dt, {}
        except Exception:
            return False, "malformed", dt, {}

        if self.cache_enabled:
            self._cache[token] = (claims, exp)
        return True, "", dt, claims


class ServiceTelemetry:
    """Accumulates 1-s epoch windows for QuMARA control service and cumulative Prometheus counters."""

    def __init__(self, service_name: str, role: str):
        self.service_name = service_name
        self.role = role
        self.pod = os.environ.get("POD_NAME", socket.gethostname())
        self.cum_requests = 0
        self.cum_ok = 0
        self.cum_verify_count = 0
        self.cum_verify_sec = 0.0
        self.cum_rej: dict[str, int] = {}
        self.reset_window()

    def reset_window(self):
        self.n = 0
        self.ok = 0
        self.rej: dict[str, int] = {}
        self.upstream_err = 0
        self.lat: list[float] = []
        self.ver_sum = 0.0
        self.ver_n = 0
        self.hdr_bytes = 0
        self.inflight = 0
        self.inflight_max = 0
        self.t0 = time.time()

    def record_rejection(self, reason: str):
        self.rej[reason] = self.rej.get(reason, 0) + 1
        self.cum_rej[reason] = self.cum_rej.get(reason, 0) + 1

    def render_prometheus(self, verifier: PQCVerifier) -> str:
        st = verifier.state
        lines = [
            "# HELP qumara_http_requests_total Total HTTP requests processed by microservice.",
            "# TYPE qumara_http_requests_total counter",
            f'qumara_http_requests_total{{service="{self.service_name}",role="{self.role}"}} {self.cum_requests}',
            "# HELP qumara_http_ok_total Total authenticated HTTP 200 responses.",
            "# TYPE qumara_http_ok_total counter",
            f'qumara_http_ok_total{{service="{self.service_name}",role="{self.role}"}} {self.cum_ok}',
            "# HELP qumara_pqc_verify_count_total Total liboqs PQC signature verifications executed.",
            "# TYPE qumara_pqc_verify_count_total counter",
            f'qumara_pqc_verify_count_total{{service="{self.service_name}"}} {self.cum_verify_count}',
            "# HELP qumara_pqc_verify_seconds_total Cumulative CPU time spent in liboqs signature verification.",
            "# TYPE qumara_pqc_verify_seconds_total counter",
            f'qumara_pqc_verify_seconds_total{{service="{self.service_name}"}} {self.cum_verify_sec:.6f}',
            "# HELP qumara_policy_version Active authentication policy version synchronized from control plane.",
            "# TYPE qumara_policy_version gauge",
            f'qumara_policy_version{{service="{self.service_name}",active="{st["active"]}"}} {st["version"]}',
            "# HELP qumara_security_floor_category Active NIST PQC security floor category S_min(t).",
            "# TYPE qumara_security_floor_category gauge",
            f'qumara_security_floor_category{{service="{self.service_name}"}} {st["floor"]}',
        ]
        for reason, cnt in sorted(self.cum_rej.items()):
            lines.append(f'qumara_rejected_tokens_total{{service="{self.service_name}",reason="{reason}"}} {cnt}')
        return "\n".join(lines) + "\n"


def create_banking_service(
    service_name: str,
    role: str = "backend",
    public_paths: set[str] | None = None,
    enable_bg_sync: bool | None = None,
) -> web.Application:
    """Create an aiohttp banking microservice with zero-trust PQC JWT middleware,
    Prometheus /metrics, health probes, and 250 ms control-plane policy polling."""
    pub = {"/health", "/ready", "/live", "/metrics"} | (public_paths or set())
    cache_on = os.environ.get("CACHE_ENABLED", "false").lower() == "true"
    verifier = PQCVerifier(cache_enabled=cache_on)
    telem = ServiceTelemetry(service_name, role)
    control_url = os.environ.get("CONTROL_URL", "http://policy-control:8080")
    poll_s = float(os.environ.get("POLL_S", "0.25"))
    push_s = float(os.environ.get("PUSH_S", "1.0"))
    if enable_bg_sync is None:
        enable_bg_sync = os.environ.get("ENABLE_CONTROL_SYNC", "true").lower() == "true"

    @web.middleware
    async def pqc_auth_middleware(request: web.Request, handler):
        if request.path in pub:
            return await handler(request)
        t0 = time.perf_counter()
        now = time.time()
        telem.n += 1
        telem.cum_requests += 1
        telem.inflight += 1
        telem.inflight_max = max(telem.inflight_max, telem.inflight)
        try:
            auth = request.headers.get("Authorization", "")
            telem.hdr_bytes += len(auth)
            if not auth.startswith("Bearer "):
                telem.record_rejection("missing")
                return web.json_response({"error": "missing token", "service": service_name}, status=401)
            ok, why, dt, claims = verifier.verify(auth[7:], now)
            telem.ver_sum += dt
            telem.ver_n += 1
            telem.cum_verify_count += 1
            telem.cum_verify_sec += dt
            if not ok:
                telem.record_rejection(why)
                return web.json_response({"error": why, "service": service_name}, status=401)
            request["claims"] = claims
            request["auth_header"] = auth
            resp = await handler(request)
            if resp.status < 400:
                telem.ok += 1
                telem.cum_ok += 1
            return resp
        finally:
            telem.inflight -= 1
            telem.lat.append((time.perf_counter() - t0) * 1000.0)

    app = web.Application(
        middlewares=[pqc_auth_middleware],
        client_max_size=1 << 22,
        handler_args={"max_field_size": 1 << 17, "max_line_size": 1 << 17},
    )
    app["verifier"] = verifier
    app["telemetry"] = telem
    app["service_name"] = service_name

    async def on_startup(app_: web.Application):
        app_["http"] = ClientSession(
            connector=TCPConnector(limit=0, keepalive_timeout=30),
            timeout=ClientTimeout(total=5.0),
            max_field_size=1 << 17,
            max_line_size=1 << 17,
        )
        app_["bg_tasks"] = []
        if enable_bg_sync:
            app_["bg_tasks"].append(asyncio.create_task(_poll_loop(app_, control_url, poll_s)))
            app_["bg_tasks"].append(asyncio.create_task(_push_loop(app_, control_url, push_s)))

    async def on_cleanup(app_: web.Application):
        for t in app_.get("bg_tasks", []):
            t.cancel()
        if "http" in app_:
            await app_["http"].close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    async def _health(_r: web.Request) -> web.Response:
        return web.json_response({"service": service_name, "status": "ok"})

    async def _ready(_r: web.Request) -> web.Response:
        return web.json_response({"service": service_name, "ready": True})

    async def _live(_r: web.Request) -> web.Response:
        return web.json_response({"service": service_name, "alive": True})

    async def _metrics(_r: web.Request) -> web.Response:
        return web.Response(text=telem.render_prometheus(verifier), content_type="text/plain")

    app.router.add_get("/health", _health)
    app.router.add_get("/ready", _ready)
    app.router.add_get("/live", _live)
    app.router.add_get("/metrics", _metrics)
    return app


async def _poll_loop(app: web.Application, control_url: str, poll_s: float):
    v: PQCVerifier = app["verifier"]
    while True:
        try:
            async with app["http"].get(f"{control_url}/qc/policy") as r:
                if r.status == 200:
                    new = await r.json()
                    if new["version"] != v.state["version"]:
                        v.state = new
                        v.applied_at = time.time()
                        if v.cache_enabled:
                            v._cache.clear()
        except Exception:
            pass
        await asyncio.sleep(poll_s)


async def _push_loop(app: web.Application, control_url: str, push_s: float):
    st: ServiceTelemetry = app["telemetry"]
    v: PQCVerifier = app["verifier"]
    last_cpu, _ = read_cgroup()
    last_t = time.time()
    while True:
        await asyncio.sleep(push_s)
        cpu, mem = read_cgroup()
        now = time.time()
        lat = random.sample(st.lat, 400) if len(st.lat) > 400 else list(st.lat)
        win = {
            "pod": st.pod,
            "service": st.service_name,
            "role": st.role,
            "t_start": st.t0,
            "t_end": now,
            "n": st.n,
            "ok": st.ok,
            "rej": st.rej,
            "upstream_err": st.upstream_err,
            "lat_ms": lat,
            "lat_sum_ms": sum(st.lat),
            "lat_n": len(st.lat),
            "ver_sum_ms": st.ver_sum * 1000.0,
            "ver_n": st.ver_n,
            "hdr_bytes": st.hdr_bytes,
            "inflight_max": st.inflight_max,
            "cpu_s": (cpu - last_cpu) / 1e6 if cpu is not None and last_cpu is not None else None,
            "wall_s": now - last_t,
            "mem_bytes": mem,
            "policy_version": v.state["version"],
            "policy_applied_at": v.applied_at,
        }
        last_cpu, last_t = cpu, now
        st.reset_window()
        try:
            async with app["http"].post(f"{control_url}/qc/telemetry", json=win) as r:
                await r.read()
        except Exception:
            pass
