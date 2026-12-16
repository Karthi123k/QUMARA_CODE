"""PQC Token Issuer, Policy Repository & Control-Plane Service
(Figure 1: 'Policy Repo', 'Policy Orchestrator', and PQC JWT Issuer).

Provides:
  - POST /auth/login       : Issues real liboqs PQC-signed bearer JWTs under the active policy
  - GET  /qc/catalog       : Exposes the 6-policy NIST PQC repository (Table 5)
  - GET  /qc/policy        : Returns versioned policy record <v, active, previous, prev_valid_until, floor>
  - POST /qc/policy        : Privilege-separated controller policy switch (requires X-Controller-Key; 409 below floor)
  - POST /qc/floor         : Privilege-separated administrator floor/intent update (requires X-Admin-Key)
  - POST /qc/telemetry     : Receives 1-s pod telemetry windows and evaluates forgery threat floor S_threat(t) (Eq. 2)
  - GET  /qc/drain         : Drains aggregated pod telemetry windows for the QuMARA RL controller
  - GET  /metrics          : Exposes Prometheus control-plane & threat-floor gauges
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from aiohttp import web

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVICES_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "testbed"), str(SERVICES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
if (REPO_ROOT / "testbed" / "lib" / "liboqs.so").exists():
    os.environ.setdefault("OQS_INSTALL_PATH", str(REPO_ROOT / "testbed"))

import oqs
from qpolicies import POLICIES, MECH, CATEGORY, LABELS
from common.runtime import b64e


def build_app(
    controller_key: str | None = None,
    admin_key: str | None = None,
    generate_ephemeral_signers: bool = False,
) -> web.Application:
    ctrl_k = controller_key or os.environ.get("CONTROLLER_KEY", "ctrl-key")
    adm_k = admin_key or os.environ.get("ADMIN_KEY", "admin-key")
    threat_thresh = float(os.environ.get("THREAT_THRESHOLD", "0.01"))
    threat_hold_s = float(os.environ.get("THREAT_HOLD_S", "5.0"))
    threat_floor = int(os.environ.get("THREAT_FLOOR", "3"))

    app = web.Application(
        client_max_size=1 << 22,
        handler_args={"max_field_size": 1 << 17, "max_line_size": 1 << 17},
    )
    app["policy"] = {
        "version": 0,
        "active": "ML-DSA-65",
        "previous": None,
        "prev_valid_until": 0.0,
        "floor": 1,
        "admin_floor": 1,
        "threat": False,
        "theta": 0.0,
        "threat_enabled": True,
        "grace_s": 5.0,
        "switch_time": time.time(),
    }
    app["threat_until"] = 0.0
    app["windows"] = []
    app["audit_log"] = []
    app["signers"] = {}
    app["pubkeys_b64"] = {}

    if generate_ephemeral_signers:
        for label, mech, _ in POLICIES:
            sig_obj = oqs.Signature(mech)
            pk = sig_obj.generate_keypair()
            app["signers"][label] = sig_obj
            app["pubkeys_b64"][label] = base64.b64encode(pk).decode()
    else:
        tokens_path = REPO_ROOT / "keys" / "tokens.json"
        app["prebuilt_tokens"] = json.loads(tokens_path.read_text()) if tokens_path.exists() else {}

    def apply_floor(pol: dict, new_floor: int):
        pol["floor"] = new_floor
        if CATEGORY[pol["active"]] < new_floor:
            cands = [l for l in LABELS if CATEGORY[l] >= new_floor]
            pol["previous"] = None
            pol["active"] = cands[0]
            pol["version"] += 1
            pol["switch_time"] = time.time()
        if pol["previous"] and CATEGORY[pol["previous"]] < new_floor:
            pol["previous"] = None

    async def login(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        sub = body.get("username", "acct-client-000")
        alg = app["policy"]["active"]
        now = int(time.time())
        if alg in app["signers"]:
            hdr = b64e(json.dumps({"typ": "JWT", "alg": alg, "kid": f"{alg}-v1"}).encode())
            pay = b64e(json.dumps({
                "sub": sub, "iss": "qumara-auth", "aud": "qumara-banking",
                "iat": now, "exp": now + 3600,
            }).encode())
            sig = app["signers"][alg].sign(f"{hdr}.{pay}".encode())
            tok = f"{hdr}.{pay}.{b64e(sig)}"
        else:
            tok = app["prebuilt_tokens"][alg][0]
        return web.json_response({
            "access_token": tok,
            "token_type": "Bearer",
            "algorithm": alg,
            "nist_category": CATEGORY[alg],
            "policy_version": app["policy"]["version"],
        })

    async def catalog(request: web.Request) -> web.Response:
        return web.json_response({
            "policies": [
                {"label": l, "mechanism": m, "nist_category": c}
                for l, m, c in POLICIES
            ]
        })

    async def get_policy(request: web.Request) -> web.Response:
        return web.json_response(app["policy"])

    async def post_policy(request: web.Request) -> web.Response:
        if request.headers.get("X-Controller-Key") != ctrl_k and request.headers.get("X-Admin-Key") != adm_k:
            return web.json_response({"error": "unauthorized"}, status=403)
        body = await request.json()
        pol = app["policy"]
        new = body.get("policy")
        if new not in CATEGORY:
            return web.json_response({"error": "unknown_policy"}, status=400)
        if CATEGORY[new] < pol["floor"]:
            app["audit_log"].append({"t": time.time(), "event": "rejected_below_floor", "requested": new, "floor": pol["floor"]})
            return web.json_response({"error": "below_floor", "floor": pol["floor"]}, status=409)
        if new != pol["active"]:
            now = time.time()
            pol.update({
                "previous": pol["active"],
                "active": new,
                "prev_valid_until": now + pol["grace_s"],
                "version": pol["version"] + 1,
                "switch_time": now,
            })
            app["audit_log"].append({"t": now, "event": "policy_switch", "active": new, "version": pol["version"]})
        return web.json_response(pol)

    async def post_floor(request: web.Request) -> web.Response:
        if request.headers.get("X-Admin-Key") != adm_k:
            return web.json_response({"error": "unauthorized"}, status=403)
        body = await request.json()
        pol = app["policy"]
        pol["admin_floor"] = int(body.get("floor", pol["admin_floor"]))
        if "threat_enabled" in body:
            pol["threat_enabled"] = bool(body["threat_enabled"])
        if body.get("reset_threat"):
            app["threat_until"] = 0.0
            pol["threat"] = False
        if "grace_s" in body:
            pol["grace_s"] = float(body["grace_s"])
        if "policy" in body and body["policy"] in CATEGORY:
            pol["active"] = body["policy"]
            pol["previous"] = None
        eff = max(pol["admin_floor"], threat_floor if pol["threat"] else 1)
        apply_floor(pol, eff)
        pol["version"] += 1
        pol["switch_time"] = time.time()
        return web.json_response(pol)

    async def post_telemetry(request: web.Request) -> web.Response:
        win = await request.json()
        app["windows"].append(win)
        if len(app["windows"]) > 500:
            app["windows"] = app["windows"][-500:]
        pol = app["policy"]
        if win.get("role") == "gateway" and pol["threat_enabled"]:
            n_req = int(win.get("n", 0))
            bad_sig = int(win.get("rej", {}).get("bad_signature", 0))
            theta = (bad_sig / n_req) if n_req > 0 else 0.0
            pol["theta"] = theta
            now = time.time()
            if n_req >= 50 and theta > threat_thresh:
                app["threat_until"] = now + threat_hold_s
            pol["threat"] = now < app["threat_until"]
            apply_floor(pol, max(pol["admin_floor"], threat_floor if pol["threat"] else 1))
        return web.json_response({"ok": True})

    async def drain(request: web.Request) -> web.Response:
        wins = app["windows"]
        app["windows"] = []
        return web.json_response({"policy": app["policy"], "windows": wins})

    async def metrics(request: web.Request) -> web.Response:
        pol = app["policy"]
        txt = (
            "# HELP qumara_control_policy_version Authoritative policy version counter.\n"
            "# TYPE qumara_control_policy_version counter\n"
            f'qumara_control_policy_version{{active="{pol["active"]}"}} {pol["version"]}\n'
            "# HELP qumara_control_security_floor Effective security floor S_min(t).\n"
            "# TYPE qumara_control_security_floor gauge\n"
            f'qumara_control_security_floor {pol["floor"]}\n'
            "# HELP qumara_control_forgery_rate Observed gateway signature-forgery fraction theta_t.\n"
            "# TYPE qumara_control_forgery_rate gauge\n"
            f'qumara_control_forgery_rate {pol["theta"]:.6f}\n'
        )
        return web.Response(text=txt, content_type="text/plain")

    async def _health(_r: web.Request) -> web.Response:
        return web.json_response({"service": "policy-control", "status": "ok"})

    async def _ready(_r: web.Request) -> web.Response:
        return web.json_response({"service": "policy-control", "ready": True})

    async def _live(_r: web.Request) -> web.Response:
        return web.json_response({"service": "policy-control", "alive": True})

    app.router.add_get("/health", _health)
    app.router.add_get("/ready", _ready)
    app.router.add_get("/live", _live)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/auth/login", login)
    app.router.add_post("/banking/auth/login", login)
    app.router.add_get("/qc/catalog", catalog)
    app.router.add_get("/banking/qc/catalog", catalog)
    app.router.add_get("/qc/policy", get_policy)
    app.router.add_get("/banking/qc/policy", get_policy)
    app.router.add_post("/qc/policy", post_policy)
    app.router.add_post("/banking/qc/policy", post_policy)
    app.router.add_post("/qc/floor", post_floor)
    app.router.add_post("/banking/qc/floor", post_floor)
    app.router.add_post("/qc/telemetry", post_telemetry)
    app.router.add_get("/qc/drain", drain)
    app.router.add_get("/banking/qc/drain", drain)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), port=int(os.environ.get("PORT", "8080")), access_log=None)
