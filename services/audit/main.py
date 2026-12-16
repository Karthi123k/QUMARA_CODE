"""Audit Logs & Ephemeral Cache Service (Figure 1: 'Logs' and 'Cache' storage nodes).
Stores structured security, fraud, and RL policy-enforcement events (/audit, /audit/logs)
and statement/session cache entries (/cache/{key})."""
from __future__ import annotations

import os
import time
from aiohttp import web


def build_app() -> web.Application:
    app = web.Application()
    app["events"] = []
    app["cache"] = {}

    async def post_audit(request: web.Request) -> web.Response:
        event = await request.json()
        event.setdefault("logged_at", time.time())
        app["events"].append(event)
        if len(app["events"]) > 5000:
            app["events"] = app["events"][-5000:]
        return web.json_response({"stored": True, "count": len(app["events"])})

    async def get_logs(request: web.Request) -> web.Response:
        return web.json_response({"count": len(app["events"]), "events": app["events"][-100:]})

    async def put_cache(request: web.Request) -> web.Response:
        key = request.match_info["key"]
        val = await request.json()
        app["cache"][key] = {"value": val, "updated_at": time.time()}
        return web.json_response({"cached": True, "key": key})

    async def get_cache(request: web.Request) -> web.Response:
        key = request.match_info["key"]
        if key not in app["cache"]:
            return web.json_response({"error": "cache_miss", "key": key}, status=404)
        return web.json_response({"key": key, **app["cache"][key]})

    async def metrics(request: web.Request) -> web.Response:
        txt = (
            "# HELP qumara_audit_events_total Total audit log records stored.\n"
            "# TYPE qumara_audit_events_total gauge\n"
            f"qumara_audit_events_total {len(app['events'])}\n"
            "# HELP qumara_cache_keys_total Total cached items.\n"
            "# TYPE qumara_cache_keys_total gauge\n"
            f"qumara_cache_keys_total {len(app['cache'])}\n"
        )
        return web.Response(text=txt, content_type="text/plain")

    async def _health(_r: web.Request) -> web.Response:
        return web.json_response({"service": "audit-service", "status": "ok"})

    async def _ready(_r: web.Request) -> web.Response:
        return web.json_response({"service": "audit-service", "ready": True})

    async def _live(_r: web.Request) -> web.Response:
        return web.json_response({"service": "audit-service", "alive": True})

    app.router.add_get("/health", _health)
    app.router.add_get("/ready", _ready)
    app.router.add_get("/live", _live)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/audit", post_audit)
    app.router.add_get("/audit", get_logs)
    app.router.add_get("/audit/logs", get_logs)
    app.router.add_put("/cache/{key}", put_cache)
    app.router.add_get("/cache/{key}", get_cache)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), port=int(os.environ.get("PORT", "8080")), access_log=None)
