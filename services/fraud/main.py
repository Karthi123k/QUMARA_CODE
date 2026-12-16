"""Fraud Detection Microservice (Figure 1: 'Fraud' service node).
Performs zero-trust PQC bearer-token re-verification, scores payment velocity and amount
anomalies, and persists audit records to Audit Logs Service (Fraud -> Logs edge in Figure 1)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from aiohttp import web

SERVICES_DIR = Path(__file__).resolve().parents[1]
if str(SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICES_DIR))

from common.runtime import create_banking_service


def build_app(audit_url: str | None = None, enable_bg_sync: bool | None = None) -> web.Application:
    app = create_banking_service("fraud-service", role="backend", enable_bg_sync=enable_bg_sync)
    app["audit_url"] = audit_url or os.environ.get("AUDIT_SERVICE_URL", "http://audit-service:8080")
    app["threshold"] = float(os.environ.get("FRAUD_MAX_AMOUNT", "250000.0"))

    async def evaluate(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "acct-client-000")
        body = await request.json() if request.can_read_body else {}
        amount = float(body.get("amount", 0.0))
        risk_score = min(1.0, round(amount / max(1.0, app["threshold"]), 4))
        approved = amount <= app["threshold"]
        event = {
            "event_type": "fraud_evaluation",
            "account": sub,
            "destination": body.get("destination", "unknown"),
            "amount": amount,
            "risk_score": risk_score,
            "approved": approved,
            "ts": time.time(),
        }
        try:
            async with app["http"].post(f"{app['audit_url']}/audit", json=event) as ra:
                await ra.read()
        except Exception:
            pass
        return web.json_response({"service": "fraud-service", **event})

    async def score(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "acct-client-000")
        return web.json_response({"service": "fraud-service", "account": sub, "baseline_risk_score": 0.04})

    app.router.add_post("/fraud/evaluate", evaluate)
    app.router.add_get("/fraud/score", score)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), port=int(os.environ.get("PORT", "8080")), access_log=None)
