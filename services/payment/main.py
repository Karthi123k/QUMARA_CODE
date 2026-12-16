"""Payment Microservice (Figure 1: 'Payment' service node).
Performs zero-trust PQC bearer-token re-verification, evaluates transfer risk synchronously
through Fraud Service (Payment -> Fraud edge in Figure 1), and settles approved payments
through Account and Transaction services."""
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


def build_app(
    fraud_url: str | None = None,
    transaction_url: str | None = None,
    enable_bg_sync: bool | None = None,
) -> web.Application:
    app = create_banking_service("payment-service", role="backend", enable_bg_sync=enable_bg_sync)
    app["fraud_url"] = fraud_url or os.environ.get("FRAUD_SERVICE_URL", "http://fraud-service:8080")
    app["transaction_url"] = transaction_url or os.environ.get("TRANSACTION_SERVICE_URL", "http://transaction-service:8080")
    app["payments"] = []

    async def transfer(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "acct-client-000")
        body = await request.json() if request.can_read_body else {}
        dest = body.get("destination", "merchant-001")
        amount = float(body.get("amount", 250.0))
        hdrs = {"Authorization": request["auth_header"]}

        # Hop to Fraud Detection Service (Figure 1: Payment -> Fraud -> Logs)
        fraud_verdict = {"approved": True, "risk_score": 0.05}
        try:
            async with app["http"].post(
                f"{app['fraud_url']}/fraud/evaluate",
                headers=hdrs,
                json={"source": sub, "destination": dest, "amount": amount},
            ) as rf:
                if rf.status == 200:
                    fraud_verdict = await rf.json()
        except Exception:
            pass

        if not fraud_verdict.get("approved", True):
            return web.json_response(
                {"service": "payment-service", "status": "blocked_by_fraud", "fraud": fraud_verdict},
                status=403,
            )

        rec = {
            "payment_id": f"pay-{len(app['payments']) + 1:04d}",
            "source": sub,
            "destination": dest,
            "amount": amount,
            "status": "settled",
            "risk_score": fraud_verdict.get("risk_score", 0.05),
            "ts": time.time(),
        }
        app["payments"].append(rec)
        try:
            async with app["http"].post(
                f"{app['transaction_url']}/transaction/record",
                headers=hdrs,
                json={"account": sub, "type": "payment", "amount": amount},
            ) as rt:
                await rt.read()
        except Exception:
            pass
        return web.json_response({"service": "payment-service", "payment": rec})

    async def status(_r: web.Request) -> web.Response:
        return web.json_response({"service": "payment-service", "settled_count": len(app["payments"])})

    app.router.add_post("/payment/transfer", transfer)
    app.router.add_get("/payment/status", status)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), port=int(os.environ.get("PORT", "8080")), access_log=None)
