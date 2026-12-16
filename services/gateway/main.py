"""Auth Gateway Microservice (Figure 1: 'Auth Gateway / Auth Enforcement').
Verifies incoming post-quantum bearer JWTs under the active versioned policy and security floor,
then routes authenticated requests across the five Figure 1 banking domain microservices:
  - Customer Service    (/qg/api/customer*, /customer*)
  - Account Service     (/qg/api/accounts*, /account*)
  - Transaction Service (/qg/api/transactions*, /transaction*)
  - Payment Service     (/qg/api/payments*, /payment*)
  - Fraud Service       (/qg/api/fraud*, /fraud*)
  - Audit/Cache Service (/qg/api/audit*, /audit*, /cache*)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from aiohttp import web

SERVICES_DIR = Path(__file__).resolve().parents[1]
if str(SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICES_DIR))

from common.runtime import create_banking_service


def build_app(routes_override: dict[str, str] | None = None, enable_bg_sync: bool | None = None) -> web.Application:
    app = create_banking_service("auth-gateway", role="gateway", enable_bg_sync=enable_bg_sync)
    routes = routes_override or {
        "customer": os.environ.get("CUSTOMER_SERVICE_URL", "http://customer-service:8080"),
        "accounts": os.environ.get("ACCOUNT_SERVICE_URL", "http://account-service:8080"),
        "account": os.environ.get("ACCOUNT_SERVICE_URL", "http://account-service:8080"),
        "transactions": os.environ.get("TRANSACTION_SERVICE_URL", "http://transaction-service:8080"),
        "transaction": os.environ.get("TRANSACTION_SERVICE_URL", "http://transaction-service:8080"),
        "payments": os.environ.get("PAYMENT_SERVICE_URL", "http://payment-service:8080"),
        "payment": os.environ.get("PAYMENT_SERVICE_URL", "http://payment-service:8080"),
        "fraud": os.environ.get("FRAUD_SERVICE_URL", "http://fraud-service:8080"),
        "audit": os.environ.get("AUDIT_SERVICE_URL", "http://audit-service:8080"),
        "cache": os.environ.get("AUDIT_SERVICE_URL", "http://audit-service:8080"),
    }
    app["routes"] = routes

    async def route_request(request: web.Request) -> web.Response:
        raw_path = request.match_info.get("tail", "")
        clean = raw_path.lstrip("/")
        if clean.startswith("banking/"):
            clean = clean[len("banking/"):]
        if clean.startswith("qg/api/"):
            clean = clean[len("qg/api/"):]
        elif clean.startswith("qg/"):
            clean = clean[len("qg/"):]
        parts = clean.split("/", 1)
        prefix = parts[0] if parts else ""
        rest = ("/" + parts[1]) if len(parts) > 1 else ""
        upstream = app["routes"].get(prefix)
        if upstream is None:
            return web.json_response(
                {"gateway": "auth-gateway", "status": "authenticated", "routes": sorted(app["routes"].keys())},
                status=200,
            )

        # Map canonical top-level endpoint paths for downstream banking services
        canonical_map = {
            "accounts": "/account/balance" if not rest else f"/account{rest}",
            "transactions": "/transaction/history" if not rest else f"/transaction{rest}",
            "payments": "/payment/transfer" if not rest else f"/payment{rest}",
            "customer": "/customer/profile" if not rest else f"/customer{rest}",
            "fraud": "/fraud/score" if not rest else f"/fraud{rest}",
        }
        target_path = canonical_map.get(prefix, f"/{prefix}{rest}")
        qs = f"?{request.query_string}" if request.query_string else ""
        headers = {"Authorization": request["auth_header"]}
        if "Content-Type" in request.headers:
            headers["Content-Type"] = request.headers["Content-Type"]
        body = await request.read() if request.can_read_body else None

        try:
            async with app["http"].request(
                request.method,
                f"{upstream}{target_path}{qs}",
                headers=headers,
                data=body,
            ) as r:
                resp_body = await r.read()
                return web.Response(
                    body=resp_body,
                    status=r.status,
                    content_type=r.content_type or "application/json",
                )
        except Exception as exc:
            app["telemetry"].upstream_err += 1
            return web.json_response({"error": "upstream_unreachable", "detail": str(exc)}, status=502)

    app.router.add_route("*", "/{tail:.*}", route_request)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), port=int(os.environ.get("PORT", "8080")), access_log=None)
