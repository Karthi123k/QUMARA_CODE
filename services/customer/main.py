"""Customer Microservice (Figure 1: 'Customer' service node).
Performs zero-trust PQC bearer-token re-verification and orchestrates customer profile
and overview queries across Account Service (Customer -> Account) and Transaction Service
(Customer -> Transaction), matching the Figure 1 application-plane call graph."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from aiohttp import web

SERVICES_DIR = Path(__file__).resolve().parents[1]
if str(SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICES_DIR))

from common.runtime import create_banking_service


def build_app(
    account_url: str | None = None,
    transaction_url: str | None = None,
    enable_bg_sync: bool | None = None,
) -> web.Application:
    app = create_banking_service("customer-service", role="backend", enable_bg_sync=enable_bg_sync)
    app["account_url"] = account_url or os.environ.get("ACCOUNT_SERVICE_URL", "http://account-service:8080")
    app["transaction_url"] = transaction_url or os.environ.get("TRANSACTION_SERVICE_URL", "http://transaction-service:8080")
    app["customers"] = {
        "acct-client-000": {"tier": "platinum", "kyc": "verified", "region": "IN"},
    }

    async def profile(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "demo-customer")
        rec = app["customers"].setdefault(sub, {"tier": "gold", "kyc": "verified", "region": "IN"})
        return web.json_response({"service": "customer-service", "customer_id": sub, **rec})

    async def update_profile(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "demo-customer")
        payload = await request.json()
        rec = app["customers"].setdefault(sub, {"tier": "gold", "kyc": "verified", "region": "IN"})
        rec.update({k: v for k, v in payload.items() if k in {"tier", "region"}})
        return web.json_response({"service": "customer-service", "customer_id": sub, "updated": True, **rec})

    async def overview(request: web.Request) -> web.Response:
        """Fan-out query following Figure 1 edges: Customer -> Account and Customer -> Transaction."""
        sub = request["claims"].get("sub", "demo-customer")
        hdrs = {"Authorization": request["auth_header"]}
        acct_data, txn_data = {}, {}
        async with app["http"].get(f"{app['account_url']}/account/balance", headers=hdrs) as r1:
            if r1.status == 200:
                acct_data = await r1.json()
        async with app["http"].get(f"{app['transaction_url']}/transaction/history", headers=hdrs) as r2:
            if r2.status == 200:
                txn_data = await r2.json()
        return web.json_response({
            "service": "customer-service",
            "customer_id": sub,
            "account": acct_data,
            "recent_transactions": txn_data.get("transactions", []),
        })

    app.router.add_get("/customer/profile", profile)
    app.router.add_put("/customer/update", update_profile)
    app.router.add_get("/customer/overview", overview)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), port=int(os.environ.get("PORT", "8080")), access_log=None)
