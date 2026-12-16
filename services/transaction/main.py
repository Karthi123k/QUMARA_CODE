"""Transaction Microservice (Figure 1: 'Transaction' service node).
Performs zero-trust PQC bearer-token re-verification, stores immutable banking ledger
entries from Customer and Account services, and updates statement snapshots in Cache
(Transaction -> Cache edge in Figure 1)."""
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


def build_app(cache_url: str | None = None, enable_bg_sync: bool | None = None) -> web.Application:
    app = create_banking_service("transaction-service", role="backend", enable_bg_sync=enable_bg_sync)
    app["cache_url"] = cache_url or os.environ.get("AUDIT_SERVICE_URL", "http://audit-service:8080")
    app["ledger"] = [
        {"id": "txn-0001", "account": "acct-client-000", "type": "credit", "amount": 5000.0, "ts": 1700000000.0}
    ]

    async def history(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "acct-client-000")
        items = [t for t in app["ledger"][-50:] if t["account"] in (sub, "acct-client-000")]
        return web.json_response({"service": "transaction-service", "account": sub, "transactions": items})

    async def record(request: web.Request) -> web.Response:
        body = await request.json()
        sub = body.get("account") or request["claims"].get("sub", "acct-client-000")
        entry = {
            "id": f"txn-{len(app['ledger']) + 1:04d}",
            "account": sub,
            "type": body.get("type", "transfer"),
            "amount": float(body.get("amount", 0.0)),
            "ts": time.time(),
        }
        app["ledger"].append(entry)
        # Write latest statement summary to Cache (Figure 1: Transaction -> Cache)
        try:
            async with app["http"].put(
                f"{app['cache_url']}/cache/stmt-{sub}",
                json={"last_txn": entry, "count": len(app["ledger"])},
            ) as r:
                await r.read()
        except Exception:
            pass
        return web.json_response({"service": "transaction-service", "recorded": entry})

    app.router.add_get("/transaction/history", history)
    app.router.add_get("/transaction/statement", history)
    app.router.add_post("/transaction/record", record)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), port=int(os.environ.get("PORT", "8080")), access_log=None)
