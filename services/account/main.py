"""Account Microservice (Figure 1: 'Account' service node).
Performs zero-trust PQC bearer-token re-verification, manages customer balances,
records ledger entries in Transaction Service (Account -> Transaction), and initiates
outbound settlements via Payment Service (Account -> Payment)."""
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
    transaction_url: str | None = None,
    payment_url: str | None = None,
    enable_bg_sync: bool | None = None,
) -> web.Application:
    app = create_banking_service("account-service", role="backend", enable_bg_sync=enable_bg_sync)
    app["transaction_url"] = transaction_url or os.environ.get("TRANSACTION_SERVICE_URL", "http://transaction-service:8080")
    app["payment_url"] = payment_url or os.environ.get("PAYMENT_SERVICE_URL", "http://payment-service:8080")
    app["balances"] = {}

    async def get_balance(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "demo-customer")
        bal = app["balances"].setdefault(sub, 10000.0)
        return web.json_response({"service": "account-service", "account": sub, "balance": bal, "currency": "INR"})

    async def deposit(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "demo-customer")
        body = await request.json()
        amt = float(body.get("amount", 0.0))
        app["balances"][sub] = app["balances"].get(sub, 10000.0) + amt
        await _record_txn(app, request["auth_header"], sub, "deposit", amt)
        return web.json_response({"service": "account-service", "account": sub, "balance": app["balances"][sub]})

    async def withdraw(request: web.Request) -> web.Response:
        sub = request["claims"].get("sub", "demo-customer")
        body = await request.json()
        amt = float(body.get("amount", 0.0))
        cur = app["balances"].get(sub, 10000.0)
        if amt > cur:
            return web.json_response({"error": "insufficient_funds", "balance": cur}, status=400)
        app["balances"][sub] = cur - amt
        await _record_txn(app, request["auth_header"], sub, "withdraw", amt)
        return web.json_response({"service": "account-service", "account": sub, "balance": app["balances"][sub]})

    async def outbound_transfer(request: web.Request) -> web.Response:
        """Account -> Payment settlement edge depicted in Figure 1."""
        sub = request["claims"].get("sub", "demo-customer")
        body = await request.json()
        amt = float(body.get("amount", 0.0))
        dest = body.get("destination", "merchant-001")
        cur = app["balances"].get(sub, 10000.0)
        if amt > cur:
            return web.json_response({"error": "insufficient_funds", "balance": cur}, status=400)
        hdrs = {"Authorization": request["auth_header"]}
        async with app["http"].post(
            f"{app['payment_url']}/payment/transfer",
            headers=hdrs,
            json={"destination": dest, "amount": amt},
        ) as rp:
            pay_data = await rp.json()
            if rp.status >= 400:
                return web.json_response(pay_data, status=rp.status)
        app["balances"][sub] = cur - amt
        return web.json_response({
            "service": "account-service",
            "account": sub,
            "balance": app["balances"][sub],
            "settlement": pay_data.get("payment", pay_data),
        })

    app.router.add_get("/account/balance", get_balance)
    app.router.add_get("/internal/accounts", get_balance)
    app.router.add_post("/account/deposit", deposit)
    app.router.add_post("/account/withdraw", withdraw)
    app.router.add_post("/account/transfer", outbound_transfer)
    return app


async def _record_txn(app: web.Application, auth_hdr: str, sub: str, kind: str, amount: float):
    try:
        async with app["http"].post(
            f"{app['transaction_url']}/transaction/record",
            headers={"Authorization": auth_hdr},
            json={"account": sub, "type": kind, "amount": amount},
        ) as r:
            await r.read()
    except Exception:
        pass


if __name__ == "__main__":
    web.run_app(build_app(), port=int(os.environ.get("PORT", "8080")), access_log=None)
