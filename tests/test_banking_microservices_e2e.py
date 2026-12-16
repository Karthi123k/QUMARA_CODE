"""End-to-end integration test of all 8 Figure 1 Cloud-Native Banking & Control Microservices:
  1. policy-control       (Policy Repo, Policy Orchestrator & PQC JWT Issuer)
  2. auth-gateway         (Zero-Trust PQC Ingress Gateway)
  3. customer-service     (Customer -> Account & Transaction)
  4. account-service      (Account -> Transaction & Payment)
  5. transaction-service  (Transaction -> Cache)
  6. payment-service      (Payment -> Fraud & Transaction)
  7. fraud-service        (Fraud -> Audit Logs)
  8. audit-service        (Audit Logs & Ephemeral Cache)
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

from auth.main import build_app as build_auth_app
from audit.main import build_app as build_audit_app
from fraud.main import build_app as build_fraud_app
from transaction.main import build_app as build_transaction_app
from payment.main import build_app as build_payment_app
from account.main import build_app as build_account_app
from customer.main import build_app as build_customer_app
from gateway.main import build_app as build_gateway_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_full_figure1_banking_microservice_call_graph_and_dolev_yao_defenses():
    asyncio.run(_run_full_figure1_e2e())


async def _run_full_figure1_e2e():
    ctrl_key = "test-ctrl-secret"
    admin_key = "test-admin-secret"

    # 1. Start Control Plane (Policy Repo + PQC Token Issuer) and Audit/Cache service
    srv_control = TestServer(build_auth_app(controller_key=ctrl_key, admin_key=admin_key))
    srv_audit = TestServer(build_audit_app())
    await srv_control.start_server()
    await srv_audit.start_server()

    u_control = str(srv_control.make_url("")).rstrip("/")
    u_audit = str(srv_audit.make_url("")).rstrip("/")

    # 2. Start downstream domain microservices wired according to Figure 1
    srv_fraud = TestServer(build_fraud_app(audit_url=u_audit, enable_bg_sync=False))
    srv_txn = TestServer(build_transaction_app(cache_url=u_audit, enable_bg_sync=False))
    await srv_fraud.start_server()
    await srv_txn.start_server()
    u_fraud = str(srv_fraud.make_url("")).rstrip("/")
    u_txn = str(srv_txn.make_url("")).rstrip("/")

    srv_pay = TestServer(build_payment_app(fraud_url=u_fraud, transaction_url=u_txn, enable_bg_sync=False))
    await srv_pay.start_server()
    u_pay = str(srv_pay.make_url("")).rstrip("/")

    srv_acct = TestServer(build_account_app(transaction_url=u_txn, payment_url=u_pay, enable_bg_sync=False))
    await srv_acct.start_server()
    u_acct = str(srv_acct.make_url("")).rstrip("/")

    srv_cust = TestServer(build_customer_app(account_url=u_acct, transaction_url=u_txn, enable_bg_sync=False))
    await srv_cust.start_server()
    u_cust = str(srv_cust.make_url("")).rstrip("/")

    # 3. Start Auth Gateway routing across all Figure 1 services
    gw_routes = {
        "customer": u_cust,
        "accounts": u_acct,
        "account": u_acct,
        "transactions": u_txn,
        "transaction": u_txn,
        "payments": u_pay,
        "payment": u_pay,
        "fraud": u_fraud,
        "audit": u_audit,
        "cache": u_audit,
    }
    srv_gw = TestServer(build_gateway_app(routes_override=gw_routes, enable_bg_sync=False))
    await srv_gw.start_server()
    u_gw = str(srv_gw.make_url("")).rstrip("/")

    all_servers = [srv_gw, srv_cust, srv_acct, srv_pay, srv_txn, srv_fraud, srv_audit, srv_control]
    pqc_apps = [s.app for s in (srv_gw, srv_cust, srv_acct, srv_pay, srv_txn, srv_fraud)]

    def sync_policy_to_pods(pol_record: dict):
        for app_ in pqc_apps:
            app_["verifier"].state = dict(pol_record)

    try:
        async with ClientSession() as http:
            # Verify 6-policy PQC catalog
            async with http.get(f"{u_control}/qc/catalog") as rc:
                assert rc.status == 200
                cat = await rc.json()
                assert len(cat["policies"]) == 6

            # Issue real ML-DSA-65 bearer token via /auth/login
            async with http.post(f"{u_control}/auth/login", json={"username": "acct-client-000"}) as rl:
                assert rl.status == 200
                login_data = await rl.json()
                assert login_data["algorithm"] == "ML-DSA-65"
                token_mldsa65 = login_data["access_token"]
            hdrs = {"Authorization": f"Bearer {token_mldsa65}"}

            # Figure 1 Call Path A: Auth Gateway -> Customer -> Account & Transaction
            async with http.get(f"{u_gw}/qg/api/customer/overview", headers=hdrs) as r_ov:
                assert r_ov.status == 200
                ov = await r_ov.json()
                assert ov["service"] == "customer-service"
                assert ov["account"]["balance"] == 10000.0
                assert len(ov["recent_transactions"]) >= 1
                sub = ov["customer_id"]

            # Figure 1 Call Path B: Auth Gateway -> Payment -> Fraud -> Audit Logs & Transaction -> Cache
            async with http.post(
                f"{u_gw}/qg/api/payments",
                headers=hdrs,
                json={"destination": "merchant-quantum-01", "amount": 450.0},
            ) as r_pay:
                assert r_pay.status == 200
                pay_res = await r_pay.json()
                assert pay_res["payment"]["status"] == "settled"

            # Figure 1 Call Path C: Auth Gateway -> Account -> Payment -> Fraud -> Audit Logs
            async with http.post(
                f"{u_gw}/qg/api/account/transfer",
                headers=hdrs,
                json={"destination": "merchant-quantum-02", "amount": 550.0},
            ) as r_at:
                assert r_at.status == 200
                at_res = await r_at.json()
                assert at_res["balance"] == 9450.0

            # Verify Audit Logs (Fraud -> Logs) and Cache (Transaction -> Cache)
            async with http.get(f"{u_gw}/qg/api/audit/logs", headers=hdrs) as r_aud:
                assert r_aud.status == 200
                aud_data = await r_aud.json()
                assert aud_data["count"] >= 2

            async with http.get(f"{u_gw}/qg/api/cache/stmt-{sub}", headers=hdrs) as r_ca:
                assert r_ca.status == 200
                ca_data = await r_ca.json()
                assert ca_data["key"] == f"stmt-{sub}"

            # Verify Dolev-Yao Privilege Separation & Three-Point Floor Enforcement
            # 1) Unauthenticated policy mutation -> HTTP 403
            async with http.post(f"{u_control}/qc/policy", json={"policy": "ML-DSA-44"}) as r_unauth:
                assert r_unauth.status == 403

            # 2) Controller key attempting to lower admin floor -> HTTP 403
            async with http.post(
                f"{u_control}/qc/floor",
                headers={"X-Controller-Key": ctrl_key},
                json={"floor": 1},
            ) as r_priv:
                assert r_priv.status == 403

            # 3) Administrator elevates floor to NIST Category 3 ('sensitive')
            async with http.post(
                f"{u_control}/qc/floor",
                headers={"X-Admin-Key": admin_key},
                json={"floor": 3, "policy": "ML-DSA-65"},
            ) as r_fl:
                assert r_fl.status == 200
                pol_fl3 = await r_fl.json()
                sync_policy_to_pods(pol_fl3)

            # 4) Controller attempting below-floor policy switch (ML-DSA-44, Cat 2 < 3) -> HTTP 409
            async with http.post(
                f"{u_control}/qc/policy",
                headers={"X-Controller-Key": ctrl_key},
                json={"policy": "ML-DSA-44"},
            ) as r_409:
                assert r_409.status == 409

            # 5) Forged PQC signature -> HTTP 401
            bad_tokens = json.loads((REPO_ROOT / "keys" / "bad_tokens.json").read_text())
            async with http.get(
                f"{u_gw}/qg/api/accounts",
                headers={"Authorization": f"Bearer {bad_tokens['ML-DSA-65'][0]}"},
            ) as r_bad:
                assert r_bad.status == 401

            # 6) Cryptographically valid below-floor downgrade token (SLH-DSA-128s, Cat 1 < 3) -> HTTP 401
            valid_tokens = json.loads((REPO_ROOT / "keys" / "tokens.json").read_text())
            async with http.get(
                f"{u_gw}/qg/api/accounts",
                headers={"Authorization": f"Bearer {valid_tokens['SLH-DSA-128s'][0]}"},
            ) as r_down:
                assert r_down.status == 401

            # 7) Live policy switch ML-DSA-65 -> ML-DSA-87 preserves zero drops during 5.0 s grace window
            async with http.post(
                f"{u_control}/qc/policy",
                headers={"X-Controller-Key": ctrl_key},
                json={"policy": "ML-DSA-87"},
            ) as r_sw:
                assert r_sw.status == 200
                pol_sw = await r_sw.json()
                assert pol_sw["active"] == "ML-DSA-87"
                assert pol_sw["previous"] == "ML-DSA-65"
                sync_policy_to_pods(pol_sw)

            # Both in-flight ML-DSA-65 token (grace window) and new ML-DSA-87 token succeed!
            async with http.get(f"{u_gw}/qg/api/customer/profile", headers=hdrs) as r_grace:
                assert r_grace.status == 200
            async with http.get(
                f"{u_gw}/qg/api/customer/profile",
                headers={"Authorization": f"Bearer {valid_tokens['ML-DSA-87'][0]}"},
            ) as r_new:
                assert r_new.status == 200

            # 8) Switch to hash-based SLH-DSA-256s (39.9 KB header, 28 Ethernet frames) and traverse multi-hop overview
            async with http.post(
                f"{u_control}/qc/policy",
                headers={"X-Controller-Key": ctrl_key},
                json={"policy": "SLH-DSA-256s"},
            ) as r_slh:
                assert r_slh.status == 200
                sync_policy_to_pods(await r_slh.json())

            async with http.get(
                f"{u_gw}/qg/api/customer/overview",
                headers={"Authorization": f"Bearer {valid_tokens['SLH-DSA-256s'][0]}"},
            ) as r_slh_ov:
                assert r_slh_ov.status == 200

            # 8) Verify Prometheus /metrics exposition across all 8 services
            for srv in all_servers:
                u = str(srv.make_url("")).rstrip("/")
                async with http.get(f"{u}/metrics") as rm:
                    assert rm.status == 200
                    text = await rm.text()
                    assert "# TYPE qumara_" in text
    finally:
        for srv in all_servers:
            await srv.close()
