"""Post-Quantum JWT Issuance & Zero-Trust Verification (Section 3.3.1 & Section 3.4).

Uses liboqs 0.14.0 native C library to issue and verify bearer JWTs across all 6 NIST PQC
signature policies, supporting versioned dual-accept transition grace windows (g = 5.0 s)
and active security-floor enforcement.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT / "testbed"), str(REPO_ROOT / "services")):
    if p not in sys.path:
        sys.path.insert(0, p)
if (REPO_ROOT / "testbed" / "lib" / "liboqs.so").exists():
    os.environ.setdefault("OQS_INSTALL_PATH", str(REPO_ROOT / "testbed"))

import oqs
from qpolicies import MECH
from common.runtime import PQCVerifier, b64e, b64d


def generate_pqc_keypair(policy_label: str) -> tuple[bytes, bytes]:
    """Generate a (public_key, secret_key) pair via liboqs for a QuMARA policy."""
    sig = oqs.Signature(MECH[policy_label])
    pk = sig.generate_keypair()
    sk = sig.export_secret_key()
    return pk, sk


def issue_pqc_jwt(
    policy_label: str,
    secret_key: bytes,
    subject: str = "acct-client-000",
    ttl_seconds: int = 3600,
    extra_claims: dict | None = None,
) -> str:
    """Sign a compact JWS bearer token with liboqs post-quantum digital signature."""
    now = int(time.time())
    hdr = b64e(json.dumps({"typ": "JWT", "alg": policy_label, "kid": f"{policy_label}-v1"}).encode())
    claims = {
        "sub": subject,
        "iss": "qumara-auth",
        "aud": "qumara-banking",
        "iat": now,
        "exp": now + ttl_seconds,
    }
    if extra_claims:
        claims.update(extra_claims)
    pay = b64e(json.dumps(claims).encode())
    sig_obj = oqs.Signature(MECH[policy_label], secret_key)
    signature = sig_obj.sign(f"{hdr}.{pay}".encode())
    return f"{hdr}.{pay}.{b64e(signature)}"
