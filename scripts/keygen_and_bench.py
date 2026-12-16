#!/usr/bin/env python3
"""Generate liboqs 0.14 key pairs, bearer JWT tokens, corrupted forgery tokens,
and single-core signing & verification microbenchmarks for the 6 policies in Table 5.
"""
import base64
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "testbed"))
if (EXP / "testbed" / "lib" / "liboqs.so").exists():
    os.environ.setdefault("OQS_INSTALL_PATH", str(EXP / "testbed"))

import oqs
from qpolicies import POLICIES


def b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def main():
    keys_dir = EXP / "keys"
    calib_dir = EXP / "data" / "calibration"
    keys_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)

    pubkeys = {}
    tokens = {}
    bad_tokens = {}
    sign_bench = {}
    verify_bench = {}

    now = int(time.time())
    exp = now + 86400 * 365

    for label, mech, cat in POLICIES:
        with oqs.Signature(mech) as signer:
            pk = signer.generate_keypair()
            pubkeys[label] = base64.b64encode(pk).decode()
            toks, bads, sign_times = [], [], []
            for i in range(48):
                hdr = b64e(json.dumps({"typ": "JWT", "alg": label, "kid": f"{label}-v1"}).encode())
                pay = b64e(json.dumps({
                    "sub": f"acct-client-{i:03d}",
                    "iss": "qumara-auth",
                    "aud": "qumara-banking",
                    "iat": now,
                    "exp": exp,
                }).encode())
                msg = f"{hdr}.{pay}".encode()
                t0 = time.perf_counter()
                sig = signer.sign(msg)
                sign_times.append((time.perf_counter() - t0) * 1000.0)
                toks.append(f"{hdr}.{pay}.{b64e(sig)}")
                bad_sig = bytearray(sig)
                bad_sig[len(bad_sig) // 2] ^= 0xFF
                bads.append(f"{hdr}.{pay}.{b64e(bytes(bad_sig))}")

            tokens[label] = toks
            bad_tokens[label] = bads
            sign_bench[label] = {
                "sign_ms_mean": float(np.mean(sign_times)),
                "n": len(sign_times),
                "signature_bytes": len(sig),
                "public_key_bytes": len(pk),
                "token_bytes": len(toks[0]),
                "category": cat,
                "mechanism": mech,
            }

            # 2,000-iteration verification microbenchmark (after 50 warm-up iterations)
            hdr0, pay0, sig0_b64 = toks[0].split(".")
            msg0 = f"{hdr0}.{pay0}".encode()
            sig0 = base64.urlsafe_b64decode(sig0_b64 + "=" * (-len(sig0_b64) % 4))
            for _ in range(50):
                signer.verify(msg0, sig0, pk)
            v_times = []
            for _ in range(2000):
                t0 = time.perf_counter()
                ok = signer.verify(msg0, sig0, pk)
                v_times.append((time.perf_counter() - t0) * 1000.0)
                assert ok
            verify_bench[label] = {
                "mechanism": mech,
                "category": cat,
                "n": 2000,
                "verify_ms_mean": float(np.mean(v_times)),
                "verify_ms_median": float(np.median(v_times)),
                "verify_ms_p95": float(np.percentile(v_times, 95)),
                "verify_ms_sd": float(np.std(v_times, ddof=1)),
            }
            print(f"{label:14s} sig={len(sig):5d}B tok={len(toks[0])+7:5d}B verify_med={verify_bench[label]['verify_ms_median']*1000:.1f}us")

    (keys_dir / "public_keys.json").write_text(json.dumps(pubkeys, indent=1))
    (keys_dir / "tokens.json").write_text(json.dumps(tokens))
    (keys_dir / "bad_tokens.json").write_text(json.dumps(bad_tokens))
    (keys_dir / "sign_bench.json").write_text(json.dumps(sign_bench, indent=1))
    (calib_dir / "verify_bench.json").write_text(json.dumps(verify_bench, indent=1))


if __name__ == "__main__":
    main()
