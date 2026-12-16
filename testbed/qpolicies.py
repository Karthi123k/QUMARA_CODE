"""Shared definitions of the QuMARA authentication policy repository (Revision 3.1).

The six policies map to liboqs 0.14 signature mechanisms. ML-DSA parameter sets
follow FIPS 204. The hash-based policies use liboqs' SPHINCS+-SHA2-*s-simple
mechanisms, the round-3 SPHINCS+ submission from which FIPS 205 (SLH-DSA) was
derived; they are labelled SLH-DSA-*s in the manuscript with this caveat stated.
NIST security categories are the ones defined by FIPS 204 / FIPS 205.
"""

POLICIES = [
    # label,           liboqs mechanism,               NIST category
    ("ML-DSA-44",   "ML-DSA-44",                     2),
    ("ML-DSA-65",   "ML-DSA-65",                     3),
    ("ML-DSA-87",   "ML-DSA-87",                     5),
    ("SLH-DSA-128s", "SPHINCS+-SHA2-128s-simple",    1),
    ("SLH-DSA-192s", "SPHINCS+-SHA2-192s-simple",    3),
    ("SLH-DSA-256s", "SPHINCS+-SHA2-256s-simple",    5),
]

LABELS = [p[0] for p in POLICIES]
MECH = {p[0]: p[1] for p in POLICIES}
CATEGORY = {p[0]: p[2] for p in POLICIES}
INDEX = {p[0]: i for i, p in enumerate(POLICIES)}
N_POLICIES = len(POLICIES)
