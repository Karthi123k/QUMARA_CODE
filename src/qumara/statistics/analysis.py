"""Statistical Inference Utilities (Section 4.5, Tables 11-13).

Implements Welch's heteroscedastic one-way ANOVA, Holm-Bonferroni step-down family-wise
error correction, bias-corrected Hedges' g with 10,000-resample percentile bootstrap 95% CIs,
and Student-t 95% confidence intervals over independent training seeds (n = 10) and paired
live Kubernetes runs (n = 5).
"""
from __future__ import annotations

import math
import numpy as np
from scipy import stats


def welch_anova(groups: list[np.ndarray | list[float]]) -> dict[str, float]:
    """Exact Welch (1951) one-way ANOVA F-test across k groups without homoscedasticity assumption."""
    valid = [np.asarray(g, dtype=float) for g in groups if np.std(g, ddof=1) > 1e-11]
    k = len(valid)
    if k < 2:
        return {"F": float("nan"), "df1": float(k - 1), "df2": float("nan"), "p": float("nan"), "k_used": float(k)}
    ns = np.array([len(g) for g in valid], dtype=float)
    means = np.array([np.mean(g) for g in valid], dtype=float)
    vars_ = np.array([np.var(g, ddof=1) for g in valid], dtype=float)
    ws = ns / vars_
    w_sum = np.sum(ws)
    x_bar = np.sum(ws * means) / w_sum
    num = np.sum(ws * (means - x_bar) ** 2) / (k - 1)
    lam = np.sum(((1.0 - ws / w_sum) ** 2) / (ns - 1.0))
    den = 1.0 + (2.0 * (k - 2.0) / (k ** 2 - 1.0)) * lam
    F = float(num / den)
    df1 = float(k - 1)
    df2 = float((k ** 2 - 1.0) / (3.0 * lam)) if lam > 0 else float("inf")
    p = float(stats.f.sf(F, df1, df2))
    return {"F": F, "df1": df1, "df2": df2, "p": p, "k_used": float(k)}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error adjusted p-values preserving original order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        if math.isnan(p):
            adj[idx] = float("nan")
        else:
            val = min(1.0, p * (m - rank))
            running_max = max(running_max, val)
            adj[idx] = running_max
    return adj.tolist()


def effect_size_hedges_g(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    n_boot: int = 10000,
    seed: int = 12345,
) -> dict[str, float]:
    """Compute Cohen's d, small-sample bias-corrected Hedges' g, pooled SD, and 95% bootstrap CI."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n1, n2 = len(x_arr), len(y_arr)
    v1, v2 = np.var(x_arr, ddof=1), np.var(y_arr, ddof=1)
    df = n1 + n2 - 2
    s_pool = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / df)
    diff = float(np.mean(x_arr) - np.mean(y_arr))
    if s_pool < 1e-12:
        if abs(diff) < 1e-12:
            return {"diff": 0.0, "s_pool": 0.0, "cohen_d": 0.0, "hedges_g": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
        inf_val = float("inf") if diff > 0 else float("-inf")
        return {"diff": diff, "s_pool": 0.0, "cohen_d": inf_val, "hedges_g": inf_val, "ci95_low": float("nan"), "ci95_high": float("nan")}
    J = 1.0 - 3.0 / (4.0 * df - 1.0)
    d = diff / s_pool
    g = J * d
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, n1, size=(n_boot, n1))
    iy = rng.integers(0, n2, size=(n_boot, n2))
    bx, by = x_arr[ix], y_arr[iy]
    bv1 = np.var(bx, axis=1, ddof=1)
    bv2 = np.var(by, axis=1, ddof=1)
    bsp = np.sqrt(((n1 - 1) * bv1 + (n2 - 1) * bv2) / df)
    valid = bsp > 1e-12
    if np.sum(valid) > 100:
        bg = J * (np.mean(bx[valid], axis=1) - np.mean(by[valid], axis=1)) / bsp[valid]
        lo, hi = float(np.percentile(bg, 2.5)), float(np.percentile(bg, 97.5))
    else:
        lo, hi = float("nan"), float("nan")
    return {"diff": diff, "s_pool": s_pool, "cohen_d": float(d), "hedges_g": float(g), "ci95_low": lo, "ci95_high": hi}


def ci95_t(arr: np.ndarray | list[float]) -> tuple[float, float, float]:
    """Return (mean, sample_sd, half_width_95_ci) under Student's t distribution."""
    a = np.asarray(arr, dtype=float)
    n = len(a)
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    tcrit = float(stats.t.ppf(0.975, df=max(1, n - 1))) if n > 1 else 0.0
    return float(np.mean(a)), sd, tcrit * sd / math.sqrt(max(1, n))
