"""Tie-aware ranking metrics and bootstrap inference.

Ties are common (e.g. exact-overlap baselines give identical scores to every
disease sharing the same number of matched terms). Reporting the optimistic
rank would flatter such methods, so every metric is the *expectation under
uniformly random tie-breaking*: with ``g`` diseases scoring strictly higher
than the target and ``e`` others tied with it,

    E[rank]      = g + 1 + e/2
    P(rank <= k) = clip((k - g) / (e + 1), 0, 1)
    E[1/rank]    = (H(g + e + 1) - H(g)) / (e + 1)
"""

from __future__ import annotations

import numpy as np
from scipy.special import digamma

KS = (1, 3, 5, 10)


def harmonic(n):
    n = np.asarray(n, dtype=np.float64)
    return digamma(n + 1) + np.euler_gamma


def rank_counts(scores: np.ndarray, target: int, rtol: float = 1e-9, atol: float = 1e-12) -> tuple[int, int]:
    st = scores[target]
    tol = atol + rtol * abs(st)
    greater = int(np.count_nonzero(scores > st + tol))
    ties = int(np.count_nonzero(np.abs(scores - st) <= tol)) - 1
    return greater, ties


def expected_rank(g, e):
    return np.asarray(g) + 1 + np.asarray(e) / 2


def topk_prob(g, e, k: int):
    g, e = np.asarray(g, dtype=float), np.asarray(e, dtype=float)
    return np.clip((k - g) / (e + 1), 0.0, 1.0)


def expected_rr(g, e):
    g, e = np.asarray(g, dtype=float), np.asarray(e, dtype=float)
    return (harmonic(g + e + 1) - harmonic(g)) / (e + 1)


def per_case_metrics(g, e, ks=KS) -> dict[str, np.ndarray]:
    out = {f"top{k}": topk_prob(g, e, k) for k in ks}
    out["rr"] = expected_rr(g, e)
    out["rank"] = expected_rank(g, e)
    return out


# ---------------------------------------------------------------------- bootstrap
def _cluster_weights(groups: np.ndarray | None, n: int, n_boot: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Return (cluster index per case, bootstrap multiplicity matrix n_boot x n_clusters)."""
    if groups is None:
        cid = np.arange(n)
    else:
        _, cid = np.unique(np.asarray(groups), return_inverse=True)
    n_c = cid.max() + 1
    w = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=n_boot).astype(np.float64)
    return cid, w


def bootstrap_mean_ci(values: np.ndarray, groups=None, n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = 0) -> tuple[float, float, float]:
    """Mean with a percentile (cluster) bootstrap CI. Clusters are resampled whole."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    cid, w = _cluster_weights(groups, len(values), n_boot, rng)
    sums = np.bincount(cid, weights=values)
    counts = np.bincount(cid).astype(np.float64)
    stats = (w @ sums) / (w @ counts)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, groups=None, n_boot: int = 2000,
                          alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Mean of (a - b) over the same cases with a cluster-bootstrap CI and two-sided p-value."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    cid, w = _cluster_weights(groups, len(d), n_boot, rng)
    sums = np.bincount(cid, weights=d)
    counts = np.bincount(cid).astype(np.float64)
    stats = (w @ sums) / (w @ counts)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    # p-value: proportion of bootstrap replicates on the other side of zero (x2), floored at 1/n_boot
    p = 2 * min((stats <= 0).mean(), (stats >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": float(max(min(p, 1.0), 1.0 / n_boot))}
