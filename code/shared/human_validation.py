"""Human validation metrics (Section 7): agreement, kappa, Krippendorff alpha, Spearman, block bootstrap."""

from __future__ import annotations

from collections import Counter
from typing import Callable, Sequence

import numpy as np


def raw_agreement(r1: Sequence[int | str], r2: Sequence[int | str]) -> float:
    """Exact agreement rate between two raters."""
    if len(r1) != len(r2) or len(r1) == 0:
        raise ValueError("Rater sequences must be non-empty and of equal length.")
    return float(sum(a == b for a, b in zip(r1, r2)) / len(r1))


def cohen_kappa(r1: Sequence[int | str], r2: Sequence[int | str]) -> float:
    """Unweighted Cohen's kappa for categorical labels."""
    n = len(r1)
    if n == 0 or n != len(r2):
        raise ValueError("Rater sequences must be non-empty and of equal length.")
    p_o = raw_agreement(r1, r2)
    c1 = Counter(r1)
    c2 = Counter(r2)
    cats = set(c1.keys()) | set(c2.keys())
    p_e = sum((c1[c] / n) * (c2[c] / n) for c in cats)
    if p_e == 1.0:
        return 1.0
    return float((p_o - p_e) / (1.0 - p_e))


def quadratic_weighted_kappa(
    r1: Sequence[int],
    r2: Sequence[int],
    min_rating: int = 0,
    max_rating: int = 3,
) -> float:
    """Quadratic weighted kappa for ordinal 0..3 ratings."""
    n = len(r1)
    if n == 0 or n != len(r2):
        raise ValueError("Rater sequences must be non-empty and of equal length.")
    k = max_rating - min_rating + 1
    obs = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(r1, r2):
        obs[a - min_rating, b - min_rating] += 1.0
    hist1 = obs.sum(axis=1)
    hist2 = obs.sum(axis=0)
    exp = np.outer(hist1, hist2) / float(n)

    idx = np.arange(k, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / float((k - 1) ** 2)
    denom = float(np.sum(weights * exp))
    if denom == 0.0:
        return 1.0
    return float(1.0 - np.sum(weights * obs) / denom)


def krippendorff_alpha_ordinal(r1: Sequence[int], r2: Sequence[int]) -> float:
    """Krippendorff's alpha (ordinal) for two raters with no missing values."""
    n = len(r1)
    if n == 0 or n != len(r2):
        raise ValueError("Rater sequences must be non-empty and of equal length.")
    all_vals = list(r1) + list(r2)
    cats = sorted(set(all_vals))
    if len(cats) <= 1:
        return 1.0
    freqs = Counter(all_vals)
    total = float(2 * n)
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    m = len(cats)

    n_vec = np.array([freqs[c] for c in cats], dtype=np.float64)
    delta2 = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            span = float(np.sum(n_vec[i : j + 1])) - 0.5 * (n_vec[i] + n_vec[j])
            val = span * span
            delta2[i, j] = val
            delta2[j, i] = val

    d_o = 0.0
    for a, b in zip(r1, r2):
        d_o += delta2[cat_to_idx[a], cat_to_idx[b]]
    d_o /= float(n)

    d_e = 0.0
    for i in range(m):
        for j in range(m):
            d_e += n_vec[i] * n_vec[j] * delta2[i, j]
    d_e /= total * (total - 1.0)
    if d_e == 0.0:
        return 1.0
    return float(1.0 - d_o / d_e)


def _average_ranks(values: Sequence[float]) -> np.ndarray:
    """Compute average ranks (1-based) with tie handling."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation with tie handling."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Inputs must have equal length >= 2.")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rx -= np.mean(rx)
    ry -= np.mean(ry)
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def block_bootstrap_ci(
    blocks: Sequence[Sequence[int]],
    stat_fn: Callable[[list[int]], float],
    n_resamples: int = 5000,
    seed: int = 20261126,
) -> tuple[float, float, float]:
    """Bootstrap by resampling the 12 blocks with replacement."""
    all_indices = [idx for blk in blocks for idx in blk]
    point = float(stat_fn(all_indices))
    rng = np.random.default_rng(seed)
    n_blocks = len(blocks)
    samples = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx_sample = [idx for bi in chosen for idx in blocks[bi]]
        samples[b] = stat_fn(idx_sample)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return point, float(lo), float(hi)
