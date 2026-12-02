"""Core metrics and stratified bootstrap for Paper 1 (Genre) and Paper 2 (Cultural Convergence)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D array."""
    arr = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def cell_mean_cosine_distance(
    vectors: np.ndarray,
    story_ids: Sequence[str] | None = None,
) -> float:
    """Mean pairwise cosine distance within a cell, excluding same-story_id pairs when provided."""
    x = l2_normalize(vectors)
    n = x.shape[0]
    if n < 2:
        return 0.0
    sim = np.clip(x @ x.T, -1.0, 1.0)
    dist = 1.0 - sim
    iu, ju = np.triu_indices(n, k=1)
    if story_ids is not None:
        mask = np.array([story_ids[i] != story_ids[j] for i, j in zip(iu, ju)], dtype=bool)
        if not np.any(mask):
            return 0.0
        return float(np.mean(dist[iu[mask], ju[mask]]))
    return float(np.mean(dist[iu, ju]))


def vendi_score(vectors: np.ndarray) -> float:
    """Vendi Score (Friedman & Dieng, 2023) using cosine similarity matrix K/n."""
    x = l2_normalize(vectors)
    n = x.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    k_mat = np.clip(x @ x.T, -1.0, 1.0) / float(n)
    eigvals = np.linalg.eigvalsh(k_mat)
    eigvals = eigvals[eigvals > 1e-12]
    entropy = -float(np.sum(eigvals * np.log(eigvals)))
    return float(math.exp(entropy))


def n_eff_clusters(cluster_labels: Sequence[int | str]) -> float:
    """Bias-corrected effective number of plot clusters N_eff (Chao-Shen style)."""
    n = len(cluster_labels)
    if n == 0:
        return 0.0
    counts = Counter(cluster_labels)
    k = len(counts)
    if k <= 1:
        return 1.0
    entropy = 0.0
    for c in counts.values():
        p = c / n
        entropy -= p * math.log(p)
    return float(math.exp(entropy + (k - 1) / (2.0 * n)))


def shannon_entropy(labels: Sequence[str]) -> float:
    """Shannon entropy (natural log) of a categorical label sequence."""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return float(-sum((c / n) * math.log(c / n) for c in counts.values() if c > 0))


def jaccard_distance(set_a: Iterable[str], set_b: Iterable[str]) -> float:
    """Jaccard distance 1 - |A & B| / |A | B|, returning 0.0 if both sets are empty."""
    a = {s.strip().lower() for s in set_a if s and s.strip()}
    b = {s.strip().lower() for s in set_b if s and s.strip()}
    if not a and not b:
        return 0.0
    union = a | b
    return float(1.0 - len(a & b) / len(union))


def cross_model_mean_cosine_distance(vectors_a: np.ndarray, vectors_b: np.ndarray) -> float:
    """Mean cosine distance across all |A| * |B| cross-model pairs."""
    xa = l2_normalize(vectors_a)
    xb = l2_normalize(vectors_b)
    sim = np.clip(xa @ xb.T, -1.0, 1.0)
    return float(np.mean(1.0 - sim))


def compute_cm_cosine(
    vectors_a: np.ndarray,
    vectors_b: np.ndarray,
    ids_a: Sequence[str] | None = None,
    ids_b: Sequence[str] | None = None,
) -> float:
    """Cross-model gap CM_ab = D_cross(a, b) - 0.5 * (D(a) + D(b))."""
    d_cross = cross_model_mean_cosine_distance(vectors_a, vectors_b)
    d_a = cell_mean_cosine_distance(vectors_a, story_ids=ids_a)
    d_b = cell_mean_cosine_distance(vectors_b, story_ids=ids_b)
    return float(d_cross - 0.5 * (d_a + d_b))


def compute_genre_delta(
    cell_values: dict[tuple[str, str, str, str], float],
    model: str,
    setting: str,
    genre: str,
    wordings: Sequence[str] = ("A", "B", "C"),
) -> float:
    """Paper 1 genre effect Delta_g(m, s) = mean_w [M(m, s, g, w) - M(m, s, OPEN, w)]."""
    diffs = [
        cell_values[(model, setting, genre, w)] - cell_values[(model, setting, "OPEN", w)]
        for w in wordings
    ]
    return float(sum(diffs) / len(diffs))


def compute_country_difference_b(
    delta_by_setting: dict[str, float],
    setting: str,
) -> float:
    """Paper 1 country contrast B_g(m, s) = Delta_g(m, s) - Delta_g(m, NONE)."""
    return float(delta_by_setting[setting] - delta_by_setting["NONE"])


def stratified_bootstrap_ci(
    cell_items: dict[tuple[str, str, str, str], list[int]],
    stat_fn: Callable[[dict[tuple[str, str, str, str], list[int]]], float],
    n_resamples: int = 5000,
    seed: int = 20261126,
) -> tuple[float, float, float]:
    """Stratified bootstrap within each (model, setting, genre, wording) cell."""
    point = float(stat_fn(cell_items))
    rng = np.random.default_rng(seed)
    keys = sorted(cell_items.keys())
    samples = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        resampled: dict[tuple[str, str, str, str], list[int]] = {}
        for k in keys:
            items = cell_items[k]
            n = len(items)
            idx = rng.integers(0, n, size=n)
            resampled[k] = [items[i] for i in idx]
        samples[b] = stat_fn(resampled)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return point, float(lo), float(hi)
