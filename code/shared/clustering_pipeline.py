"""Complete-linkage cosine hierarchical clustering for plot_text embeddings."""

from __future__ import annotations

import numpy as np

from metrics_core import l2_normalize


def complete_linkage_cosine_clusters(vectors: np.ndarray, threshold: float) -> list[int]:
    """Cluster normalized vectors using complete-linkage cosine distance <= threshold."""
    x = l2_normalize(vectors)
    n = x.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    dist = np.clip(1.0 - (x @ x.T), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    clusters: list[list[int]] = [[i] for i in range(n)]
    active = list(range(n))
    # Maintain pairwise complete-linkage distances in a dict keyed by sorted cluster index pair
    c_dist = dist.copy()

    while len(active) > 1:
        best_d = float("inf")
        best_pair = (-1, -1)
        for idx_i in range(len(active)):
            ci = active[idx_i]
            for idx_j in range(idx_i + 1, len(active)):
                cj = active[idx_j]
                d = float(c_dist[ci, cj])
                if d < best_d:
                    best_d = d
                    best_pair = (ci, cj)
        if best_d > threshold:
            break
        ci, cj = best_pair
        clusters[ci].extend(clusters[cj])
        clusters[cj] = []
        active.remove(cj)
        for ck in active:
            if ck != ci:
                new_d = max(float(c_dist[ci, ck]), float(c_dist[cj, ck]))
                c_dist[ci, ck] = new_d
                c_dist[ck, ci] = new_d

    labels = [-1] * n
    for cid, members in enumerate(c for c in clusters if c):
        for m in members:
            labels[m] = cid
    return labels
