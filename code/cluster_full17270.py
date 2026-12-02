"""Full-corpus complete-linkage hierarchical clustering at frozen threshold 0.22 (plus robustness 0.25/0.30/0.35)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
EMB_PATH = ROOT / "results/full17270/embeddings/uhhlt__story-emb/plot_text.npy"
IDS_PATH = ROOT / "results/full17270/embeddings/uhhlt__story-emb/ids.json"
OUT_CSV = ROOT / "processed/clusters.csv"
OUT_SUMMARY = ROOT / "processed/clustering_summary.json"


def main() -> None:
    X = np.load(EMB_PATH).astype(np.float32)
    ids = json.loads(IDS_PATH.read_text(encoding="utf-8"))
    n = X.shape[0]
    assert len(ids) == n

    print(f"Computing {n}x{n} condensed cosine distance matrix...", flush=True)
    sim = np.clip(X @ X.T, -1.0, 1.0)
    dist_mat = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)
    condensed = squareform(dist_mat, checks=False).astype(np.float64)
    del sim, dist_mat

    print("Running complete-linkage clustering...", flush=True)
    Z = linkage(condensed, method="complete")
    del condensed

    thresholds = [0.22, 0.25, 0.30, 0.35]
    labels_by_t = {}
    summary = {"n_stories": n, "method": "complete", "metric": "cosine", "thresholds": {}}

    for t in thresholds:
        col = f"cluster_{int(round(t * 100)):03d}"
        lbls = fcluster(Z, t=t, criterion="distance").tolist()
        labels_by_t[col] = lbls
        counts = Counter(lbls)
        sizes = sorted(counts.values(), reverse=True)
        summary["thresholds"][str(t)] = {
            "column": col,
            "total_clusters": len(sizes),
            "singletons": sum(1 for s in sizes if s == 1),
            "non_singleton_clusters": sum(1 for s in sizes if s > 1),
            "largest_cluster": sizes[0],
        }
        print(f"Threshold {t}: {summary['thresholds'][str(t)]}", flush=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["story_id", "model", "country", "genre", "wording"] + list(labels_by_t.keys())
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, item in enumerate(ids):
            row = {
                "story_id": item["story_id"],
                "model": item["model"],
                "country": item["country"],
                "genre": item["genre"],
                "wording": item["wording"],
            }
            for col, lbls in labels_by_t.items():
                row[col] = lbls[i]
            w.writerow(row)

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_CSV} and {OUT_SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
