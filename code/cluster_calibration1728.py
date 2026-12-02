"""Complete-linkage hierarchical clustering on uhhlt/story-emb plot_text embeddings.

Outputs results/calibration1728/clustering_candidates.json and .md
for 3 candidate cosine distance thresholds so the teacher can select the main threshold.
Does NOT compute any Paper 1 or Paper 2 main comparisons (no genre/model/country deltas).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
EMB_PATH = ROOT / "results/calibration1728/embeddings/uhhlt__story-emb/plot_text.npy"
IDS_PATH = ROOT / "results/calibration1728/embeddings/uhhlt__story-emb/ids.json"
PLOTS_CSV = ROOT / "results/calibration1728/extraction_kimi_k3/plots.csv"
OUT_DIR = ROOT / "results/calibration1728"


def choose_thresholds(dists: np.ndarray) -> list[float]:
    """Pick 3 candidate cosine distance thresholds from [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    based on where non-trivial clustering occurs, defaulting to [0.25, 0.30, 0.35] if reasonable."""
    p50 = float(np.median(dists))
    p05 = float(np.percentile(dists, 5))
    # Default candidate grid
    if p05 > 0.35:
        # Distances are relatively large; shift grid up so we don't get all singletons
        cands = [round(p05, 2), round((p05 + p50) / 2, 2), round(p50, 2)]
        return sorted(set(cands))
    if p50 < 0.25:
        return [0.15, 0.20, 0.25]
    return [0.25, 0.30, 0.35]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--thresholds", type=float, nargs=3, default=None)
    args = p.parse_args()

    X = np.load(EMB_PATH).astype(np.float64)
    ids = json.loads(IDS_PATH.read_text(encoding="utf-8"))
    with PLOTS_CSV.open(encoding="utf-8") as f:
        plots_by_code = {r["code"]: r for r in csv.DictReader(f)}

    n = X.shape[0]
    assert len(ids) == n

    # Pairwise cosine distance (vectors are already L2-normalized)
    sim = np.clip(X @ X.T, -1.0, 1.0)
    dist_mat = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)
    condensed = squareform(dist_mat, checks=False)

    quantiles = {
        "min": float(np.min(condensed)),
        "p01": float(np.percentile(condensed, 1)),
        "p05": float(np.percentile(condensed, 5)),
        "p10": float(np.percentile(condensed, 10)),
        "p25": float(np.percentile(condensed, 25)),
        "p50": float(np.percentile(condensed, 50)),
        "p75": float(np.percentile(condensed, 75)),
        "p90": float(np.percentile(condensed, 90)),
        "p95": float(np.percentile(condensed, 95)),
        "p99": float(np.percentile(condensed, 99)),
        "max": float(np.max(condensed)),
    }

    Z = linkage(condensed, method="complete")
    thresholds = args.thresholds if args.thresholds else choose_thresholds(condensed)

    # Also test standard grid if choose_thresholds shifted, just for reference in JSON
    candidates_out = []
    for t in thresholds:
        labels = fcluster(Z, t=t, criterion="distance")
        clusters = defaultdict(list)
        for idx, cid in enumerate(labels):
            clusters[int(cid)].append(ids[idx])

        sizes = sorted([len(v) for v in clusters.values()], reverse=True)
        singletons = sum(1 for s in sizes if s == 1)
        non_singleton_sizes = [s for s in sizes if s > 1]

        # Select up to 5 representative clusters (largest / medium multi-story clusters)
        sorted_clusters = sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        sample_clusters = []
        for cid, members in sorted_clusters[:5]:
            sample_members = []
            for m in members[:3]:
                pr = plots_by_code[m["code"]]
                sample_members.append({
                    "code": m["code"],
                    "story_id": m["story_id"],
                    "plot_text": pr["plot_text"],
                })
            sample_clusters.append({
                "cluster_id": cid,
                "size": len(members),
                "sample_stories": sample_members,
            })

        candidates_out.append({
            "cosine_distance_threshold": t,
            "total_clusters": len(clusters),
            "singleton_clusters": singletons,
            "non_singleton_clusters": len(non_singleton_sizes),
            "largest_cluster_size": sizes[0] if sizes else 0,
            "top_10_cluster_sizes": sizes[:10],
            "mean_non_singleton_size": round(float(np.mean(non_singleton_sizes)), 2) if non_singleton_sizes else 0.0,
            "sample_clusters": sample_clusters,
        })

    result = {
        "embedding_model": "uhhlt/story-emb",
        "text_field": "plot_text",
        "linkage_method": "complete",
        "distance_metric": "cosine",
        "story_count": n,
        "embedding_dim": int(X.shape[1]),
        "pairwise_cosine_distance_quantiles": {k: round(v, 4) for k, v in quantiles.items()},
        "candidate_thresholds": candidates_out,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "clustering_candidates.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build Markdown report
    lines = [
        "# Calibration1728 Complete-Linkage Hierarchical Clustering Candidates",
        "",
        f"- **Stories**: {n}",
        f"- **Embedding**: `uhhlt/story-emb` (`plot_text`, dim={X.shape[1]}, L2-normalized)",
        "- **Method**: Complete-linkage hierarchical clustering (`scipy.cluster.hierarchy.linkage(..., method='complete')`), cosine distance",
        "",
        "## Pairwise Cosine Distance Quantiles",
        "",
        "| Min | P01 | P05 | P10 | P25 | P50 | P75 | P90 | P95 | P99 | Max |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| " + " | ".join(f"{quantiles[k]:.4f}" for k in ["min", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"]) + " |",
        "",
        "## Candidate Threshold Summary",
        "",
        "| Threshold | Total Clusters | Singletons | Non-Singleton Clusters | Largest Cluster | Mean Non-Singleton Size |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for c in candidates_out:
        lines.append(
            f"| {c['cosine_distance_threshold']:.2f} | {c['total_clusters']} | {c['singleton_clusters']} | "
            f"{c['non_singleton_clusters']} | {c['largest_cluster_size']} | {c['mean_non_singleton_size']:.2f} |"
        )

    for c in candidates_out:
        lines.extend([
            "",
            f"## Threshold = {c['cosine_distance_threshold']:.2f} ({c['total_clusters']} clusters)",
            "",
            f"Top 10 cluster sizes: `{c['top_10_cluster_sizes']}`",
            "",
        ])
        for sc in c["sample_clusters"]:
            lines.append(f"### Cluster {sc['cluster_id']} (size = {sc['size']})")
            lines.append("")
            for st in sc["sample_stories"]:
                lines.append(f"- **{st['code']}** (`{st['story_id']}`): {st['plot_text']}")
            lines.append("")

    md_path = OUT_DIR / "clustering_candidates.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
