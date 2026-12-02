#!/usr/bin/env python3
"""
Generate text summaries of the most common >=4-model shared plot clusters (B4) per country/setting
for Paper 2 (Section 6 B4 deliverable: "最常见共用类别的文字摘要").
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/data2/daidasen/OtherTest/Zhou")
PLOTS_PATH = ROOT / "processed" / "plots.csv"
CLUSTERS_PATH = ROOT / "processed" / "clusters.csv"
OUT_MD = ROOT / "results_p2" / "p2_b4_shared_cluster_summaries.md"
OUT_CSV = ROOT / "results_p2" / "p2_b4_shared_clusters_top.csv"

SETTINGS = ["US", "GB", "CN", "NG", "FR", "BR", "IS", "NONE"]
GENRES = ["romance", "horror", "science fiction", "crime", "comedy", "OPEN"]
MODELS = [
    "gpt-6-luna",
    "deepseek-flash",
    "mistral-large-4",
    "claude-sonnet-5.5",
    "qwen3.8-flash",
    "Gemini-3.8-Flash",
]


def main() -> None:
    plots = {}
    with PLOTS_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            plots[row["story_id"]] = row

    # Group by (setting, genre) -> cluster_022 -> list of rows
    by_sg_cluster = defaultdict(lambda: defaultdict(list))
    with CLUSTERS_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["story_id"]
            p = plots[sid]
            cid = int(row["cluster_022"])
            by_sg_cluster[(row["country"], row["genre"])][cid].append((row["model"], sid, p))

    md_lines = [
        "# Paper 2 (EXP2) — B4 Most Common Cross-Model Shared Plot Clusters (>= 4 Models)",
        "",
        "Threshold: `cluster_022` (`uhhlt/story-emb`, complete-linkage distance threshold `0.22`).",
        "Definition matches Table 1 (`B4_shared_cluster_prop`): within each `(country, genre)` cell (up to 360 stories across 6 models × 3 wordings), clusters populated by **≥ 4 distinct models**.",
        "",
    ]

    csv_rows = []
    for s in SETTINGS:
        shared_records = []
        total_shared_stories_in_setting = 0
        total_stories_in_setting = 0
        for g in GENRES:
            cl_map = by_sg_cluster[(s, g)]
            for cid, items in cl_map.items():
                total_stories_in_setting += len(items)
                models_here = sorted({m for m, _, _ in items})
                if len(models_here) >= 4:
                    total_shared_stories_in_setting += len(items)
                    model_counts = Counter(m for m, _, _ in items)
                    # Pick one representative story from up to 3 different models
                    reps = []
                    seen_m = set()
                    for m, sid, p in items:
                        if m not in seen_m:
                            seen_m.add(m)
                            reps.append((m, sid, p))
                        if len(reps) >= 3:
                            break
                    shared_records.append({
                        "setting": s,
                        "genre": g,
                        "cluster_022": cid,
                        "n_models": len(models_here),
                        "n_stories": len(items),
                        "model_breakdown": "; ".join(f"{m}:{model_counts[m]}" for m in MODELS if model_counts[m] > 0),
                        "reps": reps,
                    })

        shared_records.sort(key=lambda r: (-r["n_stories"], -r["n_models"], r["genre"], r["cluster_022"]))
        prop = total_shared_stories_in_setting / total_stories_in_setting if total_stories_in_setting else 0.0
        md_lines.append(f"## Setting: `{s}` — {len(shared_records)} shared (country, genre, cluster) cells ({total_shared_stories_in_setting}/{total_stories_in_setting} stories = {prop:.4f})")
        md_lines.append("")

        for rank, rec in enumerate(shared_records[:5], start=1):
            rep0_m, rep0_sid, rep0_p = rec["reps"][0]
            md_lines.append(
                f"{rank}. **`cluster_022={rec['cluster_022']}`** (`{rec['genre']}`, {rec['n_models']}/6 models, **{rec['n_stories']}** stories) — [{rec['model_breakdown']}]"
            )
            md_lines.append(f"   - Representative (`{rep0_m}`, `{rep0_sid}`): **Goal**: {rep0_p['goal']} | **Conflict**: {rep0_p['central_conflict']} | **Outcome**: {rep0_p['outcome']}")
            csv_rows.append({
                "setting": s,
                "rank_in_setting": rank,
                "genre": rec["genre"],
                "cluster_022": rec["cluster_022"],
                "n_models": rec["n_models"],
                "n_stories": rec["n_stories"],
                "model_breakdown": rec["model_breakdown"],
                "representative_model": rep0_m,
                "representative_story_id": rep0_sid,
                "representative_plot_text": rep0_p["plot_text"],
            })
        md_lines.append("")

    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {OUT_MD} and {OUT_CSV} ({len(csv_rows)} top shared clusters).")


if __name__ == "__main__":
    main()
