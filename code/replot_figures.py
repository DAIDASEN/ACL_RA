#!/usr/bin/env python3
"""Re-render polished Paper 1 Fig 1 and Paper 2 Fig 1 & Fig 2 directly from final CSVs without recomputing bootstraps."""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/data2/daidasen/OtherTest/Zhou")
MODELS = ["gpt-6-luna", "deepseek-flash", "mistral-large-4", "claude-sonnet-5.5", "qwen3.8-flash", "Gemini-3.8-Flash"]
MODEL_LABELS = {
    "gpt-6-luna": "GPT-6 Luna",
    "deepseek-flash": "DeepSeek Flash",
    "mistral-large-4": "Mistral Large 4",
    "claude-sonnet-5.5": "Claude Sonnet 5.5",
    "qwen3.8-flash": "Qwen 3.8 Flash",
    "Gemini-3.8-Flash": "Gemini 3.8 Flash",
}
SHORT_LABELS = ["GPT-6", "DeepSeek", "Mistral", "Claude", "Qwen", "Gemini"]
GENRES = ["romance", "horror", "science fiction", "crime", "comedy"]
GENRE_SHORT = {"romance": "Romance", "horror": "Horror", "science fiction": "Sci-Fi", "crime": "Crime", "comedy": "Comedy"}
SETTINGS = ["US", "GB", "CN", "NG", "FR", "BR", "IS", "NONE"]


def replot_p1_fig1() -> None:
    rows = list(csv.DictReader((ROOT / "results_p1/p1_table2_delta_genre_by_model.csv").open(encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    offsets = np.linspace(-0.28, 0.28, len(MODELS))
    for mi, m in enumerate(MODELS):
        xs = np.arange(len(GENRES)) + offsets[mi]
        sub = [next(r for r in rows if r["genre"] == g and r["model"] == m) for g in GENRES]
        ys = [float(r["delta_D"]) for r in sub]
        yerr_lo = [float(r["delta_D"]) - float(r["D_ci_lo"]) for r in sub]
        yerr_hi = [float(r["D_ci_hi"]) - float(r["delta_D"]) for r in sub]
        ax.errorbar(
            xs, ys, yerr=[yerr_lo, yerr_hi], fmt="o", capsize=3, markersize=5.5,
            color=colors[mi], label=MODEL_LABELS[m], linewidth=1.3,
        )
    ax.set_xticks(np.arange(len(GENRES)))
    ax.set_xticklabels([GENRE_SHORT[g] for g in GENRES], fontsize=11)
    ax.set_ylabel(r"Genre Effect $\Delta_g$ on Plot Distance $D$ (Genre $-$ OPEN)", fontsize=11)
    ax.set_title("Paper 1: Effect of Explicit Genre Instruction on Plot Diversity (95% Stratified Bootstrap CI)", fontsize=12)
    ax.legend(frameon=True, ncol=3, loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "results_p1/p1_fig1_genre_effect.png", dpi=300, bbox_inches="tight")
    fig.savefig(ROOT / "results_p1/p1_fig1_genre_effect.pdf", bbox_inches="tight")
    plt.close(fig)


def replot_p2_figs() -> None:
    t1 = {r["setting"]: r for r in csv.DictReader((ROOT / "results_p2/p2_table1_country_summary.csv").open(encoding="utf-8"))}
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    xs = np.arange(len(SETTINGS))
    ev_y = [float(t1[s]["CM_events"]) for s in SETTINGS]
    ev_err = [
        [float(t1[s]["CM_events"]) - float(t1[s]["ev_ci_lo"]) for s in SETTINGS],
        [float(t1[s]["ev_ci_hi"]) - float(t1[s]["CM_events"]) for s in SETTINGS],
    ]
    ex_y = [float(t1[s]["CM_existents"]) for s in SETTINGS]
    ex_err = [
        [float(t1[s]["CM_existents"]) - float(t1[s]["ex_ci_lo"]) for s in SETTINGS],
        [float(t1[s]["ex_ci_hi"]) - float(t1[s]["CM_existents"]) for s in SETTINGS],
    ]
    ax.errorbar(xs - 0.14, ev_y, yerr=ev_err, fmt="o", capsize=4, markersize=6.5, color="#1f77b4", label="Events Layer (Anonymized Plot Cosine CM)")
    ax.errorbar(xs + 0.14, ex_y, yerr=ex_err, fmt="s", capsize=4, markersize=6.5, color="#d62728", label="Existents Layer (Names/Places/Items Jaccard CM)")
    ax.set_xticks(xs)
    ax.set_xticklabels(SETTINGS, fontsize=11)
    ax.set_ylabel("Cross-Model Gap CM (Smaller = Stronger Convergence)", fontsize=11)
    ax.set_title("Paper 2: Cross-Model Cultural Convergence by Setting (95% Stratified Bootstrap CI)", fontsize=12)
    ax.legend(frameon=True, loc="lower left", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "results_p2/p2_fig1_cm_by_setting.png", dpi=300, bbox_inches="tight")
    fig.savefig(ROOT / "results_p2/p2_fig1_cm_by_setting.pdf", bbox_inches="tight")
    plt.close(fig)

    b6_rows = list(csv.DictReader((ROOT / "results_p2/p2_appendix_b6_developer_region.csv").open(encoding="utf-8")))
    mat = np.zeros((len(MODELS), len(MODELS)), dtype=np.float64)
    m2idx = {m: i for i, m in enumerate(MODELS)}
    for r in b6_rows:
        for part in r["details"].split(";"):
            m = re.match(r"\s*([^ ]+) vs ([^ ]+) \([^)]+\):\s*([0-9.]+)", part)
            if m:
                i, j, val = m2idx[m.group(1)], m2idx[m.group(2)], float(m.group(3))
                mat[i, j] = val
                mat[j, i] = val

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=max(0.04, float(mat.max())))
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_xticklabels(SHORT_LABELS, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(SHORT_LABELS, fontsize=10)
    for i in range(len(MODELS)):
        for j in range(len(MODELS)):
            txt = "—" if i == j else f"{mat[i, j]:.4f}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if mat[i, j] > mat.max() * 0.6 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mean Event-Layer CM")
    ax.set_title("Paper 2: Pairwise Cross-Model Convergence (Event-Layer CM)", fontsize=11.5)
    fig.tight_layout(pad=1.2)
    fig.savefig(ROOT / "results_p2/p2_fig2_model_pair_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(ROOT / "results_p2/p2_fig2_model_pair_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    replot_p1_fig1()
    replot_p2_figs()
    print("Polished figures saved cleanly.")
