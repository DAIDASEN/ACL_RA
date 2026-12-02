"""Paper 2 (Cross-Model Cultural Convergence) complete analysis, 5000-resample bootstrap, figures, and robustness checks."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLOTS_CSV = ROOT / "processed/plots.csv"
CLUSTERS_CSV = ROOT / "processed/clusters.csv"
QUALITY_CSV = ROOT / "deliverables/01_data_repair_and_audit/quality_flags_final_20261126.csv"
CALIB_MANIFEST = ROOT / "data/calibration1728/manifest.csv"
EXT_RAW = ROOT / "processed/extraction_raw.jsonl"
EMB_MAIN_DIR = ROOT / "results/full17270/embeddings/uhhlt__story-emb"
EMB_SEC_DIR = ROOT / "results/full17270/embeddings/intfloat__e5-mistral-7b-instruct"
OUT_DIR = ROOT / "results_p2"

MODELS = [
    "gpt-6-luna",
    "deepseek-flash",
    "mistral-large-4",
    "claude-sonnet-5.5",
    "qwen3.8-flash",
    "Gemini-3.8-Flash",
]
MODEL_SHORT = {
    "gpt-6-luna": "GPT-6",
    "deepseek-flash": "DeepSeek",
    "mistral-large-4": "Mistral",
    "claude-sonnet-5.5": "Claude",
    "qwen3.8-flash": "Qwen",
    "Gemini-3.8-Flash": "Gemini",
}
DEV_REGION = {
    "gpt-6-luna": "US",
    "claude-sonnet-5.5": "US",
    "Gemini-3.8-Flash": "US",
    "deepseek-flash": "China",
    "qwen3.8-flash": "China",
    "mistral-large-4": "France",
}
SETTINGS = ["US", "GB", "CN", "NG", "FR", "BR", "IS", "NONE"]
GENRES = ["romance", "horror", "science fiction", "crime", "comedy", "OPEN"]
WORDINGS = ["A", "B", "C"]
N_BOOT = 5000
SEED = 20261126


def norm_item(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    # Lightweight singularization for plural cultural items (preserves short words)
    if len(s) > 4 and s.endswith("ies") and not s.endswith("eies"):
        s = s[:-3] + "y"
    elif len(s) > 4 and s.endswith("s") and not s.endswith(("ss", "us", "is")):
        s = s[:-1]
    return s


def jaccard_dist(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / float(len(a | b))


def make_boot_counts(cell_sizes: dict[tuple, int], n_boot: int, seed: int) -> dict[tuple, np.ndarray]:
    rng = np.random.default_rng(seed)
    counts_by_cell = {}
    for k in sorted(cell_sizes.keys()):
        n = cell_sizes[k]
        idx = rng.integers(0, n, size=(n_boot, n))
        C = np.zeros((n_boot, n), dtype=np.float64)
        for j in range(n):
            C[np.arange(n_boot), j] = (idx == j).sum(axis=1)
        counts_by_cell[k] = C
    return counts_by_cell


def boot_within_D(D: np.ndarray, C: np.ndarray) -> np.ndarray:
    n = D.shape[0]
    num = np.einsum("bi,ij,bj->b", C, D, C)
    den = float(n * n) - np.sum(C * C, axis=1)
    return np.where(den > 0, num / den, 0.0)


def boot_cross_D(D_ab: np.ndarray, C_a: np.ndarray, C_b: np.ndarray) -> np.ndarray:
    na, nb = D_ab.shape
    return np.einsum("bi,ij,bj->b", C_a, D_ab, C_b) / float(na * nb)


def point_within_D(D: np.ndarray) -> float:
    n = D.shape[0]
    return float(D.sum() / (n * (n - 1))) if n >= 2 else 0.0


def summarize_boot(pt: float, arr: np.ndarray) -> dict[str, float]:
    lo, hi = np.quantile(arr, [0.025, 0.975])
    centered = arr - np.mean(arr)
    p_val = float((np.count_nonzero(np.abs(centered) >= abs(pt)) + 1) / (len(arr) + 1))
    return {"est": float(pt), "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": p_val}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return adj


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading data for Paper 2...", flush=True)

    plots = list(csv.DictReader(PLOTS_CSV.open(encoding="utf-8")))
    clusters = {r["story_id"]: r for r in csv.DictReader(CLUSTERS_CSV.open(encoding="utf-8"))}
    qflags = {r["story_id"]: r for r in csv.DictReader(QUALITY_CSV.open(encoding="utf-8"))}
    calib_sids = {r["story_id"] for r in csv.DictReader(CALIB_MANIFEST.open(encoding="utf-8"))}

    existents_by_sid: dict[str, dict[str, list[str]]] = {}
    existents_set_by_sid: list[set[str]] = []
    with EXT_RAW.open(encoding="utf-8") as f:
        ex_map = {}
        for line in f:
            rec = json.loads(line)
            ex = rec["extraction"]["existents"]
            ex_map[rec["story_id"]] = ex
        for r in plots:
            sid = r["story_id"]
            ex = ex_map[sid]
            existents_by_sid[sid] = ex
            s_set = {norm_item(x) for lst in (ex["names"], ex["places"], ex["cultural_items"]) for x in lst if norm_item(x)}
            existents_set_by_sid.append(s_set)

    emb_main_plot = np.load(EMB_MAIN_DIR / "plot_text.npy").astype(np.float64)
    emb_sec_plot = np.load(EMB_SEC_DIR / "plot_text.npy").astype(np.float64)
    ids_emb = json.loads((EMB_MAIN_DIR / "ids.json").read_text(encoding="utf-8"))
    assert [r["story_id"] for r in plots] == [item["story_id"] for item in ids_emb]

    cells: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(plots):
        cells[(r["model"], r["country"], r["genre"], r["wording"])].append(i)

    boot_counts = make_boot_counts({k: len(v) for k, v in cells.items()}, N_BOOT, SEED)

    # Precompute within-cell D and boot_D for both Event layer and Existents layer
    print("Precomputing within-cell & cross-model matrices (Events + Existents)...", flush=True)
    p_w_ev, b_w_ev = {}, {}
    p_w_ex, b_w_ex = {}, {}

    for k, idxs in cells.items():
        X = emb_main_plot[idxs]
        D_ev = np.clip(1.0 - np.clip(X @ X.T, -1.0, 1.0), 0.0, 2.0)
        np.fill_diagonal(D_ev, 0.0)
        p_w_ev[k] = point_within_D(D_ev)
        b_w_ev[k] = boot_within_D(D_ev, boot_counts[k])

        n = len(idxs)
        D_ex = np.zeros((n, n), dtype=np.float64)
        for a in range(n):
            sa = existents_set_by_sid[idxs[a]]
            for b in range(a + 1, n):
                d = jaccard_dist(sa, existents_set_by_sid[idxs[b]])
                D_ex[a, b] = D_ex[b, a] = d
        p_w_ex[k] = point_within_D(D_ex)
        b_w_ex[k] = boot_within_D(D_ex, boot_counts[k])

    model_pairs = [(MODELS[i], MODELS[j]) for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))]

    # Compute CM per (country, genre, wording, ma, mb)
    b1_rows = []
    b2_rows = []
    # Keep aggregated arrays for B1/B2/B5/Fig2
    cm_ev_pt_by_csg = {}
    cm_ev_bo_by_csg = {}
    cm_ex_pt_by_csg = {}
    cm_ex_bo_by_csg = {}
    cm_ev_by_pair = defaultdict(list)

    for s in SETTINGS:
        for g in GENRES:
            for w in WORDINGS:
                pts_ev, bos_ev = [], []
                pts_ex, bos_ex = [], []
                for ma, mb in model_pairs:
                    ka, kb = (ma, s, g, w), (mb, s, g, w)
                    ia, ib = cells[ka], cells[kb]
                    # Events cross distance
                    D_ab_ev = np.clip(1.0 - np.clip(emb_main_plot[ia] @ emb_main_plot[ib].T, -1.0, 1.0), 0.0, 2.0)
                    dc_ev = float(np.mean(D_ab_ev))
                    cm_ev_pt = dc_ev - 0.5 * (p_w_ev[ka] + p_w_ev[kb])
                    cm_ev_bo = boot_cross_D(D_ab_ev, boot_counts[ka], boot_counts[kb]) - 0.5 * (b_w_ev[ka] + b_w_ev[kb])
                    pts_ev.append(cm_ev_pt); bos_ev.append(cm_ev_bo)
                    cm_ev_by_pair[(ma, mb)].append(cm_ev_pt)

                    # Existents cross distance
                    D_ab_ex = np.zeros((len(ia), len(ib)), dtype=np.float64)
                    for r_i, idx_a in enumerate(ia):
                        sa = existents_set_by_sid[idx_a]
                        for c_j, idx_b in enumerate(ib):
                            D_ab_ex[r_i, c_j] = jaccard_dist(sa, existents_set_by_sid[idx_b])
                    dc_ex = float(np.mean(D_ab_ex))
                    cm_ex_pt = dc_ex - 0.5 * (p_w_ex[ka] + p_w_ex[kb])
                    cm_ex_bo = boot_cross_D(D_ab_ex, boot_counts[ka], boot_counts[kb]) - 0.5 * (b_w_ex[ka] + b_w_ex[kb])
                    pts_ex.append(cm_ex_pt); bos_ex.append(cm_ex_bo)

                cm_ev_pt_by_csg[(s, g, w)] = float(np.mean(pts_ev))
                cm_ev_bo_by_csg[(s, g, w)] = np.mean(bos_ev, axis=0)
                cm_ex_pt_by_csg[(s, g, w)] = float(np.mean(pts_ex))
                cm_ex_bo_by_csg[(s, g, w)] = np.mean(bos_ex, axis=0)

            # Genre x Setting summary
            se = summarize_boot(
                float(np.mean([cm_ev_pt_by_csg[(s, g, w)] for w in WORDINGS])),
                np.mean([cm_ev_bo_by_csg[(s, g, w)] for w in WORDINGS], axis=0),
            )
            sx = summarize_boot(
                float(np.mean([cm_ex_pt_by_csg[(s, g, w)] for w in WORDINGS])),
                np.mean([cm_ex_bo_by_csg[(s, g, w)] for w in WORDINGS], axis=0),
            )
            b1_rows.append({"country": s, "genre": g, "CM_events": round(se["est"], 5), "ci_lo": round(se["ci_lo"], 5), "ci_hi": round(se["ci_hi"], 5)})
            b2_rows.append({"country": s, "genre": g, "CM_existents": round(sx["est"], 5), "ci_lo": round(sx["ci_lo"], 5), "ci_hi": round(sx["ci_hi"], 5)})

    with (OUT_DIR / "p2_cm_events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b1_rows[0].keys())); w.writeheader(); w.writerows(b1_rows)
    with (OUT_DIR / "p2_cm_existents.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b2_rows[0].keys())); w.writeheader(); w.writerows(b2_rows)

    # --- B4: Shared plot clusters (>= 4 models in each country x genre) + bootstrap CI ---
    print("Computing B4 shared plot clusters...", flush=True)
    b4_by_country = {}
    for s in SETTINGS:
        pts_b4, bos_b4 = [], []
        for g in GENRES:
            # All stories in (s, g) across 6 models and 3 wordings
            cell_keys = [(m, s, g, w) for m in MODELS for w in WORDINGS]
            # Precompute cluster_022 arrays and model indices
            model_cl_sets_boot = None
            # Point estimate: which clusters appear in >=4 models within (s, g)
            cl_to_models = defaultdict(set)
            total_n = 0
            for m in MODELS:
                for w in WORDINGS:
                    for i in cells[(m, s, g, w)]:
                        cid = int(clusters[plots[i]["story_id"]]["cluster_022"])
                        cl_to_models[cid].add(m)
                        total_n += 1
            shared_cids = {cid for cid, ms in cl_to_models.items() if len(ms) >= 4}
            in_shared = sum(
                1 for m in MODELS for w in WORDINGS for i in cells[(m, s, g, w)]
                if int(clusters[plots[i]["story_id"]]["cluster_022"]) in shared_cids
            )
            pts_b4.append(in_shared / float(total_n))

            # Bootstrap B4 keeping the observed >=4-model shared cluster set fixed (per Section 8)
            all_cids_sg = sorted(cl_to_models.keys())
            cid2col = {cid: j for j, cid in enumerate(all_cids_sg)}
            k_sg = len(all_cids_sg)
            shared_vec = np.array([1.0 if cid in shared_cids else 0.0 for cid in all_cids_sg], dtype=np.float64)
            shared_counts_b = np.zeros(N_BOOT, dtype=np.float64)
            for m in MODELS:
                for w in WORDINGS:
                    k = (m, s, g, w)
                    idxs = cells[k]
                    is_shared = np.array(
                        [1.0 if int(clusters[plots[idx]["story_id"]]["cluster_022"]) in shared_cids else 0.0 for idx in idxs],
                        dtype=np.float64,
                    )
                    shared_counts_b += boot_counts[k] @ is_shared
            bo_prop = shared_counts_b / float(total_n)
            bos_b4.append(bo_prop)

        b4_by_country[s] = summarize_boot(float(np.mean(pts_b4)), np.mean(bos_b4, axis=0))

    # --- Table 1 & B5: Country-level summary + contrasts vs NONE + Holm on 16 tests ---
    t1_rows = []
    ev_country_pt, ev_country_bo = {}, {}
    ex_country_pt, ex_country_bo = {}, {}
    pvals_16 = []
    contrast_pvals = []

    for s in SETTINGS:
        ev_pt = float(np.mean([cm_ev_pt_by_csg[(s, g, w)] for g in GENRES for w in WORDINGS]))
        ev_bo = np.mean([cm_ev_bo_by_csg[(s, g, w)] for g in GENRES for w in WORDINGS], axis=0)
        ex_pt = float(np.mean([cm_ex_pt_by_csg[(s, g, w)] for g in GENRES for w in WORDINGS]))
        ex_bo = np.mean([cm_ex_bo_by_csg[(s, g, w)] for g in GENRES for w in WORDINGS], axis=0)
        ev_country_pt[s], ev_country_bo[s] = ev_pt, ev_bo
        ex_country_pt[s], ex_country_bo[s] = ex_pt, ex_bo

    for s in SETTINGS:
        se = summarize_boot(ev_country_pt[s], ev_country_bo[s])
        sx = summarize_boot(ex_country_pt[s], ex_country_bo[s])
        sb4 = b4_by_country[s]
        pvals_16.extend([se["p_boot"], sx["p_boot"]])

        diff_ev = summarize_boot(ev_country_pt[s] - ev_country_pt["NONE"], ev_country_bo[s] - ev_country_bo["NONE"])
        diff_ex = summarize_boot(ex_country_pt[s] - ex_country_pt["NONE"], ex_country_bo[s] - ex_country_bo["NONE"])
        if s != "NONE":
            contrast_pvals.extend([diff_ev["p_boot"], diff_ex["p_boot"]])

        t1_rows.append({
            "setting": s,
            "n_stories": sum(len(cells[(m, s, g, w)]) for m in MODELS for g in GENRES for w in WORDINGS),
            "CM_events": round(se["est"], 5),
            "ev_ci_lo": round(se["ci_lo"], 5),
            "ev_ci_hi": round(se["ci_hi"], 5),
            "p_boot_ev": se["p_boot"],
            "CM_existents": round(sx["est"], 5),
            "ex_ci_lo": round(sx["ci_lo"], 5),
            "ex_ci_hi": round(sx["ci_hi"], 5),
            "p_boot_ex": sx["p_boot"],
            "B4_shared_cluster_prop": round(sb4["est"], 4),
            "B4_ci_lo": round(sb4["ci_lo"], 4),
            "B4_ci_hi": round(sb4["ci_hi"], 4),
            "diff_ev_vs_NONE": round(diff_ev["est"], 5),
            "diff_ev_ci_lo": round(diff_ev["ci_lo"], 5),
            "diff_ev_ci_hi": round(diff_ev["ci_hi"], 5),
            "diff_ex_vs_NONE": round(diff_ex["est"], 5),
            "diff_ex_ci_lo": round(diff_ex["ci_lo"], 5),
            "diff_ex_ci_hi": round(diff_ex["ci_hi"], 5),
            "diff_ev_p_boot": diff_ev["p_boot"] if s != "NONE" else None,
            "diff_ex_p_boot": diff_ex["p_boot"] if s != "NONE" else None,
        })

    holm16 = holm_adjust(pvals_16)
    # The seven country-versus-NONE contrasts in each of two layers form a
    # separate 14-test family; NONE versus itself is not a hypothesis test.
    holm_contrast = iter(holm_adjust(contrast_pvals))
    for idx, row in enumerate(t1_rows):
        row["p_holm_ev"] = round(holm16[2 * idx], 6)  # CM versus zero
        row["p_holm_ex"] = round(holm16[2 * idx + 1], 6)  # CM versus zero
        row["diff_ev_p_holm"] = round(next(holm_contrast), 6) if row["setting"] != "NONE" else None
        row["diff_ex_p_holm"] = round(next(holm_contrast), 6) if row["setting"] != "NONE" else None

    with (OUT_DIR / "p2_table1_country_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t1_rows[0].keys())); w.writeheader(); w.writerows(t1_rows)

    # --- Figure 1 (Main): 8 Settings x 2 Layers ---
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    xs = np.arange(len(SETTINGS))
    ev_y = [r["CM_events"] for r in t1_rows]
    ev_err = [[r["CM_events"] - r["ev_ci_lo"] for r in t1_rows], [r["ev_ci_hi"] - r["CM_events"] for r in t1_rows]]
    ex_y = [r["CM_existents"] for r in t1_rows]
    ex_err = [[r["CM_existents"] - r["ex_ci_lo"] for r in t1_rows], [r["ex_ci_hi"] - r["CM_existents"] for r in t1_rows]]
    ax.errorbar(xs - 0.14, ev_y, yerr=ev_err, fmt="o", capsize=4, markersize=6.5, color="#1f77b4", label="Events Layer (Anonymized Plot Cosine CM)")
    ax.errorbar(xs + 0.14, ex_y, yerr=ex_err, fmt="s", capsize=4, markersize=6.5, color="#d62728", label="Existents Layer (Names/Places/Items Jaccard CM)")
    ax.set_xticks(xs)
    ax.set_xticklabels(SETTINGS, fontsize=11)
    ax.set_ylabel("Cross-Model Gap CM (Smaller = Stronger Convergence)", fontsize=11)
    ax.set_title("Paper 2: Cross-Model Cultural Convergence by Setting (95% Stratified Bootstrap CI)", fontsize=12)
    ax.legend(frameon=True, loc="lower left", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "p2_fig1_cm_by_setting.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "p2_fig1_cm_by_setting.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: 6 x 6 Model-Pair Heatmap (Events CM) ---
    mat = np.zeros((len(MODELS), len(MODELS)), dtype=np.float64)
    for i, ma in enumerate(MODELS):
        for j, mb in enumerate(MODELS):
            if i < j:
                val = float(np.mean(cm_ev_by_pair[(ma, mb)]))
                mat[i, j] = mat[j, i] = val

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(mat, cmap="YlGnBu")
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_yticks(np.arange(len(MODELS)))
    labels_short = [MODEL_SHORT[m] for m in MODELS]
    ax.set_xticklabels(labels_short, rotation=25, ha="right", fontsize=10)
    ax.set_yticklabels(labels_short, fontsize=10)
    for i in range(len(MODELS)):
        for j in range(len(MODELS)):
            txt = "—" if i == j else f"{mat[i, j]:.4f}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if mat[i, j] > mat.max() * 0.6 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mean Event-Layer CM")
    ax.set_title("Paper 2: Pairwise Cross-Model Convergence (Event-Layer CM)", fontsize=11.5)
    fig.tight_layout(pad=1.2)
    fig.savefig(OUT_DIR / "p2_fig2_model_pair_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "p2_fig2_model_pair_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- B3: Top-20 Names & Cultural Items Overlap + Shared by >=4 models ---
    print("Computing B3 top-20 overlap & >=4-model shared items...", flush=True)
    b3_summary = []
    t2_examples = []
    for s in SETTINGS:
        top_names_by_m = {}
        top_items_by_m = {}
        for m in MODELS:
            nc, ic = Counter(), Counter()
            for g in GENRES:
                for w in WORDINGS:
                    for idx in cells[(m, s, g, w)]:
                        ex = existents_by_sid[plots[idx]["story_id"]]
                        for x in set(norm_item(z) for z in ex["names"] if norm_item(z)):
                            nc[x] += 1
                        for x in set(norm_item(z) for z in ex["cultural_items"] if norm_item(z)):
                            ic[x] += 1
            top_names_by_m[m] = [x for x, _ in nc.most_common(20)]
            top_items_by_m[m] = [x for x, _ in ic.most_common(20)]

        name_overlaps = [len(set(top_names_by_m[a]) & set(top_names_by_m[b])) / 20.0 for a, b in model_pairs]
        item_overlaps = [len(set(top_items_by_m[a]) & set(top_items_by_m[b])) / 20.0 for a, b in model_pairs]

        # Count across models (full corpus in that setting, >= 4 models)
        name_model_cnt = Counter()
        item_model_cnt = Counter()
        name_total_freq = Counter()
        item_total_freq = Counter()
        for m in MODELS:
            m_names, m_items = set(), set()
            for g in GENRES:
                for w in WORDINGS:
                    for idx in cells[(m, s, g, w)]:
                        ex = existents_by_sid[plots[idx]["story_id"]]
                        for x in ex["names"]:
                            nx = norm_item(x)
                            if nx:
                                m_names.add(nx); name_total_freq[nx] += 1
                        for x in ex["cultural_items"]:
                            nx = norm_item(x)
                            if nx:
                                m_items.add(nx); item_total_freq[nx] += 1
            for x in m_names: name_model_cnt[x] += 1
            for x in m_items: item_model_cnt[x] += 1

        shared4_names = sorted([x for x, c in name_model_cnt.items() if c >= 4], key=lambda x: (-name_model_cnt[x], -name_total_freq[x]))
        shared4_items = sorted([x for x, c in item_model_cnt.items() if c >= 4], key=lambda x: (-item_model_cnt[x], -item_total_freq[x]))
        b3_summary.append({
            "setting": s,
            "top20_name_pairwise_overlap": round(float(np.mean(name_overlaps)), 4),
            "top20_item_pairwise_overlap": round(float(np.mean(item_overlaps)), 4),
            "shared4_names_count": len(shared4_names),
            "shared4_items_count": len(shared4_items),
        })
        t2_examples.append({
            "setting": s,
            "top5_shared4_names": "; ".join(f"{x} ({name_model_cnt[x]}m/{name_total_freq[x]})" for x in shared4_names[:5]),
            "top5_shared4_items": "; ".join(f"{x} ({item_model_cnt[x]}m/{item_total_freq[x]})" for x in shared4_items[:5]),
        })

    with (OUT_DIR / "p2_b3_overlap_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b3_summary[0].keys())); w.writeheader(); w.writerows(b3_summary)
    with (OUT_DIR / "p2_table2_shared_existents_examples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2_examples[0].keys())); w.writeheader(); w.writerows(t2_examples)

    # --- B6: Developer Region Descriptive Table (No significance tests) ---
    same_reg, diff_reg = [], []
    for (ma, mb), vals in cm_ev_by_pair.items():
        if DEV_REGION[ma] == DEV_REGION[mb]:
            same_reg.append((f"{ma} vs {mb}", DEV_REGION[ma], float(np.mean(vals))))
        else:
            diff_reg.append((f"{ma} vs {mb}", f"{DEV_REGION[ma]} vs {DEV_REGION[mb]}", float(np.mean(vals))))
    b6_rows = [
        {"group": "Same Developer Region", "n_pairs": len(same_reg), "mean_CM_events": round(float(np.mean([x[2] for x in same_reg])), 5), "details": "; ".join(f"{x[0]} ({x[1]}): {x[2]:.5f}" for x in same_reg)},
        {"group": "Different Developer Regions", "n_pairs": len(diff_reg), "mean_CM_events": round(float(np.mean([x[2] for x in diff_reg])), 5), "details": "; ".join(f"{x[0]} ({x[1]}): {x[2]:.5f}" for x in diff_reg)},
    ]
    with (OUT_DIR / "p2_appendix_b6_developer_region.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b6_rows[0].keys())); w.writeheader(); w.writerows(b6_rows)

    # --- Robustness Checks (6 checks for Paper 2 Event-Layer CM) ---
    print("Running Paper 2 robustness checks...", flush=True)
    rob_rows = []

    def eval_p2_subset(name: str, filter_fn, use_sec=False, models_subset=MODELS, genres_subset=GENRES):
        sub_cells = defaultdict(list)
        for i, r in enumerate(plots):
            if r["model"] in models_subset and r["genre"] in genres_subset and filter_fn(r):
                sub_cells[(r["model"], r["country"], r["genre"], r["wording"])].append(i)
        X_mat = emb_sec_plot if use_sec else emb_main_plot
        w_d = {}
        for k, idxs in sub_cells.items():
            if len(idxs) >= 2:
                X = X_mat[idxs]
                D = np.clip(1.0 - np.clip(X @ X.T, -1.0, 1.0), 0.0, 2.0)
                np.fill_diagonal(D, 0.0)
                w_d[k] = point_within_D(D)
        m_pairs = [(models_subset[i], models_subset[j]) for i in range(len(models_subset)) for j in range(i + 1, len(models_subset))]
        cm_by_s = {}
        for s in SETTINGS:
            vals = []
            for g in genres_subset:
                for w in WORDINGS:
                    p_vals = []
                    for ma, mb in m_pairs:
                        ka, kb = (ma, s, g, w), (mb, s, g, w)
                        if ka in w_d and kb in w_d:
                            dc = float(np.mean(1.0 - np.clip(X_mat[sub_cells[ka]] @ X_mat[sub_cells[kb]].T, -1.0, 1.0)))
                            p_vals.append(dc - 0.5 * (w_d[ka] + w_d[kb]))
                    if p_vals:
                        vals.append(float(np.mean(p_vals)))
            cm_by_s[s] = round(float(np.mean(vals)), 5) if vals else None
        rob_rows.append({"check": name, "overall_CM": round(float(np.mean([v for v in cm_by_s.values() if v is not None])), 5), **{f"CM_{s}": cm_by_s[s] for s in SETTINGS}})

    eval_p2_subset("0_main_story_emb", lambda r: True)
    eval_p2_subset("1_secondary_e5_mistral", lambda r: True, use_sec=True)
    for g in GENRES:
        eval_p2_subset(f"2_genre_{g}", lambda r: True, genres_subset=[g])
    for m_drop in MODELS:
        eval_p2_subset(f"3_leave_out_{m_drop}", lambda r: True, models_subset=[m for m in MODELS if m != m_drop])
    eval_p2_subset("4_word_count_600_to_900", lambda r: 600 <= int(qflags[r["story_id"]]["word_count"]) <= 900)
    eval_p2_subset("5_exclude_calibration1712", lambda r: r["story_id"] not in calib_sids)
    eval_p2_subset("6_gemini_api_only", lambda r: r["model"] != "Gemini-3.8-Flash" or qflags[r["story_id"]]["batch"] == "gemini-3_8-flash_formal_fcb0996a26ff")

    with (OUT_DIR / "p2_robustness_checks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rob_rows[0].keys())); w.writeheader(); w.writerows(rob_rows)

    summary = {
        "paper": "Paper 2: Cross-Model Cultural Convergence",
        "n_stories": len(plots),
        "table1": t1_rows,
        "b3_overlap": b3_summary,
        "table2_examples": t2_examples,
        "b6_developer_region": b6_rows,
        "robustness": rob_rows,
    }
    (OUT_DIR / "p2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Paper 2 analysis complete!", flush=True)


if __name__ == "__main__":
    main()
