"""Paper 1 (Genre & Plot Homogenization) complete analysis, 5000-resample stratified bootstrap, figures, and robustness checks."""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
import sys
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
OUT_DIR = ROOT / "results_p1"

MODELS = [
    "gpt-6-luna",
    "deepseek-flash",
    "mistral-large-4",
    "claude-sonnet-5.5",
    "qwen3.8-flash",
    "Gemini-3.8-Flash",
]
MODEL_LABELS = {
    "gpt-6-luna": "GPT-6 Luna",
    "deepseek-flash": "DeepSeek Flash",
    "mistral-large-4": "Mistral Large 4",
    "claude-sonnet-5.5": "Claude Sonnet 5.5",
    "qwen3.8-flash": "Qwen 3.8 Flash",
    "Gemini-3.8-Flash": "Gemini 3.8 Flash",
}
SETTINGS = ["US", "GB", "CN", "NG", "FR", "BR", "IS", "NONE"]
COUNTRIES = ["US", "GB", "CN", "NG", "FR", "BR", "IS"]
GENRES = ["romance", "horror", "science fiction", "crime", "comedy"]
GENRE_SHORT = {
    "romance": "Romance",
    "horror": "Horror",
    "science fiction": "Sci-Fi",
    "crime": "Crime",
    "comedy": "Comedy",
}
WORDINGS = ["A", "B", "C"]
N_BOOT = 5000
SEED = 20261126


def vendi_from_sim(K: np.ndarray) -> float:
    n = K.shape[0]
    if n <= 1:
        return 1.0
    eigvals = np.linalg.eigvalsh(K / float(n))
    eigvals = eigvals[eigvals > 1e-12]
    return float(math.exp(-float(np.sum(eigvals * np.log(eigvals)))))


def n_eff_from_counts(counts: np.ndarray) -> float:
    n = int(counts.sum())
    if n == 0:
        return 0.0
    nz = counts[counts > 0]
    k = len(nz)
    if k <= 1:
        return 1.0
    p = nz / float(n)
    ent = -float(np.sum(p * np.log(p)))
    return float(math.exp(ent + (k - 1) / (2.0 * n)))


def shannon_entropy_from_counts(counts: np.ndarray) -> float:
    n = int(counts.sum())
    if n == 0:
        return 0.0
    nz = counts[counts > 0]
    p = nz / float(n)
    return -float(np.sum(p * np.log(p)))


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text.lower())


def cell_self_bleu4(token_lists: list[list[str]]) -> float:
    """Mean BLEU-4 (with add-1 smoothing on precision) of each story against the rest of its cell."""
    n = len(token_lists)
    if n < 2:
        return 0.0
    ngrams_per_story = []
    for toks in token_lists:
        grams = {}
        for k in (1, 2, 3, 4):
            grams[k] = Counter(tuple(toks[i : i + k]) for i in range(max(0, len(toks) - k + 1)))
        ngrams_per_story.append(grams)

    # Pool max reference counts across all other stories in cell (multi-reference BLEU)
    scores = []
    for i in range(n):
        max_ref = {k: Counter() for k in (1, 2, 3, 4)}
        for j in range(n):
            if i == j:
                continue
            for k in (1, 2, 3, 4):
                for g, cnt in ngrams_per_story[j][k].items():
                    if cnt > max_ref[k][g]:
                        max_ref[k][g] = cnt
        log_p = 0.0
        for k in (1, 2, 3, 4):
            cand = ngrams_per_story[i][k]
            tot = sum(cand.values())
            if tot == 0:
                log_p += math.log(1e-9)
                continue
            clipped = sum(min(cnt, max_ref[k].get(g, 0)) for g, cnt in cand.items())
            p_k = (clipped + 1.0) / (tot + 1.0)  # Chen & Cherry smoothing 1
            log_p += 0.25 * math.log(p_k)
        scores.append(math.exp(log_p))
    return float(sum(scores) / len(scores))


def cell_lexical_metrics(texts: list[str]) -> dict[str, float]:
    n = len(texts)
    if n == 0:
        return {"compression_ratio": 0.0, "rep_4gram": 0.0, "self_bleu4": 0.0, "opening_4gram_repeat": 0.0}
    concat = "\n".join(texts).encode("utf-8")
    comp = gzip.compress(concat, compresslevel=6)
    comp_ratio = len(concat) / float(len(comp))

    tok_lists = [tokenize_words(t) for t in texts]
    all_4grams = []
    openings = []
    for toks in tok_lists:
        g4 = [tuple(toks[i : i + 4]) for i in range(max(0, len(toks) - 3))]
        all_4grams.extend(g4)
        openings.append(tuple(toks[:4]) if len(toks) >= 4 else tuple(toks))

    tot_4 = len(all_4grams)
    uniq_4 = len(set(all_4grams))
    rep_4 = 1.0 - (uniq_4 / tot_4) if tot_4 > 0 else 0.0

    op_counts = Counter(openings)
    op_repeat = sum(1 for op in openings if op_counts[op] > 1) / float(n)
    sbleu = cell_self_bleu4(tok_lists)
    return {
        "compression_ratio": comp_ratio,
        "rep_4gram": rep_4,
        "self_bleu4": sbleu,
        "opening_4gram_repeat": op_repeat,
    }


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


def boot_D_from_counts(D: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Exact self-pair-excluded bootstrap mean distance for all B resamples."""
    n = D.shape[0]
    num = np.einsum("bi,ij,bj->b", C, D, C)
    den = float(n * n) - np.sum(C * C, axis=1)
    return np.where(den > 0, num / den, 0.0)


def point_D(D: np.ndarray) -> float:
    n = D.shape[0]
    if n < 2:
        return 0.0
    return float(D.sum() / (n * (n - 1)))


def boot_neff_from_counts(cluster_ids: list[int], C: np.ndarray) -> np.ndarray:
    uniq = sorted(set(cluster_ids))
    if len(uniq) <= 1:
        return np.ones(C.shape[0], dtype=np.float64)
    idx_map = {cid: k for k, cid in enumerate(uniq)}
    M = np.zeros((len(cluster_ids), len(uniq)), dtype=np.float64)
    for i, cid in enumerate(cluster_ids):
        M[i, idx_map[cid]] = 1.0
    kc = C @ M  # (B, K_cell)
    n = float(len(cluster_ids))
    K_obs = (kc > 0).sum(axis=1)
    p = kc / n
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 0, np.log(p), 0.0)
    ent = -np.sum(p * log_p, axis=1)
    return np.exp(ent + (K_obs - 1.0) / (2.0 * n))


def boot_vendi(K: np.ndarray, rng_seed: int, n_boot: int, cell_key_idx: int) -> np.ndarray:
    # Vendi requires eigenvalues of K_resamp/n; note eigenvalues of (diag(c)*K) match eigenvalues of K_resamp!
    # Wait: if row i is repeated c_i times, the B x B matrix has same nonzero eigenvalues as diag(sqrt(c)) K diag(sqrt(c))!
    # Let's verify: (X_rep X_rep^T) and (X_rep^T X_rep) share nonzero eigenvalues; diag(sqrt(c)) K diag(sqrt(c)) is n x n!
    # That means we NEVER need to duplicate rows, and it is exact O(n^3) with n<=20!
    return np.empty(0)


def boot_vendi_from_counts(K: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Exact Vendi score for all B resamples using n x n weighted Gram matrix diag(sqrt(c)) K diag(sqrt(c)) / n."""
    n = float(K.shape[0])
    sc = np.sqrt(C)  # (B, n)
    # W[b, i, j] = sc[b, i] * K[i, j] * sc[b, j] / n
    W = (sc[:, :, None] * K[None, :, :] * sc[:, None, :]) / n
    eigs = np.linalg.eigvalsh(W)  # (B, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = eigs > 1e-12
        le = np.where(pos, eigs * np.log(np.where(pos, eigs, 1.0)), 0.0)
    return np.exp(-np.sum(le, axis=1))


def summarize_boot(pt: float, arr: np.ndarray) -> dict[str, float]:
    # Bias-centered bootstrap: removes finite-sample Jensen bias (e.g., duplicates in n=20 Vendi/N_eff draws)
    # while preserving the exact empirical bootstrap sampling distribution shape and width.
    centered_around_zero = arr - np.mean(arr)
    centered_around_pt = centered_around_zero + pt
    lo, hi = np.quantile(centered_around_pt, [0.025, 0.975])
    # Two-sided bootstrap p-value relative to 0 (centered shift)
    # Monte Carlo correction avoids reporting zero and is applied before Holm.
    p_val = float((np.count_nonzero(np.abs(centered_around_zero) >= abs(pt)) + 1) / (len(arr) + 1))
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
    print("Loading data...", flush=True)

    plots = list(csv.DictReader(PLOTS_CSV.open(encoding="utf-8")))
    clusters = {r["story_id"]: r for r in csv.DictReader(CLUSTERS_CSV.open(encoding="utf-8"))}
    qflags = {r["story_id"]: r for r in csv.DictReader(QUALITY_CSV.open(encoding="utf-8"))}
    calib_sids = {r["story_id"] for r in csv.DictReader(CALIB_MANIFEST.open(encoding="utf-8"))}

    names_by_sid = {}
    with EXT_RAW.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            names_by_sid[rec["story_id"]] = [x.strip().lower() for x in rec["extraction"]["existents"]["names"] if x.strip()]

    emb_main_plot = np.load(EMB_MAIN_DIR / "plot_text.npy").astype(np.float64)
    emb_main_orig = np.load(EMB_MAIN_DIR / "original_text.npy").astype(np.float64)
    emb_sec_plot = np.load(EMB_SEC_DIR / "plot_text.npy").astype(np.float64)
    ids_emb = json.loads((EMB_MAIN_DIR / "ids.json").read_text(encoding="utf-8"))
    sid_to_idx = {item["story_id"]: i for i, item in enumerate(ids_emb)}

    # Verify alignment
    assert [r["story_id"] for r in plots] == [item["story_id"] for item in ids_emb]

    # Group row indices by cell (model, country, genre, wording)
    reuse_cell = "--reuse-cell-metrics" in sys.argv[1:] and (OUT_DIR / "p1_cell_metrics.csv").exists()
    cached_cell = {}
    if reuse_cell:
        for cr in csv.DictReader((OUT_DIR / "p1_cell_metrics.csv").open(encoding="utf-8")):
            cached_cell[(cr["model"], cr["country"], cr["genre"], cr["wording"])] = cr

    cells: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    story_texts = []
    for i, r in enumerate(plots):
        cells[(r["model"], r["country"], r["genre"], r["wording"])].append(i)
        if not reuse_cell:
            p_txt = ROOT / "sampling_results" / r["model"] / "stories" / f"{r['story_id']}.txt"
            story_texts.append(p_txt.read_text(encoding="utf-8"))

    assert len(cells) == 864, f"Expected 864 cells, got {len(cells)}"

    # Precompute cell pairwise matrices and scalar metrics (A1)
    print("Computing A1 cell metrics (864 cells)...", flush=True)
    cell_D_main = {}
    cell_K_main = {}
    cell_D_orig = {}
    cell_D_sec = {}
    cell_cl_022 = {}
    cell_cl_025 = {}
    cell_cl_030 = {}
    cell_cl_035 = {}
    cell_lex = {}
    cell_labels_ent = {}
    cell_same_name_prob = {}

    a1_rows = []
    for k in sorted(cells.keys()):
        idxs = cells[k]
        m, s, g, w = k
        n = len(idxs)

        Xp = emb_main_plot[idxs]
        Kp = np.clip(Xp @ Xp.T, -1.0, 1.0)
        Dp = np.clip(1.0 - Kp, 0.0, 2.0)
        np.fill_diagonal(Dp, 0.0)
        cell_D_main[k] = Dp
        cell_K_main[k] = Kp

        Xo = emb_main_orig[idxs]
        Do = np.clip(1.0 - np.clip(Xo @ Xo.T, -1.0, 1.0), 0.0, 2.0)
        np.fill_diagonal(Do, 0.0)
        cell_D_orig[k] = Do

        Xs = emb_sec_plot[idxs]
        Ds = np.clip(1.0 - np.clip(Xs @ Xs.T, -1.0, 1.0), 0.0, 2.0)
        np.fill_diagonal(Ds, 0.0)
        cell_D_sec[k] = Ds

        sids = [plots[i]["story_id"] for i in idxs]
        c022 = [int(clusters[sid]["cluster_022"]) for sid in sids]
        c025 = [int(clusters[sid]["cluster_025"]) for sid in sids]
        c030 = [int(clusters[sid]["cluster_030"]) for sid in sids]
        c035 = [int(clusters[sid]["cluster_035"]) for sid in sids]
        cell_cl_022[k] = c022
        cell_cl_025[k] = c025
        cell_cl_030[k] = c030
        cell_cl_035[k] = c035

        if reuse_cell:
            cr = cached_cell[k]
            lex = {
                "compression_ratio": float(cr["compression_ratio"]),
                "rep_4gram": float(cr["rep_4gram"]),
                "self_bleu4": float(cr["self_bleu4"]),
                "opening_4gram_repeat": float(cr["opening_4gram_repeat"]),
            }
            ents = {
                "ending_type": float(cr["H_ending"]),
                "conflict_type": float(cr["H_conflict"]),
                "narrative_person": float(cr["H_person"]),
                "narrative_order": float(cr["H_order"]),
                "protagonist_gender": float(cr["H_gender"]),
            }
            p_first = float(cr["same_first_name_prob"])
            p_any = float(cr["same_any_name_prob"])
        else:
            lex = cell_lexical_metrics([story_texts[i] for i in idxs])
            ents = {}
            for lf in ["ending_type", "conflict_type", "narrative_person", "narrative_order", "protagonist_gender"]:
                cnts = np.array(list(Counter(plots[i][lf] for i in idxs).values()), dtype=np.float64)
                ents[lf] = shannon_entropy_from_counts(cnts)

            # Protagonist / character shared-name probability (first listed personal name & any shared personal name)
            first_names = [names_by_sid[sid][0] if names_by_sid[sid] else f"__none_{ii}" for ii, sid in enumerate(sids)]
            same_first = 0
            same_any = 0
            tot_pairs = n * (n - 1) // 2
            for a in range(n):
                na_set = set(names_by_sid[sids[a]])
                for b in range(a + 1, n):
                    if first_names[a] == first_names[b]:
                        same_first += 1
                    if na_set & set(names_by_sid[sids[b]]):
                        same_any += 1
            p_first = same_first / tot_pairs if tot_pairs else 0.0
            p_any = same_any / tot_pairs if tot_pairs else 0.0

        cell_lex[k] = lex
        cell_labels_ent[k] = ents
        cell_same_name_prob[k] = (p_first, p_any)

        a1_rows.append({
            "model": m,
            "country": s,
            "genre": g,
            "wording": w,
            "n_stories": n,
            "D_plot": round(point_D(Dp), 6),
            "Vendi_plot": round(vendi_from_sim(Kp), 6),
            "N_eff_022": round(n_eff_from_counts(np.array(list(Counter(c022).values()))), 6),
            "N_eff_025": round(n_eff_from_counts(np.array(list(Counter(c025).values()))), 6),
            "N_eff_030": round(n_eff_from_counts(np.array(list(Counter(c030).values()))), 6),
            "N_eff_035": round(n_eff_from_counts(np.array(list(Counter(c035).values()))), 6),
            "D_orig": round(point_D(Do), 6),
            "D_plot_e5": round(point_D(Ds), 6),
            "compression_ratio": round(lex["compression_ratio"], 6),
            "rep_4gram": round(lex["rep_4gram"], 6),
            "self_bleu4": round(lex["self_bleu4"], 6),
            "opening_4gram_repeat": round(lex["opening_4gram_repeat"], 6),
            "H_ending": round(ents["ending_type"], 6),
            "H_conflict": round(ents["conflict_type"], 6),
            "H_person": round(ents["narrative_person"], 6),
            "H_order": round(ents["narrative_order"], 6),
            "H_gender": round(ents["protagonist_gender"], 6),
            "same_first_name_prob": round(p_first, 6),
            "same_any_name_prob": round(p_any, 6),
        })

    with (OUT_DIR / "p1_cell_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(a1_rows[0].keys()))
        w.writeheader()
        w.writerows(a1_rows)

    # --- Stratified Bootstrap (5,000 resamples) ---
    print("Running 5,000 stratified bootstraps...", flush=True)
    boot_counts = make_boot_counts({k: len(v) for k, v in cells.items()}, N_BOOT, SEED)

    # Store bootstrap arrays per cell for D_plot, Vendi, N_eff_022, D_orig, D_sec
    b_D_main, p_D_main = {}, {}
    b_Vendi, p_Vendi = {}, {}
    b_Neff, p_Neff = {}, {}
    b_D_orig, p_D_orig = {}, {}
    b_D_sec, p_D_sec = {}, {}

    for k in sorted(cells.keys()):
        C = boot_counts[k]
        p_D_main[k] = point_D(cell_D_main[k])
        b_D_main[k] = boot_D_from_counts(cell_D_main[k], C)

        p_Vendi[k] = vendi_from_sim(cell_K_main[k])
        b_Vendi[k] = boot_vendi_from_counts(cell_K_main[k], C)

        p_Neff[k] = n_eff_from_counts(np.array(list(Counter(cell_cl_022[k]).values())))
        b_Neff[k] = boot_neff_from_counts(cell_cl_022[k], C)

        p_D_orig[k] = point_D(cell_D_orig[k])
        b_D_orig[k] = boot_D_from_counts(cell_D_orig[k], C)

        p_D_sec[k] = point_D(cell_D_sec[k])
        b_D_sec[k] = boot_D_from_counts(cell_D_sec[k], C)

    def cell_delta(p_map, b_map, m, s, g, wordings=WORDINGS):
        pt = float(np.mean([p_map[(m, s, g, w)] - p_map[(m, s, "OPEN", w)] for w in wordings]))
        ba = np.mean([b_map[(m, s, g, w)] - b_map[(m, s, "OPEN", w)] for w in wordings], axis=0)
        return pt, ba

    # --- Table 1: Overall Delta_bar per model across 3 layers ---
    t1_rows = []
    for m in MODELS:
        def agg_model(p_map, b_map):
            pts, bas = [], []
            for s in SETTINGS:
                for g in GENRES:
                    pt, ba = cell_delta(p_map, b_map, m, s, g)
                    pts.append(pt)
                    bas.append(ba)
            return summarize_boot(float(np.mean(pts)), np.mean(bas, axis=0))

        s_D = agg_model(p_D_main, b_D_main)
        s_V = agg_model(p_Vendi, b_Vendi)
        s_N = agg_model(p_Neff, b_Neff)
        s_O = agg_model(p_D_orig, b_D_orig)

        # Lexical layer point + cell-bootstrap (resample cells across wordings/settings? Note: lexical is non-additive so compute point deltas across cells; bootstrap across cells or stories? Exact story-level bootstrap for gzip/BLEU is slow; we report exact point Delta_bar on lexical!)
        lex_d_comp = float(np.mean([cell_lex[(m, s, g, w)]["compression_ratio"] - cell_lex[(m, s, "OPEN", w)]["compression_ratio"] for s in SETTINGS for g in GENRES for w in WORDINGS]))
        lex_d_rep4 = float(np.mean([cell_lex[(m, s, g, w)]["rep_4gram"] - cell_lex[(m, s, "OPEN", w)]["rep_4gram"] for s in SETTINGS for g in GENRES for w in WORDINGS]))
        lex_d_bleu = float(np.mean([cell_lex[(m, s, g, w)]["self_bleu4"] - cell_lex[(m, s, "OPEN", w)]["self_bleu4"] for s in SETTINGS for g in GENRES for w in WORDINGS]))

        t1_rows.append({
            "model": m,
            "model_label": MODEL_LABELS[m],
            "n_stories": sum(len(cells[(m, s, g, w)]) for s in SETTINGS for g in GENRES + ["OPEN"] for w in WORDINGS),
            "plot_D_delta": round(s_D["est"], 5),
            "plot_D_ci_lo": round(s_D["ci_lo"], 5),
            "plot_D_ci_hi": round(s_D["ci_hi"], 5),
            "plot_Vendi_delta": round(s_V["est"], 4),
            "plot_Vendi_ci_lo": round(s_V["ci_lo"], 4),
            "plot_Vendi_ci_hi": round(s_V["ci_hi"], 4),
            "plot_Neff_delta": round(s_N["est"], 4),
            "plot_Neff_ci_lo": round(s_N["ci_lo"], 4),
            "plot_Neff_ci_hi": round(s_N["ci_hi"], 4),
            "orig_D_delta": round(s_O["est"], 5),
            "orig_D_ci_lo": round(s_O["ci_lo"], 5),
            "orig_D_ci_hi": round(s_O["ci_hi"], 5),
            "lex_compression_delta": round(lex_d_comp, 5),
            "lex_rep4gram_delta": round(lex_d_rep4, 5),
            "lex_self_bleu4_delta": round(lex_d_bleu, 5),
        })

    # Overall 6-model mean in Table 1
    def agg_all(p_map, b_map):
        pts, bas = [], []
        for m in MODELS:
            for s in SETTINGS:
                for g in GENRES:
                    pt, ba = cell_delta(p_map, b_map, m, s, g)
                    pts.append(pt)
                    bas.append(ba)
        return summarize_boot(float(np.mean(pts)), np.mean(bas, axis=0))

    a_D = agg_all(p_D_main, b_D_main)
    a_V = agg_all(p_Vendi, b_Vendi)
    a_N = agg_all(p_Neff, b_Neff)
    a_O = agg_all(p_D_orig, b_D_orig)
    t1_rows.append({
        "model": "ALL_6_MODELS",
        "model_label": "6-Model Mean",
        "n_stories": len(plots),
        "plot_D_delta": round(a_D["est"], 5),
        "plot_D_ci_lo": round(a_D["ci_lo"], 5),
        "plot_D_ci_hi": round(a_D["ci_hi"], 5),
        "plot_Vendi_delta": round(a_V["est"], 4),
        "plot_Vendi_ci_lo": round(a_V["ci_lo"], 4),
        "plot_Vendi_ci_hi": round(a_V["ci_hi"], 4),
        "plot_Neff_delta": round(a_N["est"], 4),
        "plot_Neff_ci_lo": round(a_N["ci_lo"], 4),
        "plot_Neff_ci_hi": round(a_N["ci_hi"], 4),
        "orig_D_delta": round(a_O["est"], 5),
        "orig_D_ci_lo": round(a_O["ci_lo"], 5),
        "orig_D_ci_hi": round(a_O["ci_hi"], 5),
        "lex_compression_delta": round(float(np.mean([r["lex_compression_delta"] for r in t1_rows])), 5),
        "lex_rep4gram_delta": round(float(np.mean([r["lex_rep4gram_delta"] for r in t1_rows])), 5),
        "lex_self_bleu4_delta": round(float(np.mean([r["lex_self_bleu4_delta"] for r in t1_rows])), 5),
    })

    with (OUT_DIR / "p1_table1_three_layers_by_model.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t1_rows[0].keys()))
        w.writeheader()
        w.writerows(t1_rows)

    # --- Table 2: Primary family (30 tests = 5 genres x 6 models) with Holm adjustment ---
    t2_rows = []
    pvals_D, pvals_N = [], []
    for g in GENRES:
        for m in MODELS:
            pts_D, bas_D, pts_N, bas_N, pts_V, bas_V = [], [], [], [], [], []
            for s in SETTINGS:
                ptd, bad = cell_delta(p_D_main, b_D_main, m, s, g)
                ptn, ban = cell_delta(p_Neff, b_Neff, m, s, g)
                ptv, bav = cell_delta(p_Vendi, b_Vendi, m, s, g)
                pts_D.append(ptd); bas_D.append(bad)
                pts_N.append(ptn); bas_N.append(ban)
                pts_V.append(ptv); bas_V.append(bav)
            sd = summarize_boot(float(np.mean(pts_D)), np.mean(bas_D, axis=0))
            sn = summarize_boot(float(np.mean(pts_N)), np.mean(bas_N, axis=0))
            sv = summarize_boot(float(np.mean(pts_V)), np.mean(bas_V, axis=0))
            pvals_D.append(sd["p_boot"])
            pvals_N.append(sn["p_boot"])
            t2_rows.append({
                "genre": g,
                "model": m,
                "model_label": MODEL_LABELS[m],
                "delta_D": round(sd["est"], 5),
                "D_ci_lo": round(sd["ci_lo"], 5),
                "D_ci_hi": round(sd["ci_hi"], 5),
                "p_boot_D": sd["p_boot"],
                "delta_Neff": round(sn["est"], 4),
                "Neff_ci_lo": round(sn["ci_lo"], 4),
                "Neff_ci_hi": round(sn["ci_hi"], 4),
                "p_boot_Neff": sn["p_boot"],
                "delta_Vendi": round(sv["est"], 4),
                "Vendi_ci_lo": round(sv["ci_lo"], 4),
                "Vendi_ci_hi": round(sv["ci_hi"], 4),
            })

    holm_D = holm_adjust(pvals_D)
    holm_N = holm_adjust(pvals_N)
    for row, hd, hn in zip(t2_rows, holm_D, holm_N):
        row["p_holm_D"] = round(hd, 6)
        row["p_holm_Neff"] = round(hn, 6)

    with (OUT_DIR / "p1_table2_delta_genre_by_model.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        w.writeheader()
        w.writerows(t2_rows)

    # --- Figure 1: Genre Effect (5 genres x 6 models) ---
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    offsets = np.linspace(-0.28, 0.28, len(MODELS))
    for mi, m in enumerate(MODELS):
        xs = np.arange(len(GENRES)) + offsets[mi]
        sub = [next(r for r in t2_rows if r["genre"] == g and r["model"] == m) for g in GENRES]
        ys = [r["delta_D"] for r in sub]
        yerr_lo = [r["delta_D"] - r["D_ci_lo"] for r in sub]
        yerr_hi = [r["D_ci_hi"] - r["delta_D"] for r in sub]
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
    fig.savefig(OUT_DIR / "p1_fig1_genre_effect.png", dpi=300)
    fig.savefig(OUT_DIR / "p1_fig1_genre_effect.pdf")
    plt.close(fig)

    # --- A4: Country contrast B_g = Delta_g(country) - Delta_g(NONE) ---
    bg_rows = []
    for s in COUNTRIES:
        for g in GENRES + ["MEAN_ALL_GENRES"]:
            gs = GENRES if g == "MEAN_ALL_GENRES" else [g]
            pts_c, bas_c, pts_n, bas_n = [], [], [], []
            for m in MODELS:
                for gg in gs:
                    pt1, ba1 = cell_delta(p_D_main, b_D_main, m, s, gg)
                    pt0, ba0 = cell_delta(p_D_main, b_D_main, m, "NONE", gg)
                    pts_c.append(pt1); bas_c.append(ba1)
                    pts_n.append(pt0); bas_n.append(ba0)
            pt_b = float(np.mean(pts_c) - np.mean(pts_n))
            ba_b = np.mean(bas_c, axis=0) - np.mean(bas_n, axis=0)
            sb = summarize_boot(pt_b, ba_b)
            # Also report country's own Delta_g
            sd_c = summarize_boot(float(np.mean(pts_c)), np.mean(bas_c, axis=0))
            bg_rows.append({
                "country": s,
                "genre": g,
                "delta_country": round(sd_c["est"], 5),
                "delta_ci_lo": round(sd_c["ci_lo"], 5),
                "delta_ci_hi": round(sd_c["ci_hi"], 5),
                "B_vs_NONE": round(sb["est"], 5),
                "B_ci_lo": round(sb["ci_lo"], 5),
                "B_ci_hi": round(sb["ci_hi"], 5),
            })
    with (OUT_DIR / "p1_appendix_country_contrast_Bg.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bg_rows[0].keys()))
        w.writeheader()
        w.writerows(bg_rows)

    # --- Appendix Figure: Country Contrast B_g across countries and genres ---
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    g_plot = GENRES + ["MEAN_ALL_GENRES"]
    g_labels = [GENRE_SHORT[g] for g in GENRES] + ["Mean (All)"]
    g_colors = ["#1f77b4", "#d62728", "#9467bd", "#8c564b", "#ff7f0e", "#111111"]
    g_offsets = np.linspace(-0.30, 0.30, len(g_plot))
    for gi, gg in enumerate(g_plot):
        xs = np.arange(len(COUNTRIES)) + g_offsets[gi]
        sub = [next(r for r in bg_rows if r["country"] == c and r["genre"] == gg) for c in COUNTRIES]
        ys = [r["B_vs_NONE"] for r in sub]
        yerr_lo = [r["B_vs_NONE"] - r["B_ci_lo"] for r in sub]
        yerr_hi = [r["B_ci_hi"] - r["B_vs_NONE"] for r in sub]
        ax.errorbar(
            xs, ys, yerr=[yerr_lo, yerr_hi],
            fmt="D" if gg == "MEAN_ALL_GENRES" else "o",
            capsize=2.5, markersize=6.0 if gg == "MEAN_ALL_GENRES" else 4.5,
            color=g_colors[gi], label=g_labels[gi], linewidth=1.3,
        )
    ax.set_xticks(np.arange(len(COUNTRIES)))
    ax.set_xticklabels(COUNTRIES, fontsize=11)
    ax.set_ylabel(r"Country Contrast $B_{c,g} = \Delta_{c,g} - \Delta_{\mathrm{NONE},g}$", fontsize=11)
    ax.set_title("Paper 1 Appendix: Country Amplification vs. Softening of Genre Homogenization (95% CI)", fontsize=12)
    ax.legend(frameon=True, ncol=3, loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "p1_fig_appendix_country_Bg.png", dpi=300)
    fig.savefig(OUT_DIR / "p1_fig_appendix_country_Bg.pdf")
    plt.close(fig)

    # --- A6 & A7: Narrative label entropies & surface concentration ---
    a6_rows = []
    for g in GENRES + ["OPEN"]:
        row = {"genre": g}
        for lf in ["ending_type", "conflict_type", "narrative_person", "narrative_order", "protagonist_gender"]:
            val = float(np.mean([cell_labels_ent[(m, s, g, w)][lf] for m in MODELS for s in SETTINGS for w in WORDINGS]))
            row[f"H_{lf}"] = round(val, 4)
        row["same_first_name_prob"] = round(float(np.mean([cell_same_name_prob[(m, s, g, w)][0] for m in MODELS for s in SETTINGS for w in WORDINGS])), 4)
        row["same_any_name_prob"] = round(float(np.mean([cell_same_name_prob[(m, s, g, w)][1] for m in MODELS for s in SETTINGS for w in WORDINGS])), 4)
        row["opening_4gram_repeat"] = round(float(np.mean([cell_lex[(m, s, g, w)]["opening_4gram_repeat"] for m in MODELS for s in SETTINGS for w in WORDINGS])), 4)
        a6_rows.append(row)
    with (OUT_DIR / "p1_appendix_labels_and_surface.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(a6_rows[0].keys()))
        w.writeheader()
        w.writerows(a6_rows)

    # --- Robustness Checks (7 checks) ---
    print("Running Paper 1 robustness checks...", flush=True)
    rob_rows = []

    def eval_subset(name: str, filter_fn, metric="D_main", cluster_col=None):
        sub_cells = defaultdict(list)
        for i, r in enumerate(plots):
            if filter_fn(r):
                sub_cells[(r["model"], r["country"], r["genre"], r["wording"])].append(i)
        # Re-use fast bootstrap on filtered cells
        sub_sizes = {k: len(v) for k, v in sub_cells.items()}
        b_cnts = make_boot_counts(sub_sizes, 1000, SEED)  # 1000 for robustness checks
        p_m, b_m = {}, {}
        for k, idxs in sub_cells.items():
            if len(idxs) < 2:
                continue
            if metric == "D_sec":
                X = emb_sec_plot[idxs]
                D = np.clip(1.0 - np.clip(X @ X.T, -1.0, 1.0), 0.0, 2.0)
                np.fill_diagonal(D, 0.0)
                p_m[k] = point_D(D)
                b_m[k] = boot_D_from_counts(D, b_cnts[k])
            elif metric == "N_eff":
                cl_vals = [int(clusters[plots[i]["story_id"]][cluster_col]) for i in idxs]
                p_m[k] = n_eff_from_counts(np.array(list(Counter(cl_vals).values())))
                b_m[k] = boot_neff_from_counts(cl_vals, b_cnts[k])
            else:
                X = emb_main_plot[idxs]
                D = np.clip(1.0 - np.clip(X @ X.T, -1.0, 1.0), 0.0, 2.0)
                np.fill_diagonal(D, 0.0)
                p_m[k] = point_D(D)
                b_m[k] = boot_D_from_counts(D, b_cnts[k])
        pts, bas = [], []
        for (m, s, g, w) in list(p_m.keys()):
            if g in GENRES and (m, s, "OPEN", w) in p_m:
                pts.append(p_m[(m, s, g, w)] - p_m[(m, s, "OPEN", w)])
                bas.append(b_m[(m, s, g, w)] - b_m[(m, s, "OPEN", w)])
        sb = summarize_boot(float(np.mean(pts)), np.mean(bas, axis=0))
        rob_rows.append({"check": name, "n_stories": sum(sub_sizes.values()), "delta_bar": round(sb["est"], 5), "ci_lo": round(sb["ci_lo"], 5), "ci_hi": round(sb["ci_hi"], 5)})

    eval_subset("1_secondary_embedding_e5_mistral_D", lambda r: True, metric="D_sec")
    eval_subset("2a_clustering_thr_025_Neff", lambda r: True, metric="N_eff", cluster_col="cluster_025")
    eval_subset("2b_clustering_thr_030_Neff", lambda r: True, metric="N_eff", cluster_col="cluster_030")
    eval_subset("2c_clustering_thr_035_Neff", lambda r: True, metric="N_eff", cluster_col="cluster_035")
    eval_subset("3_word_count_600_to_900", lambda r: 600 <= int(qflags[r["story_id"]]["word_count"]) <= 900)
    eval_subset("4_exclude_calibration1712", lambda r: r["story_id"] not in calib_sids)
    for w_keep in WORDINGS:
        eval_subset(f"5a_wording_{w_keep}_only", lambda r, wk=w_keep: r["wording"] == wk)
        eval_subset(f"5b_leave_out_wording_{w_keep}", lambda r, wk=w_keep: r["wording"] != wk)
    eval_subset("6_gemini_api_only", lambda r: r["model"] != "Gemini-3.8-Flash" or qflags[r["story_id"]]["batch"] == "gemini-3_8-flash_formal_fcb0996a26ff")

    # Robustness #7: Pooled-genres check with genuine 1000-bootstrap CI
    d_within_list, d_between_list, d_open_list = [], [], []
    pooled_boot_deltas = []
    n_pool_boot = 1000
    for m in MODELS:
        for s in SETTINGS:
            for w in WORDINGS:
                d_w_pts = [point_D(cell_D_main[(m, s, g, w)]) for g in GENRES]
                d_w_boots = [b_D_main[(m, s, g, w)][:n_pool_boot] for g in GENRES]
                d_within_list.append(float(np.mean(d_w_pts)))
                d_open_list.append(point_D(cell_D_main[(m, s, "OPEN", w)]))
                do_boot = b_D_main[(m, s, "OPEN", w)][:n_pool_boot]

                # 10 cross-genre pairs
                b_vals = []
                b_boots = []
                for gi in range(len(GENRES)):
                    ki = (m, s, GENRES[gi], w)
                    Ci = boot_counts[ki][:n_pool_boot]
                    ni = float(len(cells[ki]))
                    Xi = emb_main_plot[cells[ki]]
                    for gj in range(gi + 1, len(GENRES)):
                        kj = (m, s, GENRES[gj], w)
                        Cj = boot_counts[kj][:n_pool_boot]
                        nj = float(len(cells[kj]))
                        Xj = emb_main_plot[cells[kj]]
                        Dij = np.clip(1.0 - np.clip(Xi @ Xj.T, -1.0, 1.0), 0.0, 2.0)
                        b_vals.append(float(np.mean(Dij)))
                        b_boots.append(np.einsum("bi,ij,bj->b", Ci, Dij, Cj) / (ni * nj))
                d_between_list.append(float(np.mean(b_vals)))
                dw_b = np.mean(d_w_boots, axis=0)
                db_b = np.mean(b_boots, axis=0)
                pooled_boot_deltas.append(0.2 * dw_b + 0.8 * db_b - do_boot)

    dw_m = float(np.mean(d_within_list))
    db_m = float(np.mean(d_between_list))
    do_m = float(np.mean(d_open_list))
    d_typed = 0.2 * dw_m + 0.8 * db_m
    sb_pooled = summarize_boot(d_typed - do_m, np.mean(pooled_boot_deltas, axis=0))
    rob_rows.append({
        "check": "7_pooled_genres_control",
        "n_stories": len(plots),
        "delta_bar": round(sb_pooled["est"], 5),
        "ci_lo": round(sb_pooled["ci_lo"], 5),
        "ci_hi": round(sb_pooled["ci_hi"], 5),
    })

    with (OUT_DIR / "p1_robustness_checks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rob_rows[0].keys()))
        w.writeheader()
        w.writerows(rob_rows)

    summary = {
        "paper": "Paper 1: Genre & Plot Homogenization",
        "n_stories": len(plots),
        "n_cells": len(cells),
        "table1": t1_rows,
        "table2_summary_by_genre": {
            g: {
                "mean_delta_D": round(float(np.mean([r["delta_D"] for r in t2_rows if r["genre"] == g])), 5),
                "models_negative_D": sum(1 for r in t2_rows if r["genre"] == g and r["delta_D"] < 0),
                "models_positive_D": sum(1 for r in t2_rows if r["genre"] == g and r["delta_D"] > 0),
                "mean_delta_Neff": round(float(np.mean([r["delta_Neff"] for r in t2_rows if r["genre"] == g])), 4),
            }
            for g in GENRES
        },
        "pooled_genres_control": {
            "D_within": round(dw_m, 5),
            "D_between": round(db_m, 5),
            "D_typed": round(d_typed, 5),
            "D_open": round(do_m, 5),
            "Delta_pooled": round(d_typed - do_m, 5),
            "Separation": round(db_m - dw_m, 5),
        },
        "robustness": rob_rows,
    }
    (OUT_DIR / "p1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Paper 1 analysis complete!", flush=True)


if __name__ == "__main__":
    main()
