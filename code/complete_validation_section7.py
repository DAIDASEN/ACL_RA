"""Complete the Section 7 validation benchmark using glm-5.2 (temperature=0).

1. Reuses existing pair JSONs (R001..R100) and audit JSONs (S001..S050) in
   results/validation_llm/glm-5.2/ and runs glm-5.2 via Poe API on the remaining
   pairs (R101..R192) and stories (S051..S096).
2. Computes and saves:
   - results/validation_llm/glm-5.2/validation_summary_section7.json
   - results/validation_llm/glm-5.2/validation_summary_section7.md
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import json
import math
import random
import re
import struct
import sys
import threading
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/sampling/src"))
from interface_test import NoRedirect, read_dotenv  # noqa: E402

from run_llm_validation_bench import (  # noqa: E402
    ALLOWED_JUDGMENTS,
    AUDIT_FIELDS,
    AUDIT_PROMPT,
    PAIR_PROMPT,
    call_poe,
    cohen_kappa,
    krippendorff_ordinal,
    parse_json,
    qwk,
    spearman,
)

PAIR_TYPES = ("T1_same_cell", "T2_diff_genre", "T3_diff_setting", "T4_diff_model")
BLOCKS = [str(i) for i in range(1, 13)]


def load_npy_float32(path: Path) -> list[list[float]]:
    """Load a 2D little-endian float32 C-order .npy array using pure Python."""
    with path.open("rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Invalid NPY magic in {path}")
        ver = struct.unpack("BB", f.read(2))
        hlen = struct.unpack("<H", f.read(2))[0] if ver == (1, 0) else struct.unpack("<I", f.read(4))[0]
        header = ast.literal_eval(f.read(hlen).decode("latin1").strip())
        if header["descr"] != "<f4" or header["fortran_order"]:
            raise ValueError(f"Unsupported NPY format in {path}: {header}")
        rows, cols = header["shape"]
        data = f.read(rows * cols * 4)
    flat = struct.unpack(f"<{rows * cols}f", data)
    return [list(flat[i * cols : (i + 1) * cols]) for i in range(rows)]


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def build_tfidf_vectors(texts: dict[str, str]) -> dict[str, dict[str, float]]:
    """Compute L2-normalized smooth-IDF TF-IDF vectors over texts keyed by story code."""
    codes = sorted(texts.keys())
    n_docs = len(codes)
    tokenized: dict[str, Counter[str]] = {}
    df: Counter[str] = Counter()
    for c in codes:
        toks = re.findall(r"\b\w+\b", texts[c].lower())
        tf = Counter(toks)
        tokenized[c] = tf
        for term in tf:
            df[term] += 1
    idf = {term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()}
    vecs: dict[str, dict[str, float]] = {}
    for c in codes:
        raw = {term: cnt * idf[term] for term, cnt in tokenized[c].items()}
        norm = math.sqrt(sum(v * v for v in raw.values()))
        vecs[c] = {term: v / norm for term, v in raw.items()} if norm > 0 else {}
    return vecs


def sparse_cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2[k] for k, val in v1.items() if k in v2)


def load_existents_sets(codes: list[str]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for c in codes:
        d = json.loads((ROOT / f"results/extraction96/kimi-k3/parsed/{c}.json").read_text())
        ex = d["extraction"]["existents"]
        items: set[str] = set()
        for k in ("names", "places", "cultural_items"):
            for val in ex.get(k, []):
                s = str(val).strip().lower()
                if s:
                    items.add(s)
        out[c] = items
    return out


def load_sampling_key_stories(xlsx_path: Path) -> dict[str, dict[str, str]]:
    """Read sheet2 ('正式故事') from sampling_key_PI_and_RA_only.xlsx without openpyxl."""
    with zipfile.ZipFile(xlsx_path) as z:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root:
                ss.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
        ws = ET.fromstring(z.read("xl/worksheets/sheet2.xml"))
        rows: list[list[str]] = []
        for row in ws.iter():
            if row.tag.endswith("}row"):
                vals: list[str] = []
                for c in row:
                    t = c.attrib.get("t")
                    v = ""
                    for child in c:
                        if child.tag.endswith("}v") and child.text is not None:
                            v = child.text
                    if t == "s" and v != "":
                        v = ss[int(v)]
                    vals.append(v)
                rows.append(vals)
    header = rows[0]
    by_code: dict[str, dict[str, str]] = {}
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        rec = dict(zip(header, r))
        by_code[rec["code"]] = rec
    return by_code


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def block_bootstrap_spearman(
    items: list[dict[str, Any]],
    metric_key: str,
    target_key: str,
    n_boot: int = 5000,
    seed: int = 20261126,
) -> dict[str, Any]:
    by_block: dict[str, list[dict[str, Any]]] = {b: [] for b in BLOCKS}
    for it in items:
        by_block[str(it["block"])].append(it)
    active_blocks = [b for b in BLOCKS if by_block[b]]

    x_all = [float(it[metric_key]) for it in items]
    y_all = [float(it[target_key]) for it in items]
    point = spearman(x_all, y_all)

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        sampled_blocks = rng.choices(active_blocks, k=len(active_blocks))
        bx: list[float] = []
        by: list[float] = []
        for b in sampled_blocks:
            for it in by_block[b]:
                bx.append(float(it[metric_key]))
                by.append(float(it[target_key]))
        if len(set(bx)) <= 1 or len(set(by)) <= 1:
            continue
        boots.append(spearman(bx, by))
    boots.sort()
    return {
        "n": len(items),
        "spearman_rho": round(point, 4),
        "ci95_low": round(percentile(boots, 0.025), 4),
        "ci95_high": round(percentile(boots, 0.975), 4),
        "valid_bootstraps": len(boots),
    }


def summarize_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    for rec in records:
        for f in AUDIT_FIELDS:
            counts[rec["judgments"][f]["judgment"]] += 1
    total = sum(counts.values())
    return {
        "n_stories": len(records),
        "n_items": total,
        "counts": {j: counts.get(j, 0) for j in ("correct", "minor_issue", "major_error", "not_judgeable")},
        "rates": {
            j: round(counts.get(j, 0) / total, 4) if total else 0.0
            for j in ("correct", "minor_issue", "major_error", "not_judgeable")
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="glm-5.2")
    p.add_argument("--workers", type=int, default=50)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261126)
    args = p.parse_args()

    env = read_dotenv(ROOT / ".env")
    api_key = env["poe_key"]
    base_url = env.get("poe_base_url", "https://api.poe.com/v1")

    stories = {
        r["code"]: r["story"]
        for r in (json.loads(line) for line in (ROOT / "data/coding/calibration96/input_stories.jsonl").read_text().splitlines())
    }
    pair_rows = list(csv.DictReader((ROOT / "data/Feedback/coder_A_pair_ratings.csv").open()))
    audit_rows = list(csv.DictReader((ROOT / "data/Feedback/coder_A_extraction_check.csv").open()))

    audit_by_code: dict[str, dict[str, dict[str, str]]] = {}
    for r in audit_rows:
        audit_by_code.setdefault(r["code"], {})[r["field"]] = {
            "ai_extracted": r["ai_extracted"],
            "human_judgment": r["human_judgment"].strip(),
        }
    audit_codes = sorted(audit_by_code.keys())

    out_dir = ROOT / "results/validation_llm" / args.model
    pair_dir = out_dir / "pairs"
    audit_dir = out_dir / "audit"
    pair_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    existing_pairs = sum(1 for r in pair_rows if (pair_dir / f"{r['pair_id']}.json").exists())
    existing_audits = sum(1 for c in audit_codes if (audit_dir / f"{c}.json").exists())
    print(f"Found existing: {existing_pairs}/{len(pair_rows)} pairs, {existing_audits}/{len(audit_codes)} audits", flush=True)

    def run_pair(r: dict[str, str]) -> dict[str, Any]:
        pid = r["pair_id"]
        fp = pair_dir / f"{pid}.json"
        if fp.exists():
            return json.loads(fp.read_text())
        prompt = PAIR_PROMPT.replace("{STORY_A}", stories[r["code_a"]]).replace("{STORY_B}", stories[r["code_b"]])
        last_err = ""
        hs_raw = r["human_score"].strip()
        human_score = int(float(hs_raw)) if hs_raw != "" else None
        for attempt in range(1, 4):
            try:
                resp = call_poe(base_url, api_key, args.model, prompt)
                content = resp["choices"][0]["message"]["content"]
                parsed = parse_json(content)
                score = int(parsed["score"])
                if score not in (0, 1, 2, 3):
                    raise ValueError(f"Invalid score: {score}")
                rec = {
                    "pair_id": pid,
                    "code_a": r["code_a"],
                    "code_b": r["code_b"],
                    "human_score": human_score,
                    "llm_score": score,
                    "llm_reason": str(parsed.get("reason", "")),
                    "returned_model": resp.get("model", ""),
                    "usage": resp.get("usage"),
                    "attempt": attempt,
                    "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
                fp.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
                return rec
            except Exception as exc:
                last_err = repr(exc)
        raise RuntimeError(f"Pair {pid} failed: {last_err}")

    def run_audit(code: str) -> dict[str, Any]:
        fp = audit_dir / f"{code}.json"
        if fp.exists():
            return json.loads(fp.read_text())
        items_txt = "\n".join(
            f"- {f}: {audit_by_code[code][f]['ai_extracted']}" for f in AUDIT_FIELDS
        )
        prompt = AUDIT_PROMPT.replace("{STORY}", stories[code]).replace("{ITEMS}", items_txt)
        last_err = ""
        for attempt in range(1, 4):
            try:
                resp = call_poe(base_url, api_key, args.model, prompt)
                content = resp["choices"][0]["message"]["content"]
                parsed = parse_json(content)
                judgments: dict[str, dict[str, str]] = {}
                for f in AUDIT_FIELDS:
                    j = str(parsed[f]["judgment"]).strip()
                    if j not in ALLOWED_JUDGMENTS:
                        raise ValueError(f"Invalid judgment {j} for {f}")
                    judgments[f] = {"judgment": j, "note": str(parsed[f].get("note", ""))}
                rec = {
                    "code": code,
                    "judgments": judgments,
                    "returned_model": resp.get("model", ""),
                    "usage": resp.get("usage"),
                    "attempt": attempt,
                    "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
                fp.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
                return rec
            except Exception as exc:
                last_err = repr(exc)
        raise RuntimeError(f"Audit {code} failed: {last_err}")

    pair_results: list[dict[str, Any]] = []
    audit_results: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pfuts = {pool.submit(run_pair, r): r["pair_id"] for r in pair_rows}
        afuts = {pool.submit(run_audit, c): c for c in audit_codes}
        for fut in as_completed(pfuts):
            res = fut.result()
            with lock:
                pair_results.append(res)
                if len(pair_results) % 24 == 0 or len(pair_results) == len(pair_rows):
                    print(f"[Pairs] {len(pair_results)}/{len(pair_rows)}", flush=True)
        for fut in as_completed(afuts):
            res = fut.result()
            with lock:
                audit_results.append(res)
                if len(audit_results) % 16 == 0 or len(audit_results) == len(audit_codes):
                    print(f"[Audit] {len(audit_results)}/{len(audit_codes)}", flush=True)

    pair_results.sort(key=lambda x: x["pair_id"])
    audit_results.sort(key=lambda x: x["code"])
    pair_by_id = {r["pair_id"]: r for r in pair_results}
    audit_by_id = {r["code"]: r for r in audit_results}

    # 1. Human vs glm-5.2 alignment (100 pairs, 50 stories / 350 items)
    human_pair_rows = [r for r in pair_results if r["human_score"] is not None]
    h_scores = [int(r["human_score"]) for r in human_pair_rows]
    l_scores_100 = [int(r["llm_score"]) for r in human_pair_rows]
    exact_pair = sum(a == b for a, b in zip(h_scores, l_scores_100)) / len(h_scores)
    within1_pair = sum(abs(a - b) <= 1 for a, b in zip(h_scores, l_scores_100)) / len(h_scores)

    human_audit_codes = [c for c in audit_codes if all(audit_by_code[c][f]["human_judgment"] != "" for f in AUDIT_FIELDS)]
    h_aud, l_aud_50 = [], []
    for c in human_audit_codes:
        for f in AUDIT_FIELDS:
            h_aud.append(audit_by_code[c][f]["human_judgment"])
            l_aud_50.append(audit_by_id[c]["judgments"][f]["judgment"])
    exact_aud = sum(a == b for a, b in zip(h_aud, l_aud_50)) / len(h_aud)
    kappa_aud = cohen_kappa(h_aud, l_aud_50)

    human_vs_llm = {
        "pairs": {
            "n": len(human_pair_rows),
            "exact_agreement": round(exact_pair, 4),
            "within_1_agreement": round(within1_pair, 4),
            "quadratic_weighted_kappa": round(qwk(h_scores, l_scores_100), 4),
            "krippendorff_alpha_ordinal": round(krippendorff_ordinal(h_scores, l_scores_100), 4),
            "spearman_rho": round(spearman([float(x) for x in h_scores], [float(x) for x in l_scores_100]), 4),
            "human_dist": dict(sorted(Counter(h_scores).items())),
            "llm_dist": dict(sorted(Counter(l_scores_100).items())),
        },
        "extraction_audit": {
            "n_stories": len(human_audit_codes),
            "n_items": len(h_aud),
            "exact_agreement": round(exact_aud, 4),
            "cohen_kappa": round(kappa_aud, 4),
            "human_major_error_rate": round(h_aud.count("major_error") / len(h_aud), 4),
            "llm_major_error_rate": round(l_aud_50.count("major_error") / len(l_aud_50), 4),
            "human_dist": dict(Counter(h_aud)),
            "llm_dist": dict(Counter(l_aud_50)),
        },
    }

    # 2. Compute pairwise similarity metrics across all 192 pairs
    pp_raw = json.loads((ROOT / "data/coding/calibration96/pairs_private.json").read_text())[1:]
    pp_map = {r["A"]: {"pair_type": r["F"], "block": r["G"], "code_a": r["B"], "code_b": r["C"]} for r in pp_raw}

    uhhlt_dir = ROOT / "results/embeddings96/uhhlt__story-emb"
    e5_dir = ROOT / "results/embeddings96/intfloat__e5-mistral-7b-instruct"
    uhhlt_ids = [r["code"] for r in json.loads((uhhlt_dir / "ids.json").read_text())]
    e5_ids = [r["code"] for r in json.loads((e5_dir / "ids.json").read_text())]
    uhhlt_idx = {c: i for i, c in enumerate(uhhlt_ids)}
    e5_idx = {c: i for i, c in enumerate(e5_ids)}

    uhhlt_plot = load_npy_float32(uhhlt_dir / "plot_text.npy")
    uhhlt_orig = load_npy_float32(uhhlt_dir / "original_text.npy")
    e5_plot = load_npy_float32(e5_dir / "plot_text.npy")
    e5_orig = load_npy_float32(e5_dir / "original_text.npy")

    tfidf_vecs = build_tfidf_vectors(stories)
    existents_sets = load_existents_sets(sorted(stories.keys()))

    pair_records: list[dict[str, Any]] = []
    for pid in sorted(pp_map.keys()):
        meta = pp_map[pid]
        ca, cb = meta["code_a"], meta["code_b"]
        pr_rec = pair_by_id[pid]
        assert pr_rec["code_a"] == ca and pr_rec["code_b"] == cb

        ex_a, ex_b = existents_sets[ca], existents_sets[cb]
        jacc_sim = len(ex_a & ex_b) / len(ex_a | ex_b) if (ex_a | ex_b) else 0.0

        pair_records.append({
            "pair_id": pid,
            "pair_type": meta["pair_type"],
            "block": meta["block"],
            "llm_score": pr_rec["llm_score"],
            "human_score": pr_rec["human_score"],
            "uhhlt_story_emb_plot_text": cosine_sim(uhhlt_plot[uhhlt_idx[ca]], uhhlt_plot[uhhlt_idx[cb]]),
            "uhhlt_story_emb_original_text": cosine_sim(uhhlt_orig[uhhlt_idx[ca]], uhhlt_orig[uhhlt_idx[cb]]),
            "e5_mistral_plot_text": cosine_sim(e5_plot[e5_idx[ca]], e5_plot[e5_idx[cb]]),
            "e5_mistral_original_text": cosine_sim(e5_orig[e5_idx[ca]], e5_orig[e5_idx[cb]]),
            "tfidf_cosine_sim": sparse_cosine(tfidf_vecs[ca], tfidf_vecs[cb]),
            "existents_jaccard_sim": jacc_sim,
            "existents_jaccard_dist": 1.0 - jacc_sim,
        })

    metrics = [
        ("uhhlt_story_emb_plot_text", "uhhlt/story-emb (plot_text)"),
        ("uhhlt_story_emb_original_text", "uhhlt/story-emb (original_text)"),
        ("e5_mistral_plot_text", "intfloat/e5-mistral-7b-instruct (plot_text)"),
        ("e5_mistral_original_text", "intfloat/e5-mistral-7b-instruct (original_text)"),
        ("tfidf_cosine_sim", "TF-IDF cosine similarity (raw story)"),
        ("existents_jaccard_sim", "Existents Jaccard similarity"),
        ("existents_jaccard_dist", "Existents Jaccard distance (1 - Jaccard)"),
    ]

    def eval_metrics_on_subset(sub_records: list[dict[str, Any]], target_key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mkey, _ in metrics:
            res = {
                "overall": block_bootstrap_spearman(sub_records, mkey, target_key, args.n_boot, args.seed),
                "by_type": {},
            }
            for pt in PAIR_TYPES:
                pt_recs = [r for r in sub_records if r["pair_type"] == pt]
                res["by_type"][pt] = block_bootstrap_spearman(pt_recs, mkey, target_key, args.n_boot, args.seed)
            out[mkey] = res
        return out

    human_subset_records = [r for r in pair_records if r["human_score"] is not None]
    correlation_benchmark = {
        "bootstrap": {"method": "12-block bootstrap (blocks 1..12)", "n_boot": args.n_boot, "seed": args.seed},
        "full_192_vs_glm5_2": eval_metrics_on_subset(pair_records, "llm_score"),
        "human_100_vs_human": eval_metrics_on_subset(human_subset_records, "human_score"),
        "human_100_vs_glm5_2": eval_metrics_on_subset(human_subset_records, "llm_score"),
    }

    # 3. Full 96-story (672 items) extraction audit summary from glm-5.2
    story_meta = load_sampling_key_stories(ROOT / "data/coding/private/sampling_key_PI_and_RA_only.xlsx")

    by_field: dict[str, Any] = {}
    for f in AUDIT_FIELDS:
        fc = Counter(audit_by_id[c]["judgments"][f]["judgment"] for c in audit_codes)
        tot = len(audit_codes)
        by_field[f] = {
            "n": tot,
            "counts": {j: fc.get(j, 0) for j in ("correct", "minor_issue", "major_error", "not_judgeable")},
            "rates": {j: round(fc.get(j, 0) / tot, 4) for j in ("correct", "minor_issue", "major_error", "not_judgeable")},
        }

    models_list = sorted({story_meta[c]["model"] for c in audit_codes})
    by_model = {
        m: summarize_audit([audit_by_id[c] for c in audit_codes if story_meta[c]["model"] == m])
        for m in models_list
    }
    countries_list = sorted({story_meta[c]["country"] for c in audit_codes})
    by_country = {
        cty: summarize_audit([audit_by_id[c] for c in audit_codes if story_meta[c]["country"] == cty])
        for cty in countries_list
    }

    full_audit_summary = {
        "overall": summarize_audit(audit_results),
        "by_field": by_field,
        "by_model": by_model,
        "by_country": by_country,
    }

    summary = {
        "model": args.model,
        "returned_models": sorted({r["returned_model"] for r in pair_results + audit_results}),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "human_vs_glm5_2": human_vs_llm,
        "correlation_benchmark": correlation_benchmark,
        "full_96_extraction_audit": full_audit_summary,
    }

    json_path = out_dir / "validation_summary_section7.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    # Build Markdown report
    lines: list[str] = []
    lines.append("# Section 7 Validation Summary (`glm-5.2`, `temperature=0`)")
    lines.append("")
    lines.append(f"- **Model**: `{args.model}` (returned: `{', '.join(summary['returned_models'])}`)")
    lines.append(f"- **Pairs evaluated**: {len(pair_results)} (100 human-annotated + 92 additional)")
    lines.append(f"- **Extraction audits**: {len(audit_results)} stories / {len(audit_results) * 7} items (50 human-annotated + 46 additional)")
    lines.append("")

    hp = human_vs_llm["pairs"]
    ha = human_vs_llm["extraction_audit"]
    lines.append("## 1. Human vs `glm-5.2` Alignment")
    lines.append("")
    lines.append(f"### Pairwise Plot Similarity (n = {hp['n']})")
    lines.append(f"- Exact agreement: **{hp['exact_agreement']:.4f}**")
    lines.append(f"- Within-1 agreement: **{hp['within_1_agreement']:.4f}**")
    lines.append(f"- Quadratic Weighted Kappa (QWK): **{hp['quadratic_weighted_kappa']:.4f}**")
    lines.append(f"- Krippendorff's alpha (ordinal): **{hp['krippendorff_alpha_ordinal']:.4f}**")
    lines.append(f"- Spearman rho: **{hp['spearman_rho']:.4f}**")
    lines.append(f"- Human score distribution: `{hp['human_dist']}`")
    lines.append(f"- `glm-5.2` score distribution: `{hp['llm_dist']}`")
    lines.append("")
    lines.append(f"### Extraction Audit (n = {ha['n_stories']} stories, {ha['n_items']} items)")
    lines.append(f"- Exact agreement: **{ha['exact_agreement']:.4f}** (Cohen's kappa: `{ha['cohen_kappa']:.4f}`)")
    lines.append(f"- Human `major_error` rate: **{ha['human_major_error_rate']:.4f}** | `glm-5.2` `major_error` rate: **{ha['llm_major_error_rate']:.4f}**")
    lines.append(f"- Human distribution: `{ha['human_dist']}`")
    lines.append(f"- `glm-5.2` distribution: `{ha['llm_dist']}`")
    lines.append("")

    def fmt_ci(d: dict[str, Any]) -> str:
        return f"{d['spearman_rho']:.4f} [{d['ci95_low']:.4f}, {d['ci95_high']:.4f}]"

    lines.append("## 2. Pairwise Correlation Benchmark (12-block bootstrap 95% CI, 5000 resamples, seed 20261126)")
    lines.append("")
    lines.append("> Note: Similarity metrics correlate positively with 0–3 plot similarity; `distance = 1 - similarity` has exact negated rho (`-rho`).")
    lines.append("")
    lines.append("### Full 192 Pairs vs `glm-5.2`")
    lines.append("| Metric | Overall (n=192) | T1_same_cell (n=48) | T2_diff_genre (n=48) | T3_diff_setting (n=48) | T4_diff_model (n=48) |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    f192 = correlation_benchmark["full_192_vs_glm5_2"]
    for mkey, label in metrics:
        ov = fmt_ci(f192[mkey]["overall"])
        pts = [fmt_ci(f192[mkey]["by_type"][pt]) for pt in PAIR_TYPES]
        lines.append(f"| {label} | {ov} | {' | '.join(pts)} |")
    lines.append("")

    lines.append("### Human-Annotated 100 Pairs: vs Human vs `glm-5.2` (Overall n=100)")
    lines.append("| Metric | vs Human (n=100) | vs `glm-5.2` (n=100) |")
    lines.append("| --- | --- | --- |")
    h100_h = correlation_benchmark["human_100_vs_human"]
    h100_l = correlation_benchmark["human_100_vs_glm5_2"]
    for mkey, label in metrics:
        lines.append(f"| {label} | {fmt_ci(h100_h[mkey]['overall'])} | {fmt_ci(h100_l[mkey]['overall'])} |")
    lines.append("")

    lines.append("## 3. Full 96-Story (672 Items) Extraction Audit Summary (`glm-5.2`)")
    lines.append("")
    ov_a = full_audit_summary["overall"]
    lines.append(
        f"- **Overall (96 stories, 672 items)**: "
        f"correct = {ov_a['counts']['correct']} ({ov_a['rates']['correct']:.4f}), "
        f"minor_issue = {ov_a['counts']['minor_issue']} ({ov_a['rates']['minor_issue']:.4f}), "
        f"major_error = {ov_a['counts']['major_error']} ({ov_a['rates']['major_error']:.4f}), "
        f"not_judgeable = {ov_a['counts']['not_judgeable']} ({ov_a['rates']['not_judgeable']:.4f})"
    )
    lines.append("")
    lines.append("### By Field (n=96 each)")
    lines.append("| Field | correct | minor_issue | major_error | not_judgeable |")
    lines.append("| --- | --- | --- | --- | --- |")
    for f in AUDIT_FIELDS:
        fd = full_audit_summary["by_field"][f]
        lines.append(
            f"| {f} | {fd['counts']['correct']} ({fd['rates']['correct']:.4f}) | "
            f"{fd['counts']['minor_issue']} ({fd['rates']['minor_issue']:.4f}) | "
            f"{fd['counts']['major_error']} ({fd['rates']['major_error']:.4f}) | "
            f"{fd['counts']['not_judgeable']} ({fd['rates']['not_judgeable']:.4f}) |"
        )
    lines.append("")
    lines.append("### By Model")
    lines.append("| Model | Stories | Items | correct | minor_issue | major_error | not_judgeable |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for m, md in full_audit_summary["by_model"].items():
        lines.append(
            f"| {m} | {md['n_stories']} | {md['n_items']} | "
            f"{md['counts']['correct']} ({md['rates']['correct']:.4f}) | "
            f"{md['counts']['minor_issue']} ({md['rates']['minor_issue']:.4f}) | "
            f"{md['counts']['major_error']} ({md['rates']['major_error']:.4f}) | "
            f"{md['counts']['not_judgeable']} ({md['rates']['not_judgeable']:.4f}) |"
        )
    lines.append("")
    lines.append("### By Country")
    lines.append("| Country | Stories | Items | correct | minor_issue | major_error | not_judgeable |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for cty, cd in full_audit_summary["by_country"].items():
        lines.append(
            f"| {cty} | {cd['n_stories']} | {cd['n_items']} | "
            f"{cd['counts']['correct']} ({cd['rates']['correct']:.4f}) | "
            f"{cd['counts']['minor_issue']} ({cd['rates']['minor_issue']:.4f}) | "
            f"{cd['counts']['major_error']} ({cd['rates']['major_error']:.4f}) | "
            f"{cd['counts']['not_judgeable']} ({cd['rates']['not_judgeable']:.4f}) |"
        )
    lines.append("")

    md_path = out_dir / "validation_summary_section7.md"
    md_path.write_text("\n".join(lines))
    print(f"Saved:\n- {json_path}\n- {md_path}", flush=True)


if __name__ == "__main__":
    main()
