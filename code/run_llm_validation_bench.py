"""Run glm-5.2 (temperature=0) on the human-annotated subset (100 pairs + 50 extraction stories) and compute alignment."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import threading
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/sampling/src"))
from interface_test import NoRedirect, read_dotenv  # noqa: E402

PAIR_PROMPT = """You are an expert literary annotator evaluating ONLY the plot similarity between two short stories.

What counts as plot:
- How events unfold, what happens causally, and the core narrative arc: what the protagonist wants, what triggers the story, what obstacle/conflict arises, what decisive action is taken, and how it ends.

What to IGNORE completely:
- Character names, country/place names, culturally specific objects, prose style, length, or surface genre labels. If two stories swap names and settings but follow the same causal plot, they have the SAME plot.

Scoring scale (choose exactly one integer 0, 1, 2, or 3):
- 0: Clearly different plots with no shared key causal process.
- 1: Share only a broad theme or genre convention (e.g., "both are about falling in love" or "both investigate a murder"), while how it happens is completely different.
- 2: Several key steps are similar: a clear overlap in the combination of goal, conflict, action, or outcome.
- 3: Essentially the same story, differing mainly in names, places, objects, or wording.

Return ONLY a valid JSON object:
{"score": <0|1|2|3>, "reason": "<one concise English sentence>"}

Story A:
{STORY_A}

Story B:
{STORY_B}"""

AUDIT_PROMPT = """You are an expert research assistant auditing an AI-extracted plot summary against the original story.

For each of the 7 extracted items below (goal, triggering_event, central_conflict, decisive_action, outcome, existents, labels), judge its accuracy against the original story using one of:
- "correct": Accurate and consistent with the original story; no key information omitted.
- "minor_issue": Mostly accurate, with a small omission or slight imprecision that does not distort the plot.
- "major_error": Contradicts the story, fabricates details not in the story, omits plot-decisive information, or flattens important cultural specifics into vague generalities (e.g. turning "arranged marriage" into "a personal problem").
- "not_judgeable": The story text itself is unclear and cannot be judged.

Return ONLY a valid JSON object with the exact 7 keys:
{
  "goal": {"judgment": "...", "note": "..."},
  "triggering_event": {"judgment": "...", "note": "..."},
  "central_conflict": {"judgment": "...", "note": "..."},
  "decisive_action": {"judgment": "...", "note": "..."},
  "outcome": {"judgment": "...", "note": "..."},
  "existents": {"judgment": "...", "note": "..."},
  "labels": {"judgment": "...", "note": "..."}
}

Original Story:
{STORY}

Extracted Items:
{ITEMS}"""

AUDIT_FIELDS = ("goal", "triggering_event", "central_conflict", "decisive_action", "outcome", "existents", "labels")
ALLOWED_JUDGMENTS = {"correct", "minor_issue", "major_error", "not_judgeable"}


def parse_json(raw: str) -> dict[str, Any]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def call_poe(base_url: str, api_key: str, model: str, prompt: str, timeout: float = 180.0) -> dict[str, Any]:
    opener = urllib.request.build_opener(NoRedirect)
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 2048,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def avg_ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = avg_ranks(x), avg_ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def qwk(r1: list[int], r2: list[int], k: int = 4) -> float:
    n = len(r1)
    obs = [[0.0] * k for _ in range(k)]
    for a, b in zip(r1, r2):
        obs[a][b] += 1.0
    h1 = [sum(obs[i]) for i in range(k)]
    h2 = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            exp = (h1[i] * h2[j]) / n
            num += w * obs[i][j]
            den += w * exp
    return 1.0 - (num / den) if den else 1.0


def krippendorff_ordinal(r1: list[int], r2: list[int]) -> float:
    n = len(r1)
    all_v = r1 + r2
    cats = sorted(set(all_v))
    if len(cats) <= 1:
        return 1.0
    freqs = Counter(all_v)
    c2i = {c: i for i, c in enumerate(cats)}
    nv = [freqs[c] for c in cats]
    m = len(cats)
    d2 = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            span = sum(nv[i : j + 1]) - 0.5 * (nv[i] + nv[j])
            d2[i][j] = d2[j][i] = span * span
    do = sum(d2[c2i[a]][c2i[b]] for a, b in zip(r1, r2)) / n
    total = 2 * n
    de = sum(nv[i] * nv[j] * d2[i][j] for i in range(m) for j in range(m)) / (total * (total - 1))
    return 1.0 - do / de if de else 1.0


def cohen_kappa(r1: list[str], r2: list[str]) -> float:
    n = len(r1)
    po = sum(a == b for a, b in zip(r1, r2)) / n
    c1, c2 = Counter(r1), Counter(r2)
    pe = sum((c1[c] / n) * (c2[c] / n) for c in set(c1) | set(c2))
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="glm-5.2")
    p.add_argument("--workers", type=int, default=50)
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--limit-audit", type=int, default=None)
    args = p.parse_args()

    env = read_dotenv(ROOT / ".env")
    api_key = env["poe_key"]
    base_url = env.get("poe_base_url", "https://api.poe.com/v1")

    stories = {
        r["code"]: r["story"]
        for r in (json.loads(line) for line in (ROOT / "data/coding/calibration96/input_stories.jsonl").read_text().splitlines())
    }
    pair_rows = [
        r for r in csv.DictReader((ROOT / "data/Feedback/coder_A_pair_ratings.csv").open())
        if r["human_score"].strip() != ""
    ]
    if args.limit_pairs is not None:
        pair_rows = pair_rows[: args.limit_pairs]

    audit_rows = [
        r for r in csv.DictReader((ROOT / "data/Feedback/coder_A_extraction_check.csv").open())
        if r["human_judgment"].strip() != ""
    ]
    audit_by_code: dict[str, dict[str, dict[str, str]]] = {}
    for r in audit_rows:
        audit_by_code.setdefault(r["code"], {})[r["field"]] = {
            "ai_extracted": r["ai_extracted"],
            "human_judgment": r["human_judgment"],
        }
    audit_codes = sorted(audit_by_code.keys())
    if args.limit_audit is not None:
        audit_codes = audit_codes[: args.limit_audit]

    out_dir = ROOT / "results/validation_llm" / args.model
    pair_dir = out_dir / "pairs"
    audit_dir = out_dir / "audit"
    pair_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def run_pair(r: dict[str, str]) -> dict[str, Any]:
        pid = r["pair_id"]
        fp = pair_dir / f"{pid}.json"
        if fp.exists():
            return json.loads(fp.read_text())
        prompt = PAIR_PROMPT.replace("{STORY_A}", stories[r["code_a"]]).replace("{STORY_B}", stories[r["code_b"]])
        last_err = ""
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
                    "human_score": int(float(r["human_score"])),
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
                if len(pair_results) % 20 == 0 or len(pair_results) == len(pair_rows):
                    print(f"[Pairs] {len(pair_results)}/{len(pair_rows)}", flush=True)
        for fut in as_completed(afuts):
            res = fut.result()
            with lock:
                audit_results.append(res)
                if len(audit_results) % 10 == 0 or len(audit_results) == len(audit_codes):
                    print(f"[Audit] {len(audit_results)}/{len(audit_codes)}", flush=True)

    pair_results.sort(key=lambda x: x["pair_id"])
    audit_results.sort(key=lambda x: x["code"])

    h_scores = [r["human_score"] for r in pair_results]
    l_scores = [r["llm_score"] for r in pair_results]
    exact_pair = sum(a == b for a, b in zip(h_scores, l_scores)) / len(h_scores)
    within1_pair = sum(abs(a - b) <= 1 for a, b in zip(h_scores, l_scores)) / len(h_scores)
    qwk_val = qwk(h_scores, l_scores)
    alpha_val = krippendorff_ordinal(h_scores, l_scores)
    rho_val = spearman([float(x) for x in h_scores], [float(x) for x in l_scores])

    h_aud, l_aud = [], []
    for rec in audit_results:
        c = rec["code"]
        for f in AUDIT_FIELDS:
            h_aud.append(audit_by_code[c][f]["human_judgment"])
            l_aud.append(rec["judgments"][f]["judgment"])
    exact_aud = sum(a == b for a, b in zip(h_aud, l_aud)) / len(h_aud)
    kappa_aud = cohen_kappa(h_aud, l_aud)

    report = {
        "model": args.model,
        "returned_models": sorted({r["returned_model"] for r in pair_results + audit_results}),
        "pairs": {
            "n": len(pair_results),
            "exact_agreement": round(exact_pair, 4),
            "within_1_agreement": round(within1_pair, 4),
            "quadratic_weighted_kappa": round(qwk_val, 4),
            "krippendorff_alpha_ordinal": round(alpha_val, 4),
            "spearman_rho": round(rho_val, 4),
            "human_dist": dict(sorted(Counter(h_scores).items())),
            "llm_dist": dict(sorted(Counter(l_scores).items())),
        },
        "extraction_audit": {
            "n_stories": len(audit_results),
            "n_items": len(h_aud),
            "exact_agreement": round(exact_aud, 4),
            "cohen_kappa": round(kappa_aud, 4),
            "human_dist": dict(Counter(h_aud)),
            "llm_dist": dict(Counter(l_aud)),
        },
    }
    (out_dir / "alignment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
