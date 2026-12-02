"""Build data/calibration1728/manifest.csv, input_stories.jsonl, and manifest_summary.json.

Selects up to 2 lowest-replicate retained stories per (model, country, genre, wording) cell:
- Non-Gemini models: lowest 2 replicates from exclusion_decision == 'keep' (720 cells * 2 = 1,440).
- Gemini-3.8-Flash: strictly from batch == 'gemini-3_8-flash_formal_fcb0996a26ff' and
  exclusion_decision == 'keep' (130 cells * 2 + 12 cells * 1 + 2 cells * 0 = 272).
Total = 1,712 stories.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUALITY_CSV = ROOT / "deliverables/01_data_repair_and_audit/quality_flags_final_20261126.csv"
REQUESTS_CSV = ROOT / "deliverables/01_data_repair_and_audit/requests.csv"
EXT96_DIR = ROOT / "results/extraction96/kimi-k3/parsed"
OUT_DIR = ROOT / "data/calibration1728"

GEMINI_API_BATCH = "gemini-3_8-flash_formal_fcb0996a26ff"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with QUALITY_CSV.open(newline="", encoding="utf-8") as f:
        qf_rows = list(csv.DictReader(f))

    with REQUESTS_CSV.open(newline="", encoding="utf-8") as f:
        req_map = {r["story_id"]: r for r in csv.DictReader(f)}

    ext96_map = {}
    for p in sorted(EXT96_DIR.glob("S*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        ext96_map[rec["story_id"]] = {"code96": rec["code"], "path": str(p.relative_to(ROOT))}

    all_models = sorted({r["model"] for r in qf_rows})
    all_countries = sorted({r["country"] for r in qf_rows})
    all_genres = sorted({r["genre"] for r in qf_rows})
    all_wordings = sorted({r["wording"] for r in qf_rows})

    cells: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in qf_rows:
        if r["exclusion_decision"] != "keep":
            continue
        if r["model"] == "Gemini-3.8-Flash" and r["batch"] != GEMINI_API_BATCH:
            continue
        key = (r["model"], r["country"], r["genre"], r["wording"])
        cells[key].append(r)

    selected_rows = []
    single_story_cells = []
    zero_story_cells = []

    for m in all_models:
        for c in all_countries:
            for g in all_genres:
                for w in all_wordings:
                    key = (m, c, g, w)
                    candidates = sorted(cells.get(key, []), key=lambda r: int(r["replicate"]))
                    picked = candidates[:2]
                    if len(picked) == 0:
                        zero_story_cells.append({"model": m, "country": c, "genre": g, "wording": w})
                    elif len(picked) == 1:
                        single_story_cells.append({
                            "model": m, "country": c, "genre": g, "wording": w,
                            "replicate": int(picked[0]["replicate"]),
                            "story_id": picked[0]["story_id"],
                        })
                    selected_rows.extend(picked)

    manifest_rows = []
    jsonl_lines = []
    reused_count = 0

    for idx, r in enumerate(selected_rows, start=1):
        code = f"C{idx:04d}"
        sid = r["story_id"]
        model = r["model"]
        story_path = ROOT / "sampling_results" / model / "stories" / f"{sid}.txt"
        if not story_path.exists():
            raise FileNotFoundError(f"Missing story text: {story_path}")
        story_text = story_path.read_text(encoding="utf-8")
        story_hash = sha256_bytes(story_text.encode("utf-8"))

        req = req_map.get(sid)
        if req is None:
            raise KeyError(f"Missing story_id in requests.csv: {sid}")

        ext96_info = ext96_map.get(sid)
        if ext96_info is not None:
            reused_count += 1

        manifest_rows.append({
            "code": code,
            "story_id": sid,
            "model": model,
            "country": r["country"],
            "genre": r["genre"],
            "wording": r["wording"],
            "replicate": int(r["replicate"]),
            "batch": r["batch"],
            "config_version": r["config_version"],
            "word_count": r["word_count"],
            "requested_model": req["requested_model"],
            "stage": req["stage"],
            "story_sha256": story_hash,
            "source_path": str(story_path.relative_to(ROOT)),
            "in_extraction96": ext96_info is not None,
            "extraction96_code": ext96_info["code96"] if ext96_info else "",
        })

        jsonl_lines.append(json.dumps({
            "code": code,
            "story_id": sid,
            "model": model,
            "country": r["country"],
            "genre": r["genre"],
            "wording": r["wording"],
            "replicate": int(r["replicate"]),
            "batch": r["batch"],
            "story": story_text,
            "story_sha256": story_hash,
            "source_path": str(story_path.relative_to(ROOT)),
        }, ensure_ascii=False))

    manifest_path = OUT_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    jsonl_path = OUT_DIR / "input_stories.jsonl"
    jsonl_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")
    jsonl_path.write_bytes(jsonl_bytes)

    model_counts = dict(Counter(r["model"] for r in manifest_rows))
    summary = {
        "total_stories": len(manifest_rows),
        "total_design_cells": len(all_models) * len(all_countries) * len(all_genres) * len(all_wordings),
        "model_counts": model_counts,
        "gemini_rule": f"Strictly batch == '{GEMINI_API_BATCH}' and exclusion_decision == 'keep'",
        "gemini_single_story_cells_count": len(single_story_cells),
        "gemini_single_story_cells": single_story_cells,
        "gemini_zero_story_cells_count": len(zero_story_cells),
        "gemini_zero_story_cells": zero_story_cells,
        "reused_from_extraction96_count": reused_count,
        "input_stories_sha256": sha256_bytes(jsonl_bytes),
        "manifest_csv_sha256": sha256_bytes(manifest_path.read_bytes()),
    }
    (OUT_DIR / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in ("gemini_single_story_cells",)}, indent=2))


if __name__ == "__main__":
    main()
