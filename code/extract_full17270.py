"""Full 17,270-story extraction pipeline (reusing 1,712 calibration + 10 probe_none stories)."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/shared"))
sys.path.insert(0, str(ROOT / "code/sampling/src"))

from extraction_pipeline import (  # noqa: E402
    ALLOWED_LABELS,
    PLOT_FIELDS,
    build_plot_text,
    parse_json_response,
    validate_extraction_record,
)
from interface_test import NoRedirect, read_dotenv  # noqa: E402

QUALITY_CSV = ROOT / "deliverables/01_data_repair_and_audit/quality_flags_final_20261126.csv"
PROMPT_FILE = ROOT / "config/prompts/extraction_v1.txt"
CALIB_PARSED = ROOT / "results/calibration1728/extraction_kimi_k3/parsed"
PROBE_DIR = ROOT / "results/full17270/probe_none_10"
RUN_DIR = ROOT / "results/full17270/extraction_kimi_k3"
MANIFEST_CSV = ROOT / "data/full17270/manifest.csv"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def json_bytes(d: object) -> bytes:
    return (json.dumps(d, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def save_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def build_manifest() -> list[dict]:
    rows = []
    with QUALITY_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["exclusion_decision"] == "keep":
                rows.append({
                    "story_id": r["story_id"],
                    "model": r["model"],
                    "country": r["country"],
                    "genre": r["genre"],
                    "wording": r["wording"],
                    "replicate": r["replicate"],
                    "batch": r["batch"],
                    "word_count": r["word_count"],
                    "story_path": f"sampling_results/{r['model']}/stories/{r['story_id']}.txt",
                })
    rows.sort(key=lambda x: x["story_id"])
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def seed_existing(manifest: list[dict], output: Path) -> int:
    parsed_dir = output / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    seeded = 0

    calib_by_sid = {}
    if CALIB_PARSED.exists():
        for p in CALIB_PARSED.glob("C*.json"):
            rec = json.loads(p.read_text(encoding="utf-8"))
            calib_by_sid[rec["story_id"]] = (rec, str(p.relative_to(ROOT)))

    probe_by_sid = {}
    if PROBE_DIR.exists():
        for p in PROBE_DIR.glob("*.json"):
            rec = json.loads(p.read_text(encoding="utf-8"))
            probe_by_sid[rec["story_id"]] = (rec, str(p.relative_to(ROOT)))

    for row in manifest:
        sid = row["story_id"]
        target = parsed_dir / f"{sid}.json"
        if target.exists():
            continue
        if sid in calib_by_sid:
            orig, src = calib_by_sid[sid]
            new_rec = dict(orig)
            new_rec["reused_from"] = src
            save_atomic(target, json_bytes(new_rec))
            seeded += 1
        elif sid in probe_by_sid:
            orig, src = probe_by_sid[sid]
            raw = orig.get("raw", {})
            new_rec = {
                "story_id": sid,
                "model": raw.get("model", "moonshotai/kimi-k3"),
                "extraction": orig["extraction"],
                "validation": orig["validation"],
                "usage": orig.get("usage"),
                "finish_reason": (raw.get("choices") or [{}])[0].get("finish_reason"),
                "response_id": raw.get("id"),
                "reused_from": src,
                "completed_at": now(),
            }
            save_atomic(target, json_bytes(new_rec))
            seeded += 1
    return seeded


def export_summary(manifest: list[dict], output: Path) -> dict:
    parsed_dir = output / "parsed"
    plots_rows = []
    valid_cnt = 0
    anon_ok = 0
    costs = []

    for row in manifest:
        sid = row["story_id"]
        p = parsed_dir / f"{sid}.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        ext = rec["extraction"]
        val = rec.get("validation") or validate_extraction_record(ext)
        if val["valid"]:
            valid_cnt += 1
        if val["anonymization_ok"]:
            anon_ok += 1
        u = rec.get("usage") or {}
        if u.get("cost") is not None:
            costs.append(float(u["cost"]))
        labels = ext["labels"]
        plots_rows.append({
            "story_id": sid,
            "model": row["model"],
            "country": row["country"],
            "genre": row["genre"],
            "wording": row["wording"],
            "replicate": row["replicate"],
            "extraction_model": rec.get("model", ""),
            **{f: ext[f].strip() for f in PLOT_FIELDS},
            "plot_text": build_plot_text(ext),
            "ending_type": labels["ending_type"],
            "conflict_type": labels["conflict_type"],
            "narrative_person": labels["narrative_person"],
            "narrative_order": labels["narrative_order"],
            "protagonist_gender": labels["protagonist_gender"],
            "anonymization_ok": val["anonymization_ok"],
        })

    if plots_rows:
        csv_name = "plots.csv" if len(plots_rows) == len(manifest) else "plots_partial.csv"
        csv_path = output / csv_name
        tmp = csv_path.with_name(csv_name + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(plots_rows[0].keys()))
            w.writeheader()
            w.writerows(plots_rows)
        os.replace(tmp, csv_path)

    summary = {
        "total_retained": len(manifest),
        "completed_count": len(plots_rows),
        "remaining_count": len(manifest) - len(plots_rows),
        "valid_count": valid_cnt,
        "anonymization_ok_count": anon_ok,
        "known_openrouter_cost_usd": round(sum(costs), 4),
        "generated_at": now(),
    }
    save_atomic(output / "quality_summary.json", json_bytes(summary))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--model", default="moonshotai/kimi-k3")
    args = p.parse_args()

    manifest = build_manifest()
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    env = read_dotenv(ROOT / ".env")
    secret = env["openrouter_key"]
    base = env.get("openrouter_base_url", "https://openrouter.ai/api/v1").rstrip("/")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with (RUN_DIR / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seeded = seed_existing(manifest, RUN_DIR)
        done = {p.stem for p in (RUN_DIR / "parsed").glob("*.json")}
        pending = [r for r in manifest if r["story_id"] not in done]
        if args.limit is not None:
            pending = pending[: args.limit]
        print(f"Manifest={len(manifest)}, seeded={seeded}, already_done={len(done)}, pending={len(pending)}", flush=True)

        state_lock = threading.Lock()
        stop_event = threading.Event()
        completed_count = len(done)
        errors: list[str] = []

        def process_one(row: dict) -> None:
            nonlocal completed_count
            if stop_event.is_set():
                return
            sid = row["story_id"]
            story_text = (ROOT / row["story_path"]).read_text(encoding="utf-8")
            attempts = RUN_DIR / "attempts" / sid
            attempts.mkdir(parents=True, exist_ok=True)
            next_idx = max((int(p.name.split(".")[0]) for p in attempts.glob("*.request.json")), default=0) + 1
            opener = urllib.request.build_opener(NoRedirect)

            for idx in range(next_idx, next_idx + 3):
                if stop_event.is_set():
                    return
                req_file = attempts / f"{idx:03d}.request.json"
                resp_file = attempts / f"{idx:03d}.response.json"
                payload = {
                    "model": args.model,
                    "temperature": 0,
                    "max_tokens": args.max_tokens,
                    "stream": False,
                    "reasoning": {"effort": "none"},
                    "messages": [{"role": "user", "content": prompt.replace("{STORY}", story_text)}],
                }
                save_atomic(req_file, json_bytes(payload))
                start = now()
                req = urllib.request.Request(
                    base + "/chat/completions",
                    json.dumps(payload).encode("utf-8"),
                    headers={"Authorization": "Bearer " + secret, "Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with opener.open(req, timeout=args.timeout) as resp:
                        http_status = resp.status
                        raw = resp.read().decode("utf-8", "replace")
                except urllib.error.HTTPError as err:
                    raw = err.read().decode("utf-8", "replace").replace(secret, "[REDACTED]")
                    save_atomic(resp_file, json_bytes({"started_at": start, "finished_at": now(), "http_status": err.code, "body": raw}))
                    if err.code == 402:
                        if "in_flight_budget_exhausted" in raw:
                            time.sleep(5)
                            continue
                        stop_event.set()
                        raise RuntimeError(f"{sid}: HTTP 402 credits exhausted") from None
                    if err.code == 429:
                        time.sleep(3 * (idx - next_idx + 1))
                        continue
                    raise RuntimeError(f"{sid}: HTTP {err.code}") from None
                except Exception as err:
                    save_atomic(attempts / f"{idx:03d}.unknown.json", json_bytes({"started_at": start, "finished_at": now(), "error": repr(err)}))
                    time.sleep(2)
                    continue

                save_atomic(resp_file, json_bytes({"started_at": start, "finished_at": now(), "http_status": http_status, "body": raw}))
                body = json.loads(raw)
                choice = (body.get("choices") or [{}])[0]
                if choice.get("finish_reason") == "length":
                    raise RuntimeError(f"{sid}: truncated finish_reason=length")
                content = (choice.get("message") or {}).get("content")
                try:
                    if not isinstance(content, str):
                        raise ValueError("Empty content")
                    parsed = parse_json_response(content)
                    val = validate_extraction_record(parsed)
                    if not val["valid"]:
                        raise ValueError("; ".join(val["errors"]))
                except Exception as exc:
                    save_atomic(attempts / f"{idx:03d}.invalid.json", json_bytes({"error": repr(exc), "at": now()}))
                    continue

                rec = {
                    "story_id": sid,
                    "model": body.get("model", args.model),
                    "response_id": body.get("id"),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": body.get("usage"),
                    "extraction": parsed,
                    "validation": val,
                    "completed_at": now(),
                }
                save_atomic(RUN_DIR / "parsed" / f"{sid}.json", json_bytes(rec))
                with state_lock:
                    completed_count += 1
                    if completed_count % 50 == 0 or completed_count == len(manifest):
                        print(f"Progress: {completed_count}/{len(manifest)}", flush=True)
                return
            raise RuntimeError(f"{sid}: retries exhausted")

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(process_one, row): row["story_id"] for row in pending}
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as exc:
                    errors.append(str(exc))

        summary = export_summary(manifest, RUN_DIR)
        print("Summary:", json.dumps(summary, indent=2), flush=True)
        if errors:
            save_atomic(RUN_DIR / "last_errors.json", json_bytes(errors[:100]))
            print(f"Stopped with {len(errors)} errors (first 5): {errors[:5]}", flush=True)


if __name__ == "__main__":
    main()
