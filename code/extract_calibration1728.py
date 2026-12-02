"""Extract plot fields, existents, and labels for the calibration1728 (1,712-story) subset.

Reuses the 96 already-extracted stories from results/extraction96/kimi-k3/parsed/S*.json
without re-calling Poe API. Runs kimi-k3 (temperature=0, prompt=config/prompts/extraction_v1.txt)
for the remaining 1,616 stories with 50 concurrent workers.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import sys
import threading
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

INPUT_JSONL = ROOT / "data/calibration1728/input_stories.jsonl"
PROMPT_FILE = ROOT / "config/prompts/extraction_v1.txt"
EXT96_DIR = ROOT / "results/extraction96/kimi-k3"
RUN_DIR = ROOT / "results/calibration1728/extraction_kimi_k3"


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


def persist_raw(output: Path, path: Path, envelope: dict, code: str, attempt: int) -> None:
    save_atomic(path, json_bytes(envelope))
    entry = dict(code=code, attempt=attempt, **envelope)
    with (output / "extraction_raw.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def seed_reused_from_96(stories: list[dict], output: Path) -> int:
    parsed_dir = output / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)

    ext96_by_sid = {}
    for p in sorted((EXT96_DIR / "parsed").glob("S*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        ext96_by_sid[rec["story_id"]] = (rec, str(p.relative_to(ROOT)))

    reused = 0
    for row in stories:
        code = row["code"]
        target = parsed_dir / f"{code}.json"
        if target.exists():
            continue
        if row["story_id"] in ext96_by_sid:
            orig, orig_path = ext96_by_sid[row["story_id"]]
            if orig["story_sha256"] != row["story_sha256"]:
                raise ValueError(f"SHA mismatch for reused story {row['story_id']}")
            new_rec = dict(orig)
            new_rec["code"] = code
            new_rec["reused_from"] = orig_path
            new_rec["reused_at"] = now()
            save_atomic(target, json_bytes(new_rec))
            reused += 1
    return reused


def export_and_summarize(stories: list[dict], output: Path, pin: dict | None) -> dict:
    parsed_dir = output / "parsed"
    plots_rows = []
    json_valid = 0
    schema_valid = 0
    label_range_valid = 0
    anon_ok = 0
    leak_stories = []
    reused_count = 0
    model_mismatch = 0

    for row in stories:
        code = row["code"]
        p = parsed_dir / f"{code}.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        json_valid += 1
        if rec.get("reused_from"):
            reused_count += 1
        if pin and rec.get("model") != pin.get("returned_model"):
            model_mismatch += 1

        ext = rec["extraction"]
        val = validate_extraction_record(ext)
        if val["valid"]:
            schema_valid += 1
        labels = ext.get("labels", {})
        if all(labels.get(k) in allowed for k, allowed in ALLOWED_LABELS.items()):
            label_range_valid += 1
        if val["anonymization_ok"]:
            anon_ok += 1
        else:
            leak_stories.append({
                "code": code,
                "story_id": row["story_id"],
                "leaks": val["anonymization_leaks"],
            })

        plots_rows.append({
            "code": code,
            "story_id": row["story_id"],
            "model": row["model"],
            "country": row["country"],
            "genre": row["genre"],
            "wording": row["wording"],
            "replicate": row["replicate"],
            **{f: ext[f].strip() for f in PLOT_FIELDS},
            "plot_text": build_plot_text(ext),
            "ending_type": labels["ending_type"],
            "conflict_type": labels["conflict_type"],
            "narrative_person": labels["narrative_person"],
            "narrative_order": labels["narrative_order"],
            "protagonist_gender": labels["protagonist_gender"],
            "anonymization_ok": val["anonymization_ok"],
            "anonymization_leaks_count": len(val["anonymization_leaks"]),
        })

    if plots_rows:
        plots_path = output / "plots.csv"
        tmp_csv = plots_path.with_name("plots.csv.tmp")
        with tmp_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(plots_rows[0].keys()))
            w.writeheader()
            w.writerows(plots_rows)
        os.replace(tmp_csv, plots_path)

    summary = {
        "total_expected": len(stories),
        "completed_count": len(plots_rows),
        "reused_from_extraction96": reused_count,
        "newly_extracted": len(plots_rows) - reused_count,
        "json_valid_count": json_valid,
        "schema_valid_count": schema_valid,
        "label_range_valid_count": label_range_valid,
        "anonymization_ok_count": anon_ok,
        "anonymization_leak_story_count": len(leak_stories),
        "anonymization_leaks_sample": leak_stories[:20],
        "model_pin": pin,
        "model_mismatch_count": model_mismatch,
        "generated_at": now(),
    }
    save_atomic(output / "quality_summary.json", json_bytes(summary))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=50)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--provider", choices=["poe", "openrouter"], default="openrouter")
    p.add_argument("--model", default="moonshotai/kimi-k3")
    p.add_argument("--run-dir", type=Path, default=RUN_DIR)
    p.add_argument("--env-file", type=Path, default=ROOT / ".env")
    args = p.parse_args()

    stories = [json.loads(line) for line in INPUT_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    prompt_hash = sha256_bytes(PROMPT_FILE.read_bytes())
    if prompt.count("{STORY}") != 1:
        raise ValueError("Prompt must contain exactly one {STORY}")

    env = read_dotenv(args.env_file)
    if args.provider == "openrouter":
        secret = env.get("openrouter_key")
        base = env.get("openrouter_base_url", "https://openrouter.ai/api/v1").rstrip("/")
        if not secret:
            raise ValueError("Missing openrouter_key in .env")
    else:
        secret = env.get("poe_key")
        base = env.get("poe_base_url", "https://api.poe.com/v1").rstrip("/")
        if not secret:
            raise ValueError("Missing poe_key in .env")

    output = args.run_dir
    output.mkdir(parents=True, exist_ok=True)

    with (output / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        reused_now = seed_reused_from_96(stories, output)
        print(f"Seeded {reused_now} reused stories from extraction96", flush=True)

        pin_path = output / "model_pin.json"
        if not pin_path.exists() and (EXT96_DIR / "model_pin.json").exists():
            pin = json.loads((EXT96_DIR / "model_pin.json").read_text(encoding="utf-8"))
            save_atomic(pin_path, json_bytes(pin))
        else:
            pin = json.loads(pin_path.read_text(encoding="utf-8")) if pin_path.exists() else None

        run_cfg = {
            "requested_model": args.model,
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "endpoint": base + "/chat/completions",
            "prompt_file": str(PROMPT_FILE.relative_to(ROOT)),
            "prompt_sha256": prompt_hash,
            "input_stories_sha256": sha256_bytes(INPUT_JSONL.read_bytes()),
            "total_stories": len(stories),
            "workers": args.workers,
            "max_json_retries": 2,
        }
        save_atomic(output / "run_config.json", json_bytes(run_cfg))

        done = {p.stem for p in (output / "parsed").glob("C*.json")}
        pending = [r for r in stories if r["code"] not in done]
        print(f"Already completed: {len(done)}/{len(stories)}; pending API calls: {len(pending)}", flush=True)

        state_lock = threading.Lock()
        completed_count = len(done)
        errors: list[dict] = []

        def process_one(row: dict) -> None:
            nonlocal pin, completed_count
            code = row["code"]
            opener = urllib.request.build_opener(NoRedirect)
            attempts = output / "attempts" / code
            attempts.mkdir(parents=True, exist_ok=True)
            accepted = False

            existing_reqs = sorted(attempts.glob("*.request.json"))
            next_start_idx = max((int(p.name.split(".")[0]) for p in existing_reqs), default=0) + 1
            for index in range(next_start_idx, next_start_idx + 3):
                req_file = attempts / f"{index:03d}.request.json"
                resp_file = attempts / f"{index:03d}.response.json"
                inv_file = attempts / f"{index:03d}.invalid.json"

                payload = {
                    "model": args.model,
                    "temperature": 0,
                    "max_tokens": args.max_tokens,
                    "stream": False,
                    "messages": [{"role": "user", "content": prompt.replace("{STORY}", row["story"])}],
                }
                if args.provider == "openrouter":
                    payload["reasoning"] = {"effort": "low"}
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
                        headers = {
                            k: v for k, v in resp.headers.items()
                            if k.lower() in ["x-request-id", "request-id", "date", "x-poe-request-id"]
                        }
                except urllib.error.HTTPError as err:
                    raw = err.read().decode("utf-8", "replace").replace(secret, "[REDACTED]")
                    with state_lock:
                        persist_raw(output, resp_file, {
                            "started_at": start, "finished_at": now(),
                            "http_status": err.code, "body": raw,
                        }, code, index)
                    raise RuntimeError(f"{code}: HTTP {err.code}") from None
                except Exception as err:
                    save_atomic(attempts / f"{index:03d}.unknown.json", json_bytes({
                        "started_at": start, "finished_at": now(),
                        "outcome": "unknown", "error_type": type(err).__name__, "error": str(err),
                    }))
                    if index < next_start_idx + 2:
                        continue
                    raise RuntimeError(f"{code}: transport {type(err).__name__}") from None

                with state_lock:
                    persist_raw(output, resp_file, {
                        "started_at": start, "finished_at": now(),
                        "http_status": http_status, "headers": headers,
                        "body": raw.replace(secret, "[REDACTED]"),
                    }, code, index)

                body = json.loads(raw)
                actual = body.get("model")
                if not isinstance(actual, str) or not actual:
                    raise RuntimeError(f"{code}: missing model identity")

                with state_lock:
                    allowed_models = {pin["returned_model"], args.model} if pin else {args.model}
                    if pin and actual not in allowed_models and not (actual.endswith("kimi-k3") and pin["returned_model"].endswith("kimi-k3")):
                        raise RuntimeError(f"{code}: model drift {pin['returned_model']} -> {actual}")
                    if pin is None:
                        pin = {
                            "requested_model": args.model,
                            "returned_model": actual,
                            "system_fingerprint": body.get("system_fingerprint"),
                            "first_response_id": body.get("id"),
                            "observed_at": now(),
                        }
                        save_atomic(pin_path, json_bytes(pin))

                choice = body["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise RuntimeError(f"{code}: truncated finish_reason=length")
                content = choice.get("message", {}).get("content")

                try:
                    if not isinstance(content, str):
                        raise ValueError("Response content must be text")
                    parsed = parse_json_response(content)
                    if not isinstance(parsed, dict):
                        raise ValueError("JSON root must be an object")
                    validation = validate_extraction_record(parsed)
                    if not validation["valid"]:
                        raise ValueError("; ".join(validation["errors"]))
                except (ValueError, TypeError, KeyError) as err:
                    save_atomic(inv_file, json_bytes({"error": str(err), "at": now()}))
                    with state_lock:
                        print(f"{code}: JSON/schema error attempt {index}/3: {err}", flush=True)
                    continue

                evidence_warnings = [
                    f for f in PLOT_FIELDS
                    if parsed["evidence"][f] not in row["story"] and parsed["evidence"][f].lower() != "not stated"
                ]
                record = {
                    "code": code,
                    "story_id": row["story_id"],
                    "story_sha256": row["story_sha256"],
                    "extraction": parsed,
                    "validation": validation,
                    "evidence_substring_warnings": evidence_warnings,
                    "model": actual,
                    "response_id": body.get("id"),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": body.get("usage"),
                    "source_response": str(resp_file.relative_to(output)),
                    "completed_at": now(),
                }
                save_atomic(output / "parsed" / f"{code}.json", json_bytes(record))
                accepted = True
                with state_lock:
                    completed_count += 1
                    if completed_count % 50 == 0 or completed_count == len(stories):
                        print(f"Progress: {completed_count}/{len(stories)}", flush=True)
                break

            if not accepted:
                raise RuntimeError(f"{code}: JSON retries exhausted")

        if pending:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(process_one, row): row["code"] for row in pending}
                for fut in as_completed(futs):
                    code = futs[fut]
                    try:
                        fut.result()
                    except Exception as exc:
                        with state_lock:
                            errors.append({"code": code, "error": str(exc)})
                            print(f"ERROR {code}: {exc}", flush=True)

        if errors:
            save_atomic(output / "errors.json", json_bytes(errors))

        summary = export_and_summarize(stories, output, pin)
        print("Summary:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        if errors:
            sys.exit(1)


if __name__ == "__main__":
    main()
