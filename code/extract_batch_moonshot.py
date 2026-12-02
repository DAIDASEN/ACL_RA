"""Submit, monitor, and parse Moonshot (api.moonshot.cn) Batch API jobs for kimi-k3 extraction."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/shared"))
sys.path.insert(0, str(ROOT / "code/sampling/src"))

from extraction_pipeline import (  # noqa: E402
    build_extraction_prompt,
    parse_json_response,
    validate_extraction_record,
)
from interface_test import read_dotenv  # noqa: E402

BASE = "https://api.moonshot.cn/v1"
MANIFEST_CSV = ROOT / "data/full17270/manifest.csv"
RUN_DIR = ROOT / "results/full17270/extraction_kimi_k3"
BATCH_ROOT = ROOT / "results/full17270/moonshot_batches"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_balance(key: str) -> dict:
    req = urllib.request.Request(BASE + "/users/me/balance", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())["data"]


def upload_file(key: str, filepath: Path) -> dict:
    boundary = "----MoonshotBatch" + uuid.uuid4().hex
    data = filepath.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filepath.name}"\r\n'
        f"Content-Type: application/jsonl\r\n\r\n"
    ).encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        BASE + "/files",
        data=body,
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())


def create_batch(key: str, file_id: str) -> dict:
    payload = {
        "input_file_id": file_id,
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
    }
    req = urllib.request.Request(
        BASE + "/batches",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def get_batch(key: str, batch_id: str) -> dict:
    req = urllib.request.Request(BASE + f"/batches/{batch_id}", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def download_file_content(key: str, file_id: str) -> str:
    req = urllib.request.Request(BASE + f"/files/{file_id}/content", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read().decode("utf-8", "replace")


def retry_single_sync(key: str, row: dict) -> dict | None:
    """Retry one failed/invalid story synchronously up to 2 times."""
    sid = row["story_id"]
    story = (ROOT / row["story_path"]).read_text(encoding="utf-8")
    payload = {
        "model": "kimi-k3",
        "temperature": 0.6,
        "max_tokens": 2048,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": build_extraction_prompt(story)}],
    }
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(
                BASE + "/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
            c = (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            parsed = parse_json_response(c)
            val = validate_extraction_record(parsed)
            if val["valid"]:
                return {
                    "story_id": sid,
                    "model": body.get("model", "kimi-k3"),
                    "provider": "moonshot_sync_retry",
                    "attempt": attempt,
                    "response_id": body.get("id"),
                    "finish_reason": (body.get("choices") or [{}])[0].get("finish_reason"),
                    "usage": body.get("usage"),
                    "extraction": parsed,
                    "validation": val,
                    "completed_at": now(),
                }
        except Exception as exc:
            print(f"Sync retry {sid} attempt {attempt} failed: {exc}", flush=True)
            time.sleep(2)
    # Fallback to OpenRouter moonshotai/kimi-k3 (reasoning.effort=none) if Moonshot domestic filter rejects
    env = read_dotenv(ROOT / ".env")
    or_key = env.get("openrouter_key")
    if or_key:
        try:
            or_payload = {
                "model": "moonshotai/kimi-k3",
                "temperature": 0,
                "max_tokens": 2048,
                "reasoning": {"effort": "none"},
                "messages": [{"role": "user", "content": build_extraction_prompt(story)}],
            }
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=json.dumps(or_payload).encode("utf-8"),
                headers={"Authorization": "Bearer " + or_key, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
            c = (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            parsed = parse_json_response(c)
            val = validate_extraction_record(parsed)
            if val["valid"]:
                print(f"OpenRouter fallback succeeded for {sid}", flush=True)
                return {
                    "story_id": sid,
                    "model": body.get("model", "moonshotai/kimi-k3"),
                    "provider": "openrouter_fallback",
                    "response_id": body.get("id"),
                    "finish_reason": (body.get("choices") or [{}])[0].get("finish_reason"),
                    "usage": body.get("usage"),
                    "extraction": parsed,
                    "validation": val,
                    "completed_at": now(),
                }
        except Exception as exc:
            print(f"OpenRouter fallback {sid} failed: {exc}", flush=True)
    return None


def run_one_batch(
    key: str,
    rows: list[dict],
    job_name: str,
    parsed_dir: Path,
    poll_seconds: int = 20,
    max_wait_seconds: int = 7200,
    resume_batch_id: str | None = None,
) -> dict:
    job_dir = BATCH_ROOT / job_name
    job_dir.mkdir(parents=True, exist_ok=True)
    rows_by_sid = {r["story_id"]: r for r in rows}

    if resume_batch_id:
        meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
        bal_before = meta["balance_before"]
        batch_id = resume_batch_id
        n_total = meta["count"]
        print(f"Resuming batch={batch_id} ({n_total} stories)", flush=True)
    else:
        n_total = len(rows)
        bal_before = get_balance(key)
        print(f"[{job_name}] Balance before: {bal_before}", flush=True)

        jsonl_path = job_dir / "requests.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in rows:
                sid = r["story_id"]
                story = (ROOT / r["story_path"]).read_text(encoding="utf-8")
                line_obj = {
                    "custom_id": sid,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "kimi-k3",
                        "temperature": 0.6,
                        "max_tokens": 2048,
                        "thinking": {"type": "disabled"},
                        "messages": [{"role": "user", "content": build_extraction_prompt(story)}],
                    },
                }
                f.write(json.dumps(line_obj, ensure_ascii=False) + "\n")

        print(f"[{job_name}] Prepared {n_total} requests ({jsonl_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        file_resp = upload_file(key, jsonl_path)
        print(f"[{job_name}] Uploaded file: {file_resp.get('id')}", flush=True)

        batch_resp = create_batch(key, file_resp["id"])
        batch_id = batch_resp["id"]
        print(f"[{job_name}] Created batch: {batch_id} status={batch_resp.get('status')}", flush=True)
        (job_dir / "meta.json").write_text(json.dumps({
            "job_name": job_name,
            "count": n_total,
            "balance_before": bal_before,
            "file_resp": file_resp,
            "batch_created": batch_resp,
            "submitted_at": now(),
        }, ensure_ascii=False, indent=2))

    waited = 0
    while True:
        try:
            status_obj = get_batch(key, batch_id)
            st = status_obj.get("status")
            rc = status_obj.get("request_counts")
            print(f"[{job_name} {waited}s] status={st} counts={rc}", flush=True)
            if st in ("completed", "failed", "expired", "cancelled"):
                break
        except Exception as exc:
            print(f"[{job_name} {waited}s] transient poll error: {exc}", flush=True)
        if waited >= max_wait_seconds:
            raise TimeoutError(f"Batch {batch_id} exceeded {max_wait_seconds}s")
        time.sleep(poll_seconds)
        waited += poll_seconds

    (job_dir / "batch_final.json").write_text(json.dumps(status_obj, ensure_ascii=False, indent=2))
    if status_obj.get("status") != "completed":
        raise RuntimeError(f"Batch {batch_id} ended with status={status_obj.get('status')}")

    bal_after = get_balance(key)
    spent = round(bal_before["available_balance"] - bal_after["available_balance"], 4)
    print(f"[{job_name}] Balance after: {bal_after}, spent_rmb={spent}", flush=True)

    out_file_id = status_obj.get("output_file_id")
    err_file_id = status_obj.get("error_file_id")
    if err_file_id:
        err_txt = download_file_content(key, err_file_id)
        (job_dir / "errors.jsonl").write_text(err_txt, encoding="utf-8")

    ok_cnt = 0
    valid_cnt = 0
    failed_sids: list[str] = []
    if out_file_id:
        out_txt = download_file_content(key, out_file_id)
        (job_dir / "output.jsonl").write_text(out_txt, encoding="utf-8")
        for line in out_txt.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            sid = item["custom_id"]
            resp = item.get("response") or {}
            body = resp.get("body") or {}
            if resp.get("status_code") != 200:
                failed_sids.append(sid)
                continue
            ok_cnt += 1
            u = body.get("usage") or {}
            c = (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            try:
                parsed = parse_json_response(c)
                val = validate_extraction_record(parsed)
                if not val["valid"]:
                    raise ValueError("; ".join(val["errors"]))
                valid_cnt += 1
                (parsed_dir / f"{sid}.json").write_text(json.dumps({
                    "story_id": sid,
                    "model": body.get("model", "kimi-k3"),
                    "provider": "moonshot_batch",
                    "batch_id": batch_id,
                    "response_id": body.get("id"),
                    "finish_reason": (body.get("choices") or [{}])[0].get("finish_reason"),
                    "usage": u,
                    "extraction": parsed,
                    "validation": val,
                    "completed_at": now(),
                }, ensure_ascii=False, indent=2))
            except Exception as exc:
                print(f"[{job_name}] Parse/schema error for {sid}: {exc}", flush=True)
                failed_sids.append(sid)

    seen_sids = {json.loads(l)["custom_id"] for l in (job_dir / "output.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()} if out_file_id else set()
    for r in rows:
        if r["story_id"] not in seen_sids and r["story_id"] not in failed_sids:
            failed_sids.append(r["story_id"])

    retried_ok = 0
    for sid in failed_sids:
        if sid in rows_by_sid and not (parsed_dir / f"{sid}.json").exists():
            rec = retry_single_sync(key, rows_by_sid[sid])
            if rec:
                (parsed_dir / f"{sid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
                retried_ok += 1

    summary = {
        "job_name": job_name,
        "batch_id": batch_id,
        "total": n_total,
        "http200": ok_cnt,
        "valid": valid_cnt,
        "retried_ok": retried_ok,
        "spent_rmb": spent,
    }
    print(f"[{job_name}] Done: {summary}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--run-all", action="store_true")
    p.add_argument("--chunk-size", type=int, default=4000)
    p.add_argument("--job-name", default=None)
    p.add_argument("--resume-batch-id", default=None)
    p.add_argument("--poll-seconds", type=int, default=20)
    p.add_argument("--max-wait-seconds", type=int, default=7200)
    args = p.parse_args()

    env = read_dotenv(ROOT / ".env")
    key = env["kimi_key"]
    parsed_dir = RUN_DIR / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in parsed_dir.glob("*.json")}

    all_manifest = list(csv.DictReader(MANIFEST_CSV.open(encoding="utf-8")))
    pending = [r for r in all_manifest if r["story_id"] not in done]
    print(f"Manifest={len(all_manifest)}, done={len(done)}, pending={len(pending)}", flush=True)

    if args.resume_batch_id:
        run_one_batch(
            key, pending, args.job_name or args.resume_batch_id,
            parsed_dir, args.poll_seconds, args.max_wait_seconds, args.resume_batch_id,
        )
    elif args.run_all:
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        chunks = [pending[i : i + args.chunk_size] for i in range(0, len(pending), args.chunk_size)]
        for idx, chunk in enumerate(chunks, 1):
            jname = f"full_{ts_tag}_part{idx}of{len(chunks)}"
            run_one_batch(key, chunk, jname, parsed_dir, args.poll_seconds, args.max_wait_seconds)
    else:
        sub = pending[: args.limit]
        if sub:
            jname = args.job_name or f"batch_{len(sub)}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            run_one_batch(key, sub, jname, parsed_dir, args.poll_seconds, args.max_wait_seconds)

    # Final export if complete
    done_now = {p.stem for p in parsed_dir.glob("*.json")}
    print(f"Total parsed now: {len(done_now)} / {len(all_manifest)}", flush=True)
    if len(done_now) == len(all_manifest):
        sys.path.insert(0, str(ROOT / "code"))
        import extract_full17270  # noqa: E402
        summary = extract_full17270.export_summary(all_manifest, RUN_DIR)
        print("Final export complete:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
