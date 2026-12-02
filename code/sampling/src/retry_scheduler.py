"""Explicitly authorized retry/skip policy, retaining every historical attempt."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import threading
import time

import collect_model as serial
from interface_test import append_attempt, utc_now, write_json

REQUEST_CONTEXT = threading.local()


def retryable(request, cfg, allowed_quota_requests=()):
    response = request.with_name(request.name.replace('.request.', '.response.'))
    if not response.exists():
        return True
    env = json.loads(response.read_text())
    status, data, _, _ = serial.classify(env, cfg)
    if status in ('received_content', 'returned_without_story'):
        return False
    http = env.get('http_status', 0)
    if http == 402 and request.resolve().as_posix() in allowed_quota_requests:
        return True
    if http in (400, 401, 402, 403, 404):
        return False
    return status == 'invalid_response' or http in (408, 429, 500, 502, 503, 504, 529)


def inspector(original, retries, skip_failed, allowed_quota_requests=()):
    def can_retry(request, cfg):
        return retryable(request, cfg, allowed_quota_requests)
    def inspect(root, cfg, rows):
        summary, done = original(root, cfg, rows)
        _, raw, processed = serial.locations(root, cfg)
        allowed, skipped = set(), set()
        for row in rows:
            sid = row['story_id']
            folder = raw / 'attempts' / sid
            requests = sorted(folder.glob('*.request.json'))
            transient = [p for p in requests if can_retry(p, cfg)]
            if not transient:
                continue
            # Remove only known transient-history blockers. Integrity, model,
            # quality and authentication/balance failures remain fatal.
            for req in transient:
                response = req.with_name(req.name.replace('.request.', '.response.'))
                if not response.exists():
                    allowed.add(sid + ': request exists without response; investigate before retry')
                else:
                    status = serial.classify(json.loads(response.read_text()), cfg)[0]
                    if status != 'rate_limited':
                        same_status_fatal = False
                        for other in requests:
                            other_response = other.with_name(other.name.replace('.request.', '.response.'))
                            if other_response.exists():
                                other_status = serial.classify(json.loads(other_response.read_text()), cfg)[0]
                                if other_status == status and not can_retry(other, cfg):
                                    same_status_fatal = True
                        if not same_status_fatal:
                            allowed.add(sid + ': ' + status)
            if all(can_retry(p, cfg) for p in requests):
                allowed.add(sid + ': rate limit retries exhausted')
                if len(requests) >= 1 + retries:
                    if skip_failed:
                        marker = folder / 'skipped.json'
                        if not marker.exists():
                            write_json(marker, dict(story_id=sid, attempts=len(requests), at=utc_now(),
                                reason='retry attempts exhausted', outcome='skipped_not_generated'))
                        skipped.add(sid)
                    else:
                        summary['blocked'].append(sid + ': retry attempts exhausted')
            if (folder / 'skipped.json').exists() and sid not in done:
                skipped.add(sid)
        summary['blocked'] = [s for s in summary['blocked'] if s not in allowed]
        summary.update(skipped=len(skipped), processed_ids=len(done) + len(skipped),
                       pending=len(rows)-len(done)-len(skipped), retry_limit=retries,
                       completion='all_ids_processed_with_skips' if len(done)+len(skipped)==len(rows) and skipped
                       else ('all_stories_returned' if len(done)==len(rows) else 'in_progress'))
        # Keep the regular index useful without claiming skipped IDs succeeded.
        table = processed / 'stories.csv'
        with table.open(newline='') as f:
            records = list(csv.DictReader(f))
        for record in records:
            if record['story_id'] in skipped:
                record['status'] = 'skipped_retry_exhausted'
        temp = processed / 'stories.csv.retry.tmp'
        with temp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
        os.replace(temp, table)
        temp = processed / 'status.json.retry.tmp'
        temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
        os.replace(temp, processed / 'status.json')
        return summary, done
    return inspect


def collect(root, cfg, rows, send, limit, workers=10, stop=None):
    stop = stop if stop is not None else threading.Event()
    _, raw, _ = serial.locations(root, cfg)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            summary, done = serial.inspect_run(root, cfg, rows)
            if summary['blocked']:
                raise RuntimeError('; '.join(summary['blocked'][:5]))
            skipped = {r['story_id'] for r in rows if (raw/'attempts'/r['story_id']/'skipped.json').exists()}
            if len(done)+len(skipped) >= limit or stop.is_set():
                return summary
            slots = min(workers, limit-len(done)-len(skipped),
                (cfg['attempt_token_budget']-summary['conservative_token_reservation'])//cfg['conservative_tokens_per_attempt'])
            if slots < 1:
                raise RuntimeError('Token reservation budget reached; no further calls')
            wave = [r for r in rows if r['story_id'] not in done | skipped][:slots]
            futures = {}
            def worker(data, request):
                REQUEST_CONTEXT.request = request
                try:
                    return send(data)
                finally:
                    del REQUEST_CONTEXT.request
            for row in wave:
                if stop.is_set():break
                sid = row['story_id']; folder = raw/'attempts'/sid
                folder.mkdir(exist_ok=True)
                attempt = len(list(folder.glob('*.request.json')))+1
                request = folder/f'{attempt:03d}.request.json'
                data = serial.payload(row,cfg)
                write_json(request,data)
                started,timer = utc_now(),time.monotonic()
                append_attempt(raw/'attempts.jsonl',dict(story_id=sid,attempt=attempt,event='started',at=started))
                futures[pool.submit(worker,data,request)] = (sid,folder,attempt,started,timer)
            delay = 0
            for future in as_completed(futures):
                sid,folder,attempt,started,timer = futures[future]
                try:
                    env = future.result()
                except Exception as error:
                    # Exception messages may include credentials: store type and errno only.
                    append_attempt(raw/'attempts.jsonl',dict(story_id=sid,attempt=attempt,
                        event='transport_failed_unknown_outcome',error_type=type(error).__name__,
                        reason_type=type(getattr(error,'reason',error)).__name__,
                        errno=getattr(getattr(error,'reason',error),'errno',None),at=utc_now()))
                    delay=max(delay,min(60,2**attempt));continue
                env.update(started_at=started,completed_at=utc_now(),elapsed_seconds=round(time.monotonic()-timer,3))
                response=folder/f'{attempt:03d}.response.json'
                write_json(response,env)
                append_attempt(raw/'attempts.jsonl',dict(story_id=sid,attempt=attempt,event='returned',
                    http_status=env['http_status'],at=utc_now()))
                state, _, text, finish = serial.classify(env, cfg)
                incomplete = (summary.get('retry_incomplete') and
                    state in ('received_content', 'returned_without_story') and
                    (finish != 'stop' or len((text or '').split()) < 300))
                if retryable(folder/f'{attempt:03d}.request.json',cfg) or incomplete:
                    delay=max(delay,min(60,2**attempt))
            summary,_ = serial.inspect_run(root,cfg,rows)
            print(json.dumps({k:summary[k] for k in ('returned','skipped','planned','pending','attempts','known_total_tokens')}),flush=True)
            if summary['blocked']:raise RuntimeError('; '.join(summary['blocked'][:5]))
            if delay:stop.wait(delay)
