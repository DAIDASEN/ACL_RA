"""Resume the frozen Luna run in bounded waves of up to ten requests.

The original collector and sampling snapshots remain unchanged. Only the main
thread writes files; worker threads perform independent HTTP calls. SIGINT and
SIGTERM stop new submissions and drain the current wave before exiting.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import signal
import threading
import time
import urllib.request

import collect_luna as serial
from interface_test import ROOT, NoRedirect, append_attempt, credentials, utc_now, write_json


def snapshot_extension(root, cfg, workers, limit):
    manifest, raw, _ = serial.locations(root, cfg)
    source = Path(__file__)
    sha = serial.digest(source)
    folder = manifest / 'collector_extensions' / sha
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.name
    if not target.exists():
        with target.open('xb') as f:
            f.write(source.read_bytes())
            f.flush()
            os.fsync(f.fileno())
    if serial.digest(target) != sha:
        raise ValueError('Parallel collector snapshot hash mismatch')
    append_attempt(raw / 'collector_invocations.jsonl', dict(
        at=utc_now(), collector=source.name, sha256=sha, workers=workers,
        limit=limit, scheduling='bounded_waves', pid=os.getpid()))


def collect(root, cfg, rows, send, limit, workers=10, stop=None):
    if not 1 <= workers <= 10:
        raise ValueError('workers must be in 1..10')
    stop = stop if stop is not None else threading.Event()
    _, raw, _ = serial.locations(root, cfg)
    summary, done = serial.inspect_run(root, cfg, rows)
    if summary['blocked']:
        raise RuntimeError('; '.join(summary['blocked'][:5]))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while len(done) < limit and not stop.is_set():
            remaining = cfg['attempt_token_budget'] - summary['conservative_token_reservation']
            slots = min(workers, limit - len(done), remaining // cfg['conservative_tokens_per_attempt'])
            if slots < 1:
                raise RuntimeError('Token reservation budget reached; no further calls')
            wave = [row for row in rows if row['story_id'] not in done][:slots]
            if not wave:
                break
            futures = {}
            # At most one wave is outstanding. No inspector runs while requests
            # are in flight: incomplete files then mean pending, not unknown.
            for row in wave:
                if stop.is_set():
                    break
                sid = row['story_id']
                folder = raw / 'attempts' / sid
                folder.mkdir(exist_ok=True)
                attempt = len(list(folder.glob('*.request.json'))) + 1
                data = serial.payload(row, cfg)
                write_json(folder / f'{attempt:03d}.request.json', data)
                started, timer = utc_now(), time.monotonic()
                append_attempt(raw / 'attempts.jsonl', dict(
                    story_id=sid, attempt=attempt, event='started', at=started))
                future = executor.submit(send, data)
                futures[future] = (sid, folder, attempt, started, timer)
            retry_delay = 0
            # Drain every submitted request, even if one has failed or the user
            # requested a stop. Persist all available responses before checking.
            for future in as_completed(futures):
                sid, folder, attempt, started, timer = futures[future]
                try:
                    env = future.result()
                except Exception as error:
                    append_attempt(raw / 'attempts.jsonl', dict(
                        story_id=sid, attempt=attempt, event='transport_failed_unknown_outcome',
                        error_type=type(error).__name__, at=utc_now()))
                    continue
                env.update(started_at=started, completed_at=utc_now(),
                           elapsed_seconds=round(time.monotonic() - timer, 3))
                write_json(folder / f'{attempt:03d}.response.json', env)
                append_attempt(raw / 'attempts.jsonl', dict(
                    story_id=sid, attempt=attempt, event='returned',
                    http_status=env['http_status'], at=utc_now()))
                if serial.classify(env, cfg)[0] == 'rate_limited':
                    retry_delay = max(retry_delay, min(60, 2 ** attempt))
            summary, done = serial.inspect_run(root, cfg, rows)
            print(json.dumps({k: summary[k] for k in (
                'returned', 'planned', 'attempts', 'known_total_tokens')}), flush=True)
            if summary['blocked']:
                raise RuntimeError('; '.join(summary['blocked'][:5]))
            if retry_delay and len(done) < limit:
                stop.wait(retry_delay)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/luna_formal_20261118.json')
    parser.add_argument('--env-file', type=Path, default=ROOT.parent / '.env')
    parser.add_argument('--run', action='store_true', required=True)
    parser.add_argument('--workers', type=int, default=10, help='concurrent requests, 1..10')
    parser.add_argument('--limit', type=int, default=2880, help='target total returned, including existing stories')
    args = parser.parse_args()
    if not 1 <= args.workers <= 10 or not 1 <= args.limit <= 2880:
        parser.error('workers must be in 1..10 and limit in 1..2880')
    cfg = json.loads(args.config.read_text())
    _, raw, _ = serial.locations(ROOT, cfg)
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / 'collector.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, 'Another collector is running for this run; no requests sent.\n')
        rows = serial.verify(ROOT, cfg)
        summary, _ = serial.inspect_run(ROOT, cfg, rows)
        if summary['blocked']:
            raise RuntimeError('; '.join(summary['blocked'][:5]))
        if summary['returned'] >= args.limit:
            print(json.dumps(summary, ensure_ascii=False))
            return
        secret, base = credentials(args.env_file)
        if base != cfg['base_url']:
            raise ValueError('API base changed from frozen config')
        stop = threading.Event()

        def stop_after_wave(signum, frame):
            stop.set()

        signal.signal(signal.SIGINT, stop_after_wave)
        signal.signal(signal.SIGTERM, stop_after_wave)
        try:
            check = serial.request_http(urllib.request.build_opener(NoRedirect),
                                        base + '/models', secret, timeout=20)
            available = json.loads(check['body']).get('data', [])
            if check['http_status'] != 200 or cfg['requested_model'] not in [m.get('id') for m in available]:
                raise ValueError('Model not listed or credentials rejected')
        except Exception as error:
            print('Preflight failed (' + type(error).__name__ + '); no generation request sent.', flush=True)
            raise SystemExit(2) from None
        if stop.is_set():
            return
        snapshot_extension(ROOT, cfg, args.workers, args.limit)

        def send(data):
            return serial.request_http(urllib.request.build_opener(NoRedirect),
                base + '/chat/completions', secret, data=data, timeout=cfg['timeout_seconds'])

        print(f'Concurrency: {args.workers}; Ctrl+C stops after saving the current wave.', flush=True)
        print(json.dumps(collect(ROOT, cfg, rows, send, args.limit,
                                 args.workers, stop), ensure_ascii=False))


if __name__ == '__main__':
    main()
