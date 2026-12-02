"""Collect the frozen multi-model design in bounded waves of up to 100 requests.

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

import collect_model as serial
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
    if not 1 <= workers <= 100:
        raise ValueError('workers must be in 1..100')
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


def model_ids(env):
    """Accept common gateway lists; reject errors and ambiguous responses."""
    try:
        data = json.loads(env['body'])
    except (ValueError, KeyError):
        raise ValueError(f"HTTP {env.get('http_status')}: model endpoint did not return JSON") from None
    if env.get('http_status') != 200 or (isinstance(data, dict) and data.get('error')):
        # Do not echo provider messages which may contain account information.
        raise ValueError(f"HTTP {env.get('http_status')}: gateway returned an error; check key, quota and endpoint")
    entries = data
    for _ in range(4):
        if isinstance(entries, list):
            break
        if not isinstance(entries, dict):
            break
        if 'data' in entries:
            entries = entries['data']
        elif 'models' in entries:
            entries = entries['models']
        else:
            break
    if not isinstance(entries, list):
        keys = ', '.join(str(k) for k in data) if isinstance(data, dict) else type(data).__name__
        raise ValueError('Unsupported model-list structure (top-level fields: ' + keys + '). '
                         'Use --skip-model-check only for a single-story interface test.')
    ids = []
    for entry in entries:
        if isinstance(entry, str) and entry:
            ids.append(entry)
        elif isinstance(entry, dict) and isinstance(entry.get('id'), str) and entry['id']:
            ids.append(entry['id'])
        else:
            raise ValueError('Model list contains entries without a valid id; cannot confirm availability')
    return sorted(set(ids))


def main():
    parser = argparse.ArgumentParser(description='Shared-key multi-model Experiment 1 collector; each config has an independent run.')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--env-file', type=Path, default=ROOT.parent / '.env')
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('run', 'prepare', 'status', 'check-models'):
        mode.add_argument('--' + name, action='store_true')
    parser.add_argument('--skip-model-check', action='store_true', help='bypass GET /models only; generation still validates returned model and usage')
    parser.add_argument('--workers', type=int, default=10, help='concurrent requests, 1..100')
    parser.add_argument('--limit', type=int, default=2880, help='target total returned, including existing stories')
    args = parser.parse_args()
    if not 1 <= args.workers <= 100 or not 1 <= args.limit <= 2880:
        parser.error('workers must be in 1..100 and limit in 1..2880')
    cfg = json.loads(args.config.read_text())
    _, raw, _ = serial.locations(ROOT, cfg)
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / 'collector.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, 'Another collector is running for this run; no requests sent.\n')
        if args.check_models:
            secret, base = credentials(args.env_file)
            if base != cfg['base_url']:
                raise ValueError('API base changed from config')
            try:
                env = serial.request_http(urllib.request.build_opener(NoRedirect), base + '/models', secret, timeout=20)
                ids = model_ids(env)
                print(json.dumps(dict(requested_model=cfg['requested_model'], listed=cfg['requested_model'] in ids, available_models=ids), ensure_ascii=False, indent=2))
            except ValueError as error:
                parser.exit(2, 'Model query failed: ' + str(error) + '; no generation sent.\n')
            except Exception as error:
                parser.exit(2, 'Model query failed (' + type(error).__name__ + '); no generation sent.\n')
            return
        rows = serial.prepare(ROOT, cfg) if args.prepare else serial.verify(ROOT, cfg)
        summary, _ = serial.inspect_run(ROOT, cfg, rows)
        if summary['blocked']:
            raise RuntimeError('; '.join(summary['blocked'][:5]))
        if not args.run or summary['returned'] >= args.limit:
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
        if not args.skip_model_check:
            try:
                check = serial.request_http(urllib.request.build_opener(NoRedirect),
                                            base + '/models', secret, timeout=20)
                if cfg['requested_model'] not in model_ids(check):
                    raise ValueError('Requested model is not listed by gateway')
            except ValueError as error:
                parser.exit(2, 'Preflight failed: ' + str(error) + '; no generation sent.\n')
            except Exception as error:
                parser.exit(2, 'Preflight failed (' + type(error).__name__ + '); no generation sent.\n')
        elif summary['returned'] == 0 and args.limit != 1:
            parser.error('Without a successful saved response, --skip-model-check requires --limit 1')
        else:
            print('Skipping GET /models; generation responses still checked and recorded.', flush=True)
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
