"""Configurable single-model collection, with durable responses and conservative resume.

--prepare is offline. --run performs paid requests after a read-only model check.
Only explicit HTTP 429 rejections are automatically retried (at most three).
Ambiguous transport/server failures require investigation; returned content is
never regenerated. A flock prevents simultaneous collectors for the same run.
"""
import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from build_requests import COUNTRIES, GENRES, SYSTEM, prompt
from interface_test import (ROOT, NoRedirect, append_attempt, credentials,
                            normalize_usage, redact, utc_now, write_json)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locations(root, cfg):
    suffix = Path(cfg['stage']) / cfg['run_id']
    return (root / 'data/manifests' / suffix,
            root / 'data/raw' / suffix,
            root / 'data/processed' / suffix)


def make_rows(cfg):
    if cfg['stage'] != 'formal' or cfg['wordings'] != ['A', 'B', 'C'] or cfg['replicates'] != 20:
        raise ValueError('This collector implements only the planned 2880-story formal design')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', cfg['run_id']):
        raise ValueError('Invalid run ID')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', cfg['model_tag']):
        raise ValueError('Invalid model tag')
    rows = []
    for country, genre, wording, rep in itertools.product(COUNTRIES, GENRES, cfg['wordings'], range(1, 21)):
        sid = f"F_{cfg['model_tag']}_{country}_{'scifi' if genre == 'science fiction' else genre}_{wording}_{rep:03d}"
        rows.append(dict(story_id=sid, stage='formal', model=cfg['requested_model'],
                         country=country, genre=genre, wording=wording, replicate=str(rep),
                         system_prompt=SYSTEM, user_prompt=prompt(country, genre, wording)))
    random.Random(cfg['schedule_seed']).shuffle(rows)
    for i, row in enumerate(rows, 1):
        row['schedule_index'] = str(i)
    if len(rows) != cfg['planned_stories'] or len({r['story_id'] for r in rows}) != 2880:
        raise ValueError('Incomplete design')
    return rows


def prepare(root, cfg):
    manifest, raw, processed = locations(root, cfg)
    rows = make_rows(cfg)
    if manifest.exists():
        verify(root, cfg)
        return rows
    manifest.mkdir(parents=True)
    for directory in (raw / 'attempts', raw / 'stories', processed):
        directory.mkdir(parents=True, exist_ok=True)
    write_json(manifest / 'run_config.json', cfg)
    with (manifest / 'requests.csv').open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    source = Path(__file__).parent
    snapshots = manifest / 'code'
    snapshots.mkdir()
    hashes = {}
    for name in ('collect_model.py', 'collect_models.py', 'collect_luna_parallel.py', 'collect_luna.py', 'build_requests.py', 'interface_test.py'):
        content = (source / name).read_bytes()
        (snapshots / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    write_json(manifest / 'manifest_meta.json', dict(
        prepared_at=utc_now(), requests_sha256=digest(manifest / 'requests.csv'),
        config_sha256=digest(manifest / 'run_config.json'), source_sha256=hashes,
        planned=2880, status='prepared_not_generated'))
    return rows


def verify(root, cfg):
    manifest, _, _ = locations(root, cfg)
    if json.loads((manifest / 'run_config.json').read_text()) != cfg:
        raise ValueError('Frozen config differs; do not overwrite this run')
    meta = json.loads((manifest / 'manifest_meta.json').read_text())
    for name, field in [('requests.csv', 'requests_sha256'), ('run_config.json', 'config_sha256')]:
        if digest(manifest / name) != meta[field]:
            raise ValueError('Frozen manifest/config hash mismatch')
    for name, expected in meta['source_sha256'].items():
        if digest(Path(__file__).parent / name) != expected or digest(manifest / 'code' / name) != expected:
            raise ValueError('Collector code changed since preparation')
    with (manifest / 'requests.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if rows != make_rows(cfg):
        raise ValueError('Manifest no longer matches frozen design')
    return rows


def payload(row, cfg):
    return dict(model=cfg['requested_model'], **cfg['parameters'], messages=[
        dict(role='system', content=row['system_prompt']),
        dict(role='user', content=row['user_prompt'])])


def request_http(opener, endpoint, secret, data=None, timeout=120):
    req = urllib.request.Request(endpoint,
        data=json.dumps(data).encode() if data is not None else None,
        headers={'Authorization': 'Bearer ' + secret, 'Content-Type': 'application/json'})
    try:
        response = opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        body = response.read().decode('utf-8', errors='replace')
        return dict(http_status=response.code, body=redact(body, secret),
                    provider_request_id=redact(response.headers.get('x-request-id', ''), secret))


def classify(env, cfg):
    try:
        data = json.loads(env['body'])
    except (ValueError, KeyError):
        return 'invalid_response', {}, None, None
    if not isinstance(data, dict):
        return 'invalid_response', {}, None, None
    choices = data.get('choices') or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get('message') or {}
    content = message.get('content') if isinstance(message, dict) else None
    finish = choice.get('finish_reason')
    if choices or (isinstance(message, dict) and message.get('refusal')):
        status = 'received_content' if isinstance(content, str) and content.strip() else 'returned_without_story'
    elif env['http_status'] == 429:
        status = 'rate_limited'
    else:
        status = 'http_or_schema_failure'
    return status, data, content, finish


def expected_model(root, cfg):
    configured = cfg.get('expected_actual_model')
    if configured:
        return configured
    manifest, raw, _ = locations(root, cfg)
    pin = manifest / 'actual_model_pin.json'
    if pin.exists():
        return json.loads(pin.read_text())['actual_model']
    # Reconstruct the pin after a crash between durable response and pin write.
    candidates = []
    for path in (raw / 'attempts').glob('*/*.response.json'):
        env = json.loads(path.read_text())
        state, data, _, _ = classify(env, cfg)
        if state in ('received_content', 'returned_without_story') and data.get('model'):
            candidates.append((env.get('completed_at', ''), data['model']))
    if not candidates:
        return None
    actual = min(candidates)[1]
    write_json(pin, dict(actual_model=actual, pinned_at=utc_now(),
                        policy='first persisted generation response; stop on later drift'))
    return actual


def inspect_run(root, cfg, rows):
    _, raw, processed = locations(root, cfg)
    attempts, total, missing, flags, blocked, records, done = 0, 0, 0, [], [], [], set()
    for row in rows:
        sid = row['story_id']
        folder = raw / 'attempts' / sid
        requests = sorted(folder.glob('*.request.json')) if folder.exists() else []
        rec = {k: row[k] for k in ('story_id', 'country', 'genre', 'wording', 'replicate')}
        rec.update(status='planned', word_count='', finish_reason='', actual_model='',
                   input_tokens='', output_tokens='', total_tokens='', length_600_900='',
                   needs_manual_quality_review=True)
        for req in requests:
            attempts += 1
            expected = payload(row, cfg)
            if json.loads(req.read_text()) != expected:
                blocked.append(sid + ': saved request differs')
            result = req.with_name(req.name.replace('.request.', '.response.'))
            if not result.exists():
                rec['status'] = 'unknown_outcome'
                missing += 1
                blocked.append(sid + ': request exists without response; investigate before retry')
                continue
            env = json.loads(result.read_text())
            status, data, content, finish = classify(env, cfg)
            usage = normalize_usage(data)
            if isinstance(usage['total_tokens'], int):
                total += usage['total_tokens']
            else:
                missing += 1
            rec.update(status=status, actual_model=data.get('model'), finish_reason=finish,
                       **{k: usage[k] for k in ('input_tokens', 'output_tokens', 'total_tokens')})
            if status in ('received_content', 'returned_without_story'):
                if sid in done:
                    blocked.append(sid + ': multiple content responses')
                done.add(sid)
                text = content if isinstance(content, str) else ''
                rec.update(word_count=len(text.split()), length_600_900=600 <= len(text.split()) <= 900)
                story_path = raw / 'stories' / (sid + '.txt')
                if story_path.exists() and story_path.read_text() != text:
                    blocked.append(sid + ': story copy differs from response')
                elif not story_path.exists():
                    with story_path.open('x', encoding='utf-8') as f:
                        f.write(text)
                        f.flush()
                        os.fsync(f.fileno())
                if not data.get('model') or data.get('model') != expected_model(root, cfg):
                    blocked.append(sid + ': actual model changed or missing')
                if usage['total_tokens'] is None:
                    blocked.append(sid + ': usage missing')
                flags.append(finish != 'stop' or len(text.split()) < 300)
            elif status != 'rate_limited':
                blocked.append(sid + ': ' + status)
        if requests and rec['status'] == 'rate_limited' and len(requests) >= 1 + cfg['max_rate_limit_retries']:
            blocked.append(sid + ': rate limit retries exhausted')
        records.append(rec)
    window = cfg['quality_pause_window']
    if len(flags) >= window and sum(flags[-window:]) >= cfg['quality_pause_min_flags']:
        blocked.append('repeated short/missing/non-stop outputs; inspect quality')
    summary = dict(run_id=cfg['run_id'], planned=len(rows), returned=len(done),
                   pending=len(rows)-len(done), attempts=attempts, known_total_tokens=total,
                   usage_missing_attempts=missing,
                   conservative_token_reservation=max(attempts*cfg['conservative_tokens_per_attempt'], total),
                   attempt_token_budget=cfg['attempt_token_budget'],
                   blocked=blocked, updated_at=utc_now(), actual_cost='unknown_check_provider_billing')
    processed.mkdir(parents=True, exist_ok=True)
    temp = processed / 'stories.csv.tmp'
    with temp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, processed / 'stories.csv')
    temp = processed / 'status.json.tmp'
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    os.replace(temp, processed / 'status.json')
    return summary, done


def collect(root, cfg, rows, send, limit):
    _, raw, _ = locations(root, cfg)
    summary, done = inspect_run(root, cfg, rows)
    if summary['blocked']:
        raise RuntimeError('; '.join(summary['blocked'][:5]))
    for row in rows:
        if len(done) >= limit:
            break
        sid = row['story_id']
        if sid in done:
            continue
        folder = raw / 'attempts' / sid
        folder.mkdir(exist_ok=True)
        previous = len(list(folder.glob('*.request.json')))
        for attempt in range(previous + 1, cfg['max_rate_limit_retries'] + 2):
            if summary['conservative_token_reservation'] + cfg['conservative_tokens_per_attempt'] > cfg['attempt_token_budget']:
                raise RuntimeError('Token reservation budget reached; no further calls')
            data = payload(row, cfg)
            request_path = folder / f'{attempt:03d}.request.json'
            write_json(request_path, data)
            started = utc_now()
            append_attempt(raw / 'attempts.jsonl', dict(story_id=sid, attempt=attempt, event='started', at=started))
            timer = time.monotonic()
            try:
                env = send(data)
            except Exception as error:
                append_attempt(raw / 'attempts.jsonl', dict(story_id=sid, attempt=attempt,
                    event='transport_failed_unknown_outcome', error_type=type(error).__name__, at=utc_now()))
                inspect_run(root, cfg, rows)
                raise RuntimeError('Transport failed; outcome unknown. No automatic retry.') from None
            env.update(started_at=started, completed_at=utc_now(), elapsed_seconds=round(time.monotonic()-timer, 3))
            write_json(folder / f'{attempt:03d}.response.json', env)
            append_attempt(raw / 'attempts.jsonl', dict(story_id=sid, attempt=attempt,
                           event='returned', http_status=env['http_status'], at=utc_now()))
            summary, done = inspect_run(root, cfg, rows)
            print(json.dumps({k: summary[k] for k in ('returned', 'planned', 'attempts', 'known_total_tokens')}) , flush=True)
            if summary['blocked']:
                raise RuntimeError('; '.join(summary['blocked'][:5]))
            if sid in done:
                break
            time.sleep(min(60, 2 ** attempt))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/deepseek_flash_formal_20261119.json')
    parser.add_argument('--env-file', type=Path, default=ROOT.parent/'.env')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--status', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--limit', type=int, default=2880, help='target total returned stories, not additional calls')
    args = parser.parse_args()
    if not 1 <= args.limit <= 2880:
        parser.error('limit must be in 1..2880')
    cfg = json.loads(args.config.read_text())
    _, raw, _ = locations(ROOT, cfg)
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / 'collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = prepare(ROOT, cfg) if args.prepare else verify(ROOT, cfg)
        if not args.run:
            print(json.dumps(inspect_run(ROOT, cfg, rows)[0], ensure_ascii=False, indent=2))
            return
        secret, base = credentials(args.env_file)
        if base != cfg['base_url']:
            raise ValueError('API base changed from frozen config')
        opener = urllib.request.build_opener(NoRedirect)
        try:
            check = request_http(opener, base+'/models', secret, timeout=20)
            available = json.loads(check['body']).get('data', [])
            if check['http_status'] != 200 or cfg['requested_model'] not in [m.get('id') for m in available]:
                raise ValueError('Model not listed or credentials rejected')
        except Exception as error:
            print('Preflight failed (' + type(error).__name__ + '); no generation request sent.', flush=True)
            raise SystemExit(2) from None
        send = lambda data: request_http(opener, base+'/chat/completions', secret,
                                         data=data, timeout=cfg['timeout_seconds'])
        print(json.dumps(collect(ROOT, cfg, rows, send, args.limit), ensure_ascii=False))


if __name__ == '__main__':
    main()
