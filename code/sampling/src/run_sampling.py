"""Choose named credentials from one dotenv, then run the frozen collector."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import os
import threading
import urllib.parse

import collect_models as runner
from interface_test import ROOT, read_dotenv, write_json, append_attempt, utc_now


def selected_credentials(path, key_name, base_url_name):
    values = read_dotenv(path)
    key = values.get(key_name)
    base = values.get(base_url_name)
    if not key:
        raise ValueError('Missing or empty dotenv field: ' + key_name)
    if not base:
        raise ValueError('Missing or empty dotenv field: ' + base_url_name)
    parsed = urllib.parse.urlsplit(base)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('Selected base URL must be HTTPS without credentials, query or fragment')
    return key, base.rstrip('/')


def model_config(template, model_name, base, config_dir, max_tokens=None, stream=False, reasoning_effort=None):
    """Derive an isolated, deterministic run without changing the template."""
    cfg = json.loads(template.read_text())
    if not model_name or model_name != model_name.strip():
        raise ValueError('model-name must be a nonempty exact API model identifier')
    original_parameters = dict(cfg['parameters'])
    if reasoning_effort is not None:
        if reasoning_effort not in ('none', 'minimal', 'low', 'medium', 'high', 'max'):
            raise ValueError('Unsupported reasoning-effort value')
        if urllib.parse.urlsplit(base).hostname == 'api.poe.com':
            # Poe documents model-specific reasoning control via extra_body.
            cfg['parameters'].pop('reasoning_effort', None)
            extra = dict(cfg['parameters'].get('extra_body') or {})
            if model_name.lower() == 'gemini-3.8-flash':
                if reasoning_effort not in ('low', 'medium', 'high'):
                    raise ValueError('Poe gemini-3.8-flash supports thinking_level low/medium/high')
                extra.pop('reasoning_effort', None)
                extra['thinking_level'] = reasoning_effort
            else:
                extra['reasoning_effort'] = reasoning_effort
            cfg['parameters']['extra_body'] = extra
        else:
            cfg['parameters']['reasoning_effort'] = reasoning_effort
    if urllib.parse.urlsplit(base).hostname == 'api.poe.com' and model_name.lower() == 'gemini-3.8-flash':
        extra = dict(cfg['parameters'].get('extra_body') or {})
        extra['web_search'] = False
        cfg['parameters']['extra_body'] = extra
    if stream:
        cfg['parameters'].update(stream=True, stream_options={'include_usage': True})
    if max_tokens is not None:
        if max_tokens < 1:
            raise ValueError('max-tokens must be positive')
        field = 'max_completion_tokens' if 'max_completion_tokens' in cfg['parameters'] else 'max_tokens'
        cfg['parameters'].pop('max_tokens' if field == 'max_completion_tokens' else 'max_completion_tokens', None)
        cfg['parameters'][field] = max_tokens
        reservation = max_tokens + 500
        cfg['conservative_tokens_per_attempt'] = max(cfg['conservative_tokens_per_attempt'], reservation)
        cfg['attempt_token_budget'] = max(cfg['attempt_token_budget'],
            (cfg['conservative_tokens_per_attempt'] * cfg['planned_stories'] * 11 + 9) // 10)
    if (model_name == cfg['requested_model'] and base == cfg['base_url']
            and original_parameters == cfg['parameters']):
        return template
    cfg.update(requested_model=model_name, base_url=base, expected_actual_model=None,
               expected_model_source='Pin first persisted response; stop on later model drift',
               authorization='User selected model and endpoint explicitly with run_sampling.py',
               credential_note='Credentials selected by dotenv field names at invocation')
    # Include the template, endpoint and parameters: different sampling settings
    # must never resume the same directory accidentally.
    fingerprint = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    slug = re.sub(r'[^A-Za-z0-9_-]+', '_', model_name).strip('_-')[:48] or 'model'
    cfg['run_id'] = f'{slug}_formal_{fingerprint}'
    cfg['model_tag'] = f'{slug.upper()}_{fingerprint.upper()}'
    config_dir.mkdir(parents=True, exist_ok=True)
    dest = config_dir / (cfg['run_id'] + '.json')
    if dest.exists():
        if json.loads(dest.read_text()) != cfg:
            raise ValueError('Derived model configuration differs; refusing to overwrite')
    else:
        try:
            write_json(dest, cfg)
        except FileExistsError:
            if json.loads(dest.read_text()) != cfg:
                raise ValueError('Concurrent model configuration differs') from None
    return dest


def result_locations(root, cfg, results_dir, legacy_locations):
    name = cfg['requested_model']
    safe = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('.-_') or 'model'
    if safe != name:
        safe += '_' + hashlib.sha256(name.encode()).hexdigest()[:8]
    model_folder = results_dir / safe
    # Reuse an existing model directory regardless of case. Do not create both
    # Gemini-3.8-Flash and gemini-3.8-flash for the same API identifier.
    if results_dir.exists():
        matches = sorted(p for p in results_dir.iterdir()
                         if p.is_dir() and not p.is_symlink() and p.name.casefold() == safe.casefold())
        if matches:
            model_folder = matches[0]
    folder = model_folder / 'runs' / cfg['run_id']
    folder.mkdir(parents=True, exist_ok=True)
    old = legacy_locations(root, cfg)
    destinations = (folder / 'manifest', folder / 'raw', folder / 'processed')
    # Attach existing runs without copying, moving, or regenerating their data.
    for dest, source in zip(destinations, old):
        if not dest.exists() and not dest.is_symlink() and source.exists():
            dest.symlink_to(os.path.relpath(source, dest.parent), target_is_directory=True)
    for name, target in [('stories', 'raw/stories'), ('stories.csv', 'processed/stories.csv'),
                         ('status.json', 'processed/status.json')]:
        alias = folder / name
        if not alias.exists() and not alias.is_symlink():
            alias.symlink_to(target, target_is_directory=(name == 'stories'))
    for name in ('stories', 'stories.csv', 'status.json'):
        alias = model_folder / name
        if not alias.exists() and not alias.is_symlink():
            alias.symlink_to(Path('runs') / cfg['run_id'] / name,
                             target_is_directory=(name == 'stories'))
    return destinations


def point_model_view(manifest):
    """Refresh convenience links after a run is actually ready to generate."""
    run = manifest.parent
    if run.parent.name != 'runs':
        return
    model = run.parent.parent
    for name in ('stories', 'stories.csv', 'status.json'):
        dest = model / name
        # Real directories/files may be an independently imported dataset.
        if dest.exists() and not dest.is_symlink():
            continue
        desired = Path('runs') / run.name / name
        if dest.is_symlink() and dest.readlink() == desired:
            continue
        temp = model / ('.' + name + '.view.tmp')
        if temp.is_symlink():
            temp.unlink()
        temp.symlink_to(desired, target_is_directory=(name == 'stories'))
        os.replace(temp, dest)


def main():
    global runner
    import sys
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--key-name', default='key', help='key field name in .env')
    parser.add_argument('--base-url-name', default='base_url', help='base URL field name in .env')
    parser.add_argument('--model-name', help='exact API model identifier; create an isolated run when changed')
    parser.add_argument('--max-tokens', type=int, default=10000,
                        help='output limit for --model-name runs; default 10000; frozen explicit-config runs keep their parameters')
    parser.add_argument('--stream', action='store_true', help='save SSE chunks and assemble a complete response')
    parser.add_argument('--reasoning-effort', choices=('none', 'minimal', 'low', 'medium', 'high', 'max'),
                        help='requested reasoning effort; model-specific support required')
    parser.add_argument('--workers', type=int, default=10, help='concurrent requests, 1..100')
    parser.add_argument('--retries', type=int, help='extra attempts per ID after initial failure, including saved history')
    parser.add_argument('--skip-failed', action='store_true', help='mark exhausted IDs skipped and continue')
    parser.add_argument('--retry-incomplete', action='store_true',
                        help='also regenerate returned length/empty/<300-word outputs; keep every attempt')
    parser.add_argument('--resume-after-recharge', action='store_true',
                        help='retry historical HTTP402 rejections; any new HTTP402 still stops this invocation')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--env-file', type=Path, default=ROOT.parent / '.env')
    parser.add_argument('--results-dir', type=Path, default=ROOT.parent / 'Results')
    choices, rest = parser.parse_known_args()
    if not 1 <= choices.workers <= 100:
        parser.error('workers must be in 1..100')
    if choices.retries is not None and not 0 <= choices.retries <= 10:
        parser.error('retries must be in 0..10')
    if choices.skip_failed and choices.retries is None:
        parser.error('--skip-failed requires --retries')
    if choices.retry_incomplete and choices.retries is None:
        parser.error('--retry-incomplete requires --retries')
    if choices.resume_after_recharge and choices.retries is None:
        parser.error('--resume-after-recharge requires --retries')
    if choices.workers > 10:
        import collect_models_high_concurrency
        runner = collect_models_high_concurrency
    rest.extend(['--workers', str(choices.workers)])
    if (choices.results_dir.resolve().parent == ROOT.parent.resolve()
            and choices.results_dir.name.lower().startswith('results')):
        choices.results_dir = ROOT.parent / 'Results'
    if '--help' in rest or '-h' in rest:
        print('Credential selection: --key-name KEY_FIELD --base-url-name BASE_URL_FIELD\n'
              'Model selection: --model-name API_MODEL (inherits template parameters).\n'
              'Reads the same root .env unless --env-file is explicitly supplied.\n')
    config = choices.config
    if (choices.stream or choices.reasoning_effort) and not choices.model_name:
        parser.error('--stream and --reasoning-effort require --model-name to freeze the configuration')
    if choices.model_name and not ('--help' in rest or '-h' in rest):
        if config is None:
            parser.error('--model-name requires --config as a parameter template')
        try:
            _, base = selected_credentials(choices.env_file, choices.key_name, choices.base_url_name)
            config = model_config(config, choices.model_name, base, ROOT / 'configs/model_runs', choices.max_tokens, choices.stream, choices.reasoning_effort)
        except ValueError as error:
            parser.error(str(error))
        print('Model configuration: ' + str(config), flush=True)
        original_verify = runner.serial.verify

        def prepare_if_new(root, cfg):
            # Called by the collector while holding the per-run file lock.
            manifest, _, _ = runner.serial.locations(root, cfg)
            if not manifest.exists():
                return runner.serial.prepare(root, cfg)
            return original_verify(root, cfg)

        if '--run' in rest:
            runner.serial.verify = prepare_if_new
    if config is not None:
        rest.extend(['--config', str(config)])
    rest.extend(['--env-file', str(choices.env_file)])
    legacy_locations = runner.serial.locations
    runner.serial.locations = lambda root, cfg: result_locations(
        root, cfg, choices.results_dir.resolve(), legacy_locations)
    # New model directories are prepared under the same collector lock.
    if '--run' in rest and not choices.model_name:
        original_verify = runner.serial.verify

        def prepare_default_if_new(root, cfg):
            manifest, _, _ = runner.serial.locations(root, cfg)
            if not manifest.exists():
                return runner.serial.prepare(root, cfg)
            return original_verify(root, cfg)

        runner.serial.verify = prepare_default_if_new
    runner.credentials = lambda path: selected_credentials(path, choices.key_name, choices.base_url_name)
    if choices.retries is not None:
        import retry_scheduler
        original_inspect = runner.serial.inspect_run
        approved_quota_requests = set()
        if choices.retry_incomplete:
            import quality_retry
            retry_inspect = lambda root, cfg, rows: quality_retry.inspect(
                root, cfg, rows, choices.retries, choices.skip_failed, approved_quota_requests)
        else:
            retry_inspect = retry_scheduler.inspector(original_inspect, choices.retries, choices.skip_failed,
                                                      approved_quota_requests)
        policy_logged = False

        def inspect_with_retry_policy(root, cfg, rows):
            nonlocal policy_logged
            if not policy_logged:
                manifest, raw, _ = runner.serial.locations(root, cfg)
                if choices.resume_after_recharge:
                    for response in (raw / 'attempts').glob('*/*.response.json'):
                        if json.loads(response.read_text()).get('http_status') == 402:
                            request = response.with_name(response.name.replace('.response.', '.request.'))
                            if request.exists():
                                approved_quota_requests.add(request.resolve().as_posix())
                    append_attempt(raw / 'quota_resume.jsonl', dict(at=utc_now(),
                        authorized_historical_requests=sorted(approved_quota_requests),
                        policy='Retry historical 402 only; stop on any new 402; no balance purchase performed'))
                    print('Authorized historical quota rejections for retry: ' + str(len(approved_quota_requests)), flush=True)
                source = Path(retry_scheduler.__file__)
                sha = hashlib.sha256(source.read_bytes()).hexdigest()
                folder = manifest / 'collector_extensions' / sha
                folder.mkdir(parents=True, exist_ok=True)
                copy = folder / source.name
                if not copy.exists():
                    copy.write_bytes(source.read_bytes())
                if hashlib.sha256(copy.read_bytes()).hexdigest() != sha:
                    raise ValueError('Retry scheduler snapshot mismatch')
                if choices.retry_incomplete:
                    source = Path(quality_retry.__file__)
                    quality_sha = hashlib.sha256(source.read_bytes()).hexdigest()
                    quality_folder = manifest / 'collector_extensions' / quality_sha
                    quality_folder.mkdir(parents=True, exist_ok=True)
                    quality_copy = quality_folder / source.name
                    if not quality_copy.exists():
                        quality_copy.write_bytes(source.read_bytes())
                    if hashlib.sha256(quality_copy.read_bytes()).hexdigest() != quality_sha:
                        raise ValueError('Quality retry snapshot mismatch')
                append_attempt(raw / 'retry_policy.jsonl', dict(at=utc_now(), retries=choices.retries,
                    skip_failed=choices.skip_failed, retry_unknown_outcomes_authorized=True,
                    retry_incomplete_outputs_authorized=choices.retry_incomplete,
                    policy_sha256=sha, policy='initial attempt plus retries; history included; permanent skips persist'))
                policy_logged = True
            return retry_inspect(root, cfg, rows)

        runner.serial.inspect_run = inspect_with_retry_policy
        runner.collect = retry_scheduler.collect
    # Imported outputs retain their original provenance. They satisfy existing
    # condition IDs without pretending to be API responses or incurring calls.
    from imported_results import inspector as import_inspector
    runner.serial.inspect_run = import_inspector(runner.serial.inspect_run)
    original_snapshot = runner.snapshot_extension
    original_http = runner.serial.request_http
    stream_paths = {}
    stream_claims = set()
    stream_lock = threading.Lock()

    def request_with_stream(opener, endpoint, secret, data=None, timeout=120):
        if data is None or not data.get('stream'):
            return original_http(opener, endpoint, secret, data=data, timeout=timeout)
        from stream_transport import request_stream
        output = None
        from retry_scheduler import REQUEST_CONTEXT
        exact_request = getattr(REQUEST_CONTEXT, 'request', None)
        if exact_request is not None:
            output = exact_request.with_name(exact_request.name.replace('.request.json', '.stream.sse'))
            return request_stream(opener, endpoint, secret, data, timeout, output)
        with stream_lock:
            for folder in stream_paths[json.dumps(data, sort_keys=True)]:
                for request in sorted(folder.glob('*.request.json'), reverse=True):
                    response = request.with_name(request.name.replace('.request.', '.response.'))
                    candidate = request.with_name(request.name.replace('.request.json', '.stream.sse'))
                    if not response.exists() and not candidate.exists() and candidate not in stream_claims:
                        output = candidate
                        stream_claims.add(candidate)
                        break
                if output is not None:
                    break
        if output is None:
            raise ValueError('No unclaimed durable request found before streaming')
        return request_stream(opener, endpoint, secret, data, timeout, output)

    runner.serial.request_http = request_with_stream

    def snapshot(root, cfg, workers, limit):
        original_snapshot(root, cfg, workers, limit)
        manifest, raw, _ = runner.serial.locations(root, cfg)
        point_model_view(manifest)
        if cfg['parameters'].get('stream'):
            with (manifest / 'requests.csv').open(newline='') as f:
                for row in csv.DictReader(f):
                    data = runner.serial.payload(row, cfg)
                    stream_paths.setdefault(json.dumps(data, sort_keys=True), []).append(raw / 'attempts' / row['story_id'])
            transport_source = Path(__file__).with_name('stream_transport.py')
            transport_hash = hashlib.sha256(transport_source.read_bytes()).hexdigest()
            transport_folder = manifest / 'collector_extensions' / transport_hash
            transport_folder.mkdir(parents=True, exist_ok=True)
            transport_copy = transport_folder / transport_source.name
            if not transport_copy.exists():
                transport_copy.write_bytes(transport_source.read_bytes())
            if hashlib.sha256(transport_copy.read_bytes()).hexdigest() != transport_hash:
                raise ValueError('Stream transport snapshot hash mismatch')
        source = Path(__file__)
        content = source.read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        folder = manifest / 'collector_extensions' / sha
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / source.name
        if not dest.exists():
            with dest.open('xb') as f:
                f.write(content)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            raise ValueError('Credential selector snapshot hash mismatch')
        append_attempt(raw / 'credential_selection.jsonl', dict(
            at=utc_now(), key_field=choices.key_name, base_url_field=choices.base_url_name,
            selector_sha256=sha, workers=workers))

    runner.snapshot_extension = snapshot
    sys.argv = [sys.argv[0], *rest]
    try:
        runner.main()
    except ValueError as error:
        raise SystemExit(str(error)) from None


if __name__ == '__main__':
    main()
