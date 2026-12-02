"""One paid, minimal API connectivity test, isolated from formal sampling.

Never retries automatically. Credentials are selected from one dotenv by name.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.request
import uuid

from collect_model import request_http, classify
from interface_test import ROOT, NoRedirect, normalize_usage, utc_now, write_json
from run_sampling import selected_credentials
from diagnose_api_network import error_details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-name', required=True)
    parser.add_argument('--key-name', default='poe_key')
    parser.add_argument('--base-url-name', default='poe_base_url')
    parser.add_argument('--env-file', type=Path, default=ROOT.parent / '.env')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--max-tokens', type=int, default=10000,
                        help='output budget including reasoning; default 10000')
    parser.add_argument('--direct', action='store_true', help='explicitly ignore proxy environment variables')
    parser.add_argument('--stream', action='store_true', help='test streamed responses with durable SSE records')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('timeout must be positive')
    if args.max_tokens < 1:
        parser.error('max-tokens must be positive')
    try:
        secret, base = selected_credentials(args.env_file, args.key_name, args.base_url_name)
    except ValueError as error:
        parser.exit(2, str(error) + '\n')
    run = time.strftime('%Y%m%d_%H%M%S', time.gmtime()) + '_' + uuid.uuid4().hex[:8]
    out = ROOT / 'data/raw/interface_test' / ('connection_' + run)
    out.mkdir(parents=True)
    data = dict(model=args.model_name, messages=[dict(role='user', content='Reply with exactly OK.')],
                max_tokens=args.max_tokens, stream=args.stream)
    if args.stream:
        data['stream_options'] = {'include_usage': True}
    write_json(out / 'request.json', data)
    write_json(out / 'test_config.json', dict(base_url=base, key_field=args.key_name,
        base_url_field=args.base_url_name, started_at=utc_now(), timeout_seconds=args.timeout,
        direct=args.direct, purpose='minimal connectivity test, not formal sampling'))
    print('Test records: ' + str(out), flush=True)
    print('Sending ONE minimal request; no automatic retries.', flush=True)
    handlers = [NoRedirect]
    if args.direct:
        handlers.append(urllib.request.ProxyHandler({}))
    started = time.monotonic()
    try:
        if args.stream:
            from stream_transport import request_stream
            env = request_stream(urllib.request.build_opener(*handlers), base + '/chat/completions',
                                 secret, data=data, timeout=args.timeout, output=out / 'response.stream.sse')
        else:
            env = request_http(urllib.request.build_opener(*handlers), base + '/chat/completions',
                               secret, data=data, timeout=args.timeout)
    except Exception as error:
        record = dict(outcome='transport_failed_unknown_outcome', **error_details(error, secret),
            elapsed_seconds=round(time.monotonic() - started, 3), at=utc_now())
        write_json(out / 'transport_error.json', record)
        print(json.dumps(record), flush=True)
        parser.exit(2, 'No response received; check Poe usage before another test.\n')
    env.update(completed_at=utc_now(), elapsed_seconds=round(time.monotonic()-started, 3))
    write_json(out / 'response.json', env)
    state, body, text, finish = classify(env, {})
    result = dict(http_status=env['http_status'], outcome=state,
        actual_model=body.get('model'), content=text, finish_reason=finish,
        usage=normalize_usage(body), elapsed_seconds=env['elapsed_seconds'])
    error = body.get('error')
    if error:
        # Body is already redacted by request_http. Keep full response on disk.
        result['api_error'] = error
    write_json(out / 'result.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if finish == 'length':
        print('Output budget exhausted. Connectivity succeeded, but complete text was not confirmed. '
              'Increase --max-tokens for a separate test.', flush=True)
        raise SystemExit(2)
    if env['http_status'] != 200 or error or state != 'received_content':
        raise SystemExit(2)
    print('PASS: API returned content. This only validates connectivity, not full sampling parameters.', flush=True)


if __name__ == '__main__':
    main()
