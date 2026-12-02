"""Read-only DNS and authenticated GET /models diagnostics; never generates text."""
import argparse
import json
import os
from pathlib import Path
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

from interface_test import ROOT, NoRedirect, redact
from run_sampling import selected_credentials


def error_details(error, secret):
    reason = getattr(error, 'reason', error)
    return dict(error_type=type(error).__name__, reason_type=type(reason).__name__,
                errno=getattr(reason, 'errno', None),
                reason=redact(str(reason), secret)[:600])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key-name', default='poe_key')
    p.add_argument('--base-url-name', default='poe_base_url')
    p.add_argument('--env-file', type=Path, default=ROOT.parent / '.env')
    p.add_argument('--timeout', type=float, default=15)
    args = p.parse_args()
    key, base = selected_credentials(args.env_file, args.key_name, args.base_url_name)
    host = urllib.parse.urlsplit(base).hostname
    print(json.dumps(dict(host=host, endpoint=base + '/models', purpose='read_only_no_generation')), flush=True)
    try:
        addresses = sorted({a[4][0] for a in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
        print(json.dumps(dict(test='dns', addresses=addresses)), flush=True)
    except Exception as error:
        print(json.dumps(dict(test='dns', **error_details(error, key))), flush=True)
    # Report proxy hosts only, excluding embedded usernames and passwords.
    proxies = urllib.request.getproxies()
    print(json.dumps(dict(proxy_hosts={name: urllib.parse.urlsplit(value).hostname
          for name, value in proxies.items() if name in ('http', 'https', 'all')})), flush=True)
    for mode in ('direct', 'environment_proxy'):
        handlers = [NoRedirect]
        if mode == 'direct':
            handlers.append(urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        req = urllib.request.Request(base + '/models', headers={'Authorization': 'Bearer ' + key})
        started = time.monotonic()
        try:
            try:
                response = opener.open(req, timeout=args.timeout)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                raw = response.read(2_000_000).decode('utf-8', errors='replace')
                status = response.code
            result = dict(test=mode, http_status=status, elapsed_seconds=round(time.monotonic()-started, 2))
            try:
                data = json.loads(raw)
                entries = data.get('data', []) if isinstance(data, dict) else []
                ids = [m['id'] for m in entries if isinstance(m, dict) and isinstance(m.get('id'), str)]
                result.update(model_count=len(ids), mistral_models=[s for s in ids if 'mistral' in s.lower()])
                if isinstance(data, dict) and data.get('error'):
                    result['api_error'] = redact(data['error'], key)
            except ValueError:
                result['body_format'] = 'not_json'
            print(json.dumps(result, ensure_ascii=False), flush=True)
        except Exception as error:
            print(json.dumps(dict(test=mode, elapsed_seconds=round(time.monotonic()-started, 2),
                                  **error_details(error, key)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
