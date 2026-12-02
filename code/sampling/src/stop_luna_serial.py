"""Linux: stop an existing serial collector at a persisted request boundary.

Run from the same host/user as the nohup collector. Briefly freeze the process
while checking files, then resume if a request is still outstanding. Never
delete or change sampling records. A timeout leaves the collector running.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import time

from collect_luna import locations
from interface_test import ROOT


def persisted(raw):
    for request in (raw / 'attempts').glob('*/*.request.json'):
        response = request.with_name(request.name.replace('.request.', '.response.'))
        try:
            json.loads(request.read_text())
            envelope = json.loads(response.read_text())
        except (OSError, ValueError):
            return False
        story = raw / 'stories' / (request.parent.name + '.txt')
        if story.exists():
            try:
                data = json.loads(envelope['body'])
                choices = data.get('choices') or []
                if choices:
                    content = (choices[0].get('message') or {}).get('content')
                    expected = content if isinstance(content, str) else ''
                    if story.read_text() != expected:
                        return False
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                return False
    return True


def process_state(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('State:'):
                return line.split()[1]
    except FileNotFoundError:
        return None


def stop_when_persisted(pid, raw, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process_state(pid) in (None, 'Z'):
            return
        paused = False
        try:
            os.kill(pid, signal.SIGSTOP)
            paused = True
            while process_state(pid) not in (None, 'Z', 'T'):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Could not pause collector; collector will be resumed')
                time.sleep(0.01)
            if process_state(pid) in (None, 'Z'):
                return
            if persisted(raw):
                # SIGTERM has its default disposition in the original script.
                # Queue it while frozen; SIGCONT permits termination.
                os.kill(pid, signal.SIGTERM)
                os.kill(pid, signal.SIGCONT)
                paused = False
                while process_state(pid) not in (None, 'Z'):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Termination not confirmed; do not launch another collector')
                    time.sleep(0.05)
                return
        except ProcessLookupError:
            return
        finally:
            if paused:
                try:
                    os.kill(pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
        time.sleep(0.2)
    raise TimeoutError('No persisted boundary found; collector left running. Inspect outstanding requests.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    if args.pid <= 1 or args.timeout <= 0:
        parser.error('pid must be > 1 and timeout must be positive')
    proc = Path(f'/proc/{args.pid}')
    argv = proc.joinpath('cmdline').read_bytes().decode().rstrip('\0').split('\0')
    cwd = proc.joinpath('cwd').resolve()
    expected = (ROOT / 'src/collect_luna.py').resolve()
    scripts = [arg for arg in argv if Path(arg).name == 'collect_luna.py']
    if len(scripts) != 1 or (cwd / scripts[0]).resolve() != expected or '--run' not in argv:
        parser.error('PID is not this project\'s serial --run collector')
    if '--config' in argv or any(arg.startswith('--config=') for arg in argv):
        parser.error('This helper supports only the default run configuration')
    if process_state(args.pid) in ('T', 't'):
        parser.error('Process was already stopped; investigate before proceeding')
    cfg = json.loads((ROOT / 'configs/luna_formal_20261118.json').read_text())
    _, raw, _ = locations(ROOT, cfg)
    print('Waiting for the current response to be saved; do not force-kill the collector.', flush=True)
    stop_when_persisted(args.pid, raw, args.timeout)
    print('Serial collector stopped. Run --status to verify before starting parallel collection.', flush=True)


if __name__ == '__main__':
    main()
