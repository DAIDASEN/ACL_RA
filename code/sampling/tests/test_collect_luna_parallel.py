import json
import threading
import unittest
from unittest.mock import patch

import test_collect_luna as fixtures
import collect_luna as serial
import collect_luna_parallel as parallel


class ParallelCollectionTests(unittest.TestCase):
    setUp = fixtures.CollectionTests.setUp
    response = fixtures.CollectionTests.response

    def test_ten_overlap_resume_and_no_duplicates(self):
        with patch('builtins.print'):
            serial.collect(self.root, self.cfg, self.rows, self.response, 1)
        barrier = threading.Barrier(10)
        calls, guard = [], threading.Lock()

        def send(data):
            with guard:
                calls.append(data)
            barrier.wait(timeout=10)  # Fails if ten workers do not overlap.
            return self.response(data)

        with patch('builtins.print'):
            result = parallel.collect(self.root, self.cfg, self.rows, send, 11)
            again = parallel.collect(self.root, self.cfg, self.rows, send, 11)
        self.assertEqual(len(calls), 10)
        self.assertEqual(result['returned'], 11)
        self.assertEqual(again['attempts'], 11)
        self.assertEqual(result['blocked'], [])

    def test_model_drift_drains_current_wave_and_stops(self):
        barrier = threading.Barrier(10)

        def send(data):
            barrier.wait(timeout=10)
            drift = data == serial.payload(self.rows[0], self.cfg)
            return self.response(data, model='wrong-version' if drift else None)

        with patch('builtins.print'), self.assertRaisesRegex(RuntimeError, 'model changed'):
            parallel.collect(self.root, self.cfg, self.rows, send, 20)
        result, done = serial.inspect_run(self.root, self.cfg, self.rows)
        self.assertEqual(result['attempts'], 10)
        self.assertEqual(len(done), 10)
        self.assertEqual(result['known_total_tokens'], 9500)

    def test_transport_failure_drains_and_blocks_resume(self):
        barrier = threading.Barrier(10)

        def send(data):
            barrier.wait(timeout=10)
            if data == serial.payload(self.rows[0], self.cfg):
                raise TimeoutError('PRIVATE detail')
            return self.response(data)

        with patch('builtins.print'), self.assertRaisesRegex(RuntimeError, 'without response'):
            parallel.collect(self.root, self.cfg, self.rows, send, 20)
        result, done = serial.inspect_run(self.root, self.cfg, self.rows)
        self.assertEqual(result['attempts'], 10)
        self.assertEqual(len(done), 9)
        _, raw, _ = serial.locations(self.root, self.cfg)
        self.assertNotIn('PRIVATE', (raw / 'attempts.jsonl').read_text())
        with self.assertRaisesRegex(RuntimeError, 'without response'):
            parallel.collect(self.root, self.cfg, self.rows,
                             lambda data: self.fail('must not send'), 20)

    def test_budget_reserves_entire_wave_before_sending(self):
        self.cfg['attempt_token_budget'] = 7500
        with patch('builtins.print'), self.assertRaisesRegex(RuntimeError, 'budget'):
            parallel.collect(self.root, self.cfg, self.rows, self.response, 10)
        result, _ = serial.inspect_run(self.root, self.cfg, self.rows)
        self.assertEqual(result['attempts'], 2)
        self.assertEqual(result['conservative_token_reservation'], 6000)

    def test_stop_drains_wave_without_new_requests(self):
        barrier, stop = threading.Barrier(10), threading.Event()

        def send(data):
            barrier.wait(timeout=10)
            stop.set()
            return self.response(data)

        with patch('builtins.print'):
            result = parallel.collect(self.root, self.cfg, self.rows, send, 20, stop=stop)
        self.assertEqual(result['returned'], 10)
        self.assertEqual(result['attempts'], 10)
        self.assertEqual(result['blocked'], [])

    def test_rate_limit_retries_are_bounded(self):
        stop = threading.Event()
        with patch.object(stop, 'wait'), patch('builtins.print'), self.assertRaisesRegex(RuntimeError, 'exhausted'):
            parallel.collect(self.root, self.cfg, self.rows,
                lambda data: dict(http_status=429, body='{"error":"rate limited"}'),
                2, stop=stop)
        result, _ = serial.inspect_run(self.root, self.cfg, self.rows)
        self.assertEqual(result['attempts'], 8)
        self.assertEqual(result['returned'], 0)

    def test_extension_snapshot_preserves_frozen_manifest(self):
        manifest, raw, _ = serial.locations(self.root, self.cfg)
        before = serial.digest(manifest / 'manifest_meta.json')
        parallel.snapshot_extension(self.root, self.cfg, 10, 2880)
        self.assertEqual(serial.digest(manifest / 'manifest_meta.json'), before)
        self.assertEqual(serial.verify(self.root, self.cfg), self.rows)
        invocation = json.loads((raw / 'collector_invocations.jsonl').read_text())
        snapshot = manifest / 'collector_extensions' / invocation['sha256'] / invocation['collector']
        self.assertEqual(serial.digest(snapshot), invocation['sha256'])


if __name__ == '__main__':
    unittest.main()
