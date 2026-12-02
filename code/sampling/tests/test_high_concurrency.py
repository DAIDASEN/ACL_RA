import threading
import unittest
from unittest.mock import patch
import test_collect_luna as fixtures
import collect_models_high_concurrency as high

class HighConcurrencyTests(unittest.TestCase):
    setUp = fixtures.CollectionTests.setUp
    response = fixtures.CollectionTests.response

    def test_100_overlap_and_resume_without_duplicate(self):
        barrier = threading.Barrier(100)
        calls, lock = [], threading.Lock()
        def send(data):
            with lock:
                calls.append(data)
            barrier.wait(timeout=20)
            return self.response(data)
        with patch('builtins.print'):
            status = high.collect(self.root, self.cfg, self.rows, send, 100, workers=100)
            again = high.collect(self.root, self.cfg, self.rows, send, 100, workers=100)
        self.assertEqual(len(calls), 100)
        self.assertEqual(status['returned'], 100)
        self.assertEqual(again['attempts'], 100)
        self.assertEqual(status['blocked'], [])

    def test_rejects_out_of_range_workers(self):
        with self.assertRaisesRegex(ValueError, '1..100'):
            high.collect(self.root, self.cfg, self.rows, self.response, 1, workers=101)
