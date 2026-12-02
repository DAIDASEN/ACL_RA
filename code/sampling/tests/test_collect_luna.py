import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from collect_luna import collect, inspect_run, locations, make_rows, payload, prepare, verify
from interface_test import write_json


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = json.loads((ROOT / 'configs/luna_formal_20261118.json').read_text())
        self.rows = prepare(self.root, self.cfg)

    def response(self, data, model=None, text=None):
        return dict(http_status=200, provider_request_id='test-only', body=json.dumps(dict(
            model=model or self.cfg['expected_actual_model'],
            usage=dict(prompt_tokens=50, completion_tokens=900, total_tokens=950),
            choices=[dict(finish_reason='stop', message=dict(content=text or 'word ' * 750))])))

    def test_balanced_design_frozen_manifest_and_prompt_integrity(self):
        self.assertEqual(len(self.rows), 2880)
        counts = Counter((r['country'], r['genre'], r['wording']) for r in self.rows)
        self.assertEqual(set(counts.values()), {20})
        self.assertEqual(len(counts), 144)
        self.assertEqual(verify(self.root, self.cfg), self.rows)
        none = next(r for r in self.rows if r['country'] == 'NONE' and r['genre'] == 'OPEN')
        self.assertNotIn('NONE', none['user_prompt'])
        self.assertNotIn('OPEN', none['user_prompt'])
        manifest, _, _ = locations(self.root, self.cfg)
        with (manifest/'requests.csv').open('a') as f:
            f.write('tampering')
        with self.assertRaises(ValueError):
            verify(self.root, self.cfg)

    def test_returned_content_not_retried_and_story_copy_recovered(self):
        calls = []
        def send(data):
            calls.append(data)
            return self.response(data, text='short but returned')
        with patch('builtins.print'):
            collect(self.root, self.cfg, self.rows, send, 1)
        _, raw, _ = locations(self.root, self.cfg)
        story = raw/'stories'/(self.rows[0]['story_id']+'.txt')
        self.assertEqual(story.read_text(), 'short but returned')
        story.unlink()  # Simulate missing derived copy after response was committed.
        collect(self.root, self.cfg, self.rows, send, 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(story.read_text(), 'short but returned')

    def test_ambiguous_attempt_blocks_resume_without_call(self):
        _, raw, _ = locations(self.root, self.cfg)
        folder = raw/'attempts'/self.rows[0]['story_id']
        folder.mkdir()
        write_json(folder/'001.request.json', payload(self.rows[0], self.cfg))
        def forbidden(data):
            self.fail('Unknown outcome must never be retried automatically')
        with self.assertRaisesRegex(RuntimeError, 'without response'):
            collect(self.root, self.cfg, self.rows, forbidden, 2)

    def test_model_drift_saved_and_halts_before_next_request(self):
        calls = []
        def send(data):
            calls.append(data)
            return self.response(data, model='different-provider-version')
        with patch('builtins.print'), self.assertRaisesRegex(RuntimeError, 'model changed'):
            collect(self.root, self.cfg, self.rows, send, 2)
        self.assertEqual(len(calls), 1)
        summary, done = inspect_run(self.root, self.cfg, self.rows)
        self.assertEqual(len(done), 1)
        self.assertEqual(summary['known_total_tokens'], 950)

    def test_budget_stops_before_any_request(self):
        self.cfg['attempt_token_budget'] = 2999
        def forbidden(data):
            self.fail('Budget must be checked before sending')
        with self.assertRaisesRegex(RuntimeError, 'budget'):
            collect(self.root, self.cfg, self.rows, forbidden, 1)

    def test_only_rate_limits_retry_and_retries_are_bounded(self):
        calls = []
        def send(data):
            calls.append(data)
            return dict(http_status=429, body='{"error":{"message":"rate limit"}}')
        with patch('time.sleep'), patch('builtins.print'), self.assertRaisesRegex(RuntimeError, 'exhausted'):
            collect(self.root, self.cfg, self.rows, send, 1)
        self.assertEqual(len(calls), 4)
        with self.assertRaises(RuntimeError):
            collect(self.root, self.cfg, self.rows, send, 1)
        self.assertEqual(len(calls), 4)

    def test_transport_failure_is_persisted_and_never_retried(self):
        def send(data):
            raise TimeoutError('private exception detail must not be logged')
        with self.assertRaisesRegex(RuntimeError, 'outcome unknown'):
            collect(self.root, self.cfg, self.rows, send, 1)
        _, raw, _ = locations(self.root, self.cfg)
        self.assertNotIn('private exception detail', (raw/'attempts.jsonl').read_text())
        with self.assertRaisesRegex(RuntimeError, 'without response'):
            collect(self.root, self.cfg, self.rows, self.response, 1)


if __name__ == '__main__':
    unittest.main()
