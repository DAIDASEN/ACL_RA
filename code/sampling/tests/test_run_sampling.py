import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import run_sampling as selector


class ModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.template = self.root / 'template.json'
        self.template.write_bytes((ROOT / 'configs/deepseek_flash_official_formal_20261119.json').read_bytes())
        self.output = self.root / 'configs'

    def test_same_model_resumes_original(self):
        self.assertEqual(selector.model_config(self.template, 'deepseek-flash',
                         'https://api.deepseek.com', self.output), self.template)

    def test_new_model_is_isolated_and_repeatable(self):
        before = self.template.read_bytes()
        path = selector.model_config(self.template, 'vendor/model-b', 'https://gateway.example/v1', self.output)
        cfg = json.loads(path.read_text())
        self.assertEqual(cfg['requested_model'], 'vendor/model-b')
        self.assertEqual(cfg['base_url'], 'https://gateway.example/v1')
        self.assertIsNone(cfg['expected_actual_model'])
        self.assertNotEqual(cfg['run_id'], json.loads(before)['run_id'])
        self.assertEqual(self.template.read_bytes(), before)
        self.assertEqual(path, selector.model_config(self.template, 'vendor/model-b', 'https://gateway.example/v1', self.output))
        other = selector.model_config(self.template, 'vendor/model-b', 'https://other.example/v1', self.output)
        self.assertNotEqual(path, other)
        original = json.loads(before)
        original['parameters']['temperature'] = 0.9
        self.template.write_text(json.dumps(original))
        self.assertNotEqual(path, selector.model_config(self.template, 'vendor/model-b', 'https://gateway.example/v1', self.output))

    def test_cli_auto_prepares_under_collector_lock_path(self):
        env = self.root / '.env'
        env.write_text('CUSTOM_KEY=test-only\nCUSTOM_URL=https://api.deepseek.com\n')
        argv = ['run_sampling.py', '--config', str(self.template), '--env-file', str(env),
                '--key-name', 'CUSTOM_KEY', '--base-url-name', 'CUSTOM_URL',
                '--model-name', 'another-model', '--results-dir', str(self.root / 'results'), '--run', '--limit', '1']
        original_inspect = selector.runner.serial.inspect_run
        self.addCleanup(setattr, selector.runner.serial, 'inspect_run', original_inspect)
        original_http = selector.runner.serial.request_http
        self.addCleanup(setattr, selector.runner.serial, 'request_http', original_http)
        original_locations = selector.runner.serial.locations
        self.addCleanup(setattr, selector.runner.serial, 'locations', original_locations)
        original_verify = selector.runner.serial.verify
        original_credentials = selector.runner.credentials
        original_snapshot = selector.runner.snapshot_extension
        self.addCleanup(setattr, selector.runner.serial, 'verify', original_verify)
        self.addCleanup(setattr, selector.runner, 'credentials', original_credentials)
        self.addCleanup(setattr, selector.runner, 'snapshot_extension', original_snapshot)
        def fake_main():
            args = sys.argv
            cfg = json.loads(Path(args[args.index('--config') + 1]).read_text())
            rows = selector.runner.serial.verify(self.root / 'experiment', cfg)
            self.assertEqual(len(rows), 2880)
            self.assertEqual(rows, selector.runner.serial.verify(self.root / 'experiment', cfg))
            self.assertEqual(selector.runner.credentials(env), ('test-only', 'https://api.deepseek.com'))
        # Keep derived files inside this test's temporary directory.
        with patch.object(selector, 'ROOT', self.root), patch.object(sys, 'argv', argv), patch.object(selector.runner, 'main', fake_main):
            selector.main()

    def test_results_attach_existing_and_new_storage(self):
        legacy = self.root / 'legacy'
        cfg = json.loads(self.template.read_text())
        original_locations = selector.runner.serial.locations
        manifest, raw, processed = original_locations(legacy, cfg)
        for p in (manifest, raw / 'stories', processed):
            p.mkdir(parents=True, exist_ok=True)
        (raw / 'stories' / 'existing.txt').write_text('saved')
        locations = selector.result_locations(legacy, cfg, self.root / 'results', original_locations)
        self.assertTrue(locations[0].is_symlink())
        self.assertEqual((self.root / 'results/deepseek-flash/stories/existing.txt').read_text(), 'saved')
        self.assertEqual(locations, selector.result_locations(legacy, cfg, self.root / 'results', original_locations))
        cfg['requested_model'] = 'new-model'
        cfg['run_id'] = 'new-run'
        fresh = selector.result_locations(legacy, cfg, self.root / 'results', original_locations)
        self.assertEqual(fresh[0], self.root / 'results/new-model/runs/new-run/manifest')
        self.assertFalse(fresh[0].exists())

    def test_output_limit_updates_reservation_without_changing_old_run(self):
        before = self.template.read_bytes()
        path = selector.model_config(self.template, 'deepseek-flash',
                    'https://api.deepseek.com', self.output, max_tokens=10000)
        cfg = json.loads(path.read_text())
        self.assertNotEqual(path, self.template)
        self.assertEqual(cfg['parameters']['max_tokens'], 10000)
        self.assertGreaterEqual(cfg['conservative_tokens_per_attempt'], 10500)
        self.assertGreaterEqual(cfg['attempt_token_budget'], 10500 * 2880)
        self.assertEqual(self.template.read_bytes(), before)

    def test_stream_has_separate_frozen_design(self):
        plain = selector.model_config(self.template, 'new-model', 'https://api.poe.com/v1', self.output, 10000)
        streamed = selector.model_config(self.template, 'new-model', 'https://api.poe.com/v1', self.output, 10000, True)
        self.assertNotEqual(plain, streamed)
        cfg = json.loads(streamed.read_text())
        self.assertTrue(cfg['parameters']['stream'])
        self.assertEqual(cfg['parameters']['stream_options'], {'include_usage': True})

    def test_poe_low_effort_uses_custom_parameters_and_isolated_run(self):
        default = selector.model_config(self.template, 'mistral-large-4', 'https://api.poe.com/v1', self.output, 10000, True)
        low = selector.model_config(self.template, 'mistral-large-4', 'https://api.poe.com/v1', self.output, 10000, True, 'low')
        cfg = json.loads(low.read_text())
        self.assertNotEqual(low, default)
        self.assertEqual(cfg['parameters']['extra_body']['reasoning_effort'], 'low')
        self.assertNotIn('reasoning_effort', cfg['parameters'])
        self.assertTrue(cfg['parameters']['stream'])
        self.assertEqual(cfg['parameters']['max_tokens'], 10000)

    def test_poe_gemini_uses_thinking_level_and_disables_search(self):
        path = selector.model_config(self.template, 'gemini-3.8-flash', 'https://api.poe.com/v1', self.output, 10000, True, 'low')
        cfg = json.loads(path.read_text())
        self.assertEqual(cfg['parameters']['extra_body']['thinking_level'], 'low')
        self.assertFalse(cfg['parameters']['extra_body']['web_search'])
        self.assertNotIn('reasoning_effort', cfg['parameters']['extra_body'])
        self.assertNotIn('reasoning_effort', cfg['parameters'])

    def test_existing_model_case_is_reused(self):
        canonical = self.root / 'results' / 'Gemini-3.8-Flash'
        canonical.mkdir(parents=True)
        cfg = json.loads(self.template.read_text())
        cfg.update(requested_model='gemini-3.8-flash', run_id='gemini-run')
        locations = selector.result_locations(self.root/'experiment', cfg, self.root/'results', selector.runner.serial.locations)
        self.assertEqual(locations[0], canonical/'runs/gemini-run/manifest')
        self.assertFalse((self.root/'results/gemini-3.8-flash').exists())

    def test_invalid_name_rejected(self):
        with self.assertRaises(ValueError):
            selector.model_config(self.template, ' bad ', 'https://api.deepseek.com', self.output)
