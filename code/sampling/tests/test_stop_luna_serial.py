import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from stop_luna_serial import persisted, process_state, stop_when_persisted


@unittest.skipUnless(sys.platform == 'linux', 'Linux process control')
class StopSerialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name)
        self.folder = self.raw / 'attempts' / 'story'
        self.folder.mkdir(parents=True)

    def child(self, code, *args):
        proc = subprocess.Popen([sys.executable, '-c', code, *map(str, args)])
        def cleanup():
            if proc.poll() is None:
                proc.send_signal(signal.SIGCONT)
                proc.terminate()
            proc.wait(timeout=5)
        self.addCleanup(cleanup)
        return proc

    def test_waits_for_response_then_terminates(self):
        proc = self.child('''
import json, sys, time
from pathlib import Path
folder = Path(sys.argv[1])
(folder / '001.request.json').write_text('{}')
time.sleep(0.3)
(folder / '001.response.json').write_text(json.dumps({'body': '{}'}))
time.sleep(60)
''', self.folder)
        deadline = time.monotonic() + 5
        while not (self.folder / '001.request.json').exists():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        self.assertFalse(persisted(self.raw))
        stop_when_persisted(proc.pid, self.raw, timeout=5)
        self.assertEqual(proc.wait(timeout=5), -signal.SIGTERM)
        self.assertTrue(persisted(self.raw))

    def test_timeout_resumes_process_without_deleting_request(self):
        (self.folder / '001.request.json').write_text('{}')
        proc = self.child('import time; time.sleep(60)')
        with self.assertRaises(TimeoutError):
            stop_when_persisted(proc.pid, self.raw, timeout=0.15)
        self.assertIsNone(proc.poll())
        self.assertNotEqual(process_state(proc.pid), 'T')
        self.assertTrue((self.folder / '001.request.json').exists())

    def test_partial_response_or_story_is_not_a_safe_boundary(self):
        (self.folder / '001.request.json').write_text('{}')
        response = self.folder / '001.response.json'
        response.write_text('{')
        self.assertFalse(persisted(self.raw))
        response.write_text(json.dumps({'body': json.dumps({
            'choices': [{'message': {'content': 'complete story'}}]})}))
        stories = self.raw / 'stories'
        stories.mkdir()
        (stories / 'story.txt').write_text('complete')
        self.assertFalse(persisted(self.raw))
        (stories / 'story.txt').write_text('complete story')
        self.assertTrue(persisted(self.raw))
