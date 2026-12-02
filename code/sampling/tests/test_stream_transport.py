import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from stream_transport import consume_stream

class StreamTransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'attempt.sse'
    def stream(self, events, done=True):
        text=': heartbeat\n\n'+''.join('data: '+json.dumps(e,ensure_ascii=False)+'\n\n' for e in events)
        if done:text+='data: [DONE]\n\n'
        return io.BytesIO(text.encode())
    def test_merges_unicode_reasoning_and_separate_usage(self):
        events=[{'model':'m','choices':[{'delta':{'reasoning_content':'private reasoning'}}]},
                {'choices':[{'delta':{'content':'你好 '}}]},
                {'choices':[{'delta':{'content':'world'},'finish_reason':'stop'}]},
                {'choices':[],'usage':{'prompt_tokens':20,'completion_tokens':10,'total_tokens':30}}]
        result=consume_stream(self.stream(events),self.path,'SECRET')
        self.assertEqual(result['choices'][0]['message']['content'],'你好 world')
        self.assertEqual(result['usage']['total_tokens'],30)
        self.assertTrue(self.path.exists())
    def test_incomplete_stream_preserves_partial_data_and_fails(self):
        events=[{'model':'m','choices':[{'delta':{'content':'partial SECRET'}}]}]
        with self.assertRaisesRegex(ValueError,'Incomplete stream'):
            consume_stream(self.stream(events,False),self.path,'SECRET')
        self.assertIn('partial',self.path.read_text())
        self.assertNotIn('SECRET',self.path.read_text())
    def test_stream_error_never_becomes_success(self):
        with self.assertRaisesRegex(ValueError,'Stream returned an error'):
            consume_stream(self.stream([{'error':{'message':'bad'}}]),self.path,'SECRET')
    def test_model_drift_within_stream_fails(self):
        with self.assertRaisesRegex(ValueError,'Model changed'):
            consume_stream(self.stream([{'model':'a'},{'model':'b'}]),self.path,'SECRET')
