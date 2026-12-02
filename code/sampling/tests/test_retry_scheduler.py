import json
import threading
import unittest
from unittest.mock import patch

import test_collect_luna as fixtures
import collect_model as serial
import retry_scheduler as retry
from interface_test import write_json

class RetrySchedulerTests(unittest.TestCase):
    setUp = fixtures.CollectionTests.setUp
    response = fixtures.CollectionTests.response

    def execute(self, send, limit, workers=1, retries=3, skip=True):
        stop = threading.Event()
        inspect = retry.inspector(serial.inspect_run, retries, skip)
        with patch.object(serial, 'inspect_run', inspect), patch.object(stop, 'wait'), patch('builtins.print'):
            return retry.collect(self.root, self.cfg, self.rows, send, limit, workers, stop)

    def test_saved_unknown_is_retried_and_success_not_repeated(self):
        _,raw,_ = serial.locations(self.root,self.cfg)
        folder=raw/'attempts'/self.rows[0]['story_id'];folder.mkdir()
        write_json(folder/'001.request.json',serial.payload(self.rows[0],self.cfg))
        calls=[]
        def send(data):
            calls.append(data)
            self.assertEqual(retry.REQUEST_CONTEXT.request.name,'002.request.json')
            return self.response(data)
        result=self.execute(send,1)
        self.assertEqual(result['returned'],1)
        self.assertEqual(result['attempts'],2)
        self.assertFalse(result['blocked'])
        again=self.execute(lambda data:self.fail('already returned'),1)
        self.assertEqual(again['attempts'],2)
        self.assertEqual(len(calls),1)

    def test_initial_plus_three_retries_then_skip_and_continue(self):
        first=serial.payload(self.rows[0],self.cfg)
        calls=[]
        def send(data):
            calls.append(data)
            if data==first:raise ConnectionError('PRIVATE secret')
            return self.response(data)
        result=self.execute(send,2)
        self.assertEqual(result['returned'],1)
        self.assertEqual(result['skipped'],1)
        self.assertEqual(result['pending'],2878)
        self.assertEqual(result['attempts'],5)
        self.assertEqual(sum(data==first for data in calls),4)
        again=self.execute(lambda data:self.fail('must not retry permanent skip'),2)
        self.assertEqual(again['attempts'],5)
        _,raw,processed=serial.locations(self.root,self.cfg)
        self.assertNotIn('PRIVATE',(raw/'attempts.jsonl').read_text())
        self.assertIn('skipped_retry_exhausted',(processed/'stories.csv').read_text())

    def test_http_500_then_401_remains_fatal(self):
        calls=[]
        def send(data):
            calls.append(data)
            return dict(http_status=500 if len(calls)==1 else 401,body='{"error":{"message":"rejected"}}')
        with self.assertRaisesRegex(RuntimeError,'http_or_schema_failure'):
            self.execute(send,1)
        self.assertEqual(len(calls),2)

    def test_returned_short_content_never_regenerated(self):
        calls=[]
        def send(data):
            calls.append(data)
            return self.response(data,text='short returned text')
        result=self.execute(send,1)
        self.assertEqual(result['returned'],1)
        self.assertEqual(len(calls),1)

    def test_50_concurrent_requests_have_exact_attempt_context(self):
        barrier=threading.Barrier(50)
        paths=[];guard=threading.Lock()
        def send(data):
            request=retry.REQUEST_CONTEXT.request
            self.assertEqual(json.loads(request.read_text()),data)
            with guard:paths.append(request)
            barrier.wait(timeout=20)
            return self.response(data)
        result=self.execute(send,50,workers=50)
        self.assertEqual(result['returned'],50)
        self.assertEqual(len(set(paths)),50)

    def test_exhaustion_without_skip_halts(self):
        calls=[]
        def send(data):
            calls.append(data)
            raise TimeoutError()
        with self.assertRaisesRegex(RuntimeError,'retry attempts exhausted'):
            self.execute(send,1,skip=False)
        self.assertEqual(len(calls),4)

    def test_model_change_still_halts(self):
        with self.assertRaisesRegex(RuntimeError,'model changed'):
            self.execute(lambda data:self.response(data,model='wrong-model'),1)
