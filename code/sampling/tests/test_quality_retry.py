import json
import threading
import unittest
from unittest.mock import patch

import test_collect_luna as fixtures
import collect_model as serial
import quality_retry
import retry_scheduler
from interface_test import write_json

class QualityRetryTests(unittest.TestCase):
    setUp = fixtures.CollectionTests.setUp
    response = fixtures.CollectionTests.response

    def result(self, text, finish='stop', model=None):
        env = self.response({}, model=model)
        data = json.loads(env['body'])
        data['choices'][0].update(finish_reason=finish, message={'content':text})
        env['body'] = json.dumps(data)
        return env

    def execute(self, send, limit, allowed_quota_requests=()):
        stop = threading.Event()
        def inspect(root,cfg,rows):
            return quality_retry.inspect(root,cfg,rows,3,True,allowed_quota_requests)
        with patch.object(serial,'inspect_run',inspect), patch.object(stop,'wait'), patch('builtins.print'):
            return retry_scheduler.collect(self.root,self.cfg,self.rows,send,limit,workers=1,stop=stop)

    def test_old_partial_retried_complete_old_raw_retained(self):
        _,raw,_=serial.locations(self.root,self.cfg)
        folder=raw/'attempts'/self.rows[0]['story_id'];folder.mkdir()
        write_json(folder/'001.request.json',serial.payload(self.rows[0],self.cfg))
        old=self.result('partial story','length')
        write_json(folder/'001.response.json',old)
        story=raw/'stories'/(self.rows[0]['story_id']+'.txt');story.write_text('partial story')
        result=self.execute(lambda data:self.result('word '*750),1)
        self.assertEqual(result['returned'],1)
        self.assertEqual(result['attempts'],2)
        self.assertEqual(result['incomplete_output_attempts'],1)
        self.assertEqual(json.loads((folder/'001.response.json').read_text()),old)
        self.assertEqual(story.read_text(),'word '*750)
        self.assertEqual(result['blocked'],[])
        self.execute(lambda data:self.fail('complete ID must not be regenerated'),1)

    def test_empty_or_length_exhaustion_skips_and_continues(self):
        bad=serial.payload(self.rows[0],self.cfg)
        calls=[]
        def send(data):
            calls.append(data)
            return self.result('', 'length') if data==bad else self.result('word '*750)
        result=self.execute(send,2)
        self.assertEqual(result['returned'],1)
        self.assertEqual(result['skipped'],1)
        self.assertEqual(result['attempts'],5)
        self.assertEqual(sum(data==bad for data in calls),4)
        self.execute(lambda data:self.fail('permanent skip or success must not be retried'),2)

    def test_length_even_with_long_text_is_retried(self):
        calls=[]
        def send(data):
            calls.append(data)
            return self.result('word '*750,'length' if len(calls)==1 else 'stop')
        result=self.execute(send,1)
        self.assertEqual(len(calls),2)
        self.assertEqual(result['returned'],1)

    def test_short_stop_is_retried(self):
        calls=[]
        def send(data):
            calls.append(data)
            return self.result('tiny story' if len(calls)==1 else 'word '*750)
        result=self.execute(send,1)
        self.assertEqual(result['attempts'],2)

    def test_model_drift_is_not_retried(self):
        with self.assertRaisesRegex(RuntimeError,'model changed'):
            self.execute(lambda data:self.result('word '*750,model='wrong'),1)

    def test_authorized_old_quota_failure_can_resume_but_new_quota_stops(self):
        _,raw,_=serial.locations(self.root,self.cfg)
        folder=raw/'attempts'/self.rows[0]['story_id'];folder.mkdir()
        request=folder/'001.request.json'
        write_json(request,serial.payload(self.rows[0],self.cfg))
        write_json(folder/'001.response.json',dict(http_status=402,body='{"error":{"code":"insufficient_quota"}}'))
        authorized={request.resolve().as_posix()}
        calls=[]
        def send(data):
            calls.append(data)
            return dict(http_status=402,body='{"error":{"code":"insufficient_quota"}}')
        with self.assertRaisesRegex(RuntimeError,'http_or_schema_failure'):
            self.execute(send,1,authorized)
        self.assertEqual(len(calls),1)

    def test_authorized_old_quota_failure_then_success(self):
        _,raw,_=serial.locations(self.root,self.cfg)
        folder=raw/'attempts'/self.rows[0]['story_id'];folder.mkdir()
        request=folder/'001.request.json'
        write_json(request,serial.payload(self.rows[0],self.cfg))
        write_json(folder/'001.response.json',dict(http_status=402,body='{"error":{"code":"insufficient_quota"}}'))
        result=self.execute(lambda data:self.result('word '*750),1,{request.resolve().as_posix()})
        self.assertEqual(result['returned'],1)
        self.assertEqual(result['attempts'],2)
        self.assertEqual(result['blocked'],[])

    def test_authentication_error_is_fatal(self):
        calls=[]
        def send(data):
            calls.append(data)
            return dict(http_status=401,body='{"error":{"message":"rejected"}}')
        with self.assertRaisesRegex(RuntimeError,'http_or_schema_failure'):
            self.execute(send,1)
        self.assertEqual(len(calls),1)
