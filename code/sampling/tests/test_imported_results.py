import csv
import hashlib
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import test_collect_luna as fixtures
import collect_model as serial
import imported_results
import quality_retry
import retry_scheduler
from interface_test import write_json

class ImportedResultsTests(unittest.TestCase):
    setUp = fixtures.CollectionTests.setUp
    response = fixtures.CollectionTests.response

    def import_first(self):
        source=self.root/'source';(source/'manifest').mkdir(parents=True);(source/'stories').mkdir()
        source_rows=[dict(r,story_id='SOURCE_'+r['story_id']) for r in self.rows]
        table=source/'manifest/requests.csv'
        with table.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(source_rows[0]));writer.writeheader();writer.writerows(source_rows)
        text='imported '*750
        (source/'stories'/(source_rows[0]['story_id']+'.txt')).write_text(text)
        manifest,raw,_=serial.locations(self.root,self.cfg)
        (raw/'stories'/(self.rows[0]['story_id']+'.txt')).write_text(text)
        entry=dict(story_id=self.rows[0]['story_id'],source_story_id=source_rows[0]['story_id'],
                   condition=list(imported_results.key(self.rows[0])),sha256=hashlib.sha256(text.encode()).hexdigest())
        (manifest/'imported_stories.jsonl').write_text(json.dumps(entry)+'\n')
        write_json(manifest/'import_meta.json',dict(source_model_directory=str(source),source_manifest_sha256=hashlib.sha256(table.read_bytes()).hexdigest()))
        return source

    def test_imported_id_skipped_and_new_output_projected_without_fake_usage(self):
        source=self.import_first()
        stop=threading.Event();calls=[]
        def send(data):
            calls.append(data)
            return self.response(data)
        def base(root,cfg,rows):return quality_retry.inspect(root,cfg,rows,3,True)
        with patch.object(serial,'inspect_run',imported_results.inspector(base)),patch.object(stop,'wait'),patch('builtins.print'):
            status=retry_scheduler.collect(self.root,self.cfg,self.rows,send,2,1,stop)
        self.assertEqual(len(calls),1)
        self.assertEqual(status['returned'],2)
        self.assertEqual(status['imported'],1)
        self.assertEqual(status['api_returned'],1)
        self.assertEqual(status['known_total_tokens'],950)
        _,raw,processed=serial.locations(self.root,self.cfg)
        self.assertFalse((raw/'attempts'/self.rows[0]['story_id']).exists())
        self.assertEqual(len(list((source/'stories').glob('*.txt'))),2)
        with (processed/'stories.csv').open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(rows[0]['status'],'imported_text_verified')
        self.assertEqual(rows[0]['finish_reason'],'')
        self.assertEqual(rows[0]['total_tokens'],'')
        self.assertEqual(rows[0]['api_finish_reason_verified'],'False')

    def test_changed_imported_text_blocks_sampling(self):
        self.import_first()
        _,raw,_=serial.locations(self.root,self.cfg)
        (raw/'stories'/(self.rows[0]['story_id']+'.txt')).write_text('tampered')
        inspect=imported_results.inspector(serial.inspect_run)
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            inspect(self.root,self.cfg,self.rows)
