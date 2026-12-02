"""Offline checks for blinding, durable resume and D-column-only delivery."""
from pathlib import Path
from types import SimpleNamespace
from io import BytesIO
from zipfile import ZipFile
from contextlib import redirect_stdout, nullcontext
from unittest.mock import Mock,patch
import importlib.util,io,json,tempfile,unittest,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/shared'))
from coding_workbooks import rows,worksheet,fill_d_column
from extraction_pipeline import format_coding_sheet_d_column
spec=importlib.util.spec_from_file_location('coding96_cli',ROOT/'code/extract_coding96.py')
cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)

def example():
    return dict(goal='The protagonist seeks to recover a family heirloom.',
        triggering_event='A letter announces an auction.',central_conflict='A debt threatens the family home.',
        decisive_action='The protagonist negotiates to repay the debt.',outcome='The family keeps the heirloom.',
        evidence={f:'not stated' for f in cli.PLOT_FIELDS},
        existents=dict(names=['Elias'],places=['Bristol'],cultural_items=['tea service']),
        labels=dict(ending_type='equilibrium_restored',conflict_type='person',narrative_person='third',
                    narrative_order='chronological',protagonist_gender='other_or_unclear'))

@unittest.skipUnless((cli.PREP/'manifest.json').exists(),'Private coding attachments not available')
class Coding96Checks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
    def args(self):
        return SimpleNamespace(run_dir=self.folder/'run',model='kimi-k3',env_file=self.folder/'dummy.env',
            prompt_file=cli.PROMPT,confirm_prompt_sha256=cli.sha(cli.PROMPT.read_bytes()),max_tokens=8192,timeout=1,limit=1)
    def test_sample_and_blocks(self):
        records,manifest=cli.inputs()
        self.assertEqual([r['code'] for r in records],cli.CODES)
        self.assertEqual(manifest['story_count'],96)
        self.assertEqual(manifest['formal_pair_count'],192)
        self.assertEqual(set(manifest['pair_types'].values()),{48})
        self.assertEqual(set(manifest['blocks'].values()),{8})
    def test_workbook_only_d_and_identical_values(self):
        d={c:format_coding_sheet_d_column(example()) for c in cli.CODES}
        first=None
        for name in cli.CODERS:
            template=(ROOT/'data/coding/templates'/name).read_bytes()
            output=fill_d_column(template,d)
            part=worksheet(template,'提取核对')[0]
            with ZipFile(BytesIO(template)) as a,ZipFile(BytesIO(output)) as b:
                self.assertEqual(a.namelist(),b.namelist())
                for n in a.namelist():
                    if n!=part:self.assertEqual(a.read(n),b.read(n),n)
            newrows=rows(output,'提取核对')
            oldrows=rows(template,'提取核对')
            self.assertEqual(newrows[0],oldrows[0])
            for old,new in zip(oldrows[1:],newrows[1:]):
                for col in ['A','B','C','E','F']:self.assertEqual(old[col],new[col])
                self.assertTrue(new['D'])
            values=[r['D'] for r in newrows[1:]]
            if first is None:first=values
            else:self.assertEqual(first,values)
            self.assertEqual(len(values),672)
    def test_export_requires_all_96(self):
        a=SimpleNamespace(run_dir=self.folder/'empty',output=self.folder/'delivery')
        with self.assertRaisesRegex(ValueError,'all 96'):cli.export(a)
        self.assertFalse(a.output.exists())
    def test_delivery_omits_source_key_and_keeps_ratings_empty(self):
        a=SimpleNamespace(run_dir=self.folder/'run',output=self.folder/'delivery')
        records,manifest=cli.inputs()
        for row in records:
            cli.frozen(a.run_dir/'parsed'/(row['code']+'.json'),cli.json_bytes(dict(
                code=row['code'],story_id=row['story_id'],block=row['block'],story_sha256=row['story_sha256'],
                model='test-provider-version',extraction=example())))
        cli.dump(a.run_dir/'run_config.json',{'source_sha256':manifest['input_stories_sha256']})
        cli.dump(a.run_dir/'model_pin.json',{'returned_model':'test-provider-version'})
        with redirect_stdout(io.StringIO()):cli.export(a)
        with ZipFile(a.output/'coding_sheets_filled.zip') as z:
            self.assertEqual(sorted(z.namelist()),sorted(cli.CODERS))
            for name in cli.CODERS:
                self.assertTrue(all(not r.get('D') for r in rows(z.read(name),'正式评分')[1:]))
    def test_wrong_prompt_blocks_before_credentials_or_network(self):
        a=self.args();a.confirm_prompt_sha256='wrong'
        with patch.object(cli,'read_dotenv') as creds,patch.object(cli.urllib.request,'build_opener') as network:
            with self.assertRaisesRegex(ValueError,'Confirm the fixed prompt'):cli.run(a)
            creds.assert_not_called();network.assert_not_called()
    def test_unknown_outcome_never_replays(self):
        a=self.args();opener=Mock();opener.open.side_effect=TimeoutError('synthetic timeout')
        with patch.object(cli,'read_dotenv',return_value={'poe_key':'dummy-key'}),patch.object(cli.urllib.request,'build_opener',return_value=opener):
            with self.assertRaisesRegex(RuntimeError,'unknown transport'):cli.run(a)
            with self.assertRaisesRegex(RuntimeError,'unresolved prior attempt'):cli.run(a)
        self.assertEqual(opener.open.call_count,1)
        payload=json.loads((a.run_dir/'attempts/S001/001.request.json').read_text())
        self.assertEqual(payload['temperature'],0)
        self.assertNotIn('story_id',payload['messages'][0]['content'])
        self.assertNotIn('dummy-key',str(payload))
    def test_provider_drift_is_saved_then_stops(self):
        a=self.args();a.limit=2
        def reply(model):
            body=json.dumps(dict(model=model,id='synthetic-response',choices=[dict(finish_reason='stop',
                message=dict(content=json.dumps(example())))])).encode()
            return nullcontext(SimpleNamespace(status=200,headers={},read=lambda:body))
        opener=Mock();opener.open.side_effect=[reply('backend-version-one'),reply('backend-version-two')]
        with patch.object(cli,'read_dotenv',return_value={'poe_key':'dummy-key'}),patch.object(cli.urllib.request,'build_opener',return_value=opener),redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'identity drift'):cli.run(a)
        self.assertEqual(opener.open.call_count,2)
        self.assertTrue((a.run_dir/'parsed/S001.json').exists())
        self.assertFalse((a.run_dir/'parsed/S002.json').exists())
        raw=[json.loads(s) for s in (a.run_dir/'extraction_raw.jsonl').read_text().splitlines()]
        self.assertEqual([r['code'] for r in raw],['S001','S002'])

if __name__=='__main__':unittest.main()
