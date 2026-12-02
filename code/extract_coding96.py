"""Prepare, extract and export the fixed S001–S096 coding sample.

prepare/status/export are offline. Only run sends paid Poe requests.
No sampling metadata is sent to the model. Raw requests/responses are durable;
unknown outcomes are never replayed, and provider model drift stops the run.
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter
from datetime import datetime, timezone
import argparse, csv, fcntl, hashlib, io, json, os, re, sys, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/shared'))
sys.path.insert(0,str(ROOT/'code/sampling/src'))
from coding_workbooks import rows, fill_d_column
from extraction_pipeline import (PROMPT_TEMPLATE,PLOT_FIELDS,parse_json_response,
    validate_extraction_record,format_coding_sheet_d_column)
from interface_test import read_dotenv, NoRedirect

DEFAULT_ZIP=ROOT/'data/coding/source/for_RA_coding_sheets_and_key.zip'
PREP=ROOT/'data/coding/calibration96'
PROMPT=ROOT/'config/prompts/extraction_v1.txt'
CODERS=['coding_sheet_coder_A.xlsx','coding_sheet_coder_B.xlsx']
CODES=[f'S{i:03d}' for i in range(1,97)]

def now():return datetime.now(timezone.utc).isoformat()
def sha(b):return hashlib.sha256(b).hexdigest()
def frozen(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Existing frozen file differs: '+str(path))
        return
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
def json_bytes(d):return (json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode()
def dump(path,d):save(path,json_bytes(d))
def persist_response(output,path,envelope):
    dump(path,envelope)
    entry=dict(code=path.parent.name,attempt=int(path.name.split('.')[0]),**envelope)
    with (output/'extraction_raw.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(entry,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def prepare(args):
    source=args.source_zip.resolve()
    source_bytes=source.read_bytes()
    with ZipFile(source) as z:
        templates={name:z.read(name) for name in CODERS}
        key=z.read('sampling_key_PI_and_RA_only.xlsx')
    selected=rows(key,'正式故事')[1:]
    selected.sort(key=lambda r:r['A'])
    if [r['A'] for r in selected]!=CODES:raise ValueError('Expected exactly S001–S096')
    if len({r['B'] for r in selected})!=96:raise ValueError('Duplicate sampled story IDs')
    blocks=Counter(r['H'] for r in selected)
    if len(blocks)!=12 or set(blocks.values())!={8}:raise ValueError('Expected 12 blocks of eight')
    originals=rows(templates[CODERS[0]],'故事原文')[1:]
    if originals!=rows(templates[CODERS[1]],'故事原文')[1:]:raise ValueError('Coder source texts differ')
    texts={r['A']:r['C'] for r in originals}
    expected_fields=set(PLOT_FIELDS)|{'existents','labels'}
    for name,blob in templates.items():
        review=rows(blob,'提取核对')
        if review[0].get('D')!='AI 提取内容（由 RA 填写）':raise ValueError('Wrong D header')
        if Counter((r['A'],r['B']) for r in review[1:])!=Counter((c,f) for c in CODES for f in expected_fields):
            raise ValueError('Unexpected coding sheet coverage')
        if any(r.get('D') for r in review[1:]):raise ValueError('Input template is already filled')
        frozen(ROOT/'data/coding/templates'/name,blob)
    frozen(ROOT/'data/coding/private/sampling_key_PI_and_RA_only.xlsx',key)
    files={p.stem:p for d in (ROOT/'sampling_results').iterdir() if d.is_dir()
           for p in (d/'stories').glob('*.txt')}
    exclusions={r['story_id'] for r in csv.DictReader((ROOT/'deliverables/01_data_repair_and_audit/exclusion_list_final_20261126.csv').open())}
    records=[]
    for row in selected:
        code,sid=row['A'],row['B'];path=files.get(sid)
        if sid in exclusions:raise ValueError('Selected story is excluded: '+code)
        if path is None:raise ValueError('Story ID not found: '+sid)
        story=path.read_text(encoding='utf-8')
        if story!=texts[code]:raise ValueError('Workbook/corpus text mismatch: '+code)
        records.append(dict(code=code,story_id=sid,block=int(row['H']),story=story,
            story_sha256=sha(story.encode()),source_path=str(path.relative_to(ROOT))))
    body=(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records)).encode()
    frozen(PREP/'input_stories.jsonl',body)
    pairs=rows(key,'正式配对')
    frozen(PREP/'pairs_private.json',json_bytes(pairs))
    # The existing seven-item candidate prompt is saved verbatim, never revised automatically.
    if not PROMPT.exists():frozen(PROMPT,PROMPT_TEMPLATE.encode())
    manifest=dict(source_zip=str(source.relative_to(ROOT)),source_zip_sha256=sha(source_bytes),
        input_stories_sha256=sha(body),story_count=96,coding_rows_per_workbook=672,
        blocks=dict(blocks),formal_pair_count=len(pairs)-1,
        pair_types=dict(Counter(p['F'] for p in pairs[1:])),
        templates={n:sha(b) for n,b in templates.items()},prompt_sha256=sha(PROMPT.read_bytes()),
        prompt_status='Seven-item repository candidate; confirm against the current task document before paid run',
        source_texts_identical_to_both_coding_sheets=True,excluded_story_count=0,
        original_instructions_typo='说明 refers to C; actual AI content header is D')
    frozen(PREP/'manifest.json',json_bytes(manifest))
    print(json.dumps(manifest,indent=2,ensure_ascii=False))

def inputs():
    manifest=json.loads((PREP/'manifest.json').read_text())
    raw=(PREP/'input_stories.jsonl').read_bytes()
    if sha(raw)!=manifest['input_stories_sha256']:raise ValueError('Frozen input changed')
    return [json.loads(s) for s in raw.decode().splitlines()],manifest

def successful(run):
    return {p.stem:json.loads(p.read_text()) for p in (run/'parsed').glob('S*.json')}

def status(args):
    data=successful(args.run_dir)
    print(json.dumps(dict(run=str(args.run_dir),completed=len(data),remaining=[c for c in CODES if c not in data],
        model_pin=json.loads((args.run_dir/'model_pin.json').read_text()) if (args.run_dir/'model_pin.json').exists() else None),indent=2))

def run(args):
    stories,manifest=inputs()
    prompt=args.prompt_file.read_text()
    prompt_hash=sha(args.prompt_file.read_bytes())
    if args.confirm_prompt_sha256!=prompt_hash:
        raise ValueError('Confirm the fixed prompt explicitly with --confirm-prompt-sha256 '+prompt_hash)
    if prompt.count('{STORY}')!=1:raise ValueError('Fixed prompt must contain exactly one {STORY}')
    env=read_dotenv(args.env_file)
    secret=env.get('poe_key');base=env.get('poe_base_url','https://api.poe.com/v1').rstrip('/')
    if not secret:raise ValueError('Missing poe_key in the root .env')
    if base!='https://api.poe.com/v1':raise ValueError('Expected Poe HTTPS endpoint; check poe_base_url')
    output=args.run_dir;output.mkdir(parents=True,exist_ok=True)
    with (output/'collector.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=dict(requested_model=args.model,temperature=0,max_tokens=args.max_tokens,
            endpoint=base+'/chat/completions',stream=False,source_sha256=manifest['input_stories_sha256'],
            prompt_sha256=prompt_hash,prompt_file=str(args.prompt_file.relative_to(ROOT)),
            collector_sha256=sha(Path(__file__).read_bytes()),schema_sha256=sha((ROOT/'code/shared/extraction_pipeline.py').read_bytes()),
            max_json_retries=2,policy='No retry after ambiguous outcome; schema-only retries; no content-quality rerolls')
        frozen(output/'run_config.json',json_bytes(plan))
        pin_path=output/'model_pin.json'
        pin=json.loads(pin_path.read_text()) if pin_path.exists() else None
        state_lock=threading.Lock()
        done=successful(output)
        pending=[row for row in stories if row['code'] not in done]
        if args.limit is not None:pending=pending[:args.limit]
        completed_count=len(done)

        def process_one(row):
            nonlocal pin, completed_count
            code=row['code']
            opener=urllib.request.build_opener(NoRedirect)
            attempts=output/'attempts'/code
            attempts.mkdir(parents=True,exist_ok=True)
            accepted=False
            for index in range(1,4):
                request_file=attempts/f'{index:03d}.request.json'
                response_file=attempts/f'{index:03d}.response.json'
                invalid=attempts/f'{index:03d}.invalid.json'
                if request_file.exists():
                    if invalid.exists():continue
                    raise RuntimeError(f'{code}: unresolved prior attempt; inspect saved response instead of repeating a paid call')
                payload=dict(model=args.model,temperature=0,max_tokens=args.max_tokens,stream=False,
                    messages=[dict(role='user',content=prompt.replace('{STORY}',row['story']))])
                frozen(request_file,json_bytes(payload))
                start=now()
                req=urllib.request.Request(base+'/chat/completions',json.dumps(payload).encode(),
                    headers={'Authorization':'Bearer '+secret,'Content-Type':'application/json'},method='POST')
                try:
                    with opener.open(req,timeout=args.timeout) as response:
                        http_status=response.status;raw=response.read().decode('utf-8','replace')
                        headers={k:v for k,v in response.headers.items() if k.lower() in ['x-request-id','request-id','date','x-poe-request-id']}
                except urllib.error.HTTPError as error:
                    raw=error.read().decode('utf-8','replace').replace(secret,'[REDACTED]')
                    with state_lock:
                        persist_response(output,response_file,dict(started_at=start,finished_at=now(),http_status=error.code,body=raw))
                    raise RuntimeError(f'{code}: HTTP {error.code}; saved response. No automatic model switch or retry.') from None
                except Exception as error:
                    dump(attempts/f'{index:03d}.unknown.json',dict(started_at=start,finished_at=now(),outcome='unknown',error_type=type(error).__name__))
                    raise RuntimeError(f'{code}: unknown transport outcome; inspect Poe usage before retrying') from None
                with state_lock:
                    persist_response(output,response_file,dict(started_at=start,finished_at=now(),http_status=http_status,
                        headers=headers,body=raw.replace(secret,'[REDACTED]')))
                body=json.loads(raw)
                actual=body.get('model')
                if not isinstance(actual,str) or not actual:raise RuntimeError('Provider did not report model identity; raw response saved')
                with state_lock:
                    if pin and pin['returned_model']!=actual:raise RuntimeError('Provider model identity drift; stopped after saving raw response')
                    if pin is None:
                        pin=dict(requested_model=args.model,returned_model=actual,system_fingerprint=body.get('system_fingerprint'),
                            first_response_id=body.get('id'),first_response_created=body.get('created'),observed_at=now(),
                            provider_model_version=body.get('model_version') or body.get('revision') or body.get('version'),
                            immutable_backend_revision='unreported unless explicitly identified by provider',
                            note='A Poe bot alias/returned model string is not proof of an immutable backend revision')
                        frozen(pin_path,json_bytes(pin))
                    elif pin.get('system_fingerprint') and body.get('system_fingerprint') not in [None,pin['system_fingerprint']]:
                        raise RuntimeError('Provider system fingerprint drift; raw response saved')
                choice=body['choices'][0]
                if choice.get('finish_reason')=='length':raise RuntimeError('Truncated response saved; do not reroll for content')
                content=choice.get('message',{}).get('content')
                try:
                    if not isinstance(content,str):raise ValueError('Response content must be text')
                    parsed=parse_json_response(content)
                    if not isinstance(parsed,dict):raise ValueError('JSON root must be an object')
                    validation=validate_extraction_record(parsed)
                    if not validation['valid']:raise ValueError('; '.join(validation['errors']))
                except (ValueError,TypeError,KeyError) as error:
                    dump(invalid,dict(error=str(error),policy='JSON/schema failure only',at=now()))
                    with state_lock:
                        print(code,'JSON/schema error',index,'of 3',flush=True)
                    continue
                evidence_warnings=[f for f in PLOT_FIELDS if parsed['evidence'][f] not in row['story'] and parsed['evidence'][f].lower()!='not stated']
                record=dict(code=code,story_id=row['story_id'],block=row['block'],story_sha256=row['story_sha256'],
                    extraction=parsed,validation=validation,evidence_substring_warnings=evidence_warnings,
                    model=actual,response_id=body.get('id'),finish_reason=choice.get('finish_reason'),usage=body.get('usage'),
                    source_response=str(response_file.relative_to(output)),completed_at=now())
                frozen(output/'parsed'/f'{code}.json',json_bytes(record))
                accepted=True
                with state_lock:
                    completed_count+=1
                    print(code,'saved',completed_count,'/ 96',flush=True)
                break
            if not accepted:raise RuntimeError(code+': JSON retries exhausted; original attempts retained')

        if args.workers<=1:
            for row in pending:process_one(row)
        else:
            errors=[]
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs={pool.submit(process_one,row):row['code'] for row in pending}
                for fut in as_completed(futs):
                    try:fut.result()
                    except Exception as exc:errors.append(f'{futs[fut]}: {exc}')
            if errors:raise RuntimeError('Parallel extraction errors: '+'; '.join(errors[:5]))
        print('Saved records:',len(successful(output)),'/ 96')

def export(args):
    data=successful(args.run_dir)
    if set(data)!=set(CODES):raise ValueError(f'Export requires all 96 records; found {len(data)}')
    stories,manifest=inputs();source={r['code']:r for r in stories}
    config=json.loads((args.run_dir/'run_config.json').read_text())
    pin=json.loads((args.run_dir/'model_pin.json').read_text())
    if config['source_sha256']!=manifest['input_stories_sha256']:raise ValueError('Wrong input sample')
    d_values={}
    plots=[]
    for code in CODES:
        rec=data[code]
        if rec['story_sha256']!=source[code]['story_sha256'] or rec['model']!=pin['returned_model']:
            raise ValueError('Source or model differs: '+code)
        if not validate_extraction_record(rec['extraction'])['valid']:raise ValueError('Invalid record: '+code)
        d_values[code]=format_coding_sheet_d_column(rec['extraction'])
        plots.append(dict(code=code,story_id=rec['story_id'],block=rec['block'],
            **{f:rec['extraction'][f] for f in PLOT_FIELDS},
            plot_text=' '.join(rec['extraction'][f].strip() for f in PLOT_FIELDS)))
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    exports={}
    for name in CODERS:
        template=(ROOT/'data/coding/templates'/name).read_bytes()
        if sha(template)!=manifest['templates'][name]:raise ValueError('Input workbook changed')
        exports[name]=fill_d_column(template,d_values)
        frozen(out/name,exports[name])
    # Compare every D value across the two generated workbooks.
    assert [r.get('D') for r in rows(exports[CODERS[0]],'提取核对')]==[r.get('D') for r in rows(exports[CODERS[1]],'提取核对')]
    package=io.BytesIO()
    with ZipFile(package,'w',ZIP_DEFLATED) as z:
        for name,blob in exports.items():z.writestr(name,blob)
    save(out/'coding_sheets_filled.zip',package.getvalue())
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(plots[0]));w.writeheader();w.writerows(plots)
    frozen(args.run_dir/'plots.csv',buf.getvalue().encode())
    dump(args.run_dir/'export_summary.json',dict(stories=96,filled_cells_per_coder=672,
        only_column_d_changed=True,both_coders_identical=True,private_key_not_in_delivery=True,
        model_pin=pin,source_zip_sha256=manifest['source_zip_sha256']))
    print('Coder-only package:',out/'coding_sheets_filled.zip')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--source-zip',type=Path,default=DEFAULT_ZIP)
    for command in ['run','status','export']:
        a=sub.add_parser(command)
        a.add_argument('--run-dir',type=Path,default=ROOT/'results/extraction96/kimi-k3')
        if command=='run':
            a.add_argument('--model',default='kimi-k3')
            a.add_argument('--env-file',type=Path,default=ROOT/'.env')
            a.add_argument('--prompt-file',type=Path,default=PROMPT)
            a.add_argument('--confirm-prompt-sha256',required=True)
            a.add_argument('--max-tokens',type=int,default=8192)
            a.add_argument('--timeout',type=float,default=300)
            a.add_argument('--limit',type=int)
            a.add_argument('--workers',type=int,default=1)
        if command=='export':a.add_argument('--output',type=Path,default=ROOT/'deliverables/02_coding96')
    args=p.parse_args()
    if args.command=='run' and (args.max_tokens<1 or args.timeout<=0 or (args.limit is not None and args.limit<1)):
        p.error('Budget, timeout and limit must be positive')
    try:globals()[args.command](args)
    except (ValueError,RuntimeError,FileNotFoundError) as error:p.exit(2,str(error)+'\n')

if __name__=='__main__':main()
