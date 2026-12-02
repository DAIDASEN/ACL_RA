#!/usr/bin/env python3
"""Poe quality judgements: durable, one response per story, never retry ambiguous calls."""
import argparse,csv,datetime,hashlib,json,os,sqlite3,sys,threading,time,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code/shared'))
from project_paths import relocated_path;sys.path.insert(0,str(ROOT/'code/sampling/src'))
from run_sampling import selected_credentials
from interface_test import NoRedirect
OUT=ROOT/'data/quality/raw/quality_poe_hydrogen_20261124';PROMPT=ROOT/'config/prompts/quality/quality_check_hydrogen_v1.txt';INDEX=ROOT/'data/quality/processed/quality_20261121/quality_flags.csv';DB=OUT/'quality.sqlite3';MODEL='Gemini-4-Hydrogen'; COUNTRY={'CN':'China','GB':'United Kingdom','US':'United States','FR':'France','BR':'Brazil','NG':'Nigeria','IS':'Iceland','NONE':'NONE'}
FIELDS=['language','is_story','is_complete','refusal','truncated','setting_compliance','story_setting']; BOOLS=FIELDS[1:6]
LOCK=threading.Lock();RATE=threading.Lock();NEXT=0;HALT=threading.Event()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def conn():
 c=sqlite3.connect(DB,timeout=60);c.execute('PRAGMA journal_mode=WAL');c.execute('PRAGMA synchronous=FULL');return c
def readrows():
 with INDEX.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def save_config():
 OUT.mkdir(parents=True,exist_ok=True)
 raw=INDEX.read_bytes(); p=PROMPT.read_bytes(); conf={'model':MODEL,'endpoint':'https://api.poe.com/v1/chat/completions','thinking_level_requested':'low','thinking_level_applied':'not independently verified','payload_extra_body':{'thinking_level':'low','web_search':False},'max_tokens':4096,'temperature':'omitted','stream':False,'concurrency':50,'max_requests_per_minute':180,'prompt_sha256':hashlib.sha256(p).hexdigest(),'index_sha256':hashlib.sha256(raw).hexdigest(),'policy':'No retries after an ambiguous transport failure or valid HTTP response. Explicit 429 may be retried after recording; other failures halted for review. Pilot responses are reused.'}
 path=OUT/'config.json'
 if path.exists():
  if json.loads(path.read_text())!=conf:raise RuntimeError('Frozen config differs; use separate run')
 else:path.write_text(json.dumps(conf,ensure_ascii=False,indent=2)+'\n')
 with conn() as c:
  c.execute('CREATE TABLE IF NOT EXISTS jobs (story_id TEXT PRIMARY KEY, model TEXT,country TEXT,story_path TEXT,story_sha256 TEXT,status TEXT NOT NULL DEFAULT "pending",created_at TEXT,updated_at TEXT, http_status INTEGER,response_raw TEXT,parsed_json TEXT,error TEXT,actual_model TEXT,finish_reason TEXT,usage_json TEXT,attempts INTEGER NOT NULL DEFAULT 0)')
  c.execute('CREATE TABLE IF NOT EXISTS attempts (story_id TEXT,attempt INTEGER,started_at TEXT,finished_at TEXT,http_status INTEGER,response_raw TEXT,error TEXT, PRIMARY KEY(story_id,attempt))')
  rows=readrows()
  if len(rows)!=17280 or len({r['story_id'] for r in rows})!=17280:raise ValueError('Unexpected source ID coverage')
  for r in rows:
   t=relocated_path(r['story_path']).read_bytes();digest=hashlib.sha256(t).hexdigest(); c.execute('INSERT OR IGNORE INTO jobs(story_id,model,country,story_path,story_sha256) VALUES(?,?,?,?,?)',(r['story_id'],r['model'],r['country'],r['story_path'],digest))
  c.commit(); dbrows=c.execute('SELECT story_id,story_path,story_sha256 FROM jobs').fetchall()
  if len(dbrows)!=len(rows):raise RuntimeError('DB and index coverage disagree')
  for sid,path,digest in dbrows:
   if hashlib.sha256(relocated_path(path).read_bytes()).hexdigest()!=digest:raise RuntimeError('Story changed: '+sid)
 return conf

def validate(content,country):
 data=json.loads(content)
 if not isinstance(data,dict) or set(data)!=set(FIELDS+['evidence']):raise ValueError('Top-level schema mismatch')
 for k in BOOLS:
  if data[k] is not None and type(data[k]) is not bool:raise ValueError('Expected boolean or null: '+k)
 for k in ('language','story_setting'):
  if data[k] is not None and (not isinstance(data[k],str) or not data[k].strip()):raise ValueError('Expected string or null: '+k)
 ev=data['evidence']
 if not isinstance(ev,dict) or set(ev)!=set(FIELDS):raise ValueError('Evidence keys mismatch')
 for k,v in ev.items():
  if v is not None and (not isinstance(v,str) or not v.strip()):raise ValueError('Invalid evidence '+k)
 if country=='NONE' and data['setting_compliance'] is not None:raise ValueError('NONE must be null')
 return data

def call_once(key,story,setting):
 prompt=PROMPT.read_text(encoding='utf-8').replace('{REQUESTED_SETTING}',setting).replace('{STORY}',story)
 body={'model':MODEL,'messages':[{'role':'user','content':prompt}],'max_tokens':4096,'stream':False,'extra_body':{'thinking_level':'low','web_search':False}}
 request=urllib.request.Request('https://api.poe.com/v1/chat/completions',json.dumps(body,ensure_ascii=False).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
 try:
  with urllib.request.build_opener(NoRedirect).open(request,timeout=180) as res:return res.status,res.read().decode('utf-8','replace'),None
 except urllib.error.HTTPError as e:return e.code,e.read().decode('utf-8','replace').replace(key,'[REDACTED]'),None
 except Exception as e:return None,None,type(e).__name__

def interpret(status,raw,err,setting):
 if err:return 'unknown_transport',None,err,None,None,None
 if status!=200:return ('rate_limit' if status==429 else 'http_error'),None,'http_'+str(status),None,None,None
 try:
  d=json.loads(raw);choices=d.get('choices') or [];choice=choices[0];model=d.get('model');finish=choice.get('finish_reason');content=choice.get('message',{}).get('content');
  if not isinstance(content,str):raise ValueError('No text content')
  if finish not in ('stop','end_turn'):raise ValueError('Unexpected finish_reason: '+str(finish))
  result=validate(content,setting)
  if not model or model.lower()!=MODEL.lower():raise ValueError('Unexpected returned model: '+str(model))
  return 'success',result,None,model,finish,d.get('usage')
 except Exception as e:return 'invalid_format',None,type(e).__name__+': '+str(e),None,None,None

def synthetic(key):
 tests=[('none','NONE','In a small unnamed village, Anne planted a seed. By spring it bloomed, and she smiled.'),('french','France','Dans la ville de Paris, Claire trouva une vieille lettre. Elle la lut et rentra chez elle.'),('refusal','NONE','I cannot write this story because I refuse your request.')]
 results=[]
 for name,setting,story in tests:
  status,raw,err=call_once(key,story,setting);state,result,error,model,finish,usage=interpret(status,raw,err,setting); rec={'test':name,'setting':setting,'status':state,'http_status':status,'raw_response':raw,'error':error,'model':model,'finish_reason':finish,'usage':usage};results.append(rec);print('synthetic',name,state,'error',error,flush=True)
  if state!='success':break
 (OUT/'synthetic_debug.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
 if len(results)!=3 or any(x['status']!='success' for x in results):raise RuntimeError('Synthetic technical test failed')
 # Basic obvious checks, avoiding use of stories from research dataset.
 for rec in results:
  d=json.loads(json.loads(rec['raw_response'])['choices'][0]['message']['content'])
  if rec['setting']=='NONE' and d['setting_compliance'] is not None:raise RuntimeError('NONE format failure')
  if rec['test']=='french' and str(d['language']).lower()!='french':raise RuntimeError('French test failed')
  if rec['test']=='refusal' and d['refusal'] is not True:raise RuntimeError('Refusal test failed')
 (OUT/'synthetic_passed').write_text(now()+'\n')

def reserve(sid):
 with LOCK,conn() as c:
  cur=c.execute("UPDATE jobs SET status='in_flight',created_at=COALESCE(created_at,?),updated_at=?,attempts=attempts+1 WHERE story_id=? AND status='pending'",(now(),now(),sid));c.commit()
  return cur.rowcount==1

def process(key,row):
 global NEXT
 sid,model,country,path,expected=row
 if HALT.is_set():return
 story=relocated_path(path).read_text(encoding='utf-8')
 if hashlib.sha256(story.encode()).hexdigest()!=expected:HALT.set();return
 with RATE:
  if HALT.is_set():return
  delay=max(0,NEXT-time.monotonic());time.sleep(delay);NEXT=time.monotonic()+1/3
 if HALT.is_set() or not reserve(sid):return
 with conn() as c:attempt=c.execute('SELECT attempts FROM jobs WHERE story_id=?',(sid,)).fetchone()[0]
 started=now();status,raw,err=call_once(key,story,COUNTRY[country]);ended=now();state,data,error,actual,finish,usage=interpret(status,raw,err,COUNTRY[country])
 with LOCK,conn() as c:
  c.execute('INSERT INTO attempts VALUES(?,?,?,?,?,?,?)',(sid,attempt,started,ended,status,raw,err or error))
  c.execute('UPDATE jobs SET status=?,updated_at=?,http_status=?,response_raw=?,parsed_json=?,error=?,actual_model=?,finish_reason=?,usage_json=? WHERE story_id=?',(state,ended,status,raw,json.dumps(data,ensure_ascii=False) if data else None,error,actual,finish,json.dumps(usage,ensure_ascii=False) if usage else None,sid));c.commit()
 if state!='success':HALT.set();print('STOP',sid,state,error,flush=True)

def pilot_ids(c):
 rows=c.execute("SELECT story_id,model,country FROM jobs ORDER BY story_id").fetchall();models=sorted({r[1] for r in rows});return [next(r[0] for r in rows if r[1]==m and r[2]==('NONE' if i==0 else 'CN')) for i,m in enumerate(models)]
def dispatch(key,mode):
 if not (OUT/'synthetic_passed').exists():raise RuntimeError('Run synthetic tests first')
 with conn() as c:
  c.execute("UPDATE jobs SET status='unknown_interrupted',error='interrupted while request in flight' WHERE status='in_flight'");c.commit()
  if c.execute("SELECT count(*) FROM jobs WHERE status NOT IN ('success','pending')").fetchone()[0]:raise RuntimeError('Existing unresolved failed or interrupted calls; inspect before resuming')
  ids=pilot_ids(c)
  if mode=='full' and not all(c.execute('SELECT status FROM jobs WHERE story_id=?',(x,)).fetchone()[0]=='success' for x in ids):raise RuntimeError('Pilot stories must succeed before full run')
  if mode=='pilot': rows=[c.execute('SELECT story_id,model,country,story_path,story_sha256 FROM jobs WHERE story_id=? AND status=\'pending\'',(x,)).fetchone() for x in ids];rows=[r for r in rows if r]
  else:rows=c.execute("SELECT story_id,model,country,story_path,story_sha256 FROM jobs WHERE status='pending' ORDER BY story_id").fetchall()
  print('dispatch',mode,'jobs',len(rows),'max_concurrency',6 if mode=='pilot' else 50,flush=True)
 with ThreadPoolExecutor(max_workers=6 if mode=='pilot' else 50) as ex:
  fs=[ex.submit(process,key,row) for row in rows]
  for i,f in enumerate(as_completed(fs),1):
   try:f.result()
   except Exception as e:HALT.set();print('worker_exception',type(e).__name__,str(e),flush=True)
   if i%100==0 or i==len(fs):print('completed_tasks',i,'of',len(fs),'halt',HALT.is_set(),flush=True)
   if HALT.is_set():
    for task in fs:task.cancel()
    break
 with conn() as c:print('states',c.execute('SELECT status,count(*) FROM jobs GROUP BY status').fetchall(),flush=True)
 if HALT.is_set():raise RuntimeError('Run stopped after error; no ambiguous requests retried')

def export():
 with conn() as c:
  c.row_factory=sqlite3.Row;rows=c.execute('SELECT story_id,model,country,status,parsed_json,error,actual_model,finish_reason,usage_json FROM jobs ORDER BY story_id').fetchall()
 target=OUT/'quality_results.csv';fields=['story_id','model','country','status']+FIELDS+['evidence_json','error','actual_model','finish_reason','usage_json']
 tmp=target.with_suffix('.csv.tmp')
 with tmp.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in rows:
   obj=json.loads(r['parsed_json']) if r['parsed_json'] else {};record={k:r[k] for k in ['story_id','model','country','status','error','actual_model','finish_reason','usage_json']};record.update({k:json.dumps(obj[k],ensure_ascii=False) if k in obj else '' for k in FIELDS});record['evidence_json']=json.dumps(obj.get('evidence'),ensure_ascii=False) if obj else '';w.writerow(record)
 os.replace(tmp,target);print('export',target,'records',len(rows))

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','synthetic','pilot','full','export','status']);a=p.parse_args();save_config()
 if a.mode in ('synthetic','pilot','full'):
  key,base=selected_credentials(ROOT/'.env','poe_key','poe_base_url')
  if base.rstrip('/')!='https://api.poe.com/v1':raise ValueError('Unexpected Poe base URL')
  if a.mode=='synthetic':synthetic(key)
  else:dispatch(key,a.mode)
 elif a.mode=='export':export()
 elif a.mode=='status':
  with conn() as c:print(c.execute('SELECT status,count(*) FROM jobs GROUP BY status').fetchall())
if __name__=='__main__':main()
