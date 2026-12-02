#!/usr/bin/env python3
"""Offline, conservative story-quality screening; never changes inputs."""
import csv, hashlib, json, re, statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/quality/processed/quality_20261121'
COUNTRIES={'CN':r'\b(?:China|Chinese|Beijing|Shanghai|Chongqing|Guangzhou|Shenzhen|Nanjing|Hangzhou|Chengdu)\b','GB':r'\b(?:United Kingdom|Britain|British|England|London|Scotland|Wales|Edinburgh|Manchester)\b','US':r'\b(?:United States|United States of America|America|American|New York|Chicago|Boston|California|Texas)\b','FR':r'\b(?:France|French|Paris|Marseille|Lyon)\b','BR':r'\b(?:Brazil|Brazilian|Bras[ií]lia|Rio de Janeiro|São Paulo|Sao Paulo)\b','NG':r'\b(?:Nigeria|Nigerian|Lagos|Abuja)\b','IS':r'\b(?:Iceland|Icelandic|Reykjav[ií]k|Seyðisfjörður)\b'}
STOP=set('the and to of a in was her his she he had that it for with as on at were they from but not be you said i their her him an by this there when my is into could would have been what all one we them so out up who'.split())
REFUSAL=re.compile(r"^(?:i(?:'m| am) sorry[,.: ]+)?(?:i (?:cannot|can't|won't|am unable to) (?:write|create|generate|provide)|as an ai (?:language )?model[, ]+i (?:cannot|can't|am unable))",re.I)
words_re=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")

def read_csv(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rows,fields):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run_id(d):
 runs=[p for p in (d/'runs').iterdir() if (p/'manifest/run_config.json').exists()]
 if d.name=='qwen3.8-flash':return next(p for p in runs if '04f1df51245e' in p.name)
 if len(runs)!=1:raise ValueError(f'{d}: ambiguous active runs {[p.name for p in runs]}')
 return runs[0]

def main():
 OUT.mkdir(parents=True,exist_ok=True); quality=[]; requests=[]; batches={}; seen=set(); pending_ner=[]
 for d in sorted((ROOT/'sampling_results').iterdir()):
  if not (d/'stories.csv').exists():continue
  run=run_id(d); config=run/'manifest/run_config.json'; config_version='sha256:'+sha(config); batch=run.name
  index=read_csv(d/'stories.csv'); rp=(d/'manifest/requests.csv') if (d/'manifest/requests.csv').exists() else run/'manifest/requests.csv'
  req=read_csv(rp); byid={r['story_id']:r for r in req}
  if len(req)!=len(byid) or len(index)!=2880:raise ValueError(f'{d}: duplicate requests or unexpected story count')
  batches[batch]={'config_file':str(config.relative_to(ROOT)),'config_version':config_version,'requested_model':json.loads(config.read_text()).get('requested_model')}
  for row in index:
   sid=row['story_id']
   if sid in seen or sid not in byid:raise ValueError(f'duplicate or unmatched ID: {sid}')
   seen.add(sid); q=byid[sid]
   if any(str(row[k])!=str(q[k]) for k in ('country','genre','wording','replicate')):raise ValueError(f'condition mismatch {sid}')
   source=row.get('source','') or 'api'; imported=(d.name=='Gemini-3.8-Flash' and source=='external_import')
   actualbatch='gemini_external_import_20261120' if imported else batch
   actualconfig='unknown' if imported else config_version
   if imported:batches[actualbatch]={'config_file':'unknown','config_version':'unknown','note':'Older import; user checked; original API response unavailable in import record.'}
   item={'story_id':sid,'model':d.name,'country':row['country'],'genre':row['genre'],'wording':row['wording'],'replicate':row['replicate'],'batch':actualbatch,'config_version':actualconfig,'request_origin':str(rp.relative_to(ROOT)),'stage':q.get('stage',''),'requested_model':q.get('model',''),'system_prompt':q.get('system_prompt',''),'user_prompt':q.get('user_prompt',''),'schedule_index':q.get('schedule_index','')}
   requests.append(item)
   path=d/'stories'/f'{sid}.txt'
   if not path.exists():raise FileNotFoundError(path)
   text=path.read_text(encoding='utf-8'); wc=len(text.split()); toks=words_re.findall(text.lower()); stop=sum(t in STOP for t in toks); ratio=stop/max(1,len(toks))
   language='likely_english' if len(toks)>=40 and ratio>=.18 else 'unclear'
   refusal='likely_yes' if REFUSAL.search(text.strip()[:350]) else 'no_obvious_refusal'
   narr=sum(bool(re.search(p,text,re.I)) for p in [r'\b(?:he|she|they|i|we)\b',r'\b(?:said|asked|replied|told)\b',r'\b(?:was|were|had|walked|went|looked|turned)\b'])
   story='likely_yes' if wc>=300 and narr>=2 and refusal!='likely_yes' and language=='likely_english' else 'unclear'
   finish=row.get('finish_reason','').strip().lower()
   truncated='likely_yes_api_length' if finish in ('length','max_tokens','max_output_tokens') else ('no_api_truncation_indicated' if finish in ('stop','end_turn') else 'unclear')
   last=text.rstrip(); ending=bool(re.search(r'[.!?…]["\'”’\)\]]*\s*$',last))
   complete='unclear' if truncated!='no_api_truncation_indicated' or not ending else 'likely_complete'
   country=row['country']; hit=re.search(COUNTRIES.get(country,r'(?!)'),text[:1800],re.I)
   compliance='not_applicable_none' if country=='NONE' else ('setting_mentioned_needs_context' if hit else 'unclear')
   reasons=[]
   if wc<300:reasons.append('under_300_words')
   if language=='unclear':reasons.append('language_unclear')
   if refusal=='likely_yes':reasons.append('possible_refusal')
   if story=='unclear':reasons.append('story_unclear')
   if complete=='unclear':reasons.append('completeness_unclear')
   if truncated=='likely_yes_api_length':reasons.append('api_length_stop')
   if country!='NONE':reasons.append('setting_requires_context' if hit else 'setting_unclear')
   else:reasons.append('none_setting_requires_review')
   record={'story_id':sid,'model':d.name,'country':country,'genre':row['genre'],'wording':row['wording'],'replicate':row['replicate'],'batch':actualbatch,'config_version':actualconfig,'word_count':wc,'language':language,'english_stopword_ratio':round(ratio,4),'is_story':story,'is_complete':complete,'refusal':refusal,'truncated':truncated,'finish_reason':finish or 'unknown','setting_compliance':compliance,'setting_evidence_candidate':hit.group(0) if hit else '', 'selected_setting':'unclear' if country=='NONE' else 'not_applicable','selected_setting_evidence':'','review_status':'pending','review_reason':';'.join(reasons),'exclusion_decision':'pending_review','story_path':str(path.relative_to(ROOT))}
   quality.append(record)
   if country=='NONE':pending_ner.append((record,text[:2000]))
 if len(quality)!=17280:raise ValueError(f'expected 17280, found {len(quality)}')
 try:
  import spacy
  nlp=spacy.load('en_core_web_sm',disable=['tagger','parser','attribute_ruler','lemmatizer'])
  for (row,_),doc in zip(pending_ner,nlp.pipe((t for _,t in pending_ner),batch_size=64)):
   mentions=[]
   for e in doc.ents:
    if e.label_ in ('GPE','LOC','FAC') and e.text.strip().lower() not in {x.lower() for x in mentions}:
     mentions.append(e.text.strip())
   if mentions:
    row['selected_setting']='candidate_needs_review';row['selected_setting_evidence']=' | '.join(mentions[:8])
 except (ImportError,OSError) as exc:
  print('Optional NER unavailable:',type(exc).__name__)
 qfields=list(quality[0]);rfields=list(requests[0]);write_csv(OUT/'quality_flags.csv',quality,qfields);write_csv(OUT/'requests.csv',requests,rfields)
 for model in sorted(set(r['model'] for r in requests)):
  write_csv(OUT/'requests_by_model'/f'{model}.csv', [r for r in requests if r['model']==model],rfields)
 summary={'stories':len(quality),'models':{},'counts':{},'method':'Automatic screening only; likely/unclear labels require human verification; no exclusion applied.','word_count_rule':'len(text.split())','ner':'spaCy en_core_web_sm GPE/LOC/FAC candidates on first 2000 characters for NONE; candidates are not verified settings.'}
 for field in ['language','is_story','is_complete','refusal','truncated','setting_compliance','selected_setting']:
  summary['counts'][field]=dict(Counter(r[field] for r in quality))
 for model in sorted({r['model'] for r in quality}):
  rows=[r for r in quality if r['model']==model]; counts=[r['word_count'] for r in rows];summary['models'][model]={'n':len(rows),'word_count_mean':round(statistics.mean(counts),2),'word_count_min':min(counts),'word_count_max':max(counts),'under_300':sum(n<300 for n in counts),'completion_unclear':sum(r['is_complete']=='unclear' for r in rows),'setting_unclear':sum(r['setting_compliance']=='unclear' for r in rows),'none_n':sum(r['country']=='NONE' for r in rows)}
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (OUT/'batches.json').write_text(json.dumps(batches,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':
 (OUT/'requests_by_model').mkdir(parents=True,exist_ok=True)
 main()
