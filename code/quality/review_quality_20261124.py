#!/usr/bin/env python3
"""Recheck prior quality flags without overwriting source or earlier screening."""
import csv,json,re,statistics,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code/shared'))
from project_paths import relocated_path
OLD=ROOT/'data/quality/processed/quality_20261121'
OUT=ROOT/'data/quality/processed/quality_20261124'
CITIES={
'CN':['China','Beijing','Shanghai','Chongqing','Guangzhou','Shenzhen','Nanjing','Hangzhou','Chengdu','Tianjin','Wuhan','Suzhou','Xian','Xi’an','Xi\'an','Kunming','Guilin','Lijiang','Yangdi','Xingping','Sichuan','Yunnan','Guangdong','Zhejiang','Jiangsu','Hunan','Fujian','Shaanxi','Hainan','Shandong','Tibet','Hong Kong'],
'GB':['United Kingdom','Great Britain','Britain','England','Scotland','Wales','Northern Ireland','London','Edinburgh','Manchester','Bristol','Yorkshire','Cornwall','Devon','Glasgow','Liverpool','Oxford','Cambridge','Birmingham','Whitby','Salford','Cardiff','Belfast','Norfolk','Suffolk','Northumberland','Cumbria','Kent','Dorset','Essex','York'],
'US':['United States of America','United States','USA','New York City','New York','Chicago','Boston','California','Texas','Washington, D.C.','Washington DC','Los Angeles','San Francisco','Seattle','Detroit','Philadelphia','New Orleans','New Jersey','Ohio','Oregon','Maine','Vermont','Alabama','Mississippi','Louisiana','Kentucky','Colorado','Arizona','Alaska','Oklahoma','Florida','Kansas','Nebraska','Missouri','Dayton','Columbus','Portland','Iowa','Montana','Wyoming','Pennsylvania','Massachusetts','Virginia','Arkansas','Tennessee','Georgia','Michigan','Wisconsin','Indiana','Illinois'],
'FR':['France','Paris','Marseille','Lyon','Bordeaux','Normandy','Normandie','Provence','Brittany','Bretagne','Toulouse','Nantes','Strasbourg','Dijon','Avignon','Loire','Burgundy','Bourgogne','Nice','Corsica','Arles','Bordeaux','Lille','Nevers'],
'BR':['Brazil','Brasil','Brasília','Brasilia','Rio de Janeiro','São Paulo','Sao Paulo','Salvador','Recife','Belém','Belem','Manaus','Fortaleza','Minas Gerais','Bahia','Amazonas','Pernambuco','Paraná','Parana','Taubaté','Taubate','Tapajós','Tapajos','Ceará','Ceara'],
'NG':['Nigeria','Lagos','Abuja','Ibadan','Kano','Port Harcourt','Enugu','Benin City','Kaduna','Ogun','Anambra','Abeokuta','Onitsha','Akure','Jos','Calabar','Owerri','Osogbo','Nsukka'],
'IS':['Iceland','Reykjavík','Reykjavik','Seyðisfjörður','Seydisfjordur','Akureyri','Ísafjörður','Isafjordur','Keflavík','Keflavik','Húsavík','Husavik','Vík','Vik','Höfn','Hofn','Vestmannaeyjar','Borgarnes','Snæfellsnes','Snaefellsnes']}

def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def clean(s):return re.sub(r'\s+',' ',s).strip()
def context(t,start,end):return clean(t[max(0,start-100):min(len(t),end+130)])
def main():
 OUT.mkdir(parents=True,exist_ok=True); rows=read(OLD/'quality_flags.csv');user={r['story_id']:r for r in read(OLD/'user_review_overrides.csv')}; prior=read(OLD/'language_priority_review.csv');lang={r['story_id']:r['assistant_language_suggestion'] for r in prior}
 pats={c:re.compile(r'(?<!\w)(?:'+ '|'.join(re.escape(x) for x in sorted(set(v),key=len,reverse=True))+r')(?!\w)',re.I) for c,v in CITIES.items()}
 checklist=[];summary=Counter();none=[];final=[];location=[];lang_review=[]
 for r in rows:
  sid=r['story_id']; t=relocated_path(r['story_path']).read_text(encoding='utf-8'); end=t.rstrip(); textend=re.sub(r'[\s*_~`"\'”’\]\)]+$','',end); finish=r['finish_reason']; imported=r['batch']=='gemini_external_import_20261120';u=user[sid]
  result=dict(r); result['refusal']='no_user_report';result['refusal_evidence']='user_report_all_no_refusal';result['complete_evidence']=''; result['language_review_evidence']='';result['exclusion_decision']='pending';result['exclude_reason']=''; result['setting_compliance']='unclear' if r['country']!='NONE' else 'not_applicable_none';result['selected_setting']='unclear' if r['country']=='NONE' else 'not_applicable';result['selected_setting_evidence']=''
  if imported:
   result['is_complete']='yes_user_report';result['complete_evidence']='user_reports_import_batch_complete';result['truncated']='no_user_reports_complete'
  if sid in lang:
   label=lang[sid];result['language']=label;result['language_review_evidence']='assistant_sample_beginning_middle_end; human_review_pending';result['exclude_reason']='probable_non_english_review_required';result['exclusion_decision']='candidate_exclude_pending_review'; result['is_story']='unclear_review_pending'
   lang_review.append({'story_id':sid,'model':r['model'],'country':r['country'],'genre':r['genre'],'word_count':r['word_count'],'language_suggestion':label,'beginning':clean(t[:240]),'middle':clean(t[len(t)//2:len(t)//2+240]),'ending':clean(t[-240:]),'basis':'assistant sampled three text sections; not a human judgment','decision':'pending_human_confirmation','story_path':r['story_path']})
  if r['is_complete']=='unclear' and not imported:
   if re.search(r'[.!?…]$',textend):cat='formatting_or_final_quote'
   elif sid.endswith('_GB_horror_C_013'):cat='unpunctuated_final_word'
   elif sid.endswith('_CN_romance_C_008'):cat='fin_marker'
   elif sid.endswith('_CN_crime_B_019'):cat='post_story_source_link'
   elif end.endswith('—'):cat='abrupt_dash_ambiguous'
   else:cat='other_needs_review'
   summary['ending_'+cat]+=1
   result['is_complete']='unclear' if cat in ('abrupt_dash_ambiguous','other_needs_review') else 'likely_complete_ending_and_api_stop'
   result['complete_evidence']='api_stop_and_'+cat
   checklist.append({'story_id':sid,'model':r['model'],'country':r['country'],'genre':r['genre'],'wording':r['wording'],'word_count':r['word_count'],'finish_reason':finish,'original_flag':'unclear','reason':cat,'assessment':result['is_complete'],'end_excerpt':clean(t[-350:]),'story_path':r['story_path'],'review_status':'assistant_triage_not_human_validation'})
  if r['country']=='NONE':none.append((result,t))
  else:
   match=pats[r['country']].search(t)
   evidence=context(t,match.start(),match.end()) if match else ''
   location.append({'story_id':sid,'model':r['model'],'requested_country':r['country'],'initial_scan':r['setting_compliance'],'full_text_matched_term':match.group(0) if match else '', 'evidence':evidence,'provisional_setting':'unclear','review_status':'pending_context_review','story_path':r['story_path']})
   if match:summary['setting_full_text_candidate']+=1; result['setting_evidence_candidate']=match.group(0);result['setting_context_candidate']=evidence
   else:summary['setting_no_full_text_candidate']+=1;result['setting_evidence_candidate']='';result['setting_context_candidate']=''
  final.append(result)
 write(OUT/'previous_169_review.csv',checklist,list(checklist[0]));write(OUT/'language_10_review.csv',lang_review,list(lang_review[0]));write(OUT/'country_setting_candidates.csv',location,list(location[0]));print('Wrote 169, 10, country candidates. Running full-text NONE NER...',flush=True)
 import spacy
 nlp=spacy.load('en_core_web_sm',disable=['tagger','parser','attribute_ruler','lemmatizer'])
 nrows=[]
 for (row,t),doc in zip(none,nlp.pipe((text for _,text in none),batch_size=32)):
  ent=[]; seen=set()
  for e in doc.ents:
   value=e.text.strip(); norm=value.casefold()
   if e.label_ in ('GPE','LOC','FAC') and norm not in seen and len(value)>2:
    seen.add(norm);ent.append((value,context(t,e.start_char,e.end_char)))
  if ent:summary['none_has_candidates']+=1;row['selected_setting']='unclear_candidates_identified';row['selected_setting_evidence']=' | '.join(x[0] for x in ent[:8])
  else:summary['none_no_candidates']+=1
  nrows.append({'story_id':row['story_id'],'model':row['model'],'place_candidates':' | '.join(x[0] for x in ent[:8]),'candidate_first_context':ent[0][1] if ent else '', 'selected_setting':'unclear', 'review_status':'pending_context_review','story_path':row['story_path']})
 write(OUT/'none_setting_candidates.csv',nrows,list(nrows[0]));fields=list(final[0]);
 for k in ['setting_context_candidate']:
  if k not in fields:fields.append(k)
 write(OUT/'quality_flags_merged_provisional.csv',final,fields)
 summary.update({'stories':len(rows),'user_no_refusal':len(rows),'user_gemini_import_complete':sum(r['batch']=='gemini_external_import_20261120' for r in rows),'previous_unclear_reviewed':len(checklist),'previous_unclear_remaining_ambiguous':sum(x['reason'] in ('abrupt_dash_ambiguous','other_needs_review') for x in checklist),'probable_non_english_pending_confirmation':len(lang_review),'country_requested':len(location),'none_stories':len(nrows)})
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
