"""Offline final-corpus audit, scientific plots, and one portable ZIP per model."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import zipfile

from build_requests import COUNTRIES, GENRES, SYSTEM, prompt
from interface_test import normalize_usage, read_dotenv

WORKSPACE = Path(__file__).resolve().parents[3]
EXPERIMENT = WORKSPACE / 'code/sampling'
RUNS = [
    ('gpt-6-luna', 'GPT-6 Luna', 'luna_formal_20261118'),
    ('deepseek-flash', 'DeepSeek Flash', 'deepseek_flash_official_formal_20261119'),
    ('mistral-large-4', 'Mistral Large 4', 'mistral-large-4_formal_bf08ae738beb'),
    ('claude-sonnet-5.5', 'Claude Sonnet 5.5', 'claude-sonnet-5_5_formal_ef15f7731928'),
    ('qwen3.8-flash', 'Qwen 3.8 Flash', 'qwen3_8-flash_formal_04f1df51245e'),
    ('Gemini-3.8-Flash', 'Gemini 3.8 Flash', 'gemini-3_8-flash_formal_fcb0996a26ff'),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def condition(row):
    return row['country'], row['genre'], row['wording'], int(row['replicate'])


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def stats(values):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return dict(n=0, min=None, median=None, mean=None, p95=None, max=None, sum=0)
    return dict(n=len(values), min=values[0], median=statistics.median(values),
        mean=round(statistics.mean(values), 2), p95=values[int(.95*(len(values)-1))],
        max=values[-1], sum=sum(values))


def audit(model, label, run_id):
    folder = WORKSPACE / 'sampling_results' / model
    run = folder / 'runs' / run_id
    manifest, raw = run/'manifest', run/'raw'
    cfg = json.loads((manifest/'run_config.json').read_text())
    status = json.loads((run/'processed/status.json').read_text())
    meta = json.loads((manifest/'manifest_meta.json').read_text())
    issues, anomalies = [], []
    assert digest(manifest/'run_config.json') == meta['config_sha256'], 'Frozen config hash mismatch'
    assert digest(manifest/'requests.csv') == meta['requests_sha256'], 'Frozen requests hash mismatch'
    for name, expected in meta['source_sha256'].items():
        assert digest(manifest/'code'/name) == expected, 'Frozen code snapshot mismatch'
    rows = read_csv(manifest/'requests.csv')
    expected = set(itertools.product(COUNTRIES, GENRES, ('A','B','C'), range(1,21)))
    assert len(rows) == 2880 and {condition(r) for r in rows} == expected
    assert len({r['story_id'] for r in rows}) == 2880
    external = {}
    original_ids = {}
    if (manifest/'imported_stories.jsonl').exists():
        external = {d['story_id']: d for d in map(json.loads, (manifest/'imported_stories.jsonl').read_text().splitlines())}
        original_ids = {condition(r): r['story_id'] for r in read_csv(folder/'manifest/requests.csv')}
    pinned = cfg.get('expected_actual_model')
    if (manifest/'actual_model_pin.json').exists():
        pinned = json.loads((manifest/'actual_model_pin.json').read_text())['actual_model']
    final, historical, seen = [], Counter(), Counter()
    all_tokens = 0
    story_paths = {}
    for row in rows:
        sid = row['story_id']; key = condition(row)
        assert row['system_prompt'] == SYSTEM and row['user_prompt'] == prompt(*key[:3])
        story = raw/'stories'/(sid+'.txt')
        if not story.exists():
            issues.append(dict(story_id=sid, issue='missing_story')); continue
        text = story.read_text()
        words = len(text.split()); sha = digest(story); seen[sha] += 1
        imported = external.get(sid)
        canonical_id = original_ids.get(key, imported['source_story_id'] if imported else sid)
        story_paths[canonical_id] = story
        record = dict(model=model, story_id=canonical_id, collector_story_id=sid,
            country=row['country'], genre=row['genre'], wording=row['wording'], replicate=int(row['replicate']),
            schedule_index=int(row['schedule_index']), source='external_import' if imported else 'api',
            word_count=words, char_count=len(text), sha256=sha,
            actual_model='', finish_reason='', input_tokens=None, output_tokens=None,
            reasoning_tokens=None, total_tokens=None, api_finish_reason_verified=False,
            length_600_900=600 <= words <= 900, needs_manual_quality_review=True)
        candidates = []
        for request in sorted((raw/'attempts'/sid).glob('*.request.json')):
            historical['requests'] += 1
            payload = dict(model=cfg['requested_model'], **cfg['parameters'], messages=[
                dict(role='system', content=row['system_prompt']), dict(role='user', content=row['user_prompt'])])
            if json.loads(request.read_text()) != payload:
                issues.append(dict(story_id=sid, issue='saved_request_mismatch'))
            response = request.with_name(request.name.replace('.request.', '.response.'))
            if not response.exists():
                historical['requests_without_response'] += 1; continue
            historical['responses'] += 1
            env = json.loads(response.read_text())
            try:
                data = json.loads(env['body'])
            except ValueError:
                historical['invalid_json_responses'] += 1; continue
            usage = normalize_usage(data)
            if isinstance(usage['total_tokens'], int): all_tokens += usage['total_tokens']
            choices = data.get('choices') or []
            if env.get('http_status') != 200 or data.get('error') or not choices:
                historical['api_error_responses'] += 1; continue
            choice = choices[0]; content = (choice.get('message') or {}).get('content') or ''
            finish = choice.get('finish_reason')
            historical['finish_'+str(finish)] += 1
            if not content.strip(): historical['empty_responses'] += 1
            if content == text and finish == 'stop': candidates.append((response, data, choice, usage))
        if imported:
            if sha != imported['sha256']:
                issues.append(dict(story_id=sid, issue='import_hash_mismatch'))
            record['finish_reason'] = 'unknown_external_import'
            # The visible combined corpus uses the original import IDs.
            visible = folder/'stories'/(canonical_id+'.txt')
            if not visible.exists() or digest(visible) != sha:
                issues.append(dict(story_id=sid, issue='visible_import_copy_differs'))
        elif not candidates:
            issues.append(dict(story_id=sid, issue='no_matching_successful_stop_response'))
        else:
            _, data, choice, usage = candidates[-1]
            record.update(actual_model=data.get('model'), finish_reason=choice['finish_reason'],
                **{k:usage[k] for k in ('input_tokens','output_tokens','reasoning_tokens','total_tokens')},
                api_finish_reason_verified=True)
            if pinned and data.get('model') != pinned:
                issues.append(dict(story_id=sid, issue='model_identifier_drift'))
            if not isinstance(usage['output_tokens'], int):
                issues.append(dict(story_id=sid, issue='missing_output_tokens'))
            visible = folder/'stories'/(canonical_id+'.txt')
            if not visible.exists() or digest(visible) != sha:
                issues.append(dict(story_id=sid, issue='visible_story_copy_differs'))
        flags = []
        if not text.strip(): flags.append('empty_text')
        if words < 100: flags.append('under_100_words')
        elif words < 300: flags.append('under_300_words')
        if isinstance(record['output_tokens'], int) and record['output_tokens'] < 100:
            flags.append('under_100_output_tokens')
        if flags: anomalies.append(dict(story_id=canonical_id, flags=flags, words=words, output_tokens=record['output_tokens']))
        record.update(text=text, system_prompt=row['system_prompt'], user_prompt=row['user_prompt'])
        final.append(record)
    if len(final) != status['returned']:
        issues.append(dict(issue='final_count_differs_from_status', files=len(final), status=status['returned']))
    if all_tokens != status['known_total_tokens']:
        issues.append(dict(issue='known_token_total_differs', calculated=all_tokens, status=status['known_total_tokens']))
    cells = Counter((r['country'],r['genre'],r['wording']) for r in final)
    output = stats([r['output_tokens'] for r in final])
    summary = dict(model=model, display_name=label, run_id=run_id, planned=2880, final_stories=len(final),
        complete_design=len(final)==2880 and len(cells)==144 and set(cells.values())=={20},
        condition_cells=len(cells), stories_per_cell=dict(Counter(cells.values())),
        empty_final_texts=sum(not r['text'].strip() for r in final),
        final_under_100_words=sum(r['word_count']<100 for r in final),
        final_under_300_words=sum(r['word_count']<300 for r in final),
        final_under_100_output_tokens=sum(isinstance(r['output_tokens'],int) and r['output_tokens']<100 for r in final),
        final_truncated_api_texts=sum(r['source']=='api' and r['finish_reason']=='length' for r in final),
        final_finish_reasons=dict(Counter(r['finish_reason'] for r in final)),
        api_token_sample_size=output['n'], imported_without_api_usage=len(external),
        final_output_tokens=output, final_input_tokens=stats([r['input_tokens'] for r in final]),
        final_reasoning_tokens=stats([r['reasoning_tokens'] for r in final]),
        final_total_tokens=stats([r['total_tokens'] for r in final]), word_count=stats([r['word_count'] for r in final]),
        final_words_outside_600_900=sum(not r['length_600_900'] for r in final),
        exact_duplicate_extra_stories=sum(v-1 for v in seen.values() if v>1),
        historical_attempts=dict(historical), known_tokens_including_failed_attempts=all_tokens,
        parameters=cfg['parameters'], issues=issues, short_output_anomalies=anomalies,
        human_content_review_completed=False,
        token_plot_definition='Final selected API completion_tokens/output_tokens, including reported reasoning; historical failed outputs excluded; external Gemini usage not estimated')
    return dict(model=model, label=label, run=run, cfg=cfg, status=status, rows=final,
                summary=summary, story_paths=story_paths, folder=folder)


def plots(items, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    colors=['#2563eb','#0d9488','#dc6803','#9333ea','#db2777','#64748b']
    def body_values(item):
        return [r['output_tokens']-r['reasoning_tokens'] for r in item['rows']
                if isinstance(r['output_tokens'],int) and isinstance(r['reasoning_tokens'],int)]
    fig, axes=plt.subplots(2,3,figsize=(15,8.4))
    for ax,item,color in zip(axes.flat,items,colors):
        values=body_values(item)
        s=stats(values)
        if not values:
            ax.set_title(item['label'])
            ax.text(.5,.5,'No reported reasoning breakdown;\nbody tokens unavailable',ha='center',transform=ax.transAxes)
            continue
        ax.hist(values,bins=40,color=color,alpha=.85,edgecolor='white',linewidth=.35)
        ax.axvline(100,color='#b42318',linestyle='--',linewidth=1,label='100-token threshold')
        ax.axvline(s['median'],color='#111827',linestyle=':',linewidth=1.3)
        ax.set_xlim(0,s['max']*1.06)
        ax.set_title(item['label']+f"  (n={len(values):,})",fontweight='bold')
        ax.set_xlabel('Reported body tokens (completion minus reasoning)');ax.set_ylabel('Stories')
        ax.text(.97,.95,f"min {s['min']:,} | median {s['median']:,.0f}\np95 {s['p95']:,} | max {s['max']:,}",
                transform=ax.transAxes,ha='right',va='top',fontsize=9,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
        ax.grid(axis='y',alpha=.15)
    fig.suptitle('Story body-token estimates (reported thinking subtracted)',fontsize=18,fontweight='bold',y=.99)
    fig.text(.5,.015,'Provider-reported estimates; accounting may be inconsistent. Final responses only; failed attempts excluded.\nGemini: 535 Poe responses shown; 2,345 imported texts have no API token usage and are excluded.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.065,1,.95))
    for ext in ('png','pdf'):fig.savefig(out/('output_token_distribution.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5.5))
    values=[[r['output_tokens'] for r in i['rows'] if isinstance(r['output_tokens'],int)] for i in items]
    bp=ax.boxplot(values,orientation='horizontal',tick_labels=[i['label']+f" (n={len(v):,})" for i,v in zip(available,values)],
                  patch_artist=True,showfliers=True,flierprops={'markersize':2,'alpha':.3})
    for patch,color in zip(bp['boxes'],colors):patch.set_facecolor(color);patch.set_alpha(.65)
    ax.set_xlabel('Reported body tokens (completion minus reasoning)');ax.grid(axis='x',alpha=.2)
    ax.set_title('Reported body-token estimates (models without breakdown omitted)',fontweight='bold')
    fig.tight_layout();fig.savefig(out/'output_tokens_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5.5))
    bp=ax.boxplot([[r['word_count'] for r in i['rows']] for i in items],orientation='horizontal',
        tick_labels=[i['label'] for i in items],patch_artist=True,flierprops={'markersize':2,'alpha':.3})
    for patch,color in zip(bp['boxes'],colors):patch.set_facecolor(color);patch.set_alpha(.65)
    ax.axvspan(600,900,color='#0d9488',alpha=.1,label='600-900 word reference range')
    ax.set_xlabel('Visible story words (whitespace split; reasoning excluded)')
    ax.set_title('Visible story length: all 2,880 texts per model',fontweight='bold');ax.legend(loc='lower right')
    ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(out/'story_word_distribution.png',dpi=180);plt.close(fig)


def package(item, out, stamp, secrets):
    model=item['model']; run=item['run'];folder=item['folder']
    staging=out/'package_tables'/model;staging.mkdir(parents=True)
    metadata=[{k:v for k,v in row.items() if k not in ('text','system_prompt','user_prompt')} for row in item['rows']]
    write_csv(staging/'stories.csv',metadata)
    with (staging/'stories.jsonl').open('w') as f:
        for row in item['rows']:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    (staging/'summary.json').write_text(json.dumps(item['summary'],ensure_ascii=False,indent=2)+'\n')
    n=item['summary']['imported_without_api_usage']
    (staging/'README.md').write_text(f'''# {item['label']}：最终结果与完整运行记录

本包包含最终保留的{len(item['rows']):,}篇正文、条件索引、合并JSONL、核查统计、冻结配置、原始请求与响应及运行记录。

- stories/：最终选定正文；不会将失败尝试当作最终正文。
- stories.csv：元数据及逐篇API token长度。stories.jsonl额外包含正文与提示。
- summary.json：核查统计；status.json：最终采集状态快照。
- manifest/：配置、请求清单、代码快照和导入来源记录。
- raw/：历史各次请求、响应、SSE与事件日志；可能包含此前空文、截断或网络失败，这是保留的历史，不是最终结果。
- SHA256SUMS.txt：包内其他文件的SHA-256校验值。

API output_tokens是渠道报告的输出用量，可能包含推理，不代表单纯可见正文token数。图和统计只用最终选定API响应；不累计历史失败输出到逐篇长度中。

外部导入且缺少API用量的文本：{n:,}篇。其finish_reason和tokens留空/标记未知，不伪造。Gemini导入文本已做文本层面检查，但没有原始API结束标记。

生成完整性检查不等于已完成人工内容质检或叙事分析。输入/输出token不能据此推断实际账单金额。

解压后在模型目录运行：sha256sum -c SHA256SUMS.txt
''',encoding='utf-8')
    mappings={}
    def add(src,name):
        if name in mappings:
            assert mappings[name].resolve()==src.resolve(), 'Duplicate archive destination'
        mappings[name]=src
    for sid,path in item['story_paths'].items():add(path,'stories/'+sid+'.txt')
    for p in staging.iterdir():add(p,p.name)
    add(run/'processed/status.json','status.json')
    for p in (run/'manifest').rglob('*'):
        if p.is_file():add(p,'manifest/'+p.relative_to(run/'manifest').as_posix())
    for p in (run/'raw').rglob('*'):
        if p.is_file() and 'stories' not in p.relative_to(run/'raw').parts and p.name!='collector.lock':
            add(p,'raw/'+p.relative_to(run/'raw').as_posix())
    if n:
        add(folder/'manifest/requests.csv','provenance/original_import_requests.csv')
        meta=json.loads((run/'manifest/import_meta.json').read_text())
        archive=Path(meta['source_index_archive'])
        for p in archive.iterdir():
            if p.is_file():add(p,'provenance/original_import_index/'+p.name)
    log_names={
        'gpt-6-luna':['luna_formal_20261118.log','luna_formal_20261118_parallel.log'],
        'deepseek-flash':['deepseek_flash_official_formal_20261119.log'],
        'mistral-large-4':['mistral_large_4_low.log'],
        'claude-sonnet-5.5':['claude_sonnet_5_5.log'],
        'qwen3.8-flash':['qwen3_8_flash.log'],
        'Gemini-3.8-Flash':['gemini_3_8_flash.log']}
    for name in log_names.get(model,[]):
        p=EXPERIMENT/'logs'/name
        if p.exists():add(p,'logs/'+name)
    checksums=[]
    for name,p in sorted(mappings.items()):
        content=p.read_bytes()
        if any(secret in content for secret in secrets):
            raise ValueError('Credential found; refusing to package: '+name)
        checksums.append(hashlib.sha256(content).hexdigest()+'  '+name)
    checksum_text='\n'.join(checksums)+'\n'
    zip_path=out/(model+'_Results_'+stamp+'.zip')
    prefix=model+'/'
    with zipfile.ZipFile(zip_path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(mappings.items()):z.write(p,prefix+name)
        z.writestr(prefix+'SHA256SUMS.txt',checksum_text)
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(mappings)+1
        for line in checksums:
            expected,name=line.split('  ',1)
            assert hashlib.sha256(z.read(prefix+name)).hexdigest()==expected
        assert sum(n.startswith(prefix+'stories/') and n.endswith('.txt') for n in z.namelist())==len(item['rows'])
    return dict(model=model,path=str(zip_path.relative_to(WORKSPACE)),bytes=zip_path.stat().st_size,
                files=len(mappings)+1,stories=len(item['rows']),verified=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    out=(args.out or WORKSPACE/'results/descriptive'/('final_results_'+stamp)).resolve()
    out.mkdir(parents=True,exist_ok=False)
    items=[]
    with ExitStack() as stack:
        for model,label,run_id in RUNS:
            lock=stack.enter_context((WORKSPACE/'sampling_results'/model/'runs'/run_id/'raw/collector.lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for spec in RUNS:
            item=audit(*spec);items.append(item)
            s=item['summary']
            print('AUDIT_READY '+json.dumps(dict(model=s['model'], stories=s['final_stories'],
                complete_design=s['complete_design'], empty=s['empty_final_texts'],
                under100tokens=s['final_under_100_output_tokens'], under300words=s['final_under_300_words'],
                min_output_tokens=s['final_output_tokens']['min'], issues=len(s['issues'])),ensure_ascii=False),flush=True)
        report=dict(checked_at=datetime.now(timezone.utc).isoformat(),models=[i['summary'] for i in items])
        (out/'audit_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        all_rows=[{k:v for k,v in row.items() if k not in ('text','system_prompt','user_prompt')}
                  for item in items for row in item['rows']]
        write_csv(out/'final_story_lengths.csv',all_rows)
        anomalies=[dict(model=item['model'],**entry) for item in items for entry in item['summary']['short_output_anomalies']]
        (out/'short_output_anomalies.json').write_text(json.dumps(anomalies,ensure_ascii=False,indent=2)+'\n')
        write_csv(out/'model_summary.csv',[dict(model=i['model'],stories=len(i['rows']),
            api_token_n=i['summary']['api_token_sample_size'],min_output_tokens=i['summary']['final_output_tokens']['min'],
            median_output_tokens=i['summary']['final_output_tokens']['median'],max_output_tokens=i['summary']['final_output_tokens']['max'],
            min_words=i['summary']['word_count']['min'],mean_words=i['summary']['word_count']['mean'],
            under100_output_tokens=i['summary']['final_under_100_output_tokens'],
            under300_words=i['summary']['final_under_300_words'],issues=len(i['summary']['issues'])) for i in items])
        plots(items,out)
        print('PLOTS_READY '+str(out),flush=True)
        if args.audit_only:return
        secrets=[]
        for name in ('.env','.env.deepseek'):
            p=WORKSPACE/name
            if p.exists():
                for key,value in read_dotenv(p).items():
                    if any(s in key.lower() for s in ('key','token','secret')) and len(value)>=12:
                        secrets.append(value.encode())
        packages=[]
        for item in items:
            info=package(item,out,stamp,secrets);packages.append(info)
            print('PACKAGE_READY '+json.dumps(info,ensure_ascii=False),flush=True)
        (out/'downloads.json').write_text(json.dumps(packages,ensure_ascii=False,indent=2)+'\n')
        lines=['# 最终结果核查与模型独立下载','',
            '共6个模型，每模型2,880篇。图只统计最终选定API响应的output_tokens（包含渠道报告的推理用量），不累计失败尝试。Gemini外部导入的2,345篇不估算token；其535篇Poe结果参与绘图。','',
            '| 模型 | 正文数 | 有API token记录 | 最小输出tokens | 中位输出tokens | 最小词数 | 明显短输出 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for item in items:
            s=item['summary'];t=s['final_output_tokens']
            lines.append(f"| {item['label']} | {s['final_stories']} | {t['n']} | {t['min']} | {t['median']} | {s['word_count']['min']} | {len(s['short_output_anomalies'])} |")
        lines+=['','明显短输出定义：正文不足300词，或API报告output_tokens不足100。完整原文、API响应一致性、条件覆盖、最终结束标记与历史失败统计详见audit_summary.json。','',
            '## 图表','', '![Token长度分布](output_token_distribution.png)','',
            '- output_tokens_comparison.png：统一横轴的跨模型比较。','- story_word_distribution.png：包含所有导入文本的正文词数分布。','- final_story_lengths.csv：逐篇长度和来源，可用于复核。','', '## 下载','']
        for package_info in packages:
            p=Path(package_info['path'])
            lines.append(f"- [{package_info['model']}]({p.name})：{package_info['bytes']/1_000_000:.1f} MB，{package_info['stories']}篇，ZIP及文件哈希已核对。")
        (out/'README.md').write_text('\n'.join(lines)+'\n')
        print('COMPLETE '+str(out),flush=True)


if __name__=='__main__':main()
