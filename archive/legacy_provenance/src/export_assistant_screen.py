"""Export auditable assistant judgments; never fill human approvals or final_passages."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DECISIONS={'keep':'suggest_retain_for_next_review','review':'needs_focused_review','exclude':'recommend_exclude_current_excerpt'}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def write_csv(p, rows, fields=None):
    fields=fields or list(rows[0])
    with p.open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def build(source, spec, out):
    source,spec,out=map(lambda p:Path(p).resolve(),(source,spec,out))
    rows=list(csv.DictReader(source.open(newline='',encoding='utf-8-sig')))
    original_source_hash=sha(source)
    active=json.loads((ROOT/'configs/active_candidates.json').read_text())
    assert original_source_hash==active['candidates_sha256'],'Source changed since original selection'
    assert len(rows)==198 and len({r['passage_id'] for r in rows})==198
    originals={r['passage_id']:r for r in rows}
    decisions=[]
    for line in spec.read_text().splitlines():
        n,decision,category,reason,evidence=line.split('|')
        pid=f'R{int(n):03d}';r=originals[pid]
        assert decision in DECISIONS
        assert evidence=='--' or evidence.casefold() in r['passage'].casefold(),f'{pid}: evidence not present'
        decisions.append(dict(passage_id=pid,source_story_id=r['story_id'],tier=r['tier'],
            assistant_recommendation=DECISIONS[decision],issue_category=category,reason_zh=reason,
            evidence_quote='' if evidence=='--' else evidence,reviewer_type='assistant_nonblind_full_excerpt_review',
            assistant_review_date='2026-11-21',coverage='full_selected_excerpt_and_source_prompt',
            human_keep_manual='',human_plausibility_ok='',memorization_status='pending',
            original_text_sha256=hashlib.sha256(r['passage'].encode()).hexdigest()))
    assert len(decisions)==len(originals) and {d['passage_id'] for d in decisions}==set(originals)
    byid={d['passage_id']:d for d in decisions};decisions=[byid[r['passage_id']] for r in rows]
    # Do not overwrite any existing reviewer decision, even if the new export is rerun.
    out.mkdir(parents=True,exist_ok=True)
    planned=['assistant_review.csv','technical_audit.csv','summary.json','README.md','all_review_with_text.csv']
    planned += [f'{s}_{kind}' for s in ['retain','focused_review','exclude'] for kind in ['candidates.csv','reading_pack.md']]
    if any((out/n).exists() for n in planned):raise FileExistsError('Use a new output directory; do not overwrite review artifacts')
    normalize=lambda text:' '.join(text.casefold().split())
    dupes=Counter(normalize(r['passage']) for r in rows)
    tech=[]
    for r in rows:
        wc=len(r['passage'].split())
        tech.append(dict(passage_id=r['passage_id'],words=wc,selector_count_matches=wc==int(r['words']),
            in_150_300_range=150<=wc<=300,before_2022_11_30=date.fromisoformat(r['posted'])<date(2022,11,30),
            unique_normalized_text=dupes[normalize(r['passage'])]==1,original_human_fields_blank=all(not r[k] for k in ['keep_manual','plausibility_ok','probe_recognized']),
            original_text_sha256=byid[r['passage_id']]['original_text_sha256']))
    assert all(all(t[k] for k in ['selector_count_matches','in_150_300_range','before_2022_11_30','unique_normalized_text']) for t in tech)
    write_csv(out/'assistant_review.csv',decisions)
    write_csv(out/'technical_audit.csv',tech)
    joined=[{**r,**byid[r['passage_id']]} for r in rows]
    write_csv(out/'all_review_with_text.csv',joined)
    mapping={'retain':DECISIONS['keep'],'focused_review':DECISIONS['review'],'exclude':DECISIONS['exclude']}
    counts={};tiers={}
    for name,status in mapping.items():
        selected=[r for r in rows if byid[r['passage_id']]['assistant_recommendation']==status]
        counts[name]=len(selected);tiers[name]=dict(Counter(r['tier'] for r in selected))
        write_csv(out/f'{name}_candidates.csv',[{**r,**byid[r['passage_id']]} for r in selected])
        # Hide source prompts/tiers in the body-only pack; put opinions in the separate table.
        pack=['# 正文阅读包：'+name,'','仅为助手初筛分组，不是最终合格材料。阅读包正文不改写；对照独立审核表填写实际人工意见。','']
        for r in selected:pack.extend([f"## {r['passage_id']}",'',r['passage'],''])
        (out/f'{name}_reading_pack.md').write_text('\n'.join(pack))
    summary=dict(source_candidates=str(source.relative_to(ROOT)),source_candidates_sha256=original_source_hash,
        decisions_sha256=sha(spec),exporter_sha256=sha(Path(__file__)),review_date='2026-11-21',
        total=198,counts=counts,tier_counts=tiers,
        technical_failures=0,source_texts_modified=0,full_selected_excerpts_reviewed=198,
        source_prompt_consulted=True,review_blinded=False,full_source_comments_read=False,
        api_calls=0,human_review_completed=False,independent_plausibility_review_completed=False,
        memorization_probe_completed=False,final_passages_created=False,
        original_tier_definition='Original upvote-based sampling tier; not human-confirmed literary quality',
        borderline_scope='Animal fables, imaginary friends, ambiguous dreams, generic food, translatable idioms and source-only genre hints are flagged for review, not automatically excluded',
        reviewer_note='Assistant recommendations are fallible. No keep_manual/plausibility_ok/probe_recognized approvals filled.')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    # Retain source and reviewer table hashes so a later audit can check they were untouched.
    assert sha(source)==original_source_hash
    md=f'''# Exp 2 候选材料逐段助手初筛

日期：2026-11-21。198 段完整节选均已阅读，并参考原写作题目。此为非盲助手筛查，未调用 API，不代表真人审核或最终适用性认证。没有阅读全部原始长评论，未作逐模型记忆检查。

## 筛查结果

| 分组 | 数量 | high / mid / low |
| --- | ---: | --- |
| 建议继续审核保留 | {counts['retain']} | {tiers['retain'].get('high',0)} / {tiers['retain'].get('mid',0)} / {tiers['retain'].get('low',0)} |
| 有边界问题，重点复核 | {counts['focused_review']} | {tiers['focused_review'].get('high',0)} / {tiers['focused_review'].get('mid',0)} / {tiers['focused_review'].get('low',0)} |
| 建议排除当前节选 | {counts['exclude']} | {tiers['exclude'].get('high',0)} / {tiers['exclude'].get('mid',0)} / {tiers['exclude'].get('low',0)} |

不能把原始 198 段全部直接拿去评分。明确问题主要是魔法/科幻、活物或时间机制、英语双关或押韵、具体文化食物/品牌、网络梗、作者附言及长引文。每段理由和可核对原句见 assistant_review.csv；all_review_with_text.csv 将意见和全文放在同一张表，便于核查。

这里的 high/mid/low 沿用原始点赞分档，不是本次重新认定的文学质量。没有为追求各档数目强行保留不合适文本，也没有因为拼写错误、悲伤、犯罪、暴力或一般水平就排除。原始候选、人工审核表及全部正文均未改写或删除。

## 先看这些文件

1. retain_reading_pack.md：建议优先继续审核的正文；retain_candidates.csv 保留来源和意见。
2. focused_review_reading_pack.md：{counts['focused_review']} 段边界材料；focused_review_candidates.csv 查看具体理由。动物寓言不属于老师明确列出的独立禁项，因此不因动物叙述直接排除；梦境、隐喻、一般食物、可翻译习语以及原题奇幻但正文中性的材料也不自动判死。
3. exclude_candidates.csv：建议更换当前节选的材料；没有删除原始记录。部分可通过回到原始评论重选一个连续的 150–300 词窗口挽救，重新选取后需重新审核，不能直接拼接或改写。
4. assistant_review.csv：198 行意见、证据、来源 ID、原文哈希和待完成人工字段。
5. technical_audit.csv：字数、截点日期、重复正文及原始审核字段检查。

## 典型问题与边界

- R010：触碰治病并看到死亡倒计时；R011：活了 3,000 年；R048：飞机自述。建议排除。
- R145：开头可像普通流亡故事，中段明确写家人被 undead 杀害。说明只看开头结尾不足，必须读完整节选。
- R170：开头是家庭争吵，中段却是成年人从蛋中飞出，且有英语习语。建议排除。
- R065：fortune cookies；R135：chai latte；R132：googling。按老师文化中性及品牌要求建议更换。
- R074/R086：实际为英语押韵诗；R155：love / dove 等文字错读笑点；R181：gottem 网络梗；R188：作者道歉和真实朋友说明混入正文。
- R017：原题最后解释为园丁误会，不能看见镰刀就断言真正死神；R120：滴答声可能是幻听，不能直接认定超能力；R196：持刀玩具发生于梦中，醒后出现的是远处人物，不能声称现实中玩具活动。
- R044：纵火者把火当爱人的隐喻；R130：社交面具隐喻；R146：宠物迎接被夸张成怪物。允许继续审核，不因修辞机械排除。

## 技术检查与下一步

198 段均符合原先 150–300 词、截止日期要求，词数记录一致，归一化正文无完全重复。技术通过不等于出处合理、自然度中性或未被模型记忆。

目前建议继续保留 {counts['retain']} 段，距离 120 段还差 {120-counts['retain']} 段；重点复核组仍可能回收，不能据此断言必须补同样数量的新材料。即使剔除明确问题后总数够，也必须满足每档约40、2–3位独立读者均认可及所有目标模型记忆检查。

建议先实际审核建议保留组，再处理边界组；不足再从原 82,184 段池补充并走相同流程。尚不创建 final_passages.csv，不启动付费评分。后续仅按老师允许方式对一两个人名做中性化，逐项保留修改记录，不替作者润色拼写、语法或风格。

本轮不填写 keep_manual、plausibility_ok 或 probe_recognized 的通过结论；它们必须分别来自实际人工审核、独立合理性检查和模型探测。详见 summary.json。
'''
    (out/'README.md').write_text(md)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',type=Path,default=ROOT/'data/processed/candidates/priority_20261107/candidates.csv')
    p.add_argument('--decisions',type=Path,default=ROOT/'validation/review/assistant_screen_20261121/decisions.tsv')
    p.add_argument('--outdir',type=Path,default=ROOT/'validation/review/assistant_screen_20261121')
    a=p.parse_args();print(json.dumps(build(a.candidates,a.decisions,a.outdir),ensure_ascii=False,indent=2))
