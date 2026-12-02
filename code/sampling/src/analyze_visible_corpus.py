"""Offline body-token correction and condition-matched lexical diagnostics; no API calls."""
import csv, json, re, random, statistics, itertools
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/descriptive/body_analysis_20261121'
OUT.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((ROOT/'results/descriptive/final_results_20261120/final_story_lengths.csv').open()))
models=list(dict.fromkeys(r['model'] for r in rows))
labels=['GPT-6 Luna','DeepSeek Flash','Mistral Large 4','Claude Sonnet 5.5','Qwen 3.8 Flash','Gemini 3.8 Flash']

def save(name, data):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

def avg(xs):return round(statistics.mean(xs),6) if xs else None
summary=[]
for r in rows:
    c=int(r['output_tokens']) if r['output_tokens'] else None
    t=int(r['reasoning_tokens']) if r['reasoning_tokens'] else None
    # Missing detail is NOT evidence of zero thinking. Preserve a separate proxy.
    r['body_tokens']=c-t if c is not None and t is not None else None
    r['unsplit_completion_tokens']=c if c is not None and t is None else None
    r['body_token_basis']='reported_completion_minus_reasoning' if r['body_tokens'] is not None else ('unsplit_usage_no_thinking_breakdown' if c is not None else 'missing_usage')
for m in models:
    rs=[r for r in rows if r['model']==m]
    b=[r['body_tokens'] for r in rs if r['body_tokens'] is not None]
    proxy=[r['unsplit_completion_tokens'] for r in rs if r['unsplit_completion_tokens'] is not None]
    summary.append(dict(model=m,body_n=len(b),body_min=min(b) if b else None,body_median=statistics.median(b) if b else None,body_mean=avg(b),body_max=max(b) if b else None,body_under_100=sum(x<100 for x in b),unsplit_n=len(proxy),unsplit_mean=avg(proxy),thinking_mean=avg([int(r['reasoning_tokens']) for r in rs if r['reasoning_tokens']]),missing_usage=sum(not r['output_tokens'] for r in rs)))
save('body_token_lengths.csv',rows);save('body_token_summary.csv',summary)
usage_flags=[dict(model=r['model'],story_id=r['story_id'],word_count=r['word_count'],reported_body_tokens=r['body_tokens'],reason='reported body tokens / whitespace words below 0.8; diagnostic, not proof of truncation') for r in rows if r['body_tokens'] is not None and r['body_tokens']/int(r['word_count'])<0.8]
(OUT/'usage_accounting_flags.json').write_text(json.dumps(usage_flags,indent=2))
colors=['#2563eb','#0d9488','#dc6803','#9333ea','#db2777','#64748b']
fig,axes=plt.subplots(2,3,figsize=(15,9))
for ax,m,label,color,s in zip(axes.flat,models,labels,colors,summary):
    rs=[r for r in rows if r['model']==m]
    vals=[r['body_tokens'] for r in rs if r['body_tokens'] is not None]
    if vals:
        ax.hist(vals,bins=35,color=color,edgecolor='white',linewidth=.4)
        ax.axvline(statistics.median(vals),color='black',linestyle=':')
        ax.set_title(label+f' (n={len(vals):,})')
        ax.text(.97,.95,f'Min {min(vals)} | Median {statistics.median(vals):.0f}\nMean {statistics.mean(vals):.0f} | Max {max(vals)}',ha='right',va='top',transform=ax.transAxes)
    else:
        ax.text(.5,.55,'Body-token split unavailable',ha='center',transform=ax.transAxes,fontsize=13)
        ax.text(.5,.4,'Reasoning detail was not returned.\nNot plotted as zero thinking.',ha='center',transform=ax.transAxes)
        ax.set_title(label)
    ax.set_xlabel('Reported body-token estimate (completion minus reasoning)');ax.set_ylabel('Stories');ax.grid(axis='y',alpha=.15)
fig.suptitle('Body-token estimates - reported thinking subtracted',fontsize=18)
fig.text(.5,.01,'Derived from reported usage (not re-tokenized); provider accounting can be inconsistent. Gemini: 535 API records only; 2,345 imports excluded.\nDeepSeek and Claude lack reasoning details; see visible-word chart for all six models.',ha='center')
fig.tight_layout(rect=(0,.06,1,.96))
for ext in ['png','pdf']:fig.savefig(OUT/f'body_token_distribution.{ext}',dpi=180)
plt.close(fig)
fig,ax=plt.subplots(figsize=(12,5.5))
bp=ax.boxplot([[int(r['word_count']) for r in rows if r['model']==m] for m in models],orientation='horizontal',tick_labels=labels,patch_artist=True,flierprops={'markersize':2,'alpha':.3})
for patch,color in zip(bp['boxes'],colors):patch.set_facecolor(color);patch.set_alpha(.65)
ax.set_xlabel('Visible body words (whitespace split; thinking excluded)');ax.set_title('All 2,880 stories per model - comparable body-length measure');ax.grid(axis='x',alpha=.2)
fig.tight_layout();fig.savefig(OUT/'body_word_distribution.png',dpi=180);plt.close(fig)

# Fixed seed; at most 20 random pairs per exact country/genre/wording cell.
# All cross-country pairs use 5 randomly selected shared replicate IDs per genre/wording.
rng=random.Random(20261121)
pairs=[];diagnostics=[];phrase_rows=[]
for m in models:
    rs=[r for r in rows if r['model']==m];docs={};cells=defaultdict(list);df8=Counter();openings=Counter();endings=Counter();wordtypes=[]
    for r in rs:
        text=(ROOT/'sampling_results'/m/'stories'/(r['story_id']+'.txt')).read_text()
        words=re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?",text.lower())
        # Uniform 400-word window removes much of the lexical-overlap length confound.
        win=words[:400]
        grams=set(zip(*(win[i:] for i in range(4))))
        docs[(r['country'],r['genre'],r['wording'],int(r['replicate']))]=grams
        cells[(r['country'],r['genre'],r['wording'])].append((int(r['replicate']),grams))
        df8.update(set(zip(*(words[i:] for i in range(8)))))
        openings[' '.join(words[:5])]+=1;endings[' '.join(words[-5:])]+=1
        wordtypes.append(len(set(win))/len(win))
    within=[];across=[]
    for cell,vs in sorted(cells.items()):
        choices=rng.sample(list(itertools.combinations(vs,2)),20)
        for (ra,a),(rb,b) in choices:
            j=len(a&b)/len(a|b);within.append(j)
            pairs.append(dict(model=m,pair_type='same_country_genre_wording',country_a=cell[0],country_b=cell[0],genre=cell[1],wording=cell[2],replicate_a=ra,replicate_b=rb,jaccard_4gram_first400=j))
    for genre in sorted({r['genre'] for r in rs}):
        for wording in 'ABC':
            for rep in rng.sample(list(range(1,21)),5):
                for ca,cb in itertools.combinations(sorted({r['country'] for r in rs}),2):
                    a,b=docs[(ca,genre,wording,rep)],docs[(cb,genre,wording,rep)]
                    j=len(a&b)/len(a|b);across.append(j)
                    pairs.append(dict(model=m,pair_type='different_country_same_genre_wording',country_a=ca,country_b=cb,genre=genre,wording=wording,replicate_a=rep,replicate_b=rep,jaccard_4gram_first400=j))
    diagnostics.append(dict(model=m,n=2880,mean_type_token_ratio_first400=avg(wordtypes),same_cell_pairs=len(within),same_cell_mean_jaccard=avg(within),different_country_pairs=len(across),different_country_mean_jaccard=avg(across),within_minus_across=round(statistics.mean(within)-statistics.mean(across),6),most_repeated_opening_5words=openings.most_common(1)[0][0],opening_count=openings.most_common(1)[0][1],most_repeated_ending_5words=endings.most_common(1)[0][0],ending_count=endings.most_common(1)[0][1],max_8gram_document_frequency=df8.most_common(1)[0][1]))
    for phrase,n in df8.most_common(25):phrase_rows.append(dict(model=m,phrase=' '.join(phrase),document_count=n,document_fraction=n/2880))
    print('ANALYZED',m,flush=True)
save('lexical_diagnostics.csv',diagnostics);save('sampled_pair_similarities.csv',pairs);save('repeated_8grams.csv',phrase_rows)
(OUT/'analysis_metadata.json').write_text(json.dumps(dict(seed=20261121,token_source='results/descriptive/final_results_20261120/final_story_lengths.csv',lexical_window='first 400 regex English words',pair_metric='set Jaccard of lowercased word 4grams',same_cell_pairs_per_cell=20,cross_country_replicates_per_genre_wording=5,semantic_analysis_completed=False,causal_or_significance_claims=False),indent=2))
print(json.dumps(dict(token_summary=summary,lexical_diagnostics=diagnostics),ensure_ascii=False,indent=2))
