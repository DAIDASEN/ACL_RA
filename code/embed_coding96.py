"""Encode the 96 fixed stories/plot texts with two revision-pinned candidates.

Run after extraction/export. Does not calculate study effects or choose a model.
Weights are downloaded only when this command is explicitly executed.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,hashlib,json,sys,importlib.metadata

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_MODELS=['uhhlt/story-emb','intfloat/e5-mistral-7b-instruct']
PREFIXES={
    'uhhlt/story-emb':'Retrieve stories with a similar narrative to the given story: ',
    'intfloat/e5-mistral-7b-instruct':'Instruct: Retrieve semantically similar text.\nQuery: ',
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=ROOT/'results/extraction96/kimi-k3')
    p.add_argument('--model',action='append',choices=DEFAULT_MODELS)
    p.add_argument('--revision',default='main',help='Resolved to an immutable HF commit before loading')
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--max-length',type=int,default=4096)
    p.add_argument('--output',type=Path,default=ROOT/'results/embeddings96')
    p.add_argument('--prepare-only',action='store_true',help='Validate inputs only; no imports/downloads/inference')
    a=p.parse_args()
    if a.batch_size<1 or a.max_length<2:p.error('Positive batch size and max length >= 2 required')
    stories=[json.loads(s) for s in (ROOT/'data/coding/calibration96/input_stories.jsonl').read_text().splitlines()]
    plots=list(csv.DictReader((a.run_dir/'plots.csv').open()))
    codes=[f'S{i:03d}' for i in range(1,97)]
    if [s['code'] for s in stories]!=codes or [s['code'] for s in plots]!=codes:p.error('Need S001–S096 in fixed order')
    if any(s['story_id']!=r['story_id'] for s,r in zip(stories,plots)):p.error('Story IDs differ')
    if a.prepare_only:
        print(json.dumps({'stories':96,'input_types':['plot_text','original_text'],'models':a.model or DEFAULT_MODELS,
            'prefixes':PREFIXES,'network_calls':0},indent=2));return
    try:
        import numpy as np
        import torch
        from transformers import AutoTokenizer,AutoModel
        from huggingface_hub import HfApi
    except ImportError as e:p.exit(2,'Install config/requirements-embeddings.txt first: '+str(e)+'\n')
    if a.device.startswith('cuda') and not torch.cuda.is_available():p.error('CUDA unavailable; select --device cpu explicitly')
    for model_id in a.model or DEFAULT_MODELS:
        # Persist the resolved commit so later commands never silently advance main.
        folder=a.output/model_id.replace('/','__')
        folder.mkdir(parents=True,exist_ok=True)
        pin_file=folder/'model_pin.json'
        if pin_file.exists():
            pin=json.loads(pin_file.read_text());revision=pin['resolved_revision']
            if a.revision!='main' and a.revision!=revision:p.error('Output already pins a different revision')
        else:
            revision=HfApi().model_info(model_id,revision=a.revision).sha
            pin={'model':model_id,'resolved_revision':revision,'requested_revision':a.revision}
            pin_file.write_text(json.dumps(pin,indent=2)+'\n')
        if (folder/'manifest.json').exists():p.error('Embedding outputs already exist; preserve them or use a new --output')
        dtype=torch.float32
        if a.device.startswith('cuda'):
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision,trust_remote_code=False)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        tokenizer.padding_side='right'
        model=AutoModel.from_pretrained(model_id,revision=revision,torch_dtype=dtype,trust_remote_code=False)
        model.eval();model.to(a.device)
        prefix=PREFIXES[model_id]
        lengths={}
        for kind,values in [('plot_text',[r['plot_text'] for r in plots]),('original_text',[s['story'] for s in stories])]:
            texts=[prefix+t for t in values]
            lens=[len(tokenizer(t,truncation=False)['input_ids']) for t in texts]
            if max(lens)>a.max_length:
                p.error(f'{model_id}/{kind}: input exceeds max length; refusing silent truncation')
            lengths[kind]=lens
            vectors=[]
            with torch.inference_mode():
                for start in range(0,96,a.batch_size):
                    batch=tokenizer(texts[start:start+a.batch_size],padding=True,truncation=False,return_tensors='pt')
                    batch={k:v.to(a.device) for k,v in batch.items()}
                    hidden=model(**batch).last_hidden_state
                    last=batch['attention_mask'].sum(dim=1)-1
                    pooled=hidden[torch.arange(hidden.shape[0],device=hidden.device),last]
                    normalized=torch.nn.functional.normalize(pooled.float(),p=2,dim=1)
                    vectors.append(normalized.cpu().numpy())
            embeddings=np.concatenate(vectors)
            if len(embeddings)!=96 or not np.isfinite(embeddings).all():raise RuntimeError('Invalid vectors')
            if not np.allclose(np.linalg.norm(embeddings,axis=1),1,atol=1e-5):raise RuntimeError('Normalization failed')
            np.save(folder/(kind+'.npy'),embeddings)
        (folder/'ids.json').write_text(json.dumps([{'code':s['code'],'story_id':s['story_id']} for s in stories],indent=2))
        versions={n:importlib.metadata.version(n) for n in ['torch','transformers','huggingface-hub','numpy']}
        metadata=dict(**pin,created_at=datetime.now(timezone.utc).isoformat(),dimension=int(embeddings.shape[1]),
            prefix=prefix,pooling='last non-padding token',padding_side='right',normalization='L2',
            max_length=a.max_length,truncated_inputs=0,token_lengths=lengths,device=a.device,dtype=str(dtype),
            versions=versions,plots_sha256=hashlib.sha256((a.run_dir/'plots.csv').read_bytes()).hexdigest(),
            input_stories_sha256=hashlib.sha256((ROOT/'data/coding/calibration96/input_stories.jsonl').read_bytes()).hexdigest(),
            no_human_comparison_or_study_effects_computed=True)
        (folder/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
        del model,tokenizer
        if a.device.startswith('cuda'):torch.cuda.empty_cache()
        print('Saved',folder)

if __name__=='__main__':main()
