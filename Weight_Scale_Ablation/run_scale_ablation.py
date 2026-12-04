"""Five independent W4A16/BF16 scale-only experiments + optional references."""
import argparse, csv, gc, json, math, random, time
from pathlib import Path
import torch
from scale_quant import FACTORS, ScaleQuantizer

MODELS={
 'qwen':('Qwen/Qwen2.5-7B','wikitext2'),
 'mistral':('mistralai/Mistral-7B-v0.3','wikitext2'),
 'gptj':('EleutherAI/gpt-j-6b','wikitext2'),
 'bert-sst2':('textattack/bert-base-uncased-SST-2','sst2'),
 'bert-qnli':('textattack/bert-base-uncased-QNLI','qnli'),
}

def args_parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=MODELS,default='qwen')
    p.add_argument('--model-id',help='Override checkpoint for the selected task family')
    p.add_argument('--revision',default='main')
    p.add_argument('--factors',type=float,nargs='+',choices=FACTORS,default=list(FACTORS))
    p.add_argument('--baseline',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--fp-reference',action='store_true')
    p.add_argument('--device',default='auto')
    p.add_argument('--dtype',choices=['auto','fp16','bf16','fp32'],default='auto')
    p.add_argument('--context',type=int,default=1024)
    p.add_argument('--stride',type=int,default=512)
    p.add_argument('--max-tokens',type=int,default=0,help='0 = full WikiText-2 test')
    p.add_argument('--max-samples',type=int,default=0,help='0 = full GLUE validation')
    p.add_argument('--max-length',type=int,default=128)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--chunk-elements',type=int,default=262144)
    p.add_argument('--include-head',action='store_true',help='Also quantize output/classifier heads; may quantize tied embeddings')
    p.add_argument('--cache-dir',default=None)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--output',default=None)
    return p.parse_args()

def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

@torch.inference_mode()
def eval_ppl(model,ids,device,context,stride):
    n=ids.shape[1]; prev_end=0; count=0; nll=0.
    for begin in range(0,n-1,stride):
        end=min(begin+context,n)
        inputs=ids[:,begin:end].to(device)
        labels=inputs.clone()
        # Mask targets already evaluated. The first token of any window cannot be predicted.
        labels[:,:max(0,prev_end-begin)]=-100
        valid=int((labels[:,1:]!=-100).sum().item())
        if valid:
            loss=model(input_ids=inputs,labels=labels,use_cache=False).loss.float().item()
            if not math.isfinite(loss): raise RuntimeError('Nonfinite evaluation loss')
            nll+=loss*valid; count+=valid
        prev_end=end
        if end==n:break
    if count!=n-1: raise RuntimeError(f'Token coverage error: {count} != {n-1}')
    return {'ppl':math.exp(nll/count),'nll':nll/count,'evaluated_tokens':count}

@torch.inference_mode()
def eval_glue(model,tokenizer,data,task,device,batch_size,max_length):
    correct=0; total=0
    for i in range(0,len(data),batch_size):
        batch=data[i:i+batch_size]
        a,b=(batch['sentence'],None) if task=='sst2' else (batch['question'],batch['sentence'])
        inputs=tokenizer(a,b,padding=True,truncation=True,max_length=max_length,return_tensors='pt').to(device)
        pred=model(**inputs).logits.argmax(-1).cpu()
        correct+=int((pred==torch.tensor(batch['label'])).sum().item());total+=len(pred)
    return {'accuracy_pct':100*correct/total,'correct':correct,'evaluated_samples':total}

def main():
    a=args_parse()
    if not (0<a.stride<a.context) or a.max_tokens==1 or min(a.max_tokens,a.max_samples)<0 or min(a.chunk_elements,a.batch_size,a.max_length)<1:
        raise SystemExit('Invalid lengths: require 0 < stride < context; positive batch/chunk; max-tokens 0 or >=2')
    if len(set(a.factors))!=len(a.factors): raise SystemExit('Duplicate factors')
    if a.offline:
        import os
        os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
    from datasets import load_dataset
    from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForSequenceClassification
    model_id,task=MODELS[a.model]; model_id=a.model_id or model_id
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if a.dtype=='auto': dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type=='cuda' else torch.float32
    else: dtype={'fp16':torch.float16,'bf16':torch.bfloat16,'fp32':torch.float32}[a.dtype]
    torch.manual_seed(0); random.seed(0)
    if device.type=='cuda': torch.backends.cuda.matmul.allow_tf32=False
    out=Path(a.output or f'results/{a.model}_{task}');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.csv').exists(): raise SystemExit(f'{out}/summary.csv exists; choose a new --output to avoid mixing experiments')
    kwargs=dict(cache_dir=a.cache_dir,revision=a.revision,local_files_only=a.offline)
    tokenizer=AutoTokenizer.from_pretrained(model_id,**kwargs)
    if task=='wikitext2':
        data=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='test',cache_dir=a.cache_dir)
        ids=tokenizer('\n\n'.join(data['text']),return_tensors='pt',add_special_tokens=False,verbose=False).input_ids
        if a.max_tokens:ids=ids[:,:a.max_tokens]
        if ids.shape[1]<2:raise ValueError('Too few tokens')
    else:
        data=load_dataset('nyu-mll/glue',task,split='validation',cache_dir=a.cache_dir)
        if a.max_samples:data=data.select(range(min(a.max_samples,len(data))))
    config={**vars(a),'model_id':model_id,'task':task,'resolved_device':str(device),'resolved_dtype':str(dtype),'group_size':32,'subgroup_size':8,'scale_rule':'floor(log2(amax/4))','rounding':'E2M1 RNE','selection':'strict subgroup SSE decrease','torch_version':torch.__version__}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    runs=[]
    if a.fp_reference:runs.append(('FP_reference',None,False))
    if a.baseline:runs.append(('MXFP4_W_only',None,True))
    runs.extend((f'Scale_{factor:g}x',factor,True) for factor in a.factors)
    summary=[]; all_layers=[]
    for label,factor,quant in runs:
        print(f'\n=== {label}: loading original checkpoint ===',flush=True); start=time.monotonic()
        cls=AutoModelForCausalLM if task=='wikitext2' else AutoModelForSequenceClassification
        # Reload for EVERY run. Cached checkpoint files are never changed.
        model=cls.from_pretrained(model_id,torch_dtype=dtype,low_cpu_mem_usage=True,**kwargs).eval().to(device)
        if task=='wikitext2':
            maxpos=getattr(model.config,'max_position_embeddings',None)
            if maxpos and a.context>maxpos:raise ValueError(f'context exceeds model limit {maxpos}')
        row={'method':label,'factor':factor if factor is not None else '', 'ebw':4.375 if factor is not None else (4.25 if quant else ''), 'checkpoint_commit':getattr(model.config,'_commit_hash',None)}
        if quant:
            stat,layers=ScaleQuantizer(device).quantize_linear(model,factor,a.chunk_elements,a.include_head)
            row.update(stat);all_layers.extend({'method':label,'factor':row['factor'],**x} for x in layers)
        print(f'{label}: evaluating...',flush=True)
        metrics=eval_ppl(model,ids,device,a.context,a.stride) if task=='wikitext2' else eval_glue(model,tokenizer,data,task,device,a.batch_size,a.max_length)
        row.update(metrics);row['seconds']=time.monotonic()-start
        summary.append(row)
        base=next((x for x in summary if x['method']=='MXFP4_W_only'),None)
        if base:
            for x in summary:
                if task=='wikitext2':
                    x['ppl_reduction_vs_mxfp4']=base['ppl']-x['ppl'];x['ppl_reduction_pct']=100*(1-x['ppl']/base['ppl'])
                else:x['accuracy_gain_pp']=x['accuracy_pct']-base['accuracy_pct']
        write_csv(out/'summary.csv',summary);write_csv(out/'per_layer.csv',all_layers)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    candidates=[x for x in summary if x['factor']!='']
    metric='ppl' if task=='wikitext2' else 'accuracy_pct'
    ranked=sorted(candidates,key=lambda x:x[metric],reverse=task!='wikitext2')
    write_csv(out/'ranking.csv',[{'rank':i+1,**row} for i,row in enumerate(ranked)])
    print(f'Best tested scale: {ranked[0]["factor"]}x ({metric}={ranked[0][metric]:.6g})')
    from plot_scale import plot
    plot(out)

if __name__=='__main__':main()
