#!/usr/bin/env python3
"""Probe full real candidates against existing endpoints; never authorize admission."""
from __future__ import annotations
import argparse, asyncio, hashlib, importlib.util, json, sys, time
from pathlib import Path
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--url',action='append',default=[]);p.add_argument('--served-model',default='dfm10-quality-qwen38-27b');p.add_argument('--generation-config',type=Path);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(a.runtime))
    spec=importlib.util.spec_from_file_location('layout_reviewer',a.runtime/'review_dfm10_candidates.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    tok=mod.AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    kw={'enable_thinking':True,'reasoning_effort':'xhigh','preserve_thinking':True}
    rows=[json.loads(s) for s in a.input.read_text().splitlines() if s.strip()]
    lengths=[]
    for row in rows:
        n=mod.token_length(tok.apply_chat_template(mod.candidate_payload(row),tokenize=True,add_generation_prompt=True,**kw))
        if n+32768>262144:raise RuntimeError('Untruncated real candidate does not fit native context: '+row['id'])
        lengths.append({'id':row['id'],'candidate_hash':mod.digest(row),'prompt_tokens':n,'reserved_output_tokens':32768})
    record={'scope':'layout_only_real_candidate_probe; outputs excluded from campaign inventory and quality approval','input':str(a.input),'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'runtime':str(a.runtime),'reviewer_sha256':hashlib.sha256((a.runtime/'review_dfm10_candidates.py').read_bytes()).hexdigest(),'model':str(a.model),'template_kwargs':kw,'max_model_len':262144,'max_tokens':32768,'rows':lengths,'urls':a.url,'generation_config_sha256':hashlib.sha256(a.generation_config.read_bytes()).hexdigest() if a.generation_config else None,'training_admitted':False}
    target=a.output/'input-check.json'
    if target.exists() and json.loads(target.read_text())!=record:raise RuntimeError('Immutable probe specification changed; use another output directory')
    target.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)
    if a.dry_run:return
    if len(a.url)!=len(rows):raise RuntimeError('Provide one existing endpoint per real candidate')
    async def one(index,row,url):
        kwargs=dict(generation_config=a.generation_config,root=a.root,output=a.output/f'endpoint-{index}',tokenizer=str(a.model),max_tokens=32768,structured_output=True,model=a.served_model,calibration=a.root/'calibration-v3.jsonl',max_model_len=262144,shard_index=0,shard_count=1,input_dir=a.input.parent,pilot_max_rows=None,judge_id='qwen38-layout-only',concurrency=1,url=url)
        reviewer=mod.Reviewer(SimpleNamespace(**kwargs));started=time.monotonic()
        try:
            if reviewer.generation['chat_template_kwargs']!=kw:raise RuntimeError('Probe reviewer template settings mismatch')
            import aiohttp
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
                async with session.get(url+'/models') as response:
                    response.raise_for_status();models=(await response.json())['data']
                served=next((m for m in models if m.get('id')==a.served_model),None)
                if served is None or served.get('max_model_len',0)<262144:
                    raise RuntimeError('Existing endpoint does not expose native262K model context')
                await reviewer.review(session,row)
            val=reviewer.db.execute('SELECT response,state FROM reviews WHERE id=?',(row['id'],)).fetchone()
            if val is None:raise RuntimeError('Probe returned without durable judgment')
            response=json.loads(val[0]);state=val[1]
            actual=response['response'].get('usage',{}).get('prompt_tokens')
            if state not in {'accept','reject','uncertain'}:
                raise RuntimeError('Layout probe has unresolved technical state: '+state)
            if actual != lengths[index]['prompt_tokens']:
                raise RuntimeError('Actual served prompt length differs from full pinned template rendering')
            return {'id':row['id'],'endpoint':url,'state':state,'actual_prompt_tokens':actual,'served_max_model_len':served['max_model_len'],'elapsed_seconds':time.monotonic()-started,'response_database':str(reviewer.out/'reviews.sqlite'),'training_admitted':False}
        finally:
            reviewer.handle.close();reviewer.events.close();reviewer.db.close()
            if getattr(reviewer,'output_lock',None):reviewer.output_lock.close()
    async def run():return await asyncio.gather(*(one(i,row,url) for i,(row,url) in enumerate(zip(rows,a.url))))
    result=asyncio.run(run());(a.output/'results.json').write_text(json.dumps({'scope':record['scope'],'results':result,'training_admitted':False},indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
