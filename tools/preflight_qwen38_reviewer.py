#!/usr/bin/env python3
"""Verify original Qwen3.8 BF16 shards and exact native xhigh gold rendering."""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, struct, sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);p.add_argument('--gold',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--max-context',type=int,default=65536);p.add_argument('--max-output',type=int,default=32768);a=p.parse_args()
    config=json.loads((a.model/'config.json').read_text())
    assert a.model.name=='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
    assert config['architectures']==['Qwen3_5ForConditionalGeneration']
    assert config['text_config']['dtype']=='bfloat16' and not config.get('quantization_config')
    out=a.runtime.parent;meta=json.loads((out/'hf-model-metadata.json').read_text());done=json.loads((out/'staging/COMPLETE.json').read_text())
    assert done['repo_id']==meta['id']=='Qwen/Qwen3.8-27B'
    assert done['revision']==meta['sha']==a.model.name
    assert done['all_index_shards_size_and_sha256_verified'] is True
    assert done['verified_ledger_sha256']==sha(out/'staging/verified-files.jsonl')
    assert done['spec_sha256']==sha(out/'staging/spec.json')
    expected={x['rfilename']:x for x in meta['siblings']}
    for name,item in done['files'].items():
        path=Path(item['path']);st=path.stat()
        assert st.st_size==item['bytes']==expected[name]['size']
        assert st.st_mtime_ns==item['mtime_ns'] and str(path.resolve())==item['resolved_blob']
        if expected[name].get('lfs'):assert item['sha256']==expected[name]['lfs']['sha256']
    mapping=json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map'];names=sorted(set(mapping.values()))
    assert len(names)==18 and set(names)=={n for n in done['files'] if n.endswith('.safetensors')}
    dtypes=collections.Counter();files=[]
    for name in names:
        path=a.model/name
        with path.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0];assert 0<n<32*1024*1024;header=json.loads(f.read(n))
        for tensor,item in header.items():
            if tensor!='__metadata__':dtypes[item['dtype']]+=1
        files.append({'file':name,'bytes':path.stat().st_size,'sha256':done['files'][name]['sha256']})
    assert not(set(dtypes)-{'BF16','F32','I64'}) and dtypes['BF16']>0
    from vllm.transformers_utils.config import get_config
    native=get_config(str(a.model),trust_remote_code=False)
    assert native.model_type=='qwen3_5' and native.text_config.num_hidden_layers==64
    sys.path.insert(0,str(a.runtime));spec=importlib.util.spec_from_file_location('pilot_reviewer',a.runtime/'review_dfm10_candidates.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    tok=mod.AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    kw=mod.CHAT_TEMPLATE_KWARGS;assert kw=={'enable_thinking':True,'reasoning_effort':'xhigh','preserve_thinking':True}
    suites=[]
    for path in a.gold:
        rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()];assert len({r['id'] for r in rows})==len(rows)
        rendered=[tok.apply_chat_template(mod.candidate_payload(r),tokenize=False,add_generation_prompt=True,**kw) for r in rows]
        assert all('Reasoning effort is set to xhigh.' in r for r in rendered)
        lengths=[mod.token_length(tok.apply_chat_template(mod.candidate_payload(r),tokenize=True,add_generation_prompt=True,**kw)) for r in rows]
        assert max(lengths)+a.max_output<=a.max_context
        suites.append({'path':str(path),'sha256':sha(path),'rows':len(rows),'labels':dict(collections.Counter(r['expected'] for r in rows)),'max_prompt_tokens':max(lengths),'rendered_prompts':[{'id':r['id'],'sha256':hashlib.sha256(s.encode()).hexdigest(),'prompt_tokens':n} for r,s,n in zip(rows,rendered,lengths)]})
    proof=tok.apply_chat_template([{'role':'user','content':'Return the word OK.'}],tokenize=False,add_generation_prompt=True,**kw)
    low=tok.apply_chat_template([{'role':'user','content':'Return the word OK.'}],tokenize=False,add_generation_prompt=True,**{**kw,'reasoning_effort':'low'})
    assert proof!=low and 'Reasoning effort is set to low.' in low
    registry=Path('/opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/registry.py')
    assert 'Qwen3_5ForConditionalGeneration' in registry.read_text()
    report={'model_path':str(a.model),'revision':a.model.name,'native_config_class':type(native).__name__,'weight_shards':len(names),'weight_bytes':sum(x['bytes'] for x in files),'tensor_dtypes':dict(dtypes),'weight_files':files,'metadata_hashes':{n:sha(a.model/n) for n in ['config.json','tokenizer_config.json','tokenizer.json','generation_config.json','model.safetensors.index.json','chat_template.jinja']},'template_kwargs':kw,'xhigh_rendering_proof':proof,'template_low_control_different':True,'gold':suites,'runtime_artifacts':{str(q):sha(q) for q in [Path(__file__),a.runtime/'review_dfm10_candidates.py',a.runtime/'dfm10_candidate_common.py',registry]},'max_context':a.max_context,'max_output':a.max_output,'training_admitted':False,'scope':'unchanged72_gold_only_diagnostic'}
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['revision','weight_shards','weight_bytes','tensor_dtypes','native_config_class','template_kwargs']},indent=2),flush=True)


if __name__=='__main__':main()
