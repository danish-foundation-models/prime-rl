"""Reproduce saved raw vLLM probe continuations with the exported model in Transformers."""
import json, os, zipfile
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

R=Path('/scratch/project_465002751/rasmus'); O=R/'artifacts/evaluations/apertus-diagnosis-20260907'
MODEL=R/'artifacts/models/apertus-8b-2509-qwen35-agentic-apertus-tokens-sft-v5-16n-128k-cp4-bs64-lr3e5-s471-rope16-r1-step-471-eval'
rank=int(os.environ.get('LOCAL_RANK',0)); world=int(os.environ.get('LOCAL_WORLD_SIZE',1))
torch.cuda.set_device(rank); torch.manual_seed(4242)
tok=AutoTokenizer.from_pretrained(MODEL)
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='flash_attention_2').to('cuda').eval()
probes=[json.loads(s) for s in (O/'apertus-diagnosis-final-20260907.jsonl').read_text().splitlines()]
chosen=[]
for task in ['inspect_evals/mmlu_0_shot','apertus_bfcl_category']:
    chosen.extend([p for p in probes if p['task']==task and p['mode']=='raw_off'][:4])
chosen=chosen[rank::world]; wanted={(p['task'],p['id']):p for p in chosen}; samples={}
for family in ['core','bfcl']:
    for path in (R/f'artifacts/evaluations/logs/apertus-comparison-sft471-{family}-20260907').glob('*.eval'):
        with zipfile.ZipFile(path) as z:
            task=json.loads(z.read('header.json'))['eval']['task']
            if not any(k[0]==task for k in wanted): continue
            for name in z.namelist():
                if name.startswith('samples/') and name.endswith('.json'):
                    s=json.loads(z.read(name))
                    if (task,s['id']) in wanted: samples[(task,s['id'])]=s
results=[]
for key,p in wanted.items():
    s=samples[key];messages=[{k:m[k] for k in ['role','content','tool_calls','tool_call_id','name'] if k in m} for m in s['messages'][:-1]]
    tools=None
    if s.get('metadata',{}).get('tools'):
        # Same Inspect schema transformation as the raw probe, without importing Inspect plugins.
        from inspect_evals.bfcl.utils.tool_parsing import create_tool_info_from_dict
        tools=[{'type':'function','function':create_tool_info_from_dict(t).model_dump(exclude_none=True)} for t in s['metadata']['tools']]
    rendered=tok.apply_chat_template(messages,tools=tools,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    x=torch.tensor([tok.encode(rendered,add_special_tokens=False)],device='cuda')
    with torch.inference_mode(): y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=48,do_sample=False,eos_token_id=68,pad_token_id=3)
    ids=y[0,x.shape[1]:].tolist(); hf=tok.decode(ids,skip_special_tokens=False)
    ref=p['response']['choices'][0]['text']; ref_ids=tok.encode(ref,add_special_tokens=False)
    common=0
    for a,b in zip(ids,ref_ids):
        if a!=b: break
        common+=1
    result=dict(task=key[0],id=key[1],hf_text=hf,vllm_text=ref,common_prefix_tokens=common,compared_tokens=min(len(ids),len(ref_ids)))
    results.append(result);print(json.dumps(result,ensure_ascii=False),flush=True)
(O/f'hf-inference-rank-{rank}.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
