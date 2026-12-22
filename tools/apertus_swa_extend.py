"""Train a fresh twelve-global Apertus student with broader, disjoint evaluation."""
import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import random
import time


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'train', 'export'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--steps', type=int, default=256)
    p.add_argument('--align-steps', type=int, default=32)
    p.add_argument('--align-lr', type=float, default=1e-5)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--generation-diagnostics', action='store_true', help='Optional diagnostic only; disabled for pre-SFT selection')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path)
    return p


def prepare(a):
    import pyarrow as pa
    import torch
    from transformers import AutoTokenizer
    root=a.root
    old=json.loads((a.pilot/'data-manifest.json').read_text())
    seen={r['group'] for split in ['train','validation'] for r in old[split]}
    shards=sorted(a.data.glob('chunk_*/data-*.arrow'))
    chunks=sorted({p.parent for p in shards})
    rng=random.Random(20260913)
    rng.shuffle(chunks)
    need=1088
    quota=math.ceil(need/len(chunks))+1
    natural=[]
    for chunk in chunks:
        count=0
        for shard in sorted(chunk.glob('data-*.arrow')):
            with pa.memory_map(str(shard),'r') as stream:
                for bi,batch in enumerate(pa.ipc.open_stream(stream)):
                    order=list(range(batch.num_rows));rng.shuffle(order)
                    for ri in order:
                        lens=batch.column(batch.schema.get_field_index('seq_lens'))[ri].as_py()
                        offset=0
                        for si,length in enumerate(lens):
                            if length>=65537:
                                array=batch.column(batch.schema.get_field_index('input_ids'))[ri].values
                                ids=torch.tensor(array.slice(offset,65537).to_numpy().copy(),dtype=torch.int32)
                                group=hashlib.sha256(json.dumps(ids[:8192].tolist()).encode()).hexdigest()
                                if group not in seen:
                                    seen.add(group);count+=1
                                    natural.append(dict(input_ids=ids,group=group,kind='natural',source=str(shard),batch=bi,row=ri,segment=si,offset=offset))
                            offset+=length
                            if count>=quota:break
                        if count>=quota:break
                    if count>=quota:break
            if count>=quota:break
    assert len(natural)>=need, f'Need {need} fresh long groups, found {len(natural)}'
    rng.shuffle(natural);natural=natural[:need]
    assert len({Path(r['source']).parent for r in natural})>=32
    train=natural[:1024];validation=natural[1024:]
    tok=AutoTokenizer.from_pretrained(a.pilot/'models/teacher',local_files_only=True)
    for split,rows,start in [('train',train,9100000),('validation',validation,9200000)]:
        synthetic=[]
        for i,parent in enumerate(list(rows)):
            seed=start+i;rr=random.Random(seed)
            n=1 if i%2==0 else 2
            values=[f'{rr.randrange(10**8):08d}' for _ in range(n)]
            keys=[f'target_{rr.getrandbits(48):012x}' for _ in range(n)]
            depth=rr.uniform(.05,.95) if split=='train' else [.05,.25,.5,.75,.95][(i//2)%5]
            depths=[depth] if n==1 else [depth,1-depth]
            records=[tok.encode(f'\n[verified_record {k} = {v}]\n',add_special_tokens=False) for k,v in zip(keys,values)]
            question=tok.encode('\nReturn the verified_record value'+('s' if n==2 else '')+' for '+', '.join(keys)+', in that order. Output only the value'+('s, separated by a comma' if n==2 else '')+'.\nAnswer:',add_special_tokens=False)
            answer=tok.encode(' '+', '.join(values),add_special_tokens=False)
            synthetic.append(dict(input_ids=parent['input_ids'],group=f'recall-{seed}',parent_group=parent['group'],kind='recall',seed=seed,records=records,depths=depths,question=question,answer=answer,values=values,variant=f'{n}-record'))
        rows.extend(synthetic)
    rng.shuffle(train)
    payload={'train':train,'validation':validation}
    groups=[{r.get('parent_group',r['group']) for r in payload[s]} for s in ['train','validation']]
    assert not groups[0]&groups[1]
    for split in payload:
        for row in payload[split]:
            for length in [8192,16384,32768,65536]:
                ids,answers=materialize(row,length)
                assert len(ids)==length+1
                if answers:assert ids[answers[0]+1:].tolist()==row['answer']
    with (root/'data.pt').open('xb') as f:torch.save(payload,f)
    manifest={s:[{k:v for k,v in r.items() if k!='input_ids'}|{'ids_sha256':hashlib.sha256(r['input_ids'].numpy().tobytes()).hexdigest()} for r in rows] for s,rows in payload.items()}
    manifest['notes']=['1024 natural training groups and 64 natural validation groups sampled across packed v7 chunks; packed shard provenance, not upstream dataset labels.', 'One retrieval variant per natural parent, sharing its split; single/two-record queries with varied insertion depths.', 'All old pilot prefix groups excluded. Prefix hashes are not semantic deduplication.', 'Validation held out from distillation, not necessarily original pretraining or later SFT.']
    (root/'data-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (root/'models').symlink_to((a.pilot/'models').resolve())
    (root/'DATA_READY').write_text(json.dumps({'train':len(train),'validation':len(validation),'chunks':len({Path(r['source']).parent for r in natural})})+'\n')
    print((root/'DATA_READY').read_text(),flush=True)


def materialize(row,length):
    import torch
    if row['kind']=='natural':return row['input_ids'][:length+1],[]
    tail=row['question']+row['answer']
    filler_n=length+1-len(tail)-sum(map(len,row['records']))
    assert filler_n>0
    pieces=[];prev=0
    for pos,record in sorted((int(d*filler_n),r) for d,r in zip(row['depths'],row['records'])):
        pieces.extend([row['input_ids'][prev:pos],torch.tensor(record,dtype=torch.int32)])
        prev=pos
    pieces.extend([row['input_ids'][prev:filler_n],torch.tensor(tail,dtype=torch.int32)])
    return torch.cat(pieces),list(range(length-len(row['answer']),length))


def example(row,length,seed):
    import torch
    ids,answer=materialize(row,length)
    rng=random.Random(seed)
    pos=sorted(set(rng.sample(range(length),64)+rng.sample(range(3*length//4,length),64)+answer))
    return ids.long().cuda()[None],torch.tensor(pos,device='cuda'),pos,answer


def train(a):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    import prime_rl._compat
    from prime_rl.configs.trainer import ModelConfig
    from prime_rl.trainer.parallel_dims import get_parallel_dims
    from prime_rl.trainer.utils import setup_torch_distributed,clip_grad_norm_
    from prime_rl.trainer.world import get_world
    from prime_rl.utils.logger import setup_logger
    import prime_rl.trainer.model as native
    from apertus_buffers import can_reinit_apertus_buffers
    from apertus_swa_distill import build_model
    from transformers import AutoTokenizer
    original=native.can_reinit_empty_buffers
    native.can_reinit_empty_buffers=lambda m:can_reinit_apertus_buffers(m) or original(m)
    setup_logger('INFO');setup_torch_distributed(timeout=timedelta(minutes=20));torch.set_num_threads(2)
    torch.manual_seed(20260913);torch.set_float32_matmul_precision('highest')
    world=get_world();assert world.world_size==8
    dims=get_parallel_dims(ModelConfig(name=str(a.root/'models/teacher'),cp=1,ep=1),32768)
    out=a.root/('smoke' if a.smoke else 'continued')
    if world.is_master:
        out.mkdir(exist_ok=False)
        (out/'arguments.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2)+'\n')
    dist.barrier()
    data=torch.load(a.root/'data.pt',map_location='cpu',weights_only=True)
    tok=AutoTokenizer.from_pretrained(a.root/'models/teacher',local_files_only=True)
    teacher,_=build_model(a.root/'models/teacher',dims,'all',True);teacher.eval()
    assert a.checkpoint is None, 'Training must start from the original initialization; --checkpoint is export-only'
    student,config=build_model(a.root/'models/uniform12',dims,'ffn',True)
    assert all(p.dtype==torch.float32 for p in student.parameters())
    phase='initial'
    optimizer=None
    log=(out/f'rank-{world.rank}.jsonl').open('x',buffering=1)
    def emit(row):
        log.write(json.dumps(row)+'\n')
        if world.is_master:print(json.dumps(row),flush=True)
    def evaluate(step,full=True):
        student.eval()
        lengths=[8192,16384,32768,65536] if full and not a.smoke else [16384]
        rows=data['validation'] if full and not a.smoke else data['validation'][:4]+data['validation'][64:68]
        for length in lengths:
            for i in range(world.rank,len(rows),world.world_size):
                row=rows[i];ids,idx,pos,answers=example(row,length,99000+i)
                with torch.no_grad():
                    tl=teacher(ids[:,:length],idx)['logits'].log_softmax(-1)
                    sl=student(ids[:,:length],idx)['logits'].log_softmax(-1)
                    kl=(tl.exp()*(tl-sl)).sum(-1)[0]
                    labels=ids[0,idx+1,None]
                    snll=-sl[0].gather(-1,labels)[:,0];tnll=-tl[0].gather(-1,labels)[:,0]
                for bucket,keep in [('all',list(range(len(pos)))),('late',[j for j,p in enumerate(pos) if p>=3*length//4]),('answer',[j for j,p in enumerate(pos) if p in answers])]:
                    if keep:
                        emit(dict(event='validation',panel='full' if full else 'calibration',phase=phase,step=step,length=length,group=row['group'],kind=row['kind'],variant=row.get('variant'),depths=row.get('depths'),bucket=bucket,kl=kl[keep].mean().item(),nll=snll[keep].mean().item(),teacher_nll=tnll[keep].mean().item(),positions=len(keep)))
                del tl,sl,kl,snll,tnll,ids,idx
        dist.barrier();student.train()
    def generate_eval(step):
        student.eval()
        model_eos=student.config.eos_token_id
        eos_ids=set(model_eos if isinstance(model_eos,list) else [model_eos]) | {tok.eos_token_id}
        rows=[r for r in data['validation'] if r['kind']=='recall']
        if a.smoke:rows=rows[:8]
        lengths=[8192] if a.smoke else [8192,32768,65504]
        for length in lengths:
            for i in range(world.rank,len(rows),world.world_size):
                row=rows[i];cpu_ids,_=materialize(row,length)
                prefix=cpu_ids[:-len(row['answer'])].long().cuda()[None]
                for name,model in ([('teacher',teacher),('student',student)] if step==0 else [('student',student)]):
                    ids=prefix;generated=[];done=False
                    with torch.no_grad():
                        # FSDP ranks must call the same model equally often.
                        for _ in range(20):
                            idx=torch.tensor([ids.shape[1]-1],device='cuda')
                            token=model(ids,idx)['logits'][0,-1].argmax().item()
                            if not done:
                                generated.append(token)
                                text=tok.decode(generated,skip_special_tokens=True)
                                done=token in eos_ids or '\n' in text.lstrip()
                            ids=torch.cat([ids,torch.tensor([[token]],device='cuda')],dim=1)
                            finished=torch.tensor(int(done),device='cuda')
                            dist.all_reduce(finished,op=dist.ReduceOp.MIN)
                            if finished.item():break
                    prediction=text.strip().splitlines()[0] if text.strip() else ''
                    normalized=''.join(prediction.split()).rstrip('.')
                    emit(dict(event='generation',phase=phase,step=step,model=name,length=length,group=row['group'],variant=row['variant'],depths=row['depths'],expected=row['values'],completion=text,generated_ids=generated,truncated=not done,exact_match=normalized==','.join(row['values'])))
        dist.barrier();student.train()
    def save(step):
        destination=out/('aligned' if phase=='align' else f'step-{step:06d}')
        dcp.save({'model':student.state_dict(),'optimizer':optimizer.state_dict()},checkpoint_id=str(destination))
        dist.barrier()
        if world.is_master:(destination/'COMMITTED').write_text(json.dumps({'step':step,'phase':phase,'initialization':str(a.root/'models/uniform12'),'optimizer':'fresh AdamW per alignment/KL stage'})+'\n')
    evaluate(0)
    if a.generation_diagnostics:generate_eval(0)
    for phase,steps in [('align',2 if a.smoke else a.align_steps),('kl',2 if a.smoke else a.steps)]:
        if phase=='kl':
            import gc
            del optimizer,student
            gc.collect();torch.cuda.empty_cache()
            student,config=build_model(a.root/'models/uniform12',dims,'none',False)
            dcp.load({'model':student.state_dict()},checkpoint_id=str(out/'aligned'))
            assert all(p.dtype==torch.float32 for p in student.parameters())
            evaluate(0,full=False)
        stage_lr=a.align_lr if phase=='align' else a.lr
        optimizer=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=stage_lr,betas=(.9,.95),weight_decay=0.,foreach=False)
        processed=0
        for step in range(steps):
            start=time.monotonic()
            lengths=[16384,32768] if a.smoke or phase=='align' else [8192,16384,32768,32768]
            length=lengths[step%len(lengths)]
            row=data['train'][(step*8+world.rank)%len(data['train'])]
            ids,idx,_,_=example(row,length,step*8+world.rank)
            lr=stage_lr if a.smoke or phase=='align' else stage_lr*min(1.,(step+1)/8)
            for group in optimizer.param_groups:group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():target=teacher(ids[:,:length],idx,with_logits=phase=='kl')
            pred=student(ids[:,:length],idx,with_logits=phase=='kl')
            if phase=='align':
                loss=sum((x.float()-y.float()).square().mean()/y.float().square().mean().clamp_min(1e-6) for x,y in zip(pred['alignment'],target['alignment'],strict=True))/32
                loss=loss+0.*pred['backward_anchor']
            else:
                tl=target['logits'].log_softmax(-1);sl=pred['logits'].log_softmax(-1)
                loss=(tl.exp()*(tl-sl)).sum(-1).mean()
                del tl,sl
            assert torch.isfinite(loss)
            loss.backward();grad=clip_grad_norm_(None,student,1.,False)
            assert torch.isfinite(grad) and grad.item()>0
            optimizer.step();processed+=8*length
            stats=torch.tensor([loss.item(),grad.item()],device='cuda');dist.all_reduce(stats);stats/=8
            emit(dict(event='train',phase=phase,step=step+1,length=length,loss=stats[0].item(),grad_norm=stats[1].item(),lr=lr,processed_tokens=processed,seconds=time.monotonic()-start,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30))
            del ids,idx,target,pred,loss,grad
            if phase=='kl' and (step+1)%64==0 and step+1<steps:
                save(step+1);evaluate(step+1,full=False)
        if phase=='align':
            evaluate(steps,full=False);save(steps)
        else:
            evaluate(steps)
            if a.generation_diagnostics:generate_eval(steps)
            save(steps)
    if world.is_master:(out/'COMPLETE').write_text('Fresh alignment, KL training, and held-out evaluation completed\n')
    log.close();dist.destroy_process_group()


def export(a):
    import torch
    import torch.distributed.checkpoint as dcp
    from transformers import AutoTokenizer
    from prime_rl.trainer.apertus import ApertusForCausalLM
    from transformers.models.apertus.configuration_apertus import ApertusConfig
    from apertus_buffers import normalize_apertus_parameter_dtype
    assert a.checkpoint and (a.checkpoint/'COMMITTED').exists() and a.output
    assert not a.output.exists()
    config=ApertusConfig.from_pretrained(a.pilot/'models/uniform12')
    config._attn_implementation='eager'
    with torch.device('meta'):model=ApertusForCausalLM._from_config(config,dtype=torch.float32)
    normalize_apertus_parameter_dtype(model,torch.float32)
    model.to_empty(device='cpu')
    # All persistent buffers are loaded by DCP; rebuild the nonpersistent RoPE.
    from transformers.models.apertus.modeling_apertus import ApertusRotaryEmbedding
    model.model.rotary_emb=ApertusRotaryEmbedding(config=config)
    dcp.load({'model':model.state_dict()},checkpoint_id=str(a.checkpoint))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    model.to(dtype=torch.bfloat16)
    model.config.architectures=['ApertusForCausalLM'];model.config.use_cache=True
    model.save_pretrained(a.output,max_shard_size='4GB',safe_serialization=True)
    AutoTokenizer.from_pretrained(a.pilot/'models/uniform12',local_files_only=True).save_pretrained(a.output)
    (a.output/'EXPORT_COMPLETE').write_text(json.dumps({'checkpoint':str(a.checkpoint),'rope':'native 64K','layout':'uniform12','dtype':'bfloat16'})+'\n')


if __name__=='__main__':
    args=parser().parse_args()
    {'prepare':prepare,'train':train,'export':export}[args.mode](args)
