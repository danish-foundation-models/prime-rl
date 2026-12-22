"""Compare packed HF Apertus CP4 logits/gradients and fused-head gradients to dense references."""
import copy
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
import prime_rl._compat
from transformers import ApertusConfig, ApertusForCausalLM
from prime_rl.utils.cp import setup_cp_params, shard_for_cp
from prime_rl.trainer.models.layers.ulysses_attn import substitute_hf_ulysses_attn
from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear


def main():
    dist.init_process_group('nccl')
    rank=dist.get_rank(); size=dist.get_world_size()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.manual_seed(4242)
    config=ApertusConfig(vocab_size=256,hidden_size=512,intermediate_size=1024,num_hidden_layers=2,
        num_attention_heads=32,num_key_value_heads=8,max_position_embeddings=131072,
        rope_parameters={'rope_type':'llama3','rope_theta':12000000.0,'factor':16.0,
            'original_max_position_embeddings':8192,'low_freq_factor':1.0,'high_freq_factor':4.0},
        attention_dropout=0.0, use_cache=False)
    config._attn_implementation='flash_attention_2'
    model=ApertusForCausalLM(config).to('cuda',dtype=torch.bfloat16).train()
    initial=copy.deepcopy(model.state_dict())
    x=torch.randint(0,256,(1,512),device='cuda')
    y=torch.randint(0,256,(1,512),device='cuda')
    lens=torch.tensor([37,203,272],device='cuda',dtype=torch.int32)
    pos=torch.cat([torch.arange(n,device='cuda') for n in lens.tolist()])[None]
    mask=(torch.arange(512,device='cuda')%3!=0)[None]
    # Independent forwards make reference attention boundaries explicit.
    parts=[]; offset=0
    for n in lens.tolist():
        parts.append(model(input_ids=x[:,offset:offset+n],position_ids=pos[:,offset:offset+n]).logits)
        offset+=n
    reference=torch.cat(parts,dim=1)
    loss=F.cross_entropy(reference.float().flatten(0,1),y.flatten(),reduction='none')[mask.flatten()].sum()/mask.sum()
    loss.backward()
    grads={n:p.grad.detach().float().clone() for n,p in model.named_parameters()}
    ref_logits=reference.detach().float(); ref_loss=float(loss.detach())
    del parts, reference,loss
    model.zero_grad(set_to_none=True)
    substitute_hf_ulysses_attn(dist.group.WORLD)
    xx,pp=setup_cp_params(x,pos,rank,size,dist.group.WORLD,seq_lens=lens,cp_style='ulysses')
    yy=shard_for_cp(y,rank,size); mm=shard_for_cp(mask,rank,size)
    actual=model(input_ids=xx,position_ids=pp).logits
    loss=F.cross_entropy(actual.float().flatten(0,1),yy.flatten(),reduction='none')[mm.flatten()].sum()/mask.sum()
    loss.backward()
    cp_loss=loss.detach().float().clone(); dist.all_reduce(cp_loss)
    expected=shard_for_cp(ref_logits,rank,size)
    logit_error=float((actual.float()-expected).abs().max())
    rows=[]
    for n,p in model.named_parameters():
        g=p.grad.float(); dist.all_reduce(g)
        r=grads[n]; diff=g-r
        rows.append({'name':n,'max_abs':float(diff.abs().max()),'relative_l2':float(diff.norm()/r.norm().clamp_min(1e-12))})
    # Dense CE reference also checks that fused head does not introduce a second label shift.
    hidden=torch.randn(1,128,512,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    head=FusedOutputLinear(512,256,37,compute_entropy=False).to('cuda',dtype=torch.bfloat16)
    labels=y[:,:128]; m=mask[:,:128]
    dense=F.cross_entropy(F.linear(hidden,head.weight).float().flatten(0,1),labels.flatten(),reduction='none')[m.flatten()].mean()
    dense.backward(); hg=hidden.grad.float().clone(); wg=head.weight.grad.float().clone()
    hidden.grad=None; head.zero_grad(set_to_none=True)
    fused=-head(hidden,labels,torch.ones_like(labels,dtype=torch.float32))['logprobs'][m].mean()
    fused.backward()
    result=dict(cp_size=size,sequence_lengths=lens.tolist(),dtype='bfloat16',reference_loss=ref_loss,cp_loss=float(cp_loss),
        local_max_logit_error=logit_error,parameter_gradient_errors=rows,
        fused=dict(dense_loss=float(dense.detach()),fused_loss=float(fused.detach()),
            hidden_gradient_relative_l2=float((hidden.grad.float()-hg).norm()/hg.norm()),
            weight_gradient_relative_l2=float((head.weight.grad.float()-wg).norm()/wg.norm())))
    out=Path('/scratch/project_465002751/rasmus/artifacts/evaluations/apertus-diagnosis-20260907')
    (out/f'cp-parity-rank-{rank}.json').write_text(json.dumps(result,indent=2)+'\n')
    if rank==0: print(json.dumps(result,indent=2),flush=True)
    assert logit_error<0.05, logit_error
    assert abs(ref_loss-float(cp_loss))<0.01
    assert max(r['relative_l2'] for r in rows)<0.1
    assert result['fused']['hidden_gradient_relative_l2']<0.02
    assert result['fused']['weight_gradient_relative_l2']<0.02
    dist.destroy_process_group()

if __name__=='__main__': main()
