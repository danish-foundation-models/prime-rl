"""Small Apertus attention-alignment + forward-KL pilot using PRIME-RL FSDP."""
import argparse
from collections import defaultdict
from datetime import timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time
import types


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "train"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--layout", choices=["all_swa", "uniform8", "uniform12"], default="all_swa")
    p.add_argument("--align-steps", type=int, default=8)
    p.add_argument("--kl-steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--smoke", action="store_true")
    return p


def prepare(args):
    import pyarrow as pa
    import torch
    from transformers import AutoTokenizer

    args.root.mkdir(parents=True, exist_ok=True)
    natural, groups = [], set()
    for shard in sorted(args.data.glob("chunk_*/data-*.arrow")):
        with pa.memory_map(str(shard), "r") as stream:
            for batch_id, batch in enumerate(pa.ipc.open_stream(stream)):
                for row_id in range(batch.num_rows):
                    lens = batch.column(batch.schema.get_field_index("seq_lens"))[row_id].as_py()
                    offset = 0
                    ids = None
                    for segment, length in enumerate(lens):
                        if length >= 65537:
                            if ids is None:
                                ids = batch.column(batch.schema.get_field_index("input_ids"))[row_id].as_py()
                            tokens = ids[offset:offset+65537]
                            # Group identical 8K prefixes together to keep common
                            # prompt/reasoning variants out of opposite splits.
                            group = hashlib.sha256(json.dumps(tokens[:8192]).encode()).hexdigest()
                            if group not in groups:
                                groups.add(group)
                                natural.append({"input_ids": torch.tensor(tokens, dtype=torch.int32),
                                                "group": group, "kind": "natural",
                                                "source": str(shard), "batch": batch_id,
                                                "row": row_id, "segment": segment, "offset": offset})
                        offset += length
                        if len(natural) >= 144:
                            break
                    if len(natural) >= 144:
                        break
                if len(natural) >= 144:
                    break
        if len(natural) >= 144:
            break
    if len(natural) < 144:
        raise RuntimeError(f"Only found {len(natural)} distinct long document groups")
    random.Random(20260912).shuffle(natural)
    train, validation = natural[:128], natural[128:]
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    synthetic = []
    for i in range(144):
        seed = 880000 + i
        rng = random.Random(seed)
        entries = [(f"key_{j:06d}", f"{rng.randrange(10**8):08d}") for j in range(16000)]
        text = "Read these records and complete the requested value.\n" + "\n".join(f"{k}: {v}" for k,v in entries)
        filler = tok.encode(text, add_special_tokens=False)[:65537]
        key, value = entries[rng.randrange(8, 160)]
        question = tok.encode(f"\nThe value for {key} is", add_special_tokens=False)
        answer = tok.encode(" "+value, add_special_tokens=False)
        synthetic.append({"input_ids": torch.tensor(filler, dtype=torch.int32), "kind": "recall",
                          "question": question, "answer": answer, "group": f"synthetic-{seed}", "seed": seed})
    train += synthetic[:128]
    validation += synthetic[128:]
    random.Random(31245).shuffle(train)
    assert not {r["group"] for r in train} & {r["group"] for r in validation}
    payload = {"train": train, "validation": validation}
    with (args.root / "data.pt").open("xb") as f:
        torch.save(payload, f)
    manifest = {split: [{k:v for k,v in row.items() if k != "input_ids"} |
                        {"ids_sha256": hashlib.sha256(row["input_ids"].numpy().tobytes()).hexdigest()}
                        for row in rows] for split, rows in payload.items()}
    manifest["notes"] = ["Gigatoken IDs and document boundaries reused for natural documents.",
                         "Synthetic train/validation use different seeds; all recall variants are calibration tasks.",
                         "Prefix grouping is not a general semantic deduplication guarantee.",
                         "Validation is held out from this pilot, not necessarily from original pretraining/SFT corpora."]
    (args.root / "data-manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    base = json.loads((args.model / "config.json").read_text())
    assert base["max_position_embeddings"] == 65536 and base["rope_scaling"]["factor"] == 8
    for layout in ["teacher", "all_swa", "uniform8", "uniform12"]:
        path = args.root / "models" / layout
        path.mkdir(parents=True, exist_ok=False)
        full = (list(range(32)) if layout == "teacher" else list(range(3,32,4)) if layout == "uniform8"
                else [round(i*31/11) for i in range(12)] if layout == "uniform12" else [])
        config = dict(base, layer_types=["full_attention" if i in full else "sliding_attention" for i in range(32)],
                      sliding_window=None if layout == "teacher" else 8192,
                      prefix_sink_tokens=0 if layout == "teacher" else 4, use_cache=False)
        (path / "config.json").write_text(json.dumps(config, indent=2)+"\n")
        for source in args.model.iterdir():
            if source.is_file() and source.name != "config.json":
                (path / source.name).symlink_to(source.resolve())
    print("DATA_READY", len(train), len(validation), flush=True)


def example(row, length, seed):
    import torch
    if row["kind"] == "recall":
        tail = row["question"] + row["answer"]
        ids = torch.cat([row["input_ids"][:length+1-len(tail)], torch.tensor(tail, dtype=torch.int32)])
        answer = list(range(length-len(row["answer"]), length))
    else:
        ids = row["input_ids"][:length+1]
        answer = []
    assert ids.numel() == length+1
    rng = random.Random(seed)
    positions = sorted(set(rng.sample(range(length), 64) + rng.sample(range(3*length//4, length), 64) + answer))
    return ids.long().cuda()[None], torch.tensor(positions, device="cuda"), positions, answer


def build_model(path, dims, freeze, align):
    import torch
    from prime_rl.configs.trainer import ModelConfig
    import prime_rl.trainer.model as native

    config = ModelConfig(name=str(path), impl="hf", attn="flash_attention_2", compile=None,
                         ac=None if freeze == "all" else {"mode": "full", "freq": 1},
                         ac_offloading=None, optim_cpu_offload=False, ep=1, cp=1,
                         fused_lm_head_token_chunk_size="disabled")
    assert config.optimization_dtype == config.reduce_dtype == "float32"
    original = native.configure_trainable_parameters

    def configure(model, cfg):
        from apertus_buffers import normalize_apertus_parameter_dtype
        normalize_apertus_parameter_dtype(model, native.DTYPE_MAP[cfg.optimization_dtype])
        result = original(model, cfg)
        if freeze == "all":
            model.requires_grad_(False)
        elif freeze == "ffn":
            for name, param in model.named_parameters():
                param.requires_grad_(".self_attn." in name)
        return result

    native.configure_trainable_parameters = configure
    try:
        model = native.setup_model(config, dims)
    finally:
        native.configure_trainable_parameters = original
    if freeze == "all":
        assert not any(p.requires_grad for p in model.parameters())
    model._align_outputs = {}
    model._align_enabled = align
    model._collect_alignment = False

    if align:
        for i, layer in enumerate(model.model.layers):
            def collect(module, inputs, output, layer_idx=i):
                # Recompute the same operations for checkpoint determinism,
                # but retain tensors only from the original forward.
                sampled = output[0][:, model._sample_positions, :]
                if model._collect_alignment:
                    model._align_outputs[layer_idx] = sampled
            layer.self_attn.register_forward_hook(collect)

    def selected_forward(self, input_ids, sample_positions, with_logits=True):
        self._sample_positions = sample_positions
        self._align_outputs = {}
        self._collect_alignment = self._align_enabled
        hidden = self.model(input_ids=input_ids, use_cache=False).last_hidden_state
        self._collect_alignment = False
        alignment = tuple(self._align_outputs[i] for i in range(32)) if self._align_enabled else ()
        self._align_outputs = {}
        # The final norm and head share an FSDP group: both must run.
        head_input = hidden[:, sample_positions] if with_logits else hidden[:, :1]
        projected = self.lm_head(head_input)["logits"].float()
        logits = projected if with_logits else None
        # Keep auxiliary losses connected through every FSDP output boundary.
        # Zero gradients on this path still trigger pre-backward unsharding.
        return {"logits": logits, "backward_anchor": projected.mean(),
                "alignment": alignment}

    model.forward = types.MethodType(selected_forward, model)
    return model, config


def train(args):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    import torch.nn.functional as F
    import prime_rl._compat
    from prime_rl.configs.trainer import ModelConfig
    from prime_rl.trainer.parallel_dims import get_parallel_dims
    from prime_rl.trainer.utils import setup_torch_distributed, clip_grad_norm_
    from prime_rl.trainer.world import get_world
    from prime_rl.utils.logger import setup_logger

    # Local override keeps the live SFT runtime checkout unchanged.
    import prime_rl.trainer.model as native
    from apertus_buffers import can_reinit_apertus_buffers
    original_buffer_check = native.can_reinit_empty_buffers
    native.can_reinit_empty_buffers = lambda model: can_reinit_apertus_buffers(model) or original_buffer_check(model)

    setup_logger("INFO")
    setup_torch_distributed(timeout=timedelta(minutes=20))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(20260912)
    world = get_world()
    dims = get_parallel_dims(ModelConfig(name=str(args.model), cp=1, ep=1), 32768)
    data = torch.load(args.root / "data.pt", map_location="cpu", weights_only=True)
    out = args.root / (args.layout + ("-smoke" if args.smoke else ""))
    if world.is_master:
        out.mkdir(exist_ok=False)
        (out / "arguments.json").write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2)+"\n")
    dist.barrier()
    teacher, _ = build_model(args.root / "models/teacher", dims, "all", True)
    assert world.world_size == 8, "Pilot validation schedule requires exactly eight ranks"
    teacher.eval()
    log = (out / f"rank-{world.rank}.jsonl").open("x", buffering=1)

    def emit(row):
        log.write(json.dumps(row)+"\n")
        if world.is_master:
            print(json.dumps(row), flush=True)

    def evaluate(student, stage, step):
        student.eval()
        lengths = [16384] if args.smoke else [16384,32768,65536]
        # Eight independent held-out groups, half natural / half recall.
        chosen = data["validation"][:4] + data["validation"][16:20]
        for length in lengths:
            for index in range(world.rank, len(chosen), world.world_size):
                row = chosen[index]
                ids, idx, pos, answers = example(row,length,66101+index)
                with torch.no_grad():
                    target = teacher(ids[:,:length], idx)["logits"].log_softmax(-1)
                    pred = student(ids[:,:length], idx)["logits"].log_softmax(-1)
                    kl = (target.exp()*(target-pred)).sum(-1)[0]
                    nll = -pred[0].gather(-1, ids[0,idx+1,None])[:,0]
                    teacher_nll = -target[0].gather(-1,ids[0,idx+1,None])[:,0]
                for bucket, keep in [("all",list(range(len(pos)))),
                                     ("late",[i for i,p in enumerate(pos) if p>=3*length//4]),
                                     ("answer",[i for i,p in enumerate(pos) if p in answers])]:
                    if keep:
                        emit({"event":"validation","stage":stage,"step":step,"length":length,
                              "group":row["group"],"kind":row["kind"],"bucket":bucket,
                              "kl":kl[keep].mean().item(),"nll":nll[keep].mean().item(),
                              "teacher_nll":teacher_nll[keep].mean().item(),"positions":len(keep)})
                del target,pred,kl,nll,teacher_nll
        dist.barrier()
        student.train()

    for stage, steps in [("align", 2 if args.smoke else args.align_steps),
                          ("kl", 2 if args.smoke else args.kl_steps)]:
        student, config = build_model(args.root / f"models/{args.layout}", dims, "ffn" if stage=="align" else "none", stage=="align")
        emit({"event":"parameter_dtypes", "stage":stage, "point":"built",
              "non_fp32":{n:str(p.dtype) for n,p in student.named_parameters() if p.dtype != torch.float32}})
        if stage == "kl":
            state = {"model":student.state_dict()}
            dcp.load(state, checkpoint_id=str(out/"aligned"))
            emit({"event":"parameter_dtypes", "stage":stage, "point":"reloaded",
                  "non_fp32":{n:str(p.dtype) for n,p in student.named_parameters() if p.dtype != torch.float32}})
        optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],
                                      lr=args.lr, betas=(0.9,0.95), weight_decay=0.0, foreach=False)
        if world.is_master:
            (out/f"{stage}-model-config.json").write_text(config.model_dump_json(indent=2)+"\n")
        evaluate(student,stage,0)
        processed_tokens = 0
        for step in range(steps):
            start=time.monotonic()
            # All layouts see the same rows, lengths, and sampled positions.
            length = 16384 if step%2==0 else 32768
            row=data["train"][(step*world.world_size+world.rank)%len(data["train"])]
            ids, idx, _, _ = example(row,length,step*world.world_size+world.rank)
            with torch.no_grad():
                target=teacher(ids[:,:length],idx,with_logits=stage=="kl")
            optimizer.zero_grad(set_to_none=True)
            pred=student(ids[:,:length],idx,with_logits=stage=="kl")
            if stage=="align":
                loss=sum(((s.float()-t.float()).square().mean()/
                          t.float().square().mean().clamp_min(1e-6))
                         for s,t in zip(pred["alignment"],target["alignment"],strict=True))/32
                loss = loss + 0.0 * pred["backward_anchor"]
            else:
                tl=target["logits"].log_softmax(-1)
                sl=pred["logits"].log_softmax(-1)
                loss=(tl.exp()*(tl-sl)).sum(-1).mean()
                del tl,sl
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite distillation loss")
            loss.backward()
            grad=clip_grad_norm_(None,student,1.0,False)
            if not torch.isfinite(grad):
                raise RuntimeError("Nonfinite distillation gradient")
            optimizer.step()
            if grad.item() <= 0:
                raise RuntimeError("Zero distillation gradient")
            processed_tokens += world.world_size*length
            stats=torch.tensor([loss.item(),grad.item()],device="cuda")
            dist.all_reduce(stats);stats/=world.world_size
            emit({"event":"train","stage":stage,"step":step+1,"loss":stats[0].item(),
                  "grad_norm":stats[1].item(),"length":length,"lr":args.lr,
                  "global_processed_tokens":processed_tokens,
                  "seconds":time.monotonic()-start,"peak_memory_gib":torch.cuda.max_memory_allocated()/2**30})
            del pred,target,loss,ids,idx,grad
        evaluate(student,stage,steps)
        state={"model":student.state_dict()}
        if stage=="kl":
            state["optimizer"]=optimizer.state_dict()
        destination=out/("aligned" if stage=="align" else "distilled")
        dcp.save(state,checkpoint_id=str(destination))
        dist.barrier()
        if world.is_master:
            (destination/"COMMITTED").write_text(json.dumps({"stage":stage,"steps":steps})+"\n")
        del state,optimizer,student
        gc.collect()
        torch.cuda.empty_cache()
    dist.barrier()
    if world.is_master:
        (out/"COMPLETE").write_text("alignment and forward-KL pilot completed\n")
    log.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    args=parser().parse_args()
    {"prepare":prepare,"train":train}[args.mode](args)
