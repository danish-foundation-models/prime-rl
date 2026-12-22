"""Controlled, inference-only SWA conversion screen; not an adapted layer ranking."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time


def layouts():
    yield "full", list(range(32)), 0
    yield "uniform8_sink0", list(range(3, 32, 4)), 0
    yield "uniform8_sink4", list(range(3, 32, 4)), 4
    yield "uniform12_sink4", [round(i * 31 / 11) for i in range(12)], 4
    yield "all_swa_sink4", [], 4
    for layer in range(32):
        yield f"restore_{layer:02d}", [layer], 4


def set_layout(model, full_layers, sinks):
    full = set(full_layers)
    kinds = ["full_attention" if i in full else "sliding_attention" for i in range(32)]
    model.config.layer_types = kinds
    model.config.sliding_window = None if len(full) == 32 else 8192
    model.config.prefix_sink_tokens = sinks
    for i, layer in enumerate(model.model.layers):
        layer.self_attn.sliding_window = None if i in full else 8192
        layer.self_attn.prefix_sink_tokens = 0 if i in full else sinks


def make_cases(args):
    import pyarrow as pa
    import torch
    from transformers import AutoTokenizer

    # Reuse Gigatoken's token IDs and segment boundaries. Never concatenate
    # independent packed samples and pretend that they form one document.
    natural = []
    for shard in sorted(args.data.glob("data-*.arrow")):
        with pa.memory_map(str(shard), "r") as source:
            for batch in pa.ipc.open_stream(source):
                for row_idx in range(batch.num_rows):
                    lens = batch.column(batch.schema.get_field_index("seq_lens"))[row_idx].as_py()
                    offset = 0
                    for segment, length in enumerate(lens):
                        if length >= 65537:
                            ids = batch.column(batch.schema.get_field_index("input_ids"))[row_idx].as_py()
                            natural.append({"id": f"natural_{len(natural)}", "input_ids": ids[offset:offset+65537],
                                            "source": str(shard), "record_batch_row": row_idx,
                                            "segment": segment, "offset": offset})
                            break
                        offset += length
                    if len(natural) == 2:
                        break
                if len(natural) == 2:
                    break
        if len(natural) == 2:
            break
    if len(natural) != 2:
        raise RuntimeError("Need two independent >=65537-token samples; choose another input chunk")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cases = []
    for length in (8192, 16384, 32768, 65536):
        for case in natural:
            cases.append({**case, "id": f"{case['id']}_{length}", "length": length,
                          "input_ids": case["input_ids"][:length+1], "answer_positions": []})
        rng = random.Random(90125)
        entries = [(f"item_{i:06d}", f"value_{rng.randrange(10**8):08d}") for i in range(18000)]
        prefix = tokenizer.encode("Read the records and complete the requested value.\n" +
                                  "\n".join(f"{k}: {v}" for k, v in entries), add_special_tokens=False)
        key, value = entries[8]
        question = tokenizer.encode(f"\nThe value for {key} is", add_special_tokens=False)
        answer = tokenizer.encode(" " + value, add_special_tokens=False)
        ids = prefix[:length + 1-len(question)-len(answer)] + question + answer
        assert len(ids) == length+1
        cases.append({"id": f"recall_{length}", "length": length, "input_ids": ids,
                      "answer_positions": list(range(length-len(answer), length)),
                      "source": "synthetic-key-value", "seed": 90125, "answer": value})
    for case in cases:
        case["ids_sha256"] = hashlib.sha256(json.dumps(case["input_ids"]).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cases.json").open("x") as f:
        json.dump(cases, f)
    print("CASES_READY", len(cases), flush=True)


def run(args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig
    from prime_rl.trainer.apertus import ApertusForCausalLM

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    assert config.num_hidden_layers == 32 and config.max_position_embeddings == 65536
    assert config.rope_scaling["factor"] == 8
    config.layer_types = ["full_attention"] * 32
    config.sliding_window = None
    config.prefix_sink_tokens = 0
    model = ApertusForCausalLM.from_pretrained(args.model, config=config, dtype=torch.bfloat16,
                                             attn_implementation="flash_attention_2",
                                             device_map={"": rank}, local_files_only=True).eval()
    cases = json.loads((args.output / "cases.json").read_text())
    result_path = args.output / f"screen-rank{rank}.jsonl"
    with result_path.open("x", buffering=1) as output, torch.inference_mode():
        for case in cases[rank::world]:
            n = case["length"]
            ids = torch.tensor(case["input_ids"], device="cuda")[None]
            positions = sorted(set(range(255, n, max(1, n // 128))) | set(case["answer_positions"]))
            idx = torch.tensor(positions, device="cuda")
            labels = ids[0, idx+1]
            teacher = None
            for name, full, sinks in layouts():
                start = time.monotonic()
                set_layout(model, full, sinks)
                hidden = model.model(ids[:, :n], use_cache=False).last_hidden_state
                logits = model.lm_head(hidden[:, idx])[0].float()
                del hidden
                lp = F.log_softmax(logits, dim=-1)
                del logits
                if teacher is None:
                    teacher = lp.clone()
                kl = (teacher.exp() * (teacher - lp)).sum(-1)
                nll = -lp.gather(-1, labels[:, None])[:, 0]
                buckets = {"all": list(range(len(positions))),
                           "beyond_window": [i for i,p in enumerate(positions) if p >= 8192],
                           "last_quarter": [i for i,p in enumerate(positions) if p >= 3*n//4],
                           "answer": [i for i,p in enumerate(positions) if p in case["answer_positions"]]}
                metrics = {k: {"positions": len(v), "kl": kl[v].mean().item(), "nll": nll[v].mean().item()}
                           for k,v in buckets.items() if v}
                if not torch.isfinite(kl).all() or not torch.isfinite(nll).all():
                    raise RuntimeError(f"Nonfinite metrics for {case['id']} {name}")
                row = {"case": case["id"], "length": n, "layout": name, "full_layers": full,
                       "sinks": sinks, "metrics": metrics, "seconds": time.monotonic()-start,
                       "ids_sha256": case["ids_sha256"], "rank": rank,
                       "peak_memory_gib": torch.cuda.max_memory_allocated()/2**30}
                output.write(json.dumps(row)+"\n")
                print("SCREEN", case["id"], name, metrics.get("last_quarter"), flush=True)
                del lp, kl, nll
            del teacher
    print("RANK_DONE", rank, flush=True)


def summarize(args):
    rows = []
    for p in sorted(args.output.glob("screen-rank*.jsonl")):
        rows.extend(json.loads(line) for line in p.read_text().splitlines())
    cases = json.loads((args.output / "cases.json").read_text())
    expected = {(c["id"], name) for c in cases for name, _, _ in layouts()}
    actual = [(r["case"], r["layout"]) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError("Incomplete or duplicate screen results")
    result = {"method": "unadapted mask screen; not the paper's adapted KL selection",
              "teacher": str(args.model), "native_rope_factor": 8,
              "calibration_only": True, "rows": rows}
    (args.output / "screen-summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print("SCREEN_COMPLETE", len(rows), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "summarize"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    {"prepare": make_cases, "run": run, "summarize": summarize}[args.mode](args)


if __name__ == "__main__":
    main()
