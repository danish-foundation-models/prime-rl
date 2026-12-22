#!/usr/bin/env python3
"""Validate a local Gemma4 BF16 cache and frozen calibration without loading weights."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import struct
import sys
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--tensor-parallel-size', type=int, choices=(2, 4), default=4)
    args = p.parse_args()
    sys.path.insert(0, str(args.pilot / 'runtime'))
    from review_dfm10_candidates import candidate_payload, token_length
    from transformers import AutoTokenizer
    from vllm.reasoning import ReasoningParserManager
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    config = json.loads((args.model / 'config.json').read_text())
    assert config['architectures'] == ['Gemma4ForConditionalGeneration']
    assert config.get('quantization_config') is None
    assert config.get('dtype', config.get('torch_dtype')) == 'bfloat16'
    text_config = config['text_config']
    head_counts = {key: text_config[key] for key in ('num_attention_heads', 'num_key_value_heads', 'num_global_key_value_heads')}
    assert all(value % args.tensor_parallel_size == 0 for value in head_counts.values())
    index = json.loads((args.model / 'model.safetensors.index.json').read_text())
    expected = index['weight_map']
    shard_details = []
    tensors = {}
    for name in sorted(set(expected.values())):
        path = args.model / name
        with path.open('rb') as handle:
            header_size = struct.unpack('<Q', handle.read(8))[0]
            assert header_size < 64 * 1024 * 1024
            raw_header = handle.read(header_size)
            header = json.loads(raw_header)
        entries = {key: value for key, value in header.items() if key != '__metadata__'}
        payload_size = path.stat().st_size - 8 - header_size
        assert max(v['data_offsets'][1] for v in entries.values()) == payload_size
        assert all(0 <= v['data_offsets'][0] <= v['data_offsets'][1] <= payload_size for v in entries.values())
        assert not (set(tensors) & set(entries))
        tensors.update({key: name for key in entries})
        shard_details.append({'name': name, 'bytes': path.stat().st_size, 'tensor_count': len(entries),
                              'dtypes': dict(Counter(v['dtype'] for v in entries.values())),
                              'header_sha256': hashlib.sha256(raw_header).hexdigest(), 'resolved_path': str(path.resolve()),
                              'validation': 'Index/header/offset and complete-file-length checks; full weight bytes not rehashed.'})
    assert tensors == expected
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    fixtures = [json.loads(line) for line in (args.pilot / 'calibration-v3.jsonl').open() if line.strip()]
    assert len(fixtures) == 48
    lengths = []
    esbjerg = []
    for row in fixtures:
        payload = candidate_payload(row)
        text = tok.apply_chat_template(payload, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        assert '<|think|>' in text and text.endswith('<|turn>model\n')
        n = token_length(tok.apply_chat_template(payload, tokenize=True, add_generation_prompt=True, enable_thinking=True))
        assert n + 8192 <= 65536
        lengths.append({'id': row['id'], 'prompt_tokens': n})
        if row['id'] == 'calibration:real_danish_esbjerg_processed':
            esbjerg.append(row)
    assert len(esbjerg) == 1
    one_path = args.pilot / 'calibration-esbjerg.jsonl'
    one_text = json.dumps(esbjerg[0], ensure_ascii=False) + '\n'
    if one_path.exists():
        assert one_path.read_text() == one_text
    else:
        one_path.write_text(one_text)
    parser = ReasoningParserManager.get_reasoning_parser('gemma4')(tok)
    request = ChatCompletionRequest(model='dfm10-quality-gemma4-31b', messages=[{'role': 'user', 'content': 'Check.'}], chat_template_kwargs={'enable_thinking': True})
    reasoning, content = parser.extract_reasoning('<|channel>thought\nIndependent reasoning.<channel|>{"decision":"accept"}', request)
    assert reasoning == 'Independent reasoning.' and content == '{"decision":"accept"}', (reasoning, content)
    pinned = [args.model / name for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json', 'chat_template.jinja', 'generation_config.json', 'model.safetensors.index.json')]
    pinned += [args.pilot / 'calibration-v3.jsonl', one_path, args.pilot / 'runtime/review_dfm10_candidates.py', args.pilot / 'runtime/dfm10_candidate_common.py']
    result = {'model_path': str(args.model), 'model_revision': args.model.name, 'sif_vllm': importlib.metadata.version('vllm'),
              'sif_transformers': importlib.metadata.version('transformers'), 'shards': shard_details,
              'model_config': config, 'hashes': {str(path): sha(path) for path in pinned},
              'native_template_verified': True, 'native_gemma4_parser_split_verified': True,
              'calibration_rows': 48, 'prompt_tokens': lengths, 'max_prompt_tokens': max(x['prompt_tokens'] for x in lengths),
              'reasoning_enabled': True, 'quantization': None, 'training_admitted': False,
              'tensor_parallel_size': args.tensor_parallel_size, 'attention_head_divisibility': head_counts,
              'conservative_weight_bytes_per_gpu': sum(s['bytes'] for s in shard_details) / args.tensor_parallel_size}
    target = args.pilot / 'preflight.json'
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    checksums = ''.join(f'{sha(path)}  {path}\n' for path in pinned)
    (args.pilot / 'pinned-files.sha256').write_text(checksums)
    print(json.dumps({'model_revision': args.model.name, 'vllm': result['sif_vllm'], 'transformers': result['sif_transformers'], 'shards': len(shard_details), 'tensor_count': len(tensors), 'calibration_rows': 48, 'max_prompt_tokens': result['max_prompt_tokens'], 'parser_test_passed': True}, indent=2))


if __name__ == '__main__':
    main()
