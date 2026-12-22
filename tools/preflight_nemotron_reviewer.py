#!/usr/bin/env python3
"""Check the exact cached BF16 critic and bounded gold fixtures without model load."""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, struct, sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--gold', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-context', type=int, default=65536)
    p.add_argument('--max-output', type=int, default=16000)
    a = p.parse_args()
    config = json.loads((a.model/'config.json').read_text())
    if config.get('quantization_config') or config.get('dtype') != 'bfloat16':
        raise RuntimeError('Pilot requires original BF16 weights without model quantization')
    if config.get('architectures') != ['NemotronHForCausalLM']:
        raise RuntimeError('Unexpected model architecture')
    mapping = json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map']
    files = []
    dtypes = collections.Counter()
    for name in sorted(set(mapping.values())):
        path = a.model/name
        with path.open('rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            if n > 32*1024*1024:
                raise RuntimeError('Unexpected safetensors header length')
            header = json.loads(f.read(n))
        for tensor, meta in header.items():
            if tensor != '__metadata__':
                dtypes[meta['dtype']] += 1
        files.append({'file': name, 'bytes': path.stat().st_size, 'resolved_blob': str(path.resolve())})
    if set(dtypes) - {'BF16', 'F32', 'I64'} or not dtypes['BF16']:
        raise RuntimeError('Unexpected weight tensor dtype distribution: '+str(dtypes))
    sys.path.insert(0, str(a.runtime))
    spec = importlib.util.spec_from_file_location('pilot_reviewer', a.runtime/'review_dfm10_candidates.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tok = mod.AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    suites = []
    for path in a.gold:
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if len({r['id'] for r in rows}) != len(rows):
            raise RuntimeError('Duplicate gold IDs')
        lengths = [mod.token_length(tok.apply_chat_template(mod.candidate_payload(r), tokenize=True,
                   add_generation_prompt=True, enable_thinking=True)) for r in rows]
        if max(lengths)+a.max_output > a.max_context:
            raise RuntimeError('Gold fixture would exceed exact reviewer context')
        suites.append({'path': str(path), 'sha256': sha(path), 'rows': len(rows),
            'labels': dict(collections.Counter(r['expected'] for r in rows)), 'max_prompt_tokens': max(lengths)})
    vllm = Path('/opt/venv/lib/python3.12/site-packages/vllm')
    registry = vllm/'model_executor/models/registry.py'
    parser = vllm/'reasoning/nemotron_v3_engine_reasoning_parser.py'
    if '"NemotronHForCausalLM"' not in registry.read_text() or not parser.exists():
        raise RuntimeError('Native SIF model/reasoning parser unavailable')
    report = {'model_path': str(a.model), 'revision': a.model.name, 'architecture': config['architectures'],
        'weight_files': files, 'weight_shards': len(files), 'weight_bytes': sum(f['bytes'] for f in files),
        'tensor_dtypes': dict(dtypes), 'metadata_hashes': {n: sha(a.model/n) for n in
            ['config.json','tokenizer_config.json','tokenizer.json','generation_config.json','model.safetensors.index.json','chat_template.jinja']},
        'runtime_artifacts': {str(p): sha(p) for p in [a.runtime/'review_dfm10_candidates.py', a.runtime/'dfm10_candidate_common.py', registry, parser]},
        'gold': suites, 'sampling': {'temperature': 1.0, 'top_p': .95, 'top_k': 'server default (unrestricted)',
                                   'max_tokens': a.max_output, 'enable_thinking': True},
        'representation': 'original BF16 weights and attention KV; FP32 Mamba SSM',
        'training_admitted': False, 'scope': '72 gold-only critic diagnostic; no bulk collection or quality approval'}
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['revision','weight_shards','weight_bytes','tensor_dtypes','gold']},indent=2))


if __name__ == '__main__':
    main()
