#!/usr/bin/env python3
"""Run independent source curators as bounded Slurm steps in one allocation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/scratch/project_465002751/rasmus')
SIF = Path('/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif')
STAGES = ('nemotron-if-v2', 'openthoughts', 'math-v4', 'open-swe', 'agentic-code',
          'terminal', 'backbone', 'tmax', 'cuda-v1', 'safety', 'deepdive', 'danish')


def resources(stage, tokenizer_threads):
    return (tokenizer_threads if stage in {'openthoughts', 'tmax'} else 1,
            16 if stage == 'agentic-code' else 8)


def command(stage, cpus, memory_gb):
    return ['srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1',
            f'--cpus-per-task={cpus}', f'--mem={memory_gb}G', '--gres=none',
            '--cpu-bind=cores', 'singularity', 'exec', '--cleanenv',
            '--bind', '/scratch/project_465002751:/scratch/project_465002751',
            '--pwd', str(ROOT / 'post'), str(SIF), 'env',
            'HF_HOME=/scratch/project_465002751/.cache/huggingface',
            f'PYTHONPATH={ROOT}/artifacts/wheels/gigatoken-native-sft-buffered-20260902/site',
            f'POST_ARTIFACT_ROOT={ROOT}/artifacts', f'TMPDIR={ROOT}/tmp',
            f'XDG_CACHE_HOME={ROOT}/.cache/xdg', f'UV_CACHE_DIR={ROOT}/.cache/uv',
            'PYTHONDONTWRITEBYTECODE=1', 'TOKENIZERS_PARALLELISM=false',
            'OMP_NUM_THREADS=1', f'SFT_CURATOR_WORKERS={cpus}',
            'EUROEVAL_DECONTAMINATION_SHA256=' + os.environ.get('EUROEVAL_DECONTAMINATION_SHA256', ''),
            str(ROOT / 'bin/uv'), 'run', '--no-project', '--python',
            '/opt/venv/bin/python', 'python', 'scripts/reconstruct_sft_sources.py',
            '--stage', stage]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages', nargs='*')
    parser.add_argument('--cpu-budget', type=int, default=7)
    parser.add_argument('--memory-gb', type=int, default=56)
    parser.add_argument('--tokenizer-threads', type=int, default=3)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    stages = args.stages or list(STAGES)
    if len(set(stages)) != len(stages) or set(stages) - set(STAGES):
        parser.error('stages must be known and unique')
    if min(args.cpu_budget, args.memory_gb, args.tokenizer_threads) < 1:
        parser.error('resource budgets must be positive')
    plan = []
    for stage in stages:
        cpus, memory = resources(stage, args.tokenizer_threads)
        if cpus > args.cpu_budget or memory > args.memory_gb:
            parser.error(f'{stage} exceeds the allocation budget')
        plan.append(dict(stage=stage, cpus=cpus, memory_gb=memory,
                         command=command(stage, cpus, memory), status='pending'))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('run inside a Slurm allocation, or use --dry-run')
    if not SIF.is_file():
        parser.error(f'missing runtime image: {SIF}')
    if any(stage in {'nemotron-if-v2', 'deepdive', 'danish'} for stage in stages):
        if not os.environ.get('EUROEVAL_DECONTAMINATION_SHA256'):
            parser.error('EUROEVAL_DECONTAMINATION_SHA256 is required')
    job_id = os.environ['SLURM_JOB_ID']
    log_dir = ROOT / 'artifacts/logs/source-reconstruction' / f'bundle-{job_id}'
    log_dir.mkdir(parents=True, exist_ok=False)
    report = log_dir / 'status.json'
    active = []
    pending = list(plan)
    def save():
        temporary = report.with_suffix('.tmp')
        temporary.write_text(json.dumps(plan, indent=2) + '\n')
        temporary.replace(report)
    save()
    while pending or active:
        for entry in pending[:]:
            used_cpu = sum(item[0]['cpus'] for item in active)
            used_mem = sum(item[0]['memory_gb'] for item in active)
            if used_cpu + entry['cpus'] > args.cpu_budget or used_mem + entry['memory_gb'] > args.memory_gb:
                continue
            log_path = log_dir / (entry['stage'] + '.log')
            handle = log_path.open('x')
            process = subprocess.Popen(entry['command'], stdout=handle, stderr=subprocess.STDOUT)
            entry.update(status='running', log=str(log_path), started=time.time())
            active.append((entry, process, handle))
            pending.remove(entry)
            print(f"Started {entry['stage']}: {entry['cpus']} CPUs, {entry['memory_gb']} GiB", flush=True)
            save()
        for entry, process, handle in active[:]:
            code = process.poll()
            if code is None:
                continue
            handle.close()
            entry.update(status='complete' if code == 0 else 'failed', exit_code=code, finished=time.time())
            active.remove((entry, process, handle))
            print(f"Finished {entry['stage']}: {entry['status']}", flush=True)
            save()
        if active:
            time.sleep(1)
    return int(any(entry['status'] != 'complete' for entry in plan))


if __name__ == '__main__':
    raise SystemExit(main())
