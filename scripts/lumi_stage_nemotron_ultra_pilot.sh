#!/usr/bin/env bash
# Run in a managed foreground session; subprocesses and progress stay visible.
set -euo pipefail
BENCH=/scratch/project_465002751/rasmus
ROOT=$BENCH/artifacts/datasets/candidates/dfm10-quality-v1-20260907
OUT=$ROOT/nemotron-ultra-feasibility
STAGING=$OUT/staging
RUNTIME=$OUT/runtime
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
MODEL=/scratch/project_465002751/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/snapshots/77df655d5e9f8362164ed14dd8b48f8bce657498
mkdir -p "$STAGING" "$BENCH/.cache/nemotron-ultra-download/uv" "$BENCH/tmp/nemotron-ultra-download"
exec 9>"$STAGING/pipeline.lock"
flock -n 9 || { echo 'Another Ultra staging pipeline holds the lock' >&2; exit 1; }
sha256sum --quiet -c "$OUT/pinned-pipeline-files.sha256"
sha256sum --quiet -c "$OUT/pinned-pilot-files.sha256"
if [[ ${1:-} == --dry-run ]]; then
  bash "$RUNTIME/lumi_diagnose_nemotron_ultra_reviewer.sbatch" --dry-run
  echo 'Pipeline: verified resumable public download -> full CPU preflight -> final dry-run -> one 72-case Slurm submission'
  exit 0
fi
if [[ -e "$STAGING/submission.json" ]]; then cat "$STAGING/submission.json"; exit 0; fi
if [[ -e "$STAGING/submission.intent.json" ]]; then
  echo 'Prior submission intent lacks receipt; inspect Slurm before resuming to avoid a duplicate allocation' >&2
  exit 1
fi
exec > >(tee -a "$STAGING/pipeline.log") 2>&1
printf 'PIPELINE_STARTED host=%s pid=%s utc=%s\n' "$(hostname)" "$$" "$(date -u +%FT%TZ)"
printf '%s\n' "$$" >"$STAGING/pipeline.pid"
hostname >"$STAGING/pipeline.host"
ENV=(--env HF_HOME=/scratch/project_465002751/.cache/huggingface --env HF_HUB_DISABLE_PROGRESS_BARS=1
  --env HF_HUB_DOWNLOAD_TIMEOUT=120 --env "UV_CACHE_DIR=$BENCH/.cache/nemotron-ultra-download/uv"
  --env "TMPDIR=$BENCH/tmp/nemotron-ultra-download" --env "PYTHONPATH=$RUNTIME"
  --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=4)
UV=($BENCH/bin/uv run --offline --no-project --python /opt/venv/bin/python python)
RUN=(singularity exec --cleanenv -B /scratch/project_465002751:/scratch/project_465002751 "${ENV[@]}" "$SIF" "${UV[@]}")
"${RUN[@]}" "$OUT/stage_nemotron_ultra.py" --metadata "$OUT/ultra-latest-hf-metadata.json" --output "$STAGING" --workers 4
sha256sum --quiet -c "$OUT/pinned-pipeline-files.sha256"
sha256sum --quiet -c "$OUT/pinned-pilot-files.sha256"
"${RUN[@]}" - "$OUT" <<'PY'
import hashlib, json, sys
from pathlib import Path
out = Path(sys.argv[1]); stage = out/'staging'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
meta = json.loads((out/'ultra-latest-hf-metadata.json').read_text())
spec = json.loads((stage/'spec.json').read_text())
done = json.loads((stage/'COMPLETE.json').read_text())
assert done['repo_id'] == meta['id'] == spec['repo_id']
assert done['revision'] == meta['sha'] == spec['revision'] == '77df655d5e9f8362164ed14dd8b48f8bce657498'
assert done['all_index_shards_size_and_sha256_verified'] is True
assert done['training_admitted'] is False
assert done['spec_sha256'] == sha(stage/'spec.json')
assert spec['metadata_sha256'] == sha(out/'ultra-latest-hf-metadata.json')
assert spec['script_sha256'] == sha(out/'stage_nemotron_ultra.py')
assert done['verified_ledger_sha256'] == sha(stage/'verified-files.jsonl')
assert done['weight_shards'] == 225 and done['weight_bytes'] == 1121055890600
expected = {x['rfilename']: x for x in spec['files']}
assert set(done['files']) == set(expected)
for name, item in done['files'].items():
    path = Path(item['path']); info = path.stat()
    assert info.st_size == item['bytes'] == expected[name]['size']
    assert info.st_mtime_ns == item['mtime_ns']
    assert str(path.resolve()) == item['resolved_blob']
    if name.endswith('.safetensors'):
        assert item['sha256'] == expected[name]['lfs']['sha256']
print('ALL_PINNED_FILES_VERIFIED: 225 weight shards, 1121055890600 bytes', flush=True)
PY
"${RUN[@]}" "$RUNTIME/preflight_nemotron_reviewer.py" --model "$MODEL" --runtime "$RUNTIME" \
  --gold "$ROOT/calibration-v3.jsonl" --gold "$ROOT/semantic-v6/manual-heldout-tools/evaluation_gold.jsonl" \
  --output "$STAGING/preflight.json"
bash "$RUNTIME/lumi_diagnose_nemotron_ultra_reviewer.sbatch" --dry-run >"$STAGING/final-dry-run.txt"
"${RUN[@]}" - "$OUT" <<'PY'
import hashlib, json, os, socket, sys, time
from pathlib import Path
out = Path(sys.argv[1]); stage = out/'staging'
paths = [stage/'COMPLETE.json', stage/'preflight.json', stage/'final-dry-run.txt', out/'pinned-pipeline-files.sha256', out/'pinned-pilot-files.sha256']
record = {'created_unix': time.time(), 'host': socket.gethostname(), 'scope': 'unchanged72_gold_only_diagnostic', 'training_admitted': False,
          'artifacts': [{'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
with (stage/'submission.intent.json').open('x') as f:
    f.write(json.dumps(record, indent=2)+'\n'); f.flush(); os.fsync(f.fileno())
PY
JOB=$(sbatch --parsable --output="$OUT/slurm-%j.out" --error="$OUT/slurm-%j.err" "$RUNTIME/lumi_diagnose_nemotron_ultra_reviewer.sbatch")
printf '%s\n' "$JOB" >"$STAGING/submission.sbatch-response.txt"
[[ "$JOB" =~ ^[0-9]+([\;][A-Za-z0-9_.-]+)?$ ]]
"${RUN[@]}" - "$STAGING" "$JOB" <<'PY'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1]); record = json.loads((p/'submission.intent.json').read_text())
record.update({'job_id': int(sys.argv[2].split(';')[0]), 'sbatch_response': sys.argv[2], 'submitted_unix': time.time()})
tmp = p/'submission.json.tmp'; tmp.write_text(json.dumps(record, indent=2)+'\n'); tmp.replace(p/'submission.json')
print('PILOT_SUBMITTED '+sys.argv[2], flush=True)
PY
squeue -j "${JOB%%;*}" -o '%.18i %.24j %.10T %.10M %.6D %R'
