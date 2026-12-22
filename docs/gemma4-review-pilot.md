# Gemma 4 review calibration pilot

`scripts/lumi_diagnose_gemma4_reviewer.sbatch` runs a bounded independent reviewer
calibration on one `small-g` allocation: four GPUs, 28 CPUs, 200 GiB RAM and four
hours. It serves the pinned local `google/gemma-4-31B-it` BF16 model at tensor
parallel size four, with a 65,536-token context, eager model execution and Triton
attention. It runs one Danish Esbjerg calibration case, then the complete frozen
48-case calibration. The job exits after calibration and never starts bulk review
or admits examples to training.

The operational SIF supports `Gemma4ForConditionalGeneration` and the native
`gemma4` reasoning parser. Use the pinned model's own chat template with
`enable_thinking=True`: Gemma uses native turn and reasoning-channel markers.
Do not reuse the Qwen template or reasoning parser. The frozen v4 review client
preserves the original semantic review payload and generation settings, exposing
Gemma reasoning separately from its visible JSON judgment.

The model cache is bound read-only from the rollback project. The first model
shard is approximately 47 GiB; `safetensors-load-strategy=prefetch` uses shared
memory-mapped pages. `eager` weight loading creates a complete private shard copy
per tensor-parallel worker and risks exhausting this partial-node RAM allocation.
Eager *model execution* remains enabled independently of weight loading.

Prepare a fresh pilot directory under `artifacts/training/` containing the frozen
v4 reviewer and helper in `runtime/`, plus the exact 48-row `calibration-v3.jsonl`.
Run the local preflight inside the operational SIF using bench `bin/uv run
--offline --no-project --python /opt/venv/bin/python python
prime-rl/tools/preflight_gemma4_reviewer.py --model <pinned-cache> --pilot
<pilot-dir>`. Bind the current project read-write and rollback project read-only;
set `HF_HOME` to the shared cache and `UV_CACHE_DIR` under bench `.cache/`.

Preflight verifies the complete index/header/offset inventory for both weight
shards, actual file lengths, native template rendering, native parser splitting,
and untruncated token lengths for every calibration case. It records exact model,
tokenizer and reviewer metadata hashes. This checks file completeness without
claiming a full rehash of the 59 GiB weight payload. It also extracts the Esbjerg
fixture without modifying the original fixture set.

Then run:

```bash
PILOT_DIR=<pilot-dir> bash ./scripts/lumi_diagnose_gemma4_reviewer.sbatch --dry-run
PILOT_DIR=<pilot-dir> sbatch --test-only ./scripts/lumi_diagnose_gemma4_reviewer.sbatch
PILOT_DIR=<pilot-dir> sbatch --output=<pilot-dir>/slurm-%j.out \
  --error=<pilot-dir>/slurm-%j.err ./scripts/lumi_diagnose_gemma4_reviewer.sbatch
```

Inspect `job-<id>/vllm.log`, both calibration result files, raw judgments, immutable
judge specifications, and `PILOT_COMPLETE.json`. A populated completion file
means the diagnostic finished; its exit codes and calibration mismatches decide
whether the reviewer passed. A calibration failure must hold bulk review. The
server belongs only to this pilot, so the launcher cleans up its own server on
exit without touching other services or training jobs.

`TP_SIZE=2` also divides the pinned model's 32 query heads, 16 sliding-attention
KV heads and four global-attention KV heads. Use a new pilot directory and
`--tensor-parallel-size 2` in preflight before requesting two GPUs, 14 CPUs and
100 GiB RAM from `small-g`. Conservative BF16 weights occupy about 29.5 GiB per
GPU at TP2; actual cache feasibility still requires the startup memory profile.
Compare explicit `sbatch --test-only` estimates for permitted partitions.
`standard-g` can accept a two-GPU request but allocates and bills a full node;
the launcher uses only the selected TP devices and records the allocation mask.
Prefer a partial-node allocation when its queue estimate is practical. A short
fallback diagnostic can use a full node if earlier placement is necessary.

Example TP2 overrides, after a fresh matching preflight:

```bash
TP_SIZE=2 PILOT_DIR=<new-pilot-dir> bash ./scripts/lumi_diagnose_gemma4_reviewer.sbatch --dry-run
TP_SIZE=2 PILOT_DIR=<new-pilot-dir> sbatch --test-only --partition=small-g \
  --gpus-per-node=2 --cpus-per-task=14 --mem=100G \
  ./scripts/lumi_diagnose_gemma4_reviewer.sbatch
```

# Persistent Gemma review service

`scripts/lumi_serve_gemma4_reviewer.sbatch` separates server lifetime from review
clients. It supports one, two or four independent TP2 replicas on a full GPU
node. Each replica gets its own pair of GPUs and port, beginning at 8067. The
native Gemma parser, template and BF16 weights remain fixed. Model metadata and
frozen preflight inputs are verified before launch.

The default enables compilation and graph execution; `ENFORCE_EAGER=1` requests
the measured eager baseline. Compilation must pass startup and inference checks
before throughput is compared. Resource controls `MAX_MODEL_LEN`, `MAX_NUM_SEQS`,
`MAX_NUM_BATCHED_TOKENS` and `GPU_MEMORY_UTILIZATION` are explicit and captured in
each server specification. Use `REPLICAS=1` for a controlled first benchmark, then
pack four replicas only after the per-replica profile establishes feasibility.

```bash
REPLICAS=1 bash ./scripts/lumi_serve_gemma4_reviewer.sbatch --dry-run
REPLICAS=1 sbatch --test-only ./scripts/lumi_serve_gemma4_reviewer.sbatch
REPLICAS=1 sbatch --output=<service-dir>/slurm-%j.out \
  --error=<service-dir>/slurm-%j.err ./scripts/lumi_serve_gemma4_reviewer.sbatch
```

The service writes `job-<id>/service-<replica>.ready` with job, node, port and TP.
Run frozen reviewer clients as separate `srun --jobid=<owned-service-job>
--overlap --gres=none` CPU steps. Client calibration failures do not stop the
service. Experimental bounded review after failed calibration must explicitly
remain unapproved quality signals; it cannot imply training admission. Stop only
the owned service allocation when the bounded experiment and measurements finish.

The service uses `$BENCH/tmp/g4-review` for IPC temporary files. vLLM appends a
36-character UUID to `TMPDIR` for Unix sockets; the resulting pathname must fit
Linux's 107-byte socket-address limit. The launcher checks this budget even on a
dry run. Keep longer compiler/model caches under `.cache/`, independently of the
short IPC path. A long cache-directory-derived `TMPDIR` can otherwise fail the
API engine connection before model loading begins.

To fill spare GPU pairs on an already-owned full-node service, launch a separate
step with `srun --jobid=<owned-job> --overlap --gres=gpu:8`, and pass an explicit
`GPU_DEVICES` mask, distinct port range and distinct `SERVICE_DIR` to a frozen
launcher snapshot. `REPLICAS` accepts every integer from one through four. For
example, three replicas on `GPU_DEVICES=2,3,4,5,6,7`, beginning at `PORT=8068`,
fill the spare pairs beside a TP2 service using devices 0 and 1.

A GPU server step needs GPU GRES even when an environment mask is provided:
`--gres=none` correctly exposes zero devices through the step's device cgroup.
Request the owned allocation's GPU resource with `--overlap`, then explicitly
restrict each server to its assigned disjoint mask. CPU-only review clients
continue to use `--gres=none`. Do not use this procedure on another task's node.

`MAX_MODEL_LEN=262144` matches the pinned model's native maximum and keeps long
review inputs intact when the startup cache profile confirms capacity. A service
with a shorter limit can still receive a deterministic partition containing only
inputs that fit; record differing context limits and preserve the complete input
union across all partitions.
