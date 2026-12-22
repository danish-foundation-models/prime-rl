# Qwen3.8 critic diagnostic

The current bounded critic diagnostic uses `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, preserving the publisher's original BF16 weights. The public snapshot occupies 55,563,006,776 weight bytes across 18 shards in the standard project465002751 Hugging Face cache. Staging checks the full SHA256 of every weight against pinned Hugging Face metadata and verifies that the weight index references exactly the verified shard set. Preserve the staging metadata, verified-file ledger and completion receipt alongside the raw cache.

Artifacts live under `artifacts/datasets/candidates/dfm10-quality-v1-20260907/qwen38-critic-pilot/`. The frozen runtime preserves the existing v9 audit policy and unchanged 48 calibration plus 24 independently labeled held-out cases. Only model sampling and template settings change: thinking enabled, `reasoning_effort=xhigh`, `preserve_thinking=True`, temperature1.0, top_p0.95, top_k20, min_p0, presence_penalty0 and repetition_penalty1. The client supplies the reasoning effort through `chat_template_kwargs`; local token counting uses the same kwargs. Preflight renders every gold prompt, proves the xhigh instruction is present and differs from a low-effort control, and checks full prompt plus32768 output tokens fits65536 context. A length limit produces a technical hold, never an accepted judgment.

The operational SIF's native `Qwen3_5ForConditionalGeneration` and `qwen3` reasoning parser are used. No image patches, model quantization or training changes are needed. One standard-g allocation contains two TP4 replicas, with the48 and24 case suites running concurrently. Original BF16 attention KV and explicit FP32 recurrent state are retained. Each replica serves24 concurrent requests. Compiled execution and safetensors prefetch use the existing operational runtime; logs and final Prometheus metrics are retained for diagnostic utilization, without claiming a full-corpus throughput measurement.

Run staging as a managed foreground execution session so a returned session ID identifies a live process. A shell PID written by a detached `nohup` command is insufficient proof of persistence in this environment. Read back `staging/process.json`, `progress.json` and `events.jsonl` and verify actual completed files. The downloader is resumable against the immutable staging specification, retaining full prior hash checks only while blob identity, size and modification time match. Keep its cache and temporary paths under the bench/project filesystem. Use the operational SIF's Python through `uv run --offline --no-project --python /opt/venv/bin/python`; host managed Python installations can be unavailable.

Before submission, run the frozen `preflight_qwen38_reviewer.py` through that SIF with `--model`, `--runtime`, both `--gold` paths and `--output`. Then run:

```bash
bash -n prime-rl/scripts/lumi_diagnose_qwen38_reviewer.sbatch
bash artifacts/datasets/candidates/dfm10-quality-v1-20260907/qwen38-critic-pilot/runtime/lumi_diagnose_qwen38_reviewer.sbatch --dry-run
```

Submit the frozen launcher with output/error paths in the pilot root. Each job repeats the native preflight and writes an immutable `job-JOBID/` folder. The owned servers stop after both clients finish. Review the complete confusion matrices and actual rationales, including false accepts, false rejects and technical holds. A successful job exit only confirms completion; it grants no candidate quality approval or training admission.
