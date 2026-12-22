# Nemotron critic diagnostic

This bounded diagnostic compares the cached NVIDIA Nemotron3 Super BF16 model with the existing reviewers on the unchanged 48 calibration cases and 24 independently labeled held-out cases. It does not process the candidate corpus or authorize quality acceptance/training.

The pinned snapshot is `d51eab0d1f979ebc26b546e634a04f450d99158e` in the standard project465002751 Hugging Face cache. All50 weight shards are required. The operational SIF registers `NemotronHForCausalLM` and `nemotron_v3`; no model code or image patch is needed. Use one standard-g node with8 GCDs, TP8, original BF16 weights and attention KV, and FP32 Mamba state. Keep expert parallelism disabled. The 64K context plus16K output budget is checked against all72 full prompts before submission. No input truncation is allowed.

The model's pinned official card recommends temperature1.0 and top_p0.95 for all tasks. The pilot preserves the existing frozen critic prompt and parsing code, changes temperature0.6 to1.0, and removes the Qwen-specific top_k20 restriction. Full reasoning remains enabled. This generation change is recorded separately and does not affect existing reviewer outputs.

Artifacts are under `artifacts/datasets/candidates/dfm10-quality-v1-20260907/nemotron-critic-pilot/`. `runtime/` freezes the pilot client, helper, preflight and native launcher; `pinned-files.sha256` also pins the exact gold files. Each allocation writes an immutable `job-JOBID/` folder. Calibration files retain their original IDs and labels, including the uncertain held-out case.

From the bench root, run the frozen `preflight_nemotron_reviewer.py` using the operational SIF's Python through `uv run --offline --no-project --python /opt/venv/bin/python`. It inspects safetensors headers and blob paths, hashes model metadata, verifies native support, and measures full prompt lengths. It does not hash247GB of already cached weight bytes or load model tensors onto GPUs.

Before submission:

```bash
bash -n prime-rl/scripts/lumi_diagnose_nemotron_reviewer.sbatch
bash prime-rl/scripts/lumi_diagnose_nemotron_reviewer.sbatch --dry-run
```

Submit the frozen launcher with Slurm output/error paths under the pilot root. The job runs the two gold suites sequentially, records every raw reasoning/decision and confusion matrix, then stops its owned service. A zero job exit means the diagnostic completed; it does not mean the critic passed. Inspect both false accepts and false rejects, especially the independently confirmed missing-year, unsupported app-only restriction and integer-overflow cases. Publisher capability benchmarks do not establish critic reliability.
