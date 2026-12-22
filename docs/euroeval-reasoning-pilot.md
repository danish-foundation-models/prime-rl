# Danish EuroEval reasoning pilot

`lumi_euroeval_reasoning_pilot.sbatch` owns one bounded SDG allocation. The data
preparation, generation and verification code lives in the sibling
`dfm-sdg/sdg/packs/euroeval_reasoning/` pack. Its README describes source
selection, paired methods, result interpretation and restart behavior.

Prepare the pack, freeze its source and both this launcher and
`lumi_serve_qwen38_reviewer.sbatch` under the prepared run's `runtime/`, and run
the pack preflight through the operational image. Freeze SHA256SUMS relative to
that runtime directory. Supply `RUN_DIR` and run `--dry-run` before `sbatch`.

The launcher reuses the existing Qwen service implementation with independent
output paths and four TP2 replicas at 64K context. The native parser preserves
reasoning; weights are pinned original BF16 and recurrent state remains FP32.
The existing verified model staging receipt is required, but no critic campaign
clients, permits, datasets, services or allocations are reused. The pilot's
same-teacher review is advisory and grants no training approval.

The launcher checks frozen file hashes, holds an allocation lock, waits for all
four endpoints, runs the SDG client in the same allocation, and cleans up only
its own process group. An interrupted run can resume recorded result pairs from
the same immutable run directory after its old allocation exits.
