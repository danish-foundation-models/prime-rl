# Training Munin 2.1 from Munin 2.0 on LUMI

Munin 2.0 is step 100 of the Gefion run r5 (`docs/gefion/munin-2.0-run-history.md`). This
branch (`exp/munin-2.0-lumi`, from `munin-2.0/gefion-rl`) runs the same training recipe on
LUMI, starting from the released weights.

## Inputs

| Input | Path |
|---|---|
| Weights (HF `danish-foundation-models/munin-2.0`, rev `f357ab54bb`, BF16, 247 GB) | `/scratch/project_465002751/.cache/huggingface/hub/models--danish-foundation-models--munin-2.0/snapshots/f357ab54bb2ee87bb69984afb29ab092284707f5` |
| Trainer conversion | `artifacts/training/munin-2.0-rl-conversion-20261123/conversion` (`convert.sbatch` beside it) |
| SWE-smith list used by step 100 | `artifacts/manifests/ucloud-task-ids-20261024-oracle/swe-smith-train.nonempty-stable.task-ids.json` (copied from `configs/gefion/manifests/`, SHA256SUMS-verified) |

The HF release has the same 42,683 tensors (including MTP) as the r6 SFT export, so
`scripts/lumi_convert_nemotron.py` converts it unchanged. It carries no optimizer state:
AdamW restarts from zero moments, and the stochastic-rounding residual starts at zero.

## Production setup

Use `configs/lumi/rl_munin2_1_lumi_8t16i_r1.toml` in the
`exp/munin-2.0-lumi` checkout. It combines the Gefion r5 loss and optimizer
recipe with the `munin-2.1` profile in the sibling `dfm-envs/catalog.yaml`.
The 48-hour allocation uses eight trainer nodes with CP8, EP8 and activation
offloading, plus sixteen TP8/EP8 BF16 inference replicas behind llm-d. The
orchestrator shares trainer node 0. Each replica has a 131072-token context,
96 sequence slots and 14 GiB of GPU KV cache per rank. Checkpoints run every
three updates with the latest three and every 24th retained.

The target is 200 updates of 512 traces in groups of eight. Each update
allows four traces of deviation per category and caps cumulative excess at
12. `scheduler_refill_groups = 2` prioritizes enough accepted groups for
the upcoming batch, including a reserve for one-group categories. Inspect
`category shortfall=` in the orchestrator log when the ready count reaches
512 without shipping. Keep the two-hour stall guard and the three-hour
first-step guard separate from the per-episode timeout.

The controller starts at 900 episodes within 512–1500. A single isolated
preemption can reduce the cap by one replica's share of the usual cut.
Multiple evictions, sustained queues or high mean KV still trigger the
normal backoff. `target_running_per_engine = 64` only accelerates growth
below this level when pressure is low. It counts active inference requests.
An episode can spend time in tools. Check `concurrency/running_per_engine`,
`concurrency/turnover_growth`, queue depth, per-replica KV and prefix hits.

Use the three `concurrency/prompt_fraction/*` metrics to distinguish
`local_compute`, `local_cache_hit` and `external_kv_transfer`. The latter
includes prefixes fetched from host memory. A fall in GPU cache hits can
increase transfer traffic even when very few prompt tokens need recomputing.
Compare these fractions with time to first token and preemptions.

The llm-d profile gives live request counts weight 4, KV usage 3, queue
depth 2 and prefix affinity 1. The rendered active-request scorer must
specify `maxBusyScore: 1.0`. The pinned EPP defaults the parameter to zero
when omitted, making all busy replicas tie on live load. An idle-looking
replica with stale KV metrics can then attract an entire burst.

`VLLM_HTTP_TIMEOUT_KEEP_ALIVE=90` lets Envoy retire idle backend connections
after 60 seconds before vLLM closes them. Active responses keep the existing
request timeout. Count `reset before headers` in the train environment logs
separately from failed episodes. Test both API routes and the idle timeout
with the installed EPP and Envoy in a fresh output directory.

```bash
bench=/scratch/project_465002751/rasmus
out=$(mktemp -d "$bench/artifacts/profiling/munin-router.XXXXXXXX")
./scripts/lumi_run_in_container.sh python scripts/lumi_kv_router_probe.py \
  --prefix --burst --output "$out"
```

### Regenerate and validate

Run from the worktree root. Prepare the TP8/EP8 vLLM files once per
patch revision. This reads the pinned r72 export, applies
`configs/lumi/munin2/gfx90a-ep8.patch` in a private directory and publishes
a versioned path under `artifacts/runtime/munin2-vllm`. The native dry-run
checks the resolved overlay and bind manifest before submission.

```bash
bash scripts/lumi_prepare_munin2_overlay.sh
# Optional on Lustre, once per image-keyed base layer
./scripts/lumi_run_in_container.sh python scripts/lumi_prepare_multiswe.py
```

The generator derives the overlay path from the patch digest and writes
all variants into the specified directory. Review the diff before applying
a regenerated file.

```bash
bench=/scratch/project_465002751/rasmus
out=$(mktemp -d "$bench/tmp/munin-configs.XXXXXXXX")
./scripts/lumi_run_in_container.sh python configs/lumi/munin2/make_lumi_configs.py \
  "$bench/tmp/r22_full200.toml" "$out"
cfg=rl_munin2_1_lumi_8t16i_r1.toml
diff -u "configs/lumi/$cfg" "$out/$cfg"
```

For a continuation, set `RUN_NAME` to a new run name and `RESUME_DIR`
to the absolute `step_N` directory with both `trainer/.metadata` and
`orchestrator/progress.pt`. The current topology writes 64 trainer files.
The checkpoint carries optimizer and scheduler state. The fresh AdamW
initialization applies only when starting directly from the HF release.
Bare `--resume` pins the latest pair of nonempty markers for both processes.
An explicitly incomplete checkpoint or one at or beyond `max_steps` fails
before submission. Marker checks do not verify the contents of all shards.
Keep the default progress, optimizer and scheduler settings for a normal
continuation. If explicitly requested, `trainer.ckpt.skip_scheduler` starts
a new schedule for the remaining updates. Resetting progress counters
still resumes on policy step N + 1.

The orchestrator snapshots the sampler when it ships a periodic or final
batch. The trainer writes its matching state after the optimizer update.
On older runs check for a second orchestrator save of the same step after
a failure. That snapshot can include sampler activity from the unfinished
batch. Retain the original checkpoint and use a new output directory.

```bash
test -s "${RESUME_DIR:?}/trainer/.metadata" && \
test -s "$RESUME_DIR/orchestrator/progress.pt" && \
CONFIG="$PWD/configs/lumi/rl_munin2_1_lumi_8t16i_r1.toml" \
  ./scripts/lumi_submit_rl.sh --dry-run --run.name "${RUN_NAME:?}" \
  --slurm.job-name "$RUN_NAME" --resume.dir "$RESUME_DIR"
```

### Runtime checks

- At initial model load, verify `EP weight filter` shows 64 of 512 experts
  for each rank that logs it. Check all eight `Super native weight audit passed`
  reports per replica. Keep the existing broadcast reload checks in place.
  The gfx90a patch bounds the local expert launch grid and changes the
  small-batch BF16 tile. For a stock comparison, use the original
  `.runtime/vllm-overlays/92c722822f2a0e42eaaca112c0854217c809f1df`
  and turn off `inference.vllm.enable_ep_weight_filter` in a separate config.
- `PRIME_RL_OVERLAP_RESUME=1` lets the trainer restore while vLLM loads.
  The orchestrator waits for the current job, restart and step marker in
  `broadcasts/` before initializing the NCCL group. Confirm the restore time,
  startup policy version and first updated-policy broadcast in the logs.
- `PRIME_RL_SEQUENTIAL_DCP_LOAD=1` reads records in storage order and uses
  memory for zip seeks on records up to 128 MiB. The on-disk format is
  standard PyTorch DCP. Larger records use the native file view.
- `PRIME_RL_PACK_MEMFD=1` shares an anonymous Linux memory file with the
  packer. Monitor `time/pack`, `time/send_batch`, orchestrator RSS and total
  node memory. The existing step-stall budget also covers packing and
  waiting for every trainer subscriber. A delivery timeout ends the run
  because retrying a partially sent batch could duplicate an update.
- `PRIME_RL_ALIGN_MICROBATCHES=1` assigns similar estimated workloads to
  the eight data ranks at each synchronized microstep. Packing, loss masks
  and optimizer batch membership stay fixed. Rank assignment and gradient
  accumulation order may change. Set it to `0` for the previous ordering.
- After the last shipment, train scheduling stops while the trainer
  finishes. Each outstanding policy advance gets the configured step
  budget. A missing final version fails the run. Check the last applied
  version and any final evaluation before treating shutdown as successful.
- `PRIME_RL_COMPACT_TOPK=1` carries only sampled top-32 rows plus their
  original positions. The trainer reconstructs the dense arrays before
  loss computation. Set either packing flag to `0` to isolate its impact.
- Launch both sides from the same checkout. ZMQ sends a step number and
  waits for all eight subscribers per data rank. A waiting first send
  warrants checking that all 64 trainer processes reached the receiver.
  The launcher sets `rollout_transport.subscribers_per_rank` from CP.
- Check that AITER loads modules from the image-specific bench cache
  described in [the LUMI guide](lumi.md). Use `NCCL_DEBUG=WARN` in normal
  runs to avoid per-collective log traffic.
- RL throughput counts the lengths actually processed across DP ranks,
  including padding. MFU estimates matmul work for the hybrid backbone and
  uses packed attention lengths. Mamba scan, convolution and activation
  recomputation are excluded. Compare wall time and useful rollout throughput
  alongside MFU.

## Other layouts and recipe sources

`configs/lumi/munin2/make_lumi_configs.py` is the source for all generated configs.
The bench copy of the r22 runtime comes from
`configs/lumi/rl_nemotron_super_r5_128k_16t24i_sc_full200_bs512_r22.toml` from branch
`feat/r22-config-20261025`.

- Training settings (algorithm, loss, optimizer, sampling, curriculum, sources, evals) are
  `configs/gefion/runs/r5/attempt_12/rl.toml` with paths moved to LUMI.
- The LUMI runtime is r22's: 16 trainer nodes, TP8 replicas on the gfx90a vLLM overlay with
  `VerifiedSuperWorker`, the llm-d router, the trainer env and the network env. Inference is
  BF16; Gefion served online FP8.
- `rl_munin2_lumi_16t4i_hetzner_smoke_r1.toml`: three updates at batch 128 on four replicas,
  evals capped to one example, checkpoint at steps 2 and 3.
- `rl_munin2_lumi_16t24i_r1.toml`: the full run, 24 replicas, 200 steps. `max_inflight` is 1500
  (Gefion: 1000). Decode is weight-bandwidth bound at about 37 sequences per replica
  (`artifacts/profiling/nemotron3-super-rl-replay-20261202/RESULTS.md`), so more concurrent
  rollouts raise replica throughput. The launcher checks 24 x 96 slots >= `max_inflight`.

## Compaction and rollout budget (2026-12-02)

The loop and compaction audit (`artifacts/analysis/munin2-loop-audit-20261202/RESULTS.md`)
found that compaction was almost never trained on LUMI. The generator changes three things on
top of Gefion r5:

- **Early compaction on train sources.** Half of the tasks compact at a per-task trigger drawn
  from 24K to 48K context tokens; the other half keep the normal trigger (bash 98304, pi and
  opencode 131072 - 32768). The draw is seeded by the task key, so all rollouts of a group
  compact at the same size. Bash sets `harness.compaction.early`, pi and opencode set
  `harness.early_compaction`. Pi keeps a quarter of the trigger as recent context. The trigger
  is recorded as `trace.info.early_compaction_at_tokens`. Eval sources keep the normal triggers.
- **Pi 0.84.4 with `skip_final_compaction`.** Pi 0.84.1 checks its threshold only after the
  agent run ends, so in a one-prompt task it never compacts mid-run and summarizes after the
  final answer (15 of 23 pi summaries in the smoke run). 0.84.4 compacts between tool results
  and the next model call. `skip_final_compaction` loads an extension that cancels compaction
  after `agent_end`; overflow recovery still runs. Checked with pi-acp 0.0.33 and
  pi-mcp-adapter 2.25.0 against a fake model server: one mid-run summary, no post-run summary,
  `end_turn`.
- **Rollout timeout** is 14400 s for the long agentic tasks. Shorter task-specific
  budgets remain in the catalog. Off-policy expiry also applies per source.

The harness fields live in verifiers (`verifiers/v1/harnesses/compaction_trigger.py` and the
bash, pi and opencode harnesses), on the `rlrs/verifiers` branch `munin-2.1-compaction`
(commit `4b37903`, on top of `munin-2.0`). Jobs install verifiers from the commit pinned in
`scripts/lumi_prepare_runtime.sh`, not from `deps/verifiers`. To change a harness, commit to the
fork, bump that pin and rerun `lumi_prepare_runtime.sh` before a dry-run. A layer built from an
older pin rejects `early_compaction`, `skip_final_compaction` and `compaction.early` as extra
inputs.

## Loop penalty, unverified-edit shaping, and unified `dfm-envs` (2026-12-04)

- **Long-cycle & paraphrase loop penalty (`GRPOAlgoConfig.loop_penalty`).** Engine
  `repetition_detection` is raised to `max_pattern_size = 256`, `min_count = 6` (propagated
  automatically to `degenerate_turns`). In GRPO, `loop_penalty` detects both engine `repetition`
  stops and sliding-window low-compressibility turns (`zlib_threshold = 0.08`, `window_chars = 2048`,
  `stride_chars = 256`). A detected loop zeros the trajectory reward before
  length-weighted group centering. The recipe leaves `turn_advantage` unset.
  Genuine non-looping length cuts remain masked.
- **Unverified final edits (`behavior_penalty.penalize_unverified_final_edit = true`).** Enabled on
  agentic coding/terminal sources so a normal exit whose last file-editing tool call has no
  subsequent shell/command verification call incurs the bounded `0.1` behavior penalty.
- **Unified environments repo (`/scratch/project_465002751/rasmus/dfm-envs`).** Follows the
  `prime-envs` package layout (`environments/<category>/<name>/`) plus standard Harbor
  `datasets/` + `registry.json`. `scripts/lumi_runtime_env.sh` prepends `$DFM_ENVS_DIR` and
  `$DFM_ENVS_DIR/environments/*/*` ahead of `deps/prime-envs/environments` on `PYTHONPATH`.
  `configs/lumi/munin2/make_lumi_configs.py` also generates `rl_munin2_1_lumi_16t24i_r1.toml` and
  `rl_munin2_1_lumi_16t4i_hetzner_smoke_r1.toml` from `dfm-envs/catalog.yaml` profile `munin-2.1`
  (strictly keeping only `opencode`, `pi`, and `bash`, with per-source `max_off_policy_steps`
  giving slow SWE/greenfield/security rollouts 14–16 steps while fast categories stay at 10).

## Sandboxes (Hetzner)

The sources point both `guest_relay_url`s at the Hetzner gateway's guest relay
`http://10.42.0.2:8092`, as on Gefion. The gateway and relay endpoints come from the
environment. Put `UCLOUD_SANDBOX_URL`, `UCLOUD_SANDBOX_API_URL`, `UCLOUD_SANDBOX_API_TOKEN`,
`UCLOUD_RELAY_URL`, `UCLOUD_RELAY_WORKER_TOKEN` and `UCLOUD_RELAY_SANDBOX_TOKEN` define the
gateway. The launcher sources `post/.env`, `prime-rl/.env` and then this worktree's `.env`; the
last definition wins. Since 2026-11-25 the Hetzner values are the block at the bottom of the bench
`prime-rl/.env`, which overrides the SDU values above it (so every bench RL launch now uses
Hetzner). Check the relay before submission: `curl "$UCLOUD_RELAY_URL/healthz"` must answer 200.
The SDU gateway uses a different guest relay (`http://sandbox-gateway-gateway-1:8092`).

## Smoke result (job 24017250, 2026-11-25)

The Hetzner smoke ran one full update before its 3 h limit. Startup (weight load, inference
pool, env registration) took 7 min. The first batch took 2 h 10 min to collect on four replicas:
the category plan needs 58 SWE rollouts (target 60, tolerance 2), and long openswe/scaleswe
episodes (p90 50-90 min, some at the 7200 s rollout cap) gate it. Step 1: reward 0.525,
mismatch KL 0.0046, grad norm 0.077, MFU 52.7%; the v1 broadcast finished and rollouts resumed.
984 of 1013 train traces succeeded; the failures were rollout timeouts. Evals ran in Hetzner
sandboxes (swebench-verified, tblite, browsecomp all solved). Two terminal-lego images failed
their gateway build and were quarantined (`010344`, `012715`). The smoke did not reach a
checkpoint; the full config checkpoints at step 5.

## Worktree setup

1. `git submodule update --init` (prime-envs needs `-c filter.lfs.smudge= -c filter.lfs.process=`
   on hosts without git-lfs).
2. Link the validated router binaries:
   `third_party/llmd/bin -> /scratch/project_465002751/rasmus/prime-rl/third_party/llmd/bin`.
3. Run `scripts/lumi_prepare_runtime.sh` from the physical checkout path. It packages
   the bench's `tmp/munin2_1_deps/verifiers` source with the pinned runtime dependencies.
4. `CONFIG=$PWD/configs/lumi/<config>.toml ./scripts/lumi_submit_rl.sh --dry-run`, then submit
   without `--dry-run`.
