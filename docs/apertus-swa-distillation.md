# Apertus SWA conversion pilot

The first diagnostic is `tools/apertus_swa_kl_probe.py`, launched through
`scripts/lumi_apertus_swa_kl_probe.sbatch`. It uses the isolated sink4 runtime,
the unified SIF, and the pre-SFT Apertus initialization with native factor-8
RoPE (64K). This initialization has the bench's special-token embedding
changes; teacher and student use exactly the same weights. It is not a trained
instruction teacher. It must not be described as an untouched HF checkpoint.

Copy the probe into a new artifact directory before submission. Inspect and
run the batch script with `OUTPUT --dry-run`, check `bash -n`, then submit
with `sbatch --output=OUTPUT/job-%j.log SCRIPT OUTPUT`. Existing outputs are
never overwritten by the preparation or rank writers. Running jobs consume
the artifact copy, not later edits to the probe.

The diagnostic compares full attention, uniform 8-global layers with and
without sinks, uniform 12-global layers, all-SWA, and 32 individual global
layer restorations. The window is 8192, with four prefix sinks where enabled.
Full-vocabulary forward KL is measured on sampled positions, separately for
late tokens and synthetic recall-answer tokens. No full sequence-by-vocabulary
logit tensor is materialized. Two standalone long examples reuse Gigatoken
IDs and segment boundaries; no synthetic dependencies are created by joining
unrelated packed examples. Synthetic recall uses its own recorded seed.

This is an **unadapted mask screen**, not the adapted selection algorithm in
https://arxiv.org/html/2512.20569v1. Its convenience calibration examples are
not held-out evaluations, and scores must not be reported as RULER accuracy.
Do not select a production architecture from this screen alone.

Subsequent pilot stages, contingent on the controlled screen:

1. Check full/local parity inside the window and investigate implementation
   discrepancies before attributing degradation to SWA capacity. Verify cached
   inference against the training path before evaluating distilled weights.
2. Build disjoint train/calibration/validation manifests with natural long
   documents and cross-window dependencies, covering 16K/32K/64K. Keep task
   answers and late-token KL separately visible. Never tune on reported evals.
3. Align SWA attention-block outputs to the frozen full teacher, then run
   end-to-end distribution matching. Preserve fp32 optimizer/reduction settings.
4. Rank global-layer restorations after equal adaptation budgets; compare
   selected eight-global and twelve-global layouts with uniform controls under
   matched distillation budgets. Stop selection only after held-out rankings
   and validation stabilize, not solely because calibration KL drops.
5. Evaluate recall and short-context retention before SFT and before extending
   to 128K. The teacher's native 64K support does not validate 128K targets.

Keep the existing SFT run untouched as a baseline. Pilot artifacts belong in
the bench artifact tree; shared model and dataset caches are never removed.

## Adapted pilot

The repository-owned `tools/apertus_swa_distill.py` uses PRIME-RL's native
model/FSDP loader, activation checkpointing, and global gradient clipping.
`scripts/lumi_apertus_swa_distill.sbatch ROOT smoke` prepares data and runs an
end-to-end smoke; `ROOT pilot` is a three-element Slurm array, gated by smoke
success: all-SWA, uniform eight-global, and uniform twelve-global controls.
Copy both entrypoints into a fresh ROOT under artifacts/training, inspect
`ROOT smoke --dry-run` and `ROOT pilot --dry-run`, and use bash -n before sbatch.
The pilot array must use afterok on the smoke job, with kill-on-invalid-dep=yes.

All runs use identical data/order and a frozen full-attention pre-SFT teacher
with the native 64K RoPE. Stage 1 trains attention parameters only for eight
steps against normalized attention-output MSE; FFNs, embeddings and output
head are frozen. Stage 2 trains all student parameters for 32 steps against
forward KL. The optimizer and reductions stay fp32; learning rate is 1e-5.
This is a deliberately small adaptation pilot, not the paper's full token budget.

Each step uses eight independent documents, alternating 16K and 32K, and
supervises the full vocabulary at 64 random positions plus 64 late positions
and all synthetic answer positions. This avoids a sequence-by-vocabulary
logit allocation. Processed tokens and supervised positions are different;
do not report the former as dense KL supervision. Validation uses eight
held-out groups at 16K/32K/64K and reports natural/recall and late/answer metrics
separately. Natural tokens reuse Gigatoken IDs with original segment bounds;
synthetic examples use recorded seeds. Prefix hashes group common natural
variants before splitting. This is not general semantic deduplication.

Checkpoints use PyTorch DCP with a top-level model key and, for the final
checkpoint, optimizer state. They are pilot checkpoints, not native SFT resume
directories. Only a post-save COMMITTED marker establishes a completed save.
No automatic checkpoint pruning is performed. Resume/export support must
explicitly preserve this format; do not feed these directly to the SFT launcher.

A successful smoke includes alignment and KL backward passes and a save/load
between stages. Longer jobs cannot start if smoke fails. Model weights,
shared caches, and dataset sources are never automatically deleted. The only
cleanup is the bench-owned scratch helper's identity-checked private directory.

After this pilot, use the adapted all-SWA checkpoint for equal-budget
single-global-layer restoration experiments. The unadapted screening ranking
must not be presented as the adapted selection result. Final selected layouts
still require comparison with the matched uniform controls before SFT.

For the short distillation smoke on LUMI, use `sbatch --partition=dev-g --time=00:45:00`; check current partition limits/availability first. Keep longer pilot arrays on standard-g.


The pilot snapshots apertus_buffers.py beside its entrypoint and enables the
same native loader fix locally in its process. The active SFT runtime checkout
is not edited. Retry roots may share immutable prepared data and model aliases;
require both the data manifest and all four model configs before skipping data
preparation. Preserve failed attempts and their logs.

Attention alignment captured inside checkpointed FSDP blocks must retain a zero-valued gradient connection to the final hidden-state output. This makes backward traverse the normal FSDP output boundaries and unshard parameters before checkpoint recomputation; it does not change the alignment objective. The smoke must complete both backward stages and checkpoint reload before pilot jobs are released.

Apertus xIELU parameters can inherit BF16 from the checkpoint config despite an FP32 optimizer dtype. Normalize parameters to the requested optimization dtype before FSDP, without changing optimizer/reduction settings or persistent buffer dtypes. Test with a BF16 checkpoint config. Alignment must call both the final norm and its grouped output head; use a single projected token as the zero-valued backward anchor. Smoke covers consecutive 16K and 32K steps in both stages.

The two-model pilot uses activation checkpointing without activation offloading. Keep the 32K smoke requirement and check host memory through the stage handoff, as well as peak GPU memory.

Alignment hooks collect only during the explicit model forward and release their dictionary before backward. Do not capture recomputation outputs: keeping those graph references can accumulate memory across checkpoint recomputation.

Reserve 384 GiB host memory per pilot node: DCP optimizer checkpoint saves raise host RSS above the steady training allocation. On a pending Slurm job, MinMemoryNode updates take integer MiB (393216), not a G-suffixed string.

## Fresh twelve-global extended run

`tools/apertus_swa_extend.py` starts teacher and twelve-global student from the
original pre-SFT Apertus initialization. Training rejects --checkpoint; that
argument is reserved for export. No distilled pilot weights are loaded.
The pilot directory supplies original model aliases and groups to exclude from
the new dataset; it does not supply training checkpoint weights.

Train attention only for 32 alignment updates at LR 1e-5, then all parameters
for 256 KL updates with a fresh AdamW optimizer and eight-update warmup to
LR 5e-6. Sequences cycle through 8K/16K/32K/32K. FP32 optimizer/reduction remain
unchanged. Save after alignment and every 64 KL updates without pruning.

Preparation draws 1,088 fresh natural document groups across packed v7 chunks,
excluding all old pilot prefix groups: 1,024 train and 64 validation. One single-
or two-record retrieval variant is created per parent, with varied insertion
depths. Natural parents and retrieval variants stay in the same split. Packed
shard provenance is recorded; this is not an upstream source-balanced corpus.

Initial/final validation uses all 128 held-out examples at 8K/16K/32K/64K.
Pre-SFT selection uses held-out teacher KL and natural-text NLL. Generation
diagnostics are disabled by default; RULER and instruction/agent evaluation
are deferred until after SFT. Native 64K distillation does not validate 128K.

Snapshot the extended tool, original pilot tool and buffer helper with both
lumi_apertus_swa_extend scripts. Dry-run ROOT smoke, then submit on dev-g with
a 45-minute walltime. Smoke prepares the data if needed and exercises two
alignment and two KL steps, including checkpoint reload checks. Release ROOT train only after
smoke succeeds. The project has MaxSubmitJobs=0 for CPU partitions, so do not
submit preparation/export to small or standard; use an allowed GPU allocation.
The IO script supports original pilot baseline export, smoke export, and final
export. Model-only DCP loading excludes optimizer state from the HF export.

SFT is a fresh run from the validated HF export. Do not use these DCP files as
native SFT resume state. Compare fresh initial/final results and pilot baselines,
use held-out teacher KL and text loss for selection, and validate sink-aware
inference plus the 128K RoPE configuration before SFT submission.

FSDP generation must keep all ranks on the same model and forward-call count. Use a shared generation cap plus an all-rank finished reduction; locally finished examples continue dummy forwards while their recorded output is frozen. Never break independently on EOS, newline or per-example token budgets.

For this run, defer RULER and instruction/agent evaluation until after SFT. Pre-SFT selection uses held-out teacher KL, text-loss retention across lengths, and numerical/export checks. Custom free-generation traces are diagnostic only, not model-selection evidence.

Fresh alignment uses 16K/32K inputs: at <=8K the original student and teacher match exactly and the alignment gradient can legitimately be zero. Include 8K retention examples in the subsequent KL stage. Pre-SFT generation is opt-in only (--generation-diagnostics) and is not a selection criterion; generation diagnostics must also honor model EOS IDs, which can differ from the chat tokenizer EOS.

### Authorized v7 SFT handoff

After the fresh run and HF export complete, `lumi_apertus_distilled_sft_handoff.sbatch`
runs the frozen `launch_apertus_distilled_sft.py`. It requires complete paired
initial/final panels, finite metrics, stable teacher values, exact alignment
reload, lower KL at 16K/32K/64K for natural and recall samples, and no mean
natural NLL increase above 0.02 nats at any length. These are conservative
automatic launch gates, not significance tests. A failure requires review.

The 128K alias keeps original BF16 exported tensors and twelve-global/sink4
layout. It sets Llama-3 RoPE factor 16 (from native factor 8), preserving theta
12,000,000, original length 8192 and frequency-band factors. All layers use
true per-sample positions; sliding windows remain 8192 plus four prefix sinks.
The alias requests FP32 model construction to avoid BF16 xIELU parameter
initialization; optimizer and reduction precision remain unchanged.

Invoke the native launcher from the validated isolated runtime, because its
submit script overrides `slurm.project_dir` with its own checkout. Native
dry-runs precede submission. A separate two-step 128K CP4 real-data smoke
must exit successfully before the sixteen-node v7 SFT starts. Both load the
same final distillation export; SFT never resumes smoke weights. The handoff
records submitted IDs and refuses duplicate submission attempts. It deletes
nothing. RULER remains a post-SFT quality evaluation.

When submitting child training jobs from a Slurm handoff allocation, remove
SLURM_*, SBATCH_* and SRUN_* variables from the sbatch subprocess environment.
Otherwise the handoff memory limit can propagate to srun steps: a 480 GiB
training allocation was constrained to 32 GiB at step level. Check both
allocation and step AllocTRES in sacct when diagnosing host OOM.

For a data-repair/LR comparison, launch_sft_after_dataset.py requires a completed
Gigatoken manifest with a matching _READY hash, derives one-epoch steps and
5% warmup, then native dry-runs and submits from the validated sink runtime.
The paired-eval SFT template starts watch_sft_checkpoint_evals.py on the batch
host, pins eval checkpoints, and performs a final scan. Do not rely on the
legacy quick-eval switch for the paired step50/250 schedule. Child sbatch
submissions must clear SLURM_*, SBATCH_* and SRUN_* inherited variables.
