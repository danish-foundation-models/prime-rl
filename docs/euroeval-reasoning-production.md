# Danish EuroEval blind production

`lumi_euroeval_reasoning_full.sbatch` runs eight independent array shards. Each
shard owns a one-node Qwen3.8-27B service with four TP2 replicas and 32 concurrent
requests per replica. The service is reused from the native Qwen launcher;
all data behavior lives in `dfm-sdg/sdg/packs/euroeval_reasoning/production.py`.

Read the pack's `PRODUCTION.md` for preparation, freezing, preflight, retries,
filtering and outputs. Set RUN_DIR to the prepared run, verify runtime hashes,
and dry-run before submitting its frozen launcher. The image, model revision,
HF cache and BF16/FP32 service contract are unchanged from the supported Qwen
service. Generation has a 32768-token allowance inside a 65536-token context.

Each array task has an independent allocation lock and job-specific service
paths. Cleanup kills only its own client and server process groups. If a task
hits its 24-hour allocation limit or fails, preserve its ledgers and resubmit
only that array index against the same immutable run directory once its old
allocation has exited. The client reuses saved generation/review stages and
stops after the configured per-source attempt limits. No unrelated campaign is
changed and no training job is submitted.

The prepared inputs must use the pinned evaluator's native user prompts and localized
answer contracts. Require a full-corpus `native-prompt-equivalence.json` receipt in
addition to tokenizer preflight. QA's three-word maximum belongs in the teacher's
prompt and the answer checks, so the teacher can reason about a compliant final
answer. Prompt changes require a new immutable run; preserve prior attempts separately.
