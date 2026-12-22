"""Generate the LUMI configs that continue Munin 2.0 RL and launch Munin 2.1.

Training semantics come from the exact config of the segment that produced Munin 2.0
(configs/gefion/runs/r5/attempt_12/rl.toml: GRPO + zero_truncated_reward/mask_runaway_turns,
LR 2e-6 with stochastic bf16 rounding, score centering + TIS 2.0, 16k completions, live
repetition stop, stagger_harnesses, the oracle task lists). The LUMI runtime comes from r22
(rl_nemotron_super_r5_128k_16t24i_sc_full200_bs512_r22.toml, branch feat/r22-config-20261025):
deployment, slurm, env_vars, the whole inference section (gfx90a profile, overlay, llm-d
router, BF16 serving) and the trainer env vars. Sandboxes use the Hetzner gateway, whose guest
relay is 10.42.0.2:8092, as on Gefion.

Munin 2.1 selects its environment mix from `/scratch/project_465002751/rasmus/dfm-envs/catalog.yaml`
(profile `munin-2.1`) and keeps strictly the existing three agent harnesses (`opencode`, `pi`,
`bash`).

Usage: uv run python configs/lumi/munin2/make_lumi_configs.py R22_TOML OUT_DIR
"""

import copy
import hashlib
import os
import sys
import tomllib
from pathlib import Path

import tomli_w

REPO = Path(__file__).resolve().parents[3]
GEFION = REPO / "configs/gefion/runs/r5/attempt_12/rl.toml"
DFM_ENVS_DIR = Path(os.environ.get("DFM_ENVS_DIR", "/scratch/project_465002751/rasmus/dfm-envs"))

MODEL = (
    "/scratch/project_465002751/.cache/huggingface/hub/models--danish-foundation-models--munin-2.0/"
    "snapshots/f357ab54bb2ee87bb69984afb29ab092284707f5"
)
CONVERSION = "/scratch/project_465002751/rasmus/artifacts/training/munin-2.0-rl-conversion-20261123/conversion"
HETZNER_GUEST_RELAY = "http://10.42.0.2:8092"

PATH_MAP = [
    (
        "/dcai/projects/iu_0145/lumi-mirror/rasmus/artifacts/training/nemotron-super-r5-rl-scale-20260917/offline-compaction-20260922/",
        "/scratch/project_465002751/rasmus/artifacts/training/munin-2.1-offline-manifests-20261207/",
    ),
    ("/dcai/projects/iu_0145/lumi-mirror/oliver/data/bird", "/scratch/project_465002751/rasmus/artifacts/datasets/bird"),
    ("/dcai/projects/iu_0145/lumi-mirror/", "/scratch/project_465002751/"),
    ("/dcai/projects/iu_0145/rasmus/manifests/", "/scratch/project_465002751/rasmus/artifacts/manifests/"),
]

PI_VERSION = "0.84.4"
EARLY_COMPACTION = {"fraction": 0.5, "min_tokens": 24576, "max_tokens": 49152}
ROLLOUT_TIMEOUT = 14400.0
UCLOUD_TTL_SECONDS = 21600
INFRA_ERROR_WINDOW = 400
MAX_INFRA_ERROR_RATE = 0.5
MAX_STEP_STALL_SECONDS = 7200.0
MAX_FIRST_STEP_STALL_SECONDS = 10800.0
ALLOWED_HARNESSES = ("opencode", "pi", "bash")
ALLOWED_CATALOG_HARNESSES = (*ALLOWED_HARNESSES, "null")

REPETITION_DETECTION = {
    "min_pattern_size": 16,
    "max_pattern_size": 256,
    "min_count": 6,
}
LOOP_PENALTY = {
    "zero_reward": True,
    "zlib_threshold": 0.08,
    "window_chars": 2048,
    "stride_chars": 256,
}
AGENTIC_EDIT_CATEGORIES = frozenset({"swe", "greenfield", "security", "perf", "procedural", "terminal"})


def remap(value):
    if isinstance(value, dict):
        return {k: remap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v) for v in value]
    if isinstance(value, str):
        for old, new in PATH_MAP:
            if value.startswith(old):
                value = new + value[len(old) :]
        if "/dcai/" in value:
            raise ValueError(f"unmapped Gefion path: {value}")
    return value


def set_sandbox_label(sources, label):
    for source in sources:
        runtime = source.get("env", {}).get("agent", {}).get("runtime", {})
        if runtime.get("type") == "ucloud":
            assert runtime["guest_relay_url"] == HETZNER_GUEST_RELAY, source["name"]
            assert source["env"]["interception"]["guest_relay_url"] == HETZNER_GUEST_RELAY, source["name"]
            runtime.setdefault("labels", {})["run"] = label
            runtime["ttl_seconds"] = UCLOUD_TTL_SECONDS


def set_compaction(sources, *, early):
    """Pi 0.84.4 compacts during the run (0.84.1 only after it ends) and skips the useless
    post-run summary. Train sources also compact half of the tasks early, so summaries and
    post-compaction turns get trained (artifacts/analysis/munin2-loop-audit-20261202)."""
    for source in sources:
        harness = source.get("env", {}).get("agent", {}).get("harness", {})
        if harness.get("id") == "pi" and harness.get("compaction"):
            harness["version"] = PI_VERSION
            harness["skip_final_compaction"] = True
        if not early:
            continue
        if harness.get("id") in ("pi", "opencode") and harness.get("compaction"):
            harness["early_compaction"] = dict(EARLY_COMPACTION)
        elif harness.get("id") == "bash" and "compaction" in harness:
            harness["compaction"]["early"] = dict(EARLY_COMPACTION)


def set_rollout_timeout(sources):
    """Gefion's 7200 s rollout budget is 30-40K tokens short at LUMI's ~15 tok/s per sequence:
    the smoke run timed out 15 of 26 compacted bash episodes, and timed-out episodes give no
    gradient. max_off_policy_steps still cancels a rollout that outlives ~11 steps."""
    for source in sources:
        timeout = source.get("env", {}).get("agent", {}).get("timeout", {})
        if timeout.get("rollout") == 7200.0:
            timeout["rollout"] = ROLLOUT_TIMEOUT


def set_loop_and_behavior_fixes(cfg):
    """Apply the Munin 2.0 loop/paraphrase detection and GRPO improvements:
    - Raise engine repetition_detection max_pattern_size 64 -> 256 (auto-propagated to degenerate_turns).
    - Zero trajectory reward on engine-repetition / sliding-window zlib loops (no raw negative
      turn-advantage injection, keeping all policy updates zero-mean and group-balanced).
    - Enable token-length-weighted GRPO baseline (upstream #3789) so per-token advantages are
      exact zero-mean across variable-length multi-turn trajectories.
    - Enable unverified-final-edit behavior penalty on agentic coding/terminal sources.
    """
    orch = cfg["orchestrator"]
    extra_body = orch.setdefault("train", {}).setdefault("sampling", {}).setdefault("extra_body", {})
    extra_body["repetition_detection"] = dict(REPETITION_DETECTION)

    orch_algo = orch.setdefault("algo", {})
    if orch_algo.get("type", "grpo") == "grpo":
        orch_algo["loop_penalty"] = dict(LOOP_PENALTY)
        orch_algo["length_weighted_baseline"] = True

    for source in orch["train"]["source"]:
        algo = source.get("algo")
        if isinstance(algo, dict) and algo.get("type", "grpo") == "grpo":
            algo["loop_penalty"] = dict(LOOP_PENALTY)
            algo["length_weighted_baseline"] = True
            if (
                source.get("balance_category") in AGENTIC_EDIT_CATEGORIES
                or source.get("env", {}).get("agent", {}).get("runtime", {}).get("type") == "ucloud"
            ) and "behavior_penalty" in algo:
                algo["behavior_penalty"]["penalize_unverified_final_edit"] = True


def _apply_common_lumi_runtime(cfg, r22, *, run_name, job_name):
    cfg.pop("resume", None)
    cfg["output_dir"] = r22["output_dir"]
    cfg["max_steps"] = 200
    cfg["run"] = {"name": run_name}
    cfg["model"] = {"name": MODEL}
    for key in ("deployment", "slurm", "env_vars", "inference", "ckpt"):
        cfg[key] = copy.deepcopy(r22[key])
    infer_env = cfg.get("inference", {}).get("env_vars", {})
    if "PRIME_RL_SUPER_PROFILE" in infer_env or "PRIME_RL_SUPER_RELOAD_OVERLAY" in infer_env:
        raise ValueError(
            "Retired r71 base config detected (PRIME_RL_SUPER_PROFILE/PRIME_RL_SUPER_RELOAD_OVERLAY). "
            "Pass the r72 rl_nemotron_super_r5_128k_16t24i_sc_full200_bs512_r22.toml instead."
        )
    if infer_env.get("PRIME_RL_INFERENCE_PROFILE") != "nemotron-super-gfx90a":
        raise ValueError(
            f"Expected r72 PRIME_RL_INFERENCE_PROFILE='nemotron-super-gfx90a', got {infer_env.get('PRIME_RL_INFERENCE_PROFILE')!r}"
        )
    cfg["slurm"]["job_name"] = job_name
    cfg["trainer"]["env_vars"] = copy.deepcopy(r22["trainer"]["env_vars"])
    cfg["trainer"]["env_vars"].setdefault("MALLOC_ARENA_MAX", "4")
    cfg["trainer"]["model"]["conversion_dir"] = CONVERSION
    cfg = remap(cfg)
    cfg["orchestrator"]["concurrency"]["max_inflight"] = 1500
    cfg["orchestrator"]["infra_error_window"] = INFRA_ERROR_WINDOW
    cfg["orchestrator"]["max_infra_error_rate"] = MAX_INFRA_ERROR_RATE
    cfg["orchestrator"]["max_step_stall_seconds"] = MAX_STEP_STALL_SECONDS
    cfg["orchestrator"]["max_first_step_stall_seconds"] = MAX_FIRST_STEP_STALL_SECONDS
    return cfg


def build(gefion, r22, *, run_name, label):
    cfg = _apply_common_lumi_runtime(copy.deepcopy(gefion), r22, run_name=run_name, job_name="munin2-rl-r1")
    orch = cfg["orchestrator"]
    set_compaction(orch["train"]["source"], early=True)
    set_compaction(orch["eval"]["source"], early=False)
    set_rollout_timeout(orch["train"]["source"])
    set_rollout_timeout(orch["eval"]["source"])
    # Lean 4 proofs solve quickly (r13: 25/25 wins finished in <=70k tot tok, <=61 turns, <=42m),
    # whereas inheriting scaleswe's 300k-tok/300-turn/4h budget let failing siblings grind for 2-3h
    # and hold mixed groups open until the step-stall watchdog tripped.
    for source in orch["train"]["source"]:
        if source["name"].startswith("numina-lean-verified"):
            agent = source.get("env", {}).get("agent", {})
            agent["max_turns"] = 64
            agent["max_total_tokens"] = 100000
            agent.setdefault("timeout", {})["rollout"] = 3600.0
    set_loop_and_behavior_fixes(cfg)
    set_sandbox_label(orch["train"]["source"], label)
    set_sandbox_label(orch["eval"]["source"], label)
    return cfg


def _existing_train_groups(sources):
    """Map base env name -> list of existing source dicts from Gefion r5."""
    groups: dict[str, list[dict]] = {}
    for src in sources:
        name = src["name"]
        base = name
        for suffix in ("-opencode", "-pi", "-bash"):
            if name.endswith(suffix):
                base = name[: -len(suffix)]
                break
        groups.setdefault(base, []).append(src)
    return groups


def _template_by_harness(sources, base_name: str) -> dict[str, dict]:
    out = {}
    for src in sources:
        for h in ALLOWED_HARNESSES:
            if src["name"] == f"{base_name}-{h}":
                out[h] = src
    if len(out) != len(ALLOWED_HARNESSES):
        raise KeyError(f"Expected templates for {base_name} across {ALLOWED_HARNESSES}, got {sorted(out)}")
    return out


def build_from_catalog(gefion, r22, *, profile_name: str, run_name: str, label: str, job_name: str):
    """Build a LUMI RL config selecting train/eval sources from dfm-envs/catalog.yaml."""
    if str(DFM_ENVS_DIR) not in sys.path:
        sys.path.insert(0, str(DFM_ENVS_DIR))
    from dfm_envs.catalog import load_catalog

    catalog = load_catalog(DFM_ENVS_DIR / "catalog.yaml")
    errors = catalog.validate()
    if errors:
        raise ValueError("dfm-envs catalog validation failed:\n" + "\n".join(errors))

    cfg = _apply_common_lumi_runtime(copy.deepcopy(gefion), r22, run_name=run_name, job_name=job_name)
    orch = cfg["orchestrator"]
    profile = catalog.profiles[profile_name]

    base_train = orch["train"]["source"]
    existing_train = _existing_train_groups(base_train)
    swe_templates = _template_by_harness(base_train, "scaleswe")
    terminal_templates = _template_by_harness(base_train, "tmax")
    null_container_template = copy.deepcopy(swe_templates["bash"])
    null_container_template["env"]["agent"]["harness"] = {"id": "null"}
    # Containerized null-harness envs (e.g. SciCodeEnv) do not edit files with shell tools.
    if isinstance(null_container_template.get("algo"), dict):
        null_container_template["algo"].pop("behavior_penalty", None)

    new_train_sources: list[dict] = []
    seed_cursor = 2100
    for entry, item in catalog.select_profile(profile_name, split="train"):
        category = item.balance_category or entry.category
        merged_args = {**entry.default_taskset_args, **item.taskset_args}
        harnesses = item.harnesses if item.harnesses is not None else entry.harnesses
        if harnesses:
            bad = set(harnesses) - set(ALLOWED_CATALOG_HARNESSES)
            if bad:
                raise ValueError(
                    f"Disallowed harnesses {sorted(bad)} on {entry.name}; allowed: {ALLOWED_CATALOG_HARNESSES}"
                )

        if entry.name in existing_train:
            group = existing_train[entry.name]
            per_source_ratio = (item.ratio / len(group)) if item.ratio is not None else None
            for src in group:
                cloned = copy.deepcopy(src)
                cloned["balance_category"] = category
                if per_source_ratio is not None:
                    cloned["ratio"] = per_source_ratio
                if item.max_off_policy_steps is not None:
                    cloned["max_off_policy_steps"] = item.max_off_policy_steps
                if merged_args:
                    cloned["env"]["taskset"].update(merged_args)
                new_train_sources.append(cloned)
            continue

        if entry.taskset_id == "nemo_local":
            cloned = copy.deepcopy(existing_train["nemo-instruction"][0])
            cloned["name"] = entry.name
            cloned["balance_category"] = category
            if item.ratio is not None:
                cloned["ratio"] = item.ratio
            if item.max_off_policy_steps is not None:
                cloned["max_off_policy_steps"] = item.max_off_policy_steps
            cloned["env"]["taskset"] = {"id": entry.taskset_id, **merged_args}
            sampler = cloned.get("curriculum", {}).get("sampler")
            if isinstance(sampler, dict):
                sampler["shared_group"] = entry.name
                sampler["seed"] = seed_cursor
                seed_cursor += 1
            new_train_sources.append(cloned)
            continue

        if category == "math" and not harnesses:
            cloned = copy.deepcopy(existing_train["i3-math"][0])
            cloned["name"] = entry.name
            cloned["balance_category"] = category
            if item.ratio is not None:
                cloned["ratio"] = item.ratio
            if item.max_off_policy_steps is not None:
                cloned["max_off_policy_steps"] = item.max_off_policy_steps
            taskset_cfg = {"id": entry.taskset_id, **merged_args}
            taskset_cfg.setdefault("network_allow", ["*"])
            cloned["env"]["taskset"] = taskset_cfg
            sampler = cloned.get("curriculum", {}).get("sampler")
            if isinstance(sampler, dict):
                sampler["shared_group"] = entry.name
                sampler["seed"] = seed_cursor
                seed_cursor += 1
            new_train_sources.append(cloned)
            continue

        # New catalog env: instantiate across its configured harnesses (opencode/pi/bash, or
        # existing null harness for pure-chat containerized envs like SciCodeEnv).
        templates = terminal_templates if category in ("terminal", "procedural", "perf") else swe_templates
        selected_harnesses = harnesses or ALLOWED_HARNESSES
        per_source_ratio = (item.ratio / len(selected_harnesses)) if item.ratio is not None else None
        for h in selected_harnesses:
            cloned = copy.deepcopy(null_container_template if h == "null" else templates[h])
            cloned["name"] = entry.name if h == "null" else f"{entry.name}-{h}"
            cloned["balance_category"] = category
            if per_source_ratio is not None:
                cloned["ratio"] = per_source_ratio
            if item.max_off_policy_steps is not None:
                cloned["max_off_policy_steps"] = item.max_off_policy_steps
            cloned["env"]["taskset"] = {"id": entry.taskset_id, **merged_args}
            # New catalog envs default to registry images (never inherit tmax's recipe-index
            # `image_reference_type = "name"` unless the catalog explicitly sets it).
            runtime = cloned.get("env", {}).get("agent", {}).get("runtime")
            if isinstance(runtime, dict) and runtime.get("type") == "ucloud":
                runtime["image_reference_type"] = entry.image_reference_type or "registry"
                if not entry.network_restricted:
                    runtime["network_access"] = True
                    runtime.pop("allow", None)
                    runtime.pop("block", None)
                if entry.resource_class == "dedicated":
                    runtime["resource_class"] = "dedicated"
                    runtime["managed_agent"] = False
                    runtime["park_interactive"] = False
                    runtime["cpu"] = max(1, int(round(float(runtime.get("cpu", 2)))))
            sampler = cloned.get("curriculum", {}).get("sampler")
            if isinstance(sampler, dict):
                sampler["shared_group"] = entry.name
                sampler["seed"] = seed_cursor
                seed_cursor += 1
            new_train_sources.append(cloned)

    # Assemble eval sources: preserve existing evals and add any newly selected catalog evals.
    existing_eval = {src["name"]: src for src in orch["eval"]["source"]}
    swebench_eval_template = existing_eval["swebench-verified"]
    chat_eval_template = existing_eval["aime25"]
    new_eval_sources: list[dict] = []
    eval_name_map = {"senior-swe-bench": "senior-swe-bench-glm53-judge", "browsecomp-plus": "browsecomp-plus-bm25-glm"}
    for entry, item in catalog.select_profile(profile_name, split="eval"):
        lookup = eval_name_map.get(entry.name, entry.name)
        if lookup in existing_eval:
            new_eval_sources.append(copy.deepcopy(existing_eval[lookup]))
            continue
        template = swebench_eval_template if entry.harnesses else chat_eval_template
        cloned = copy.deepcopy(template)
        cloned["name"] = entry.name
        taskset_cfg = {"id": entry.taskset_id, **entry.default_taskset_args, **item.taskset_args}
        if not entry.harnesses:
            taskset_cfg.setdefault("network_allow", ["*"])
        cloned["env"]["taskset"] = taskset_cfg
        if item.num_examples is not None:
            cloned["num_examples"] = item.num_examples
        new_eval_sources.append(cloned)

    orch["train"]["source"] = new_train_sources
    orch["eval"]["source"] = new_eval_sources
    orch["concurrency"]["category_targets"] = dict(profile.category_targets)

    set_compaction(orch["train"]["source"], early=True)
    set_compaction(orch["eval"]["source"], early=False)
    set_rollout_timeout(orch["train"]["source"])
    set_rollout_timeout(orch["eval"]["source"])
    # Lean 4 proofs solve quickly (r13: 25/25 wins finished in <=70k tot tok, <=61 turns, <=42m),
    # whereas inheriting scaleswe's 300k-tok/300-turn/4h budget let failing siblings grind for 2-3h
    # and hold mixed groups open until the step-stall watchdog tripped.
    for source in orch["train"]["source"]:
        if source["name"].startswith("numina-lean-verified"):
            agent = source.get("env", {}).get("agent", {})
            agent["max_turns"] = 64
            agent["max_total_tokens"] = 100000
            agent.setdefault("timeout", {})["rollout"] = 3600.0
    set_loop_and_behavior_fixes(cfg)
    set_sandbox_label(orch["train"]["source"], label)
    set_sandbox_label(orch["eval"]["source"], label)
    return cfg


def rightsize_8t16i(cfg, *, run_name, label, job_name="munin2-1-rl-8t16i"):
    """Right-sized 24-node (8t + 16i) production layout for long LUMI runs.

    Eight trainer nodes with activation offloading and 16 TP8/EP8 BF16
    replicas. The orchestrator adapts rollout concurrency to engine and
    sandbox pressure.
    """
    cfg = copy.deepcopy(cfg)
    cfg["run"] = {"name": run_name}
    cfg["deployment"]["num_train_nodes"] = 8
    cfg["deployment"]["num_infer_replicas"] = 16
    # Trainer nodes now stay flat at ~145-165 GiB / 480 GiB (>315 GiB free), whereas
    # inference nodes allocate 192 GiB CPU KV offload + 8 TP workers (~350-390 GiB).
    # Keeping the orchestrator on trainer rank 0 avoids the 480 GiB OOM on ORCH_ADDR
    # while env-servers remain sharded across all 16 inference nodes.
    cfg["deployment"]["orchestrator_on_inference"] = False
    cfg["slurm"]["time"] = "48:00:00"
    cfg["slurm"]["job_name"] = job_name
    # RCCL INFO logs every collective on this stack, producing tens of
    # gigabytes of duplicate job output. Keep warnings from every subsystem.
    cfg["env_vars"]["NCCL_DEBUG"] = "WARN"
    cfg["env_vars"].pop("NCCL_DEBUG_SUBSYS", None)
    cfg["env_vars"]["PRIME_RL_PACK_MEMFD"] = "1"
    cfg["env_vars"]["PRIME_RL_ALIGN_MICROBATCHES"] = "1"
    cfg["env_vars"]["PRIME_RL_COMPACT_TOPK"] = "1"
    cfg["env_vars"]["PRIME_RL_OVERLAP_RESUME"] = "1"
    cfg["env_vars"]["PRIME_RL_SEQUENTIAL_DCP_LOAD"] = "1"
    # Keep the stock gfx90a export intact for older runs. The preparation
    # script publishes this exact revision plus patch under a new path.
    inference_env = cfg["inference"]["env_vars"]
    # Envoy retires idle backend connections after 60s, ahead of the server.
    inference_env["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"] = "90"
    base = Path(inference_env["PRIME_RL_VLLM_OVERLAY"])
    if base.name != "92c722822f2a0e42eaaca112c0854217c809f1df" or base.parent.name != "vllm-overlays":
        raise ValueError(f"Munin 2.1 EP8 tuning requires the pinned r72 gfx90a overlay, got {base}")
    patch = Path(__file__).with_name("gfx90a-ep8.patch")
    digest = hashlib.sha256(patch.read_bytes()).hexdigest()[:12]
    inference_env["PRIME_RL_VLLM_OVERLAY"] = str(
        base.parents[2] / "artifacts/runtime/munin2-vllm" / f"{base.name}-{digest}"
    )
    # Each EP rank needs 64 of 512 routed experts at initial load.
    # Policy broadcasts have a separate, existing rank-local reload filter.
    cfg["inference"]["vllm"]["enable_ep_weight_filter"] = True
    # A stale low KV gauge can keep winning the entire fleet's traffic.
    # Live request counts must outweigh this even between metric scrapes.
    cfg["inference"]["router"]["scorers"]["active-request-scorer"] = 4.0
    cfg["trainer"]["model"]["ac_offloading"] = {"max_inflight_activations": 2}
    cfg["ckpt"] = {"interval": 3, "keep_last": 3, "keep_interval": 24}
    cfg["orchestrator"]["eval"]["skip_first_step"] = True
    conc = cfg["orchestrator"]["concurrency"]
    conc["initial_inflight"] = 900
    conc["category_batch_tolerance"] = 4
    conc["category_max_surplus"] = 12
    conc["scheduler_refill_groups"] = 2
    conc["scale_isolated_preemptions"] = True
    conc["target_running_per_engine"] = 64
    set_sandbox_label(cfg["orchestrator"]["train"]["source"], label)
    set_sandbox_label(cfg["orchestrator"]["eval"]["source"], label)
    return cfg


def smoke(cfg, *, run_name, label, job_name="munin2-rl-hz-smoke"):
    """Hetzner end-to-end smoke at the scale of the r5 Hetzner smoke3: three updates at batch 128."""
    cfg = copy.deepcopy(cfg)
    cfg["max_steps"] = 3
    cfg["run"] = {"name": run_name}
    cfg["deployment"]["num_infer_replicas"] = 4
    cfg["slurm"]["time"] = "03:00:00"
    cfg["slurm"]["job_name"] = job_name
    cfg["ckpt"] = {"interval": 2, "keep_last": 1}
    orch = cfg["orchestrator"]
    orch["batch_size"] = 128
    orch["max_off_policy_steps"] = 1
    orch["infra_error_window"] = 128
    orch["max_step_stall_seconds"] = 5400.0
    orch["max_first_step_stall_seconds"] = 7200.0
    conc = orch["concurrency"]
    conc.update(initial_inflight=128, min_inflight=64, max_inflight=256, lookahead_batches=1)
    conc["category_targets"] = {k: max(2, v // 4) for k, v in conc["category_targets"].items()}
    orch["eval"]["interval"] = 2
    for source in orch["eval"]["source"]:
        source["num_examples"] = 1
        source.pop("interval", None)
        source.pop("group_size", None)
    set_sandbox_label(orch["train"]["source"], label)
    set_sandbox_label(orch["eval"]["source"], label)
    return cfg


def write(path, cfg, header):
    text = "".join(f"# {line}\n" if line else "#\n" for line in header.strip().splitlines())
    path.write_text(text + tomli_w.dumps(cfg))
    print(path)


def main():
    r22_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    gefion = tomllib.loads(GEFION.read_text())
    r22 = tomllib.loads(r22_path.read_text())
    full = build(
        gefion,
        r22,
        run_name="rl-munin2-lumi-r1-20261123",
        label="munin2-lumi-r1-20261123",
    )
    hz = smoke(
        full,
        run_name="rl-munin2-lumi-hetzner-smoke-r1-20261123",
        label="munin2-lumi-hetzner-smoke-r1-20261123",
    )
    source_note = """
Generated by configs/lumi/munin2/make_lumi_configs.py; edit the generator, not this file.
Continue Munin 2.0 (HF danish-foundation-models/munin-2.0 rev f357ab54bb = Gefion r5 step 100) on LUMI.
Training settings: configs/gefion/runs/r5/attempt_12/rl.toml + early compaction + loop penalty fixes.
LUMI runtime (deployment, slurm, env, BF16 inference stack, trainer env): r22.
Fresh AdamW state: the HF export has no optimizer moments; the stochastic-rounding residual starts at zero.
Sandboxes: Hetzner gateway (guest relay 10.42.0.2:8092); set UCLOUD_* in the worktree .env to it.
"""
    write(out_dir / "rl_munin2_lumi_16t24i_r1.toml", full, source_note)
    write(
        out_dir / "rl_munin2_lumi_16t4i_hetzner_smoke_r1.toml",
        hz,
        source_note + "Smoke: three updates at batch 128, four TP8 replicas, evals capped to one example.",
    )

    if (DFM_ENVS_DIR / "catalog.yaml").is_file():
        m21 = build_from_catalog(
            gefion,
            r22,
            profile_name="munin-2.1",
            run_name="rl-munin2-1-lumi-r1-20261204",
            label="munin2-1-lumi-r1-20261204",
            job_name="munin2-1-rl-r1",
        )
        m21_hz = smoke(
            m21,
            run_name="rl-munin2-1-lumi-hetzner-smoke-r1-20261204",
            label="munin2-1-lumi-hetzner-smoke-r1-20261204",
            job_name="munin2-1-rl-hz-smoke",
        )
        m21_note = (
            source_note
            + "Environment mix: selected from dfm-envs/catalog.yaml profile `munin-2.1` (harnesses: opencode, pi, bash).\n"
        )
        write(out_dir / "rl_munin2_1_lumi_16t24i_r1.toml", m21, m21_note)
        m21_8t16i = rightsize_8t16i(
            m21,
            run_name="rl-munin2-1-lumi-8t16i-r1-20261216",
            label="munin2-1-lumi-8t16i-r1-20261216",
            job_name="munin2-1-rl-8t16i",
        )
        write(
            out_dir / "rl_munin2_1_lumi_8t16i_r1.toml",
            m21_8t16i,
            m21_note + "Topology: right-sized 8t+16i (24 nodes, 48h wall time, ac_offloading, ckpt interval 3).\n",
        )
        write(
            out_dir / "rl_munin2_1_lumi_16t4i_hetzner_smoke_r1.toml",
            m21_hz,
            m21_note + "Smoke: three updates at batch 128, four TP8 replicas, evals capped to one example.",
        )


if __name__ == "__main__":
    main()
