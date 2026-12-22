"""Check the inference runtime and request slots before an RL launch.

Every rollout in flight may be waiting on a model call at once, so the replicas'
request slots (num_infer_replicas x vLLM max_num_seqs) must cover the
orchestrator's max_inflight; otherwise rollouts queue inside vLLM while their
sandboxes sit idle.
"""

import json
import sys
import tomllib
from pathlib import Path

resolved = Path(sys.argv[1])
if (resolved / "rl.json").is_file():
    # Single-node Slurm jobs run the combined launcher inside the allocation.
    rl = json.loads((resolved / "rl.json").read_text())
    orchestrator = rl["orchestrator"]
    inference = rl.get("inference") or {}
else:
    rl = tomllib.loads((resolved.parent / "rl.toml").read_text())
    orchestrator = json.loads((resolved / "orchestrator.json").read_text())
    inference = json.loads((resolved / "inference.json").read_text())
overlay_path = (inference.get("env_vars") or {}).get("PRIME_RL_VLLM_OVERLAY")
if overlay_path:
    overlay = Path(overlay_path)
    manifest = overlay / "FILES"
    files = manifest.read_text().splitlines() if manifest.is_file() else []
    if not (overlay / ".ready").is_file() or not files or any(not (overlay / file).exists() for file in files):
        script = "munin2" if overlay.parent.name == "munin2-vllm" else "vllm"
        raise SystemExit(
            f"Incomplete vLLM overlay {overlay}. Prepare it with bash scripts/lumi_prepare_{script}_overlay.sh"
        )
    print(f"Inference overlay ready: {overlay}")
rendered_replicas = sys.argv[2] if len(sys.argv) > 2 else None
replicas = int(rendered_replicas or rl.get("deployment", {}).get("num_infer_replicas", 1))
if replicas < 1:
    raise SystemExit(f"Invalid inference replica count {replicas}")
max_num_seqs = (inference.get("vllm") or {}).get("max_num_seqs")
max_inflight = (orchestrator.get("concurrency") or {}).get("max_inflight")
if max_num_seqs is None or max_inflight is None:
    print("Inference slot check skipped: max_num_seqs or max_inflight is not set")
    sys.exit(0)
slots = replicas * int(max_num_seqs)
if slots < int(max_inflight):
    raise SystemExit(
        f"Inference slots {replicas} x {max_num_seqs} = {slots} < max_inflight {max_inflight}; "
        f"set [inference.vllm] max_num_seqs >= {-(-int(max_inflight) // replicas)}"
    )
print(f"Inference slot check passed: {replicas} x {max_num_seqs} = {slots} >= max_inflight {max_inflight}")
