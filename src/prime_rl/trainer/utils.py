import ctypes
import gc
import math
import os
import pickle
import shutil
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from rich import print as rich_print
from rich.text import Text
from torch import Tensor, nn
from torchtitan.distributed.utils import clip_grad_norm_ as torch_clip_grad_norm_
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import get_ckpt_dir

if TYPE_CHECKING:
    from prime_rl.configs.trainer import OptimizerInBackwardOffloadConfig
    from prime_rl.trainer.optim import GradientOffloadManager

DEFAULT_TIMEOUT = timedelta(seconds=600)


def trim_process_memory(generation: int = 2) -> None:
    """Run a full Python GC cycle, flush PyTorch's pinned host allocator cache,
    and ask glibc to release free heap arenas to the OS."""
    gc.collect(generation)
    if torch.cuda.is_available() and hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def get_process_rss_gib() -> float:
    """Return this process's current resident set size (VmRSS) in GiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def get_node_host_rss_gib(world=None) -> tuple[float, float, int]:
    """Return ``(local_node_rss_gib, max_node_rss_gib, max_node_idx)`` summed over
    local ranks on each trainer node."""
    if world is None:
        world = get_world()
    local_rss = get_process_rss_gib()
    if not (dist.is_initialized() and world.world_size > 1):
        return local_rss, local_rss, 0
    node_idx = world.rank // world.local_world_size
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    node_rss = torch.zeros(world.num_nodes, dtype=torch.float64, device=device)
    node_rss[node_idx] = local_rss
    dist.all_reduce(node_rss, op=dist.ReduceOp.SUM)
    max_val, max_idx = node_rss.max(dim=0)
    return float(node_rss[node_idx].item()), float(max_val.item()), int(max_idx.item())


class GarbageCollection:
    """Controls Python garbage collection to avoid stragglers in distributed training.

    In multi-GPU training, Python's automatic GC can trigger unpredictably on one rank
    while others wait at a synchronization point, stalling the entire step. This class
    disables automatic GC and runs deterministic collections every `interval` steps so
    all ranks collect simultaneously.

    Based on the approach from torchtitan (https://arxiv.org/abs/2505.05713).
    """

    def __init__(self, interval: int = 50):
        assert interval > 0, "gc interval must be a positive integer"
        self.interval = interval
        gc.disable()
        self._collect()

    def run(self, step: int):
        if step > 0 and step % self.interval == 0:
            self._collect()

    def _collect(self, generation: int = 2):
        begin = time.monotonic()
        trim_process_memory(generation=generation)
        get_logger().debug(f"Collected garbage and trimmed heap in {format_time(time.monotonic() - begin)}")


def prepare_gradient_offload(
    manager: "GradientOffloadManager | None",
    gradient_scale: float,
    *,
    overlap_optimizer: bool,
) -> None:
    if manager is not None:
        manager.begin_step(gradient_scale, overlap_optimizer=overlap_optimizer)


def begin_backward(manager: "GradientOffloadManager | None", *, final_backward: bool) -> None:
    if manager is not None:
        manager.begin_backward(final_backward=final_backward)


def finish_backward(manager: "GradientOffloadManager | None", *, wait_for_copies: bool = False) -> None:
    if manager is not None:
        manager.finish_backward(wait_for_copies=wait_for_copies)


@torch.no_grad()
def scale_gradients_(manager: "GradientOffloadManager | None", model: nn.Module, factor: float) -> None:
    if manager is not None:
        manager.scale_(factor)
        return
    for param in model.parameters():
        if param.grad is not None:
            param.grad.mul_(factor)


def clip_grad_norm_(
    manager: "GradientOffloadManager | None",
    model: nn.Module,
    max_norm: float,
    ep_enabled: bool,
) -> Tensor:
    if manager is not None:
        grad_norm = manager.clip_grad_norm_(max_norm)
    else:
        grad_norm = torch_clip_grad_norm_(model.parameters(), max_norm=max_norm, ep_enabled=ep_enabled)
    return grad_norm.cuda() if grad_norm.device.type == "cpu" else grad_norm


def get_ckpt_disk_metrics(output_dir: Path) -> dict[str, float]:
    """
    Disk usage metrics for the checkpoint directory (<output_dir>/checkpoints).

    Intended to be called by trainer(s) on rank 0 and included in an existing
    monitors.log(...) call (once per step).
    """
    ckpt_dir = get_ckpt_dir(output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(ckpt_dir))
    total = float(usage.total) if usage.total else 0.0
    return {
        "system/ckpt_disk_free_gib": usage.free / 1024**3,
        "system/ckpt_disk_used_gib": usage.used / 1024**3,
        "system/ckpt_disk_total_gib": usage.total / 1024**3,
        "system/ckpt_disk_free_ratio": (usage.free / total) if total else 0.0,
    }


def bind_process_to_gpu_numa_node() -> None:
    """Pin this rank's CPUs to its GPU's NUMA node.

    Offloaded optimizer state is pageable host memory placed by first-touch, and the
    CPU optimizer pipeline is DRAM-bandwidth-bound; binding before the state is
    allocated keeps slabs, OMP threads, and pinned rings local to the socket the
    GPU hangs off. Must run before CPU optimizer state allocation and before the
    OMP thread pool spins up.
    """
    import pynvml

    logger = get_logger()
    device_id = torch.cuda.current_device()
    pynvml.nvmlInit()
    try:
        bus_id = pynvml.nvmlDeviceGetPciInfo(pynvml.nvmlDeviceGetHandleByIndex(device_id)).busId
    finally:
        pynvml.nvmlShutdown()
    if isinstance(bus_id, bytes):
        bus_id = bus_id.decode()
    domain, rest = bus_id.split(":", 1)
    sysfs_bus_id = f"{int(domain, 16):04x}:{rest}".lower()
    numa_node = int(Path(f"/sys/bus/pci/devices/{sysfs_bus_id}/numa_node").read_text())
    if numa_node < 0:
        logger.warning(f"GPU {device_id} ({sysfs_bus_id}) reports no NUMA node; skipping NUMA binding")
        return
    cpus: set[int] = set()
    for part in Path(f"/sys/devices/system/node/node{numa_node}/cpulist").read_text().strip().split(","):
        if "-" in part:
            start, end = part.split("-")
            cpus.update(range(int(start), int(end) + 1))
        else:
            cpus.add(int(part))
    os.sched_setaffinity(0, cpus)
    logger.info(f"Bound rank with GPU {device_id} to NUMA node {numa_node} ({len(cpus)} CPUs)")


def configure_cpu_optimizer_threads() -> None:
    available = os.sched_getaffinity(0)
    fair_share = (os.cpu_count() or len(available)) // get_world().local_world_size
    threads = max(1, min(len(available), fair_share))
    torch.set_num_threads(threads)
    get_logger().info(
        f"CPU optimizer uses {threads} intra-op threads "
        f"({len(available)} CPUs in this rank's affinity mask, {get_world().local_world_size} local ranks)"
    )


def setup_full_cpu_optimizer_offload(config: "OptimizerInBackwardOffloadConfig") -> None:
    if config.numa_bind:
        bind_process_to_gpu_numa_node()
    configure_cpu_optimizer_threads()


def setup_torch_distributed(timeout: timedelta = DEFAULT_TIMEOUT, enable_gloo: bool = False):
    get_logger().info(f"Initializing torch distributed (timeout={int(timeout.total_seconds())}s)")
    t0 = time.perf_counter()
    device_id = get_world().local_rank
    torch.cuda.set_device(device_id)
    # Use Gloo backend for CPU and NCCL for GPU when CPU offloading is enabled
    # Otherwise use NCCL for better GPU performance
    backend = None  # by default nccl
    if enable_gloo:
        get_logger().info("Using Gloo backend for CPU and NCCL backend for GPU")
        backend = "cpu:gloo,cuda:nccl"

    # init_process_group applies `timeout` only to the default PG; device-mesh
    # sub-groups (dp/cp/ep) are created via new_group without a timeout and fall
    # back to torch's 10-minute module default — dist_timeout_seconds silently
    # never reached the PGs doing the real work (watchdogs at 600s). Patch the
    # module default so every subsequently created PG inherits it.
    dist.distributed_c10d.default_pg_timeout = timeout

    if torch.version.hip:
        # RCCL communicator splitting can deadlock on overlapping CP/EP meshes.
        # Keep rank-to-device affinity, but construct independent process groups.
        dist.init_process_group(backend=backend or "nccl", timeout=timeout)
    else:
        dist.init_process_group(backend=backend, timeout=timeout, device_id=device_id)
    get_logger().debug(f"Initialized torch distributed in {format_time(time.perf_counter() - t0)}")


def print_sample(input_ids: list[int], loss_mask: list[bool], tokenizer: PreTrainedTokenizer):
    """
    Visualize the loss mask of a tokenized sample using rich.
    Reference: https://huggingface.co/Qwen/Qwen3-8B/discussions/14
    """
    text = Text()
    for token, mask in zip(tokenizer.convert_ids_to_tokens(input_ids), loss_mask):
        text.append(token.replace("Ġ", " ").replace("Ċ", "\n"), style="cyan" if mask else "white")
    rich_print(text)


def flexible_all_gather(tensor: Tensor, lengths: list[int] | None = None) -> Tensor:
    """Gather uneven 1D tensors and return their concatenation without padding."""

    assert tensor.ndim == 1, "Can only flexibly all-gather 1D tensors"

    size = dist.get_world_size()
    if size == 1:
        return tensor

    if lengths is None:
        counts = torch.empty(size, dtype=torch.int64, device=tensor.device)
        dist.all_gather_single(counts, counts.new_tensor([tensor.numel()]))
        lengths = counts.tolist()
    max_numel = max(lengths)
    if not max_numel:
        return tensor
    local_numel = tensor.numel()

    # Pad the tensor with zeros if it has less elements than the maximum
    if local_numel < max_numel:
        tensor = torch.cat([tensor, torch.zeros(max_numel - local_numel, dtype=tensor.dtype, device=tensor.device)])

    gathered = tensor.new_empty(size * max_numel)
    dist.all_gather_single(gathered, tensor.contiguous())
    if min(lengths) == max_numel:
        return gathered
    return torch.cat([row[:n] for row, n in zip(gathered.view(size, max_numel), lengths, strict=True)])


def _token_summary(values: list[Tensor]) -> tuple[int, float, float, float]:
    """Count, mean, sum of squared deviations and maximum of local CPU samples."""
    data = torch.cat(values) if values else None
    if data is None or not data.numel():
        return 0, 0.0, 0.0, -math.inf
    variance, mean = torch.var_mean(data.double(), correction=0)
    return data.numel(), mean.item(), variance.item() * data.numel(), data.max().item()


def _merge_token_summaries(parts: list[tuple[int, float, float, float]]) -> dict[str, float]:
    """Combine uneven and missing ranks using the parallel variance formula."""
    count = sum(n for n, *_ in parts)
    if not count:
        return dict.fromkeys(("mean", "std", "max"), math.nan)
    mean = sum(n * m for n, m, _, _ in parts) / count
    total = sum(ss + n * (m - mean) ** 2 for n, m, ss, _ in parts)
    maxima = [mx for _, _, _, mx in parts]
    return {
        "mean": mean,
        "std": math.sqrt(total / (count - 1)) if count > 1 else math.nan,
        "max": math.nan if any(math.isnan(x) for x in maxima) else max(maxima),
    }


class Tensors(defaultdict):
    """A class to accumulate tensors and compute statistics (mean, median, std, min, max) across multiple steps and ranks."""

    def __init__(self):
        assert dist.is_initialized(), "Tensors requires a distributed environment"
        super().__init__(list)

    def compute_stats(
        self, *, summarize_rl_tokens: bool = False, score_cp: tuple[int, int] | None = None
    ) -> dict[str, float | int]:
        """Synchronize the tensor statistic across all ranks for each key and compute relevant statistics."""

        # The RL monitor only retains mean/std/max for these keys. Piggyback
        # four numbers per key on the existing key exchange instead of gathering
        # millions of padded token values per rank for discarded medians.
        summaries = {}
        if summarize_rl_tokens:
            for key in list(self):
                if key.startswith(("entropy/", "mismatch_kl/")):
                    summaries[key] = _token_summary(self.pop(key))
        # Score centering operates on the full gathered sequence on each
        # CP peer. Partition the identical observations before the global
        # exchange. Keep the replicated sample std convention below.
        if score_cp is not None:
            rank, size = score_cp
            for key, values in self.items():
                if key.startswith("sc_"):
                    self[key] = [value[rank::size] for value in values]
        layout = {
            key: (sum(value.numel() for value in values), values[0].dtype) for key, values in self.items() if values
        }
        gathered: list = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, (layout, summaries))
        keys = sorted({key for rank_keys, _ in gathered for key in rank_keys})

        metrics = {}
        for key in sorted({key for _, part in gathered for key in part}):
            summary = _merge_token_summaries([part[key] for _, part in gathered if key in part])
            metrics.update({f"{key}/{stat}": value for stat, value in summary.items()})
        for key in keys:
            # All-gather tensors across steps and ranks (get global distribution)
            values = self.pop(key, [])
            lengths = [meta[key][0] if key in meta else 0 for meta, _ in gathered]
            dtype = next(meta[key][1] for meta, _ in gathered if key in meta)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tensors = (
                torch.cat(values).to(device=device, dtype=dtype)
                if values
                else torch.empty(0, device=device, dtype=dtype)
            )
            assert tensors.ndim == 1, "Can only aggregate 1D tensors"
            tensors = flexible_all_gather(tensors, lengths)
            assert tensors.ndim == 1, "Can only aggregate 1D tensors"

            # Handle empty tensors (can happen when all rollouts in a batch fail)
            if tensors.numel() == 0:
                metrics[f"{key}/mean"] = float("nan")
                metrics[f"{key}/median"] = float("nan")
                metrics[f"{key}/std"] = float("nan")
                metrics[f"{key}/min"] = float("nan")
                metrics[f"{key}/max"] = float("nan")
                continue

            # Compute relevant tensor statistics
            metrics[f"{key}/mean"] = tensors.mean().item()
            metrics[f"{key}/median"] = torch.median(tensors).item()
            repeats = score_cp[1] if score_cp is not None and key.startswith("sc_") else 1
            metrics[f"{key}/std"] = tensors.std(correction=1 / repeats).item()
            metrics[f"{key}/min"] = tensors.min().item()
            metrics[f"{key}/max"] = tensors.max().item()
            del values, tensors

        return metrics


def _is_env_tensor_stat(key: str, allowed_stats: set[str]) -> bool:
    parts = key.split("/")
    return len(parts) >= 3 and parts[-1] in allowed_stats


def filter_rl_trainer_tensor_stats_for_wandb(metrics: dict[str, float | int]) -> dict[str, float | int]:
    """Drop noisy per-token distribution keys before sending RL trainer stats to W&B."""
    skip_prefixes = ("trainer_probs/", "inference_probs/")
    mean_max_only_prefixes = (
        "is_masked/",
        "mismatch_kl/",
        "masked_mismatch_kl/",
        "unmasked_mismatch_kl/",
        "ref_kl/is_masked/",
        "ref_kl/masked_mismatch_kl/",
        "ref_kl/unmasked_mismatch_kl/",
    )
    out: dict[str, float | int] = {}
    for k, v in metrics.items():
        if k == "step":
            out[k] = v
            continue
        if any(k.startswith(p) for p in skip_prefixes):
            continue
        if k.startswith("entropy/") and not _is_env_tensor_stat(k, {"mean", "std", "max"}):
            continue
        if any(k.startswith(p) for p in mean_max_only_prefixes):
            if _is_env_tensor_stat(k, {"mean", "std", "max"}):
                out[k] = v
                continue
            if not (k.endswith("/mean") or k.endswith("/max")):
                continue
        out[k] = v
    return out


MEMORY_SNAPSHOT_MAX_ENTRIES = 100000


class MemoryProfiler:
    def __init__(self, step_num: int, snapshot_path: Path):
        torch.cuda.memory._record_memory_history(max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES)
        self.logger = get_logger()
        snapshot_path.mkdir(parents=True, exist_ok=True)
        self.snapshot_path = snapshot_path
        self.step_num = step_num

    def step(self):
        self.logger.info(f"Dumping memory snapshot at step {self.step_num} at {self.snapshot_path}")
        begin = time.monotonic()
        step_folder = self.snapshot_path / f"step_{self.step_num}"
        step_folder.mkdir(parents=True, exist_ok=True)
        file_path = step_folder / f"rank_{get_world().rank}.pickle"
        with open(file_path, "wb") as output:
            pickle.dump(torch.cuda.memory._snapshot(), output)
        self.logger.info(
            f"Finished dumping memory snapshot in {time.monotonic() - begin:.2f} seconds, load {file_path} at https://docs.pytorch.org/memory_viz to visualize the memory usage"
        )
        self.step_num += 1
