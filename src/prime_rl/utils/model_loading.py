"""Load tokenizers and model files without importing trainer GPU kernels."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from huggingface_hub import snapshot_download

from prime_rl.configs.trainer import TokenizerConfig
from prime_rl.trainer.world import get_world
from prime_rl.utils.chat_template import ensure_tokenizer_pad_token
from prime_rl.utils.logger import get_logger
from prime_rl.utils.utils import format_time

if TYPE_CHECKING:
    from transformers.tokenization_utils import PreTrainedTokenizer


def _snapshot_download_max_workers() -> int:
    value = os.environ.get("PRIME_RL_HF_SNAPSHOT_MAX_WORKERS")
    if value is None:
        return 8
    try:
        return max(1, int(value))
    except ValueError:
        get_logger().warning(f"Invalid PRIME_RL_HF_SNAPSHOT_MAX_WORKERS={value!r}; using 8")
        return 8


def resolve_model_snapshot(model_name: str) -> Path:
    if Path(model_name).exists():
        return Path(model_name)

    dist_ready = torch.distributed.is_available() and torch.distributed.is_initialized()
    if not dist_ready:
        return Path(
            snapshot_download(
                repo_id=model_name,
                repo_type="model",
                max_workers=_snapshot_download_max_workers(),
            )
        )

    world = get_world()
    leader_error: Exception | None = None
    if world.is_master:
        try:
            snapshot_path = Path(
                snapshot_download(
                    repo_id=model_name,
                    repo_type="model",
                    max_workers=_snapshot_download_max_workers(),
                )
            )
        except Exception as exc:
            leader_error = exc
    try:
        torch.distributed.barrier()
    except Exception:
        if leader_error is not None:
            raise leader_error
        raise
    if leader_error is not None:
        raise leader_error
    if world.is_master:
        return snapshot_path

    return Path(snapshot_download(repo_id=model_name, repo_type="model", local_files_only=True))


def pre_download_model(model_name: str, *, skip_weights: bool = False) -> None:
    """Pre-download model from HuggingFace Hub so all nodes have cached weights before training.

    With ``skip_weights`` (random-init debug runs), only config and tokenizer files are fetched.
    """
    if Path(model_name).exists():
        get_logger().info(f"Model {model_name} found at local path, skipping download")
        return
    t0 = time.perf_counter()
    if skip_weights:
        get_logger().info(f"Pre-downloading config and tokenizer for {model_name} (random init, skipping weights)")
        path = snapshot_download(
            repo_id=model_name, repo_type="model", allow_patterns=["*.json", "*.txt", "tokenizer*", "*.jinja"]
        )
    else:
        get_logger().info(f"Pre-downloading model {model_name}")
        path = resolve_model_snapshot(model_name)
    get_logger().debug(
        f"Finished pre-downloading model {model_name} to {path} in {format_time(time.perf_counter() - t0)}"
    )


def setup_tokenizer(config: TokenizerConfig) -> PreTrainedTokenizer:
    from transformers import AutoTokenizer

    logger = get_logger()
    tokenizer = AutoTokenizer.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)
    if config.chat_template is not None:
        path = Path(config.chat_template)
        if path.is_file():
            logger.info(f"Loading custom chat template from file: {path}")
            tokenizer.chat_template = path.read_text()
            logger.debug(f"Chat template content:\n{tokenizer.chat_template}")
        else:
            logger.info("Using inline custom chat template")
            tokenizer.chat_template = config.chat_template
    ensure_tokenizer_pad_token(tokenizer)

    return tokenizer
