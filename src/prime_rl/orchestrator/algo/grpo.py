from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import verifiers.v1 as vf

from prime_rl.configs.algorithm import GRPOAlgoConfig, LoopPenaltyConfig
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.behavior import _text, detect_behavior
from prime_rl.orchestrator.algo.routing import assign_advantages, trainable_nodes

if TYPE_CHECKING:
    from prime_rl.orchestrator.clients import InferenceClient


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.length_weighted_baseline = config.length_weighted_baseline
        self.behavior_penalty = config.behavior_penalty
        self.loop_penalty = config.loop_penalty
        self.zero_truncated_reward = config.zero_truncated_reward
        self.mask_runaway_turns = config.mask_runaway_turns

    async def score_group(self, episodes: list[vf.Episode]) -> None:
        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        rewards = torch.tensor(
            [0.0 if self.zero_truncated_reward and trace.is_truncated else trace.reward for trace in traces],
            dtype=torch.float32,
        )
        length_penalty = self.length_penalty
        shaped_rewards = rewards.clone()
        if length_penalty is not None:
            output = torch.tensor([trace.num_output_tokens for trace in traces], dtype=rewards.dtype)
            total = torch.tensor([trace.num_total_tokens for trace in traces], dtype=rewards.dtype)
            turns = torch.tensor([trace.num_turns for trace in traces], dtype=rewards.dtype)
            input = total - output
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            penalty = rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty
        if self.behavior_penalty is not None:
            for i, trace in enumerate(traces):
                flags = detect_behavior(
                    trace,
                    check_unverified_final_edit=self.behavior_penalty.penalize_unverified_final_edit,
                )
                deduction = self.behavior_penalty.penalty if flags.penalize else 0.0
                shaped_rewards[i] = (shaped_rewards[i] - deduction).clamp(min=0)
                trace.info["behavior_shaping"] = {
                    "malformed_tool_nodes": list(flags.malformed_tool_nodes),
                    "reasoning_only_end": flags.reasoning_only_end,
                    "unverified_final_edit": flags.unverified_final_edit,
                    "requested_penalty": deduction,
                    "task_reward": trace.reward,
                    "training_reward": float(shaped_rewards[i]),
                }
                trace.metrics.update(
                    {
                        "behavior/malformed_tool": float(bool(flags.malformed_tool_nodes)),
                        "behavior/reasoning_only_end": float(flags.reasoning_only_end),
                        "behavior/unverified_final_edit": float(flags.unverified_final_edit),
                        "behavior/task_reward": trace.reward,
                        "behavior/training_reward": float(shaped_rewards[i]),
                    }
                )
        loop_detections: list[LoopDetection | None] = [None] * len(traces)
        loop_zeroed: list[bool] = [False] * len(traces)
        if self.loop_penalty is not None:
            for i, trace in enumerate(traces):
                detection = detect_loop_turns(trace, self.loop_penalty)
                loop_detections[i] = detection
                if detection.loop_nodes:
                    if self.loop_penalty.zero_reward:
                        shaped_rewards[i] = 0.0
                        loop_zeroed[i] = True
                    elif self.loop_penalty.reward_penalty > 0.0:
                        shaped_rewards[i] = (shaped_rewards[i] - self.loop_penalty.reward_penalty).clamp(min=0)
        baseline = shaped_rewards.mean()
        if self.length_weighted_baseline and traces:
            lengths = torch.tensor(
                [sum(sum(node.mask) for node in trainable_nodes(trace)) for trace in traces],
                dtype=rewards.dtype,
            )
            if lengths.sum() > 0:
                baseline = (lengths * shaped_rewards).sum() / lengths.sum()
        advantages = shaped_rewards - baseline
        for trace, advantage, detection, zeroed in zip(
            traces, advantages.tolist(), loop_detections, loop_zeroed, strict=True
        ):
            assign_advantages(trace, advantage)
            loop_node_ids: set[int] = set()
            if self.loop_penalty is not None and detection is not None:
                penalized = 0
                if self.loop_penalty.turn_advantage is not None:
                    for idx in detection.loop_nodes:
                        node = trace.nodes[idx]
                        loop_node_ids.add(id(node))
                        if node.advantages:
                            node.advantages = [self.loop_penalty.turn_advantage] * len(node.advantages)
                            penalized += 1
                trace.metrics["loop/detected_turns"] = float(len(detection.loop_nodes))
                trace.metrics["loop/penalized_turns"] = float(penalized)
                trace.metrics["loop/zeroed_reward"] = float(zeroed)
                trace.metrics["loop/zlib_detected_turns"] = float(len(detection.zlib_nodes))
                if detection.min_zlib_ratio is not None:
                    trace.metrics["loop/min_zlib_ratio"] = detection.min_zlib_ratio
            if self.mask_runaway_turns:
                trace.metrics["runaway/masked_turns"] = float(
                    mask_runaway_turns(trace, exclude_node_ids=loop_node_ids)
                )


RUNAWAY_FINISH_REASONS = ("length", "repetition")


@dataclass(frozen=True)
class LoopDetection:
    loop_nodes: tuple[int, ...] = ()
    repetition_nodes: tuple[int, ...] = ()
    zlib_nodes: tuple[int, ...] = ()
    min_zlib_ratio: float | None = None


def min_window_zlib_ratio(text: str, window_chars: int = 2048, stride_chars: int = 256) -> float | None:
    """Minimum zlib compression ratio across sliding character windows, or None if shorter than one window."""
    if len(text) < window_chars:
        return None
    best = 1e9
    for start in range(0, len(text) - window_chars + 1, stride_chars):
        raw = text[start : start + window_chars].encode("utf-8", "surrogatepass")
        ratio = len(zlib.compress(raw, 6)) / max(1, len(raw))
        if ratio < best:
            best = ratio
    return best


def detect_loop_turns(trace: vf.Trace, config: LoopPenaltyConfig) -> LoopDetection:
    """Identify sampled turns that hit engine repetition detection or fall below the
    sliding-window compressibility threshold (catching >64-token and paraphrase loops)."""
    rep_indices = {
        call.node
        for call in trace.calls
        if call.node is not None and call.finish_reason == "repetition"
    }
    repetition_nodes: list[int] = []
    zlib_nodes: list[int] = []
    loop_nodes: list[int] = []
    min_ratio: float | None = None
    for index, node in enumerate(trace.nodes):
        if not node.sampled or not any(node.mask):
            continue
        is_rep = index in rep_indices
        if is_rep:
            repetition_nodes.append(index)
        message = node.message
        if not isinstance(message, dict):
            message = message.model_dump(exclude_none=True)
        text = "\n".join(part for part in (_text(message.get("reasoning_content")), _text(message.get("content"))) if part)
        ratio = min_window_zlib_ratio(text, config.window_chars, config.stride_chars)
        if ratio is not None and (min_ratio is None or ratio < min_ratio):
            min_ratio = ratio
        is_zlib = ratio is not None and ratio < config.zlib_threshold
        if is_zlib:
            zlib_nodes.append(index)
        if is_rep or is_zlib:
            loop_nodes.append(index)
    return LoopDetection(
        loop_nodes=tuple(loop_nodes),
        repetition_nodes=tuple(repetition_nodes),
        zlib_nodes=tuple(zlib_nodes),
        min_zlib_ratio=min_ratio,
    )


def mask_runaway_turns(trace: vf.Trace, *, exclude_node_ids: set[int] | None = None) -> int:
    """Zero the advantages of sampled turns stopped on length or repetition; returns how many."""
    excluded = exclude_node_ids or set()
    runaway = {
        id(trace.nodes[call.node])
        for call in trace.calls
        if call.node is not None and call.finish_reason in RUNAWAY_FINISH_REASONS
    } - excluded
    masked = 0
    for node in trace.nodes:
        if id(node) in runaway and node.advantages:
            node.advantages = [0.0] * len(node.advantages)
            masked += 1
    return masked
