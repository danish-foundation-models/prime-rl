import asyncio

import pytest
import verifiers.v1 as vf

from prime_rl.configs.algorithm import (
    GRPOAlgoConfig,
    LinearLengthPenaltyConfig,
    MaxRLAlgoConfig,
)
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.max_rl import MaxRLAlgorithm
from prime_rl.orchestrator.algo.routing import assign_advantages
from prime_rl.orchestrator.trajectories import trace_to_samples


def _build_episode(
    reward: float,
    *,
    sampled_lengths: list[int],
    obs_lengths: list[int] | None = None,
    env_name: str = "test",
    metrics: dict | None = None,
) -> vf.Episode:
    """Build a training trace as an alternating message graph.

    ``sampled_lengths`` gives the token count of each model turn (a sampled
    ``AssistantMessage`` node); ``obs_lengths`` (one shorter, if given) gives the
    token count of the non-sampled observation node injected *after* each turn
    (tool output / user feedback).
    """
    obs_lengths = obs_lengths or []
    nodes: list[vf.MessageNode] = []
    parent: int | None = None
    next_token = 0

    def _take(n: int) -> list[int]:
        nonlocal next_token
        ids = list(range(next_token, next_token + n))
        next_token += n
        return ids

    # Leading user prompt (never trainable).
    prompt_ids = _take(1)
    nodes.append(
        vf.MessageNode(
            message=vf.UserMessage(content="q"),
            token_ids=prompt_ids,
            mask=[False] * len(prompt_ids),
            logprobs=[0.0] * len(prompt_ids),
            sampled=False,
            parent=parent,
        )
    )
    parent = len(nodes) - 1

    # Trace token counts are usage-based, so carry provider usage on the final turn's call:
    # every model-generated token as completion, the leading prompt + tool observations as the
    # fed-in context (num_input_tokens = num_total_tokens - num_output_tokens).
    output_tokens = sum(sampled_lengths)
    input_tokens = 1 + sum(obs_lengths)
    calls: list[vf.ModelCall] = []

    for i, n_sampled in enumerate(sampled_lengths):
        ids = _take(n_sampled)
        is_last = i == len(sampled_lengths) - 1
        nodes.append(
            vf.MessageNode(
                message=vf.AssistantMessage(content="a"),
                token_ids=ids,
                mask=[True] * n_sampled,
                logprobs=[-0.1] * n_sampled,
                sampled=True,
                parent=parent,
            )
        )
        parent = len(nodes) - 1
        if is_last:
            calls.append(
                vf.ModelCall(
                    node=parent,
                    usage=vf.Usage(prompt_tokens=input_tokens, completion_tokens=output_tokens),
                )
            )
        if i < len(obs_lengths):
            obs_ids = _take(obs_lengths[i])
            nodes.append(
                vf.MessageNode(
                    message=vf.ToolMessage(content="t", tool_call_id="x"),
                    token_ids=obs_ids,
                    mask=[False] * obs_lengths[i],
                    logprobs=[0.0] * obs_lengths[i],
                    sampled=False,
                    parent=parent,
                )
            )
            parent = len(nodes) - 1

    trace = vf.Trace[vf.TaskData](
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        calls=calls,
        rewards={"reward": vf.Reward(score=reward)},
        metrics=metrics or {},
        ok=True,
    )
    episode = vf.Episode(
        env=vf.EnvInfo(id=env_name, name=env_name),
        task=trace.task,
        group=vf.GroupInfo(id="group"),
        traces=[trace],
    )
    return episode


def _make_episode(
    reward: float,
    completion_len: int = 1,
    num_turns: int = 1,
    env_name: str = "test",
    metrics: dict | None = None,
) -> vf.Episode:
    """Build a training trace carrying ``completion_len`` model-sampled tokens split
    across ``num_turns`` sampled turns. Always carries at least one trainable
    token so credit broadcasts somewhere."""
    num_turns = max(num_turns, 1)
    per_turn, rem = divmod(max(completion_len, 1), num_turns)
    sampled_lengths = [per_turn + (rem if i == 0 else 0) for i in range(num_turns)]
    sampled_lengths = [max(n, 1) for n in sampled_lengths]
    return _build_episode(reward, sampled_lengths=sampled_lengths, env_name=env_name, metrics=metrics)


def _make_group(rewards, completion_lengths=None, num_turns=None) -> list[vf.Episode]:
    """Build one group of training traces from 1D arrays of rewards/lengths/turns —
    exactly what ``score_group`` sees."""
    episodes = []
    for i, reward in enumerate(rewards):
        cl = int(completion_lengths[i]) if completion_lengths is not None else 1
        nt = int(num_turns[i]) if num_turns is not None else 1
        episodes.append(_make_episode(float(reward), cl, nt))
    return episodes


def _scalar(episode: vf.Episode) -> float:
    """The per-rollout advantage scalar an algorithm assigned — broadcast over
    the rollout's trainable (mask-True) tokens, so any trainable position holds it."""
    for node in episode.traces[0].nodes:
        if node.advantages:
            return node.advantages[0]
    raise AssertionError("episode has no trainable token")


def _grpo(group: list[vf.Episode], length_penalty=None) -> list[float]:
    """Drive ``GRPOAlgorithm.score_group`` and read back each per-rollout scalar."""
    algo = GRPOAlgorithm(GRPOAlgoConfig(length_penalty=length_penalty), clients=None)
    asyncio.run(algo.score_group(group))
    return [_scalar(episode) for episode in group]


def _max_rl(group: list[vf.Episode]) -> list[float]:
    """Drive ``MaxRLAlgorithm.score_group`` and read back each per-rollout scalar."""
    algo = MaxRLAlgorithm(MaxRLAlgoConfig(), clients=None)
    asyncio.run(algo.score_group(group))
    return [_scalar(episode) for episode in group]


# --------------------------------------------------------------------------
# GRPO / MaxRL: group-relative credit, assigned in score_group.
# --------------------------------------------------------------------------


def test_grpo_plain_mean():
    advs = _grpo(_make_group(rewards=[1.0, 0.5, 0.8], completion_lengths=[10, 12, 8]))
    assert len(advs) == 3
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)


def test_grpo_singleton_group_is_zero():
    # A group of size 1 has reward == mean, so its advantage is 0.
    assert _grpo([_build_episode(0.7, sampled_lengths=[2])]) == pytest.approx([0.0], abs=1e-6)


def test_max_rl_mean_normalized():
    # mean 0.25: the success gets (1 - 0.25)/0.25 = 3, failures (0 - 0.25)/0.25 = -1
    assert _max_rl(_make_group(rewards=[1.0, 0.0, 0.0, 0.0])) == pytest.approx([3.0, -1.0, -1.0, -1.0])
    # no-success groups carry no signal (the paper's K=0 convention) ...
    assert _max_rl(_make_group(rewards=[0.0, 0.0])) == pytest.approx([0.0, 0.0])
    # ... and all-success groups center to zero like GRPO
    assert _max_rl(_make_group(rewards=[1.0, 1.0])) == pytest.approx([0.0, 0.0])


# --------------------------------------------------------------------------
# GRPO linear length penalty: pass_rate-scaled penalty before the baseline.
# --------------------------------------------------------------------------


def test_linear_equal_lengths_reduce_to_plain_grpo():
    """Equal completion length and turns → every rollout takes the same penalty
    fraction, so subtracting it leaves the centered advantages unchanged."""
    penalized = _grpo(
        _make_group(rewards=[1.0, 0.0, 1.0], completion_lengths=[10, 10, 10], num_turns=[2, 2, 2]),
        length_penalty=LinearLengthPenaltyConfig(),
    )
    plain = _grpo(_make_group(rewards=[1.0, 0.0, 1.0], completion_lengths=[10, 10, 10], num_turns=[2, 2, 2]))
    assert penalized == pytest.approx(plain, abs=1e-6)


def test_linear_completion_term_penalizes_longer():
    """With only the completion term, longer completions get a larger penalty and a
    lower advantage; advantages stay zero-mean."""
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.25, num_input_tokens_weight=0.0, num_turns_weight=0.0)
    advs = _grpo(_make_group(rewards=[1.0, 1.0, 1.0], completion_lengths=[10, 20, 30]), length_penalty=cfg)
    assert advs[0] > advs[1] > advs[2]
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)


def test_linear_context_term_penalizes_more_context():
    """The context term penalizes non-completion (prompt / tool-response) tokens: at
    equal completion length, more context tokens yields a lower advantage."""
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.0, num_input_tokens_weight=0.25, num_turns_weight=0.0)
    group = [
        _build_episode(1.0, sampled_lengths=[10], obs_lengths=[]),
        _build_episode(1.0, sampled_lengths=[10], obs_lengths=[100]),
    ]
    asyncio.run(GRPOAlgorithm(GRPOAlgoConfig(length_penalty=cfg), clients=None).score_group(group))
    advs = [_scalar(episode) for episode in group]
    assert advs[0] > advs[1]
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)


def test_linear_turns_term_penalizes_more_turns():
    """The turns term penalizes higher turn counts at equal token lengths."""
    cfg = LinearLengthPenaltyConfig(num_output_tokens_weight=0.0, num_input_tokens_weight=0.0, num_turns_weight=0.25)
    advs = _grpo(
        _make_group(rewards=[1.0, 1.0], completion_lengths=[100, 100], num_turns=[1, 4]),
        length_penalty=cfg,
    )
    assert advs[0] > advs[1]
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------
# assign_advantages: scalar broadcast over the rollout's trainable tokens.
# --------------------------------------------------------------------------


def test_assign_advantages_broadcasts_scalar():
    """A scalar broadcasts uniformly over the rollout's trainable (mask-True) tokens."""
    episode = _build_episode(0.0, sampled_lengths=[2])
    trace = episode.traces[0]
    # one user prompt token (masked) + 2 sampled tokens (trainable)
    assign_advantages(trace, 0.7)
    assert trace_to_samples(trace)[0].advantages == [0.0, 0.7, 0.7]


def test_assign_advantages_zeros_non_trainable():
    """Non-trainable (mask=False) positions stay 0.0 under scalar broadcast."""
    # prompt(1, masked) + sampled(1) + obs(1, masked): mask is [F, T, F]
    episode = _build_episode(0.0, sampled_lengths=[1], obs_lengths=[1])
    trace = episode.traces[0]
    assign_advantages(trace, 0.7)
    assert trace_to_samples(trace)[0].advantages == [0.0, 0.7, 0.0]


def test_assign_advantages_rejects_misaligned():
    episode = _build_episode(0.0, sampled_lengths=[2])
    # full length is 3 (prompt + 2 sampled); a 1-element list must be rejected
    with pytest.raises(ValueError, match="align"):
        assign_advantages(episode.traces[0], [0.5])


# Behavior shaping must not relabel task results or make failed rewards negative.
@pytest.mark.parametrize(
    "opener",
    ["<SPECIAL_954>", "<SPECIAL_157>", "<SPECIAL_882>", "<SPECIAL_999999>", "<wrong>", "nonsense", "", "<tool_call>"],
)
def test_behavior_penalty_unparsed_calls_any_opener(opener):
    from prime_rl.configs.algorithm import BehaviorPenaltyConfig

    group = _make_group([1.0, 1.0, 0.0])
    broken = opener + "\n<function=bash>\n<parameter=command>ls</parameter>\n</function>\n</tool_call>"
    for episode in [group[0], group[2]]:
        episode.traces[0].nodes[-1].message = vf.AssistantMessage(content=broken)
    algo = GRPOAlgorithm(GRPOAlgoConfig(behavior_penalty=BehaviorPenaltyConfig()), clients=None)
    asyncio.run(algo.score_group(group))
    assert [e.traces[0].reward for e in group] == [1.0, 1.0, 0.0]
    assert [e.traces[0].metrics["behavior/training_reward"] for e in group] == pytest.approx([0.9, 1.0, 0.0])
    assert [_scalar(e) for e in group] == pytest.approx([0.9 - 1.9 / 3, 1 - 1.9 / 3, -1.9 / 3])


@pytest.mark.parametrize(
    "case",
    ["valid_call", "fenced_example", "inline_example", "quoted_example", "observation", "unsampled", "plain_final"],
)
def test_behavior_detector_excludes_legitimate_text(case):
    from prime_rl.orchestrator.algo.behavior import detect_behavior

    trace = _make_episode(1).traces[0]
    text = "<SPECIAL_123>\n<function=bash>\n<parameter=command>ls</parameter>\n</function>\n</tool_call>"
    if case == "fenced_example":
        text = "```xml\n" + text + "\n```"
    elif case == "inline_example":
        text = "`" + text.replace("\n", "") + "`"
    elif case == "quoted_example":
        text = "\n".join("> " + line for line in text.splitlines())
    elif case == "plain_final":
        text = "The task is complete."
    if case == "valid_call":
        trace.nodes[-1].message = vf.AssistantMessage(
            tool_calls=[{"id": "x", "name": "bash", "arguments": '{"command":"ls"}'}]
        )
    elif case == "observation":
        trace.nodes[-1].message = vf.ToolMessage(content=text, tool_call_id="x")
    else:
        trace.nodes[-1].message = vf.AssistantMessage(content=text)
    if case == "unsampled":
        trace.nodes[-1].sampled = False
    assert not detect_behavior(trace).penalize


@pytest.mark.parametrize(
    "stop,finish,expected",
    [
        ("agent_completed", "stop", True),
        ("max_turns", "stop", False),
        ("max_context_tokens", "stop", False),
        ("agent_completed", "length", False),
    ],
)
def test_behavior_reasoning_only_normal_exit(stop, finish, expected):
    from prime_rl.orchestrator.algo.behavior import detect_behavior

    trace = _make_episode(0).traces[0]
    trace.nodes[-1].message = vf.AssistantMessage(reasoning_content="Now I should run a test.")
    trace.stop_condition = stop
    trace.calls[-1].finish_reason = finish
    assert detect_behavior(trace).reasoning_only_end == expected
    trace.ok = False
    assert not detect_behavior(trace).penalize


def test_behavior_penalty_zero_floor_and_single_cap():
    from prime_rl.configs.algorithm import BehaviorPenaltyConfig

    group = _make_group([0.0, 0.05, 1.0])
    for episode in group:
        trace = episode.traces[0]
        trace.nodes[-1].message = vf.AssistantMessage(
            reasoning_content="<SPECIAL_2><function=bash><parameter=command>ls</parameter></function></tool_call>"
        )
        trace.stop_condition = "agent_completed"
        trace.calls[-1].finish_reason = "stop"
    algo = GRPOAlgorithm(GRPOAlgoConfig(behavior_penalty=BehaviorPenaltyConfig()), clients=None)
    asyncio.run(algo.score_group(group))
    assert [e.traces[0].metrics["behavior/training_reward"] for e in group] == pytest.approx([0.0, 0.0, 0.9])
    assert all(e.traces[0].info["behavior_shaping"]["requested_penalty"] == 0.1 for e in group)
    from prime_rl.orchestrator.annotations import stamp_batch

    updates = stamp_batch(group, 1)
    assert [u["info"]["behavior_shaping"]["training_reward"] for u in updates] == pytest.approx([0, 0, 0.9])


def test_behavior_penalty_default_off():
    group = _make_group([1.0, 1.0])
    group[0].traces[0].nodes[-1].message = vf.AssistantMessage(
        content="<SPECIAL_7><function=bash><parameter=command>ls</parameter></function></tool_call>"
    )
    assert _grpo(group) == pytest.approx([0.0, 0.0])


def test_grpo_zero_truncated_reward_and_mask_runaway_turns():
    truncated = _build_episode(1.0, sampled_lengths=[3])
    truncated.traces[0].stop_condition = "max_total_tokens"
    runaway = _build_episode(1.0, sampled_lengths=[2, 4, 3], obs_lengths=[1, 1])
    trace = runaway.traces[0]
    sampled = [i for i, node in enumerate(trace.nodes) if node.sampled]
    trace.calls = [
        vf.ModelCall(node=sampled[0], finish_reason="repetition"),
        vf.ModelCall(node=sampled[1], finish_reason="length"),
        vf.ModelCall(node=sampled[2], finish_reason="stop"),
    ]
    group = [truncated, runaway, _make_episode(0.0)]
    algo = GRPOAlgorithm(GRPOAlgoConfig(zero_truncated_reward=True, mask_runaway_turns=True), clients=None)
    asyncio.run(algo.score_group(group))

    assert _scalar(truncated) == pytest.approx(-1 / 3)
    assert trace.nodes[sampled[0]].advantages == [0.0] * 2
    assert trace.nodes[sampled[1]].advantages == [0.0] * 4
    assert trace.nodes[sampled[2]].advantages == pytest.approx([2 / 3] * 3)
    assert trace.metrics["runaway/masked_turns"] == 2.0
    assert truncated.traces[0].reward == 1.0


def test_grpo_loop_penalty_zeros_reward_without_unbalanced_negative_advantages():
    from prime_rl.configs.algorithm import LoopPenaltyConfig

    # Mixed group: looping winner gets reward zeroed -> balanced group-centered GRPO advantages,
    # with runaway turns still zero-masked and NO raw negative turn-advantage injection.
    looped = _build_episode(1.0, sampled_lengths=[2, 4, 3, 2], obs_lengths=[1, 1, 1])
    trace = looped.traces[0]
    sampled = [i for i, node in enumerate(trace.nodes) if node.sampled]
    paraphrase = "".join(
        f"Also I want to double-check item_{i:02d} — looks correct. Run the edits block now.\n" for i in range(60)
    )
    high_entropy = " ".join(f"step{i}={((i * 2654435761) % 999983):x}" for i in range(400))
    trace.nodes[sampled[1]].message = vf.AssistantMessage(reasoning_content=paraphrase)
    trace.nodes[sampled[2]].message = vf.AssistantMessage(reasoning_content=high_entropy)
    trace.calls = [
        vf.ModelCall(node=sampled[0], finish_reason="repetition"),
        vf.ModelCall(node=sampled[1], finish_reason="length"),
        vf.ModelCall(node=sampled[2], finish_reason="length"),
        vf.ModelCall(node=sampled[3], finish_reason="stop"),
    ]
    clean_winner = _make_episode(1.0)
    algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            mask_runaway_turns=True,
            loop_penalty=LoopPenaltyConfig(zlib_threshold=0.10),
        ),
        clients=None,
    )
    asyncio.run(algo.score_group([looped, clean_winner]))

    # Shaped rewards: [0.0, 1.0], mean 0.5 -> advantages [-0.5, +0.5]; runaway turns 0,1,2 masked.
    assert trace.nodes[sampled[0]].advantages == [0.0] * 2
    assert trace.nodes[sampled[1]].advantages == [0.0] * 4
    assert trace.nodes[sampled[2]].advantages == [0.0] * 3
    assert trace.nodes[sampled[3]].advantages == pytest.approx([-0.5] * 2)
    assert _scalar(clean_winner) == pytest.approx(0.5)
    assert trace.metrics["loop/detected_turns"] == 2.0
    assert trace.metrics["loop/penalized_turns"] == 0.0
    assert trace.metrics["loop/zeroed_reward"] == 1.0
    assert trace.metrics["loop/zlib_detected_turns"] == 1.0
    assert trace.metrics["runaway/masked_turns"] == 3.0
    assert trace.reward == 1.0

    # All-failed group: ZERO unbalanced negative-only gradients (every token advantage == 0.0).
    looped_fail = _build_episode(0.0, sampled_lengths=[2, 2], obs_lengths=[1])
    lf_trace = looped_fail.traces[0]
    lf_sampled = [i for i, node in enumerate(lf_trace.nodes) if node.sampled]
    lf_trace.calls = [
        vf.ModelCall(node=lf_sampled[0], finish_reason="repetition"),
        vf.ModelCall(node=lf_sampled[1], finish_reason="stop"),
    ]
    asyncio.run(algo.score_group([looped_fail, _make_episode(0.0)]))
    assert lf_trace.nodes[lf_sampled[0]].advantages == [0.0] * 2
    assert lf_trace.nodes[lf_sampled[1]].advantages == [0.0] * 2


def test_grpo_loop_penalty_explicit_turn_advantage_compat():
    from prime_rl.configs.algorithm import LoopPenaltyConfig

    looped = _build_episode(1.0, sampled_lengths=[2, 4, 3, 2], obs_lengths=[1, 1, 1])
    trace = looped.traces[0]
    sampled = [i for i, node in enumerate(trace.nodes) if node.sampled]
    paraphrase = "".join(
        f"Also I want to double-check item_{i:02d} — looks correct. Run the edits block now.\n" for i in range(60)
    )
    high_entropy = " ".join(f"step{i}={((i * 2654435761) % 999983):x}" for i in range(400))
    trace.nodes[sampled[1]].message = vf.AssistantMessage(reasoning_content=paraphrase)
    trace.nodes[sampled[2]].message = vf.AssistantMessage(reasoning_content=high_entropy)
    trace.calls = [
        vf.ModelCall(node=sampled[0], finish_reason="repetition"),
        vf.ModelCall(node=sampled[1], finish_reason="length"),
        vf.ModelCall(node=sampled[2], finish_reason="length"),
        vf.ModelCall(node=sampled[3], finish_reason="stop"),
    ]
    group = [looped, _make_episode(0.0)]
    algo = GRPOAlgorithm(
        GRPOAlgoConfig(
            mask_runaway_turns=True,
            loop_penalty=LoopPenaltyConfig(
                zero_reward=False, turn_advantage=-0.25, reward_penalty=0.2, zlib_threshold=0.10
            ),
        ),
        clients=None,
    )
    asyncio.run(algo.score_group(group))

    # Episode reward deducted by 0.2 -> shaped rewards [0.8, 0.0], mean 0.4, advantages [+0.4, -0.4].
    assert trace.nodes[sampled[0]].advantages == pytest.approx([-0.25] * 2)
    assert trace.nodes[sampled[1]].advantages == pytest.approx([-0.25] * 4)
    assert trace.nodes[sampled[2]].advantages == [0.0] * 3
    assert trace.nodes[sampled[3]].advantages == pytest.approx([0.4] * 2)
    assert trace.metrics["loop/penalized_turns"] == 2.0
    assert trace.metrics["loop/zlib_detected_turns"] == 1.0
    assert trace.metrics["runaway/masked_turns"] == 1.0
    assert trace.reward == 1.0


def test_grpo_length_weighted_baseline():
    short_win = _build_episode(1.0, sampled_lengths=[2], obs_lengths=[])
    long_fail = _build_episode(0.0, sampled_lengths=[6], obs_lengths=[])
    algo = GRPOAlgorithm(GRPOAlgoConfig(length_weighted_baseline=True), clients=None)
    asyncio.run(algo.score_group([short_win, long_fail]))
    # b = (2*1.0 + 6*0.0) / (2 + 6) = 0.25 -> adv = [+0.75, -0.25], token-weighted sum = 2*0.75 + 6*(-0.25) = 0.
    assert _scalar(short_win) == pytest.approx(0.75)
    assert _scalar(long_fail) == pytest.approx(-0.25)


def test_behavior_unverified_final_edit_opt_in():
    from prime_rl.orchestrator.algo.behavior import detect_behavior

    trace = _build_episode(1.0, sampled_lengths=[2, 2], obs_lengths=[1]).traces[0]
    sampled = [i for i, node in enumerate(trace.nodes) if node.sampled]
    trace.nodes[sampled[0]].message = vf.AssistantMessage(
        tool_calls=[{"id": "c1", "name": "edit", "arguments": '{"path":"a.py"}'}]
    )
    trace.nodes[sampled[1]].message = vf.AssistantMessage(content="Done.")
    trace.stop_condition = "agent_completed"
    trace.calls = [
        vf.ModelCall(node=sampled[0], finish_reason="tool_calls"),
        vf.ModelCall(node=sampled[1], finish_reason="stop"),
    ]
    # Opt-in: off by default
    assert not detect_behavior(trace).penalize
    assert detect_behavior(trace, check_unverified_final_edit=True).unverified_final_edit

    # Running a bash check after edit clears the flag
    trace2 = _build_episode(1.0, sampled_lengths=[2, 2, 2], obs_lengths=[1, 1]).traces[0]
    s2 = [i for i, node in enumerate(trace2.nodes) if node.sampled]
    trace2.nodes[s2[0]].message = vf.AssistantMessage(
        tool_calls=[{"id": "c1", "name": "edit", "arguments": '{"path":"a.py"}'}]
    )
    trace2.nodes[s2[1]].message = vf.AssistantMessage(
        tool_calls=[{"id": "c2", "name": "bash", "arguments": '{"command":"pytest"}'}]
    )
    trace2.nodes[s2[2]].message = vf.AssistantMessage(content="Tests pass.")
    trace2.stop_condition = "agent_completed"
    trace2.calls = [
        vf.ModelCall(node=s2[0], finish_reason="tool_calls"),
        vf.ModelCall(node=s2[1], finish_reason="tool_calls"),
        vf.ModelCall(node=s2[2], finish_reason="stop"),
    ]
    assert not detect_behavior(trace2, check_unverified_final_edit=True).unverified_final_edit


def test_per_source_max_off_policy_steps_override():
    from types import SimpleNamespace

    from prime_rl.configs.orchestrator import TrainSourceConfig
    from prime_rl.orchestrator.dispatcher import Dispatcher

    slow_cfg = TrainSourceConfig(name="swe-slow", max_off_policy_steps=16, env={"taskset": {"id": "scaleswe"}})
    fast_cfg = TrainSourceConfig(name="math-fast", env={"taskset": {"id": "i3-math"}})

    class _FakeTrainEnvs(dict):
        def __iter__(self):
            return iter(self.values())

    envs = _FakeTrainEnvs({"swe-slow": SimpleNamespace(config=slow_cfg), "math-fast": SimpleNamespace(config=fast_cfg)})
    dispatcher = Dispatcher(
        train_envs=envs,
        eval_envs=None,
        train_source=None,
        eval_source=None,
        policy_clients=None,
        policy=None,
        progress=None,
        initial_max_inflight=8,
        max_inflight_ceiling=8,
        tasks_per_minute=None,
        max_off_policy_steps=10,
        run_id="r",
        run_name="r",
    )
    assert dispatcher.max_off_policy_for("swe-slow") == 16
    assert dispatcher.max_off_policy_for("math-fast") == 10
