"""Unit tests for orchestrator rolling infra-error circuit breaker and step-stall watchdog."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import verifiers.v1 as vf

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.train_sink import TrainSink, check_step_stall
from prime_rl.orchestrator.types import DispatchFailure, Progress


def _make_episode(
    *,
    group_id: str = "g0",
    env_name: str = "env",
    error_type: str | None = None,
    episode_level_error: bool = False,
):
    err = vf.Error(type=error_type, message=f"simulated {error_type}") if error_type else None
    trace = SimpleNamespace(
        id="t0",
        has_error=err is not None and not episode_level_error,
        last_error=err if (err is not None and not episode_level_error) else None,
        errors=[err] if (err is not None and not episode_level_error) else [],
        num_total_tokens=10,
        task=SimpleNamespace(data=SimpleNamespace(idx=0)),
        agent=SimpleNamespace(trainable=True, name="agent"),
    )
    return SimpleNamespace(
        id="ep0",
        group=SimpleNamespace(id=group_id, index=0),
        run=SimpleNamespace(run_id="run-1", work=SimpleNamespace(env=env_name, step=0, policy=None)),
        env=SimpleNamespace(id=env_name, name=env_name),
        ok=error_type is None,
        last_error=err if (err is not None and episode_level_error) else None,
        errors=[err] if (err is not None and episode_level_error) else [],
        traces=[] if episode_level_error else [trace],
        num_total_tokens=10,
    )


def _make_sink(
    *,
    window: int = 10,
    max_rate: float | None = 0.5,
    infra_error_types: list[str] | None = None,
) -> TrainSink:
    kwargs: dict = {
        "batch_size": 8,
        "group_size": 4,
        "infra_error_window": window,
        "max_infra_error_rate": max_rate,
    }
    if infra_error_types is not None:
        kwargs["infra_error_types"] = infra_error_types
    config = OrchestratorConfig(**kwargs)

    algo = MagicMock()

    async def _noop(*_args, **_kwargs):
        return None

    algo.finalize_episode = _noop
    algo.finalize_group = _noop

    env = SimpleNamespace(
        config=SimpleNamespace(group_size=4, max_off_policy_steps=None),
        algorithm=algo,
        sampling_args={"temperature": 1.0},
        requires_sampling_masks=False,
    )
    train_envs = MagicMock()
    train_envs.get.return_value = env

    return TrainSink(
        config,
        tokenizer=MagicMock(),
        train_envs=train_envs,
        progress=Progress(),
        batch_size=8,
        token_batch_size=None,
    )


def test_infra_breaker_disabled_by_default():
    sink = _make_sink(window=4, max_rate=None)
    for i in range(20):
        asyncio.run(sink.add(_make_episode(group_id=f"g{i // 4}", error_type="SandboxError")))


def test_infra_breaker_trips_at_threshold_even_with_interleaved_successes():
    """Unlike the consecutive zero-output guard, occasional healthy non-sandbox
    episodes must NOT reset the rolling infra-error breaker."""
    sink = _make_sink(window=10, max_rate=0.5)

    # 9 attempts: 4 ok + 5 SandboxError -> window not full yet (9 < 10), must not trip.
    for i in range(4):
        asyncio.run(sink.add(_make_episode(group_id=f"ok{i}", error_type=None)))
    for i in range(5):
        asyncio.run(sink.add(_make_episode(group_id=f"err{i}", error_type="SandboxError")))

    # 10th attempt is OK -> 5/10 = 50.0% >= 50.0% -> trips immediately!
    with pytest.raises(RuntimeError, match="Infra error circuit breaker tripped: 5/10"):
        asyncio.run(sink.add(_make_episode(group_id="ok_last", error_type=None)))


def test_infra_breaker_ignores_non_infra_errors_and_recovers_on_eviction():
    sink = _make_sink(window=10, max_rate=0.5)

    # 4 SandboxErrors + 6 non-infra errors (TaskError/HarnessError) = 40% infra -> safe.
    for i in range(4):
        asyncio.run(sink.add(_make_episode(group_id=f"sb{i}", error_type="SandboxError")))
    for i in range(6):
        err = "TaskError" if i % 2 == 0 else "HarnessError"
        asyncio.run(sink.add(_make_episode(group_id=f"ni{i}", error_type=err)))

    # Push 4 healthy episodes -> old SandboxErrors evict, window has 0% infra errors.
    for i in range(4):
        asyncio.run(sink.add(_make_episode(group_id=f"rec{i}", error_type=None)))

    # 4 RelayApiError + 1 DispatchFailure = 5/10 -> trips!
    for i in range(4):
        asyncio.run(sink.add(_make_episode(group_id=f"rel{i}", error_type="RelayApiError")))
    failure = DispatchFailure(
        kind="train",
        env_name="env",
        group_id="df0",
        step=0,
        policy_version=0,
        task_type="test",
        task_key="k0",
        task_hash="h0",
        error=vf.Error(type="TimeoutError", message="rpc timeout"),
    )
    with pytest.raises(RuntimeError, match="DispatchFailure:TimeoutError"):
        asyncio.run(sink.fail(failure))


def test_step_stall_watchdog_respects_first_step_grace_and_resets_on_progress():
    config = OrchestratorConfig(
        max_step_stall_seconds=100.0,
        max_first_step_stall_seconds=250.0,
    )

    # Before first step completes, grace is 250s.
    remaining = check_step_stall(
        last_step_progress_at=1000.0,
        steps_completed_in_run=0,
        next_step=1,
        max_step_stall_seconds=config.max_step_stall_seconds,
        max_first_step_stall_seconds=config.max_first_step_stall_seconds,
        now=1249.0,
    )
    assert remaining == 1.0
    with pytest.raises(RuntimeError, match="Step-stall watchdog tripped"):
        check_step_stall(
            last_step_progress_at=1000.0,
            steps_completed_in_run=0,
            next_step=1,
            max_step_stall_seconds=config.max_step_stall_seconds,
            max_first_step_stall_seconds=config.max_first_step_stall_seconds,
            now=1250.0,
        )

    # Once first step ships, timer resets and steady-state 100s limit applies.
    remaining = check_step_stall(
        last_step_progress_at=2000.0,
        steps_completed_in_run=1,
        next_step=2,
        max_step_stall_seconds=config.max_step_stall_seconds,
        max_first_step_stall_seconds=config.max_first_step_stall_seconds,
        now=2099.0,
    )
    assert remaining == 1.0
    assert (
        check_step_stall(
            last_step_progress_at=2000.0, steps_completed_in_run=1, next_step=2, max_step_stall_seconds=None
        )
        is None
    )
    with pytest.raises(RuntimeError, match="Step-stall watchdog tripped"):
        check_step_stall(
            last_step_progress_at=2000.0,
            steps_completed_in_run=1,
            next_step=2,
            max_step_stall_seconds=config.max_step_stall_seconds,
            max_first_step_stall_seconds=config.max_first_step_stall_seconds,
            now=2100.0,
        )


def test_admitting_a_complete_group_preserves_infra_error_window(monkeypatch):
    """Regression: admitting a healthy group in _process_group must succeed and
    must NOT reset the rolling infra-error window."""
    from prime_rl.orchestrator import train_sink as train_sink_mod
    from prime_rl.transports.batch import TrainingSample

    sink = _make_sink(window=10, max_rate=0.5)
    # Give the fake algo action_loss_type so stamp_loss_routing works.
    env = sink.train_envs.get.return_value
    env.algorithm.action_loss_type = "rl"

    monkeypatch.setattr(
        train_sink_mod,
        "train_work",
        lambda ep: SimpleNamespace(policy=None),
    )
    monkeypatch.setattr(
        train_sink_mod,
        "iter_trainable_traces",
        lambda group: [(ep, ep.traces[0]) for ep in group if ep.traces],
    )
    monkeypatch.setattr(
        train_sink_mod,
        "trace_to_samples",
        lambda trace, env_name: [
            TrainingSample(
                token_ids=[1, 2, 3],
                mask=[False, True, True],
                logprobs=[0.0, -0.1, -0.2],
                temperatures=[1.0, 1.0, 1.0],
                advantages=[0.0, 1.0, 1.0],
                env_name=env_name,
            )
        ],
    )

    # Record 3 prior sandbox errors in another incomplete group, then complete a 4-episode healthy group.
    for i in range(3):
        asyncio.run(sink.add(_make_episode(group_id=f"err_{i}", error_type="SandboxError")))
    for i in range(4):
        ep = _make_episode(group_id="admitted_group", error_type=None)
        ep.id = f"ok_{i}"
        ep.traces[0].id = f"t_ok_{i}"
        asyncio.run(sink.add(ep))

    assert len(sink.pending_batch) == 4
    assert sink.zero_output_units == 0
    assert len(sink._infra_error_window) == 7
    assert sink._infra_error_count == 3


@pytest.mark.parametrize(("interval", "max_steps"), [(3, 200), (None, 9), (3, 9), (None, 200)])
def test_stall_cannot_overwrite_a_shipped_sampler_snapshot(monkeypatch, interval, max_steps):
    from prime_rl.orchestrator.orchestrator import Orchestrator

    orch = object.__new__(Orchestrator)
    orch.config = SimpleNamespace(ckpt=SimpleNamespace(interval=interval), max_steps=max_steps)
    orch.progress = Progress(step=9)
    orch.train_source = SimpleNamespace(cursor=100)
    snapshots = []
    orch.ckpt_manager = SimpleNamespace(save=lambda p, source, step: snapshots.append((step, p.step, source.cursor)))
    orch.setup = AsyncMock()
    orch.stop = AsyncMock()
    orch.image_prefetcher = None
    orch.lag_monitor = SimpleNamespace(run=AsyncMock())
    orch.dispatcher = SimpleNamespace(start=AsyncMock())
    orch.watcher = SimpleNamespace(start=AsyncMock())
    orch.periodic_logger = SimpleNamespace(start=AsyncMock())
    monkeypatch.setattr("prime_rl.orchestrator.orchestrator.EventLoopStallWatchdog.run", AsyncMock())

    async def stalled():
        await orch.maybe_save_ckpt(9)
        orch.progress.step += 1
        orch.train_source.cursor += 1
        raise RuntimeError("step stalled")

    orch.main_loop = stalled
    with pytest.raises(RuntimeError, match="step stalled"):
        asyncio.run(orch.start())
    assert snapshots == ([(9, 9, 100)] if interval or max_steps == 9 else [])
    assert orch.progress.step == 10
    orch.stop.assert_awaited_once()
