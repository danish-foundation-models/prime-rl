"""Async-pipelined RL orchestrator.

``Orchestrator`` owns the shared state (policy, progress, ckpt, monitor)
and drives the pipeline. Components are single-purpose:

- ``Dispatcher`` schedules environment runs and emits completed episodes.
- ``TrainSink`` ingests train rollouts (score → admission → sample compilation)
  and returns a ``TrainBatch`` when the threshold is met.
- ``EvalSink`` ingests eval rollouts and returns an ``EvalBatch`` (the full
  returned cohort) on epoch completion.
- ``TrainEpisodes`` / ``EvalEpisodes`` preserve episode boundaries and build per-step metrics.
- ``WeightWatcher`` advances ``Policy`` and notifies observers.
- ``PeriodicLogger`` polls the components on a shared interval for the
  ``_timestamp``-axis pipeline log.

Components don't reference the orchestrator. The orchestrator wires them
in ``setup()`` and drives them from ``main_loop()``.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections import Counter
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from verifiers.v1.runtimes import set_base_sandbox_labels

if TYPE_CHECKING:
    from transformers.tokenization_utils import PreTrainedTokenizer

    from prime_rl.orchestrator.ckpt import CheckpointManager
    from prime_rl.transports.batch.base import BatchSender
import prime_rl._compat  # noqa: F401 — patch ring_flash_attn compat before transitive imports
from prime_rl import monitors
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.algo.routing import is_trainable
from prime_rl.orchestrator.annotations import stamp_arrival, stamp_batch
from prime_rl.orchestrator.ckpt import setup_ckpt_manager
from prime_rl.orchestrator.clients import AdminPlane, InferenceClient, setup_admin_plane
from prime_rl.orchestrator.concurrency import ConcurrencyController
from prime_rl.orchestrator.dispatcher import Dispatcher, DispatcherMetrics, DispatcherMode
from prime_rl.orchestrator.envs import EvalEnvs, TrainEnvs
from prime_rl.orchestrator.eval_sink import EvalSink
from prime_rl.orchestrator.eval_source import EvalSource
from prime_rl.orchestrator.image_prefetch import ImagePrefetcher
from prime_rl.orchestrator.inference_metrics import InferenceMetricsCollector
from prime_rl.orchestrator.loop_annotations import annotate_episode
from prime_rl.orchestrator.metrics import TrainEpisodes, dispatch_failure_metrics
from prime_rl.orchestrator.packing import BatchPacker
from prime_rl.orchestrator.patches import (
    monkey_patch_chat_completion_logprobs,
    monkey_patch_oai_iterable_types,
)
from prime_rl.orchestrator.periodic_logger import PeriodicLogger
from prime_rl.orchestrator.train_sink import TrainSink, check_step_stall
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import (
    DispatchFailure,
    EvalBatch,
    GroupCancellation,
    Policy,
    Progress,
    TrainBatch,
)
from prime_rl.orchestrator.utils import (
    episode_group_id,
    episode_staleness,
    eval_work,
    get_process_rss_gib,
    intercept_vf_logging,
    set_default_executor,
    trim_process_memory,
)
from prime_rl.orchestrator.watcher import WeightWatcher
from prime_rl.transports.batch import setup_batch_sender
from prime_rl.transports.weights import WeightReceiver, setup_weight_receiver
from prime_rl.utils.async_utils import EventLoopLagMonitor, EventLoopLagStats, EventLoopStallWatchdog, safe_cancel
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl.utils.logger import format_time, get_logger, setup_logger
from prime_rl.utils.model_loading import setup_tokenizer
from prime_rl.utils.pathing import get_broadcast_dir, get_resume_ready_path, wait_for_path
from prime_rl.utils.utils import clean_exit, resolve_latest_ckpt_step

monkey_patch_oai_iterable_types()
monkey_patch_chat_completion_logprobs()


# Wall-clock budget for post-training cleanup; force-exit if graceful
# shutdown wedges (env-server ZMQ recv, vLLM admin aclose, etc)
SHUTDOWN_TIMEOUT_S = 300

# Abort after this many consecutive train batches contain no samples.
MAX_CONSECUTIVE_EMPTY_BATCHES = 10

# Maximum batches the orchestrator may run ahead of the trainer. The
# dispatcher is paused via ``update_dispatch_gate`` once this is exceeded;
# resumed when the watcher advances ``policy.version``.
TARGET_LAG = 1

# Default wait for the trainer's startup weight broadcast when no ckpt block
# configures ``wait_for_weights_timeout`` (e.g. a from-scratch run). The
# broadcast is always coming, so wait rather than fail immediately.
STARTUP_WEIGHT_WAIT_TIMEOUT_S = 1200


class Orchestrator:
    # Set in ``__init__``
    config: OrchestratorConfig
    progress: Progress
    policy: Policy
    stopped: asyncio.Event
    draining: bool
    last_batch_at: float | None
    consecutive_empty_batches: int
    eval_triggered_at: dict[tuple[str, int], float]
    ckpt_manager: CheckpointManager
    component_tasks: list[asyncio.Task]

    # Always set by ``setup()``
    tokenizer: PreTrainedTokenizer
    clients: InferenceClient | None
    admin_plane: AdminPlane | None
    sender: BatchSender | None
    packer: BatchPacker | None
    train_envs: TrainEnvs
    train_source: TrainSource
    train_sink: TrainSink
    dispatcher: Dispatcher
    concurrency: ConcurrencyController
    watcher: WeightWatcher
    lag_monitor: EventLoopLagMonitor
    periodic_logger: PeriodicLogger

    # Set by ``setup()`` only when relevant config is present
    heart: Heartbeat | None
    inference_metrics: InferenceMetricsCollector | None
    eval_envs: EvalEnvs | None
    eval_sink: EvalSink | None
    eval_source: EvalSource | None
    receiver: WeightReceiver
    resume_step: int | None
    lag_task: asyncio.Task | None
    stall_watchdog: asyncio.Task | None
    image_prefetcher: ImagePrefetcher | None

    def __init__(self, config: OrchestratorConfig) -> None:
        self.config = config
        setup_logger(config.log.level, json_logging=config.log.json_logging)
        # Route the in-process v1 library logging through our handler. The
        # env server runs in a child process, so its logging is separate.
        intercept_vf_logging(logger="verifiers.v1", level="WARN")
        get_logger().info("Starting orchestrator")

        self.progress = Progress()
        self.ckpt_manager = setup_ckpt_manager(config.output_dir, config.ckpt)
        self.policy = Policy(version=0, model_name="")
        self.stopped = asyncio.Event()
        # True after the final train step ships — pipeline winds down without
        # scheduling new train rollouts
        self.draining = False
        # Previous ``TrainBatch`` arrival timestamp; reset every ship so
        # ``step_time`` in the success log is real sink-to-sink cycle time
        self.last_batch_at = None
        # Last time a real training step shipped (or loop start); drives the step-stall watchdog.
        self.last_step_progress_at: float | None = None
        self._steps_completed_in_run = 0
        # Trigger timestamps so eval success logs can report epoch duration
        self.eval_triggered_at = {}
        self.consecutive_empty_batches = 0
        self.gate_closed_at = None
        # Pulsed after inference applies a policy so held work can re-check it.
        self.version_advanced = asyncio.Event()
        self.wait_for_policy_time = 0.0
        self.eval_triggered_steps: set[int] = set()
        self.component_tasks = []

        # Always assigned by ``setup()``; None-initialized so teardown can run
        # on a partially completed setup with plain attribute checks
        self.clients = None
        self.admin_plane = None

        # Optional attributes — ``setup()`` populates them when the relevant
        # config is present
        self.heart = None
        self.inference_metrics = None
        self.eval_envs = None
        self.eval_sink = None
        self.eval_source = None
        self.resume_step = None
        self.lag_task = None
        self.stall_watchdog = None
        self.image_prefetcher = None
        self.packer = None

    # ── lifecycle ──────────────────────────────────────────────────────────

    async def setup(self) -> None:
        """Install envs, load models/pools, resume from checkpoint, and
        construct the pipeline components."""
        config = self.config
        set_default_executor()

        get_logger().info(f"Initializing tokenizer ({config.tokenizer})")
        t0 = time.perf_counter()
        self.tokenizer = setup_tokenizer(config.tokenizer)
        get_logger().debug(f"Initialized tokenizer in {format_time(time.perf_counter() - t0)}")

        # The one model prime-rl hosts: the live policy. Frozen model
        # references are external endpoints — each env's Algorithm builds its
        # own pools in ``setup()`` below.
        get_logger().info(f"Initializing policy inference pool ({config.model})")
        self.clients = InferenceClient(
            config.model.client,
            model_name=config.model.name,
            train_client_type="renderer",
            eval_client_type="openai_chat_completions",
            renderer_config=config.renderer,
        )
        self.admin_plane = setup_admin_plane(
            config.model.client, config.model.name, roles=config.inference_metrics_roles
        )

        await monitors.setup(
            producer="orch",
            wandb=config.monitors.wandb,
            prime=config.monitors.prime,
            file=config.monitors.file,
            output_dir=config.output_dir,
            run_config=config,
            train_env_names=[env.resolved_name for env in config.train.source],
            eval_env_names=[source.resolved_name for source in config.eval.source] if config.eval is not None else [],
        )
        # The launcher-set $PRL_RUN_ID is the run identity; standalone runs mint a local one.
        self.run_id = os.environ.get("PRL_RUN_ID") or uuid.uuid4().hex
        # Base labels for sandboxes created in this process; env-server processes read
        # the same launcher-set env var themselves.
        self.run_name = os.environ.get("PRL_RUN_NAME")
        if self.run_name:
            set_base_sandbox_labels([self.run_name])

        if config.heartbeat is not None:
            self.heart = Heartbeat(config.heartbeat.url)

        self.train_envs = TrainEnvs(
            config.train.source,
            config.env_addresses,
            clients=self.clients,
            renderer_config=config.renderer,
        )
        if config.eval is not None:
            self.eval_envs = EvalEnvs(config.eval.source, config.env_addresses)

        if config.resume is not None:
            if config.resume.dir is not None:
                self.resume_step = config.resume.dir_step
            else:
                self.resume_step = config.resume.step
                if self.resume_step is None:
                    self.resume_step = resolve_latest_ckpt_step(self.ckpt_manager.ckpt_dir)

        # Resume below may bump ``policy.version`` and the LoRA model name
        self.policy.model_name = self.clients.model_name

        # The checkpoint finished step ``resume_step``; resume at the next step. Derive the step
        # from ``resume_step`` (not the loaded progress.step) so it stays coordinated with the
        # trainer even when ``ckpt.skip_progress`` leaves the counter unrestored. The curricula
        # themselves are restored below, once the envs are loaded.
        if self.resume_step is not None:
            self.progress.step = self.resume_step + 1
            get_logger().info(f"Resuming from step {self.resume_step}")
        else:
            get_logger().info("Starting from scratch")

        # Transports are local setup — initialize them before the env and inference waits.
        self.packer = BatchPacker(config)
        get_logger().info(f"Initializing micro batch sender ({config.rollout_transport})")
        self.sender = setup_batch_sender(
            config.output_dir, config.num_train_workers, self.progress.step, config.rollout_transport
        )

        async def initialize_inference() -> None:
            get_logger().info("Waiting for policy inference pool to be ready")
            t0 = time.perf_counter()
            await self.admin_plane.wait_for_ready(config.model.name)
            get_logger().success(f"Policy inference pool ready after {format_time(time.perf_counter() - t0)}")
            if config.weight_broadcast.type == "nccl":
                resume_ready = get_resume_ready_path(config.output_dir, self.resume_step)
                if resume_ready is not None:
                    # Do not pause engines or start worker RPCs while the trainer
                    # is still restoring its checkpoint. Policy sync below is mandatory.
                    get_logger().info(f"Waiting for trainer checkpoint restore at step {self.resume_step}")
                    await asyncio.wait_for(wait_for_path(resume_ready), timeout=config.weight_broadcast.timeout)
            get_logger().info(f"Initializing weight broadcast ({config.weight_broadcast})")
            t0 = time.perf_counter()
            # A LoRA run's adapter is registered under the base model name: the
            # single adapter shadows it (vLLM resolves lora_requests before the
            # base-model match), so requests keep addressing one stable name.
            self.receiver = setup_weight_receiver(
                get_broadcast_dir(config.output_dir),
                config.weight_broadcast,
                admin_plane=self.admin_plane,
                model_name=config.model.name,
            )
            await self.receiver.initialize()
            get_logger().debug(f"Initialized weight broadcast in {format_time(time.perf_counter() - t0)}")

            # Sync inference to the incoming policy before the first step, rendezvousing
            # with the trainer's startup broadcast (v{resume_step} on resume, v0 from
            # scratch). The startup broadcast is always coming, so wait for it rather
            # than failing immediately when it is not there yet.
            sync_version = self.resume_step if self.resume_step is not None else 0
            wait_timeout = (config.ckpt.wait_for_weights_timeout if config.ckpt else None) or (
                STARTUP_WEIGHT_WAIT_TIMEOUT_S
            )

            # Join the trainer promptly while task loading proceeds off the event loop.
            self.watcher = WeightWatcher(self.receiver, policy=self.policy, observers=[], ckpt_step=sync_version)
            get_logger().info(f"Syncing inference to the trainer's startup broadcast (v{sync_version})")
            t0 = time.perf_counter()
            await self.watcher.sync_startup(sync_version, timeout=wait_timeout)
            get_logger().info(f"Startup policy synchronized in {format_time(time.perf_counter() - t0)}")

        async def initialize_environments() -> None:
            get_logger().info(f"Loading train environments ({', '.join(self.train_envs.names)})")
            t0 = time.perf_counter()
            await self.train_envs.start()
            get_logger().success(f"Train environments ready in {format_time(time.perf_counter() - t0)}")

            if self.eval_envs is not None:
                get_logger().info(f"Loading eval environments ({', '.join(self.eval_envs.names)})")
                t0 = time.perf_counter()
                await self.eval_envs.start()
                get_logger().success(f"Eval environments ready in {format_time(time.perf_counter() - t0)}")

        # Pool loading and inference bootstrap are independent. Keep one dataset
        # decoder, but overlap its work with model load and weight synchronization.
        async with asyncio.TaskGroup() as startup:
            startup.create_task(initialize_environments())
            startup.create_task(initialize_inference())

        get_logger().info("Initializing training curricula and task identities")
        t0 = time.perf_counter()
        scheduler = None
        if config.concurrency.throughput_balancing:
            from prime_rl.orchestrator.throughput_scheduler import ThroughputScheduler

            if config.batch_size is None:
                raise ValueError("throughput_balancing requires trace-count batches")
            if config.concurrency.category_targets and not config.constant_trainer_batch_size:
                raise ValueError("category_targets requires constant_trainer_batch_size")
            scheduler = ThroughputScheduler(
                [
                    (
                        e.name,
                        e.config.balance_category or e.config.env.taskset.id,
                        float(e.config.ratio),
                        e.config.group_size,
                    )
                    for e in self.train_envs
                ],
                window=config.batch_size * config.concurrency.lookahead_batches,
                category_targets=config.concurrency.category_targets,
                batch_tolerance=config.concurrency.category_batch_tolerance,
                max_surplus=config.concurrency.category_max_surplus,
                batch_size=config.batch_size,
                target_mix=config.concurrency.scheduler_target_mix,
                oversampling=config.concurrency.scheduler_oversampling,
                min_oversampling=config.concurrency.scheduler_min_oversampling,
                max_oversampling=config.concurrency.scheduler_max_oversampling,
                acceptance_floor=config.concurrency.scheduler_acceptance_floor,
                inventory_factor=config.concurrency.scheduler_inventory_factor,
                refill_groups=config.concurrency.scheduler_refill_groups,
                rebalance_on_resume=config.concurrency.rebalance_on_resume,
            )
        self.train_source = await asyncio.to_thread(
            TrainSource,
            self.train_envs,
            scheduler=scheduler,
            quarantine_path=config.output_dir / "quarantined-images.json",
        )
        if config.image_prefetch.enabled:
            self.image_prefetcher = ImagePrefetcher(config.image_prefetch, self.train_source)
        get_logger().info(f"Training curricula ready in {format_time(time.perf_counter() - t0)}")
        if self.resume_step is not None:
            resume = self.config.resume
            resume_path = resume.dir / "orchestrator" if resume is not None and resume.dir is not None else None
            self.ckpt_manager.load(self.progress, self.train_source, step=self.resume_step, path=resume_path)
            self.progress.step = self.resume_step + 1

        # Build + ready pools for each env's frozen generation source and the
        # algorithm's frozen reference model
        await asyncio.gather(
            *(env.generation_source.setup() for env in self.train_envs),
            *(env.algorithm.setup() for env in self.train_envs),
        )

        self.eval_source: EvalSource | None = (
            EvalSource(
                self.eval_envs,
                config.eval,
                is_resumed=self.resume_step is not None,
            )
            if config.eval is not None and self.eval_envs is not None
            else None
        )

        log_interval = config.log.interval
        wandb_enabled = monitors.get(monitors.WandbMonitor) is not None

        self.concurrency = ConcurrencyController(config.concurrency, fallback_cost=config.seq_len)
        self.dispatcher = Dispatcher(
            train_envs=self.train_envs,
            eval_envs=self.eval_envs,
            train_source=self.train_source,
            eval_source=self.eval_source,
            policy_clients=self.clients,
            policy=self.policy,
            progress=self.progress,
            initial_max_inflight=self.concurrency.max_inflight,
            max_inflight_ceiling=config.concurrency.max_inflight,
            tasks_per_minute=config.tasks_per_minute,
            max_off_policy_steps=config.max_off_policy_steps,
            run_id=self.run_id,
            run_name=self.run_name,
            on_episode_complete=self.record_episode_cost,
        )
        self.concurrency.bind(
            set_limit=self.dispatcher.set_limit,
            get_inflight=lambda: self.dispatcher.current_inflight,
        )
        # The collector always polls — it feeds the concurrency controller;
        # metrics fan out to every registered monitor when collection is on.
        self.inference_metrics = InferenceMetricsCollector(
            self.admin_plane.clients,
            roles=config.inference_metrics_roles,
            on_load=self.concurrency.observe,
            log_metrics=config.collect_inference_metrics,
        )
        # One awaited scrape so the concurrency controller derives (and logs) its
        # initial limit before the loop-start line; failures are tolerated.
        await self.inference_metrics.probe()
        await self.inference_metrics.start()
        self.train_sink = TrainSink(
            config,
            tokenizer=self.tokenizer,
            train_envs=self.train_envs,
            progress=self.progress,
            batch_size=config.batch_size,
            token_batch_size=config.token_batch_size,
            on_result=self.train_source.on_result,
        )
        self.train_sink.on_infra_outcome = self.concurrency.record_infra_outcome

        self.train_sink.scheduler = self.train_source.scheduler

        self.eval_sink = EvalSink(eval_envs=self.eval_envs) if self.eval_envs is not None else None
        self.watcher.observers.append(self.dispatcher)
        if self.eval_source is not None:
            self.watcher.on_update(self.trigger_eval)
        self.watcher.on_update(self.on_policy_update)
        # Single periodic logger for the whole pipeline. It's the only
        # consumer of ``dispatcher.metrics.drained()`` (which clears on read)
        self.lag_monitor = EventLoopLagMonitor()
        self.periodic_logger = PeriodicLogger(
            name="Pipeline",
            collect=self.collect_pipeline_view,
            metric_keys=[
                *list(self.dispatcher.gauges().keys()),
                *list(self.concurrency.gauges().keys()),
                *self.inference_metrics.prompt_metric_keys,
                *DispatcherMetrics.drain_keys(
                    train_envs={e.name for e in self.train_envs},
                    eval_envs={e.name for e in self.eval_envs} if self.eval_envs is not None else set(),
                ),
                *list(self.watcher.gauges().keys()),
                "event_loop_lag/min",
                "event_loop_lag/mean",
                "event_loop_lag/median",
                "event_loop_lag/p90",
                "event_loop_lag/p99",
                "event_loop_lag/max",
                "event_loop_lag/n",
            ],
            interval=log_interval,
            wandb_enabled=wandb_enabled,
        )

        if config.concurrency.lookahead_batches is not None:
            if config.batch_size is None:
                raise ValueError("Balanced lookahead currently requires batch_size (trace count)")
            self.dispatcher.train_admission = self.allowed_train_sources
            self.dispatcher.eval_fraction = config.concurrency.eval_fraction
            self.train_sink.on_group_retired = lambda gid: self.dispatcher.train_reservations.pop(gid, None)
        if config.degenerate_turns.enabled:
            self.dispatcher.degenerate_turns = config.degenerate_turns

        # Consumers are now installed; announce the policy already transferred.
        await self.watcher.notify_current_policy()

    async def start(self) -> None:
        """Run the orchestrator until shutdown. Drives setup, spawns the
        background tasks, runs the main loop in this task, then cleans up."""
        await self.setup()
        config = self.config
        get_logger().info(f"Starting orchestrator loop (max_steps={config.max_steps or 'infinite'})")
        start_time = time.perf_counter()

        # Spawn background loops (dispatcher schedules, watcher polls). The
        # pipeline ``main_loop`` runs inline in this task; the single
        # ``PeriodicLogger`` polls dispatcher / watcher / sinks / lag
        # monitor each ``log.interval`` seconds for the pipeline-view log
        self.lag_task = asyncio.create_task(self.lag_monitor.run(), name="event_loop_lag")
        self.stall_watchdog = asyncio.create_task(EventLoopStallWatchdog().run(), name="event_loop_stall_watchdog")
        await self.periodic_logger.start()
        self.component_tasks = [
            asyncio.create_task(self.dispatcher.start(), name="dispatcher"),
            asyncio.create_task(self.watcher.start(), name="watcher"),
        ]
        if self.image_prefetcher is not None:
            if self.image_prefetcher.env_names:
                self.component_tasks.append(asyncio.create_task(self.image_prefetcher.run(), name="image_prefetch"))
            else:
                get_logger().info("Image prefetch has no train envs that name gateway images")

        # Anchor step-time clock so the first step measures startup → first batch
        now = time.perf_counter()
        self.last_batch_at = now
        self.last_step_progress_at = now

        # ``clean_exit`` stays False if ``main_loop`` raises (signal-driven
        # CancelledError, KeyboardInterrupt, or a real error), so the teardown
        # logs a forced-cleanup warning instead of a clean-exit success.
        clean_exit = False
        try:
            await self.main_loop()
            clean_exit = True
        finally:
            elapsed = format_time(time.perf_counter() - start_time)
            if clean_exit:
                get_logger().success(f"Orchestrator step loop done in {elapsed}")
                # The collector logs to the W&B run, so it must stop before
                # finalize marks the run finished
                if self.inference_metrics is not None:
                    await self.inference_metrics.stop()
                # Finalize only on a clean exit — a crashed run must not be marked
                # completed; the platform run's atexit hook marks it failed instead.
                await monitors.finalize()
            else:
                get_logger().warning(f"Orchestrator interrupted after {elapsed} — forcing cleanup (not a clean exit)")
            # The next batch may already have mutated the sampler. Never
            # overwrite a shipped step with live state during teardown.
            await self.stop()
            if clean_exit:
                get_logger().success("Orchestrator finished")
            else:
                get_logger().warning("Orchestrator cleanup complete (forced)")
            trim_process_memory()

    async def wait_for_version(self, version: int, reason: str) -> None:
        """Bounded wait until the watcher has applied v{version}."""
        if self.policy.version >= version:
            return
        get_logger().info(f"Waiting for inference to apply policy v{version} {reason}")

        # A queued batch still needs a complete trainer update. On LUMI a
        # single update can exceed the timeout for the transfer itself.
        timeout = self.config.max_step_stall_seconds or self.config.weight_broadcast.timeout
        while self.policy.version < version:
            previous = self.policy.version
            deadline = time.monotonic() + timeout
            while self.policy.version == previous:
                self.version_advanced.clear()
                # A dead watcher can never deliver the broadcast — fail out
                # instead of idling until the timeout.
                self._raise_if_component_stopped()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"Inference still at policy v{previous} after {timeout}s waiting for v{version} {reason}"
                    )
                try:
                    await asyncio.wait_for(self.version_advanced.wait(), timeout=min(remaining, 5))
                except asyncio.TimeoutError:
                    pass

    async def wait_for_final_broadcast(self) -> None:
        """Stay alive for the trainer's last broadcast. Every broadcast is a
        blocking rendezvous — tearing down the watcher before it would strand
        the trainer inside the handshake."""
        if self.config.max_steps is None:
            return
        await self.wait_for_version(self.config.max_steps, reason="before shutdown")

    async def main_loop(self) -> None:
        """Consume dispatcher results and route them to the train / eval sink.

        Native episodes are persisted as verifier artifacts. Dispatch failures
        and group cancellations remain internal accounting events.

        The sinks return a finalized batch (or ``None``); we just dispatch on
        the result."""
        while not self.stopped.is_set():
            self._raise_if_component_stopped()
            if not self.draining:
                self._check_step_stall()
            if self.draining and self.dispatcher.is_idle:
                # The last update may trigger a final evaluation. Keep the
                # watcher alive and drain that work before declaring success.
                await self.wait_for_final_broadcast()
                if not self.dispatcher.is_idle:
                    continue
                get_logger().info("Pipeline drained, exiting main loop")
                self.stopped.set()
                break

            try:
                item = await asyncio.wait_for(self.dispatcher.out_q.get(), timeout=0.5)
            except asyncio.TimeoutError:
                self._raise_if_component_stopped()
                continue

            if isinstance(item, GroupCancellation):
                assert item.kind == "train"  # eval groups are never dropped
                train_batch = await self.train_sink.cancel(item)
                if train_batch is not None and not self.draining and not self.stopped.is_set():
                    await self.finalize_train_batch(train_batch)
                continue
            if isinstance(item, DispatchFailure):
                if item.kind == "eval":
                    assert self.eval_sink is not None
                    eval_batch = self.eval_sink.fail(item)
                    if eval_batch is not None:
                        await self.finalize_eval_batch(eval_batch)
                else:
                    train_batch = await self.train_sink.fail(item)
                    if train_batch is not None and not self.draining and not self.stopped.is_set():
                        await self.finalize_train_batch(train_batch)
                continue
            episode = item

            # Every completed rollout — errored, rejected, or never batched — lands in the
            # ``all`` trace file the moment it arrives, so it survives crashes and drains.
            # Train rollouts belong to the batch window currently collecting (``progress.step``),
            # eval rollouts to the step whose eval triggered them.
            if episode.run is None:
                raise ValueError("Dispatched episode is missing run identity")
            if not isinstance(episode.run, vf.TrainRunInfo):
                raise ValueError("Orchestrated episode is missing training-run provenance")
            kind = episode.run.work.type
            step = episode.run.work.step if kind == "eval" else self.progress.step
            await asyncio.to_thread(annotate_episode, episode)
            stamp_arrival([episode], kind, step)
            await monitors.log([episode], step, kind, "all")

            if kind == "eval":
                assert self.eval_sink is not None  # eval rollouts only emitted when eval is configured
                eval_batch = self.eval_sink.add(episode)
                if eval_batch is not None:
                    await self.finalize_eval_batch(eval_batch)
                continue

            train_batch = await self.train_sink.add(episode)
            # In drain mode any late-arriving train batch is dropped — we
            # don't want to ship past ``max_steps``
            if train_batch is not None and not self.draining and not self.stopped.is_set():
                await self.finalize_train_batch(train_batch)

    def _check_step_stall(self, now: float | None = None) -> float | None:
        """Return the remaining step budget for blocking operations."""
        return check_step_stall(
            last_step_progress_at=self.last_step_progress_at,
            steps_completed_in_run=self._steps_completed_in_run,
            next_step=self.progress.step,
            max_step_stall_seconds=self.config.max_step_stall_seconds,
            max_first_step_stall_seconds=self.config.max_first_step_stall_seconds,
            now=now,
        )

    def _raise_if_component_stopped(self) -> None:
        """Propagate unexpected background-component termination to the run."""
        for task in self.component_tasks:
            if not task.done():
                continue
            if task.cancelled():
                raise RuntimeError(f"{task.get_name()} stopped unexpectedly")
            error = task.exception()
            if error is not None:
                raise error
            raise RuntimeError(f"{task.get_name()} exited unexpectedly")

    async def finalize_train_batch(self, batch: TrainBatch) -> None:
        """Ship one ``TrainBatch`` out to the trainer and handle the I/O
        side-effects (ckpt, monitors.log, reference scoring, sender.send,
        metrics, heartbeat, progress, eval trigger). The sink has already
        done all data-transformation work."""
        config = self.config
        step = self.progress.step

        # Sink-to-sink cycle time — the actual time between batches, not
        # including the orchestrator's ship I/O (overlapped with the
        # dispatcher producing the next batch)
        now = time.perf_counter()
        step_time = (now - self.last_batch_at) if self.last_batch_at is not None else 0.0
        self.last_batch_at = now

        # A resume can start past the end (checkpoint written at the final
        # step, or a lowered ``max_steps``): never ship beyond the budget.
        if config.max_steps is not None and step > config.max_steps:
            await self.start_draining(f"Step {step} exceeds max_steps={config.max_steps}")
            return

        if not batch.samples:
            self.consecutive_empty_batches += 1
            get_logger().warning(
                f"Step {step}: empty train batch after {len(batch.episodes)} finalized episodes "
                f"(consecutive empty batches: "
                f"{self.consecutive_empty_batches}/{MAX_CONSECUTIVE_EMPTY_BATCHES})"
            )
            if self.consecutive_empty_batches >= MAX_CONSECUTIVE_EMPTY_BATCHES:
                raise RuntimeError(
                    f"{self.consecutive_empty_batches} consecutive empty train batches — "
                    "check algorithm credit and task difficulty."
                )
            return
        self.consecutive_empty_batches = 0
        effective = batch.cohort.effective
        n_trainable = sum(is_trainable(record.trace) for record in effective.records)
        if effective.num_traces and n_trainable / effective.num_traces <= 0.1:
            get_logger().warning(
                f"Only {n_trainable}/{effective.num_traces} effective traces are trainable "
                f"({n_trainable / effective.num_traces:.1%}) — consider reviewing task difficulty"
            )

        # Ship batch ``step`` only once inference has applied v{step-1-TARGET_LAG}.
        # Without this, fast envs fill batches from buffered rollouts and the
        # orchestrator races arbitrarily far ahead of the trainer. Always
        # satisfiable: the trainer broadcasts every version, and
        # ``wait_for_final_broadcast`` keeps the watcher alive through the last
        # rendezvous after the pipeline drains.
        required_version = step - 1 - TARGET_LAG
        if self.policy.version < required_version:
            get_logger().info(
                f"Holding batch {step} until inference applies policy v{required_version} "
                f"(currently v{self.policy.version})"
            )
            hold_start = time.perf_counter()
            while True:
                self.version_advanced.clear()
                if self.policy.version >= required_version:
                    break
                self._raise_if_component_stopped()
                self._check_step_stall()
                try:
                    await asyncio.wait_for(self.version_advanced.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
            self.wait_for_policy_time += time.perf_counter() - hold_start

        # The effective (clean, trained-on) subset is logged at ship time as annotation
        # records against each trace's arrival record - membership, advantages, the step
        # it shipped at - never a second episode copy.
        await monitors.log(effective.vf_episodes, step, "train", "effective")
        await monitors.log_annotations(stamp_batch(effective.vf_episodes, step))

        # A lost subscriber or a stalled pack worker must not leave the main
        # loop blocked beyond the original deadline. Never retry a partial send.
        phase = "packing"
        deadline = asyncio.timeout(self._check_step_stall())
        try:
            async with deadline:
                pack_start_time = time.perf_counter()
                rank_buffers = await self.packer.pack_encoded(batch.samples)
                send_start_time = time.perf_counter()
                pack_time = send_start_time - pack_start_time
                phase = "sending"
                await self.sender.send_encoded(rank_buffers)
                send_time = time.perf_counter() - send_start_time
                del rank_buffers
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            raise RuntimeError(f"Step-stall watchdog tripped while {phase} training batch {step}") from exc
        # Snapshot the shipped step with its full arrival window. On resume,
        # the caller advances from the checkpoint step to the next batch.
        num_tokens = batch.episodes.num_total_tokens
        num_rollouts = batch.episodes.num_traces
        group_ids = {episode_group_id(episode) for episode in batch.episodes}
        group_ids.update(failure.group_id for failure in batch.failures)
        num_unique_examples = len(group_ids)
        self.progress.total_tokens += num_tokens
        self.progress.total_samples += num_rollouts
        self.progress.total_problems += num_unique_examples
        save_ckpt_time = await self.maybe_save_ckpt(step)
        self.progress.step += 1
        self._steps_completed_in_run += 1
        self.last_step_progress_at = time.perf_counter()
        self.update_dispatch_gate()
        await asyncio.to_thread(trim_process_memory)
        orch_rss_gib = get_process_rss_gib()

        # Episode metrics over the {agg,<env>} × {all,effective} matrix. ``all`` is the
        # full arrival window; ``effective`` is the exact shipped cohort.
        metrics: dict[str, float] = {}
        for subset, pool in (("all", batch.episodes), ("effective", effective)):
            metrics |= pool.metrics.to_wandb(prefix="train/agg", subset=subset)
            for env_name, env_pool in pool.by_env().items():
                metrics |= env_pool.metrics.to_wandb(prefix=f"train/{env_name}", subset=subset)
        total_attempts = len(batch.episodes) + len(batch.failures)
        metrics |= dispatch_failure_metrics(batch.failures, prefix="train/agg/all", total_attempts=total_attempts)
        failures_by_env: dict[str, list[DispatchFailure]] = {}
        for failure in batch.failures:
            failures_by_env.setdefault(failure.env_name, []).append(failure)
        episodes_by_env = batch.episodes.by_env()
        for env_name in set(episodes_by_env) | set(failures_by_env):
            env_failures = failures_by_env.get(env_name, [])
            env_attempts = len(episodes_by_env.get(env_name, TrainEpisodes())) + len(env_failures)
            metrics |= dispatch_failure_metrics(
                env_failures,
                prefix=f"train/{env_name}/all",
                total_attempts=env_attempts,
            )

        # Progress / timing / env-share accounting (assembled here, not in the metrics
        # objects). ``num_tokens`` is over the full arrival window; the input/output breakdown is over
        # the effective (shipped) subset, summing the same ``vf.Trace`` token properties the metric
        # matrix reports.
        num_input = sum(record.trace.num_input_tokens for record in effective.records)
        num_output = sum(record.trace.num_output_tokens for record in effective.records)
        metrics |= {
            "progress/tokens": num_tokens,
            "progress/input_tokens": num_input,
            "progress/output_tokens": num_output,
            "progress/rollouts": num_rollouts,
            "progress/tasks": num_unique_examples,
            "progress/total_tokens": self.progress.total_tokens,
            "progress/total_rollouts": self.progress.total_samples,
            "progress/total_tasks": self.progress.total_problems,
            "time/step": step_time,
            "time/pack": pack_time,
            "time/send_batch": send_time,
            "time/save_ckpt": save_ckpt_time,
            "time/wait_for_policy": self.wait_for_policy_time,
            "perf/orch_host_rss_gib": orch_rss_gib,
            "step": step,
        }
        # Staleness of the shipped cohort, decomposed into its in-flight and
        # in-queue shares; ``dropped`` counts queued traces the sink voided
        # since the last ship.
        staleness = [episode_staleness(episode, step) for episode in effective]
        if staleness:
            totals, in_flight, in_queue = (list(values) for values in zip(*staleness))
            metrics |= {
                "off_policy/mean": sum(totals) / len(totals),
                "off_policy/max": float(max(totals)),
                "off_policy/in_flight/mean": sum(in_flight) / len(in_flight),
                "off_policy/in_flight/max": float(max(in_flight)),
                "off_policy/in_queue/mean": sum(in_queue) / len(in_queue),
                "off_policy/in_queue/max": float(max(in_queue)),
            }
        metrics["off_policy/dropped"] = float(self.train_sink.stale_drops)
        self.train_sink.stale_drops = 0
        for env_name, env_pool in batch.episodes.by_env().items():
            metrics[f"batch/{env_name}"] = env_pool.num_traces / batch.episodes.num_traces
        metrics |= self.train_source.metrics()
        if self.image_prefetcher is not None:
            metrics |= self.image_prefetcher.metrics()
        await monitors.log(metrics, step=step)

        active_step_time = max(step_time - self.wait_for_policy_time, 0.0)
        if step_time > 0 and self.wait_for_policy_time >= active_step_time:
            get_logger().warning(
                f"Orchestrator waited {format_time(self.wait_for_policy_time)} for policy updates, at least as long "
                f"as its {format_time(active_step_time)} active step time. Train-inference compute is imbalanced; "
                "add more trainer nodes."
            )

        shipped_episode_ids = {episode.id for episode in batch.cohort}
        discarded_episodes = [
            episode
            for episode in batch.episodes
            if episode.id not in shipped_episode_ids and episode.id not in batch.buffered_episode_ids
        ]
        stale_episodes = sum(episode.id in batch.episodes.cancelled for episode in discarded_episodes)
        errored_episodes = sum(
            episode.id not in batch.episodes.cancelled
            and (not episode.ok or any(trace.has_error for trace in episode.traces))
            for episode in discarded_episodes
        )
        num_attempts = len(batch.episodes) + len(batch.failures) + batch.cancelled_attempts
        num_discarded = len(discarded_episodes) + len(batch.failures) + batch.cancelled_attempts
        num_stale = stale_episodes + batch.stale_attempts
        num_errored = errored_episodes + len(batch.failures)
        num_no_signal = num_discarded - num_stale - num_errored
        if num_attempts and num_discarded / num_attempts > 0.5:
            get_logger().warning(
                f"Discarded {num_discarded}/{num_attempts} episodes ({num_discarded / num_attempts:.1%}): "
                f"stale={num_stale}, errored={num_errored}, no_signal={num_no_signal}. Review max_off_policy_steps, "
                "episode errors, and reward signal."
            )
        self.wait_for_policy_time = 0.0

        if self.heart is not None:
            self.heart.beat()

        self.log_train_batch(batch, step=step, step_time=step_time)

        # Drain right after shipping the final batch. Waiting for a further
        # batch to fill would burn inference on data that can never train —
        # and with a tight ``max_off_policy_steps`` it never fills at all (the
        # versions it would need are never broadcast).
        if config.max_steps is not None and step >= config.max_steps:
            await self.start_draining("Shipped the final batch")
        await asyncio.to_thread(trim_process_memory)

    async def start_draining(self, reason: str) -> None:
        """Stop scheduling train work and let the pipeline empty; triggered
        eval epochs still run to completion."""
        self.draining = True
        self.dispatcher.disable_train_scheduling()
        n_cancelled = await self.dispatcher.cancel_inflight_train_episodes()
        get_logger().info(
            f"{reason} — draining pipeline (cancelled {n_cancelled} in-flight "
            f"train episode(s); any in-flight evals will complete)"
        )

    async def trigger_eval(self, step: int) -> None:
        """Fire eligible eval epochs and flip to ``PREFER_EVAL`` if anything
        fires. No-op when eval is not configured."""
        if self.eval_source is None or step in self.eval_triggered_steps:
            return
        if (
            self.resume_step == step
            and self.config.eval is not None
            and not (self.config.eval.retrigger_on_resume or self.config.eval.eval_on_resume)
        ):
            return
        is_final = self.config.max_steps is not None and step >= self.config.max_steps
        fired = self.eval_source.trigger(step, force=is_final)
        if not fired:
            return
        self.eval_triggered_steps.add(step)
        reason = f"eval was triggered at step {step}"
        self.dispatcher.switch_mode(DispatcherMode.PREFER_EVAL, reason=reason)
        now = time.perf_counter()
        for env_name in fired:
            self.eval_triggered_at[(env_name, step)] = now
        assert self.eval_envs is not None
        census = {
            env_name: self.eval_envs.get(env_name).config.group_size * len(self.eval_envs.get(env_name).examples)
            for env_name in fired
        }
        get_logger().info(f"Starting evals in {', '.join(fired)} ({sum(census.values())} total rollouts)")

    def collect_pipeline_view(self) -> tuple[str, dict[str, float]]:
        """Pipeline view for the orchestrator's ``PeriodicLogger``. Returns
        ``(console_body, wandb_payload)``. Per-env ``(env=N, …)``
        breakdowns inline only when there's more than one train / eval env;
        the eval halves drop entirely when nothing is accumulating."""
        disp_gauges = self.dispatcher.gauges()
        disp_drain = self.dispatcher.metrics.drained(
            train_envs={e.name for e in self.train_envs},
            eval_envs={e.name for e in self.eval_envs} if self.eval_envs is not None else set(),
        )
        watcher_gauges = self.watcher.gauges()
        lag_stats = EventLoopLagStats.from_monitor(self.lag_monitor)

        inflight_by_env = self.dispatcher.inflight_by_env
        inflight_train = self.dispatcher.inflight_train_count
        inflight_eval = self.dispatcher.inflight_eval_count
        train_batch, train_target, _train_unit = self.train_sink.batch_progress()
        train_buffered = self.train_sink.buffered_count()
        train_batch_by_env = self.train_sink.pending_batch_by_env()
        eval_batches = self.eval_sink.batch_progress() if self.eval_sink is not None else []
        multi_train = len(self.train_envs) > 1
        multi_eval = self.eval_envs is not None and len(self.eval_envs) > 1

        # Train batch: finalized-group survivors only (0→target). Partial-group
        # arrivals are surfaced as a separate ``(+N buffered)`` addendum
        train_pct = train_batch / train_target if train_target else 0.0
        train_batch_part = f"Train batch {train_batch}/{train_target} ({train_pct:.1%})"
        if multi_train:
            pairs = [(e.name, train_batch_by_env.get(e.name, 0)) for e in self.train_envs]
            train_batch_part += " (" + ", ".join(f"{n}={v}" for n, v in pairs) + ")"
        if train_buffered:
            train_batch_part += f" (+{train_buffered} buffered)"

        eval_batch_part = ""
        for env, _step, eb, exp, _ebuf in eval_batches:
            eval_pct = eb / exp if exp else 0.0
            eval_batch_part += f" | {env} {eb}/{exp} ({eval_pct:.1%})"

        # Unified inflight tail: total, then train/eval split, then per-env
        # (only when more than one env of a kind makes the split ambiguous)
        inflight_part = (
            f"{inflight_train + inflight_eval} inflight episodes (train={inflight_train}, eval={inflight_eval}"
        )
        if multi_train or multi_eval:
            env_pairs = [(e.name, inflight_by_env.get(("train", e.name), 0)) for e in self.train_envs]
            if self.eval_envs is not None:
                env_pairs += [(e.name, inflight_by_env.get(("eval", e.name), 0)) for e in self.eval_envs]
            inflight_part += " | " + ", ".join(f"{n}={v}" for n, v in env_pairs)
        inflight_part += ")"

        body = train_batch_part + eval_batch_part + "; " + inflight_part

        payload: dict[str, float] = {**disp_gauges, **disp_drain, **watcher_gauges, **self.concurrency.gauges()}
        payload.update(self.inference_metrics.drain_prompt_metrics())
        if self.train_source.scheduler is not None:
            payload |= self.train_source.scheduler.metrics()
            if self.train_source.scheduler.batch_shortfall:
                body += f" | category shortfall={self.train_source.scheduler.batch_shortfall}"
            payload["scheduler/ready_traces"] = train_batch
            payload["scheduler/partial_group_episodes"] = train_buffered
            payload["scheduler/buffered_tokens"] = self.train_sink.buffered_token_count()
        if lag_stats.n > 0:
            payload["event_loop_lag/min"] = lag_stats.min
            payload["event_loop_lag/mean"] = lag_stats.mean
            payload["event_loop_lag/median"] = lag_stats.median
            payload["event_loop_lag/p90"] = lag_stats.p90
            payload["event_loop_lag/p99"] = lag_stats.p99
            payload["event_loop_lag/max"] = lag_stats.max
            payload["event_loop_lag/n"] = float(lag_stats.n)
        return body, payload

    def log_train_batch(self, batch: TrainBatch, *, step: int, step_time: float) -> None:
        """Per-step ``Step …`` success line. Multi-env runs append an indented ``╰─`` line per env.
        Every quality metric (Reward, Trainable, Turns, Branches, Max Off-Policy, Truncation) is
        computed over exactly the traces shipped to the trainer this step (``batch.cohort``).
        ``Error``, ``Cancelled``, and ``Ratio`` describe the step's full arrival window. Over the
        shipped set they are 0/0/share-of-shipped by construction, so the window is the only scope
        where they carry signal. A cancellation is a pipeline decision, not a rollout failure."""
        episodes = batch.episodes
        effective = batch.cohort.effective
        eff = effective.metrics
        n_generated = episodes.num_traces
        n_effective = effective.num_traces
        n_trainable = sum(is_trainable(record.trace) for record in effective.records)
        trainable_rate = (n_trainable / n_effective) if n_effective else 0.0
        max_off_policy_steps = max((episode_staleness(episode, step)[0] for episode in effective), default=0)

        head = (
            f"Step {step} | {format_time(step_time):>7} | Reward {eff.reward.mean():.4f} | "
            f"Trainable {n_trainable}/{n_effective} ({trainable_rate:.1%}) | "
            f"Turns {eff.num_turns.mean():.1f} | Branches {eff.num_branches.mean():.1f} | "
            f"Max Off-Policy {max_off_policy_steps} | "
            f"Error {episodes.metrics.has_error.mean():.1%} | Cancelled {episodes.metrics.cancelled.mean():.1%} | "
            f"Truncation {eff.is_truncated.mean():.1%} | Orch RSS {get_process_rss_gib():.1f} GiB"
        )
        if len(self.train_envs) <= 1:
            get_logger().success(head)
            return

        window_by_env = episodes.by_env()
        shipped_by_env = effective.by_env()
        env_names = sorted(set(window_by_env) | set(shipped_by_env))
        name_width = max((len(name) for name in env_names), default=0)
        lines = [head]
        for env_name in env_names:
            pool = window_by_env.get(env_name, TrainEpisodes())
            env_eff_pool = shipped_by_env.get(env_name, TrainEpisodes())
            env_eff = env_eff_pool.metrics
            ratio = (pool.num_traces / n_generated) if n_generated else 0.0
            lines.append(
                f"╰─ {env_name:<{name_width}} | Ratio {ratio:.1%} | Reward {env_eff.reward.mean():.4f} | "
                f"Turns {env_eff.num_turns.mean():.1f} | Branches {env_eff.num_branches.mean():.1f} | "
                f"Max Off-Policy {max((episode_staleness(episode, step)[0] for episode in env_eff_pool), default=0)} | "
                f"Error {pool.metrics.has_error.mean():.1%} | Cancelled {pool.metrics.cancelled.mean():.1%} | "
                f"Truncation {env_eff.is_truncated.mean():.1%}"
            )
        get_logger().success("\n\t\t ".join(lines))

    async def finalize_eval_batch(self, batch: EvalBatch) -> None:
        """Persist + log one completed eval epoch through the monitors."""
        if not batch.episodes and not batch.failures:
            get_logger().warning(f"Eval @ step={batch.step} env={batch.env_name}: no attempts returned, skipping log")
            return

        # The non-errored subset is logged on epoch completion (multiple eval envs share the
        # step's trace file — each epoch appends its cohort once, and every record carries
        # ``env_name``); the full returned cohort already streamed into ``all`` on arrival.
        if batch.episodes.effective:
            await monitors.log(batch.episodes.effective.vf_episodes, batch.step, "eval", "effective")
            await monitors.log_annotations(stamp_batch(batch.episodes.effective.vf_episodes, batch.step))
        policy_spans = [eval_work(episode).policy for episode in batch.episodes]
        if any(span is None for span in policy_spans):
            raise ValueError(f"Eval {batch.env_name} step {batch.step} is missing policy provenance")
        policy_versions = {span.start for span in policy_spans if span is not None}
        policy_versions.update(failure.policy_version for failure in batch.failures)
        policy_version = min(policy_versions)
        # Episode metrics over {all,effective} (eval batches are per-env, so no `agg` axis).
        # ``effective`` = non-errored; pass@k / pass^k only over the effective set.
        episodes = batch.episodes
        effective = episodes.effective
        metrics: dict[str, float] = {}
        for subset, pool in (("all", episodes), ("effective", effective)):
            metrics |= pool.metrics.to_wandb(prefix=f"eval/{batch.env_name}", subset=subset)
        total_attempts = len(episodes) + len(batch.failures)
        metrics |= dispatch_failure_metrics(
            batch.failures,
            prefix=f"eval/{batch.env_name}/all",
            total_attempts=total_attempts,
        )
        metrics[f"eval/{batch.env_name}/policy_version"] = float(policy_version)
        metrics["step"] = float(batch.step)
        await monitors.log(metrics, step=batch.step)

        # Success line — quality metrics over the effective set, error rate over the full returned
        # cohort. ``Stat.mean()`` is 0.0 for an empty set.
        eff, full = effective.metrics, episodes.metrics
        triggered_at = self.eval_triggered_at.pop((batch.env_name, batch.step), None)
        elapsed = (time.perf_counter() - triggered_at) if triggered_at is not None else 0.0
        get_logger().success(
            f"Evaluated {batch.env_name} | "
            f"Policy v{policy_version} | {format_time(elapsed):>7} | Reward {eff.reward.mean():.4f} | "
            f"Turns {eff.num_turns.mean():.1f} | Branches {eff.num_branches.mean():.1f} | "
            f"Error {full.has_error.mean():.1%} | Truncation {eff.is_truncated.mean():.1%} | "
            f"Cut-off {eff.ended_on_cutoff.mean():.1%}"
        )

    async def maybe_save_ckpt(self, step: int) -> float:
        """Checkpoint the step just shipped if it's an interval boundary. Returns
        elapsed time (0.0 when no save happened)."""
        ckpt = self.config.ckpt
        if ckpt is None:
            return 0.0
        # Snapshot the final shipment here too, even with no periodic
        # interval. Resume waits for the matching trainer checkpoint.
        is_final = step == self.config.max_steps
        if not is_final and (not ckpt.interval or step % ckpt.interval):
            return 0.0
        get_logger().info(f"Saving {'final ' if is_final else ''}checkpoint at step {step}")
        t = time.perf_counter()
        # Synchronous on purpose: the payload is tiny, and snapshotting on the
        # event loop keeps the dispatcher from mutating TrainSource mid-save
        self.ckpt_manager.save(self.progress, self.train_source, step)
        return time.perf_counter() - t

    def record_episode_cost(self, env_name: str, kind: str, tokens: int, duration: float) -> None:
        self.concurrency.record_episode(env_name, kind, tokens, duration)
        if kind == "train" and self.train_source.scheduler is not None:
            self.train_source.scheduler.observe_duration(env_name, duration)

    def allowed_train_sources(self) -> set[str]:
        pressure = self.train_sink.pending_batch_by_env()
        if self.train_source.scheduler is not None:
            outstanding = {}
            for name, size in self.dispatcher.train_reservations.values():
                outstanding[name] = outstanding.get(name, 0) + size
            scheduler = self.train_source.scheduler
            chosen = scheduler.choose_sources(
                pressure,
                outstanding,
                self.dispatcher.max_inflight,
                buffered_tokens=self.train_sink.buffered_token_count(),
                token_limit=scheduler.window * self.config.seq_len,
                available={
                    name
                    for name, curriculum in self.train_source.curricula.items()
                    if curriculum.sampler.has_available_tasks
                },
            )
            self._log_admission(scheduler, chosen)
            return chosen
        from prime_rl.orchestrator.scheduling import eligible_sources

        sources = [
            (env.name, env.config.env.taskset.id, float(env.config.ratio), env.config.group_size)
            for env in self.train_envs
        ]
        for name, size in self.dispatcher.train_reservations.values():
            pressure[name] = pressure.get(name, 0) + size
        target = self.config.batch_size * self.config.concurrency.lookahead_batches
        return eligible_sources(sources, pressure, target)

    def _log_admission(self, scheduler, chosen: set[str]) -> None:
        """Summarize train admission once a minute: which sources the scheduler picks,
        why it blocks, and its category weights, so a source that never gets work shows why."""
        stats = getattr(self, "_admission_stats", None)
        if stats is None:
            stats = self._admission_stats = {"picks": Counter(), "blocks": Counter(), "since": time.monotonic()}
        if chosen:
            stats["picks"].update(chosen)
        else:
            stats["blocks"][scheduler.last_block] += 1
        if time.monotonic() - stats["since"] < 60:
            return
        weights = {k: round(v, 3) for k, v in scheduler.last_scheduling_weights.items()}
        budgets = {k: round(v, 1) for k, v in scheduler.last_group_budgets.items()}
        get_logger().info(
            f"Train admission (60s): picks={dict(stats['picks'])} blocks={dict(stats['blocks'])} "
            f"next_task_none={dict(self.train_source.none_by_allowed)} weights={weights} budgets={budgets}"
        )
        self._admission_stats = None
        self.train_source.none_by_allowed.clear()

    def update_dispatch_gate(self) -> None:
        """Pause/resume the dispatcher based on how far the in-flight batch runs
        ahead of ``policy.version``. ``progress.step`` is always the batch being
        collected — advanced right after shipping — so both call sites (ship time
        here, policy update in ``on_new_version``) share one lead formula. Steps
        are 1-indexed while policy versions stay 0-indexed, so the shipped-batch
        count is ``progress.step - 1``."""
        lead = (self.progress.step - 1) - self.policy.version
        gate = self.dispatcher.dispatch_allowed
        was_set = gate.is_set()
        # Trainer prefetch and rollout admission are different budgets. Keep
        # collecting while a prefetched batch waits; inventory and freshness
        # guards bound this work independently.
        dispatch_lag = self.config.max_off_policy_steps if self.config.concurrency.throughput_balancing else TARGET_LAG
        if lead > dispatch_lag:
            if was_set:
                get_logger().info(
                    f"Pausing dispatcher until inference applies policy v{self.progress.step - 1 - dispatch_lag} "
                    f"(currently v{self.policy.version})"
                )
                self.gate_closed_at = time.perf_counter()
            gate.clear()
        else:
            if not was_set:
                get_logger().info(f"Resuming dispatcher (policy v{self.policy.version})")
                if self.gate_closed_at is not None:
                    self.wait_for_policy_time += time.perf_counter() - self.gate_closed_at
                    self.gate_closed_at = None
            gate.set()

    async def on_policy_update(self, _step: int) -> None:
        """Refresh policy-dependent state after inference applies new weights."""
        self.update_dispatch_gate()
        self.version_advanced.set()

    async def stop(self) -> None:
        """Bounded best-effort teardown of all components. Has a global
        timeout so a wedged peer can't keep the process alive forever —
        training artifacts are already persisted before this is reached."""

        async def teardown() -> None:
            get_logger().debug("Closing micro batch sender")
            self.sender.close()
            if self.dispatcher is not None:
                get_logger().debug("Stopping dispatcher")
                await self.dispatcher.stop()
            if self.watcher is not None:
                get_logger().debug("Stopping weight watcher")
                await self.watcher.stop()
            if self.periodic_logger is not None:
                await self.periodic_logger.stop()
            if self.lag_task is not None:
                await safe_cancel(self.lag_task)
                self.lag_task = None
            if self.stall_watchdog is not None:
                await safe_cancel(self.stall_watchdog)
                self.stall_watchdog = None
            for task in self.component_tasks:
                await safe_cancel(task)
            self.component_tasks.clear()
            if self.image_prefetcher is not None:
                await self.image_prefetcher.aclose()
            if self.packer is not None:
                self.packer.close()
            if self.inference_metrics is not None:
                get_logger().debug("Stopping inference metrics collector")
                await self.inference_metrics.stop()
            if self.clients is not None:
                await self.clients.aclose()
            if self.admin_plane is not None:
                await self.admin_plane.aclose()
            if self.train_envs is not None:
                get_logger().debug("Stopping generation source and algorithm clients")
                for env in self.train_envs:
                    for clients in (env.generation_source.connected, env.algorithm.connected):
                        if clients is not None:
                            await clients.aclose()

        get_logger().info("Stopping orchestrator components")
        t0 = time.perf_counter()
        task = asyncio.create_task(teardown())
        _, pending = await asyncio.wait({task}, timeout=SHUTDOWN_TIMEOUT_S)
        if pending:
            get_logger().warning(
                f"Orchestrator shutdown did not complete within {SHUTDOWN_TIMEOUT_S}s; "
                "forcing process exit. Training artifacts are already persisted."
            )
            os._exit(0)
        await task
        get_logger().debug(f"Stopped orchestrator components in {format_time(time.perf_counter() - t0)}")


@clean_exit
async def run_orchestrator(config: OrchestratorConfig) -> None:
    """Top-level entrypoint. Wrapped in ``@clean_exit`` so wandb is flushed
    on exit (success or crash); keeps that out of the class.
    """
    await Orchestrator(config).start()


def main() -> None:
    from prime_rl.utils.config import cli
    from prime_rl.utils.process import set_proc_title

    set_proc_title("Orchestrator")
    import uvloop

    uvloop.install()
    asyncio.run(run_orchestrator(cli(OrchestratorConfig)))


if __name__ == "__main__":
    main()
