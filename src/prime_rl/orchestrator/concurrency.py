"""ConcurrencyController: adaptive cap on in-flight units of inference work.

A unit is whatever the dispatcher admits against one permit — the controller
treats it as a black box. There is no cost model: the controller measures KV
pressure off the engines and reacts at the pipeline's own pace (AIMD):

- **Grow** the cap multiplicatively per pipeline turnover (each completion
  advances the turnover by ``1/inflight``) while the engines are clear, KV
  usage is below ``ConcurrencyConfig.kv_usage_grow``, and the cap binds admission.
- **Trim** above ``KV_USAGE_SOFT_CAP``: lower the cap to what the engines
  hold at ``KV_USAGE_TARGET`` and let completions drain the pool. KV trims
  never cancel work: a unit's KV grows long after admission, so high usage
  lags the admissions that caused it and cancelling only wastes them. Each
  trim also records a ceiling just below the pool size that overflowed;
  growth stops there and the ceiling rises slowly while the engines stay clear.
- **Cut** on overload: preemptions (single-shot loads) or a persistent
  capacity queue (agentic loads never preempt — admission control parks
  excess load in the waiting queue). Cut the cap, then freeze cuts until the
  pool drains below it. Cuts never cancel work either: overload is often a
  burst (every episode resuming at once after an orchestrator stall), and
  cancelling hundreds of half-finished agentic episodes on one hot engine's
  preemptions wasted far more than the preemptions did.

The cap starts at ``initial_inflight`` (else the pessimistic bound
``KV capacity / max_model_len``) and is clamped to
``[min_inflight, max_inflight]`` throughout.

The controller is a pure state machine — it owns no tasks or clients. The
metrics collector pushes ``observe(samples)`` every poll; the dispatcher
reports ``record_episode(...)`` per completed unit and consumes the cap via
the hooks bound in :meth:`bind`.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from prime_rl.configs.orchestrator import ConcurrencyConfig
from prime_rl.utils.logger import get_logger
from prime_rl.utils.utils import format_num

TURNOVER_GROWTH = 1.1
"""Cap growth per pipeline turnover while the engines are clear and the cap binds."""

MAX_TURNOVER_GROWTH = 2.0
"""Upper bound for opt-in acceleration when running requests are well below target."""

HEADROOM_POLLS = 3
"""Consecutive healthy fleet polls required for faster growth."""

SANDBOX_RECOVERY_WITH_HEADROOM = 1.5
"""Recover a sandbox ceiling independently of the faster engine ramp, only after cooldown."""

BINDING_FRACTION = 0.9
"""The cap counts as binding when inflight reaches this fraction of it."""

KV_USAGE_SOFT_CAP = 0.8
"""Above this mean usage across decode engines, soft-trim: lower the cap and
let completions drain the pool naturally — no work is cancelled. The mean, not
the fullest engine: one engine holding a few long contexts says nothing about
the fleet's headroom, and the router steers new requests away from it."""

KV_USAGE_HARD_CAP = 0.9
"""Above this mean usage a trim is logged as hard. It still only drains: KV use lags
admissions by a unit's lifetime, so cancelling in-flight work here wastes it;
real thrash shows up as preemptions, which still cut."""

KV_CEILING_FRACTION = 0.9
"""A KV trim caps further growth at this fraction of the pool that overflowed."""

KV_CEILING_RECOVERY = 1.02
"""The ceiling rises by this factor per pipeline turnover while the engines stay clear."""

KV_USAGE_TARGET = 0.7
"""A trim resizes to inflight * target / usage — below the trigger, so pool growth has headroom before the next trim."""

KV_TRIM_COOLDOWN_POLLS = 6
"""Polls between kv-headroom trims, letting each trim propagate before the next is sized."""

QUEUE_RATIO = 0.5
"""HARD once capacity-queued requests exceed this fraction of running requests for the persistence window."""

QUEUE_PERSISTENCE_POLLS = 6
"""Consecutive polls of queue overload before the HARD cut; filters natural turn-completion bursts."""

QUEUE_CUT_FRACTION = 0.9
"""A queue cut targets this fraction of the in-flight pool. Pool units, not
engine requests: agentic episodes idle between turns, so engine ``running``
undercounts the pool by the duty cycle and cutting to it over-cuts."""

PREEMPTION_CUT_FRACTION = 0.8
"""A preemption cut targets this fraction of the in-flight pool."""

PREFILL_QUEUE_MIN = 64
"""A prefill engine with at least this many queued requests blocks growth, and counts toward
a prefill-thrash cut when its prefix cache is also missing."""

PREFILL_HIT_FLOOR = 0.5
"""Prefix-cache hit rate (per poll) below which a queued prefill engine is thrashing: its
sessions' prefixes are evicted before their next turn, so every turn re-prefills its whole
context and the queue feeds itself (job 534149: one P at ~900 queued and 17% hits for an hour,
while the healthy P ran 85-93% even when queued at startup)."""

PREFILL_THRASH_POLLS = 12
"""Consecutive polls of prefill thrash before the HARD cut."""

GROWTH_GATE_TTL_S = 15.0
"""The growth gate expires this long after the poll that set it — if the
metrics path stalls (an API server too loaded to answer is exactly the state
runaway growth creates), growth freezes instead of compounding blind."""

SANDBOX_PRESSURE_WINDOW = 100
"""Rolling window of train rollout outcomes used to detect sandbox/infra saturation."""

SANDBOX_PRESSURE_MIN_SAMPLES = 40
"""Minimum outcomes before sandbox-pressure freeze/cut triggers."""

SANDBOX_FREEZE_RATE = 0.10
"""Freeze concurrency growth once rolling infra error rate reaches this fraction."""

SANDBOX_CUT_RATE = 0.20
"""Trim concurrency once rolling infra error rate reaches this fraction."""

SANDBOX_CUT_FRACTION = 0.90
"""A sandbox-pressure cut targets this fraction of the active/capped pool."""

SANDBOX_CEILING_FRACTION = 0.90
"""A sandbox-pressure cut caps further growth at this fraction of the saturated pool."""

SANDBOX_CEILING_RECOVERY = 1.02
"""The sandbox ceiling rises by this factor per pipeline turnover while errors stay below freeze."""

SANDBOX_CUT_COOLDOWN_S = 120.0
"""Minimum seconds between consecutive sandbox-pressure trims so the window reflects the lower cap."""


Signal = Literal["clear", "soft", "hard"]
"""Engine pressure, in increasing severity."""

SEVERITY: dict[Signal, int] = {"clear": 0, "soft": 1, "hard": 2}


@dataclass(frozen=True)
class EngineLoadSample:
    """Per-engine load facts for one ``/metrics`` poll. Raw values only —
    thresholds and verdicts live in the controller."""

    engine_id: str
    role: str | None
    kv_capacity_tokens: int | None
    max_model_len: int | None
    kv_usage: float
    running: int
    waiting: int
    # Requests queued specifically for KV capacity (None if the engine does
    # not report the by-reason breakdown; fall back to ``waiting``)
    waiting_capacity: int | None
    preemptions_delta: int
    # Prefix-cache token queries/hits since the previous poll (0 without a baseline)
    prefix_cache_queries_delta: float = 0.0
    prefix_cache_hits_delta: float = 0.0
    fleet_complete: bool = True


class ConcurrencyController:
    def __init__(self, config: ConcurrencyConfig, *, fallback_cost: int) -> None:
        self.config = config
        self.floor = config.min_inflight
        self.fallback_cost = fallback_cost
        """Pessimistic per-unit cost for the starting cap when the engine reports no max context."""

        self.cap = float(config.initial_inflight or self.floor)
        self.max_inflight = self.clamp(self.cap)
        self.bootstrapped = config.initial_inflight is not None
        self.engine_max_len: int | None = None
        self.capacity_by_engine: dict[str, int] = {}

        self.turnover = 0.0
        self.signal: Signal = "clear"
        # Growth gate from the last poll, consumed by per-completion growth
        self.can_grow = False
        self.can_grow_until = 0.0
        self.headroom_polls = 0
        self.turnover_growth = TURNOVER_GROWTH
        self.running_per_engine = 0.0
        self.prev_waiting: dict[str, int] = {}
        self.preemption_cooldown = 0
        self.queue_overload_polls = 0
        self.prefill_thrash_polls = 0
        self.trim_cooldown = 0
        # After a cut, ignore further cuts until inflight has drained below
        # the new cap — the overload during drain is stale
        self.draining = False
        self.isolated_drain = False
        # Pool size just below where KV last overflowed; growth stops here
        self.kv_ceiling: float | None = None
        # Rolling infra/sandbox error window for backend capacity backpressure
        self._infra_window: deque[bool] = deque(maxlen=SANDBOX_PRESSURE_WINDOW)
        self._infra_error_count = 0
        self.sandbox_pressure = False
        self.sandbox_ceiling: float | None = None
        self._sandbox_cut_until = 0.0

        self.set_limit: Callable[[int], None] | None = None
        self.get_inflight: Callable[[], int] | None = None

    def bind(self, *, set_limit: Callable[[int], None], get_inflight: Callable[[], int]) -> None:
        """Attach the outbound hooks. The dispatcher is constructed with this
        controller's initial cap, so no ``set_limit`` fires here."""
        self.set_limit = set_limit
        self.get_inflight = get_inflight

    # ── inbound hooks ────────────────────────────────────────────────────────

    def record_episode(self, env_name: str, kind: str, tokens: int, duration: float) -> None:
        """One completed unit (from the dispatcher). Advances the turnover
        clock and, while the last poll was green, grows the cap — so growth
        is paced by the pipeline itself at any concurrency scale."""
        # The dispatcher releases the permit before this hook fires, so the
        # completing episode is already off the count — add it back, or the
        # binding check is unsatisfiable for caps below 10 (0.9 * cap > cap - 1)
        inflight = (self.get_inflight() if self.get_inflight is not None else 0) + 1
        fraction = 1 / inflight
        self.turnover += fraction
        if tokens <= 0:
            # Error markers consumed no engine capacity: a slow-failing error
            # storm keeps the pool binding while idle engines read CLEAR, and
            # growing on it floods the engines once the environment recovers
            return
        if (
            self.can_grow
            and not self.draining
            and not self.sandbox_pressure
            and time.monotonic() < self.can_grow_until
            and inflight >= BINDING_FRACTION * self.max_inflight
        ):
            growth = self.turnover_growth if kind == "train" else TURNOVER_GROWTH
            if self.kv_ceiling is not None:
                self.kv_ceiling *= KV_CEILING_RECOVERY**fraction
            if self.sandbox_ceiling is not None:
                recovery = SANDBOX_CEILING_RECOVERY
                if growth > TURNOVER_GROWTH:
                    recovery = min(growth, SANDBOX_RECOVERY_WITH_HEADROOM)
                self.sandbox_ceiling *= recovery**fraction
            grown = self.cap * growth**fraction
            if self.kv_ceiling is not None:
                grown = min(grown, max(self.cap, self.kv_ceiling))
            if self.sandbox_ceiling is not None:
                grown = min(grown, max(self.cap, self.sandbox_ceiling))
            self.cap = self.clamp(grown)
            self.apply_limit(int(self.cap), reason=None)

    def record_infra_outcome(self, error_type: str | None) -> None:
        """Feed each train attempt's infra-error classification (None = ok/non-infra).

        Freezes growth above ``SANDBOX_FREEZE_RATE`` and trims ``max_inflight``
        with a slowly-recovering ``sandbox_ceiling`` above ``SANDBOX_CUT_RATE``,
        preventing the controller from pushing past a saturated sandbox pool
        while vLLM KV usage still reads clear.
        """
        is_err = error_type is not None
        if len(self._infra_window) == SANDBOX_PRESSURE_WINDOW and self._infra_window[0]:
            self._infra_error_count -= 1
        self._infra_window.append(is_err)
        if is_err:
            self._infra_error_count += 1
        n = len(self._infra_window)
        if n < SANDBOX_PRESSURE_MIN_SAMPLES:
            return
        rate = self._infra_error_count / n
        if rate >= SANDBOX_FREEZE_RATE / 2:
            self.headroom_polls = 0
            self.turnover_growth = TURNOVER_GROWTH
        self.sandbox_pressure = rate >= SANDBOX_FREEZE_RATE
        if rate < SANDBOX_CUT_RATE or self.draining:
            return
        now = time.monotonic()
        if now < self._sandbox_cut_until:
            return
        inflight = self.get_inflight() if self.get_inflight is not None else self.max_inflight
        base = min(inflight, self.max_inflight) if inflight > 0 else self.max_inflight
        if base <= self.floor:
            return
        self.sandbox_ceiling = max(float(self.floor), SANDBOX_CEILING_FRACTION * base)
        target = int(self.clamp(base * SANDBOX_CUT_FRACTION))
        self.resize_down(
            target,
            reason=(
                f"sandbox pressure ({self._infra_error_count}/{n} = {rate:.1%}, "
                f"ceiling {int(self.sandbox_ceiling)})"
            ),
        )
        self.draining = True
        self.isolated_drain = False
        self._sandbox_cut_until = now + SANDBOX_CUT_COOLDOWN_S

    def observe(self, samples: list[EngineLoadSample]) -> None:
        """Per-poll engine load push from the metrics collector: classify the
        signal, gate growth, and apply trims and cuts."""
        complete = bool(samples) and all(sample.fleet_complete for sample in samples)
        self.can_grow = False
        self.turnover_growth = TURNOVER_GROWTH
        if not complete or time.monotonic() >= self.can_grow_until:
            self.headroom_polls = 0
        if not samples:
            return
        for sample in samples:
            if sample.kv_capacity_tokens and sample.role != "prefill":
                self.capacity_by_engine[sample.engine_id] = sample.kv_capacity_tokens
            if sample.max_model_len:
                self.engine_max_len = max(self.engine_max_len or 0, sample.max_model_len)
        # Prefill engines hold no decode KV, so a prefill queue alone is normal flow, not KV
        # pressure. A queue on a prefill engine whose prefix cache misses is not: the router
        # keeps each session on its prefill engine, so admitting more sessions only deepens it.
        prefill = [sample for sample in samples if sample.role == "prefill"]
        prefill_queued = any(sample.waiting >= PREFILL_QUEUE_MIN for sample in prefill)
        prefill_thrash = any(
            sample.waiting >= PREFILL_QUEUE_MIN
            and sample.prefix_cache_queries_delta > 0
            and sample.prefix_cache_hits_delta < PREFILL_HIT_FLOOR * sample.prefix_cache_queries_delta
            for sample in prefill
        )
        self.prefill_thrash_polls = self.prefill_thrash_polls + 1 if prefill_thrash else 0
        prefill_overload = self.prefill_thrash_polls >= PREFILL_THRASH_POLLS
        # The remaining overload signals read decode engines only
        samples = [sample for sample in samples if sample.role != "prefill"]
        if not samples:
            self.headroom_polls = 0
            return

        worst: Signal = "clear"
        max_usage = 0.0
        total_usage = 0.0
        total_running = 0
        total_queued = 0
        preemptions = 0
        for sample in samples:
            if sample.preemptions_delta > 0:
                preemptions += sample.preemptions_delta
                worst = "hard"
            if sample.waiting > 0 and self.prev_waiting.get(sample.engine_id, 0) > 0:
                worst = max(worst, "soft", key=SEVERITY.__getitem__)
            max_usage = max(max_usage, sample.kv_usage)
            total_usage += sample.kv_usage
            total_running += sample.running
            total_queued += sample.waiting_capacity if sample.waiting_capacity is not None else sample.waiting
        self.prev_waiting = {sample.engine_id: sample.waiting for sample in samples}
        mean_usage = total_usage / len(samples)
        preempted = preemptions > 0
        # A long request on a single replica can evict a sequence while
        # the remaining engines have ample headroom. Retain the fleet-wide
        # backoff for bursts, repeated evictions, queues and high mean KV.
        isolated = (
            self.config.scale_isolated_preemptions
            and complete
            and len(samples) >= 8
            and preemptions == 1
            and not self.draining
            and not self.preemption_cooldown
            and mean_usage < self.config.kv_usage_grow
            and not total_queued
            and not prefill_queued
        )
        self.preemption_cooldown = QUEUE_PERSISTENCE_POLLS if preempted else max(0, self.preemption_cooldown - 1)

        if total_running > 0 and total_queued > QUEUE_RATIO * total_running:
            self.queue_overload_polls += 1
        else:
            self.queue_overload_polls = 0
        queue_overload = self.queue_overload_polls >= QUEUE_PERSISTENCE_POLLS
        if queue_overload or prefill_overload or max_usage > self.config.kv_usage_grow:
            worst = max(worst, "hard" if queue_overload or prefill_overload else "soft", key=SEVERITY.__getitem__)
        elif prefill_queued:
            worst = max(worst, "soft", key=SEVERITY.__getitem__)
        self.signal = worst

        inflight = self.get_inflight() if self.get_inflight is not None else 0
        # Release the drain only once the pool is under the cap and the
        # engines have settled: preemption deltas from the backlog the cut
        # left behind must not trigger follow-up cuts.
        if (
            self.draining
            and complete
            and inflight <= self.max_inflight
            and not preempted
            and not queue_overload
            and not prefill_overload
        ):
            self.draining = False
            self.isolated_drain = False
        self.trim_cooldown = max(0, self.trim_cooldown - 1)
        self.can_grow = complete and worst == "clear" and total_queued == 0 and not self.draining
        now = time.monotonic()
        self.can_grow_until = now + GROWTH_GATE_TTL_S
        self.running_per_engine = total_running / len(samples)
        # A low running count during startup, a policy pause or an environment
        # outage is not spare capacity. Require active work across all replicas
        # and a full healthy window. The normal growth gate still applies.
        target_running = self.config.target_running_per_engine
        if (
            target_running is not None
            and self.can_grow
            and not self.trim_cooldown
            and not self.preemption_cooldown
            and now >= self._sandbox_cut_until
            and len(self._infra_window) == SANDBOX_PRESSURE_WINDOW
            and self.sandbox_error_rate < SANDBOX_FREEZE_RATE / 2
            and inflight >= BINDING_FRACTION * self.max_inflight
            and total_running >= inflight / 2
            and self.running_per_engine * TURNOVER_GROWTH < target_running
            and mean_usage < 0.9 * self.config.kv_usage_grow
            and all(s.running > 0 and s.waiting == 0 for s in samples)
        ):
            self.headroom_polls += 1
            if self.headroom_polls >= HEADROOM_POLLS:
                ratio = target_running / self.running_per_engine
                # Aim to close the gap over half a turnover. A full
                # turnover can take most of an update on long tool tasks.
                self.turnover_growth = min(MAX_TURNOVER_GROWTH, ratio * ratio)
        else:
            self.headroom_polls = 0

        # First capacity observation without a user-set start: derive the
        # pessimistic starting cap, once
        if not self.bootstrapped and complete and self.capacity is not None:
            self.bootstrapped = True
            cost = float(self.engine_max_len or self.fallback_cost)
            self.cap = self.clamp(self.capacity / cost)
            get_logger().info(
                f"Derived initial max inflight {int(self.cap)} - {format_num(self.capacity, precision=1)} "
                f"KV cache tokens / {format_num(cost, precision=1)} tokens per episode"
            )
            self.apply_limit(int(self.cap), reason=None)

        # A discounted cut is provisional. Escalate it once if overload
        # persists without an intervening clean poll, then wait for drain.
        if self.draining and not (self.isolated_drain and (preempted or queue_overload or prefill_overload)):
            return

        if preempted or queue_overload or prefill_overload:
            if queue_overload or prefill_overload:
                self.queue_overload_polls = 0
                self.prefill_thrash_polls = 0
                target = int(self.clamp(inflight * QUEUE_CUT_FRACTION))
                reason = "queue overload" if queue_overload else "prefill cache thrash"
            elif isolated:
                fraction = (1 - PREEMPTION_CUT_FRACTION) / len(samples)
                target = int(self.clamp(self.max_inflight * (1 - fraction)))
                reason = "isolated preemption"
            else:
                target = int(self.clamp(inflight * PREEMPTION_CUT_FRACTION))
                reason = "preemptions"
            reason += f", evictions={preemptions}, decode_engines={len(samples)}, mean_kv={mean_usage:.2f}"
            self.resize_down(target, reason=reason)
            self.draining = True
            self.isolated_drain = isolated
            return

        if mean_usage > KV_USAGE_SOFT_CAP and inflight > 0 and self.trim_cooldown == 0:
            hard = mean_usage > KV_USAGE_HARD_CAP
            target = int(self.clamp(inflight * KV_USAGE_TARGET / mean_usage))
            self.kv_ceiling = KV_CEILING_FRACTION * inflight
            self.resize_down(
                target,
                reason=f"kv headroom (mean usage {mean_usage:.2f}, {'hard' if hard else 'soft'} trim, ceiling {int(self.kv_ceiling)})",
            )
            self.trim_cooldown = KV_TRIM_COOLDOWN_POLLS

    # ── internals ────────────────────────────────────────────────────────────

    def resize_down(self, target: int, *, reason: str) -> None:
        """Lower the cap (never raise); admission stays blocked until the pool
        drains below it on its own."""
        target = min(target, self.max_inflight)
        self.cap = float(target)
        self.apply_limit(target, reason=reason)

    def apply_limit(self, n_max: int, *, reason: str | None) -> None:
        if n_max == self.max_inflight:
            return
        if reason is not None:
            verb = "Increased" if n_max > self.max_inflight else "Decreased"
            get_logger().info(
                f"{verb} concurrency {self.max_inflight} -> {n_max} ({reason}) - "
                f"turnover={self.turnover:.1f} signal={self.signal}"
            )
        self.max_inflight = n_max
        if self.set_limit is not None:
            self.set_limit(n_max)

    def clamp(self, n_max: float) -> float:
        ceiling = self.config.max_inflight or math.inf
        return min(max(n_max, float(self.floor)), float(ceiling))

    @property
    def capacity(self) -> int | None:
        """Total KV tokens across decode engines; None until the first poll."""
        return sum(self.capacity_by_engine.values()) or None

    # ── observability ────────────────────────────────────────────────────────

    @property
    def sandbox_error_rate(self) -> float:
        return (self._infra_error_count / len(self._infra_window)) if self._infra_window else 0.0

    def gauges(self) -> dict[str, float]:
        return {
            "concurrency/max_inflight": float(self.max_inflight),
            "concurrency/turnover": self.turnover,
            "concurrency/running_per_engine": self.running_per_engine,
            "concurrency/turnover_growth": self.turnover_growth,
            "concurrency/capacity": float(self.capacity or 0),
            "concurrency/signal": float(SEVERITY[self.signal]),
            "concurrency/kv_ceiling": float(self.kv_ceiling or 0),
            "concurrency/sandbox_ceiling": float(self.sandbox_ceiling or 0),
            "concurrency/sandbox_error_rate": self.sandbox_error_rate,
        }
