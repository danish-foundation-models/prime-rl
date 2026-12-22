
from dataclasses import replace

import httpx
import pytest

from prime_rl.configs.orchestrator import ConcurrencyConfig
from prime_rl.orchestrator.concurrency import (
    HEADROOM_POLLS,
    KV_CEILING_FRACTION,
    KV_CEILING_RECOVERY,
    PREFILL_THRASH_POLLS,
    TURNOVER_GROWTH,
    ConcurrencyController,
    EngineLoadSample,
)
from prime_rl.orchestrator.inference_metrics import InferenceMetricsCollector, parse_prometheus_text


def sample(kv_usage: float, *, preemptions: int = 0, engine: str = "e0") -> EngineLoadSample:
    return EngineLoadSample(
        engine_id=engine, role=None, kv_capacity_tokens=1_000_000, max_model_len=131072,
        kv_usage=kv_usage, running=10, waiting=0, waiting_capacity=0, preemptions_delta=preemptions,
    )


def controller(start: int = 800):
    inflight = {"n": start}
    c = ConcurrencyController(ConcurrencyConfig(initial_inflight=start, min_inflight=64, max_inflight=1024), fallback_cost=131072)
    c.bind(set_limit=lambda n: None, get_inflight=lambda: inflight["n"])
    return c, inflight


def grow(c, inflight, completions: int) -> None:
    """Completions while the engines are clear and the cap binds."""
    for _ in range(completions):
        c.observe([sample(0.3)])
        inflight["n"] = c.max_inflight - 1
        c.record_episode("env", "train", tokens=1000, duration=60.0)


def test_kv_trim_above_the_hard_cap_lowers_the_cap():
    c, inflight = controller(800)
    c.observe([sample(0.95)])
    assert c.max_inflight < 800


def test_growth_after_a_kv_trim_stops_below_the_pool_that_overflowed():
    c, inflight = controller(800)
    c.observe([sample(0.95)])
    ceiling = KV_CEILING_FRACTION * 800
    start = c.turnover
    for _ in range(30):
        grow(c, inflight, 100)
        assert c.max_inflight <= int(c.kv_ceiling) + 1
        assert c.kv_ceiling <= ceiling * KV_CEILING_RECOVERY ** (c.turnover - start) + 1e-6
    assert c.max_inflight >= int(ceiling * 0.95)  # it grows back up to the ceiling
    assert c.max_inflight < 800  # but stays below the pool that overflowed for several turnovers


def test_the_ceiling_rises_slowly_while_the_engines_stay_clear():
    c, inflight = controller(800)
    c.observe([sample(0.95)])
    first = c.kv_ceiling
    grow(c, inflight, 4000)
    assert first < c.kv_ceiling <= first * KV_CEILING_RECOVERY ** c.turnover


def test_growth_is_gentler_than_a_quarter_per_turnover():
    c, inflight = controller(200)
    grow(c, inflight, 200)  # about one turnover
    assert c.max_inflight <= 200 * 1.12


def healthy_fleet(c, running=32):
    c.config.target_running_per_engine = 64
    for _ in range(100):
        c.record_infra_outcome(None)
    return [replace(sample(0.35, engine=str(i)), running=running) for i in range(16)]


def test_target_accelerates_only_after_sustained_headroom_and_respects_limits():
    c, inflight = controller()
    fleet = healthy_fleet(c)
    for _ in range(HEADROOM_POLLS - 1):
        c.observe(fleet)
        assert c.turnover_growth == TURNOVER_GROWTH
    c.observe(fleet)
    assert c.turnover_growth == 2.0
    for _ in range(300):
        before = c.max_inflight
        inflight["n"] = c.max_inflight - 1
        c.observe(fleet)
        c.record_episode("env", "train", tokens=1000, duration=60.0)
        assert c.max_inflight <= before + 1
    assert 1000 < c.max_inflight < 1015
    for _ in range(500):
        inflight["n"] = c.max_inflight - 1
        c.observe(fleet)
        c.record_episode("env", "train", tokens=1000, duration=60.0)
    assert c.max_inflight == 1024
    with pytest.raises(ValueError, match="finite max_inflight"):
        ConcurrencyConfig(target_running_per_engine=64, max_inflight=None)


@pytest.mark.parametrize("running,expected", [(48, (64 / 48) ** 2), (63, TURNOVER_GROWTH), (70, TURNOVER_GROWTH)])
def test_target_growth_slows_near_the_measured_running_target(running, expected):
    c, _ = controller()
    fleet = healthy_fleet(c, running=running)
    for _ in range(HEADROOM_POLLS):
        c.observe(fleet)
    assert c.turnover_growth == pytest.approx(expected)


@pytest.mark.parametrize(
    "update",
    [
        {"fleet_complete": False},
        {"waiting": 1},
        {"waiting_capacity": 1},
        {"running": 0},
        {"kv_usage": 0.8},
        {"preemptions_delta": 1},
    ],
)
def test_one_unhealthy_replica_resets_faster_growth(update):
    c, _ = controller()
    fleet = healthy_fleet(c)
    for _ in range(HEADROOM_POLLS):
        c.observe(fleet)
    assert c.turnover_growth == 2.0
    c.observe([replace(fleet[0], **update), *fleet[1:]])
    assert c.turnover_growth == TURNOVER_GROWTH
    assert c.headroom_polls == 0


def test_target_growth_does_not_ramp_on_a_pause_stale_stats_or_a_burst_of_errors():
    c, active = controller()
    fleet = healthy_fleet(c)
    for running in (1, 60, 64):
        for _ in range(HEADROOM_POLLS):
            c.observe([replace(s, running=running) for s in fleet])
        assert c.turnover_growth == TURNOVER_GROWTH
    for _ in range(HEADROOM_POLLS):
        c.observe(fleet)
    assert c.turnover_growth == 2.0
    c.can_grow_until = 0
    c.record_episode("env", "train", 120, 10.0)
    assert c.cap == 800
    c.observe(fleet)
    assert c.turnover_growth == TURNOVER_GROWTH
    active["n"] = 700
    for _ in range(HEADROOM_POLLS):
        c.observe(fleet)
    assert c.turnover_growth == TURNOVER_GROWTH
    active["n"] = 800
    for _ in range(HEADROOM_POLLS):
        c.observe(fleet)
    assert c.turnover_growth == 2.0
    for _ in range(5):
        c.record_infra_outcome("SandboxError")
    assert c.turnover_growth == TURNOVER_GROWTH
    assert not c.sandbox_pressure


def test_acceleration_requires_full_train_health_window_and_preserves_sandbox_cooldown():
    c, active = controller()
    fleet = healthy_fleet(c)
    for _ in range(20):
        c.record_infra_outcome("SandboxError")
    assert c.max_inflight == 720
    active["n"] = 719
    for _ in range(100):
        c.record_infra_outcome(None)
    for _ in range(HEADROOM_POLLS):
        c.observe(fleet)
    assert c.turnover_growth == TURNOVER_GROWTH
    c._sandbox_cut_until = 0.0
    for _ in range(HEADROOM_POLLS):
        c.observe(fleet)
    c.record_episode("env", "train", 100, 1)
    assert c.cap == pytest.approx(720 * 1.5 ** (1 / 720))
    c.record_episode("env", "eval", 100, 1)
    assert c.cap == pytest.approx(720 * (1.5 * 1.02) ** (1 / 720))


def test_preemptions_cut_the_cap_once_per_drain():
    c, inflight = controller(800)
    c.observe([sample(0.5, preemptions=3)])
    assert c.max_inflight == 640
    # The burst that preempted keeps preempting while the pool drains on its own:
    # no cascade of further cuts until the pool is under the cap.
    for _ in range(5):
        c.observe([sample(1.0, preemptions=2)])
    assert c.max_inflight == 640
    inflight["n"] = 600
    c.observe([sample(0.5)])
    c.observe([sample(0.5, preemptions=1)])
    assert c.max_inflight == 480  # a later overload is cut at the same fraction, not harder


def test_one_full_engine_does_not_trim_the_fleet():
    c, inflight = controller(800)
    c.observe([sample(0.99, engine="hot")] + [sample(0.4, engine=f"e{i}") for i in range(23)])
    assert c.max_inflight == 800
    assert not c.can_grow  # but the fleet stops growing while any engine is above the growth threshold


def test_isolated_preemption_reduces_one_replica_then_backs_off_if_repeated():
    c, inflight = controller()
    c.config.scale_isolated_preemptions = True
    cold = [sample(0.42, engine=f"cold{i}") for i in range(15)]
    hot = sample(0.99, preemptions=1)
    c.observe([hot, *cold])
    assert c.max_inflight == 790
    assert c.draining and not c.can_grow
    inflight["n"] = 790
    c.observe([sample(0.55), *cold])
    c.observe([hot, *cold])
    assert c.max_inflight == 632


def test_isolated_cut_is_per_replica_even_below_cap_and_escalates_once_during_drain():
    c, inflight = controller()
    c.config.scale_isolated_preemptions = True
    cold = [sample(0.42, engine=f"cold{i}") for i in range(15)]
    hot = sample(0.99, preemptions=1)
    inflight["n"] = 600
    c.observe([hot, *cold])
    assert c.max_inflight == 790
    c.observe([hot, *cold])
    assert c.max_inflight == 480
    c.observe([hot, *cold])
    assert c.max_inflight == 480


def test_no_isolated_discount_for_pressure_bursts_or_small_fleets():
    hot = sample(0.98, preemptions=1)
    cold = [sample(0.42, engine=f"cold{i}") for i in range(15)]
    for samples in (
        [hot, *cold[:2]],
        [replace(hot, fleet_complete=False), *cold],
        [hot, *[replace(s, kv_usage=0.76) for s in cold]],
        [hot, replace(cold[0], preemptions_delta=1), *cold[1:]],
        [replace(hot, waiting=40, waiting_capacity=40), *cold],
    ):
        c, _ = controller()
        c.config.scale_isolated_preemptions = True
        c.observe(samples)
        assert c.max_inflight == 640
    c, _ = controller()
    c.observe(cold)
    assert c.can_grow
    c.observe([replace(cold[0], fleet_complete=False)])
    assert not c.can_grow
    c.observe(cold)
    c.observe([])
    assert not c.can_grow
    c.observe([hot, *cold])
    assert c.max_inflight == 640


def test_load_only_metrics_keep_controller_inputs_across_engine_labels():
    text = """# TYPE vllm:cache_config_info gauge
vllm:cache_config_info{engine="0",block_size="2048",num_gpu_blocks="51"} 1
# TYPE vllm:num_requests_waiting_by_reason gauge
vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 2
vllm:num_requests_waiting_by_reason{engine="0",reason="deferred"} 6
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="1"} 37
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="1"} 4096
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0"} 1
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{engine="0"} 5000
# TYPE vllm:latency_seconds histogram
vllm:latency_seconds_bucket{engine="0",le="+Inf"} 21
vllm:latency_seconds_sum{engine="0"} 5
vllm:latency_seconds_count{engine="0"} 21
"""
    full = parse_prometheus_text(text)
    load = parse_prometheus_text(text, load_only=True)
    assert load["1"] == full["1"]
    assert load["0"].gauges["num_requests_waiting_reason_capacity"] == 2
    assert load["0"].cache_config == full["0"].cache_config
    assert load["0"].counters == {"num_preemptions_total": 1}
    assert full["0"].histograms and not load["0"].histograms


@pytest.mark.asyncio
@pytest.mark.parametrize("full", [False, True])
async def test_prompt_sources_are_token_weighted_and_skip_resets(full):
    rows = {}

    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"max_model_len": 131072}]})
        body = ["# TYPE vllm:prompt_tokens_by_source_total counter"]
        for engine, counts in rows.items():
            for name, count in zip(("local_compute", "local_cache_hit", "external_kv_transfer"), counts, strict=True):
                if count is not None:
                    body.append(f'vllm:prompt_tokens_by_source_total{{engine="{engine}",source="{name}"}} {count}')
        return httpx.Response(200, text="\n".join(body))

    async with httpx.AsyncClient(base_url="http://server", transport=httpx.MockTransport(serve)) as client:
        collector = InferenceMetricsCollector([client], log_metrics=full)
        rows.update(a=(100, 100, 100), b=(10, 10, 10))
        await collector.collect_and_log()
        assert collector.drain_prompt_metrics() == {}
        rows.update(a=(105, 180, 115), b=(10, 10, 910))
        await collector.collect_and_log()
        assert collector.drain_prompt_metrics() == {
            "concurrency/prompt_fraction/local_compute": 0.005,
            "concurrency/prompt_fraction/local_cache_hit": 0.08,
            "concurrency/prompt_fraction/external_kv_transfer": 0.915,
        }
        assert collector.drain_prompt_metrics() == {}
        rows.update(a=(90, 200, 190), b=(110, 10, 910))
        await collector.collect_and_log()
        rows.update(a=(190, None, 200), b=(110, 110, 910))
        await collector.collect_and_log()
        rows.update(a=(290, 300, 210))
        await collector.collect_and_log()
        assert collector.drain_prompt_metrics() == {
            "concurrency/prompt_fraction/local_compute": 0.5,
            "concurrency/prompt_fraction/local_cache_hit": 0.5,
            "concurrency/prompt_fraction/external_kv_transfer": 0,
        }


@pytest.mark.asyncio
async def test_partial_scrape_preserves_pressure_and_does_not_invent_deltas():
    polls = []
    bodies = {}

    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"max_model_len": 131072}]})
        body = bodies.get(request.url.host)
        return httpx.Response(200, text=body) if body else httpx.Response(503)

    gauges = """# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc 0.4
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 40
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting 0
"""
    counter = "# TYPE vllm:num_preemptions_total counter\nvllm:num_preemptions_total "
    async with (
        httpx.AsyncClient(base_url="http://first", transport=httpx.MockTransport(serve)) as first,
        httpx.AsyncClient(base_url="http://second", transport=httpx.MockTransport(serve)) as second,
    ):
        collector = InferenceMetricsCollector([first, second], on_load=polls.append, log_metrics=False)
        bodies.update(first=gauges + counter + "50", second=gauges)
        await collector.collect_and_log()
        assert all(s.fleet_complete and s.preemptions_delta == 0 for s in polls[-1])
        del bodies["second"]
        bodies["first"] = gauges + counter + "52"
        await collector.collect_and_log()
        (partial,) = polls[-1]
        assert not partial.fleet_complete and partial.preemptions_delta == 2
        bodies.update(first=gauges + counter + "53", second=gauges + counter + "truncated")
        await collector.collect_and_log()
        (partial,) = polls[-1]
        assert not partial.fleet_complete and partial.preemptions_delta == 1
        bodies.update(first=gauges + counter + "0", second=gauges + counter + "25")
        await collector.collect_and_log()
        assert all(s.fleet_complete and s.preemptions_delta == 0 for s in polls[-1])
        bodies.clear()
        await collector.collect_and_log()
        assert polls[-1] == []


def test_fleet_wide_kv_pressure_trims():
    c, inflight = controller(800)
    c.observe([sample(0.9, engine=f"e{i}") for i in range(24)])
    assert c.max_inflight < 800


def prefill(waiting: int, hit_rate: float, *, engine: str = "p0") -> EngineLoadSample:
    return EngineLoadSample(
        engine_id=engine, role="prefill", kv_capacity_tokens=1_000_000, max_model_len=131072,
        kv_usage=0.01, running=2, waiting=waiting, waiting_capacity=0, preemptions_delta=0,
        prefix_cache_queries_delta=100_000.0, prefix_cache_hits_delta=100_000.0 * hit_rate,
    )


def test_a_thrashing_prefill_engine_cuts_after_the_persistence_window():
    c, inflight = controller(800)
    for _ in range(PREFILL_THRASH_POLLS - 1):
        c.observe([sample(0.05), prefill(900, 0.17), prefill(0, 0.9, engine="p1")])
    assert c.max_inflight == 800
    c.observe([sample(0.05), prefill(900, 0.17), prefill(0, 0.9, engine="p1")])
    assert c.max_inflight == 720
    # Draining: the backlog it left behind does not cut again until the pool is under the cap
    for _ in range(3 * PREFILL_THRASH_POLLS):
        c.observe([sample(0.05), prefill(900, 0.17)])
    assert c.max_inflight == 720


def test_a_queued_prefill_engine_with_a_warm_cache_does_not_cut_but_blocks_growth():
    # Startup burst in job 534149: 100-300 queued at 80-90% prefix hits on the healthy engines
    c, inflight = controller(800)
    for _ in range(3 * PREFILL_THRASH_POLLS):
        c.observe([sample(0.05), prefill(300, 0.85)])
    assert c.max_inflight == 800
    assert c.signal == "soft" and not c.can_grow


def test_an_interrupted_thrash_does_not_cut():
    c, inflight = controller(800)
    for i in range(3 * PREFILL_THRASH_POLLS):
        hit = 0.9 if i % PREFILL_THRASH_POLLS == PREFILL_THRASH_POLLS - 2 else 0.2
        c.observe([sample(0.05), prefill(900, hit)])
    assert c.max_inflight == 800


def test_sandbox_pressure_freezes_growth_above_10pct_without_cutting():
    c, inflight = controller(800)
    # 5 errors + 35 ok = 12.5% (>= 10% freeze, < 20% cut)
    for _ in range(35):
        c.record_infra_outcome(None)
    for _ in range(5):
        c.record_infra_outcome("SandboxError")
    assert c.sandbox_pressure
    assert c.max_inflight == 800
    grow(c, inflight, 200)
    assert c.max_inflight == 800


def test_sandbox_pressure_cuts_above_20pct_sets_ceiling_and_recovers():
    c, inflight = controller(800)
    # 30 ok + 10 SandboxError = 25% (>= 20% cut)
    for _ in range(30):
        c.record_infra_outcome(None)
    for _ in range(10):
        c.record_infra_outcome("SandboxError")
    assert c.max_inflight == 720
    assert c.sandbox_ceiling == 720.0
    assert c.draining
    # Repeated errors during draining/cooldown do not double-cut
    for _ in range(20):
        c.record_infra_outcome("SandboxError")
    assert c.max_inflight == 720
    # Once inflight drains and errors clear, cap recovers slowly through sandbox_ceiling
    inflight["n"] = 700
    c.observe([sample(0.3)])
    assert not c.draining
    for _ in range(100):
        c.record_infra_outcome(None)
    assert not c.sandbox_pressure
    assert c.sandbox_error_rate == 0.0
    grow(c, inflight, 2000)
    assert c.max_inflight > 720
    assert c.gauges()["concurrency/sandbox_ceiling"] > 720.0
