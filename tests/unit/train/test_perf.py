import math

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from prime_rl.trainer.batch import build_bin_cost
from prime_rl.trainer.models.nemotron_h import NemotronHConfig
from prime_rl.trainer.perf import PerfCounter
from prime_rl.trainer.utils import Tensors, _merge_token_summaries, _token_summary


def test_token_stats_match_pooled_samples_with_uneven_ranks(monkeypatch):
    a = torch.tensor([1000000.5, 1000001.5, 1000002], dtype=torch.float32)
    b = torch.tensor([999999.0])
    combined = torch.cat((a, b)).double()
    empty = _token_summary([])
    assert all(math.isnan(x) for x in _merge_token_summaries([empty]).values())
    assert math.isnan(_merge_token_summaries([_token_summary([b])])["std"])

    def exchange(gathered, local):
        assert not local[0]
        gathered[:] = [local, ([], {"entropy/all": _token_summary([b]), "mismatch_kl/remote": _token_summary([a])})]

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", exchange)
    stats = Tensors()
    stats["entropy/all"].extend([a[:1], a[1:]])
    stats["entropy/empty"].append(torch.empty(0))
    result = stats.compute_stats(summarize_rl_tokens=True)
    assert not stats
    for stat in ("mean", "max", "std"):
        assert result[f"entropy/all/{stat}"] == pytest.approx(getattr(combined, stat)().item(), abs=1e-8)
        assert result[f"mismatch_kl/remote/{stat}"] == pytest.approx(getattr(a.double(), stat)().item(), abs=1e-8)
        assert math.isnan(result[f"entropy/empty/{stat}"])
    assert "entropy/all/median" not in result


def test_nemotron_h_uses_hybrid_blocks_and_actual_packed_lengths():
    model = torch.nn.Module()
    model.config = NemotronHConfig(
        hybrid_override_pattern="ME*",
        vocab_size=128,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=8,
        n_groups=2,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_latent_size=16,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=96,
    )
    counter = PerfCounter(model, seq_len=32)
    counter.gpu_peak_flops = counter._get_peak_flops("AMD Instinct MI250X")
    assert counter.gpu_peak_flops == 191.5e12
    active = (
        128 * 32  # LM head
        + 32 * (64 + 64 + 32 + 4 + 64)  # Mamba in/out
        + 32 * (32 + 16 + 16 + 32)  # QKVO
        + 32 * 8
        + 2 * 32 * 16
        + 2 * 2 * 16 * 64
        + 2 * 32 * 96  # router, latent, routed, shared
    )
    assert counter.get_active_mm_params(model.config) == active
    assert counter.num_flop_per_token == 6 * active + 12 * 32 * 32
    squares = 12**2 + 20**2
    assert build_bin_cost(model.config)([12, 20]) == 2 * active * 32 + 2 * 32 * squares
    assert counter.get_step_mfu(32, 1, sum_squared_seqlens=squares) == pytest.approx(
        100 * (6 * active * 32 + 12 * 32 * squares) / counter.gpu_peak_flops / counter._world.world_size
    )


@pytest.mark.parametrize(
    "model_name, active_params, flops_per_token",
    [("Qwen/Qwen3-0.6B", 595_984_384, 3_928_227_840), ("Jackmin108/debug-moe-0.5B", 256_442_368, 1_689_649_152)],
)
def test_perf_counter(model_name: str, active_params: int, flops_per_token: int):
    # This speeds up the model loading as its a fake device
    with torch.device("meta"):
        config = AutoConfig.from_pretrained(model_name)
        if getattr(config, "pad_token_id", None) is None:
            gen_config = GenerationConfig.from_model_config(config)
            # Use `is not None` instead of truthiness: token ID 0 is valid.
            config.pad_token_id = next(
                (
                    v
                    for v in [gen_config.pad_token_id, gen_config.eos_token_id, getattr(config, "eos_token_id", None)]
                    if v is not None
                ),
                None,
            )
        model = AutoModelForCausalLM.from_config(config)
    perf_counter = PerfCounter(model, seq_len=1024)

    assert perf_counter.get_active_mm_params(config) == active_params, (
        f"Expected {active_params:,} active parameters, got {perf_counter.get_active_mm_params(config):,} active parameters"
    )
    assert perf_counter.num_flop_per_token == flops_per_token, (
        f"Expected {flops_per_token:,} FLOPS per token, got {perf_counter.num_flop_per_token:,} FLOPS per token"
    )
