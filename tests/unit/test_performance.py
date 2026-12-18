"""Unit tests for KempnerForge performance modules (MFU, memory, profiling)."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from kempnerforge.config.schema import ModelConfig, MoEConfig, ProfilingConfig
from kempnerforge.metrics.memory import (
    format_memory_stats,
    get_memory_stats,
    get_memory_utilization,
)
from kempnerforge.metrics.mfu import (
    compute_mfu,
    estimate_model_flops_per_token,
    get_gpu_peak_tflops,
    vision_flops_per_image,
)
from kempnerforge.model.moe import LatentMoEMLP, MoEMLP
from kempnerforge.model.transformer import Transformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SMALL_CONFIG = ModelConfig(dim=256, n_layers=4, n_heads=4, vocab_size=1000, max_seq_len=128)


class TestMFU:
    def test_flops_per_token_positive(self):
        flops = estimate_model_flops_per_token(SMALL_CONFIG)
        assert flops > 0

    def test_flops_scales_with_params(self):
        small = ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=1000)
        large = ModelConfig(dim=512, n_layers=8, n_heads=8, vocab_size=1000)
        assert estimate_model_flops_per_token(large) > estimate_model_flops_per_token(small)

    def test_compute_mfu_basic(self):
        mfu = compute_mfu(SMALL_CONFIG, tokens_per_sec=1e6, num_gpus=1, gpu_peak_tflops=312.0)
        assert 0.0 < mfu < 1.0

    def test_compute_mfu_zero_throughput(self):
        mfu = compute_mfu(SMALL_CONFIG, tokens_per_sec=0.0, num_gpus=1, gpu_peak_tflops=312.0)
        assert mfu == 0.0

    def test_compute_mfu_scales_with_gpus(self):
        mfu_1 = compute_mfu(SMALL_CONFIG, tokens_per_sec=1e6, num_gpus=1, gpu_peak_tflops=312.0)
        mfu_4 = compute_mfu(SMALL_CONFIG, tokens_per_sec=1e6, num_gpus=4, gpu_peak_tflops=312.0)
        assert mfu_4 < mfu_1

    def test_gpu_peak_tflops_detected(self):
        tflops = get_gpu_peak_tflops()
        assert tflops > 0

    def test_llama_7b_flops_reasonable(self):
        config = ModelConfig(
            dim=4096,
            n_layers=32,
            n_heads=32,
            vocab_size=32000,
            ffn_hidden_dim=11008,
            max_seq_len=2048,
        )
        flops = estimate_model_flops_per_token(config)
        assert 30e9 < flops < 60e9

    def test_moe_uses_active_params_not_total(self):
        """MoE MFU counts only top_k experts per token, not all experts."""
        base = dict(dim=256, n_layers=4, n_heads=4, vocab_size=1000, max_seq_len=128)
        dense = ModelConfig(**base)
        moe = ModelConfig(**base, moe=MoEConfig(num_experts=8, top_k=2))

        dense_flops = estimate_model_flops_per_token(dense)
        moe_flops = estimate_model_flops_per_token(moe)

        assert moe_flops > dense_flops, "MoE should have more flops than dense (extra experts)"
        assert moe_flops < 4 * dense_flops, "MoE flops too high — counting all experts, not active"

    def test_moe_shared_experts_add_flops(self):
        """Shared experts add to MoE active flops."""
        base = dict(dim=256, n_layers=4, n_heads=4, vocab_size=1000, max_seq_len=128)
        moe_no_shared = ModelConfig(**base, moe=MoEConfig(num_experts=8, top_k=2, shared_experts=0))
        moe_shared = ModelConfig(**base, moe=MoEConfig(num_experts=8, top_k=2, shared_experts=1))

        assert estimate_model_flops_per_token(moe_shared) > estimate_model_flops_per_token(
            moe_no_shared
        )

    def test_moe_frequency_affects_flops(self):
        """moe.frequency=2 → half the layers are MoE, less active flops than frequency=1."""
        base = dict(dim=256, n_layers=4, n_heads=4, vocab_size=1000, max_seq_len=128)
        all_moe = ModelConfig(**base, moe=MoEConfig(num_experts=8, top_k=2, frequency=1))
        half_moe = ModelConfig(**base, moe=MoEConfig(num_experts=8, top_k=2, frequency=2))

        assert estimate_model_flops_per_token(all_moe) > estimate_model_flops_per_token(half_moe)

    def test_moe_seq_len_override(self):
        """Explicit seq_len should override config.max_seq_len in flops calculation."""
        config = ModelConfig(
            dim=256,
            n_layers=4,
            n_heads=4,
            vocab_size=1000,
            max_seq_len=128,
            moe=MoEConfig(num_experts=4, top_k=2),
        )
        flops_short = estimate_model_flops_per_token(config, seq_len=64)
        flops_long = estimate_model_flops_per_token(config, seq_len=256)
        assert flops_long > flops_short

    def test_gpu_peak_tflops_cpu_only(self, monkeypatch):
        """Without CUDA, get_gpu_peak_tflops returns the 1.0 dummy."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert get_gpu_peak_tflops() == 1.0

    def test_gpu_peak_tflops_unknown_hopper(self, monkeypatch):
        """Unknown GPU with compute capability >= 9 falls back to 989 TFLOPS."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=0: "Fake-Unknown-GPU-9000")
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=0: (9, 0))
        assert get_gpu_peak_tflops() == 989.0

    def test_gpu_peak_tflops_unknown_ampere(self, monkeypatch):
        """Unknown GPU with compute capability 8.x falls back to 312 TFLOPS."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=0: "Fake-Unknown-GPU-9000")
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=0: (8, 0))
        assert get_gpu_peak_tflops() == 312.0

    def test_gpu_peak_tflops_unknown_older(self, monkeypatch):
        """Unknown GPU with compute capability < 8 falls back to 100 TFLOPS."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=0: "Fake-Unknown-GPU-9000")
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=0: (7, 5))
        assert get_gpu_peak_tflops() == 100.0

    def test_compute_mfu_zero_peak(self):
        """compute_mfu returns 0.0 when peak * num_gpus == 0 to avoid div-by-zero."""
        result = compute_mfu(SMALL_CONFIG, tokens_per_sec=1e6, num_gpus=1, gpu_peak_tflops=0.0)
        assert result == 0.0

    def test_compute_mfu_auto_detects_gpu_peak(self, monkeypatch):
        """compute_mfu(..., gpu_peak_tflops=None) auto-detects via get_gpu_peak_tflops."""
        monkeypatch.setattr("kempnerforge.metrics.mfu.get_gpu_peak_tflops", lambda device=0: 100.0)
        result = compute_mfu(SMALL_CONFIG, tokens_per_sec=1e6, num_gpus=1)
        assert math.isfinite(result)
        assert result > 0


def _built_flops_per_token(model: Transformer, seq_len: int) -> int:
    """PaLM ``6*P + 12*L*D*S`` with ``P`` read from the modules the model built."""
    config = model.config
    active = model.output_head.proj.weight.numel()
    for layer in model.layers.values():
        attn = layer.attention
        active += sum(
            m.weight.numel() for m in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
        )
        mlp = layer.mlp
        if isinstance(mlp, MoEMLP):
            active += mlp.router.top_k * sum(p.numel() for p in mlp.experts[0].parameters())
            if mlp.shared_expert is not None:
                active += sum(p.numel() for p in mlp.shared_expert.parameters())
            if isinstance(mlp, LatentMoEMLP):
                active += mlp.latent_down.weight.numel() + mlp.latent_up.weight.numel()
        else:
            active += sum(p.numel() for p in mlp.parameters())
    return 6 * active + 12 * config.n_layers * config.n_heads * config.head_dim * seq_len


class TestMFUMoEExperts:
    """The MoE term counts the experts a model builds: ``moe.top_k`` routed and every
    shared one at the expert FFN width, with dense layers at the dense width."""

    @pytest.mark.parametrize(
        "shared,multiplier,frequency",
        [(0, 0.5, 1), (1, 0.5, 1), (2, 1.0, 1), (3, 0.5, 2), (1, 1.5, 1)],
    )
    def test_flops_match_the_built_model(self, shared, multiplier, frequency):
        config = ModelConfig(
            dim=64,
            n_layers=4,
            n_heads=4,
            vocab_size=256,
            max_seq_len=64,
            moe=MoEConfig(
                num_experts=4,
                top_k=2,
                shared_experts=shared,
                expert_ffn_multiplier=multiplier,
                frequency=frequency,
            ),
        )
        model = Transformer(config)
        assert estimate_model_flops_per_token(config, seq_len=64) == _built_flops_per_token(
            model, 64
        )


class TestEstimatesCountTheBuiltMLP:
    """Both estimates count the MLP matrices the model builds: three for SwiGLU
    (``silu``) and two for the standard MLP (``gelu``, ``relu``), in dense layers
    and in routed and shared experts alike. The MoE model alternates dense and MoE
    layers, so its dense layers are counted too."""

    @staticmethod
    def _config(activation: str, moe: bool) -> ModelConfig:
        experts = (
            MoEConfig(num_experts=4, top_k=2, shared_experts=1, frequency=2) if moe else MoEConfig()
        )
        return ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            vocab_size=256,
            max_seq_len=64,
            activation=activation,
            moe=experts,
        )

    @pytest.mark.parametrize("moe", [False, True])
    @pytest.mark.parametrize("activation,matrices", [("silu", 3), ("gelu", 2), ("relu", 2)])
    def test_mlp_matrices_follow_the_activation(self, activation, matrices, moe):
        assert self._config(activation, moe).mlp_matrices == matrices

    @pytest.mark.parametrize("moe", [False, True])
    @pytest.mark.parametrize("activation", ["silu", "gelu", "relu"])
    def test_num_params_estimate_matches_the_built_model(self, activation, moe):
        config = self._config(activation, moe)
        model = Transformer(config)
        assert sum(p.numel() for p in model.parameters()) == config.num_params_estimate

    @pytest.mark.parametrize("moe", [False, True])
    @pytest.mark.parametrize("activation", ["silu", "gelu", "relu"])
    def test_flops_match_the_built_model(self, activation, moe):
        config = self._config(activation, moe)
        model = Transformer(config)
        assert estimate_model_flops_per_token(config, seq_len=64) == _built_flops_per_token(
            model, 64
        )


class TestLatentEstimates:
    """With ``moe.latent_dim`` both estimates count the routed experts at the latent width
    and the two ``dim x latent_dim`` projections of each MoE layer, as the model builds them."""

    @staticmethod
    def _config(latent_dim: int, activation: str = "silu", **settings) -> ModelConfig:
        experts = MoEConfig(
            num_experts=4, top_k=2, type="latent", latent_dim=latent_dim, **settings
        )
        return ModelConfig(
            dim=64,
            n_layers=4,
            n_heads=4,
            vocab_size=256,
            max_seq_len=64,
            activation=activation,
            moe=experts,
        )

    _CASES = pytest.mark.parametrize(
        "latent_dim,settings",
        [
            (16, {}),
            (64, {}),
            (32, {"shared_experts": 2, "frequency": 2}),
            (32, {"activation": "gelu", "expert_ffn_multiplier": 0.5}),
            (32, {"packed_experts": True}),
        ],
        ids=["narrow", "full_width", "shared_every_other_layer", "gelu_fine_grained", "packed"],
    )

    @_CASES
    def test_flops_match_the_built_model(self, latent_dim, settings):
        config = self._config(latent_dim, **settings)
        unpacked = replace(config, moe=replace(config.moe, packed_experts=False))
        model = Transformer(unpacked)
        assert estimate_model_flops_per_token(config, seq_len=64) == _built_flops_per_token(
            model, 64
        )

    @_CASES
    def test_num_params_estimate_matches_the_built_model(self, latent_dim, settings):
        config = self._config(latent_dim, **settings)
        model = Transformer(config)
        assert sum(p.numel() for p in model.parameters()) == config.num_params_estimate

    def test_the_paper_recipes_at_its_16b_ablation_shape(self):
        """At ``dim`` 2048 with 27 MoE layers of 64 experts, top-6, 2 shared and expert width
        1408, both recipes run 256 experts at ``latent_dim`` 512: four times the experts, each
        a quarter the size, so as many expert weights. The efficiency recipe keeps top-6 and
        runs a quarter of the routed FLOPs; the accuracy recipe takes top-24 and runs the
        same. Each adds the two projections, and a router four times as wide."""
        shape = dict(dim=2048, n_layers=27, n_heads=16, vocab_size=32000, ffn_hidden_dim=1408)
        standard = ModelConfig(**shape, moe=MoEConfig(num_experts=64, top_k=6, shared_experts=2))

        def latent(top_k: int) -> ModelConfig:
            moe = MoEConfig(
                num_experts=256, top_k=top_k, shared_experts=2, type="latent", latent_dim=512
            )
            return ModelConfig(**shape, moe=moe)

        routed = 6 * 3 * 2048 * 1408
        projections = 2 * 2048 * 512
        efficiency, accuracy = latent(6), latent(24)
        flops = estimate_model_flops_per_token
        assert flops(standard, 4096) - flops(efficiency, 4096) == 6 * 27 * (
            routed - routed // 4 - projections
        )
        assert flops(accuracy, 4096) - flops(standard, 4096) == 6 * 27 * projections
        router = 2048 * (256 - 64)
        added = 27 * (projections + router)
        assert efficiency.num_params_estimate - standard.num_params_estimate == added
        assert accuracy.num_params_estimate == efficiency.num_params_estimate


class TestMFUDecoupledHeadDim:
    """The attention term scales with the attention width ``n_heads * head_dim``,
    which equals ``dim`` only while the head width is inferred."""

    @staticmethod
    def _attention_term(override: int, s1: int, s2: int) -> int:
        """Isolate the per-token attention FLOPs by varying only seq_len: the
        parameter term is constant, so the difference is that term alone."""
        cfg = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim_override=override,
            vocab_size=256,
            max_seq_len=256,
        )
        return estimate_model_flops_per_token(cfg, seq_len=s2) - estimate_model_flops_per_token(
            cfg, seq_len=s1
        )

    def test_attention_term_follows_the_decoupled_width(self):
        assert self._attention_term(32, 32, 64) == 12 * 2 * (4 * 32) * (64 - 32)

    def test_attention_term_is_unchanged_when_inferred(self):
        assert self._attention_term(0, 32, 64) == 12 * 2 * 64 * (64 - 32)

    def test_a_wider_head_costs_proportionally_more(self):
        assert self._attention_term(32, 32, 64) == 2 * self._attention_term(16, 32, 64)

    def test_moe_attention_term_follows_the_decoupled_width(self):
        def flops(s: int) -> int:
            cfg = ModelConfig(
                dim=64,
                n_layers=2,
                n_heads=4,
                n_kv_heads=2,
                head_dim_override=32,
                vocab_size=256,
                max_seq_len=256,
                moe=MoEConfig(num_experts=4, top_k=2),
            )
            assert cfg.is_moe
            return estimate_model_flops_per_token(cfg, seq_len=s)

        assert flops(64) - flops(32) == 12 * 2 * (4 * 32) * (64 - 32)


class TestVisionFlops:
    """The FLOPs one image costs a VLM's vision encoder and adapter (#444)."""

    @staticmethod
    def _vlm(encoder_trains: bool, adapter_trains: bool = True, tower=None) -> torch.nn.Module:
        encoder = torch.nn.Linear(10, 10)
        encoder.num_tokens = 4
        if tower is not None:
            encoder.vision_tower = tower
        adapter = torch.nn.Linear(10, 20)
        encoder.requires_grad_(encoder_trains)
        adapter.requires_grad_(adapter_trains)
        model = torch.nn.Module()
        model.vision_encoder = encoder
        model.adapter = adapter
        return model

    def test_a_frozen_encoder_runs_forward_and_a_trainable_adapter_backward_too(self):
        assert vision_flops_per_image(self._vlm(False)) == 2 * 110 * 4 + 3 * 2 * 220 * 4

    def test_a_trainable_encoder_runs_its_backward(self):
        assert vision_flops_per_image(self._vlm(True, False)) == 3 * 2 * 110 * 4 + 2 * 220 * 4

    def test_attention_counts_when_the_tower_config_gives_its_shape(self):
        import types

        config = types.SimpleNamespace(num_hidden_layers=2, hidden_size=8)
        model = self._vlm(False, False, types.SimpleNamespace(config=config))
        assert vision_flops_per_image(model) == 2 * 110 * 4 + 4 * 2 * 4**2 * 8 + 2 * 220 * 4

    def test_the_adapter_counts_its_own_forward_flops(self):
        from kempnerforge.model.adapter import AvgPoolAdapter

        model = self._vlm(False)
        model.adapter = AvgPoolAdapter(in_dim=10, out_dim=20, pool_window=2)
        adapter_forward = model.adapter.forward_flops(4)
        assert vision_flops_per_image(model) == 2 * 110 * 4 + 3 * adapter_forward

    def test_an_average_pool_projects_its_pooled_tokens(self):
        from kempnerforge.model.adapter import AvgPoolAdapter

        adapter = AvgPoolAdapter(in_dim=16, out_dim=8, pool_window=2)
        params = sum(p.numel() for p in adapter.parameters())
        assert adapter.forward_flops(16) == 2 * params * 4

    @pytest.mark.parametrize("hidden_dim", [None, 24])
    def test_a_concat_pool_projects_its_wider_windows_once_per_output_token(self, hidden_dim):
        """The head's first layer takes ``window**2 * in_dim`` features and runs
        once per pooled token."""
        from kempnerforge.model.adapter import ConcatPoolAdapter

        adapter = ConcatPoolAdapter(in_dim=16, out_dim=8, pool_window=2, hidden_dim=hidden_dim)
        head = 4 * 16 * 8 + 8 if hidden_dim is None else (4 * 16 * 24 + 24) + (24 * 8 + 8)
        assert sum(p.numel() for p in adapter.parameters()) == head
        assert adapter.forward_flops(16) == 2 * head * 4
        assert adapter.forward_flops(25) == 2 * head * 9

    def test_an_attentional_pool_projects_keys_and_values_over_every_window_input(self):
        from kempnerforge.model.adapter import AttentionalPoolAdapter

        adapter = AttentionalPoolAdapter(in_dim=16, out_dim=8, pool_window=2, pool_heads=4)
        square = 16 * 16 + 16
        assert adapter.forward_flops(16) == 2 * (2 * square * 16 + (2 * square + 16 * 8 + 8) * 4)
        assert adapter.forward_flops(9) == 2 * (2 * square * 16 + (2 * square + 16 * 8 + 8) * 4)

    def test_a_compiled_model_reads_its_original_module(self):
        compiled = torch.nn.Module()
        compiled._orig_mod = self._vlm(False)
        assert vision_flops_per_image(compiled) == vision_flops_per_image(compiled._orig_mod)

    def test_a_model_without_a_vision_encoder_costs_nothing(self):
        assert vision_flops_per_image(torch.nn.Linear(2, 2)) == 0.0


class TestMemory:
    def test_get_memory_stats_keys(self):
        stats = get_memory_stats()
        assert "allocated_gb" in stats
        assert "peak_gb" in stats
        assert "reserved_gb" in stats
        assert "total_gb" in stats

    def test_memory_utilization_range(self):
        util = get_memory_utilization()
        assert 0.0 <= util <= 1.0

    def test_format_memory_stats_string(self):
        s = format_memory_stats()
        assert "GPU mem:" in s

    def test_memory_after_allocation(self):
        if not torch.cuda.is_available():
            return
        before = get_memory_stats()
        x = torch.randn(1024, 1024, device="cuda")
        after = get_memory_stats()
        assert after["allocated_gb"] >= before["allocated_gb"]
        del x


class TestProfiler:
    def test_build_profiler_disabled(self):
        from kempnerforge.profiling.profiler import build_profiler

        config = ProfilingConfig(enable=False)
        prof = build_profiler(config)
        assert prof is None

    def test_build_profiler_enabled(self, tmp_path):
        from kempnerforge.profiling.profiler import build_profiler

        config = ProfilingConfig(enable=True, start_step=2, end_step=5, trace_dir=str(tmp_path))
        prof = build_profiler(config)
        assert prof is not None

    def test_cuda_timer(self):
        if not torch.cuda.is_available():
            return
        from kempnerforge.profiling.cuda_timer import CUDATimer

        timer = CUDATimer()
        timer.start()
        x = torch.randn(1000, 1000, device="cuda")
        _ = x @ x
        timer.stop()
        elapsed = timer.elapsed_ms()
        assert elapsed > 0

    def test_analyze_profiler_extracts_stats(self):
        """_analyze_profiler should return a dict with expected keys from mock profiler."""
        from unittest.mock import MagicMock

        from kempnerforge.profiling.profiler import _analyze_profiler

        matmul_evt = MagicMock()
        matmul_evt.key = "aten::mm"
        matmul_evt.self_device_time_total = 5000
        matmul_evt.flops = int(1e12)

        nccl_evt = MagicMock()
        nccl_evt.key = "nccl:allreduce"
        nccl_evt.self_device_time_total = 2000
        nccl_evt.flops = 0

        other_evt = MagicMock()
        other_evt.key = "aten::relu"
        other_evt.self_device_time_total = 1000
        other_evt.flops = 0

        mock_prof = MagicMock()
        mock_prof.key_averages.return_value = [matmul_evt, nccl_evt, other_evt]

        stats = _analyze_profiler(mock_prof)

        assert stats["matmul_time_us"] == 5000
        assert stats["comm_time_us"] == 2000
        assert stats["other_time_us"] == 1000
        assert stats["total_cuda_time_us"] == 8000
        assert stats["total_flops"] == int(1e12)
        assert "achieved_tflops" in stats
        assert "peak_tflops" in stats
        assert abs(stats["matmul_pct"] - 62.5) < 0.1

    def test_save_profiler_summary_creates_file(self, tmp_path):
        """_save_profiler_summary should write a summary.md file."""
        from unittest.mock import MagicMock

        from kempnerforge.profiling.profiler import _save_profiler_summary

        mock_evt = MagicMock()
        mock_evt.key = "aten::mm"
        mock_evt.self_device_time_total = 5000
        mock_evt.flops = int(1e12)
        mock_evt.count = 10

        mock_prof = MagicMock()
        mock_prof.key_averages.return_value = [mock_evt]

        stats = {
            "total_cuda_time_us": 8000,
            "matmul_time_us": 5000,
            "comm_time_us": 2000,
            "memory_time_us": 500,
            "other_time_us": 500,
            "matmul_pct": 62.5,
            "comm_pct": 25.0,
            "memory_pct": 6.25,
            "other_pct": 6.25,
            "total_flops": int(1e12),
            "achieved_tflops": 125.0,
            "peak_tflops": 989.0,
            "kernel_efficiency_pct": 12.6,
        }

        _save_profiler_summary(stats, mock_prof, str(tmp_path))

        summary = tmp_path / "summary.md"
        assert summary.exists()
        content = summary.read_text()
        assert "Profiling Summary" in content
        assert "MatMul/GEMM" in content
        assert "aten::mm" in content

    def test_cuda_timer_collection_disabled(self):
        """Disabled timer collection should be zero-cost no-ops."""
        from kempnerforge.profiling.cuda_timer import CUDATimerCollection

        timers = CUDATimerCollection(regions=["forward", "backward"], enabled=False)
        assert not timers.enabled
        timers.start("forward")
        timers.stop("forward")
        assert timers.elapsed_ms("forward") == 0.0
        report = timers.elapsed_all()
        assert report == {"forward": 0.0, "backward": 0.0}

    def test_cuda_timer_collection_enabled_no_gpu(self):
        """Enabled collection should create timers for each region."""
        if not torch.cuda.is_available():
            return
        from kempnerforge.profiling.cuda_timer import CUDATimerCollection

        timers = CUDATimerCollection(regions=["forward", "backward", "comm"])
        assert timers.enabled
        timers.start("forward")
        x = torch.randn(100, 100, device="cuda")
        _ = x @ x
        timers.stop("forward")
        report = timers.elapsed_all()
        assert report["forward"] > 0
        assert "backward" in report
        assert "comm" in report


class TestCompile:
    def test_compile_produces_same_output(self):
        """Compiled model should produce identical output to eager mode."""
        if not torch.cuda.is_available():
            return

        from kempnerforge.model.transformer import Transformer

        config = ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256, max_seq_len=32)
        model = Transformer(config).to(DEVICE).eval()

        tokens = torch.randint(0, 256, (1, 16), device=DEVICE)

        with torch.no_grad():
            eager_out = model(tokens)

        compiled = torch.compile(model)
        with torch.no_grad():
            compiled_out = compiled(tokens)

        assert torch.allclose(eager_out, compiled_out, atol=1e-4), (
            f"Compiled output differs: max diff={(eager_out - compiled_out).abs().max().item()}"
        )
