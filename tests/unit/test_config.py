"""Unit tests for the KempnerForge configuration system."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import random
import re
import shlex
import sys
import typing
from pathlib import Path

import numpy as np
import pytest
import torch

from kempnerforge.config import JobConfig, ModelConfig, MoEConfig, load_config, loader
from kempnerforge.config.loader import _parse_cli_overrides
from kempnerforge.config.model import CORE_MOE_TYPE, CORE_MOE_TYPES, CORE_ROUTERS, LATENT_MOE_TYPE
from kempnerforge.config.registry import Registry, registry
from kempnerforge.config.schema import (
    Activation,
    ActivationCheckpointing,
    AdapterConfig,
    AsyncCheckpointMode,
    CheckpointConfig,
    DataConfig,
    DatasetSource,
    DistributedConfig,
    DynamicCheckpointWindow,
    EvalConfig,
    MetricsConfig,
    NormType,
    OptimizerConfig,
    PipelineSchedule,
    ProfilingConfig,
    SchedulerConfig,
    SchedulerType,
    TrainConfig,
    TrainingPhase,
    VisionEncoderConfig,
    VLMConfig,
)
from kempnerforge.config.video import VideoConfig
from kempnerforge.config.vlm import DEFAULT_MODULE_PATTERNS, FreezeSpec, FreezeStage


class TestModelConfig:
    def test_defaults(self):
        m = ModelConfig()
        assert m.dim == 4096
        assert m.n_layers == 32
        assert m.n_heads == 32
        assert m.n_kv_heads == 32
        assert m.head_dim == 128

    def test_n_kv_heads_defaults_to_n_heads(self):
        m = ModelConfig(n_heads=16, n_kv_heads=None)
        assert m.n_kv_heads == 16

    def test_gqa_config(self):
        m = ModelConfig(n_heads=32, n_kv_heads=8)
        assert m.n_kv_heads == 8

    def test_head_dim(self):
        m = ModelConfig(dim=1024, n_heads=16)
        assert m.head_dim == 64

    def test_ffn_hidden_dim_computed(self):
        m = ModelConfig(dim=4096, ffn_dim_multiplier=1.0)
        assert m.computed_ffn_hidden_dim == 11008

    def test_ffn_hidden_dim_override(self):
        m = ModelConfig(ffn_hidden_dim=8192)
        assert m.computed_ffn_hidden_dim == 8192

    def test_param_estimate_reasonable(self):
        m = ModelConfig(dim=4096, n_layers=32, n_heads=32, vocab_size=32000)
        params = m.num_params_estimate
        assert 6e9 < params < 8e9, f"Expected ~6.7B params, got {params / 1e9:.2f}B"

    def test_rejects_dim_not_divisible_by_heads(self):
        with pytest.raises(ValueError, match="divisible by n_heads"):
            ModelConfig(dim=1000, n_heads=32)

    def test_rejects_heads_not_divisible_by_kv_heads(self):
        with pytest.raises(ValueError, match="divisible by n_kv_heads"):
            ModelConfig(n_heads=32, n_kv_heads=5)

    def test_rejects_negative_dim(self):
        with pytest.raises(ValueError, match="must be positive"):
            ModelConfig(dim=-1)

    def test_rejects_zero_heads(self):
        with pytest.raises(ValueError, match="must be positive"):
            ModelConfig(n_heads=0)

    def test_rejects_zero_kv_heads(self):
        with pytest.raises(ValueError, match="n_kv_heads must be positive"):
            ModelConfig(n_kv_heads=0)

    def test_rejects_zero_vocab(self):
        with pytest.raises(ValueError, match="vocab_size must be positive"):
            ModelConfig(vocab_size=0)

    def test_moe_defaults_are_dense(self):
        m = ModelConfig()
        assert m.moe.num_experts == 0
        assert m.is_moe is False

    def test_moe_validation_passes(self):
        m = ModelConfig(moe=MoEConfig(num_experts=8, top_k=2))
        assert m.is_moe is True
        assert m.moe.top_k == 2

    def test_expert_ffn_multiplier_default_matches_dense(self):
        m = ModelConfig(dim=1024, n_heads=16, moe=MoEConfig(num_experts=4, top_k=2))
        assert m.moe.expert_ffn_multiplier == 1.0
        assert m.computed_expert_ffn_hidden_dim == m.computed_ffn_hidden_dim

    def test_expert_ffn_multiplier_half(self):
        m = ModelConfig(
            dim=1024, n_heads=16, moe=MoEConfig(num_experts=4, top_k=2, expert_ffn_multiplier=0.5)
        )
        assert m.computed_expert_ffn_hidden_dim == m.computed_ffn_hidden_dim // 2

    def test_expert_ffn_isoflop_top2(self):
        m = ModelConfig(
            dim=1024, n_heads=16, moe=MoEConfig(num_experts=4, top_k=2, expert_ffn_multiplier=0.5)
        )
        assert m.moe.top_k * m.computed_expert_ffn_hidden_dim == m.computed_ffn_hidden_dim

    @pytest.mark.parametrize("ffn_hidden_dim", [None, 36, 100, 1000])
    @pytest.mark.parametrize("multiplier", [0.01, 0.33, 0.5, 1.0, 1.7])
    def test_expert_ffn_hidden_dim_is_a_multiple_grouped_gemm_takes(
        self, ffn_hidden_dim, multiplier
    ):
        from kempnerforge.config.model import GROUPED_MM_DIM_MULTIPLE

        m = ModelConfig(
            dim=36,
            n_heads=2,
            ffn_hidden_dim=ffn_hidden_dim,
            moe=MoEConfig(num_experts=4, top_k=2, expert_ffn_multiplier=multiplier),
        )
        assert m.computed_expert_ffn_hidden_dim % GROUPED_MM_DIM_MULTIPLE == 0

    def test_expert_ffn_multiplier_rejects_nonpositive(self):
        with pytest.raises(ValueError, match=r"moe\.expert_ffn_multiplier must be positive"):
            ModelConfig(moe=MoEConfig(num_experts=4, top_k=2, expert_ffn_multiplier=0.0))

    def test_finegrained_reduces_param_estimate(self):
        common = dict(dim=512, n_layers=2, n_heads=8, vocab_size=1000)
        moe = dict(num_experts=4, top_k=2)
        assert (
            ModelConfig(
                **common, moe=MoEConfig(**moe, expert_ffn_multiplier=0.5)
            ).num_params_estimate
            < ModelConfig(**common, moe=MoEConfig(**moe)).num_params_estimate
        )

    def test_router_z_loss_weight_default(self):
        m = ModelConfig(moe=MoEConfig(num_experts=4, top_k=2))
        assert m.moe.router_z_loss_weight == 0.0

    def test_router_z_loss_weight_rejects_negative(self):
        with pytest.raises(ValueError, match=r"moe\.router_z_loss_weight must be non-negative"):
            ModelConfig(moe=MoEConfig(num_experts=4, top_k=2, router_z_loss_weight=-1.0))

    def test_moe_rejects_top_k_greater_than_experts(self):
        with pytest.raises(ValueError, match=r"moe\.top_k.*must be <= moe\.num_experts"):
            ModelConfig(moe=MoEConfig(num_experts=8, top_k=16))

    def test_moe_disabled_ignores_top_k(self):
        m = ModelConfig(moe=MoEConfig(num_experts=0, top_k=99))
        assert m.is_moe is False

    @pytest.mark.parametrize(
        ("num_experts", "tie_embeddings", "expected"),
        [
            pytest.param(0, False, True, id="dense-untied"),
            pytest.param(2, False, False, id="moe"),
            pytest.param(0, True, False, id="tied"),
            pytest.param(2, True, False, id="moe-tied"),
        ],
    )
    def test_tp_sequence_parallel_only_for_dense_untied_models(
        self, num_experts, tie_embeddings, expected
    ):
        """Tensor parallelism shards activations along the sequence only when the model is
        dense and does not tie its embeddings."""
        m = ModelConfig(
            moe=MoEConfig(num_experts=num_experts, top_k=1), tie_embeddings=tie_embeddings
        )
        assert m.tp_sequence_parallel is expected

    def test_moe_rejects_zero_top_k(self):
        with pytest.raises(ValueError, match=r"moe\.top_k must be positive"):
            ModelConfig(moe=MoEConfig(num_experts=8, top_k=0))

    def test_moe_rejects_zero_frequency(self):
        with pytest.raises(ValueError, match=r"moe\.frequency must be positive"):
            ModelConfig(moe=MoEConfig(num_experts=8, frequency=0))

    def test_moe_rejects_negative_shared_experts(self):
        with pytest.raises(ValueError, match=r"moe\.shared_experts must be >= 0, got -1"):
            ModelConfig(moe=MoEConfig(num_experts=8, shared_experts=-1))

    def test_moe_param_estimate(self):
        dense = ModelConfig(dim=256, n_layers=2, n_heads=4, vocab_size=1000)
        moe = ModelConfig(
            dim=256, n_layers=2, n_heads=4, vocab_size=1000, moe=MoEConfig(num_experts=8, top_k=2)
        )
        assert moe.num_params_estimate > dense.num_params_estimate
        dense_mlp = 3 * 256 * dense.computed_ffn_hidden_dim
        ratio = (moe.num_params_estimate - dense.num_params_estimate) / (2 * 7 * dense_mlp)
        assert 0.9 < ratio < 1.1

    def test_sdpa_backend_default_is_auto(self):
        m = ModelConfig()
        assert m.sdpa_backend == "auto"

    def test_sdpa_backend_accepts_valid_values(self):
        for backend in ("auto", "flash", "efficient", "cudnn", "math"):
            m = ModelConfig(sdpa_backend=backend)
            assert m.sdpa_backend == backend

    def test_sdpa_backend_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown sdpa_backend"):
            ModelConfig(sdpa_backend="fa3")

    def test_attention_backend_default_is_sdpa(self):
        assert ModelConfig().attention_backend == "sdpa"

    def test_attention_backend_accepts_valid_values(self):
        for backend in ("sdpa", "flex"):
            assert ModelConfig(attention_backend=backend).attention_backend == backend

    def test_attention_backend_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown attention_backend"):
            ModelConfig(attention_backend="flash3")

    def test_flash_attention_impl_defaults_to_none(self):
        assert ModelConfig().flash_attention_impl is None

    def test_flash_attention_impl_accepts_fa3_which_torch_lists(self):
        assert "FA3" in torch.nn.attention.list_flash_attention_impls()
        model = ModelConfig(sdpa_backend="flash", flash_attention_impl="FA3")
        assert model.flash_attention_impl == "FA3"

    @pytest.mark.parametrize("impl", ["FA4", "fa3", "FA2", "flash", 3])
    def test_flash_attention_impl_rejects_anything_else(self, impl):
        match = re.escape(
            f"Unknown flash_attention_impl: {impl!r}. Options: 'FA3', or None for PyTorch's "
            "default FlashAttention-2"
        )
        with pytest.raises(ValueError, match=match):
            ModelConfig(sdpa_backend="flash", flash_attention_impl=impl)

    @pytest.mark.parametrize("backend", ["auto", "efficient", "cudnn", "math"])
    def test_flash_attention_impl_needs_sdpa_backend_flash(self, backend):
        match = f"flash_attention_impl='FA3' needs sdpa_backend='flash', got '{backend}'"
        with pytest.raises(ValueError, match=match):
            ModelConfig(sdpa_backend=backend, flash_attention_impl="FA3")

    def test_flash_attention_impl_needs_attention_backend_sdpa(self):
        match = "flash_attention_impl='FA3' needs attention_backend='sdpa', got 'flex'"
        with pytest.raises(ValueError, match=match):
            ModelConfig(attention_backend="flex", sdpa_backend="flash", flash_attention_impl="FA3")

    def test_flash_attention_impl_is_set_and_unset_from_the_cli(self):
        overrides = ["--model.sdpa_backend=flash", "--model.flash_attention_impl=FA3"]
        assert load_config(cli_args=overrides).model.flash_attention_impl == "FA3"
        unset = load_config(cli_args=[*overrides, "--model.flash_attention_impl=None"])
        assert unset.model.flash_attention_impl is None

    def test_flex_rejects_head_dim_below_16(self):
        """FlexAttention's Triton template does not lower below head_dim 16."""
        with pytest.raises(ValueError, match="head_dim >= 16"):
            ModelConfig(dim=64, n_heads=8, attention_backend="flex")

    def test_flex_accepts_head_dim_at_the_floor(self):
        assert ModelConfig(dim=64, n_heads=4, attention_backend="flex").head_dim == 16

    @pytest.mark.parametrize("head_dim", [256, 320, 384, 512])
    def test_flex_accepts_large_head_dim(self, head_dim):
        """There is no upper bound: these were measured correct on H200.

        An earlier revision capped head_dim at 256, which rejected working
        configurations. The usable set is not an interval either -- 192 fails to
        compile while 128 and 256 are fine -- so it is deliberately not expressed
        as a range; unsupported sizes surface as a loud compile-time error.
        """
        config = ModelConfig(dim=head_dim, n_heads=1, attention_backend="flex")
        assert config.head_dim == head_dim

    def test_sdpa_does_not_constrain_head_dim(self):
        """The floor is a flex kernel limit, not an architecture limit."""
        assert ModelConfig(dim=64, n_heads=8).head_dim == 8

    @pytest.mark.parametrize("value", ["typo", "RMSNorm", "", None])
    def test_rejects_an_unknown_norm_type(self, value) -> None:
        message = (
            "model.norm_type must be one of ['rmsnorm', 'layernorm'] or a name registered "
            f"under 'norm' (got {value!r})"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            ModelConfig(norm_type=value)

    @pytest.mark.parametrize("value", ["typo", "SiLU", "", None])
    def test_rejects_an_unknown_activation(self, value) -> None:
        message = (
            "model.activation must be one of ['silu', 'gelu', 'relu'] or the name of an MLP "
            f"registered under 'mlp' (got {value!r})"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            ModelConfig(activation=value)

    @pytest.mark.parametrize(
        ("value", "num_experts"),
        [([], 0), ([], 2), ("typo", 2), (np.array(["silu"]), 0), (np.array(["silu"]), 2)],
        ids=["list", "list-moe", "moe", "array", "array-moe"],
    )
    def test_rejects_an_unknown_activation_before_its_other_checks(
        self, value, num_experts
    ) -> None:
        message = (
            "model.activation must be one of ['silu', 'gelu', 'relu'] or the name of an MLP "
            f"registered under 'mlp' (got {value!r})"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            ModelConfig(activation=value, moe=MoEConfig(num_experts=num_experts, top_k=1))

    def test_takes_each_member_its_string_value_and_a_registered_name(
        self, isolated_registry
    ) -> None:
        isolated_registry.register("norm", "kf_test_norm", object())
        isolated_registry.register("mlp", "kf_test_mlp", object())
        for norm in [*NormType, *(norm.value for norm in NormType), "kf_test_norm"]:
            assert ModelConfig(norm_type=norm).norm_type == norm
        for act in [*Activation, *(act.value for act in Activation), "kf_test_mlp"]:
            assert ModelConfig(activation=act).activation == act


class TestTrainConfig:
    def test_defaults(self):
        t = TrainConfig()
        assert t.batch_size == 8
        assert t.compile_model is True

    def test_rejects_zero_batch(self):
        with pytest.raises(ValueError, match="batch_size must be positive"):
            TrainConfig(batch_size=0)

    def test_rejects_zero_grad_accum(self):
        with pytest.raises(ValueError, match="grad_accum_steps must be positive"):
            TrainConfig(grad_accum_steps=0)

    def test_rejects_fp16_compute_precision(self) -> None:
        """fp16 has no loss scaling, so it is rejected with bf16 or fp32 suggested."""
        match = r"'fp16' is not supported: .*pure fp16 with no loss scaling.*'bf16', or 'fp32'"
        with pytest.raises(ValueError, match=match):
            TrainConfig(compute_precision="fp16")

    def test_fp16_compute_precision_is_rejected_from_toml(self, tmp_path: Path) -> None:
        toml = tmp_path / "fp16.toml"
        toml.write_text('[train]\ncompute_precision = "fp16"\n')
        with pytest.raises(ValueError, match="'fp16' is not supported"):
            load_config(str(toml), cli_args=[])

    def test_fp16_compute_precision_is_rejected_from_cli(self) -> None:
        with pytest.raises(ValueError, match="'fp16' is not supported"):
            load_config(cli_args=["--train.compute_precision=fp16"])

    def test_fp16_set_after_construction_fails_in_param_dtype(self) -> None:
        """Setting fp16 later skips __post_init__, so param_dtype raises the same error."""
        config = TrainConfig()
        config.compute_precision = "fp16"
        with pytest.raises(ValueError, match="'fp16' is not supported: .*no loss scaling"):
            _ = config.param_dtype

    @pytest.mark.parametrize("value", ["typo", "BF16", "fp64", "", None])
    def test_rejects_an_unknown_compute_precision(self, value) -> None:
        message = f"train.compute_precision must be one of ['bf16', 'fp32', 'fp8'] (got {value!r})"
        with pytest.raises(ValueError, match=re.escape(message)):
            TrainConfig(compute_precision=value)

    @pytest.mark.parametrize("value", ["typo", None])
    def test_unknown_compute_precision_set_after_construction_fails_in_param_dtype(
        self, value
    ) -> None:
        config = TrainConfig()
        config.compute_precision = value
        message = f"train.compute_precision must be one of ['bf16', 'fp32', 'fp8'] (got {value!r})"
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = config.param_dtype

    @pytest.mark.parametrize("value", ["typo", "Full", "", None, True])
    def test_rejects_an_unknown_activation_checkpointing(self, value) -> None:
        message = (
            "train.activation_checkpointing must be one of ['none', 'full', 'selective'] "
            f"(got {value!r})"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            TrainConfig(activation_checkpointing=value)

    @pytest.mark.parametrize("mode", list(ActivationCheckpointing))
    def test_takes_each_activation_checkpointing_mode_and_its_string_value(self, mode) -> None:
        assert TrainConfig(activation_checkpointing=mode).activation_checkpointing == mode
        assert TrainConfig(activation_checkpointing=mode.value).activation_checkpointing == mode

    def test_fp32_master_weights_default_off(self) -> None:
        t = TrainConfig()
        assert t.fp32_master_weights is False
        assert t.master_dtype == t.param_dtype == torch.bfloat16

    @pytest.mark.parametrize(
        ("compute_precision", "compute"),
        [("bf16", torch.bfloat16), ("fp8", torch.bfloat16)],
    )
    def test_fp32_master_weights_keep_the_compute_dtype(
        self, compute_precision: str, compute: torch.dtype
    ) -> None:
        t = TrainConfig(compute_precision=compute_precision, fp32_master_weights=True)
        assert t.param_dtype == compute
        assert t.master_dtype == torch.float32

    def test_fp32_master_weights_rejected_with_fp32(self) -> None:
        with pytest.raises(ValueError, match="no effect with compute_precision='fp32'"):
            TrainConfig(compute_precision="fp32", fp32_master_weights=True)

    def test_fp32_master_weights_from_cli(self) -> None:
        config = load_config(cli_args=["--train.fp32_master_weights=true"])
        assert config.train.master_dtype == torch.float32

    def test_tf32_defaults_off(self) -> None:
        assert TrainConfig().tf32 is False

    def test_tf32_from_cli(self) -> None:
        assert load_config(cli_args=["--train.tf32=true"]).train.tf32 is True

    def test_fp32_cross_entropy_defaults_off(self) -> None:
        assert TrainConfig().fp32_cross_entropy is False

    def test_fp32_cross_entropy_from_cli(self) -> None:
        config = load_config(cli_args=["--train.fp32_cross_entropy=true"])
        assert config.train.fp32_cross_entropy is True

    def test_data_seed_defaults_to_none(self):
        assert TrainConfig().data_seed is None

    def test_effective_data_seed_falls_back_to_seed(self):
        t = TrainConfig(seed=123)
        assert t.effective_data_seed == 123

    def test_effective_data_seed_overrides_when_set(self):
        t = TrainConfig(seed=123, data_seed=456)
        assert t.effective_data_seed == 456
        assert t.seed == 123

    def test_nan_detection_defaults_keep_the_shipped_behavior(self) -> None:
        """A config that sets neither field, as every config before them, keeps warn and 10."""
        for t in (TrainConfig(), load_config("configs/train/debug.toml", cli_args=[]).train):
            assert (t.nan_action, t.nan_max_consecutive) == ("warn", 10)

    @pytest.mark.parametrize("action", ["warn", "skip", "raise"])
    def test_nan_action_accepts_the_detector_actions(self, action: str) -> None:
        assert TrainConfig(nan_action=action).nan_action == action  # type: ignore[arg-type]

    def test_rejects_an_unknown_nan_action(self) -> None:
        with pytest.raises(ValueError, match="nan_action must be one of"):
            TrainConfig(nan_action="ignore")  # type: ignore[arg-type]

    @pytest.mark.parametrize("count", [0, -1])
    def test_rejects_a_non_positive_nan_max_consecutive(self, count: int) -> None:
        with pytest.raises(ValueError, match="nan_max_consecutive must be positive"):
            TrainConfig(nan_max_consecutive=count)

    def test_nan_detection_from_cli(self) -> None:
        config = load_config(cli_args=["--train.nan_action=raise", "--train.nan_max_consecutive=3"])
        assert config.train.nan_action == "raise"
        assert config.train.nan_max_consecutive == 3

    def test_unknown_nan_action_is_rejected_from_toml(self, tmp_path: Path) -> None:
        toml = tmp_path / "nan.toml"
        toml.write_text('[train]\nnan_action = "ignore"\n')
        with pytest.raises(ValueError, match="not in allowed Literal"):
            load_config(str(toml), cli_args=[])

    def test_nan_rollback_defaults_never_roll_back(self) -> None:
        """A config that sets none of the rollback fields, as every config before them, stops
        at nan_max_consecutive as it did."""
        for t in (TrainConfig(), load_config("configs/train/debug.toml", cli_args=[]).train):
            settings = (t.nan_max_rollbacks, t.nan_rollback_depth, t.nan_rollback_lr_factor)
            assert settings == (0, 1, 0.5)

    def test_nan_rollbacks_from_toml(self, tmp_path: Path) -> None:
        toml = tmp_path / "rollback.toml"
        toml.write_text(
            "[train]\nnan_max_rollbacks = 3\nnan_rollback_depth = 2\n"
            "nan_rollback_lr_factor = 0.25\n"
        )
        t = load_config(str(toml), cli_args=[]).train
        assert (t.nan_max_rollbacks, t.nan_rollback_depth, t.nan_rollback_lr_factor) == (3, 2, 0.25)

    @pytest.mark.parametrize(
        ("setting", "message"),
        [
            ({"nan_max_rollbacks": -1}, "nan_max_rollbacks must be >= 0"),
            ({"nan_rollback_depth": 0}, "nan_rollback_depth must be positive"),
            ({"nan_rollback_lr_factor": 0.0}, r"nan_rollback_lr_factor must be in \(0, 1\]"),
            ({"nan_rollback_lr_factor": 1.5}, r"nan_rollback_lr_factor must be in \(0, 1\]"),
            ({"nan_rollback_lr_factor": math.nan}, r"nan_rollback_lr_factor must be in \(0, 1\]"),
        ],
        ids=["negative-rollbacks", "zero-depth", "zero-factor", "factor-above-1", "nan-factor"],
    )
    def test_rejects_an_invalid_rollback_setting(self, setting: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            TrainConfig(**setting)

    def test_rollbacks_with_nan_action_raise_are_refused(self) -> None:
        """``"raise"`` raises at the first NaN step, before any rollback could run."""
        with pytest.raises(ValueError, match="has no effect with nan_action='raise'"):
            TrainConfig(nan_action="raise", nan_max_rollbacks=1)
        assert TrainConfig(nan_action="raise").nan_max_rollbacks == 0


class TestOptimizerConfig:
    def test_defaults(self):
        o = OptimizerConfig()
        assert o.lr == 3e-4
        assert o.betas == (0.9, 0.95)

    def test_rejects_negative_lr(self):
        with pytest.raises(ValueError, match="lr must be positive"):
            OptimizerConfig(lr=-1)

    def test_rejects_bad_betas(self):
        with pytest.raises(ValueError, match="betas"):
            OptimizerConfig(betas=(1.0, 0.95))

    def test_rejects_bad_muon_momentum(self):
        with pytest.raises(ValueError, match="muon_momentum"):
            OptimizerConfig(muon_momentum=0.0)

    def test_muon_nesterov_and_adjust_lr_defaults(self):
        config = OptimizerConfig()
        assert config.muon_nesterov is False
        assert config.muon_adjust_lr == "original"

    def test_rejects_unknown_muon_adjust_lr(self):
        with pytest.raises(ValueError, match="muon_adjust_lr must be one of"):
            OptimizerConfig(muon_adjust_lr="rms")

    def test_rejects_bad_muon_ns_steps(self):
        with pytest.raises(ValueError, match="muon_ns_steps"):
            OptimizerConfig(muon_ns_steps=0)

    def test_muon_orthogonalize_defaults_to_local(self):
        assert OptimizerConfig().muon_orthogonalize == "local"

    def test_rejects_unknown_muon_orthogonalize(self):
        with pytest.raises(ValueError, match="muon_orthogonalize must be one of"):
            OptimizerConfig(muon_orthogonalize="global")

    def test_muon_packed_experts_is_on_by_default_and_a_toml_or_cli_turns_it_off(self, tmp_path):
        assert OptimizerConfig().muon_packed_experts is True
        assert load_config(None, cli_args=[]).optimizer.muon_packed_experts is True
        toml = tmp_path / "job.toml"
        toml.write_text('[optimizer]\nname = "muon"\nmuon_packed_experts = false\n')
        assert load_config(str(toml), cli_args=[]).optimizer.muon_packed_experts is False
        args = ["--optimizer.muon_packed_experts=false"]
        assert load_config(None, cli_args=args).optimizer.muon_packed_experts is False

    def test_rejects_negative_schedule_free_warmup(self):
        with pytest.raises(ValueError, match="schedule_free_warmup_steps"):
            OptimizerConfig(schedule_free_warmup_steps=-1)


class TestDistributedConfig:
    def test_auto_dp_shard(self):
        d = DistributedConfig(dp_shard=-1, tp=2)
        resolved = d.resolve(world_size=8)
        assert resolved.dp_shard == 4

    def test_validate_world_size_matches(self):
        d = DistributedConfig(dp_shard=4, tp=2)
        d.validate_world_size(world_size=8)

    def test_validate_world_size_mismatch(self):
        d = DistributedConfig(dp_shard=4, tp=2)
        with pytest.raises(ValueError, match="do not match world_size"):
            d.validate_world_size(world_size=16)

    def test_rejects_zero_tp(self):
        with pytest.raises(ValueError, match="tp must be >= 1"):
            DistributedConfig(tp=0)

    def test_rejects_bad_dp_shard(self):
        with pytest.raises(ValueError, match="dp_shard must be"):
            DistributedConfig(dp_shard=-2)

    @pytest.mark.parametrize("cp", [2, 3, 4])
    def test_rejects_context_parallel(self, cp):
        """CP is not implemented, so cp > 1 would build a mesh without it."""
        with pytest.raises(ValueError, match=f"cp={cp} is not supported"):
            DistributedConfig(cp=cp)

    def test_rejects_context_parallel_with_an_explicit_dp_shard(self):
        """An explicit dp_shard does not bypass the check; dp_shard=4, cp=2 leaves ranks out."""
        with pytest.raises(ValueError, match="cp=2 is not supported"):
            DistributedConfig(dp_shard=4, cp=2)

    def test_rejects_context_parallel_set_after_construction(self):
        """A cp changed after construction is rejected when resolve() rebuilds the config."""
        config = DistributedConfig()
        config.cp = 2
        with pytest.raises(ValueError, match="cp=2 is not supported"):
            config.resolve(world_size=8)

    def test_rejects_context_parallel_at_load(self, tmp_path):
        """A TOML key or CLI override fails at load, before any distributed init."""
        toml = tmp_path / "cp.toml"
        toml.write_text("[distributed]\ncp = 2\n")
        with pytest.raises(ValueError, match="cp=2 is not supported"):
            load_config(str(toml), cli_args=[])
        with pytest.raises(ValueError, match="cp=4 is not supported"):
            load_config(cli_args=["--distributed.cp=4"])

    def test_cp_one_still_loads(self, tmp_path):
        """Configs that spell out the default cp = 1 keep loading."""
        toml = tmp_path / "cp.toml"
        toml.write_text("[distributed]\ncp = 1\n")
        config = load_config(str(toml), cli_args=[])
        assert config.distributed.resolve(world_size=8).dp_shard == 8

    def test_auto_dp_not_divisible(self):
        d = DistributedConfig(dp_shard=-1, tp=3)
        with pytest.raises(ValueError, match="not divisible"):
            d.resolve(world_size=8)

    @pytest.mark.parametrize("value", ["typo", "1F1B", "", None])
    def test_rejects_an_unknown_pp_schedule(self, value) -> None:
        message = (
            "distributed.pp_schedule must be one of ['1f1b', 'gpipe', 'interleaved_1f1b'] "
            f"(got {value!r})"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            DistributedConfig(pp_schedule=value)

    @pytest.mark.parametrize("schedule", list(PipelineSchedule))
    def test_takes_each_pp_schedule_and_its_string_value(self, schedule) -> None:
        assert DistributedConfig(pp_schedule=schedule).pp_schedule == schedule
        assert DistributedConfig(pp_schedule=schedule.value).pp_schedule == schedule

    @pytest.mark.parametrize("schedule", list(PipelineSchedule))
    def test_a_schedule_name_becomes_its_member(self, schedule) -> None:
        assert DistributedConfig(pp_schedule=schedule.value).pp_schedule is schedule

    def test_validate_refuses_a_schedule_name_assigned_after_construction(self) -> None:
        config = JobConfig()
        config.distributed.pp_schedule = "1f1b"
        message = (
            "distributed.pp_schedule must be a PipelineSchedule member, one of "
            "['1f1b', 'gpipe', 'interleaved_1f1b'] (got the string '1f1b'). Assign a "
            "PipelineSchedule member, or build DistributedConfig again, which turns a "
            "schedule's name into its member."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            config.validate(world_size=1)
        assert type(config.distributed.pp_schedule) is str


class TestCheckpointConfig:
    def test_defaults(self):
        c = CheckpointConfig()
        assert c.async_mode == AsyncCheckpointMode.disabled
        assert c.keep_last_n == 3

    def test_rejects_zero_interval(self):
        with pytest.raises(ValueError, match="interval must be positive"):
            CheckpointConfig(interval=0)

    def test_wait_timeout_sec_is_unset_by_default(self):
        assert CheckpointConfig().wait_timeout_sec is None

    def test_wait_timeout_sec_loads_as_seconds(self):
        config = load_config(
            cli_args=["--checkpoint.async_mode=async", "--checkpoint.wait_timeout_sec=300"]
        )
        assert config.checkpoint.wait_timeout_sec == 300.0

    @pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
    def test_wait_timeout_sec_must_be_a_positive_finite_number(self, value):
        with pytest.raises(ValueError, match="wait_timeout_sec must be a finite number"):
            CheckpointConfig(async_mode=AsyncCheckpointMode.async_, wait_timeout_sec=value)

    def test_wait_timeout_sec_needs_an_async_mode(self, tmp_path):
        """A synchronous save has no background write to wait for, so the field is refused
        there; a command line that switches to synchronous saves can unset it."""
        with pytest.raises(ValueError, match="async_mode='disabled' writes every save"):
            CheckpointConfig(wait_timeout_sec=60.0)
        toml = tmp_path / "ckpt.toml"
        toml.write_text('[checkpoint]\nasync_mode = "async"\nwait_timeout_sec = 60\n')
        assert load_config(str(toml), cli_args=[]).checkpoint.wait_timeout_sec == 60.0
        with pytest.raises(ValueError, match="async_mode='disabled' writes every save"):
            load_config(str(toml), cli_args=["--checkpoint.async_mode=disabled"])
        unset = ["--checkpoint.async_mode=disabled", "--checkpoint.wait_timeout_sec=None"]
        assert load_config(str(toml), cli_args=unset).checkpoint.wait_timeout_sec is None

    @pytest.mark.parametrize(
        "keys",
        [
            [],
            ["model"],
            ["optimizer"],
            ["model", "optimizer"],
            ["optimizer", "train_state"],
            ["train_state", "optimizer"],
        ],
    )
    def test_exclude_from_loading_accepts_the_state_keys(self, keys):
        assert CheckpointConfig(exclude_from_loading=keys).exclude_from_loading == keys

    @pytest.mark.parametrize(
        "keys",
        [["train_state"], ["model", "train_state"], ["model", "optimizer", "train_state"]],
    )
    def test_train_state_is_rejected_outside_the_weights_only_pair(self, keys):
        with pytest.raises(ValueError, match="must be \\['optimizer', 'train_state'\\]"):
            CheckpointConfig(exclude_from_loading=keys)

    @pytest.mark.parametrize(
        "keys", [["optimizer", "optimizer"], ["optimizer", "train_state", "train_state"]]
    )
    def test_exclude_from_loading_rejects_a_repeated_key(self, keys):
        with pytest.raises(ValueError, match="repeats a key"):
            CheckpointConfig(exclude_from_loading=keys)

    def test_exclude_from_loading_rejects_a_bare_string(self):
        with pytest.raises(ValueError, match="must be a list"):
            CheckpointConfig(exclude_from_loading="optimizer")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "keys",
        [["lm_head"], ["Optimizer"], ["optimizer", "scheduler"], "optimizer", ["model", 3]],
    )
    def test_exclude_from_loading_rejects_anything_else(self, keys):
        """Anything else would be a silent no-op in CheckpointManager.load."""
        with pytest.raises(ValueError, match="exclude_from_loading"):
            CheckpointConfig(exclude_from_loading=keys)  # type: ignore[arg-type]

    def test_exclude_from_loading_is_validated_from_toml(self, tmp_path):
        toml = tmp_path / "ckpt.toml"
        toml.write_text('[checkpoint]\nexclude_from_loading = ["lm_head"]\n')
        with pytest.raises(ValueError, match="exclude_from_loading"):
            load_config(str(toml), cli_args=[])

    @pytest.mark.parametrize("keys", [[["optimizer", "train_state"]], [{"optimizer": True}]])
    def test_exclude_from_loading_rejects_unhashable_elements(self, keys):
        with pytest.raises(
            ValueError, match="accepts only 'model', 'optimizer' and/or 'train_state'"
        ):
            CheckpointConfig(exclude_from_loading=keys)

    def test_nested_exclude_from_loading_is_validated_from_toml(self, tmp_path):
        toml = tmp_path / "ckpt.toml"
        toml.write_text('[checkpoint]\nexclude_from_loading = [["optimizer", "train_state"]]\n')
        with pytest.raises(ValueError, match="accepts only"):
            load_config(str(toml), cli_args=[])

    def test_dyn_ckpt_window_defaults_to_none(self):
        assert CheckpointConfig().dyn_ckpt_window is None

    def test_interval_only_saves_on_multiples(self):
        c = CheckpointConfig(interval=100)
        assert c.should_save(0)
        assert c.should_save(100)
        assert not c.should_save(150)

    def test_dyn_ckpt_window_power2_saves_powers_of_two(self):
        c = CheckpointConfig(
            interval=1000,
            dyn_ckpt_window=DynamicCheckpointWindow(start=0, stop=512),
        )
        for step in (0, 1, 2, 4, 8, 256, 512):
            assert c.should_save(step), f"expected save at {step}"
        for step in (3, 5, 100, 300):
            assert not c.should_save(step), f"unexpected save at {step}"

    def test_dyn_ckpt_window_uses_interval_outside_window(self):
        c = CheckpointConfig(
            interval=1000,
            dyn_ckpt_window=DynamicCheckpointWindow(start=0, stop=512),
        )
        assert c.should_save(1000)
        assert c.should_save(2000)
        assert not c.should_save(1500)

    def test_dyn_ckpt_window_with_start_offset(self):
        c = CheckpointConfig(
            interval=10_000,
            dyn_ckpt_window=DynamicCheckpointWindow(start=1000, stop=1300),
        )
        for step in (1000, 1001, 1002, 1004, 1008, 1016, 1128, 1256):
            assert c.should_save(step), f"expected save at {step}"
        for step in (999, 1003, 1005, 1100, 1300):
            assert not c.should_save(step), f"unexpected save at {step}"

    def test_is_dynamic_milestone(self):
        c = CheckpointConfig(dyn_ckpt_window=DynamicCheckpointWindow(start=0, stop=512))
        assert c.is_dynamic_milestone(0)
        assert c.is_dynamic_milestone(256)
        assert not c.is_dynamic_milestone(300)
        assert not c.is_dynamic_milestone(1000)
        assert not CheckpointConfig().is_dynamic_milestone(4)

    def test_keep_last_n_allows_keep_all(self):
        assert CheckpointConfig(keep_last_n=0).keep_last_n == 0
        assert CheckpointConfig(keep_last_n=-1).keep_last_n == -1

    def test_dyn_ckpt_window_rejects_negative_start(self):
        with pytest.raises(ValueError, match="dyn_ckpt_window.start must be >= 0"):
            DynamicCheckpointWindow(start=-1)

    def test_dyn_ckpt_window_rejects_stop_below_start(self):
        with pytest.raises(ValueError, match="dyn_ckpt_window.stop must be >= start"):
            DynamicCheckpointWindow(start=100, stop=50)

    def test_dyn_ckpt_window_rejects_unknown_strategy(self):
        with pytest.raises(ValueError, match="unknown dyn_ckpt_window.strategy"):
            DynamicCheckpointWindow(strategy="not_registered")

    @pytest.mark.parametrize("value", ["typo", "async_pinned", "", None, True])
    def test_rejects_an_unknown_async_mode(self, value) -> None:
        message = (
            "checkpoint.async_mode must be one of ['disabled', 'async', 'async_with_pinned_mem'] "
            f"(got {value!r})"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            CheckpointConfig(async_mode=value)

    @pytest.mark.parametrize("mode", list(AsyncCheckpointMode))
    def test_takes_each_async_mode_and_its_string_value(self, mode) -> None:
        assert CheckpointConfig(async_mode=mode).async_mode == mode
        assert CheckpointConfig(async_mode=mode.value).async_mode == mode

    @pytest.mark.parametrize("value", ["float16", "fp32", "", None])
    def test_rejects_an_unknown_export_dtype(self, value) -> None:
        message = f"checkpoint.export_dtype must be one of ['float32', 'bfloat16'] (got {value!r})"
        with pytest.raises(ValueError, match=re.escape(message)):
            CheckpointConfig(export_dtype=value)

    @pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
    def test_takes_each_export_dtype(self, dtype) -> None:
        assert CheckpointConfig(export_dtype=dtype).export_dtype == dtype

    def test_allow_data_restart_is_off_by_default(self) -> None:
        assert CheckpointConfig().allow_data_restart is False

    def test_allow_data_restart_loads_with_the_flag_it_qualifies(self, tmp_path) -> None:
        """A TOML or the command line sets it beside ``ignore_rank_state_mismatch``."""
        toml = tmp_path / "ckpt.toml"
        toml.write_text("[checkpoint]\nignore_rank_state_mismatch = true\n")
        cli = ["--checkpoint.allow_data_restart=true"]
        assert load_config(str(toml), cli_args=cli).checkpoint.allow_data_restart is True
        toml.write_text(
            "[checkpoint]\nignore_rank_state_mismatch = true\nallow_data_restart = true\n"
        )
        assert load_config(str(toml), cli_args=[]).checkpoint.allow_data_restart is True

    def test_allow_data_restart_needs_ignore_rank_state_mismatch(self, tmp_path) -> None:
        """Only a resume that the flag lets through reads it, so it is refused without the flag,
        at construction, from a TOML and once a command line clears the flag."""
        needs = "checkpoint.allow_data_restart lets a resume that"
        with pytest.raises(ValueError, match=needs):
            CheckpointConfig(allow_data_restart=True)
        toml = tmp_path / "ckpt.toml"
        toml.write_text(
            "[checkpoint]\nignore_rank_state_mismatch = true\nallow_data_restart = true\n"
        )
        with pytest.raises(ValueError, match=needs):
            load_config(str(toml), cli_args=["--checkpoint.ignore_rank_state_mismatch=false"])
        unset = [
            "--checkpoint.ignore_rank_state_mismatch=false",
            "--checkpoint.allow_data_restart=false",
        ]
        assert load_config(str(toml), cli_args=unset).checkpoint.allow_data_restart is False


class TestSchedulerConfig:
    def test_rejects_negative_warmup(self):
        with pytest.raises(ValueError, match="warmup_steps must be non-negative"):
            SchedulerConfig(warmup_steps=-1)

    def test_rejects_min_lr_ratio_above_one(self):
        with pytest.raises(ValueError, match="min_lr_ratio must be in"):
            SchedulerConfig(min_lr_ratio=1.5)

    def test_rejects_min_lr_ratio_below_zero(self):
        with pytest.raises(ValueError, match="min_lr_ratio must be in"):
            SchedulerConfig(min_lr_ratio=-0.1)

    def test_warmup_start_factor_defaults_to_zero(self):
        assert SchedulerConfig().warmup_start_factor == 0.0

    @pytest.mark.parametrize("value", [-0.1, 1.5])
    def test_rejects_warmup_start_factor_outside_unit_interval(self, value):
        with pytest.raises(ValueError, match="warmup_start_factor must be in"):
            SchedulerConfig(warmup_start_factor=value)

    @pytest.mark.parametrize("value", ["typo", "Cosine", "", None])
    def test_rejects_an_unknown_name(self, value) -> None:
        message = (
            "scheduler.name must be one of ['cosine', 'linear', 'wsd', 'constant', 'rex', 'none'] "
            f"or a name registered under 'scheduler' (got {value!r})"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            SchedulerConfig(name=value)

    def test_takes_each_member_its_string_value_and_a_registered_name(
        self, isolated_registry
    ) -> None:
        isolated_registry.register("scheduler", "kf_test_scheduler", object())
        for name in [*SchedulerType, *(name.value for name in SchedulerType), "kf_test_scheduler"]:
            assert SchedulerConfig(name=name).name == name


class TestDataConfig:
    def test_rejects_negative_workers(self):
        with pytest.raises(ValueError, match="num_workers must be non-negative"):
            DataConfig(num_workers=-1)

    def test_rejects_zero_prefetch(self):
        with pytest.raises(ValueError, match="prefetch_factor must be >= 1"):
            DataConfig(prefetch_factor=0)

    def test_token_dtype_defaults_to_empty(self):
        assert DataConfig().token_dtype == ""

    @pytest.mark.parametrize("dtype", ["uint16", "uint32"])
    def test_token_dtype_accepts_uint16_and_uint32(self, dtype):
        assert DataConfig(token_dtype=dtype).token_dtype == dtype

    @pytest.mark.parametrize("dtype", ["int32", "uint8", "u2", "UINT16"])
    def test_token_dtype_rejects_anything_else(self, dtype):
        with pytest.raises(ValueError, match="data.token_dtype must be 'uint16' or 'uint32'"):
            DataConfig(token_dtype=dtype)

    def test_token_dtypes_load_from_toml_and_cli(self, tmp_path):
        toml = tmp_path / "data.toml"
        toml.write_text(
            '[data]\ntoken_dtype = "uint16"\n\n'
            '[[data.datasets]]\npath = "/d/a"\ntoken_dtype = "uint32"\n\n'
            '[eval]\ntoken_dtype = "uint16"\n'
        )
        config = load_config(str(toml), cli_args=["--eval.token_dtype=uint32"])
        assert config.data.token_dtype == "uint16"
        assert config.data.datasets[0].token_dtype == "uint32"
        assert config.eval.token_dtype == "uint32"

    def test_invalid_token_dtype_override_fails_at_load(self):
        with pytest.raises(ValueError, match="data.token_dtype must be 'uint16' or 'uint32'"):
            load_config(cli_args=["--data.token_dtype=int32"])

    @pytest.mark.parametrize("value", ["0", "False", "None"])
    def test_falsy_non_string_override_fails_at_load(self, value):
        """The loader keeps ``0``, ``False`` and ``None`` as non-strings, so they fail too."""
        with pytest.raises(ValueError, match="data.token_dtype must be 'uint16' or 'uint32'"):
            load_config(cli_args=[f"--data.token_dtype={value}"])

    def test_falsy_toml_value_fails_at_load(self, tmp_path):
        toml = tmp_path / "data.toml"
        toml.write_text("[data]\ntoken_dtype = false\n")
        with pytest.raises(ValueError, match="data.token_dtype must be 'uint16' or 'uint32'"):
            load_config(str(toml), cli_args=[])


class TestMetricsConfig:
    def test_rejects_zero_log_interval(self):
        with pytest.raises(ValueError, match="log_interval must be positive"):
            MetricsConfig(log_interval=0)

    def test_rejects_negative_log_interval(self):
        with pytest.raises(ValueError, match="log_interval must be positive"):
            MetricsConfig(log_interval=-1)

    def test_checkpoint_registration_is_off_by_default_and_set_from_toml_or_cli(self, tmp_path):
        assert MetricsConfig().mlflow_register_checkpoints is False
        assert load_config(None, cli_args=[]).metrics.mlflow_register_checkpoints is False
        toml = tmp_path / "job.toml"
        toml.write_text("[metrics]\nenable_mlflow = true\nmlflow_register_checkpoints = true\n")
        assert load_config(str(toml), cli_args=[]).metrics.mlflow_register_checkpoints is True
        args = ["--metrics.mlflow_register_checkpoints=false"]
        assert load_config(str(toml), cli_args=args).metrics.mlflow_register_checkpoints is False

    def test_checkpoint_registration_needs_the_mlflow_backend(self):
        with pytest.raises(ValueError, match="mlflow_register_checkpoints requires enable_mlflow"):
            MetricsConfig(mlflow_register_checkpoints=True)
        with pytest.raises(ValueError, match="mlflow_register_checkpoints requires enable_mlflow"):
            load_config(None, cli_args=["--metrics.mlflow_register_checkpoints=true"])
        MetricsConfig(enable_mlflow=True, mlflow_register_checkpoints=True)


class TestProfilingConfig:
    def test_rejects_end_before_start(self):
        with pytest.raises(ValueError, match="end_step must be greater"):
            ProfilingConfig(start_step=10, end_step=5)


class TestJobConfig:
    BOTH_SOURCES = {
        "data": (
            "Set only one of data.dataset_path = '/shards' and data.hf_dataset_name = 'corpus': "
            "this run would train on data.dataset_path and ignore data.hf_dataset_name. Clear "
            "one on the command line: --data.dataset_path= to train on data.hf_dataset_name, or "
            "--data.hf_dataset_name= to train on data.dataset_path."
        ),
        "eval": (
            "Set only one of eval.dataset_path = '/shards' and eval.hf_dataset_name = 'corpus': "
            "evaluation, in the training loop or in scripts/eval.py, would read "
            "eval.dataset_path and ignore eval.hf_dataset_name. Clear one on the command line: "
            "--eval.dataset_path= to evaluate on eval.hf_dataset_name, or "
            "--eval.hf_dataset_name= to evaluate on eval.dataset_path."
        ),
    }

    @pytest.mark.parametrize("section", ["data", "eval"])
    def test_conflicting_dataset_sources(self, tmp_path, section):
        """A source from the TOML and the other from the command line are refused with both
        values, the source the run would read and both flags; either flag clears the conflict."""
        toml = tmp_path / "job.toml"
        toml.write_text(f'[{section}]\ndataset_path = "/shards"\n')
        args = [f"--{section}.hf_dataset_name=corpus"]
        if section == "eval":
            args.append("--eval.enabled=true")

        with pytest.raises(ValueError, match=f"^{re.escape(self.BOTH_SOURCES[section])}$"):
            load_config(str(toml), cli_args=args).validate()
        load_config(str(toml), cli_args=[*args, f"--{section}.dataset_path="]).validate()
        load_config(str(toml), cli_args=[*args, f"--{section}.hf_dataset_name="]).validate()

    def test_vlm_run_with_both_data_sources_is_refused_for_dataset_path(self, tmp_path):
        """An image VLM run reads data.hf_dataset_name, so it gets the error that names
        data.dataset_path, the field it never reads, and passes once that is cleared."""
        toml = tmp_path / "vlm.toml"
        toml.write_text(
            "[model]\ndim = 64\nn_layers = 2\nn_heads = 4\nn_kv_heads = 4\nvocab_size = 256\n"
            "max_seq_len = 64\n"
            "[train]\nbatch_size = 1\nseq_len = 64\n"
            '[data]\ndataset_path = "/shards"\nhf_dataset_name = "corpus"\n'
            '[vision_encoder]\ntype = "random"\nfeature_dim = 96\nnum_tokens = 8\n'
            "[vlm]\nmax_text_len = 32\n"
        )
        unread = r"these \[data\] fields would be ignored: data\.dataset_path = '/shards'\. "
        with pytest.raises(ValueError, match=unread):
            load_config(str(toml), cli_args=[]).validate()
        load_config(str(toml), cli_args=["--data.dataset_path="]).validate()

    def test_disabled_eval_with_both_sources_is_refused(self, tmp_path):
        """scripts/eval.py turns evaluation on and reads the same [eval], so both sources are
        refused with evaluation disabled too."""
        toml = tmp_path / "job.toml"
        toml.write_text(
            '[eval]\nenabled = false\ndataset_path = "/shards"\nhf_dataset_name = "corpus"\n'
        )
        with pytest.raises(ValueError, match=f"^{re.escape(self.BOTH_SOURCES['eval'])}$"):
            load_config(str(toml), cli_args=[]).validate()

    def test_dataset_mixture_takes_precedence_over_single_sources(self, tmp_path):
        toml = tmp_path / "mixture.toml"
        toml.write_text(
            '[data]\ndataset_path = "/shards"\nhf_dataset_name = "corpus"\n'
            '[[data.datasets]]\npath = "/mixture/shards"\n'
        )
        load_config(str(toml), cli_args=[]).validate()

    def test_validate_seq_len_exceeds_max(self):
        config = JobConfig(
            model=ModelConfig(max_seq_len=512),
            train=TrainConfig(seq_len=1024),
        )
        with pytest.raises(ValueError, match="exceeds"):
            config.validate(world_size=1)

    def test_validate_tied_embeddings_with_pp(self):
        config = JobConfig(
            model=ModelConfig(tie_embeddings=True),
            distributed=DistributedConfig(pp=2, dp_shard=1),
        )
        with pytest.raises(ValueError, match="Tied embeddings"):
            config.validate(world_size=2)

    def test_validate_tp_not_divisible_heads(self):
        config = JobConfig(
            model=ModelConfig(n_heads=32),
            distributed=DistributedConfig(tp=3, dp_shard=1),
        )
        with pytest.raises(ValueError, match="n_heads.*divisible by.*tp"):
            config.validate(world_size=3)

    def test_validate_seq_len_not_divisible_by_tp_under_sequence_parallel(self):
        config = JobConfig(
            train=TrainConfig(seq_len=1022),
            distributed=DistributedConfig(tp=4, dp_shard=1),
        )
        assert config.model.tp_sequence_parallel
        message = r"train.seq_len \(1022\) must be divisible by tp \(4\)"
        with pytest.raises(ValueError, match=message):
            config.validate(world_size=4)

    def test_seq_len_need_not_split_over_tp_without_sequence_parallel(self):
        config = JobConfig(
            model=ModelConfig(tie_embeddings=True),
            train=TrainConfig(seq_len=1022),
            distributed=DistributedConfig(tp=4, dp_shard=1),
        )
        assert not config.model.tp_sequence_parallel
        config.validate(world_size=4)

    @pytest.mark.parametrize("pp", [1, 2])
    def test_validation_for_evaluation_checks_the_seq_len_split_at_any_pp(self, pp):
        config = JobConfig(
            train=TrainConfig(seq_len=511),
            distributed=DistributedConfig(pp=pp, tp=2, dp_shard=1),
        )
        assert config.model.tp_sequence_parallel
        message = r"train.seq_len \(511\) must be divisible by tp \(2\)"
        with pytest.raises(ValueError, match=message):
            config.validate(world_size=2 * pp, training=False)

    def test_training_takes_a_seq_len_tp_does_not_divide_on_pipeline_stages(self):
        config = JobConfig(
            train=TrainConfig(seq_len=511),
            distributed=DistributedConfig(pp=2, tp=2, dp_shard=1),
        )
        assert config.model.tp_sequence_parallel
        config.validate(world_size=4)

    def test_validate_passes_for_valid_config(self):
        config = JobConfig()
        config.validate(world_size=1)

    def test_validate_moe_with_pp_rejected(self):
        config = JobConfig(
            model=ModelConfig(moe=MoEConfig(num_experts=8, top_k=2)),
            distributed=DistributedConfig(pp=2, dp_shard=1),
        )
        with pytest.raises(ValueError, match="MoE.*Pipeline Parallelism"):
            config.validate(world_size=2)

    def test_validate_moe_without_pp_passes(self):
        config = JobConfig(
            model=ModelConfig(moe=MoEConfig(num_experts=8, top_k=2)),
        )
        config.validate(world_size=1)

    def test_validate_moe_fp32_master_weights_on_one_gpu_rejected(self) -> None:
        config = JobConfig(
            model=ModelConfig(moe=MoEConfig(num_experts=8, top_k=2)),
            train=TrainConfig(fp32_master_weights=True),
        )
        with pytest.raises(ValueError, match="fp32_master_weights with an MoE model"):
            config.validate(world_size=1)

    def test_validate_moe_fp32_master_weights_under_fsdp2_passes(self) -> None:
        config = JobConfig(
            model=ModelConfig(moe=MoEConfig(num_experts=8, top_k=2)),
            train=TrainConfig(fp32_master_weights=True),
        )
        config.validate(world_size=2)

    @pytest.mark.parametrize(
        ("dim", "heads"),
        [(36, {"n_heads": 2}), (37, {"n_heads": 4, "head_dim_override": 8}), (100, {"n_heads": 2})],
        ids=["36", "37", "100"],
    )
    @pytest.mark.parametrize("training", [True, False], ids=["training", "evaluation"])
    def test_validate_moe_dim_grouped_gemm_cannot_take_in_bf16_rejected(
        self, dim, heads, training
    ) -> None:
        config = JobConfig(
            model=ModelConfig(dim=dim, moe=MoEConfig(num_experts=8, top_k=2), **heads)
        )
        message = (
            rf"^model.dim \({dim}\) must be a multiple of 8 when an MoE model's experts compute "
            r"in bf16 or fp16 \(train.compute_precision = 'bf16'\): they multiply through "
            r"torch._grouped_mm"
        )
        with pytest.raises(ValueError, match=message):
            config.validate(world_size=1, training=training)

    @pytest.mark.parametrize(
        ("distributed", "train"),
        [
            ({"dp_shard": -1}, {}),
            ({"dp_shard": 1, "ep": 2}, {}),
            ({"dp_shard": 1, "tp": 2}, {}),
            ({"dp_shard": -1}, {"fp32_master_weights": True}),
        ],
        ids=["fsdp", "ep", "tp", "fp32_master_weights"],
    )
    def test_validate_moe_dim_grouped_gemm_cannot_take_rejected_on_every_mesh(
        self, distributed, train
    ) -> None:
        config = JobConfig(
            model=ModelConfig(dim=36, n_heads=2, moe=MoEConfig(num_experts=8, top_k=2)),
            train=TrainConfig(**train),
            distributed=DistributedConfig(**distributed),
        )
        with pytest.raises(ValueError, match=r"^model.dim \(36\) must be a multiple of 8 "):
            config.validate(world_size=2)

    @pytest.mark.parametrize(
        ("dim", "num_experts", "precision"),
        [(36, 8, "fp32"), (36, 0, "bf16"), (40, 8, "bf16"), (8, 8, "bf16")],
        ids=["moe_fp32", "dense_bf16", "moe_bf16_dim_40", "moe_bf16_dim_8"],
    )
    def test_validate_moe_dims_and_dtypes_grouped_gemm_takes_pass(
        self, dim, num_experts, precision
    ) -> None:
        config = JobConfig(
            model=ModelConfig(dim=dim, n_heads=2, moe=MoEConfig(num_experts=num_experts, top_k=2)),
            train=TrainConfig(compute_precision=precision),
        )
        config.validate(world_size=1)
        config.validate(world_size=1, training=False)

    @pytest.mark.parametrize(
        ("train", "distributed", "world_size", "reason"),
        [
            ({"compute_precision": "fp8"}, {}, 1, "needs model.dim divisible by 16"),
            ({"fp32_master_weights": True}, {}, 1, "fp32_master_weights with an MoE model"),
            ({}, {"pp": 2, "dp_shard": 1}, 2, "MoE.*Pipeline Parallelism"),
        ],
        ids=["fp8", "fp32_master_weights_on_one_gpu", "pipeline"],
    )
    def test_validate_moe_dim_check_leaves_an_earlier_refusal_its_reason(
        self, train, distributed, world_size, reason
    ) -> None:
        config = JobConfig(
            model=ModelConfig(dim=36, n_heads=2, moe=MoEConfig(num_experts=8, top_k=2)),
            train=TrainConfig(**train),
            distributed=DistributedConfig(**distributed),
        )
        with pytest.raises(ValueError, match=reason):
            config.validate(world_size=world_size)

    def test_validate_mot_moe_dim_grouped_gemm_cannot_take_rejected(self) -> None:
        config = _vlm_job("mot", n_heads=2, num_experts=2)
        config.model.dim = 36
        with pytest.raises(ValueError, match=r"^model.dim \(36\) must be a multiple of 8 "):
            config.validate(world_size=1)

    def test_validate_moma_with_experts_keeps_its_reason_at_any_dim(self) -> None:
        config = _vlm_job("moma", n_heads=2, num_experts=2)
        config.model.dim = 36
        with pytest.raises(ValueError, match=r"MoMa \+ model.moe.num_experts > 0 is rejected"):
            config.validate(world_size=1)

    def test_validate_moma_at_a_dim_grouped_gemm_cannot_take_passes(self) -> None:
        config = _vlm_job("moma", n_heads=2)
        config.model.dim = 36
        config.train.compile_model = False
        config.validate(world_size=1)

    @pytest.mark.parametrize(("n_layers", "frequency"), [(1, 2), (3, 4)], ids=["1-2", "3-4"])
    def test_validate_moe_config_without_an_moe_layer_passes_at_any_dim(
        self, n_layers, frequency
    ) -> None:
        moe = MoEConfig(num_experts=8, top_k=2, frequency=frequency)
        config = JobConfig(model=ModelConfig(dim=36, n_heads=2, n_layers=n_layers, moe=moe))
        config.validate(world_size=1)

    def test_validate_a_plugin_model_with_experts_passes_at_any_dim(
        self, isolated_registry
    ) -> None:
        isolated_registry.register("model", "plugin_experts_model", lambda model_config: None)
        moe = MoEConfig(num_experts=8, top_k=2)
        config = JobConfig(
            model=ModelConfig(dim=36, n_heads=2, model_type="plugin_experts_model", moe=moe)
        )
        config.validate(world_size=1)

    @pytest.mark.parametrize(
        ("dim", "heads"),
        [(36, {"n_heads": 2}), (37, {"n_heads": 4, "head_dim_override": 8}), (100, {"n_heads": 2})],
        ids=["36", "37", "100"],
    )
    @pytest.mark.parametrize("training", [True, False], ids=["training", "evaluation"])
    def test_validate_latent_moe_passes_at_a_dim_the_standard_type_is_refused_at(
        self, dim, heads, training
    ) -> None:
        latent = MoEConfig(num_experts=8, top_k=2, type=LATENT_MOE_TYPE, latent_dim=32)
        config = JobConfig(model=ModelConfig(dim=dim, moe=latent, **heads))
        config.validate(world_size=1, training=training)
        standard = dataclasses.replace(latent, type=CORE_MOE_TYPE, latent_dim=0)
        config = JobConfig(model=ModelConfig(dim=dim, moe=standard, **heads))
        with pytest.raises(ValueError, match=rf"^model.dim \({dim}\) must be a multiple of 8 "):
            config.validate(world_size=1, training=training)

    def test_validate_an_moe_type_a_plugin_registers_passes_at_any_dim(
        self, isolated_registry
    ) -> None:
        isolated_registry.register("moe", "plugin_experts_layer", lambda model_config: None)
        moe = MoEConfig(num_experts=8, top_k=2, type="plugin_experts_layer")
        config = JobConfig(model=ModelConfig(dim=36, n_heads=2, moe=moe))
        config.validate(world_size=1)
        config.validate(world_size=1, training=False)

    @pytest.mark.parametrize("arch", [None, "joint_decoder", "cross_attention", "mot"])
    @pytest.mark.parametrize("router", ["sigmoid_topk", "softmax_topk"])
    @pytest.mark.parametrize("mode", list(ActivationCheckpointing))
    def test_validate_every_router_passes_with_every_ac_mode(self, arch, router, mode) -> None:
        """A checkpoint's recompute leaves the routers' state alone, so no pairing is refused."""
        config = _vlm_job(arch, num_experts=2)
        config.model.moe.router = router
        config.train.activation_checkpointing = mode
        config.validate(world_size=1)

    def test_validate_dense_with_pp_passes(self):
        config = JobConfig(
            model=ModelConfig(tie_embeddings=False),
            distributed=DistributedConfig(pp=2, dp_shard=1),
        )
        config.validate(world_size=2)

    def test_validate_packing_with_pp_passes(self):
        """doc_ids now rides the pipeline, so the dense-mask path supports both."""
        config = JobConfig(
            data=DataConfig(pack_sequences=True),
            distributed=DistributedConfig(pp=2, dp_shard=1),
        )
        config.validate(world_size=2)

    def test_validate_packing_with_pp_and_flex_passes(self):
        """Pipeline stages build their own BlockMask, so flex works under PP too."""
        config = JobConfig(
            model=ModelConfig(attention_backend="flex"),
            data=DataConfig(pack_sequences=True),
            distributed=DistributedConfig(pp=2, dp_shard=1),
        )
        config.validate(world_size=2)

    def test_validate_flex_with_pp_but_no_packing_passes(self):
        """Without packing there are no doc_ids to lose."""
        config = JobConfig(
            model=ModelConfig(attention_backend="flex"),
            distributed=DistributedConfig(pp=2, dp_shard=1),
        )
        config.validate(world_size=2)

    def test_packing_without_pp_passes(self):
        config = JobConfig(data=DataConfig(pack_sequences=True))
        config.validate(world_size=1)

    def test_pp_without_packing_passes(self):
        config = JobConfig(distributed=DistributedConfig(pp=2, dp_shard=1))
        config.validate(world_size=2)

    def test_pp_eval_steps_must_be_a_multiple_of_grad_accum_steps(self):
        def job(pp: int, steps: int, enabled: bool = True) -> JobConfig:
            return JobConfig(
                distributed=DistributedConfig(pp=pp, dp_shard=1),
                train=TrainConfig(grad_accum_steps=2),
                eval=EvalConfig(enabled=enabled, steps=steps, dataset_path="/data"),
            )

        with pytest.raises(ValueError, match=r"eval.steps \(3\) must be a multiple"):
            job(2, 3).validate(world_size=2)
        job(2, 4).validate(world_size=2)
        job(1, 3).validate(world_size=1)
        job(2, 3, enabled=False).validate(world_size=2)

    def test_validation_for_evaluation_takes_eval_steps_the_schedule_could_not_split(self):
        config = JobConfig(
            distributed=DistributedConfig(pp=2, dp_shard=1),
            train=TrainConfig(grad_accum_steps=4),
            eval=EvalConfig(enabled=True, steps=50, dataset_path="/data"),
        )
        config.validate(world_size=2, training=False)
        with pytest.raises(ValueError, match=r"eval.steps \(50\) must be a multiple"):
            config.validate(world_size=2)

    def test_flex_rejects_seq_len_below_block_size_at_construction(self):
        """Decidable from the config alone, so it fires in __post_init__."""
        with pytest.raises(ValueError, match="requires train.seq_len >= 128"):
            JobConfig(
                model=ModelConfig(attention_backend="flex"),
                train=TrainConfig(seq_len=64),
            )

    def test_flex_accepts_seq_len_at_block_size(self):
        config = JobConfig(
            model=ModelConfig(attention_backend="flex"),
            train=TrainConfig(seq_len=128),
        )
        config.validate(world_size=1)

    def test_sdpa_allows_short_seq_len(self):
        """The bound is a flex kernel limit, not a general one."""
        config = JobConfig(train=TrainConfig(seq_len=64))
        config.validate(world_size=1)

    def test_validate_vlm_seq_len_too_short(self):
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=64),
            adapter=AdapterConfig(),
            vlm=VLMConfig(max_text_len=512),
            train=TrainConfig(seq_len=100),
        )
        with pytest.raises(ValueError, match="train.seq_len.*insufficient for VLM"):
            config.validate(world_size=1)

    def test_several_images_per_document_rules(self):
        kwargs = dict(
            model=ModelConfig(max_seq_len=1024),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
        )
        JobConfig(vlm=VLMConfig(max_text_len=64), data=DataConfig(hf_max_images=2), **kwargs)
        JobConfig(
            vlm=VLMConfig(max_text_len=64),
            data=DataConfig(hf_max_images=3, pack_sequences=True),
            **kwargs,
        )
        with pytest.raises(ValueError, match="not text runs or"):
            JobConfig(data=DataConfig(hf_max_images=2))
        with pytest.raises(ValueError, match="requires vlm.arch='joint_decoder'"):
            JobConfig(
                vlm=VLMConfig.for_arch("cross_attention", max_text_len=64),
                data=DataConfig(hf_max_images=2),
                **kwargs,
            )
        with pytest.raises(ValueError, match="requires vlm.arch='joint_decoder'"):
            JobConfig(
                model=ModelConfig(max_seq_len=64),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig.for_arch("mot", max_text_len=64),
                data=DataConfig(hf_max_images=4),
            )
        for cap in (0, -1):
            with pytest.raises(ValueError, match="hf_max_images must be >= 1"):
                DataConfig(hf_max_images=cap)

    def test_the_image_cap_counts_against_the_context(self):
        """Three images of 16 tokens plus 64 text tokens is 112, over a context of 100."""
        kwargs = dict(
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
            vlm=VLMConfig(max_text_len=64),
        )
        JobConfig(model=ModelConfig(max_seq_len=100), data=DataConfig(hf_max_images=2), **kwargs)
        with pytest.raises(ValueError, match="max_seq_len.*insufficient for VLM"):
            JobConfig(
                model=ModelConfig(max_seq_len=100), data=DataConfig(hf_max_images=3), **kwargs
            )
        config = JobConfig(
            model=ModelConfig(max_seq_len=128),
            data=DataConfig(hf_max_images=3),
            train=TrainConfig(seq_len=100),
            **kwargs,
        )
        with pytest.raises(ValueError, match="train.seq_len.*insufficient for VLM"):
            config.validate(world_size=1)

    def test_vlm_packing_requires_joint_decoder_and_no_video(self):
        kwargs = dict(
            model=ModelConfig(max_seq_len=1024),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
            data=DataConfig(pack_sequences=True),
        )
        JobConfig(vlm=VLMConfig(max_text_len=64), **kwargs)
        with pytest.raises(ValueError, match="requires vlm.arch='joint_decoder'"):
            JobConfig(vlm=VLMConfig.for_arch("cross_attention", max_text_len=64), **kwargs)

    def test_vlm_packing_is_refused_alongside_a_video_section(self):
        from kempnerforge.config.video import VideoConfig

        with pytest.raises(ValueError, match=r"not supported with \[video\]"):
            JobConfig(
                model=ModelConfig(max_seq_len=1024),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig(max_text_len=64),
                data=DataConfig(pack_sequences=True),
                video=VideoConfig(max_frames=2, min_frames=1, frame_size=16),
            )

    def test_vlm_packing_is_refused_with_fp8(self):
        with pytest.raises(ValueError, match="does not support train.compute_precision='fp8'"):
            JobConfig(
                model=ModelConfig(max_seq_len=1024),
                train=TrainConfig(seq_len=512, compute_precision="fp8"),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig(max_text_len=64),
                data=DataConfig(pack_sequences=True),
            )

    @pytest.mark.parametrize("pack", [False, True])
    def test_several_images_per_document_are_refused_with_fp8(self, pack):
        with pytest.raises(ValueError, match="hf_max_images != 1 is not supported with train"):
            JobConfig(
                model=ModelConfig(max_seq_len=1024),
                train=TrainConfig(seq_len=512, compute_precision="fp8"),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig(max_text_len=64),
                data=DataConfig(hf_max_images=2, pack_sequences=pack),
            )

    @pytest.mark.parametrize("pack", [False, True])
    def test_several_images_per_document_are_refused_with_flash_attention(self, pack):
        def config(attention_backend: str) -> JobConfig:
            return JobConfig(
                model=ModelConfig(
                    max_seq_len=1024, sdpa_backend="flash", attention_backend=attention_backend
                ),
                train=TrainConfig(seq_len=512),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig(max_text_len=64),
                data=DataConfig(hf_max_images=2, pack_sequences=pack),
            )

        with pytest.raises(ValueError, match="hf_max_images != 1 is not supported with model"):
            config("sdpa")
        config("flex")

    @pytest.mark.parametrize("attention_backend", ["sdpa", "flex"])
    def test_packed_sequences_are_refused_with_flash_attention_under_sdpa(self, attention_backend):
        """Packed rows mask their documents; flex expresses that as a block mask, not SDPA's."""

        def config(sdpa_backend: str, **data) -> JobConfig:
            return JobConfig(
                model=ModelConfig(
                    max_seq_len=1024, sdpa_backend=sdpa_backend, attention_backend=attention_backend
                ),
                train=TrainConfig(seq_len=512),
                data=DataConfig(pack_sequences=True, **data),
            )

        refused = config("flash", dataset_path="/some/data")
        if attention_backend == "sdpa":
            match = "sdpa_backend='flash' is not supported with data.pack_sequences"
            with pytest.raises(ValueError, match=match):
                refused.check_flash_attention_masks()
        else:
            refused.check_flash_attention_masks()
        config("flash").check_flash_attention_masks()
        config("auto", dataset_path="/some/data").check_flash_attention_masks()

    def test_a_cli_override_lifts_the_flash_refusal(self, tmp_path):
        """The check runs on the merged config, so the command line can correct the TOML."""
        path = tmp_path / "c.toml"
        path.write_text(
            '[model]\nsdpa_backend = "flash"\n[data]\npack_sequences = true\n'
            'dataset_path = "/some/data"\n'
        )
        with pytest.raises(ValueError, match="sdpa_backend='flash'"):
            load_config(str(path), cli_args=[]).check_flash_attention_masks()
        for override in ("--model.sdpa_backend=auto", "--data.pack_sequences=false"):
            load_config(str(path), cli_args=[override]).check_flash_attention_masks()

    @pytest.mark.parametrize("attention_backend", ["sdpa", "flex"])
    @pytest.mark.parametrize("arch", ["joint_decoder", "moma", "mot", "cross_attention"])
    def test_video_is_refused_with_flash_attention_where_frames_are_masked(
        self, arch, attention_backend
    ):
        """Joint-Decoder and MoMa mask padded frames in self-attention, under flex as well."""

        def config(sdpa_backend: str) -> JobConfig:
            return JobConfig(
                model=ModelConfig(
                    max_seq_len=1024, sdpa_backend=sdpa_backend, attention_backend=attention_backend
                ),
                train=TrainConfig(seq_len=512),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig.for_arch(arch, max_text_len=64),
                video=VideoConfig(data_root="/some/root"),
            )

        if arch in ("joint_decoder", "moma"):
            with pytest.raises(ValueError, match=rf"\[video\] on vlm.arch='{arch}'"):
                config("flash").check_flash_attention_masks()
        else:
            config("flash").check_flash_attention_masks()
        config("auto").check_flash_attention_masks()

    @pytest.mark.parametrize(
        ("built", "named", "refused"),
        [
            ("moma", "mot", True),
            ("mot", "moma", False),
            ("cross_attention", "joint_decoder", True),
            ("joint_decoder", "cross_attention", False),
        ],
    )
    def test_the_video_rule_follows_the_strategy_and_the_attention_built(
        self, built, named, refused
    ):
        """The arch field picks the strategy that masks frames; the class, the attention."""
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024, sdpa_backend="flash"),
            train=TrainConfig(seq_len=512),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
            vlm=VLMConfig.for_arch(built, max_text_len=64),
            video=VideoConfig(data_root="/some/root"),
        )
        assert config.vlm is not None
        config.vlm.arch = named
        if refused:
            with pytest.raises(ValueError, match=rf"\[video\] on vlm.arch='{named}'"):
                config.check_flash_attention_masks()
        else:
            config.check_flash_attention_masks()

    def test_a_run_without_a_vlm_masks_no_frames(self):
        assert not JobConfig().masks_frames_in_backend_attention()

    def test_vlm_packing_inherits_the_sequence_parallel_refusal(self):
        """Packed rows are indexed as plain tensors, which sequence parallelism cannot carry."""
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024),
            train=TrainConfig(seq_len=512),
            distributed=DistributedConfig(tp=2),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
            vlm=VLMConfig(max_text_len=64),
            data=DataConfig(pack_sequences=True),
        )
        assert config.model.tp_sequence_parallel
        with pytest.raises(ValueError, match="sequence parallelism on"):
            config.validate(world_size=2)

    def test_tiled_views_count_toward_the_vlm_budget(self):
        """3 × 3 crops plus the whole image are 10 views of 16 tokens: 160 + 64 text."""
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
            vlm=VLMConfig(max_text_len=64, tile_grid=3),
            train=TrainConfig(seq_len=200),
        )
        assert config.views_per_sample == 10
        with pytest.raises(ValueError, match=r"residual_image_tokens \(160\)"):
            config.validate(world_size=1)
        config.train.seq_len = 224
        config.validate(world_size=1)

    def test_the_video_tiling_refusal_precedes_the_budget_check(self):
        from kempnerforge.config.video import VideoConfig

        with pytest.raises(ValueError, match="leave vlm.tile_grid at 0"):
            JobConfig(
                model=ModelConfig(max_seq_len=64),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig(max_text_len=64, tile_grid=3),
                video=VideoConfig(max_frames=8, min_frames=1, frame_size=16),
            )

    def test_tiled_views_must_fit_max_seq_len_at_construction(self):
        with pytest.raises(ValueError, match=r"residual_image_tokens \(160\)"):
            JobConfig(
                model=ModelConfig(max_seq_len=200),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig(max_text_len=64, tile_grid=3),
            )

    def test_tiling_is_refused_alongside_a_video_section(self):
        from kempnerforge.config.video import VideoConfig

        with pytest.raises(ValueError, match="leave vlm.tile_grid at 0"):
            JobConfig(
                model=ModelConfig(max_seq_len=1024),
                vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
                adapter=AdapterConfig(),
                vlm=VLMConfig(max_text_len=64, tile_grid=2),
                video=VideoConfig(max_frames=2, min_frames=1, frame_size=16),
                train=TrainConfig(seq_len=512),
            ).validate(world_size=1)

    def test_views_per_sample_is_one_for_text_and_untiled_runs(self):
        assert JobConfig().views_per_sample == 1
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
            vlm=VLMConfig(max_text_len=64),
        )
        assert config.views_per_sample == 1

    @pytest.mark.parametrize("arch", ["joint_decoder", "moma", "mot", "cross_attention"])
    def test_validate_vlm_pp_rejected(self, arch):
        """Every arch is refused, since no pipeline stage holds the vision encoder or the
        adapter, and the error names the setting to change."""
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=64),
            adapter=AdapterConfig(),
            vlm=VLMConfig.for_arch(arch, max_text_len=512),
            train=TrainConfig(seq_len=600),
            distributed=DistributedConfig(pp=2, dp_shard=1),
        )
        with pytest.raises(ValueError) as excinfo:
            config.validate(world_size=2)
        assert str(excinfo.value) == (
            "A VLM run does not support pipeline parallelism (distributed.pp=2): each pipeline "
            "stage is built from [model] alone, so no stage holds the vision encoder or the "
            "adapter. Set distributed.pp = 1."
        )

    def test_validate_vlm_num_tokens_zero_defers(self):
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=0),
            adapter=AdapterConfig(),
            vlm=VLMConfig(max_text_len=512),
            train=TrainConfig(seq_len=64),
        )
        config.validate(world_size=1)

    def test_validate_vlm_plus_moe_supported(self):
        """VLM + MoE is supported: cross-check passes. Live-tested on
        CA + MoE under 2-GPU FSDP2 (CE 10.4 -> 4.5 over 8 steps). MoE
        lives in TransformerBlocks; CrossAttentionBlocks remain dense.
        """
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024, moe=MoEConfig(num_experts=4, top_k=2)),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=64),
            adapter=AdapterConfig(),
            vlm=VLMConfig(max_text_len=512),
            train=TrainConfig(seq_len=600),
        )
        config.validate(world_size=1)

    def test_a_rollback_depth_past_keep_last_n_is_refused(self):
        """Retention would remove the checkpoint the depth names; keeping every checkpoint, or
        never rolling back, leaves nothing to refuse."""
        rollbacks = TrainConfig(nan_max_rollbacks=1, nan_rollback_depth=3)
        with pytest.raises(ValueError, match="checkpoint.keep_last_n = 2 keeps only the newest 2"):
            JobConfig(train=rollbacks, checkpoint=CheckpointConfig(keep_last_n=2))
        JobConfig(train=rollbacks, checkpoint=CheckpointConfig(keep_last_n=3))
        JobConfig(train=rollbacks, checkpoint=CheckpointConfig(keep_last_n=0))
        JobConfig(
            train=TrainConfig(nan_rollback_depth=3), checkpoint=CheckpointConfig(keep_last_n=2)
        )

    def test_validate_refuses_a_keep_last_n_lowered_after_the_build(self):
        """``validate`` checks the rollback settings again, so a config changed after it was
        built is refused too."""
        config = JobConfig(
            train=TrainConfig(nan_max_rollbacks=1, nan_rollback_depth=3),
            checkpoint=CheckpointConfig(keep_last_n=3),
        )
        config.validate(world_size=1)
        config.checkpoint.keep_last_n = 2
        with pytest.raises(ValueError, match="checkpoint.keep_last_n = 2 keeps only the newest 2"):
            config.validate(world_size=1)

    def test_rollbacks_with_a_vlm_freeze_schedule_are_refused(self):
        from kempnerforge.config.vlm import FreezeSpec, FreezeStage

        stage = FreezeStage(start_step=10, specs=(FreezeSpec("adapter"),))
        sections = {
            "vision_encoder": VisionEncoderConfig(type="random", num_tokens=16),
            "vlm": VLMConfig(max_text_len=64, freeze_schedule=[stage]),
        }
        with pytest.raises(ValueError, match="not supported with vlm.freeze_schedule"):
            JobConfig(train=TrainConfig(nan_max_rollbacks=1), **sections)
        JobConfig(train=TrainConfig(), **sections)

    @pytest.mark.parametrize("experts", [1, 4])
    def test_validate_moma_refuses_moe_experts(self, experts):
        """MoMa sets its expert counts in ``vlm.moma_experts_per_modality``, so validate
        refuses ``moe.num_experts`` above 0 and takes the default 0."""
        _vlm_job("moma").validate(world_size=1)
        refusal = r"^MoMa \+ model\.moe\.num_experts > 0 is rejected\. MoMa derives expert"
        with pytest.raises(ValueError, match=refusal):
            _vlm_job("moma", num_experts=experts).validate(world_size=1)

    def test_moma_refuses_another_moe_type(self):
        """MoMa builds its experts without the ``moe`` registry, so a MoMa job refuses any
        ``model.moe.type`` but the core one when it is built and again in ``validate``. A
        dense job of another arch checks no MoE field."""
        refusal = (
            r"^model\.moe\.type = 'kf_moe' is not supported with vlm\.arch='moma': MoMa builds "
            r"its expert groups from vlm\.moma_experts_per_modality and never looks "
            r"model\.moe\.type up"
        )
        with pytest.raises(ValueError, match=refusal):
            _vlm_job("moma", moe_type="kf_moe")
        job = _vlm_job("moma")
        job.model.moe.type = "kf_moe"
        with pytest.raises(ValueError, match=refusal):
            job.validate(world_size=1)
        _vlm_job("mot", moe_type="kf_moe").validate(world_size=1)

    def test_moma_refuses_the_latent_type(self):
        refusal = r"^model\.moe\.type = 'latent' is not supported with vlm\.arch='moma': "
        with pytest.raises(ValueError, match=refusal):
            _vlm_job("moma", moe_type=LATENT_MOE_TYPE)


def _vlm_job(
    arch: str | None,
    *,
    tp: int = 1,
    ep: int = 1,
    pp: int = 1,
    n_heads: int = 4,
    num_experts: int = 0,
    moe_type: str = CORE_MOE_TYPE,
    tie_embeddings: bool = False,
) -> JobConfig:
    """A small job on ``tp * ep * pp`` ranks, text-only when ``arch`` is None, that is
    otherwise valid, so the only check it can fail is the one a test sets up.

    Cross-attention gets a block on every layer: the default cadence of 4 would give these
    2 layers none, a model that runs like a text-only one.
    """
    vlm_sections = {}
    if arch is not None:
        arch_fields = {"cross_attention_every_n_layers": 1} if arch == "cross_attention" else {}
        vlm_sections = {
            "vision_encoder": VisionEncoderConfig(type="random", num_tokens=8),
            "adapter": AdapterConfig(),
            "vlm": VLMConfig.for_arch(arch, max_text_len=32, **arch_fields),
        }
    return JobConfig(
        model=ModelConfig(
            dim=16 * n_heads,
            n_layers=2,
            n_heads=n_heads,
            vocab_size=256,
            max_seq_len=128,
            moe=MoEConfig(num_experts=num_experts, top_k=1, type=moe_type),
            tie_embeddings=tie_embeddings,
        ),
        train=TrainConfig(seq_len=64),
        distributed=DistributedConfig(dp_shard=1, tp=tp, ep=ep, pp=pp),
        **vlm_sections,
    )


class TestVLMParallelismSupport:
    """``JobConfig.validate`` rejects the VLM jobs that tensor or expert parallelism cannot
    run, and names the arch ahead of the generic head and expert-count checks."""

    @pytest.mark.parametrize(
        ("arch", "reason"),
        [
            pytest.param("mot", "MoTBlock renames the attention modules", id="mot"),
            pytest.param("joint_decoder", "mixed torch.Tensor and DTensor", id="joint_decoder"),
            pytest.param("moma", "mixed torch.Tensor and DTensor", id="moma"),
            pytest.param("cross_attention", "have no sequence-parallel plan", id="cross_attention"),
        ],
    )
    def test_tensor_parallel_rejected(self, arch, reason):
        """A dense model with untied embeddings runs tensor parallelism with sequence
        parallelism, whose first forward no VLM arch survives."""
        match = (
            rf"vlm.arch='{arch}' does not support tensor parallelism.*\(distributed.tp=2\)"
            rf".*{reason}.*tp = 1"
        )
        with pytest.raises(ValueError, match=match):
            _vlm_job(arch, tp=2).validate(world_size=2)

    @pytest.mark.parametrize(
        ("arch", "ways"),
        [
            pytest.param(
                "joint_decoder", "an MoE model or tied embeddings give", id="joint_decoder"
            ),
            pytest.param(
                "cross_attention", "an MoE model or tied embeddings give", id="cross_attention"
            ),
            pytest.param("moma", r"tied embeddings give \(MoMa keeps", id="moma"),
        ],
    )
    def test_sequence_parallel_error_names_the_ways_to_turn_it_off(self, arch, ways):
        """MoMa keeps ``model.moe.num_experts = 0``, so tied embeddings are its only way."""
        match = rf"only with sequence parallelism off, which {ways}"
        with pytest.raises(ValueError, match=match):
            _vlm_job(arch, tp=2).validate(world_size=2)

    @pytest.mark.parametrize(
        ("num_experts", "tie_embeddings"),
        [pytest.param(2, False, id="moe"), pytest.param(0, True, id="tied")],
    )
    def test_mot_tensor_parallel_rejected_without_sequence_parallelism(
        self, num_experts, tie_embeddings
    ):
        """MoE or tied embeddings turn sequence parallelism off, so a MoT run starts, but the
        plan shards none of its parameters."""
        job = _vlm_job("mot", tp=2, num_experts=num_experts, tie_embeddings=tie_embeddings)
        with pytest.raises(ValueError, match=r"vlm.arch='mot' does not support tensor"):
            job.validate(world_size=2)

    @pytest.mark.parametrize(
        ("arch", "num_experts", "tie_embeddings"),
        [
            pytest.param("joint_decoder", 2, False, id="joint_decoder-moe"),
            pytest.param("joint_decoder", 0, True, id="joint_decoder-tied"),
            pytest.param("cross_attention", 2, False, id="cross_attention-moe"),
            pytest.param("cross_attention", 0, True, id="cross_attention-tied"),
            pytest.param("moma", 0, True, id="moma-tied"),
        ],
    )
    def test_tensor_parallel_without_sequence_parallelism_validates(
        self, arch, num_experts, tie_embeddings
    ):
        """With sequence parallelism off these train and match an unsharded copy: the plan
        shards the transformer blocks, the cross-attention blocks and MoMa's experts, while
        MoE experts stay whole on every rank."""
        job = _vlm_job(arch, tp=2, num_experts=num_experts, tie_embeddings=tie_embeddings)
        job.validate(world_size=2)

    def test_a_pipeline_parallel_vlm_gets_the_pipeline_error_under_tensor_parallelism(self):
        """Pipeline stages run tensor parallelism without sequence parallelism, so a dense VLM
        with pp > 1 reaches the VLM + pipeline-parallel error, not the sequence-parallel one."""
        with pytest.raises(ValueError, match=r"A VLM run does not support pipeline parallelism"):
            _vlm_job("joint_decoder", tp=2, pp=2).validate(world_size=4)

    def test_an_arch_assigned_after_construction_is_refused_before_the_arch_checks(self):
        """The arch field must name the config's class, as when the class was built, so
        validate refuses another arch assigned to it before a check reads either."""
        job = _vlm_job("moma", ep=2)
        assert job.vlm is not None
        job.vlm.arch = "joint_decoder"
        message = "vlm.arch='joint_decoder' does not match MoMaConfig.arch ('moma')"
        with pytest.raises(ValueError, match=re.escape(message)):
            job.validate(world_size=2)

    @pytest.mark.parametrize("arch", ["mot", "joint_decoder", "moma", "cross_attention"])
    def test_tensor_parallel_reason_precedes_head_divisibility(self, arch):
        """6 heads do not split over tp = 4, but the arch's reason comes first."""
        job = _vlm_job(arch, tp=4, n_heads=6)
        with pytest.raises(ValueError, match=rf"vlm.arch='{arch}' does not support tensor"):
            job.validate(world_size=4)

    @pytest.mark.parametrize(
        ("arch", "reason"),
        [
            pytest.param("mot", "expects layer.attention and layer.mlp", id="mot"),
            pytest.param("moma", "partitions MoEMLP experts only", id="moma"),
        ],
    )
    @pytest.mark.parametrize("num_experts", [0, 2, 3])
    def test_expert_parallel_rejected(self, arch, reason, num_experts):
        """0 experts would fail the MoE check, 3 the divisibility check by ep = 2, and any
        count above 0 MoMa's own moe.num_experts check; the arch's reason comes first."""
        match = (
            rf"vlm.arch='{arch}' does not support expert parallelism \(distributed.ep=2\)"
            rf".*{reason}.*ep = 1"
        )
        with pytest.raises(ValueError, match=match):
            _vlm_job(arch, ep=2, num_experts=num_experts).validate(world_size=2)

    def test_moe_pipeline_error_offers_mot_only_fsdp(self):
        """MoT runs neither tensor nor expert parallelism, so the MoE + PP error offers it FSDP
        alone, and still offers all three to a text MoE model."""
        with pytest.raises(ValueError, match=r"Use FSDP instead; MoT runs neither TP nor EP"):
            _vlm_job("mot", pp=2, num_experts=2).validate(world_size=2)
        with pytest.raises(ValueError, match=r"Use FSDP, TP, or EP instead"):
            _vlm_job(None, pp=2, num_experts=2).validate(world_size=2)

    @pytest.mark.parametrize(
        ("arch", "tp", "ep", "num_experts"),
        [
            pytest.param(None, 2, 1, 0, id="text-tp"),
            pytest.param("joint_decoder", 1, 2, 2, id="joint_decoder-moe-ep"),
            pytest.param("cross_attention", 1, 2, 2, id="cross_attention-moe-ep"),
            pytest.param("mot", 1, 1, 2, id="mot-moe"),
            pytest.param("moma", 1, 1, 0, id="moma"),
        ],
    )
    def test_other_combinations_still_validate(self, arch, tp, ep, num_experts):
        """The guards stop at what fails: a dense text model still passes under tensor
        parallelism with sequence parallelism on, joint_decoder and cross-attention MoE under
        expert parallelism, and MoT MoE and MoMa without either."""
        _vlm_job(arch, tp=tp, ep=ep, num_experts=num_experts).validate(world_size=tp * ep)


class TestCrossAttentionUnderTensorParallelism:
    """Tensor parallelism splits each cross-attention block's heads and its MLP's hidden dim
    across the ``tp`` ranks, so ``JobConfig.validate`` asks both head counts, as
    ``resolved_heads`` gives them, and ``model.computed_ffn_hidden_dim`` to divide by ``tp``. A
    head count left at 0 takes ``model.n_heads`` (heads) or the resolved heads (key/value
    heads), never ``model.n_kv_heads``."""

    @staticmethod
    def _job(
        ca_heads: int = 0, ca_kv_heads: int = 0, tp: int = 4, **model: int | bool | MoEConfig
    ) -> JobConfig:
        """A cross-attention job on ``tp`` ranks with these cross-attention head counts; the
        model has 8 heads, 4 KV heads and tied embeddings unless ``model`` overrides them."""
        settings = {"dim": 128, "n_heads": 8, "n_kv_heads": 4, "tie_embeddings": True, **model}
        return JobConfig(
            model=ModelConfig(n_layers=2, vocab_size=256, max_seq_len=128, **settings),
            train=TrainConfig(seq_len=64),
            distributed=DistributedConfig(dp_shard=1, tp=tp),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=8),
            adapter=AdapterConfig(),
            vlm=VLMConfig.for_arch(
                "cross_attention",
                max_text_len=32,
                cross_attention_every_n_layers=1,
                cross_attention_n_heads=ca_heads,
                cross_attention_n_kv_heads=ca_kv_heads,
            ),
        )

    @pytest.mark.parametrize(
        ("n_heads", "n_kv_heads", "message"),
        [
            pytest.param(0, 2, r"vlm.cross_attention_n_kv_heads \(2\)", id="kv-heads"),
            pytest.param(6, 0, r"vlm.cross_attention_n_heads \(6\)", id="heads"),
            pytest.param(6, 2, r"vlm.cross_attention_n_heads \(6\)", id="heads-first"),
        ],
    )
    def test_heads_that_do_not_split_over_tp_are_refused(self, n_heads, n_kv_heads, message):
        with pytest.raises(ValueError, match=rf"^{message} must be divisible by tp \(4\)$"):
            self._job(n_heads, n_kv_heads).validate(world_size=4)

    @pytest.mark.parametrize(
        ("n_heads", "n_kv_heads"),
        [
            pytest.param(0, 0, id="defaults"),
            pytest.param(0, 4, id="kv-heads"),
            pytest.param(4, 0, id="heads"),
            pytest.param(8, 4, id="both"),
        ],
    )
    def test_heads_that_split_over_tp_validate(self, n_heads, n_kv_heads):
        self._job(n_heads, n_kv_heads).validate(world_size=4)

    @pytest.mark.parametrize(
        ("tp", "model", "width"),
        [
            pytest.param(
                4,
                {"ffn_hidden_dim": 198, "moe": MoEConfig(num_experts=4), "tie_embeddings": False},
                "198",
                id="set-moe",
            ),
            pytest.param(
                3,
                {"dim": 96, "n_heads": 6, "n_kv_heads": 6},
                "256, derived from model.dim",
                id="derived",
            ),
        ],
    )
    def test_an_mlp_hidden_dim_that_does_not_split_over_tp_is_refused(self, tp, model, width):
        """With MoE the cross-attention blocks hold the model's only dense MLPs; without this
        check such a split fails in the first forward."""
        message = (
            rf"^model.ffn_hidden_dim \({width}\) must be divisible by tp \({tp}\): tensor "
            r"parallelism splits the hidden dim of each cross-attention block's MLP"
        )
        with pytest.raises(ValueError, match=message):
            self._job(tp=tp, **model).validate(world_size=tp)

    def test_an_mlp_hidden_dim_that_splits_over_tp_validates(self):
        self._job(ffn_hidden_dim=200, moe=MoEConfig(num_experts=4), tie_embeddings=False).validate(
            world_size=4
        )


class TestMoMaUnderTensorParallelism:
    """Tensor parallelism splits every MoMa expert's hidden dim across the ``tp`` ranks, so
    ``JobConfig.validate`` asks ``model.computed_expert_ffn_hidden_dim`` to divide by ``tp``.
    That width is a multiple of 16, so only a ``tp`` such as 3 or 6 can fail it."""

    @staticmethod
    def _job(tp: int, **model: int | float | MoEConfig) -> JobConfig:
        """A MoMa job on ``tp`` ranks with tied embeddings and 6 heads, which split over 2, 3
        and 6 ranks; ``model`` sets the FFN fields."""
        return JobConfig(
            model=ModelConfig(
                dim=96,
                n_layers=2,
                n_heads=6,
                vocab_size=256,
                max_seq_len=128,
                tie_embeddings=True,
                **model,
            ),
            train=TrainConfig(seq_len=64),
            distributed=DistributedConfig(dp_shard=1, tp=tp),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=8),
            adapter=AdapterConfig(),
            vlm=VLMConfig.for_arch("moma", max_text_len=32),
        )

    @pytest.mark.parametrize(
        ("tp", "model", "width"),
        [
            pytest.param(3, {}, 256, id="derived"),
            pytest.param(
                6,
                {"ffn_hidden_dim": 160, "moe": MoEConfig(expert_ffn_multiplier=0.5)},
                80,
                id="set",
            ),
        ],
    )
    def test_an_expert_hidden_dim_that_does_not_split_over_tp_is_refused(self, tp, model, width):
        """Without this check the experts' row-parallel ``down_proj`` would get uneven shards
        and fail in the first forward."""
        message = (
            rf"^model.computed_expert_ffn_hidden_dim \({width}\) must be divisible by tp "
            rf"\({tp}\): tensor parallelism splits the hidden dim of each MoMa expert"
        )
        with pytest.raises(ValueError, match=message):
            self._job(tp, **model).validate(world_size=tp)

    @pytest.mark.parametrize(
        ("tp", "model"),
        [
            pytest.param(2, {}, id="derived"),
            pytest.param(3, {"ffn_hidden_dim": 200}, id="200-rounds-to-192"),
        ],
    )
    def test_an_expert_hidden_dim_that_splits_over_tp_validates(self, tp, model):
        """The check reads the expert width, so an FFN width of 200, which 3 does not
        divide, passes at tp = 3: its experts are 192 wide."""
        self._job(tp, **model).validate(world_size=tp)


class TestFlexSdpaBackendWarning:
    """Under ``attention_backend="flex"`` only a forward given a ``BlockMask`` runs
    FlexAttention, and every other forward runs exactly as under
    ``attention_backend="sdpa"``, so the warning names the forwards that ignore
    ``sdpa_backend`` instead of calling it ignored.

    ``kempnerforge.metrics.logger._configure_root`` sets ``propagate = False``
    on the ``kempnerforge`` logger, which blocks pytest's caplog (attached at
    the python root). Re-enable propagation around each test so caplog can see
    records from ``kempnerforge.config.model``. Without this the tests pass in
    isolation and fail once any earlier test has configured logging.
    """

    def setup_method(self):
        self._kf_logger = logging.getLogger("kempnerforge")
        self._old_propagate = self._kf_logger.propagate
        self._kf_logger.propagate = True

    def teardown_method(self):
        self._kf_logger.propagate = self._old_propagate

    @staticmethod
    def _messages(caplog, **overrides) -> list[str]:
        with caplog.at_level(logging.WARNING, logger="kempnerforge.config.model"):
            ModelConfig(**overrides)
        return [r.getMessage() for r in caplog.records if r.name == "kempnerforge.config.model"]

    def test_warning_names_the_forwards_that_ignore_sdpa_backend(self, caplog):
        assert self._messages(caplog, attention_backend="flex", sdpa_backend="math") == [
            "With attention_backend='flex', only a forward given a BlockMask (document or "
            "attention-group ids, or a sliding window shorter than a sequence of at least 128 "
            "tokens, without a key padding mask) runs FlexAttention, which ignores "
            "sdpa_backend='math'. Every other forward runs exactly as with "
            "attention_backend='sdpa', and sdpa_backend applies to it as it does there."
        ]

    @pytest.mark.parametrize(
        ("attention_backend", "sdpa_backend"), [("sdpa", "flash"), ("flex", "auto")]
    )
    def test_silent_unless_both_are_set(self, caplog, attention_backend, sdpa_backend):
        overrides = {"attention_backend": attention_backend, "sdpa_backend": sdpa_backend}
        assert self._messages(caplog, **overrides) == []


class TestHfEncoderOverrideWarning:
    """HF-backed encoders probe feature_dim / num_tokens from the loaded
    model. Non-zero TOML values override the probe at build time and
    silently desync from the actual model, so ``JobConfig.__post_init__``
    logs a warning.

    ``kempnerforge.metrics.logger._configure_root`` sets
    ``propagate = False`` on the ``kempnerforge`` logger, which blocks
    pytest's caplog (attached at the python root). We temporarily
    re-enable propagation in setup/teardown so caplog can observe the
    records from ``kempnerforge.config.job``.
    """

    def setup_method(self):
        import logging

        self._kf_logger = logging.getLogger("kempnerforge")
        self._old_propagate = self._kf_logger.propagate
        self._kf_logger.propagate = True

    def teardown_method(self):
        self._kf_logger.propagate = self._old_propagate

    def _vlm_config_with(self, *, type: str, feature_dim: int = 0, num_tokens: int = 0):
        return JobConfig(
            model=ModelConfig(max_seq_len=2304),
            vision_encoder=VisionEncoderConfig(
                type=type, feature_dim=feature_dim, num_tokens=num_tokens
            ),
            adapter=AdapterConfig(),
            vlm=VLMConfig(max_text_len=2048),
        )

    def test_warns_when_siglip2_paired_with_num_tokens(self, caplog):
        with caplog.at_level("WARNING", logger="kempnerforge.config.job"):
            self._vlm_config_with(type="siglip2", num_tokens=196)
        assert any(
            "siglip2" in r.getMessage() and "num_tokens=196" in r.getMessage()
            for r in caplog.records
        )

    def test_warns_when_clip_paired_with_feature_dim(self, caplog):
        """The warning also says when feature_dim is needed, which the build's
        error for a model config without hidden_size asks for."""
        with caplog.at_level("WARNING", logger="kempnerforge.config.job"):
            self._vlm_config_with(type="clip", feature_dim=768)
        assert any(
            "clip" in r.getMessage()
            and "feature_dim=768" in r.getMessage()
            and "feature_dim is needed only for a model whose config has no hidden_size"
            in r.getMessage()
            for r in caplog.records
        )

    def test_warns_with_both_overrides(self, caplog):
        with caplog.at_level("WARNING", logger="kempnerforge.config.job"):
            self._vlm_config_with(type="siglip2", feature_dim=768, num_tokens=196)
        matches = [r.getMessage() for r in caplog.records if "siglip2" in r.getMessage()]
        assert len(matches) == 1
        assert "feature_dim=768" in matches[0]
        assert "num_tokens=196" in matches[0]

    def test_no_warning_for_hf_with_zero_overrides(self, caplog):
        """The documented path: HF type + both knobs at 0. No warning."""
        with caplog.at_level("WARNING", logger="kempnerforge.config.job"):
            self._vlm_config_with(type="siglip2")
        assert not any("siglip2" in r.getMessage() for r in caplog.records)

    def test_no_warning_for_random_with_overrides(self, caplog):
        """The 'random' stub has no model to probe; user-supplied values
        ARE the actual values. No warning regardless of non-zero values."""
        with caplog.at_level("WARNING", logger="kempnerforge.config.job"):
            self._vlm_config_with(type="random", feature_dim=384, num_tokens=64)
        assert not any("random" in r.getMessage() for r in caplog.records)


class TestTomlLoading:
    def test_load_debug_toml(self):
        config = load_config("configs/train/debug.toml", cli_args=[])
        assert config.model.dim == 256
        assert config.model.n_layers == 4
        assert config.train.max_steps == 100
        assert config.train.compile_model is False

    def test_load_7b_toml(self):
        config = load_config("configs/train/7b.toml", cli_args=[])
        assert config.model.dim == 4096
        assert config.model.n_kv_heads == 8
        assert config.train.compile_model is True
        assert config.train.activation_checkpointing == ActivationCheckpointing.full
        assert config.checkpoint.async_mode == AsyncCheckpointMode.async_pinned

    def test_enum_from_toml(self):
        config = load_config("configs/train/7b.toml", cli_args=[])
        assert config.scheduler.name == SchedulerType.cosine
        assert isinstance(config.scheduler.name, SchedulerType)

    @pytest.mark.parametrize(
        "config_path",
        sorted(str(p) for p in Path("configs").rglob("*.toml")),
        ids=lambda p: str(p).replace("configs/", "").replace("/", ":"),
    )
    def test_shipped_config_loads(self, config_path):
        """Every TOML under configs/ must load.

        `configs/model/moe_small.toml` shipped without its `[model]` section
        header and was unloadable from the day it was added, because no test
        exercised the shipped presets. This sweeps all of them so the next one
        cannot ship broken. Load only -- `validate()` needs a world size and is
        covered separately.
        """
        config = load_config(config_path, cli_args=[])
        assert config.model.dim > 0, f"{config_path} loaded but has no model dim"

    def test_missing_toml_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent.toml", cli_args=[])

    def test_toml_with_typo_raises(self, tmp_path):
        bad_toml = tmp_path / "bad.toml"
        bad_toml.write_text("[modell]\ndim = 512\n")
        with pytest.raises(ValueError, match="Unknown config keys.*modell"):
            load_config(str(bad_toml), cli_args=[])

    def test_toml_field_typo_raises(self, tmp_path):
        bad_toml = tmp_path / "bad.toml"
        bad_toml.write_text("[model]\ndimm = 512\n")
        with pytest.raises(ValueError, match="Unknown config keys.*dimm"):
            load_config(str(bad_toml), cli_args=[])

    def test_vlm_freeze_list_instantiates_specs(self, tmp_path):
        """``VLMConfig.freeze`` is ``list[FreezeSpec]``; the loader must turn
        each TOML table into a ``FreezeSpec``, and the parallel
        [vision_encoder] / [adapter] / [vlm] tables must all land. The entries
        differ from the field default, so a no-op loader fails here."""
        toml = tmp_path / "vlm.toml"
        toml.write_text(
            """
[model]
dim = 64
n_layers = 2
n_heads = 4
n_kv_heads = 4
vocab_size = 256
max_seq_len = 96

[train]
seq_len = 96
batch_size = 2

[vision_encoder]
type = "random"
num_tokens = 16

[adapter]
type = "mlp_2layer"

[vlm]
arch = "joint_decoder"
max_text_len = 64
freeze = [
    {module = "adapter", frozen = true},
    {module = "transformer", frozen = false},
]
"""
        )
        config = load_config(str(toml), cli_args=[])
        assert config.is_vlm is True
        assert config.vision_encoder is not None
        assert config.vision_encoder.type == "random"
        assert config.adapter is not None
        assert config.adapter.type == "mlp_2layer"
        assert config.vlm is not None
        assert [(f.module, f.frozen) for f in config.vlm.freeze] == [
            ("adapter", True),
            ("transformer", False),
        ]
        config.validate(world_size=1)

    def test_vlm_freeze_schedule_loads_variadic_tuple(self, tmp_path):
        """``FreezeStage.specs`` is ``tuple[FreezeSpec, ...]``; the loader's
        variadic-tuple path must instantiate each spec dict via
        ``_instantiate_from_dict`` so ``FreezeSpec.__post_init__`` runs."""
        toml = tmp_path / "vlm.toml"
        toml.write_text(
            """
[model]
dim = 64
n_layers = 2
n_heads = 4
n_kv_heads = 4
vocab_size = 256
max_seq_len = 96

[vision_encoder]
type = "random"
num_tokens = 16

[vlm]
arch = "joint_decoder"
max_text_len = 64
freeze = [{module = "vision_encoder", frozen = true}]
freeze_schedule = [
    {start_step = 5, specs = [{module = "adapter", frozen = true}]},
    {start_step = 10, specs = [{module = "adapter", frozen = false}]},
]
"""
        )
        config = load_config(str(toml), cli_args=[])
        assert config.vlm is not None
        sched = config.vlm.freeze_schedule
        assert len(sched) == 2
        assert sched[0].start_step == 5
        assert sched[0].specs[0].module == "adapter"
        assert sched[0].specs[0].frozen is True
        assert sched[1].specs[0].frozen is False

    def test_vlm_unknown_arch_in_toml_raises_value_error(self, tmp_path):
        toml = tmp_path / "vlm_unknown.toml"
        toml.write_text(
            """
[vision_encoder]
type = "random"
num_tokens = 16

[vlm]
arch = "bogus_arch"
max_text_len = 32
"""
        )
        with pytest.raises(ValueError, match="Unknown vlm.arch"):
            load_config(str(toml), cli_args=[])

    def test_vlm_unknown_field_raises_with_valid_keys(self, tmp_path):
        """``_instantiate_from_dict`` rejects unknown keys with the list of
        valid fields so the user can fix typos."""
        toml = tmp_path / "vlm_typo.toml"
        toml.write_text(
            """
[vision_encoder]
type = "random"
num_tokens = 16

[vlm]
arch = "joint_decoder"
max_text_len = 32
not_a_real_field = 99
"""
        )
        with pytest.raises(ValueError, match="not_a_real_field"):
            load_config(str(toml), cli_args=[])


class TestCliOverrides:
    def test_int_override(self):
        config = load_config(cli_args=["--model.dim=512"])
        assert config.model.dim == 512

    def test_float_override(self):
        config = load_config(cli_args=["--optimizer.lr=1e-4"])
        assert config.optimizer.lr == 1e-4

    def test_bool_override(self):
        config = load_config(cli_args=["--train.compile_model=false"])
        assert config.train.compile_model is False

    def test_string_override(self):
        config = load_config(cli_args=["--checkpoint.load_path=/my/path"])
        assert config.checkpoint.load_path == "/my/path"

    def test_list_override(self):
        config = load_config(cli_args=["--optimizer.betas=[0.8,0.99]"])
        assert config.optimizer.betas == (0.8, 0.99)

    def test_enum_override(self):
        config = load_config(cli_args=["--checkpoint.async_mode=async"])
        assert config.checkpoint.async_mode == AsyncCheckpointMode.async_

    def test_none_default_field_override(self):
        config = load_config(cli_args=["--model.n_kv_heads=4"])
        assert config.model.n_kv_heads == 4

    def test_literal_field_override(self):
        config = load_config(cli_args=["--checkpoint.export_dtype=float32"])
        assert config.checkpoint.export_dtype == "float32"

    def test_literal_rejects_invalid_value(self):
        with pytest.raises(ValueError, match="not in allowed Literal"):
            load_config(cli_args=["--checkpoint.export_dtype=float16"])

    def test_typo_key_raises(self):
        with pytest.raises(ValueError, match="Unknown config keys"):
            load_config(cli_args=["--model.dimm=512"])

    def test_toml_then_cli_override(self):
        config = load_config(
            "configs/train/debug.toml",
            cli_args=["--model.dim=512", "--train.max_steps=50"],
        )
        assert config.model.dim == 512
        assert config.train.max_steps == 50
        assert config.model.n_layers == 4


_SHELL_OPERATORS = frozenset("|&;<>()")


def _fenced_commands(markdown: str) -> list[str]:
    """The commands in the fenced blocks of ``markdown``, each joined across backslash
    continuations and across the lines of a quoted value."""
    commands = []
    fence, command = None, ""
    for line in markdown.splitlines():
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~") and (fence is None or marker == fence):
            fence, command = (marker if fence is None else None), ""
            continue
        if fence is None:
            continue
        command += line
        if command.endswith("\\"):
            command = command[:-1] + " "
            continue
        try:
            shlex.split(command, comments=True)
        except ValueError:
            command += "\n"
            continue
        commands.append(command)
        command = ""
    return commands


def _space_separated_overrides(markdown: str) -> list[str]:
    """The fenced commands in ``markdown`` that pass the value of a dotted override, or of a
    top-level key such as plugins, as the argument after it.

    A bare section name is not checked, since other tools' flags share those names
    (``--checkpoint`` of scripts/eval_harness.py).
    """
    hints = typing.get_type_hints(JobConfig)
    names = {field.name for field in dataclasses.fields(JobConfig)}
    sections = {
        name
        for name in names
        if any(dataclasses.is_dataclass(t) for t in (hints[name], *typing.get_args(hints[name])))
    }
    found = []
    for command in _fenced_commands(markdown):
        lexer = shlex.shlex(
            re.sub(r"(?<!\S)\d+(?=[<>])", "", command), posix=True, punctuation_chars=True
        )
        lexer.whitespace_split = True
        tokens = list(lexer)
        for flag, value in zip(tokens, tokens[1:], strict=False):
            name = flag.removeprefix("--")
            in_config = name.split(".")[0] in sections if "." in name else name in names - sections
            if not (flag.startswith("--") and "=" not in flag and in_config):
                continue
            quoted = f"'{value}'" in command or f'"{value}"' in command
            operator = bool(value) and set(value) <= _SHELL_OPERATORS and not quoted
            if not value.startswith("--") and not operator:
                found.append(command.strip())
                break
    return found


class TestCliParsing:
    def test_parse_int(self):
        result = _parse_cli_overrides(["--model.dim=512"])
        assert result == {"model": {"dim": 512}}

    def test_parse_float(self):
        result = _parse_cli_overrides(["--optimizer.lr=3e-4"])
        assert result == {"optimizer": {"lr": 3e-4}}

    def test_parse_bool_flag(self):
        result = _parse_cli_overrides(["--train.compile_model"])
        assert result == {"train": {"compile_model": "true"}}

    def test_parse_string(self):
        result = _parse_cli_overrides(["--data.dataset_path=/my/data"])
        assert result == {"data": {"dataset_path": "/my/data"}}

    def test_ignores_non_flag_args(self):
        result = _parse_cli_overrides(["config.toml", "--model.dim=512"])
        assert result == {"model": {"dim": 512}}

    def test_skips_an_interpreters_own_arguments(self):
        """A notebook kernel's argv, read when load_config gets no cli_args, is skipped."""
        assert _parse_cli_overrides(["-f", "/run/kernel-1.json"]) == {}

    @pytest.mark.parametrize(
        "args,fix",
        [
            (["--model.dim=512", "extra"], "'--model.dim=512 extra'"),
            (["--metrics.wandb_run_name=7b", "baseline"], "'--metrics.wandb_run_name=7b baseline'"),
            (["--checkpoint.dir=/some", "dir"], "'--checkpoint.dir=/some dir'"),
            (
                ["--metrics.wandb_run_name=my", "long", "name", "--train.max_steps=7"],
                "'--metrics.wandb_run_name=my long name'",
            ),
            (["--checkpoint.dir", "/some", "dir"], "'--checkpoint.dir=/some dir'"),
        ],
    )
    def test_an_argument_after_an_override_is_refused_with_the_fix(self, args, fix):
        """An argument without -- after an override, such as the rest of a value with a
        space that a shell split off, is refused instead of dropped, and the message
        joins the arguments up to the next override back into the override."""
        with pytest.raises(ValueError, match=f"write {re.escape(fix)}$"):
            _parse_cli_overrides(args)

    @pytest.mark.parametrize("value", ["7b baseline", "/some dir", "a  b", "x -7"])
    def test_following_the_suggestion_after_a_split_value_gives_the_value(self, value):
        """Typing the suggestion for a value a shell split on spaces passes it whole."""
        with pytest.raises(ValueError) as refused:
            _parse_cli_overrides(f"--metrics.wandb_run_name={value}".split())
        suggestion = str(refused.value).split("write ", 1)[1]
        expected = {"metrics": {"wandb_run_name": " ".join(value.split())}}
        assert _parse_cli_overrides(shlex.split(suggestion)) == expected

    @pytest.mark.parametrize(
        "args,fix",
        [
            (["--optimizer.lr", "1e-3"], "--optimizer.lr=1e-3"),
            (["--train.max_steps", "7"], "--train.max_steps=7"),
            (["--train.compile_model", "false"], "--train.compile_model=false"),
            (["--model.dim=512", "--checkpoint.dir", "/some/dir"], "--checkpoint.dir=/some/dir"),
            (["--checkpoint.dir", "/some dir"], "'--checkpoint.dir=/some dir'"),
        ],
    )
    def test_a_space_separated_value_is_refused_with_the_fix(self, args, fix):
        """The value after a bare key is refused instead of dropped while the key reads
        as true, and the message shows the override as it should be written."""
        with pytest.raises(ValueError, match=f"write {fix}$"):
            _parse_cli_overrides(args)

    @pytest.mark.parametrize("value", ["/some dir", "1e-3", "it's", "[0.9,0.95]", "-7"])
    def test_following_the_suggestion_gives_the_value(self, value):
        """The suggested override is quoted for a shell, so typing it as shown passes the
        value whole."""
        with pytest.raises(ValueError) as refused:
            _parse_cli_overrides(["--checkpoint.dir", value])
        suggestion = str(refused.value).split("write ", 1)[1]
        expected = _parse_cli_overrides([f"--checkpoint.dir={value}"])
        assert _parse_cli_overrides(shlex.split(suggestion)) == expected

    def test_load_config_refuses_a_space_separated_override(self):
        with pytest.raises(ValueError, match="write --train.max_steps=7"):
            load_config("configs/train/debug.toml", cli_args=["--train.max_steps", "7"])

    def test_load_config_refuses_an_argument_after_a_complete_override(self):
        with pytest.raises(ValueError, match="write '--metrics.wandb_run_name=7b baseline'"):
            load_config(
                "configs/train/debug.toml",
                cli_args=["--metrics.wandb_run_name=7b", "baseline"],
            )

    def test_documented_commands_write_each_override_with_an_equals_sign(self):
        """Commands in the docs pass --section.key=value, since a value after a space is
        refused."""
        root = Path(__file__).resolve().parents[2]
        pages = [root / "README.md"]
        for folder in ("docs", "examples", "plugins"):
            pages += sorted((root / folder).rglob("*.md"))
        commands = [command for page in pages for command in _fenced_commands(page.read_text())]
        assert len(pages) > 50
        assert any("scripts/train.py" in command and "--train." in command for command in commands)
        found = [
            f"{page.relative_to(root)}: {command}"
            for page in pages
            for command in _space_separated_overrides(page.read_text())
        ]
        assert not found, "\n".join(found)

    @pytest.mark.parametrize(
        "command",
        [
            "train.py c.toml --train.seed -7",
            "train.py c.toml --checkpoint.dir -scratch",
            "train.py c.toml --train.fp8 true",
            "train.py c.toml --train.max_steps\t7",
            "train.py c.toml --checkpoint.dir \\\n    /scratch/run",
            "train.py c.toml --plugins my_module",
            "train.py c.toml --vlm.arch joint_decoder",
            "train.py c.toml --optimizer.betas '[0.9,\n    0.95]'",
            "train.py c.toml --checkpoint.dir ''",
            "train.py c.toml --train.max_steps 7 >train.log",
            "train.py c.toml --checkpoint.dir '(run)'",
            "train.py c.toml --data.sep '|'",
        ],
    )
    def test_the_docs_scan_finds_a_value_after_a_space(self, command):
        assert _space_separated_overrides(f"```bash\n{command}\n```")
        assert _space_separated_overrides(f"~~~bash\n{command}\n~~~")

    @pytest.mark.parametrize(
        "markdown",
        [
            "```bash\ntrain.py c.toml --model.dim=512 --train.max_steps=7\n```",
            "```bash\ntrain.py c.toml --train.compile_model --model.dim=512\n```",
            "```bash\ntrain.py c.toml --train.compile_model | tee log\n```",
            "```bash\ntrain.py c.toml --train.compile_model  # a bare key means true\n```",
            '```bash\ngenerate.py c.toml --prompt "Hi there" --max_tokens 64\n```',
            "```bash\ntorchrun --nproc_per_node 4 scripts/train.py c.toml\n```",
            "```bash\ntrain.py c.toml --train.compile_model 2>/dev/null\n```",
            "```bash\ntrain.py c.toml --train.compile_model >train.log\n```",
            "```bash\ntrain.py c.toml --train.compile_model; echo done\n```",
            "```bash\ntrain.py c.toml --train.compile_model 2>&1 | tee log\n```",
            "```bash\neval_harness.py --checkpoint checkpoints/step_10\n```",
            "Prose that names `--train.max_steps 7` outside a fence.",
        ],
    )
    def test_the_docs_scan_passes_overrides_written_with_an_equals_sign(self, markdown):
        assert _space_separated_overrides(markdown) == []

    def test_multiple_overrides(self):
        result = _parse_cli_overrides(["--model.dim=512", "--model.n_layers=8"])
        assert result == {"model": {"dim": 512, "n_layers": 8}}


_PLUGIN_SRC = """\
from kempnerforge.config.registry import registry

with open({log!r}, "a") as f:
    f.write("imported\\n")


@registry.register_video_dataset({dataset!r})
def _build(video_config, tokenizer_path, max_text_len):
    raise NotImplementedError
"""


def _write_plugin(tmp_path, monkeypatch, module: str, dataset: str, body: str | None = None):
    """Write an importable plugin module; return the path it logs imports to."""
    log = tmp_path / f"{module}.log"
    src = body if body is not None else _PLUGIN_SRC.format(log=str(log), dataset=dataset)
    (tmp_path / f"{module}.py").write_text(src)
    monkeypatch.syspath_prepend(str(tmp_path))
    return log


def _video_toml(dataset: str, module: str | None = None) -> str:
    """A minimal video job whose dataset_type is validated against the registry."""
    header = f'plugins = ["{module}"]\n\n' if module else ""
    return (
        header
        + f"""\
[model]
dim = 64
n_layers = 2
n_heads = 4
n_kv_heads = 4
vocab_size = 256
max_seq_len = 128

[vision_encoder]
type = "random"

[vlm]
arch = "joint_decoder"
max_text_len = 64

[video]
dataset_type = "{dataset}"
"""
    )


class TestConfigPlugins:
    def test_default_is_empty(self):
        assert JobConfig().plugins == []

    def test_no_plugins_key_runs_no_import_machinery(self, monkeypatch):
        calls = []
        monkeypatch.setattr(loader, "_import_plugins", calls.append)
        config = load_config("configs/train/debug.toml", cli_args=[])
        assert config.plugins == []
        assert calls == []

    def test_toml_plugin_registers_before_validation(self, tmp_path, monkeypatch):
        log = _write_plugin(tmp_path, monkeypatch, "kf_plugin_toml", "kf_plugin_ds_toml")
        toml = tmp_path / "job.toml"
        toml.write_text(_video_toml("kf_plugin_ds_toml", module="kf_plugin_toml"))

        config = load_config(str(toml), cli_args=[])

        assert config.plugins == ["kf_plugin_toml"]
        assert config.video is not None
        assert config.video.dataset_type == "kf_plugin_ds_toml"
        assert "kf_plugin_ds_toml" in registry.list_video_datasets()
        assert log.read_text() == "imported\n"

    def test_unregistered_dataset_type_still_rejected(self, tmp_path):
        """Control for the ordering test: no plugin, same TOML shape, rejected.

        Uses a name no plugin fixture registers, so it stays a control
        whatever order the tests run in.
        """
        toml = tmp_path / "job.toml"
        toml.write_text(_video_toml("kf_never_registered_ds"))
        with pytest.raises(ValueError, match="video.dataset_type must be one of"):
            load_config(str(toml), cli_args=[])

    def test_cli_plugin_registers_before_validation(self, tmp_path, monkeypatch):
        _write_plugin(tmp_path, monkeypatch, "kf_plugin_cli", "kf_plugin_ds_cli")
        toml = tmp_path / "job.toml"
        toml.write_text(_video_toml("kf_plugin_ds_cli"))

        config = load_config(str(toml), cli_args=['--plugins=["kf_plugin_cli"]'])

        assert config.plugins == ["kf_plugin_cli"]
        assert config.video is not None
        assert config.video.dataset_type == "kf_plugin_ds_cli"

    def test_cli_accepts_bare_module_path(self, tmp_path, monkeypatch):
        log = _write_plugin(tmp_path, monkeypatch, "kf_plugin_bare", "kf_plugin_ds_bare")
        config = load_config(cli_args=["--plugins=kf_plugin_bare"])
        assert config.plugins == ["kf_plugin_bare"]
        assert log.read_text() == "imported\n"

    def test_cli_replaces_toml_list(self, tmp_path, monkeypatch):
        _write_plugin(tmp_path, monkeypatch, "kf_plugin_winner", "kf_plugin_ds_winner")
        toml_log = _write_plugin(tmp_path, monkeypatch, "kf_plugin_loser", "kf_plugin_ds_loser")
        toml = tmp_path / "job.toml"
        toml.write_text('plugins = ["kf_plugin_loser"]\n')

        config = load_config(str(toml), cli_args=['--plugins=["kf_plugin_winner"]'])

        assert config.plugins == ["kf_plugin_winner"]
        assert not toml_log.exists()

    def test_repeated_load_imports_once(self, tmp_path, monkeypatch):
        log = _write_plugin(tmp_path, monkeypatch, "kf_plugin_once", "kf_plugin_ds_once")
        for _ in range(2):
            load_config(cli_args=['--plugins=["kf_plugin_once"]'])
        assert log.read_text() == "imported\n"

    def test_import_leaves_global_rng_untouched(self, tmp_path, monkeypatch):
        """The seam must not consume global RNG: seeded init (hence bit-exact
        resume) depends on the generator state at seed time."""
        _write_plugin(tmp_path, monkeypatch, "kf_plugin_rng", "kf_plugin_ds_rng")
        torch.manual_seed(1234)
        random.seed(1234)
        np.random.seed(1234)
        torch_before, py_before, np_before = (
            torch.random.get_rng_state(),
            random.getstate(),
            np.random.get_state(),
        )

        load_config(cli_args=['--plugins=["kf_plugin_rng"]'])

        assert torch.equal(torch_before, torch.random.get_rng_state())
        assert py_before == random.getstate()
        np_after = np.random.get_state()
        assert np_before[0] == np_after[0]
        assert np.array_equal(np_before[1], np_after[1])
        assert np_before[2:] == np_after[2:]

    def test_missing_module_raises_actionable_error(self):
        with pytest.raises(ValueError, match="kf_plugin_absent.*'plugins'.*ModuleNotFoundError"):
            load_config(cli_args=['--plugins=["kf_plugin_absent"]'])

    def test_module_raising_on_import_reports_cause(self, tmp_path, monkeypatch):
        _write_plugin(
            tmp_path, monkeypatch, "kf_plugin_broken", "", body="raise RuntimeError('kaboom')\n"
        )
        with pytest.raises(ValueError, match="kf_plugin_broken.*RuntimeError: kaboom"):
            load_config(cli_args=['--plugins=["kf_plugin_broken"]'])

    def test_non_string_entry_rejected(self, tmp_path):
        toml = tmp_path / "job.toml"
        toml.write_text("plugins = [1]\n")
        with pytest.raises(ValueError, match="'plugins' must be a list of module paths"):
            load_config(str(toml), cli_args=[])

    def test_field_rejects_bare_string(self):
        """A bare string would iterate as characters downstream."""
        with pytest.raises(ValueError, match="plugins must be a list of module paths"):
            JobConfig(plugins="my_experiment.components")

    def test_plugins_resolve_from_sys_argv_when_cli_args_omitted(self, tmp_path, monkeypatch):
        """``load_config()`` with no ``cli_args`` reads ``sys.argv``, and plugins
        named there are imported.

        Guards the argv -> import chain, not the import/overlay ordering — that
        is pinned by the ``*_registers_before_validation`` tests.
        """
        _write_plugin(tmp_path, monkeypatch, "kf_plugin_argv", "kf_plugin_ds_argv")
        monkeypatch.setattr(sys, "argv", ["train.py", '--plugins=["kf_plugin_argv"]'])

        config = load_config()

        assert config.plugins == ["kf_plugin_argv"]
        assert "kf_plugin_ds_argv" in registry.list_video_datasets()


class TestRegistry:
    def test_register_and_get(self):
        reg = Registry()
        reg.register("model", "test", lambda: "hello")
        assert reg.get("model", "test")() == "hello"

    def test_duplicate_raises(self):
        reg = Registry()
        reg.register("model", "test", lambda: None)
        with pytest.raises(ValueError, match="already registered"):
            reg.register("model", "test", lambda: None)

    def test_unknown_raises(self):
        reg = Registry()
        with pytest.raises(KeyError, match="Unknown model"):
            reg.get("model", "nonexistent")

    def test_list(self):
        reg = Registry()
        reg.register("model", "a", None)
        reg.register("model", "b", None)
        assert reg.list("model") == ["a", "b"]

    def test_decorator_register_model(self):
        reg = Registry()

        @reg.register_model("my_model")
        def build_model(cfg):
            return "built"

        assert reg.get_model("my_model")(None) == "built"

    def test_separate_categories(self):
        reg = Registry()
        reg.register("model", "x", "model_x")
        reg.register("optimizer", "x", "opt_x")
        assert reg.get("model", "x") == "model_x"
        assert reg.get("optimizer", "x") == "opt_x"

    def test_unregister_removes_the_entry_and_returns_it(self):
        reg = Registry()
        reg.register("model", "a", "model_a")
        reg.register("model", "b", "model_b")
        assert reg.unregister("model", "a") == "model_a"
        assert reg.list("model") == ["b"]
        reg.register("model", "a", "model_a2")
        assert reg.get("model", "a") == "model_a2"

    def test_unregister_unknown_raises(self):
        reg = Registry()
        reg.register("model", "a", None)
        with pytest.raises(KeyError, match=r"Unknown model: 'b'\. Available: \['a'\]"):
            reg.unregister("model", "b")

    def test_unregister_adapter_drops_its_declarations(self):
        """The adapter and its ``accepts`` and ``output_num_tokens`` declarations
        leave together, so a later adapter under the same name does not inherit
        the old ones."""
        reg = Registry()

        def build(in_dim, out_dim, **_):
            return None

        def quarter(config, num_input_tokens):
            return num_input_tokens // 4

        reg.register_adapter("a", accepts=("pool_window",), output_num_tokens=quarter)(build)
        assert reg.get_adapter_output_num_tokens("a") is quarter
        assert reg.unregister("adapter", "a") is build
        assert reg.list_adapters() == []
        assert reg.get_adapter_accepts("a") is None
        assert reg.get_adapter_output_num_tokens("a") is None
        reg.register_adapter("a")(build)
        assert reg.get_adapter_accepts("a") is None
        assert reg.get_adapter_output_num_tokens("a") is None

    def test_builtin_optimizer_registered(self):
        from kempnerforge.config.registry import registry
        from kempnerforge.training import optimizer as _  # noqa: F401

        assert callable(registry.get_optimizer("adamw"))

    def test_builtin_schedulers_registered(self):
        from kempnerforge.config.registry import registry
        from kempnerforge.training import scheduler as _  # noqa: F401

        for name in ["cosine", "linear", "wsd"]:
            assert callable(registry.get_scheduler(name))

    def test_builtin_model_registered(self):
        from kempnerforge.config.registry import registry
        from kempnerforge.model import transformer as _  # noqa: F401

        assert callable(registry.get_model("transformer"))

    def test_builtin_loss_registered(self):
        from kempnerforge.config.registry import registry
        from kempnerforge.training import loss as _  # noqa: F401

        assert callable(registry.get_loss("cross_entropy"))

    def test_builtin_mlp_registered(self):
        from kempnerforge.config.registry import registry
        from kempnerforge.model import mlp as _  # noqa: F401

        for name in ["swiglu", "standard_gelu", "standard_relu"]:
            assert callable(registry.get("mlp", name))

    def test_builtin_norm_registered(self):
        from kempnerforge.config.registry import registry
        from kempnerforge.model import norm as _  # noqa: F401

        for name in ["rmsnorm", "layernorm"]:
            assert callable(registry.get("norm", name))

    def test_builtin_moe_registered(self):
        from kempnerforge.model import moe as _  # noqa: F401

        assert callable(registry.get("moe", CORE_MOE_TYPE))

    def test_core_routers_are_the_routers_core_registers(self):
        """``JobConfig`` passes ``CORE_ROUTERS`` before any model module registers them."""
        from kempnerforge.model import router as _  # noqa: F401

        owners = registry._owners["router"]
        core = {
            name for name in registry.list("router") if owners[name].startswith("kempnerforge.")
        }
        assert core == set(CORE_ROUTERS)

    def test_core_moe_types_are_the_types_core_registers(self):
        """``JobConfig`` passes ``CORE_MOE_TYPES`` before any model module registers them."""
        from kempnerforge.model import moe as _  # noqa: F401

        owners = registry._owners["moe"]
        core = {name for name in registry.list("moe") if owners[name].startswith("kempnerforge.")}
        assert core == set(CORE_MOE_TYPES)


class TestDottedDictOverrides:
    """A dotted CLI override below a dict-valued field sets one key and keeps the rest (#509)."""

    _VLM = '[vision_encoder]\ntype = "random"\n\n[adapter]\ntype = "mlp_2layer"\n'

    @staticmethod
    def _tables_with(args: list[str]):
        """An Optional and a nested dict field, which no built-in config has, after ``args``."""
        from dataclasses import dataclass, field

        @dataclass
        class Tables:
            optional: dict[str, str] | None = None
            nested: dict[str, dict[str, int]] = field(
                default_factory=lambda: {"a": {"x": 1, "y": 2}, "b": {"z": 3}}
            )
            tree: dict[str, typing.Any] = field(default_factory=dict)

        return loader._instantiate_from_dict(Tables, _parse_cli_overrides(args))

    @staticmethod
    def _toml(tmp_path: Path, body: str) -> str:
        path = tmp_path / "base.toml"
        path.write_text(body)
        return str(path)

    def test_a_dotted_key_keeps_the_rest_of_a_toml_table(self, tmp_path):
        path = self._toml(tmp_path, '[metrics.mlflow_tags]\nteam = "kf"\nstage = "one"\n')
        tags = load_config(path, cli_args=["--metrics.mlflow_tags.stage=two"]).metrics.mlflow_tags
        assert tags == {"team": "kf", "stage": "two"}
        assert type(tags) is dict

    def test_dotted_keys_set_and_add_keys_of_the_table(self, tmp_path):
        path = self._toml(tmp_path, "[data.anneal_weights]\na = 0.5\nb = 0.5\n")
        args = ["--data.anneal_weights.c=0.25", "--data.anneal_weights.a=0.9"]
        weights = load_config(path, cli_args=args).data.anneal_weights
        assert weights == {"a": 0.9, "b": 0.5, "c": 0.25}

    def test_a_dict_literal_replaces_the_table(self, tmp_path):
        path = self._toml(tmp_path, '[metrics.mlflow_tags]\nteam = "kf"\nstage = "one"\n')
        override = "--metrics.mlflow_tags={'stage': 'two'}"
        assert load_config(path, cli_args=[override]).metrics.mlflow_tags == {"stage": "two"}

    def test_a_dotted_key_keeps_the_defaults_of_a_toml_vlm_section(self, tmp_path):
        path = self._toml(tmp_path, self._VLM + '\n[vlm]\narch = "joint_decoder"\n')
        defaults = load_config(path, cli_args=[]).vlm
        assert defaults is not None and len(defaults.module_patterns) > 1
        override = "--vlm.module_patterns.adapter=['adapter.*', 'extra.*']"
        vlm = load_config(path, cli_args=[override]).vlm
        assert vlm is not None
        assert vlm.module_patterns == {
            **defaults.module_patterns,
            "adapter": ["adapter.*", "extra.*"],
        }

    def test_a_dotted_key_keeps_the_defaults_of_a_vlm_section_the_cli_builds(self, tmp_path):
        path = self._toml(tmp_path, self._VLM)
        defaults = load_config(path, cli_args=["--vlm.arch=mot"]).vlm
        assert defaults is not None and "mot" in defaults.module_patterns
        args = ["--vlm.arch=mot", "--vlm.module_patterns.adapter=['adapter.*']"]
        vlm = load_config(path, cli_args=args).vlm
        assert vlm is not None
        assert vlm.module_patterns == {**defaults.module_patterns, "adapter": ["adapter.*"]}

    def test_dotted_keys_merge_nested_tables_into_plain_dicts(self):
        args = ["--nested.a.x=5", "--nested.b.w=4"]
        tables = self._tables_with(args)
        assert tables.nested == {"a": {"x": 5, "y": 2}, "b": {"z": 3, "w": 4}}
        assert all(type(t) is dict for t in (tables.nested, *tables.nested.values()))

    def test_an_optional_dict_left_at_none_takes_dotted_keys_as_a_plain_dict(self):
        tables = self._tables_with(["--optional.k=v"])
        assert tables.optional == {"k": "v"}
        assert type(tables.optional) is dict

    def test_a_given_table_does_not_build_the_field_default(self):
        """A dataclass built from a dict reads a field's default only for dotted keys."""
        from dataclasses import dataclass, field

        def no_default() -> dict[str, str]:
            raise AssertionError("the default was built")

        @dataclass
        class Raising:
            table: dict[str, str] = field(default_factory=no_default)

        for raw in ({"k": "v"}, _parse_cli_overrides(["--table={'k': 'v'}"])["table"]):
            assert loader._instantiate_from_dict(Raising, {"table": raw}).table == {"k": "v"}

    def test_dotted_keys_inside_an_earlier_literal_give_plain_dicts(self):
        args = ["--tree={'a': {}}", "--tree.a.p.q=1", "--tree.c.d=2"]
        tables = self._tables_with(args)
        assert tables.tree == {"a": {"p": {"q": 1}}, "c": {"d": 2}}
        assert type(tables.tree["a"]["p"]) is dict and type(tables.tree["c"]) is dict

    def test_a_dotted_key_takes_the_value_type_of_the_table(self, tmp_path):
        path = self._toml(tmp_path, self._VLM + '\n[vlm]\narch = "joint_decoder"\n')
        override = "--vlm.module_patterns.vision_encoder=vision_encoder.*"
        vlm = load_config(path, cli_args=[override]).vlm
        assert vlm is not None
        assert vlm.module_patterns["vision_encoder"] == ["vision_encoder.*"]
        weights = load_config(path, cli_args=["--data.anneal_weights.c=1"]).data.anneal_weights
        assert weights == {"c": 1.0} and type(weights["c"]) is float

    def test_a_table_built_from_a_dict_takes_the_value_type(self):
        from dataclasses import dataclass, field

        @dataclass
        class Tables:
            patterns: dict[str, list[str]] = field(default_factory=dict)
            weights: dict[str, float] = field(default_factory=dict)

        for raw in ({"k": "v.*"}, _parse_cli_overrides(["--patterns.k=v.*"])["patterns"]):
            built = loader._instantiate_from_dict(Tables, {"patterns": raw})
            assert built.patterns == {"k": ["v.*"]}
        with pytest.raises(ValueError, match=r"^Tables\.weights: key 'a': expected a float"):
            loader._instantiate_from_dict(Tables, {"weights": {"a": "x"}})

    @pytest.mark.parametrize(
        ("toml", "args", "got"),
        [
            ('[data.anneal_weights]\nc4 = "x"\n', [], "'x'"),
            ("", ["--data.anneal_weights.c4.en=0.9"], "{'en': 0.9}"),
        ],
    )
    def test_a_value_the_value_type_refuses_names_the_field_and_key(
        self, tmp_path, toml, args, got
    ):
        path = self._toml(tmp_path, toml)
        refusal = rf"^DataConfig\.anneal_weights: key 'c4': expected a float, got {re.escape(got)}$"
        with pytest.raises(ValueError, match=refusal):
            load_config(path, cli_args=args)

    def test_values_of_nested_tables_are_coerced(self):
        tables = self._tables_with(["--nested.a.x=2.0"])
        assert tables.nested["a"] == {"x": 2, "y": 2} and type(tables.nested["a"]["x"]) is int
        with pytest.raises(ValueError, match=r"^Tables\.nested: key 'a': key 'x': expected an int"):
            self._tables_with(["--nested.a.x=2.5"])


_VLM_SECTIONS: dict[str, typing.Any] = {
    "vision_encoder.type": "random",
    "vlm.arch": "joint_decoder",
}
_EXTRA_MODULE_PATTERNS = {**DEFAULT_MODULE_PATTERNS, "extra": ["extra.*"]}

_SPLIT_RULES: dict[str, tuple[dict[str, typing.Any], ...]] = {
    "profiling-end-after-start": ({}, {"profiling.start_step": 20}, {"profiling.end_step": 30}),
    "model-dim-over-heads": ({}, {"model.dim": 80}, {"model.head_dim_override": 64}),
    "model-even-head-dim": (
        {},
        {"model.dim": 4128},
        {"model.n_heads": 16, "model.n_kv_heads": 16},
    ),
    "model-heads-over-kv-heads": (
        {},
        {"model.n_kv_heads": 6},
        {"model.n_heads": 12, "model.dim": 1536},
    ),
    "model-flex-head-dim": (
        {},
        {"model.attention_backend": "flex", "model.dim": 256},
        {"model.n_heads": 8, "model.n_kv_heads": 8},
    ),
    "model-top-k-within-experts": ({}, {"model.moe.num_experts": 1}, {"model.moe.top_k": 1}),
    **{
        f"model-moe-{field}-with-experts": (
            {},
            {"model.moe.num_experts": 4, f"model.moe.{field}": refused},
            {f"model.moe.{field}": accepted},
        )
        for field, refused, accepted in (
            ("top_k", 0, 1),
            ("frequency", 0, 2),
            ("sequence_aux_loss_weight", -1.0, 0.001),
            ("bias_schedule", "step", "cosine_decay"),
            ("expert_ffn_multiplier", 0.0, 0.5),
            ("shared_experts", -1, 1),
            ("router_z_loss_weight", -1.0, 0.001),
        )
    },
    "train-fp32-master-weights": (
        {},
        {"train.fp32_master_weights": True, "train.compute_precision": "fp32"},
        {"train.compute_precision": "bf16"},
    ),
    "train-fp32-cross-entropy": (
        {},
        {"train.fp32_cross_entropy": True, "train.loss_fn": "plugin_loss"},
        {"train.loss_fn": "chunked_cross_entropy"},
    ),
    "data-phases-or-anneal": (
        {},
        {"data.phases": [{"start_step": 0}], "data.anneal_start_step": 100},
        {"data.anneal_start_step": 0},
    ),
    "checkpoint-window-stop-after-start": (
        {},
        {"checkpoint.dyn_ckpt_window.start": 600},
        {"checkpoint.dyn_ckpt_window.stop": 1000},
    ),
    "metrics-registration-needs-mlflow": (
        {},
        {"metrics.mlflow_register_checkpoints": True},
        {"metrics.enable_mlflow": True},
    ),
    "metrics-databricks-experiment-path": (
        {},
        {"metrics.enable_mlflow": True, "metrics.mlflow_experiment": "proj"},
        {"metrics.mlflow_tracking_uri": "file:./mlruns"},
    ),
    "video-min-frames-within-max": (
        {**_VLM_SECTIONS, "video.data_root": "root"},
        {"video.min_frames": 20},
        {"video.max_frames": 32},
    ),
    "adapter-fields-of-its-type": ({}, {"adapter.pool_window": 3}, {"adapter.type": "avgpool"}),
    "vlm-freeze-names-a-module": (
        _VLM_SECTIONS,
        {"vlm.freeze": [{"module": "extra"}]},
        {"vlm.module_patterns": _EXTRA_MODULE_PATTERNS},
    ),
    "vlm-mot-warm-start-path": (
        {**_VLM_SECTIONS, "vlm.arch": "mot"},
        {"vlm.mot_warm_start_from_text": True},
        {"vlm.mot_warm_start_path": "text.pt"},
    ),
    "vlm-moma-experts-per-modality": (
        {**_VLM_SECTIONS, "vlm.arch": "moma"},
        {"vlm.moma_modalities": ["image", "text", "audio"]},
        {"vlm.moma_experts_per_modality": {"image": 4, "text": 4, "audio": 2}},
    ),
    "job-max-images-on-a-vlm": ({}, {"data.hf_max_images": 2}, _VLM_SECTIONS),
    "job-max-images-on-joint-decoder": (
        {"vision_encoder.type": "random"},
        {"vlm.arch": "mot", "data.hf_max_images": 2},
        {"data.hf_max_images": 1},
    ),
    "job-max-images-without-fp8": (
        _VLM_SECTIONS,
        {"data.hf_max_images": 2, "train.compute_precision": "fp8"},
        {"train.compute_precision": "bf16"},
    ),
    "job-max-images-without-flash": (
        _VLM_SECTIONS,
        {"data.hf_max_images": 2, "model.sdpa_backend": "flash"},
        {"model.sdpa_backend": "auto"},
    ),
    "job-video-on-a-vlm": ({}, {"video.data_root": "root"}, _VLM_SECTIONS),
    "job-video-without-tiles": (
        _VLM_SECTIONS,
        {"video.data_root": "root", "vlm.tile_grid": 2},
        {"vlm.tile_grid": 0},
    ),
    "job-vlm-with-an-encoder": (
        {},
        {"vlm.arch": "joint_decoder"},
        {"vision_encoder.type": "random"},
    ),
    "job-image-tokens-within-max-seq-len": (
        _VLM_SECTIONS,
        {"vision_encoder.num_tokens": 4096},
        {"model.max_seq_len": 8192},
    ),
    "job-vlm-packing-without-video": (
        _VLM_SECTIONS,
        {"data.pack_sequences": True, "video.data_root": "root"},
        {"data.pack_sequences": False},
    ),
    "job-vlm-packing-on-joint-decoder": (
        {"vision_encoder.type": "random"},
        {"data.pack_sequences": True, "vlm.arch": "mot"},
        {"data.pack_sequences": False},
    ),
    "job-vlm-packing-without-fp8": (
        _VLM_SECTIONS,
        {"data.pack_sequences": True, "train.compute_precision": "fp8"},
        {"train.compute_precision": "bf16"},
    ),
    "job-lr-multipliers-on-a-vlm": (
        {},
        {"optimizer.lr_multipliers": {"adapter": 2.0}},
        _VLM_SECTIONS,
    ),
    "job-lr-multipliers-name-modules": (
        _VLM_SECTIONS,
        {"optimizer.lr_multipliers": {"extra": 2.0}},
        {"vlm.module_patterns": _EXTRA_MODULE_PATTERNS},
    ),
    "job-flex-seq-len": (
        {},
        {"model.attention_backend": "flex", "train.seq_len": 64},
        {"train.seq_len": 256},
    ),
}


def _toml_value(value: typing.Any) -> str:
    """``value`` written as a TOML value, a dict as an inline table."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        pairs = (f"{json.dumps(key)} = {_toml_value(item)}" for key, item in value.items())
        return "{" + ", ".join(pairs) + "}"
    return repr(value)


def _layered(
    tmp_path: Path, toml: dict[str, typing.Any], cli: dict[str, typing.Any]
) -> JobConfig | str:
    """What ``load_config`` gives for the dotted settings ``toml`` in a TOML and ``cli`` on the
    command line: the config, or the message of the ``ValueError`` it raises."""
    sections: dict[str, list[str]] = {}
    for key, value in toml.items():
        section, name = key.rsplit(".", 1)
        sections.setdefault(section, []).append(f"{name} = {_toml_value(value)}\n")
    path = tmp_path / "layered.toml"
    path.write_text(
        "".join(f"[{section}]\n" + "".join(lines) for section, lines in sections.items())
    )
    try:
        return load_config(path, cli_args=[f"--{key}={value!r}" for key, value in cli.items()])
    except ValueError as e:
        return str(e)


class TestChecksReadTheMergedLayers:
    """``load_config`` merges the TOML and the command-line overrides before it builds the
    config, so a check reads the merged config whichever layer sets each field."""

    def test_a_toml_start_step_and_an_override_end_step_load_together(self, tmp_path):
        path = tmp_path / "layer.toml"
        path.write_text("[profiling]\nstart_step = 20\n")
        split = load_config(path, cli_args=["--profiling.end_step=30"]).profiling
        together = load_config(cli_args=["--profiling.start_step=20", "--profiling.end_step=30"])
        assert split == together.profiling == ProfilingConfig(start_step=20, end_step=30)

    @pytest.mark.parametrize(
        ("base", "first", "second"),
        [pytest.param(*case, id=name) for name, case in _SPLIT_RULES.items()],
    )
    def test_a_split_gives_what_its_merged_settings_give_in_one_layer(
        self, tmp_path, monkeypatch, base, first, second
    ):
        """``first`` and ``second`` meet in one rule and ``base`` stays in the TOML. Each part
        goes in the TOML with the other on the command line, and the outcome, a config or a
        refusal, is what the merged settings give from the TOML alone and from the command
        line alone. In one of the two splits the TOML is refused on its own and the split
        loads."""
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        rescued = False
        for toml, cli in ((first, second), (second, first)):
            split = _layered(tmp_path, {**base, **toml}, cli)
            assert split == _layered(tmp_path, {**base, **toml, **cli}, {})
            assert split == _layered(tmp_path, base, {**toml, **cli})
            alone = _layered(tmp_path, {**base, **toml}, {})
            rescued |= isinstance(split, JobConfig) and isinstance(alone, str)
        assert rescued

    @pytest.mark.parametrize(
        ("toml", "args", "refusal"),
        [
            pytest.param(
                "[profiling]\nstart_step = 20\n",
                ["--profiling.end_step=10"],
                "end_step must be greater than start_step",
                id="profiling",
            ),
            pytest.param(
                '[adapter]\ntype = "avgpool"\n',
                ["--adapter.pool_heads=8"],
                "adapter.type = 'avgpool' does not use adapter.pool_heads = 8; with these "
                "settings it uses hidden_dim, out_init_std, pool_window. Leave unused fields "
                "at their defaults (pool_heads = 16).",
                id="adapter",
            ),
            pytest.param(
                "[model.moe]\nnum_experts = 4\n",
                ["--model.moe.frequency=0"],
                "moe.frequency must be positive",
                id="moe",
            ),
            pytest.param(
                '[train]\ncompute_precision = "fp32"\n',
                ["--train.fp32_master_weights=true"],
                "train.fp32_master_weights has no effect with compute_precision='fp32': the "
                "weights are already fp32. Use it with 'bf16' or 'fp8', or turn it off.",
                id="train",
            ),
        ],
    )
    def test_a_split_the_merge_leaves_invalid_is_refused_as_before(
        self, tmp_path, toml, args, refusal
    ):
        path = tmp_path / "layer.toml"
        path.write_text(toml)
        with pytest.raises(ValueError) as excinfo:
            load_config(path, cli_args=args)
        assert str(excinfo.value) == refusal

    def test_an_unknown_override_key_is_refused_below_a_toml_section(self, tmp_path):
        path = tmp_path / "layer.toml"
        path.write_text("[model]\ndim = 512\n")
        with pytest.raises(ValueError, match=r"^Unknown config keys in ModelConfig: \['dimm'\]\."):
            load_config(path, cli_args=["--model.dimm=512"])

    def test_an_arch_override_keeps_the_class_of_the_toml_vlm_section(self, tmp_path):
        """The ``[vlm]`` table's own arch picks the class its other keys were written for."""
        toml = {**_VLM_SECTIONS, "vlm.max_text_len": 32}
        same = _layered(tmp_path, toml, {"vlm.arch": "joint_decoder", "vlm.max_text_len": 16})
        assert isinstance(same, JobConfig)
        assert same.vlm == VLMConfig.for_arch("joint_decoder", max_text_len=16)
        assert _layered(tmp_path, toml, {"vlm.arch": "mot"}) == (
            "vlm.arch='mot' cannot be applied as an override: the [vlm] section was built as "
            "JointDecoderConfig (arch 'joint_decoder'), and an override keeps that class. Set "
            'arch = "mot" in the TOML\'s [vlm] section instead.'
        )

    def test_a_check_reads_the_table_an_override_leaves_below_a_toml_table(self, tmp_path):
        """A dotted key adds to the TOML's ``module_patterns`` and a literal replaces it, and
        ``optimizer.lr_multipliers`` is checked against the table that results."""
        toml = {**_VLM_SECTIONS, "vlm.module_patterns": _EXTRA_MODULE_PATTERNS}
        dotted = _layered(
            tmp_path,
            toml,
            {"vlm.module_patterns.more": ["more.*"], "optimizer.lr_multipliers": {"extra": 2.0}},
        )
        assert isinstance(dotted, JobConfig) and dotted.vlm is not None
        assert dotted.vlm.module_patterns == {**_EXTRA_MODULE_PATTERNS, "more": ["more.*"]}
        replaced = _layered(
            tmp_path,
            toml,
            {
                "vlm.module_patterns": dict(DEFAULT_MODULE_PATTERNS),
                "optimizer.lr_multipliers": {"extra": 2.0},
            },
        )
        assert replaced == (
            "optimizer.lr_multipliers names unknown modules ['extra']; the modules of "
            f"vlm.module_patterns are {sorted(DEFAULT_MODULE_PATTERNS)}"
        )

    @pytest.mark.parametrize(
        ("toml", "cli", "logger", "fragment"),
        [
            pytest.param(
                {"model.attention_backend": "flex", "model.sdpa_backend": "flash"},
                {"model.sdpa_backend": "auto"},
                "kempnerforge.config.model",
                "runs FlexAttention, which ignores sdpa_backend",
                id="flex-cleared",
            ),
            pytest.param(
                {"model.attention_backend": "flex", "model.sdpa_backend": "flash"},
                {"model.n_layers": 2},
                "kempnerforge.config.model",
                "runs FlexAttention, which ignores sdpa_backend",
                id="flex-once",
            ),
            pytest.param(
                {**_VLM_SECTIONS, "vision_encoder.type": "siglip2", "vision_encoder.num_tokens": 8},
                {"vision_encoder.num_tokens": 0},
                "kempnerforge.config.job",
                "is HF-backed and probes its own dims",
                id="encoder-dims-cleared",
            ),
        ],
    )
    def test_a_warning_reads_the_merged_config_once(
        self, tmp_path, monkeypatch, caplog, toml, cli, logger, fragment
    ):
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)

        def warnings(toml_part, cli_part):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger=logger):
                assert isinstance(_layered(tmp_path, toml_part, cli_part), JobConfig)
            return [record for record in caplog.records if fragment in record.getMessage()]

        assert warnings(toml, {})
        assert len(warnings(toml, cli)) == len(warnings({**toml, **cli}, {}))


class TestDerivedDefaultsFollowTheMergedLayers:
    """A field whose ``None`` default ``__post_init__`` derives from other fields reads the
    configured fields, whichever layer sets them: ``load_config`` builds each section from its
    field defaults and the merged layers, never over a section built from the defaults."""

    def test_n_heads_alone_gives_as_many_kv_heads_from_either_layer(self, tmp_path):
        assert ModelConfig(n_heads=64).n_kv_heads == 64
        assert load_config(None, cli_args=["--model.n_heads=64"]).model.n_kv_heads == 64
        for n_heads in (64, 16):
            path = tmp_path / "model.toml"
            path.write_text(f"[model]\nn_heads = {n_heads}\n")
            assert load_config(path, cli_args=[]).model.n_kv_heads == n_heads

    @pytest.mark.parametrize(
        ("toml", "cli", "n_kv_heads"),
        [
            pytest.param({"model.n_heads": 64}, {}, 64, id="n_heads-in-toml"),
            pytest.param({}, {"model.n_heads": 64}, 64, id="n_heads-on-cli"),
            pytest.param({"model.dim": 2048}, {}, 32, id="n_heads-unset"),
            pytest.param({"model.n_heads": 64}, {"model.n_kv_heads": 8}, 8, id="n_kv_heads-on-cli"),
            pytest.param(
                {"model.n_kv_heads": 8}, {"model.n_heads": 64}, 8, id="n_kv_heads-in-toml"
            ),
        ],
    )
    def test_n_kv_heads_follows_the_merged_n_heads(self, tmp_path, toml, cli, n_kv_heads):
        config = _layered(tmp_path, toml, cli)
        assert isinstance(config, JobConfig)
        settings = {key.removeprefix("model."): value for key, value in {**toml, **cli}.items()}
        assert config.model == ModelConfig(**settings)
        assert config.model.n_kv_heads == n_kv_heads

    @pytest.mark.parametrize(
        ("toml", "cli", "adapter"),
        [
            pytest.param(_VLM_SECTIONS, {}, {}, id="vlm-in-toml"),
            pytest.param({}, _VLM_SECTIONS, {}, id="vlm-on-cli"),
            pytest.param({"vision_encoder.type": "random"}, {}, None, id="vlm-unset"),
            pytest.param(_VLM_SECTIONS, {"vlm": None}, None, id="vlm-cleared-on-cli"),
            pytest.param(
                _VLM_SECTIONS, {"adapter.type": "avgpool"}, {"type": "avgpool"}, id="adapter-on-cli"
            ),
        ],
    )
    def test_adapter_follows_the_merged_vlm(self, tmp_path, toml, cli, adapter):
        config = _layered(tmp_path, toml, cli)
        assert isinstance(config, JobConfig)
        assert config.adapter == (None if adapter is None else AdapterConfig(**adapter))


class TestEvalConfig:
    def test_defaults(self):
        ec = EvalConfig()
        assert ec.enabled is False
        assert ec.interval == 1000
        assert ec.steps == 50

    def test_rejects_zero_interval(self):
        with pytest.raises(ValueError, match="eval interval must be positive"):
            EvalConfig(interval=0)

    def test_rejects_zero_steps(self):
        with pytest.raises(ValueError, match="eval steps must be positive"):
            EvalConfig(steps=0)

    def test_token_dtype_defaults_to_empty(self):
        assert EvalConfig().token_dtype == ""

    def test_token_dtype_rejects_anything_else(self):
        with pytest.raises(ValueError, match="eval.token_dtype must be 'uint16' or 'uint32'"):
            EvalConfig(token_dtype="int64")

    def test_validation_requires_data_source(self):
        config = JobConfig()
        config.eval = EvalConfig(enabled=True)
        with pytest.raises(ValueError, match="no eval data source"):
            config.validate()

    def test_validation_passes_with_dataset_path(self):
        config = JobConfig()
        config.eval = EvalConfig(enabled=True, dataset_path="/data/eval")
        config.validate()

    def test_validation_passes_with_hf_dataset(self):
        config = JobConfig()
        config.eval = EvalConfig(enabled=True, hf_dataset_name="wikitext")
        config.validate()

    def test_disabled_skips_validation(self):
        config = JobConfig()
        config.eval = EvalConfig(enabled=False)
        config.validate()


class TestModelConfigHeadDim:
    """``head_dim_override`` decouples head width; ``head_dim`` stays derived."""

    def test_override_is_a_field_and_head_dim_stays_derived(self):
        import dataclasses

        names = {f.name for f in dataclasses.fields(ModelConfig)}
        assert "head_dim_override" in names
        assert "head_dim" not in names
        assert isinstance(ModelConfig.head_dim, property)

    def test_default_infers_dim_over_n_heads(self):
        cfg = ModelConfig(dim=64, n_layers=2, n_heads=8, vocab_size=32)
        assert cfg.head_dim == 8
        assert cfg.n_heads * cfg.head_dim == cfg.dim

    def test_override_decouples_head_width_from_dim(self):
        cfg = ModelConfig(dim=1024, n_layers=2, n_heads=16, head_dim_override=128, vocab_size=32)
        assert cfg.head_dim == 128
        assert cfg.n_heads * cfg.head_dim == 2048 != cfg.dim

    def test_override_equal_to_the_inferred_value_is_a_no_op(self):
        inferred = ModelConfig(dim=64, n_layers=2, n_heads=8, vocab_size=32)
        explicit = ModelConfig(dim=64, n_layers=2, n_heads=8, head_dim_override=8, vocab_size=32)
        assert inferred.head_dim == explicit.head_dim == 8

    def test_head_dim_follows_a_later_dim_or_n_heads_change(self):
        """The derived value must not go stale. A stored+mutated head_dim would
        survive a TOML/CLI overlay onto a default config and silently change
        the architecture (see test_toml_overlay_does_not_leave_a_stale_head_dim)."""
        cfg = ModelConfig(dim=64, n_layers=2, n_heads=8, vocab_size=32)
        assert cfg.head_dim == 8
        cfg.dim, cfg.n_heads = 1024, 16
        assert cfg.head_dim == 64

    def test_indivisible_dim_is_rejected_only_without_an_override(self):
        with pytest.raises(ValueError, match="divisible by n_heads"):
            ModelConfig(dim=100, n_layers=2, n_heads=8, vocab_size=32)
        cfg = ModelConfig(dim=100, n_layers=2, n_heads=8, head_dim_override=16, vocab_size=32)
        assert cfg.head_dim == 16

    def test_negative_override_is_rejected_at_config_time(self):
        with pytest.raises(ValueError, match="head_dim_override must be non-negative"):
            ModelConfig(dim=64, n_layers=2, n_heads=8, head_dim_override=-1, vocab_size=32)

    @pytest.mark.parametrize("odd", [1, 7, 97])
    def test_odd_override_is_rejected_at_config_time(self, odd):
        with pytest.raises(ValueError, match=rf"must be even for rotary embeddings \(got {odd}\)"):
            ModelConfig(dim=64, n_layers=2, n_heads=8, head_dim_override=odd, vocab_size=32)

    @pytest.mark.parametrize(("override", "expected"), [(0, 8), (2, 2), (8, 8), (96, 96)])
    def test_even_override_is_accepted_and_zero_infers(self, override, expected):
        cfg = ModelConfig(dim=64, n_layers=2, n_heads=8, head_dim_override=override, vocab_size=32)
        assert cfg.head_dim == expected

    @pytest.mark.parametrize("override", [0, 8, 128])
    def test_round_trip_through_asdict_is_stable(self, override):
        import dataclasses

        cfg = ModelConfig(dim=64, n_layers=2, n_heads=8, head_dim_override=override, vocab_size=32)
        again = ModelConfig(**dataclasses.asdict(cfg))
        assert again.head_dim == cfg.head_dim

    def test_num_params_estimate_tracks_the_decoupled_head_dim(self):
        base = dict(dim=1024, n_layers=2, n_heads=16, vocab_size=256, max_seq_len=64)
        coupled = ModelConfig(**base)
        wide = ModelConfig(**base, head_dim_override=128)
        assert wide.num_params_estimate > coupled.num_params_estimate

    def test_override_is_settable_from_toml(self, tmp_path):
        path = tmp_path / "c.toml"
        path.write_text(
            "[model]\ndim = 1024\nn_layers = 2\nn_heads = 16\nn_kv_heads = 16\n"
            "head_dim_override = 128\nvocab_size = 256\n"
        )
        assert load_config(str(path), cli_args=[]).model.head_dim == 128

    def test_toml_overlay_does_not_leave_a_stale_head_dim(self, tmp_path):
        """A TOML that sets dim/n_heads but no override must get dim // n_heads.

        load_config overlays the TOML onto an already-constructed default
        ModelConfig, carrying every unspecified field forward. A head_dim
        resolved in __post_init__ and stored would be carried forward from the
        4096/32 default and silently override the real geometry.
        """
        path = tmp_path / "c.toml"
        path.write_text(
            "[model]\ndim = 256\nn_layers = 2\nn_heads = 4\nn_kv_heads = 4\nvocab_size = 256\n"
        )
        model = load_config(str(path), cli_args=[]).model
        assert model.head_dim_override == 0
        assert model.head_dim == 64


class TestScalarCoercion:
    """A bool or int value that does not stand for one is refused, naming the field (#580)."""

    @staticmethod
    def _toml(tmp_path: Path, section: str, line: str) -> JobConfig:
        path = tmp_path / "c.toml"
        path.write_text(f"[{section}]\n{line}\n")
        return load_config(str(path), cli_args=[])

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("true", True),
            ("True", True),
            ("YES", True),
            ("1", True),
            ("1.0", True),
            ("false", False),
            ("No", False),
            ("0", False),
            ("0.0", False),
        ],
    )
    def test_bool_spellings_from_the_cli(self, raw, expected):
        assert (
            load_config(cli_args=[f"--train.compile_model={raw}"]).train.compile_model is expected
        )

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("true", True),
            ("false", False),
            ("1", True),
            ("0", False),
            ("1.0", True),
            ("0.0", False),
        ],
    )
    def test_bool_values_from_toml(self, tmp_path, raw, expected):
        train = self._toml(tmp_path, "train", f"compile_model = {raw}").train
        assert train.compile_model is expected

    @pytest.mark.parametrize("raw", ["ture", "on", "''", "2", "-1", "0.5"])
    def test_a_value_that_is_no_bool_is_refused(self, raw):
        with pytest.raises(ValueError, match=r"TrainConfig\.compile_model: expected a bool"):
            load_config(cli_args=[f"--train.compile_model={raw}"])

    @pytest.mark.parametrize("raw", ['"ture"', "2", "0.5"])
    def test_a_toml_value_that_is_no_bool_is_refused(self, tmp_path, raw):
        with pytest.raises(ValueError, match=r"TrainConfig\.tf32: expected a bool"):
            self._toml(tmp_path, "train", f"tf32 = {raw}")

    @pytest.mark.parametrize(("raw", "expected"), [("4", 4), ("4.0", 4), ("'4'", 4)])
    def test_whole_numbers_load_as_ints(self, raw, expected):
        batch_size = load_config(cli_args=[f"--train.batch_size={raw}"]).train.batch_size
        assert batch_size == expected and type(batch_size) is int

    @pytest.mark.parametrize("raw", ["2.7", "True", "False", "'2.7'", "'4.0'", "'four'"])
    def test_a_value_that_is_no_int_is_refused(self, raw):
        with pytest.raises(ValueError, match=r"TrainConfig\.batch_size: expected an int"):
            load_config(cli_args=[f"--train.batch_size={raw}"])

    @pytest.mark.parametrize("raw", ["2.7", "true"])
    def test_a_toml_value_that_is_no_int_is_refused(self, tmp_path, raw):
        with pytest.raises(ValueError, match=r"TrainConfig\.batch_size: expected an int"):
            self._toml(tmp_path, "train", f"batch_size = {raw}")

    @pytest.mark.parametrize(("raw", "expected"), [("3e-4", 3e-4), ("1", 1.0), ("'0.5'", 0.5)])
    def test_numbers_load_as_floats(self, raw, expected):
        lr = load_config(cli_args=[f"--optimizer.lr={raw}"]).optimizer.lr
        assert lr == expected and type(lr) is float

    @pytest.mark.parametrize("raw", ["True", "'fast'", "1" + "0" * 400])
    def test_a_value_that_is_no_float_is_refused(self, raw):
        """An int too large for a float is refused too, rather than raising OverflowError."""
        with pytest.raises(ValueError, match=r"OptimizerConfig\.lr: expected a float"):
            load_config(cli_args=[f"--optimizer.lr={raw}"])

    def test_a_toml_bool_for_a_float_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match=r"OptimizerConfig\.lr: expected a float"):
            self._toml(tmp_path, "optimizer", "lr = true")

    @pytest.mark.parametrize(
        ("override", "field", "kind"),
        [
            ("--train.data_seed={'seed': 4}", "TrainConfig.data_seed", "an int"),
            ("--train.batch_size=[4]", "TrainConfig.batch_size", "an int"),
            ("--optimizer.lr=None", "OptimizerConfig.lr", "a float"),
        ],
    )
    def test_a_value_of_another_type_is_refused(self, override, field, kind):
        with pytest.raises(ValueError, match=rf"{field}: expected {kind}"):
            load_config(cli_args=[override])

    def test_a_literal_refusal_names_the_field(self):
        with pytest.raises(ValueError, match=r"TrainConfig\.compute_precision: Value 'bf61'"):
            load_config(cli_args=["--train.compute_precision=bf61"])

    def test_a_nested_value_names_its_own_field(self, tmp_path):
        path = tmp_path / "c.toml"
        path.write_text('[[data.datasets]]\npath = "/d"\nweight = "heavy"\n')
        with pytest.raises(ValueError, match=r"DatasetSource\.weight: expected a float"):
            load_config(str(path), cli_args=[])


def _text_job() -> JobConfig:
    """A valid text job with a dataset mixture, a data phase and a checkpoint window."""
    return JobConfig(
        model=ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=128),
        train=TrainConfig(seq_len=128, compile_model=False),
        data=DataConfig(
            datasets=[DatasetSource(path="/data/a")], phases=[TrainingPhase(start_step=10)]
        ),
        checkpoint=CheckpointConfig(dyn_ckpt_window=DynamicCheckpointWindow(start=0, stop=8)),
    )


def _video_job() -> JobConfig:
    """A valid video job, with every VLM section set."""
    return JobConfig(
        model=ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=1024),
        train=TrainConfig(seq_len=512, compile_model=False),
        vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
        adapter=AdapterConfig(),
        vlm=VLMConfig(max_text_len=64),
        video=VideoConfig(data_root="/videos"),
    )


def _latent_moe_job() -> JobConfig:
    """A valid text job whose MoE layers run their routed experts ``latent_dim`` 32 wide."""
    return JobConfig(
        model=ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            vocab_size=256,
            max_seq_len=128,
            moe=MoEConfig(num_experts=4, top_k=2, type=LATENT_MOE_TYPE, latent_dim=32),
        ),
        train=TrainConfig(seq_len=128, compile_model=False),
    )


def _assign(config: JobConfig, path: str, value: typing.Any) -> None:
    """Set the field ``path`` names below ``config``; a number in it indexes a list."""
    *parents, name = path.split(".")
    target: typing.Any = config
    for part in parents:
        target = target[int(part)] if part.isdigit() else getattr(target, part)
    setattr(target, name, value)


class TestValidateChecksEachSectionAgain:
    """``JobConfig.validate`` runs each section's own checks again, with those of the
    dataclasses it holds, so a value set after construction is refused before the process
    group starts: with the error the section gives when it is built, or, for a value that
    only construction fills or converts, an error that says so."""

    def setup_method(self):
        self._kf_logger = logging.getLogger("kempnerforge")
        self._old_propagate = self._kf_logger.propagate
        self._kf_logger.propagate = True

    def teardown_method(self):
        self._kf_logger.propagate = self._old_propagate

    @pytest.mark.parametrize(
        ("job", "settings", "message"),
        [
            pytest.param(
                _text_job, {"train.batch_size": 0}, "batch_size must be positive", id="batch_size"
            ),
            pytest.param(
                _text_job,
                {"train.grad_clip_norm": -1.0},
                "grad_clip_norm must be positive",
                id="grad_clip_norm",
            ),
            pytest.param(
                _text_job,
                {"train.nan_action": "typo"},
                "nan_action must be one of warn, skip, raise (got 'typo')",
                id="nan_action",
            ),
            pytest.param(
                _text_job,
                {"train.nan_max_rollbacks": -1},
                "nan_max_rollbacks must be >= 0, where 0 stops at nan_max_consecutive without "
                "rolling back (got -1)",
                id="nan_max_rollbacks",
            ),
            pytest.param(
                _text_job,
                {"train.nan_rollback_depth": 0},
                "nan_rollback_depth must be positive: 1 rolls back to the newest checkpoint, 2 to "
                "the one before it (got 0)",
                id="nan_rollback_depth",
            ),
            pytest.param(
                _text_job,
                {"train.nan_rollback_lr_factor": 0.0},
                "nan_rollback_lr_factor must be in (0, 1], where 1 rolls back without lowering the "
                "learning rate (got 0.0)",
                id="nan_rollback_lr_factor-zero",
            ),
            pytest.param(
                _text_job,
                {"train.nan_rollback_lr_factor": 1.5},
                "nan_rollback_lr_factor must be in (0, 1], where 1 rolls back without lowering the "
                "learning rate (got 1.5)",
                id="nan_rollback_lr_factor-above-1",
            ),
            pytest.param(
                _text_job,
                {"train.nan_max_rollbacks": 1, "train.nan_action": "raise"},
                "train.nan_max_rollbacks has no effect with nan_action='raise': the first NaN/Inf "
                "step raises before any rollback. Use 'warn' or 'skip', or set nan_max_rollbacks "
                "to 0.",
                id="nan_max_rollbacks-with-raise",
            ),
            pytest.param(
                _text_job,
                {"train.compute_precision": "typo"},
                "train.compute_precision must be one of ['bf16', 'fp32', 'fp8'] (got 'typo')",
                id="compute_precision",
            ),
            pytest.param(
                _text_job,
                {"train.activation_checkpointing": "typo"},
                "train.activation_checkpointing must be one of ['none', 'full', 'selective'] "
                "(got 'typo')",
                id="activation_checkpointing",
            ),
            pytest.param(
                _text_job,
                {"model.n_kv_heads": 3},
                "n_heads (4) must be divisible by n_kv_heads (3)",
                id="n_kv_heads",
            ),
            pytest.param(
                _text_job,
                {"model.n_kv_heads": None},
                "model.n_kv_heads must be a positive number (got None): None is filled from "
                "n_heads only when ModelConfig is built, so assign a number",
                id="n_kv_heads-unset",
            ),
            pytest.param(
                _text_job,
                {"model.norm_type": "typo"},
                "model.norm_type must be one of ['rmsnorm', 'layernorm'] or a name registered "
                "under 'norm' (got 'typo')",
                id="norm_type",
            ),
            pytest.param(
                _text_job,
                {"model.activation": "typo"},
                "model.activation must be one of ['silu', 'gelu', 'relu'] or the name of an MLP "
                "registered under 'mlp' (got 'typo')",
                id="activation",
            ),
            pytest.param(
                _text_job,
                {"model.activation": []},
                "model.activation must be one of ['silu', 'gelu', 'relu'] or the name of an MLP "
                "registered under 'mlp' (got [])",
                id="activation-list",
            ),
            pytest.param(
                _text_job,
                {"model.moe.num_experts": 2, "model.activation": "typo"},
                "model.activation must be one of ['silu', 'gelu', 'relu'] or the name of an MLP "
                "registered under 'mlp' (got 'typo')",
                id="activation-moe",
            ),
            pytest.param(
                _text_job,
                {"model.activation": np.array(["silu"])},
                "model.activation must be one of ['silu', 'gelu', 'relu'] or the name of an MLP "
                f"registered under 'mlp' (got {np.array(['silu'])!r})",
                id="activation-array",
            ),
            pytest.param(
                _text_job,
                {"model.moe": {"num_experts": 2}},
                "model.moe must be a MoEConfig (got the table {'num_experts': 2}): a table "
                "becomes a MoEConfig only when ModelConfig is built, so assign MoEConfig(...) "
                "with those settings",
                id="moe-table",
            ),
            pytest.param(
                _text_job,
                {"model.moe.num_experts": 2, "model.moe.top_k": 3},
                "moe.top_k (3) must be <= moe.num_experts (2)",
                id="moe.top_k",
            ),
            pytest.param(
                _latent_moe_job,
                {"model.dim": 16},
                "moe.latent_dim (32) must be <= dim (16): the 'latent' MoE layer projects each "
                "routed token from dim down to latent_dim",
                id="dim-below-latent_dim",
            ),
            pytest.param(_text_job, {"optimizer.lr": 0.0}, "lr must be positive", id="lr"),
            pytest.param(
                _text_job,
                {"optimizer.lr_multipliers": {"adapter": -1.0}},
                "lr_multipliers['adapter'] must be a positive finite number, got -1.0",
                id="lr_multipliers",
            ),
            pytest.param(
                _text_job,
                {"scheduler.warmup_steps": -1},
                "warmup_steps must be non-negative",
                id="warmup_steps",
            ),
            pytest.param(
                _text_job,
                {"scheduler.name": "typo"},
                "scheduler.name must be one of ['cosine', 'linear', 'wsd', 'constant', 'rex', "
                "'none'] or a name registered under 'scheduler' (got 'typo')",
                id="scheduler.name",
            ),
            pytest.param(
                _text_job,
                {"data.num_workers": -1},
                "num_workers must be non-negative",
                id="num_workers",
            ),
            pytest.param(
                _text_job,
                {"data.datasets.0.weight": 0.0},
                "Dataset weight must be positive, got 0.0",
                id="datasets.weight",
            ),
            pytest.param(
                _text_job,
                {"data.phases.0.lr_scale": 0.0},
                "TrainingPhase.lr_scale must be positive",
                id="phases.lr_scale",
            ),
            pytest.param(_text_job, {"eval.steps": 0}, "eval steps must be positive", id="steps"),
            pytest.param(_text_job, {"distributed.tp": 0}, "tp must be >= 1", id="tp"),
            pytest.param(
                _text_job,
                {"distributed.pp_schedule": "typo"},
                "distributed.pp_schedule must be one of ['1f1b', 'gpipe', 'interleaved_1f1b'] "
                "(got 'typo')",
                id="pp_schedule",
            ),
            pytest.param(
                _text_job, {"checkpoint.interval": 0}, "interval must be positive", id="interval"
            ),
            pytest.param(
                _text_job,
                {"checkpoint.async_mode": "typo"},
                "checkpoint.async_mode must be one of ['disabled', 'async', "
                "'async_with_pinned_mem'] (got 'typo')",
                id="async_mode",
            ),
            pytest.param(
                _text_job,
                {"checkpoint.export_dtype": "float16"},
                "checkpoint.export_dtype must be one of ['float32', 'bfloat16'] (got 'float16')",
                id="export_dtype",
            ),
            pytest.param(
                _text_job,
                {"checkpoint.dyn_ckpt_window.stop": -1},
                "dyn_ckpt_window.stop must be >= start",
                id="dyn_ckpt_window.stop",
            ),
            pytest.param(
                _text_job,
                {"metrics.log_interval": 0},
                "log_interval must be positive",
                id="log_interval",
            ),
            pytest.param(
                _text_job,
                {"profiling.end_step": 0},
                "end_step must be greater than start_step",
                id="end_step",
            ),
            pytest.param(
                _video_job,
                {"vision_encoder.num_tokens": -1},
                "vision_encoder.num_tokens must be non-negative (got -1)",
                id="num_tokens",
            ),
            pytest.param(
                _video_job,
                {"adapter.pool_window": 0},
                "adapter.pool_window must be positive (got 0)",
                id="pool_window",
            ),
            pytest.param(
                _video_job,
                {"vlm.max_text_len": 1},
                "vlm.max_text_len must be >= 2",
                id="max_text_len",
            ),
            pytest.param(
                _video_job,
                {"vlm.arch": "mot"},
                "vlm.arch='mot' does not match VLMConfig.arch ('joint_decoder')",
                id="arch",
            ),
            pytest.param(
                _video_job, {"video.fps": 0.0}, "video.fps must be positive (got 0.0)", id="fps"
            ),
        ],
    )
    def test_a_value_set_after_construction_is_refused(self, job, settings, message) -> None:
        config = job()
        config.validate(world_size=1)
        for path, value in settings.items():
            _assign(config, path, value)
        with pytest.raises(ValueError, match=re.escape(message)):
            config.validate(world_size=1)

    def test_a_valid_value_set_after_construction_still_validates(self) -> None:
        config = _text_job()
        settings = {
            "train.batch_size": 4,
            "model.n_kv_heads": 2,
            "model.norm_type": "layernorm",
            "model.activation": "gelu",
            "scheduler.name": "linear",
            "distributed.pp_schedule": PipelineSchedule.gpipe,
            "checkpoint.async_mode": "async",
            "checkpoint.export_dtype": "float32",
            "data.datasets.0.weight": 2.0,
        }
        for path, value in settings.items():
            _assign(config, path, value)
        config.validate(world_size=1)

    @pytest.mark.parametrize(
        "model",
        [{"attention_backend": "flex", "sdpa_backend": "math"}, {"sliding_window": 64}],
        ids=["flex", "sliding_window"],
    )
    def test_a_model_warning_is_logged_once_when_built(self, caplog, model) -> None:
        with caplog.at_level(logging.WARNING, logger="kempnerforge.config.model"):
            config = JobConfig(
                model=ModelConfig(dim=64, n_layers=2, n_heads=4, max_seq_len=128, **model),
                train=TrainConfig(seq_len=128, compile_model=False),
            )
            config.validate(world_size=1)
        records = [r for r in caplog.records if r.name == "kempnerforge.config.model"]
        assert len(records) == 1

    def test_validate_leaves_every_value_as_it_is(self) -> None:
        config = _vlm_job("joint_decoder")
        multipliers = {"adapter": 2}
        config.optimizer.lr_multipliers = multipliers
        config.validate(world_size=1)
        assert config.optimizer.lr_multipliers is multipliers
        assert type(multipliers["adapter"]) is int
        table = {"num_experts": 2}
        config.model.moe = table
        refusal = "model.moe must be a MoEConfig (got the table {'num_experts': 2}): a table"
        with pytest.raises(ValueError, match=re.escape(refusal)):
            config.validate(world_size=1)
        assert config.model.moe is table


class TestValidateChecksTheCrossSectionRulesAgain:
    """``JobConfig.validate`` runs ``JobConfig.check`` again after the sections' checks, so
    a value assigned after construction that breaks a rule across sections is refused before
    the process group starts, with the error the config gives when it is built."""

    def setup_method(self):
        self._kf_logger = logging.getLogger("kempnerforge")
        self._old_propagate = self._kf_logger.propagate
        self._kf_logger.propagate = True

    def teardown_method(self):
        self._kf_logger.propagate = self._old_propagate

    @pytest.mark.parametrize(
        ("job", "settings", "message"),
        [
            pytest.param(
                _text_job,
                {"plugins": "my.plugin"},
                "plugins must be a list of module paths (got 'my.plugin')",
                id="plugins",
            ),
            pytest.param(
                _text_job,
                {"data.hf_max_images": 2},
                "data.hf_max_images applies to VLM image runs, not text runs or [video]",
                id="hf_max_images-text",
            ),
            pytest.param(
                _video_job,
                {"data.hf_max_images": 2},
                "data.hf_max_images applies to VLM image runs, not text runs or [video]",
                id="hf_max_images-video",
            ),
            pytest.param(
                lambda: _vlm_job("mot"),
                {"data.hf_max_images": 2},
                "data.hf_max_images != 1 requires vlm.arch='joint_decoder' (got 'mot'); only its "
                "inline route places several images per document",
                id="hf_max_images-arch",
            ),
            pytest.param(
                lambda: _vlm_job("joint_decoder"),
                {"data.hf_max_images": 2, "train.compute_precision": "fp8"},
                "data.hf_max_images != 1 is not supported with train.compute_precision='fp8'",
                id="hf_max_images-fp8",
            ),
            pytest.param(
                lambda: _vlm_job("joint_decoder"),
                {"data.hf_max_images": 2, "model.sdpa_backend": "flash"},
                "data.hf_max_images != 1 is not supported with model.sdpa_backend='flash'",
                id="hf_max_images-flash",
            ),
            pytest.param(
                _video_job,
                {"vlm.tile_grid": 2},
                "vlm.tile_grid tiles the image path, but [video] is set; a video run samples "
                "frames instead, so leave vlm.tile_grid at 0",
                id="video-tile_grid",
            ),
            pytest.param(
                lambda: _vlm_job("joint_decoder"),
                {"vision_encoder": None},
                "[vlm] is set but [vision_encoder] is missing; a VLM run requires a vision "
                "encoder section.",
                id="vlm-without-vision_encoder",
            ),
            pytest.param(
                lambda: _vlm_job("joint_decoder"),
                {"adapter": None},
                "[vlm] is set but adapter is None; a VLM run requires an adapter, which is "
                "AdapterConfig() when the config is built without [adapter].",
                id="vlm-without-adapter",
            ),
            pytest.param(
                _video_job,
                {"model.max_seq_len": 256},
                "model.max_seq_len (256) insufficient for VLM: residual_image_tokens (256) + "
                "vlm.max_text_len (64) = 320",
                id="max_seq_len",
            ),
            pytest.param(
                _video_job,
                {"data.pack_sequences": True},
                "data.pack_sequences is not supported with [video]",
                id="pack_sequences-video",
            ),
            pytest.param(
                lambda: _vlm_job("mot"),
                {"data.pack_sequences": True},
                "data.pack_sequences on a VLM run requires vlm.arch='joint_decoder' (got 'mot'); "
                "the other arches place image tokens as a prefix only",
                id="pack_sequences-arch",
            ),
            pytest.param(
                lambda: _vlm_job("joint_decoder"),
                {"data.pack_sequences": True, "train.compute_precision": "fp8"},
                "data.pack_sequences on a VLM run does not support train.compute_precision='fp8'",
                id="pack_sequences-fp8",
            ),
            pytest.param(
                _text_job,
                {"optimizer.lr_multipliers": {"adapter": 2.0}},
                "optimizer.lr_multipliers names modules of vlm.module_patterns, so it needs "
                "a [vlm] section",
                id="lr_multipliers-text",
            ),
            pytest.param(
                lambda: _vlm_job("joint_decoder"),
                {"optimizer.lr_multipliers": {"extra": 2.0}},
                "optimizer.lr_multipliers names unknown modules ['extra']; the modules of "
                f"vlm.module_patterns are {sorted(DEFAULT_MODULE_PATTERNS)}",
                id="lr_multipliers-unknown",
            ),
            pytest.param(
                _text_job,
                {"model.attention_backend": "flex", "train.seq_len": 64},
                "attention_backend='flex' requires train.seq_len >= 128, got 64. Use "
                "attention_backend='sdpa' for shorter sequences.",
                id="flex-seq_len",
            ),
            pytest.param(
                lambda: _vlm_job("joint_decoder"),
                {
                    "train.nan_max_rollbacks": 1,
                    "vlm.freeze_schedule": [
                        FreezeStage(start_step=10, specs=(FreezeSpec("adapter"),))
                    ],
                },
                "train.nan_max_rollbacks is not supported with vlm.freeze_schedule: a rollback "
                "to a checkpoint saved before a freeze stage would not undo the stage. Set "
                "nan_max_rollbacks to 0.",
                id="nan_max_rollbacks-freeze_schedule",
            ),
        ],
    )
    def test_a_value_set_after_construction_is_refused(self, job, settings, message) -> None:
        config = job()
        config.validate(world_size=1)
        for path, value in settings.items():
            _assign(config, path, value)
        with pytest.raises(ValueError, match=re.escape(message)):
            config.validate(world_size=1)

    def test_a_video_set_after_construction_without_a_vlm_is_refused(self) -> None:
        config = _text_job()
        config.validate(world_size=1)
        config.video = VideoConfig(data_root="/videos")
        message = (
            "[video] is set but [vlm] is missing; video training runs through the VLM "
            "wrapper, so a [vlm] section (and [vision_encoder]) is required."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            config.validate(world_size=1)

    def test_a_valid_value_set_after_construction_still_validates(self) -> None:
        config = _vlm_job("joint_decoder")
        settings = {
            "data.hf_max_images": 2,
            "data.pack_sequences": True,
            "optimizer.lr_multipliers": {"adapter": 2.0},
        }
        for path, value in settings.items():
            _assign(config, path, value)
        config.validate(world_size=1)

    def test_validate_fills_no_adapter(self) -> None:
        config = _vlm_job("joint_decoder")
        config.adapter = None
        with pytest.raises(ValueError, match=re.escape("[vlm] is set but adapter is None")):
            config.validate(world_size=1)
        assert config.adapter is None

    def test_the_encoder_dims_warning_is_logged_once_when_built(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="kempnerforge.config.job"):
            config = JobConfig(
                model=ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=128),
                train=TrainConfig(seq_len=64, compile_model=False),
                vision_encoder=VisionEncoderConfig(
                    type="siglip2", path="google/siglip2-base-patch16-224", num_tokens=8
                ),
                vlm=VLMConfig(max_text_len=32),
            )
            config.validate(world_size=1)
        records = [r for r in caplog.records if "probes its own dims" in r.getMessage()]
        assert len(records) == 1
        assert config.adapter == AdapterConfig()
