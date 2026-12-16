"""Unit tests for FP8 mixed precision support."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from kempnerforge.config.model import MoEConfig
from kempnerforge.config.schema import ModelConfig, TrainConfig
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.runtime import PipelineBundle, RuntimeContext
from tests.gloo_ranks import gloo_group, mark, run_to_outcomes, spawn, write_outcome

DEBUG_TOML = Path(__file__).resolve().parents[2] / "configs" / "train" / "debug.toml"


class TestFP8Config:
    def test_compute_precision_fp8_accepted(self):
        tc = TrainConfig(compute_precision="fp8")
        assert tc.compute_precision == "fp8"

    def test_fp8_param_dtype_is_bf16(self):
        """FP8 is a compute mode — master weights stay in bf16."""
        tc = TrainConfig(compute_precision="fp8")
        assert tc.param_dtype == torch.bfloat16

    def test_is_fp8_true(self):
        tc = TrainConfig(compute_precision="fp8")
        assert tc.is_fp8 is True

    def test_is_fp8_false_for_bf16(self):
        tc = TrainConfig(compute_precision="bf16")
        assert tc.is_fp8 is False

    def test_other_precisions_unchanged(self):
        assert TrainConfig(compute_precision="bf16").param_dtype == torch.bfloat16
        assert TrainConfig(compute_precision="fp32").param_dtype == torch.float32

    @pytest.mark.parametrize("num_experts", [0, 4], ids=["dense", "moe"])
    def test_fp8_plus_tp_accepted(self, num_experts):
        """FP8 + TP passes config validation: Float8 runs before the TP plan (#565)."""
        from kempnerforge.config.schema import DistributedConfig, JobConfig, ModelConfig

        JobConfig(
            model=ModelConfig(
                dim=256,
                n_layers=4,
                n_heads=4,
                vocab_size=32000,
                moe=MoEConfig(num_experts=num_experts),
            ),
            train=TrainConfig(compute_precision="fp8"),
            distributed=DistributedConfig(tp=2, dp_shard=2),
        ).validate(world_size=4)

    @pytest.mark.parametrize(
        "preset", ["13b_32gpu_tp4_pp2", "29b_32gpu_tp4_pp2", "70b_32gpu_tp4_pp4"]
    )
    def test_fp8_plus_tp_plus_pp_accepted(self, preset):
        """The presets with tp = 4 and pp > 1 validate with FP8: a pipeline stage converts to
        float8 before its TP plan, as a whole model does (#565)."""
        from kempnerforge.config.loader import load_config

        path = Path(__file__).resolve().parents[2] / "configs" / "train" / f"{preset}.toml"
        config = load_config(path, cli_args=["--train.compute_precision=fp8"])
        assert config.train.is_fp8 and config.distributed.tp == 4 and config.distributed.pp > 1
        config.validate(world_size=32)

    def test_fp8_plus_pp_without_tp_accepted(self):
        """FP8 with PP alone validates too."""
        from kempnerforge.config.schema import DistributedConfig, JobConfig, ModelConfig

        JobConfig(
            model=ModelConfig(dim=256, n_layers=4, n_heads=4, vocab_size=32000),
            train=TrainConfig(compute_precision="fp8"),
            distributed=DistributedConfig(pp=2, dp_shard=2),
        ).validate(world_size=4)

    @pytest.mark.parametrize(
        ("overrides", "world", "kept"),
        [
            pytest.param(
                [
                    "--distributed.tp=2",
                    "--model.dim=48",
                    "--model.n_heads=6",
                    "--model.n_kv_heads=6",
                ],
                4,
                "layers.*.attention.q_proj (48x48, 24x48 per TP rank) x2",
                id="tp2",
            ),
            pytest.param(
                ["--model.dim=64", "--model.n_heads=4", "--model.head_dim_override=10"],
                2,
                "layers.*.attention.q_proj (40x64) x2",
                id="tp1",
            ),
        ],
    )
    def test_fp8_with_pp_refuses_a_stage_that_converts_no_linear(self, overrides, world, kept):
        """With FP8 and PP, a stage none of whose Linears would convert is refused, naming the
        stage and the shapes, before any process group exists: at build, only its ranks would
        get the reason. The debug model at pp = 2 has two blocks a stage, and only the last
        stage holds the output head, which converts. ``training=False`` builds the whole model,
        so it passes."""
        from kempnerforge.config.loader import load_config

        args = [
            "--train.compute_precision=fp8",
            "--distributed.pp=2",
            "--distributed.dp_shard=1",
            "--train.grad_accum_steps=2",
            "--model.ffn_hidden_dim=40",
            *overrides,
        ]
        config = load_config(DEBUG_TOML, cli_args=args)
        with pytest.raises(ValueError) as refused:
            config.validate(world_size=world)
        message = str(refused.value)
        assert "but stage 0 (blocks 0 to 1) would keep all 14 of its Linear layers" in message
        assert kept in message, message
        config.validate(world_size=world, training=False)

    def test_fp8_with_pp_accepts_stages_that_each_convert_a_linear(self):
        """The refused tp = 2 geometry with an MLP that splits into multiples of 16 validates:
        every stage converts its MLP projections, and its attention stays in bf16."""
        from kempnerforge.config.loader import load_config

        args = [
            "--train.compute_precision=fp8",
            "--distributed.pp=2",
            "--distributed.tp=2",
            "--distributed.dp_shard=1",
            "--train.grad_accum_steps=2",
            "--model.dim=48",
            "--model.n_heads=6",
            "--model.n_kv_heads=6",
            "--model.ffn_hidden_dim=64",
        ]
        load_config(DEBUG_TOML, cli_args=args).validate(world_size=4)

    @pytest.mark.parametrize("precision", ["bf16", "fp32"])
    def test_only_fp8_checks_the_pipeline_stages(self, precision):
        """The geometry FP8 refuses on a pipeline validates in bf16 and fp32, which convert
        nothing."""
        from kempnerforge.config.loader import load_config

        args = [
            f"--train.compute_precision={precision}",
            "--distributed.pp=2",
            "--distributed.tp=2",
            "--distributed.dp_shard=1",
            "--train.grad_accum_steps=2",
            "--model.dim=48",
            "--model.n_heads=6",
            "--model.n_kv_heads=6",
            "--model.ffn_hidden_dim=40",
        ]
        load_config(DEBUG_TOML, cli_args=args).validate(world_size=4)

    @pytest.mark.parametrize(
        ("pp", "tp", "geometry", "refused"),
        [
            pytest.param(2, 2, {"dim": 48, "n_heads": 6, "ffn_hidden_dim": 40}, True, id="tp2"),
            pytest.param(
                2, 2, {"dim": 48, "n_heads": 6, "ffn_hidden_dim": 64}, False, id="tp2-mlp"
            ),
            pytest.param(
                2,
                1,
                {"dim": 64, "n_heads": 4, "head_dim_override": 10, "ffn_hidden_dim": 40},
                True,
                id="tp1",
            ),
            pytest.param(
                2,
                1,
                {"dim": 64, "n_heads": 4, "head_dim_override": 10, "ffn_hidden_dim": 48},
                False,
                id="tp1-mlp",
            ),
            pytest.param(
                3,
                2,
                {"dim": 64, "n_heads": 4, "ffn_hidden_dim": 48, "n_layers": 5},
                False,
                id="pp3-tp2-attention",
            ),
            pytest.param(
                3,
                1,
                {
                    "dim": 64,
                    "n_heads": 4,
                    "head_dim_override": 10,
                    "ffn_hidden_dim": 40,
                    "n_layers": 5,
                    "vocab_size": 250,
                },
                True,
                id="pp3-no-head",
            ),
            pytest.param(2, 4, {"dim": 64, "n_heads": 4}, False, id="tp4"),
            pytest.param(2, 4, {"dim": 32, "n_heads": 4, "ffn_hidden_dim": 96}, True, id="tp4-8"),
        ],
    )
    def test_fp8_with_pp_refuses_what_the_stage_build_would(self, pp, tp, geometry, refused):
        """``validate`` refuses an FP8 pipeline exactly when ``apply_float8`` refuses one of
        its stages, built as ``build_model`` builds it and converted with the TP degree, and
        it names the first such stage."""
        from kempnerforge.config.loader import load_config
        from kempnerforge.distributed.parallel import apply_float8
        from kempnerforge.distributed.pipeline_parallel import build_stage_module

        model = {"vocab_size": 256, "n_kv_heads": geometry["n_heads"], **geometry}
        args = [
            "--train.compute_precision=fp8",
            f"--distributed.pp={pp}",
            f"--distributed.tp={tp}",
            "--distributed.dp_shard=1",
            f"--train.grad_accum_steps={pp}",
            *(f"--model.{name}={value}" for name, value in model.items()),
        ]
        config = load_config(DEBUG_TOML, cli_args=args)
        fails = []
        for stage_id in range(pp):
            try:
                apply_float8(build_stage_module(config.model, stage_id, pp), tp=tp)
            except ValueError as error:
                assert str(error).startswith("Float8 converted 0 of "), error
                fails.append(stage_id)
        assert bool(fails) is refused, fails
        if not fails:
            config.validate(world_size=pp * tp)
            return
        with pytest.raises(ValueError, match=rf"but stage {fails[0]} \(blocks? "):
            config.validate(world_size=pp * tp)

    def test_fp8_stage_refusal_names_a_last_stage_of_one_block_with_its_head(self, monkeypatch):
        """The refusal names a stage of one block as ``block N`` and the last stage with its
        output head, and at ``tp = 1`` it gives the pipeline degree alone. Core's blocks share
        one geometry, so the first stage is the one a real config is refused for; the counts
        here stand for a model whose last stage alone converts nothing."""
        import kempnerforge.distributed.parallel as parallel
        from kempnerforge.config.loader import load_config

        counts = iter([(7, 7, ""), (7, 7, ""), (0, 8, "output_head.proj (250x64) x1")])
        monkeypatch.setattr(parallel, "float8_linear_counts", lambda stage, tp=1: next(counts))
        args = [
            "--train.compute_precision=fp8",
            "--distributed.pp=3",
            "--distributed.dp_shard=1",
            "--train.grad_accum_steps=3",
            "--model.n_layers=3",
        ]
        with pytest.raises(ValueError) as refused:
            load_config(DEBUG_TOML, cli_args=args).validate(world_size=3)
        message = str(refused.value)
        assert "with pipeline parallelism (distributed.pp=3) needs every stage" in message
        assert (
            "but stage 2 (block 2 and the output head) would keep all 8 of its Linear layers"
            in message
        )
        assert "and these are not: output_head.proj (250x64) x1. The build would" in message

    def test_fp8_stage_check_logs_nothing_and_leaves_the_rng_alone(self, caplog, monkeypatch):
        """``validate`` builds the stages without their info lines, on a config it accepts and
        on one it refuses, restores the stage logger's level, and draws no random number."""
        from kempnerforge.config.loader import load_config
        from kempnerforge.distributed.pipeline_parallel import build_stage_module

        name = "kempnerforge.distributed.pipeline_parallel"
        fp8_pipeline = [
            "--train.compute_precision=fp8",
            "--distributed.pp=2",
            "--distributed.dp_shard=1",
            "--train.grad_accum_steps=2",
        ]
        accepted = load_config(DEBUG_TOML, cli_args=fp8_pipeline)
        refused = load_config(
            DEBUG_TOML,
            cli_args=[*fp8_pipeline, "--model.head_dim_override=10", "--model.ffn_hidden_dim=40"],
        )
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with caplog.at_level(logging.INFO, logger=name):
            with torch.device("meta"):
                build_stage_module(accepted.model, 0, 2)
            assert [r.name for r in caplog.records] == [name]
            caplog.clear()
            torch.manual_seed(0)
            state = torch.get_rng_state()
            accepted.validate(world_size=2)
            with pytest.raises(ValueError, match="needs every stage to run some Linear in FP8"):
                refused.validate(world_size=2)
            assert caplog.records == []
            assert logging.getLogger(name).level == logging.INFO
            assert torch.equal(torch.get_rng_state(), state)

    def test_fp8_plus_fsdp_accepted(self):
        """FP8 + FSDP (no TP) should pass config validation."""
        from kempnerforge.config.schema import DistributedConfig, JobConfig, ModelConfig

        config = JobConfig(
            model=ModelConfig(dim=256, n_layers=4, n_heads=4, vocab_size=32000),
            train=TrainConfig(compute_precision="fp8"),
            distributed=DistributedConfig(dp_shard=4),
        )
        config.validate(world_size=4)

    @pytest.mark.parametrize("precision", ["fp8", "bf16"])
    def test_dim_not_divisible_by_16(self, precision):
        """No projection can run in FP8 when model.dim is not a multiple of 16 (issue #240)."""
        from kempnerforge.config.schema import JobConfig, ModelConfig

        config = JobConfig(
            model=ModelConfig(dim=72, n_layers=2, n_heads=4, vocab_size=256),
            train=TrainConfig(compute_precision=precision),
        )
        if precision == "bf16":
            config.validate(world_size=1)
            return
        with pytest.raises(ValueError, match=r"needs model.dim divisible by 16 \(got 72\)"):
            config.validate(world_size=1)

    def test_unaligned_kv_projection_passes_validation(self):
        """head_dim 8 with one KV head is valid FP8: the filter keeps k_proj and v_proj bf16."""
        from kempnerforge.config.schema import JobConfig, ModelConfig

        JobConfig(
            model=ModelConfig(dim=64, n_layers=2, n_heads=8, n_kv_heads=1, vocab_size=256),
            train=TrainConfig(compute_precision="fp8"),
        ).validate(world_size=1)

    @pytest.mark.parametrize(("batch_size", "ok"), [(1, False), (4, True)])
    def test_tokens_per_micro_batch_divisible_by_16(self, batch_size, ok):
        """The FP8 weight gradient multiplies over batch_size * seq_len tokens."""
        from kempnerforge.config.schema import JobConfig, ModelConfig

        config = JobConfig(
            model=ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=128),
            train=TrainConfig(compute_precision="fp8", batch_size=batch_size, seq_len=100),
        )
        if ok:
            config.validate(world_size=1)
            return
        with pytest.raises(
            ValueError, match=r"needs train.batch_size \* train.seq_len divisible by 16 \(got 1 \*"
        ):
            config.validate(world_size=1)


class TestApplyFloat8:
    """Test apply_float8 converts the right modules and skips experts."""

    @pytest.fixture
    def small_transformer(self):
        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.model.transformer import Transformer

        mc = ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256)
        return Transformer(mc)

    @pytest.fixture
    def moe_transformer(self):
        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.model.transformer import Transformer

        mc = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            vocab_size=256,
            moe=MoEConfig(num_experts=4, top_k=2),
        )
        return Transformer(mc)

    def test_apply_float8_converts_linears(self, small_transformer):
        """Dense model: all nn.Linear modules should be converted to Float8Linear."""
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.distributed.parallel import apply_float8

        linears_before = sum(
            1 for m in small_transformer.modules() if isinstance(m, torch.nn.Linear)
        )
        assert linears_before > 0

        apply_float8(small_transformer, enable_fsdp_float8_all_gather=False)

        float8_count = sum(1 for m in small_transformer.modules() if isinstance(m, Float8Linear))
        plain_linear_count = sum(
            1 for m in small_transformer.modules() if type(m) is torch.nn.Linear
        )
        assert float8_count > 0
        assert plain_linear_count == 0, f"Expected 0 plain nn.Linear, got {plain_linear_count}"

    def test_apply_float8_skips_expert_linears(self, moe_transformer):
        """MoE model: expert Linears stay as nn.Linear, others become Float8Linear."""
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.distributed.parallel import apply_float8

        apply_float8(moe_transformer, enable_fsdp_float8_all_gather=False)

        for layer in moe_transformer.layers.values():
            if hasattr(layer.mlp, "experts"):
                for expert in layer.mlp.experts:
                    for name, m in expert.named_modules():
                        if isinstance(m, (torch.nn.Linear, Float8Linear)):
                            assert type(m) is torch.nn.Linear, (
                                f"Expert sub-module {name} was converted to Float8Linear"
                            )

        for layer in moe_transformer.layers.values():
            if hasattr(layer.mlp, "router"):
                gate = layer.mlp.router.gate
                assert type(gate) is torch.nn.Linear, "Router gate was converted to Float8Linear"

        float8_count = sum(1 for m in moe_transformer.modules() if isinstance(m, Float8Linear))
        assert float8_count > 0, "No Float8Linear modules found — conversion failed"

    def test_name_rules_skip_an_aligned_router_and_experts(self):
        """With 16 experts every MoE Linear is a multiple of 16, so only the names keep it out."""
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.distributed.parallel import apply_float8
        from kempnerforge.model.transformer import Transformer

        model = Transformer(
            ModelConfig(
                dim=64,
                n_layers=2,
                n_heads=4,
                vocab_size=256,
                moe=MoEConfig(num_experts=16, top_k=2, shared_experts=1),
            )
        )
        moe = {
            fqn: m
            for fqn, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and ".mlp." in fqn
        }
        assert all(m.in_features % 16 == 0 and m.out_features % 16 == 0 for m in moe.values())
        assert any(fqn.endswith(".router.gate") for fqn in moe)
        assert any(".shared_expert." in fqn for fqn in moe)
        apply_float8(model, enable_fsdp_float8_all_gather=False)
        kept = {fqn for fqn, m in model.named_modules() if type(m) is torch.nn.Linear}
        assert kept == set(moe)
        assert isinstance(model.output_head.proj, Float8Linear)

    def test_name_rules_keep_a_latent_layers_aligned_projections(self):
        """``latent_down`` and ``latent_up`` stay in high precision with the rest of the
        latent MoE layer, though both of their dimensions are multiples of 16."""
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.distributed.parallel import apply_float8

        experts = MoEConfig(num_experts=16, top_k=2, type="latent", latent_dim=32)
        model = Transformer(ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, moe=experts))
        moe = {
            fqn: m
            for fqn, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and ".mlp." in fqn
        }
        projections = {fqn for fqn in moe if fqn.endswith((".latent_down", ".latent_up"))}
        assert len(projections) == 4
        assert all(moe[fqn].in_features % 16 == 0 for fqn in projections)
        assert all(moe[fqn].out_features % 16 == 0 for fqn in projections)
        apply_float8(model, enable_fsdp_float8_all_gather=False)
        kept = {fqn for fqn, m in model.named_modules() if type(m) is torch.nn.Linear}
        assert kept == set(moe)
        assert isinstance(model.layers["0"].attention.q_proj, Float8Linear)

    def test_apply_float8_forward_backward(self, small_transformer):
        """Float8 model produces finite output and gradients on CPU (emulated)."""
        from kempnerforge.distributed.parallel import apply_float8

        apply_float8(small_transformer, enable_fsdp_float8_all_gather=False)

        x = torch.randint(0, 256, (1, 16))
        out = small_transformer(x)
        assert out.shape == (1, 16, 256)
        assert torch.isfinite(out).all()

        loss = out.sum()
        loss.backward()
        grad_count = sum(1 for p in small_transformer.parameters() if p.grad is not None)
        assert grad_count > 0

    def test_build_parallel_model_fp8_flag(self):
        """build_parallel_model accepts fp8=True and applies Float8 conversion."""
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.distributed.parallel import build_parallel_model

        mc = ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256)
        device = torch.device("cpu")

        model = build_parallel_model(mc, device, device_mesh=None, fp8=True)

        float8_count = sum(1 for m in model.modules() if isinstance(m, Float8Linear))
        assert float8_count > 0


class TestFloat8Alignment:
    """``apply_float8`` keeps each Linear with a dimension not divisible by 16 in high precision.

    ``torch._scaled_mm`` rejects such a weight in the first forward on CUDA (issue #240); the
    CPU kernel does not check, so these tests check the conversion, not the crash.
    """

    @staticmethod
    def _kept(model: torch.nn.Module) -> set[str]:
        """Names, without the layer index, of the Linears left unconverted."""
        return {
            fqn.split(".", 2)[-1] if fqn.startswith("layers.") else fqn
            for fqn, m in model.named_modules()
            if type(m) is torch.nn.Linear
        }

    @pytest.mark.parametrize(
        ("geometry", "kept"),
        [
            (dict(dim=64, n_heads=8, n_kv_heads=1), {"attention.k_proj", "attention.v_proj"}),
            (dict(dim=64, n_heads=4, vocab_size=50257), {"output_head.proj"}),
            (
                dict(dim=64, n_heads=4, ffn_hidden_dim=200),
                {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"},
            ),
            (dict(dim=64, n_heads=4, n_kv_heads=2), set()),
        ],
        ids=["kv-8x64", "vocab-50257", "ffn-200", "aligned"],
    )
    def test_converts_only_aligned_linears(self, geometry, kept):
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.distributed.parallel import apply_float8
        from kempnerforge.model.transformer import Transformer

        model = Transformer(ModelConfig(**{"n_layers": 2, "vocab_size": 256, **geometry}))
        apply_float8(model, enable_fsdp_float8_all_gather=False)
        converted = [m for m in model.modules() if isinstance(m, Float8Linear)]
        assert converted
        assert all(m.in_features % 16 == 0 and m.out_features % 16 == 0 for m in converted)
        assert self._kept(model) == kept

    def test_warns_once_naming_the_kept_layers(self, caplog, monkeypatch):
        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.distributed.parallel import apply_float8
        from kempnerforge.model.transformer import Transformer

        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        model = Transformer(
            ModelConfig(dim=64, n_layers=3, n_heads=8, n_kv_heads=1, vocab_size=256)
        )
        with caplog.at_level(logging.INFO, logger="kempnerforge.distributed.parallel"):
            apply_float8(model, enable_fsdp_float8_all_gather=False)
        records = [r for r in caplog.records if r.name == "kempnerforge.distributed.parallel"]
        warnings = [r.getMessage() for r in records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "layers.*.attention.k_proj (8x64) x3" in warnings[0]
        assert "layers.*.attention.v_proj (8x64) x3" in warnings[0]
        assert any("converted 16 of 22 Linear layers" in r.getMessage() for r in records)

    def test_raises_when_no_linear_converts(self):
        """head_dim 10, an FFN of 200 and a 50257 vocabulary leave no Linear FP8 can run."""
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.distributed.parallel import apply_float8
        from kempnerforge.model.transformer import Transformer

        model = Transformer(
            ModelConfig(
                dim=64,
                n_layers=2,
                n_heads=4,
                head_dim_override=10,
                ffn_hidden_dim=200,
                vocab_size=50257,
            )
        )
        with pytest.raises(ValueError, match=r"converted 0 of 15 Linear layers.*\(50257x64\)"):
            apply_float8(model, enable_fsdp_float8_all_gather=False)
        assert not any(isinstance(m, Float8Linear) for m in model.modules())

    def test_mixed_model_runs_forward_backward(self):
        """Float8 and high-precision Linears in one block train together (CPU emulation)."""
        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.distributed.parallel import apply_float8
        from kempnerforge.model.transformer import Transformer

        model = Transformer(
            ModelConfig(dim=64, n_layers=2, n_heads=8, n_kv_heads=1, vocab_size=256)
        )
        apply_float8(model, enable_fsdp_float8_all_gather=False)
        out = model(torch.randint(0, 256, (2, 16)))
        out.float().sum().backward()
        assert torch.isfinite(out).all()
        assert all(p.grad is not None for p in model.parameters())


TP_LAYOUTS = {
    "tp2": ((2,), ("tp",)),
    "dp_shard2_tp2": ((2, 2), ("dp_shard", "tp")),
}
"""Gloo CPU meshes: tensor parallelism alone, and under FSDP2 on a ``dp_shard`` dimension."""

TP_MODELS = {
    "dense": {},
    "tied": {"tie_embeddings": True},
    "moe": {"moe": MoEConfig(num_experts=4, top_k=2)},
    "latent": {"moe": MoEConfig(num_experts=4, top_k=2, type="latent", latent_dim=32)},
}
"""SequenceParallel is on for the dense model and off for the tied and MoE ones."""


def _tp_config(name: str = "dense", **overrides) -> ModelConfig:
    """A small model of ``TP_MODELS[name]``, with ``overrides`` laid over it.

    Without overrides, every projection splits over two TP ranks into multiples of 16.
    """
    geometry = {"dim": 64, "n_layers": 2, "n_heads": 4, "vocab_size": 256, "max_seq_len": 64}
    return ModelConfig(**{**geometry, **TP_MODELS[name], **overrides})


def _gloo_float8_all_gather() -> None:
    """Let gloo all-gather torchao's float8 tensors by moving their bytes as uint8, as NCCL can.

    Gloo has no float8 dtypes, so the float8 all-gathers that the float8 styles run under
    SequenceParallel fail on it with "Invalid scalar type". torchao's own handler still unwraps
    and rewraps each tensor; only the collective it calls moves the bytes as uint8 and waits for
    them. Call it on each rank before the first forward.
    """
    import torchao.float8.float8_ops as float8_ops

    gather = torch.ops._c10d_functional.all_gather_into_tensor.default
    handler = float8_ops.FLOAT8_OPS_TABLE[gather]

    def gather_as_bytes(op, args, kwargs=None):
        def collective(data, *rest, **kw):
            out = op(data.view(torch.uint8), *rest, **kw)
            return torch.ops._c10d_functional.wait_tensor(out).view(data.dtype)

        return handler(collective, args, kwargs)

    float8_ops.FLOAT8_OPS_TABLE[gather] = gather_as_bytes


def _tp_placement(param: torch.Tensor):
    """The placement of ``param`` on the ``tp`` mesh dimension, or None when ``tp`` does not
    shard it."""
    names = param.device_mesh.mesh_dim_names if isinstance(param, DTensor) else None
    if not names or "tp" not in names:
        return None
    return param.placements[names.index("tp")]


def _unwrapped_name(name: str) -> str:
    """``name`` as the model without activation-checkpointing wrappers names it."""
    return name.replace("._checkpoint_wrapped_module", "")


def _load_full(model: torch.nn.Module, reference: torch.nn.Module) -> None:
    """Copy ``reference``'s parameters into ``model``, sharded as ``model``'s are.

    ``model`` may hold only some of them, as a pipeline stage does, and may wrap its blocks
    for activation checkpointing.
    """
    expected = dict(reference.named_parameters())
    with torch.no_grad():
        for name, param in model.named_parameters():
            full = expected[_unwrapped_name(name)].detach()
            if isinstance(param, DTensor):
                full = distribute_tensor(full, param.device_mesh, param.placements)
            param.copy_(full)


def _cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The mean cross-entropy of ``logits`` against ``labels``, in fp32."""
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())


def _train(
    model: torch.nn.Module, steps: int = 3, micro_batches: int = 1, data_seed: int = 1
) -> list[float]:
    """The cross-entropy loss of each of ``steps`` AdamW steps, on the same batches each call.

    With ``micro_batches``, each batch runs as that many micro-batches whose gradients are
    averaged, as a pipeline schedule runs it, and the step's loss is their mean. The batches
    are drawn from a generator seeded with ``data_seed``.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(data_seed)
    losses = []
    for _ in range(steps):
        tokens = torch.randint(0, 256, (2, 32), generator=generator)
        parts = []
        for rows in tokens.chunk(micro_batches):
            loss = _cross_entropy(model(rows), rows)
            loss.backward()
            parts.append(loss.item())
        if micro_batches > 1:
            for param in model.parameters():
                param.grad.div_(micro_batches)
        optimizer.step()
        optimizer.zero_grad()
        losses.append(sum(parts) / micro_batches)
    return losses


class TestFloat8TensorParallelPlan:
    """Every TP plan gives a projection that ``apply_float8`` converted torchao's float8 style,
    with the plain style's layouts, and keeps the plain style for one left in high precision."""

    @pytest.mark.parametrize("sequence_parallel", [True, False], ids=["sp", "no-sp"])
    def test_block_plan_styles_only_the_converted_projections(self, sequence_parallel):
        """head_dim 8 with one KV head keeps k_proj and v_proj (8x64) in high precision."""
        from torch.distributed.tensor.parallel import ColwiseParallel
        from torchao.float8.float8_tensor_parallel import (
            Float8ColwiseParallel,
            Float8RowwiseParallel,
        )

        from kempnerforge.distributed.parallel import apply_float8
        from kempnerforge.distributed.tensor_parallel import _build_block_tp_plan

        model = Transformer(_tp_config(n_heads=8, n_kv_heads=1))
        apply_float8(model, enable_fsdp_float8_all_gather=False)
        plan = _build_block_tp_plan(model.layers["0"], sequence_parallel=sequence_parallel)
        layout = Shard(1) if sequence_parallel else Replicate()
        column = {
            "attention.q_proj": Float8ColwiseParallel,
            "attention.k_proj": ColwiseParallel,
            "attention.v_proj": ColwiseParallel,
            "mlp.gate_proj": Float8ColwiseParallel,
            "mlp.up_proj": Float8ColwiseParallel,
        }
        for name, style in column.items():
            assert type(plan[name]) is style, name
            assert plan[name].input_layouts == (layout,), name
            assert plan[name].output_layouts == (Shard(-1),), name
        for name in ("attention.o_proj", "mlp.down_proj"):
            assert type(plan[name]) is Float8RowwiseParallel, name
            assert plan[name].input_layouts == (Shard(-1),), name
            assert plan[name].output_layouts == (layout,), name
        assert type(model.layers["0"].attention.k_proj) is torch.nn.Linear

    def test_cross_attention_plan_styles_the_converted_projections(self):
        from torchao.float8.float8_tensor_parallel import (
            Float8ColwiseParallel,
            Float8RowwiseParallel,
        )

        from kempnerforge.config.vlm import CrossAttentionConfig
        from kempnerforge.distributed.parallel import apply_float8
        from kempnerforge.distributed.tensor_parallel import _build_cross_attention_tp_plan

        model = Transformer(
            _tp_config("tied"), vlm_config=CrossAttentionConfig(cross_attention_every_n_layers=1)
        )
        apply_float8(model, enable_fsdp_float8_all_gather=False)
        plan = _build_cross_attention_tp_plan(model.cross_attention_layers["0"])
        for name in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "mlp.gate_proj", "mlp.up_proj"):
            assert type(plan[name]) is Float8ColwiseParallel, name
            assert plan[name].input_layouts == (Replicate(),), name
        for name in ("attn.o_proj", "mlp.down_proj"):
            assert type(plan[name]) is Float8RowwiseParallel, name
            assert plan[name].output_layouts == (Replicate(),), name

    @staticmethod
    def _plans(monkeypatch, model: torch.nn.Module) -> list[tuple[torch.nn.Module, dict]]:
        """The ``(module, plan)`` of every ``parallelize_module`` call, which then does nothing."""
        from kempnerforge.distributed import tensor_parallel

        calls = []
        monkeypatch.setattr(tensor_parallel, "get_tp_mesh", lambda mesh: mesh)
        monkeypatch.setattr(
            tensor_parallel,
            "parallelize_module",
            lambda module, mesh, plan: calls.append((module, plan)),
        )
        tensor_parallel.apply_tensor_parallel(model, SimpleNamespace(size=lambda: 2))
        return calls

    def test_output_head_plan_styles_a_converted_head(self, monkeypatch):
        """Under SequenceParallel the head gathers its sequence-sharded input in float8."""
        from torchao.float8.float8_tensor_parallel import Float8ColwiseParallel

        from kempnerforge.distributed.parallel import apply_float8

        model = Transformer(_tp_config())
        apply_float8(model, enable_fsdp_float8_all_gather=False)
        calls = self._plans(monkeypatch, model)
        (head,) = [plan["proj"] for module, plan in calls if module is model.output_head]
        assert type(head) is Float8ColwiseParallel
        assert head.input_layouts == (Shard(1),)
        assert head.output_layouts == (Replicate(),)

    def test_a_model_without_float8_keeps_the_plain_styles(self, monkeypatch):
        from torch.distributed.tensor.parallel import (
            ColwiseParallel,
            RowwiseParallel,
            SequenceParallel,
        )

        calls = self._plans(monkeypatch, Transformer(_tp_config()))
        styles = {type(style) for _, plan in calls for style in plan.values()}
        assert styles == {ColwiseParallel, RowwiseParallel, SequenceParallel}


class TestTPShardDims:
    """``tp_shard_dims`` names each Linear the TP plan splits, with the weight dim it splits."""

    BLOCK = {
        "attention.q_proj": 0,
        "attention.k_proj": 0,
        "attention.v_proj": 0,
        "attention.o_proj": 1,
        "mlp.gate_proj": 0,
        "mlp.up_proj": 0,
        "mlp.down_proj": 1,
    }

    def _layers(self, indices, names=None) -> dict[str, int]:
        names = self.BLOCK if names is None else names
        return {f"layers.{i}.{name}": self.BLOCK[name] for i in indices for name in names}

    def test_dense_model_splits_the_head_under_sequence_parallelism(self):
        from kempnerforge.distributed.tensor_parallel import tp_shard_dims

        dims = tp_shard_dims(Transformer(_tp_config()))
        assert dims == {**self._layers(range(2)), "output_head.proj": 0}

    def test_tied_model_keeps_the_head_whole(self):
        from kempnerforge.distributed.tensor_parallel import tp_shard_dims

        assert tp_shard_dims(Transformer(_tp_config("tied"))) == self._layers(range(2))

    def test_moe_model_keeps_the_experts_router_and_head_whole(self):
        from kempnerforge.distributed.tensor_parallel import tp_shard_dims

        attention = [name for name in self.BLOCK if name.startswith("attention.")]
        dims = tp_shard_dims(Transformer(_tp_config("moe")))
        assert dims == self._layers(range(2), attention)

    def test_latent_moe_model_keeps_its_projections_whole(self):
        from kempnerforge.distributed.tensor_parallel import tp_shard_dims

        attention = [name for name in self.BLOCK if name.startswith("attention.")]
        dims = tp_shard_dims(Transformer(_tp_config("latent")))
        assert dims == self._layers(range(2), attention)

    def test_cross_attention_blocks_are_split(self):
        from kempnerforge.config.vlm import CrossAttentionConfig
        from kempnerforge.distributed.tensor_parallel import tp_shard_dims

        model = Transformer(
            _tp_config("tied"), vlm_config=CrossAttentionConfig(cross_attention_every_n_layers=1)
        )
        cross = {
            f"cross_attention_layers.{i}.{name.replace('attention.', 'attn.')}": dim
            for i in range(2)
            for name, dim in self.BLOCK.items()
        }
        assert tp_shard_dims(model) == {**self._layers(range(2)), **cross}

    def test_a_pipeline_stage_keeps_its_head_whole(self):
        """A stage runs without SequenceParallel, so even an untied head is not split."""
        from kempnerforge.distributed.pipeline_parallel import PipelineStageModule
        from kempnerforge.distributed.tensor_parallel import tp_shard_dims

        stage = PipelineStageModule(
            _tp_config(n_layers=4), stage_id=1, num_stages=2, layer_range=(2, 4)
        )
        assert stage.output_head is not None
        assert tp_shard_dims(stage) == self._layers(range(2, 4))


class TestFloat8LocalShapes:
    """With ``tp > 1``, ``apply_float8`` checks each split Linear's shard on a TP rank (#565)."""

    @staticmethod
    def _warnings(caplog) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == "kempnerforge.distributed.parallel" and r.levelno == logging.WARNING
        ]

    @pytest.mark.parametrize(
        ("geometry", "kept", "named"),
        [
            pytest.param(
                dict(n_heads=8, n_kv_heads=2),
                {"attention.k_proj", "attention.v_proj"},
                "layers.*.attention.k_proj (16x64, 8x64 per TP rank) x2",
                id="kv-16x64",
            ),
            pytest.param(
                dict(ffn_hidden_dim=48),
                {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"},
                "layers.*.mlp.down_proj (64x48, 64x24 per TP rank) x2",
                id="ffn-48",
            ),
            pytest.param(
                dict(vocab_size=272),
                {"output_head.proj"},
                "output_head.proj (272x64, 136x64 per TP rank) x1",
                id="vocab-272",
            ),
        ],
    )
    def test_a_shard_not_a_multiple_of_16_stays_in_high_precision(
        self, caplog, monkeypatch, geometry, kept, named
    ):
        """Each Linear here converts without TP; split over two ranks, its shard does not."""
        from kempnerforge.distributed.parallel import apply_float8

        whole = Transformer(_tp_config(**geometry))
        apply_float8(whole, enable_fsdp_float8_all_gather=False)
        assert TestFloat8Alignment._kept(whole) == set()

        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        model = Transformer(_tp_config(**geometry))
        with caplog.at_level(logging.INFO, logger="kempnerforge.distributed.parallel"):
            apply_float8(model, tp=2)
        assert TestFloat8Alignment._kept(model) == kept
        warnings = self._warnings(caplog)
        assert len(warnings) == 1
        assert named in warnings[0]

    def test_a_linear_tensor_parallelism_keeps_whole_is_checked_whole(self):
        """An MoE model runs without SequenceParallel, so its head stays whole and converts."""
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.distributed.parallel import apply_float8

        model = Transformer(_tp_config("moe", vocab_size=272))
        apply_float8(model, tp=2)
        assert isinstance(model.output_head.proj, Float8Linear)

    def test_an_uneven_split_stays_in_high_precision(self, caplog, monkeypatch):
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.distributed.parallel import apply_float8

        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        model = Transformer(_tp_config(dim=96, n_heads=6, ffn_hidden_dim=192, vocab_size=272))
        with caplog.at_level(logging.INFO, logger="kempnerforge.distributed.parallel"):
            apply_float8(model, tp=3)
        assert TestFloat8Alignment._kept(model) == {"output_head.proj"}
        assert isinstance(model.layers["0"].attention.q_proj, Float8Linear)
        (warning,) = self._warnings(caplog)
        assert "output_head.proj (272x96, split unevenly over 3 TP ranks) x1" in warning

    def test_the_tp_degree_is_one_without_a_tp_dimension(self):
        """No mesh, or a mesh without ``tp``, gives a TP degree of 1, so no shard is split."""
        from kempnerforge.distributed.parallel import _tp_size

        assert _tp_size(None) == 1
        assert _tp_size(SimpleNamespace(mesh_dim_names=("dp_shard",))) == 1


class TestFloat8AllGatherUnderTensorParallelism:
    """The FSDP2 float8 all-gather is on by default without TP and off with it (#565)."""

    def test_on_without_tp_and_off_with_it(self, caplog, monkeypatch):
        from torchao.float8.float8_linear import Float8Linear
        from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor

        from kempnerforge.distributed.parallel import apply_float8

        whole = Transformer(_tp_config())
        apply_float8(whole)
        weight = whole.layers["0"].attention.q_proj.weight
        assert isinstance(weight, WeightWithDynamicFloat8CastTensor)

        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        split = Transformer(_tp_config())
        with caplog.at_level(logging.INFO, logger="kempnerforge.distributed.parallel"):
            apply_float8(split, tp=2)
        assert isinstance(split.layers["0"].attention.q_proj, Float8Linear)
        assert not any(isinstance(p, WeightWithDynamicFloat8CastTensor) for p in split.parameters())
        messages = [r.getMessage() for r in caplog.records]
        assert any("fsdp_float8_all_gather=False, tp=2, converted 15 of 15" in m for m in messages)

    def test_asking_for_it_with_tp_raises_before_converting(self):
        from torchao.float8.float8_linear import Float8Linear

        from kempnerforge.distributed.parallel import apply_float8

        model = Transformer(_tp_config())
        with pytest.raises(
            ValueError,
            match=r"enable_fsdp_float8_all_gather=True is not supported with tensor parallelism "
            r"\(tp=2\)",
        ):
            apply_float8(model, enable_fsdp_float8_all_gather=True, tp=2)
        assert not any(isinstance(m, Float8Linear) for m in model.modules())


def _check_tp_matches_unsharded(rank: int, world: int, port: int, layout: str, name: str) -> None:
    from torchao.float8.float8_linear import Float8Linear
    from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor

    from kempnerforge.distributed.parallel import (
        apply_float8,
        build_parallel_model,
        default_mp_policy,
    )

    sizes, names = TP_LAYOUTS[layout]
    _gloo_float8_all_gather()
    with gloo_group(rank, world, port):
        torch.manual_seed(0)
        config = _tp_config(name)
        reference = Transformer(config)
        model = build_parallel_model(
            config,
            torch.device("cpu"),
            init_device_mesh("cpu", sizes, mesh_dim_names=names),
            fp8=True,
            param_dtype=torch.float32,
            mp_policy=default_mp_policy(torch.float32),
        )
        _load_full(model, reference)
        apply_float8(reference, enable_fsdp_float8_all_gather=False)

        def linears(each: torch.nn.Module) -> dict[str, type]:
            return {n: type(m) for n, m in each.named_modules() if isinstance(m, torch.nn.Linear)}

        assert linears(model) == linears(reference)
        assert Float8Linear in linears(model).values()
        for param in model.parameters():
            local = param.to_local() if isinstance(param, DTensor) else param
            assert not isinstance(local, WeightWithDynamicFloat8CastTensor), type(local).__name__
        onednn = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        try:
            torch.testing.assert_close(_train(model), _train(reference), rtol=0, atol=1e-4)
        finally:
            torch.backends.mkldnn.enabled = onednn

        from kempnerforge.distributed.tensor_parallel import tp_shard_dims

        split = tp_shard_dims(reference)
        for fqn, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                expected = Shard(split[fqn]) if fqn in split else None
                assert _tp_placement(module.weight) == expected, fqn


@pytest.mark.timeout(120)
class TestFloat8TensorParallelTraining:
    """On gloo CPU ranks, a float8 model built with tensor parallelism, alone or under FSDP2,
    converts the Linears an unsharded float8 copy converts, splits each as the TP plan says,
    keeps the float8 all-gather off, and trains as that copy does: within 1e-4 at each of
    three AdamW steps from the same weights and batches. Both train with oneDNN off, so the
    check compares the tensor parallel math with the unsharded math, independent of the CPU's
    float8 kernels. The dense model runs SequenceParallel, whose float8 all-gathers move their
    bytes as uint8 on gloo (``_gloo_float8_all_gather``); the tied and MoE models run without
    it."""

    @pytest.mark.parametrize(
        ("layout", "name"),
        [
            pytest.param("tp2", "dense", id="tp2-dense-sp"),
            pytest.param("tp2", "tied", id="tp2-tied"),
            pytest.param("tp2", "moe", id="tp2-moe"),
            pytest.param("tp2", "latent", id="tp2-latent"),
            pytest.param("dp_shard2_tp2", "dense", id="dp_shard2_tp2-dense-sp"),
        ],
    )
    def test_matches_the_unsharded_float8_model(self, layout, name):
        spawn(_check_tp_matches_unsharded, math.prod(TP_LAYOUTS[layout][0]), layout, name)


PP_TP_LAYOUTS = {
    "pp2_tp2": (2, 1, 2),
    "pp2_dp_shard2_tp2": (2, 2, 2),
}
"""Gloo CPU meshes over ``("pp", "dp_shard", "tp")``, laid out as ``init_distributed`` lays
them out: without data parallelism it still adds a ``dp_shard`` of size 1."""


def _train_pipeline(
    model: torch.nn.Module, pipeline: PipelineBundle, steps: int = 3, data_seed: int = 1
) -> list[float]:
    """``_train(..., micro_batches=2, data_seed=data_seed)`` through ``pipeline``'s schedule.

    The schedule splits each batch into the stage's two micro-batches and averages their
    gradients. The last stage returns the mean micro-batch loss of each step, the others an
    empty list.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(data_seed)
    losses = []
    for _ in range(steps):
        tokens = torch.randint(0, 256, (2, 32), generator=generator)
        parts: list[torch.Tensor] = []
        if pipeline.rank == 0:
            pipeline.schedule.step(tokens, target=tokens, losses=parts)
        else:
            pipeline.schedule.step(target=tokens, losses=parts)
        optimizer.step()
        optimizer.zero_grad()
        if parts:
            losses.append(sum(loss.item() for loss in parts) / len(parts))
    return losses


def _check_tp_pipeline(rank: int, world: int, port: int, layout: str, ac: str, seed: int) -> None:
    from unittest import mock

    from torchao.float8.float8_linear import Float8Linear
    from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor

    from kempnerforge.config.schema import DistributedConfig, JobConfig
    from kempnerforge.distributed.parallel import (
        apply_float8,
        build_parallel_model,
        default_mp_policy,
    )
    from kempnerforge.distributed.pipeline_parallel import build_stage_module
    from kempnerforge.distributed.tensor_parallel import tp_shard_dims
    from kempnerforge.training.entry import build_model

    pp, dp_shard, tp = PP_TP_LAYOUTS[layout]
    config = JobConfig(
        model=_tp_config(),
        train=TrainConfig(
            compute_precision="fp8",
            batch_size=1,
            seq_len=32,
            grad_accum_steps=2,
            compile_model=False,
            activation_checkpointing=ac,
        ),
        distributed=DistributedConfig(pp=pp, dp_shard=dp_shard, tp=tp),
    )
    config.validate(world_size=world)
    fp32 = mock.patch.object(
        TrainConfig, "param_dtype", new_callable=mock.PropertyMock, return_value=torch.float32
    )
    sequence_parallel_off = mock.patch.object(
        ModelConfig, "tp_sequence_parallel", new_callable=mock.PropertyMock, return_value=False
    )
    with gloo_group(rank, world, port), fp32:
        mesh = init_device_mesh("cpu", (pp, dp_shard, tp), mesh_dim_names=("pp", "dp_shard", "tp"))
        runtime = RuntimeContext(
            rank=rank,
            local_rank=rank,
            world_size=world,
            device=torch.device("cpu"),
            device_mesh=mesh,
        )
        torch.manual_seed(seed)
        reference = Transformer(config.model)
        model, pipeline = build_model(config, runtime, _cross_entropy)
        assert pipeline is not None
        _load_full(model, reference)
        with sequence_parallel_off:
            twin = build_parallel_model(
                config.model,
                torch.device("cpu"),
                mesh["dp_shard", "tp"],
                ac_mode=ac,
                mp_policy=default_mp_policy(torch.float32),
                param_dtype=torch.float32,
                fp8=True,
            )
        _load_full(twin, reference)
        apply_float8(reference, enable_fsdp_float8_all_gather=False)

        linears = {
            _unwrapped_name(n): type(m)
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear)
        }
        assert set(linears.values()) == {Float8Linear}, linears
        assert linears == {n: type(m) for n, m in reference.named_modules() if n in linears}
        with torch.device("meta"):
            split = tp_shard_dims(build_stage_module(config.model, pipeline.rank, pipeline.size))
        for fqn, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                fqn = _unwrapped_name(fqn)
                expected = Shard(split[fqn]) if fqn in split else None
                assert _tp_placement(module.weight) == expected, fqn
        for param in model.parameters():
            local = param.to_local() if isinstance(param, DTensor) else param
            assert not isinstance(local, WeightWithDynamicFloat8CastTensor), type(local).__name__

        onednn = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        try:
            losses = _train_pipeline(model, pipeline, data_seed=seed + 1)
            twin_losses = _train(twin, micro_batches=2, data_seed=seed + 1)
        finally:
            torch.backends.mkldnn.enabled = onednn
        if pipeline.rank == pipeline.size - 1:
            assert len(losses) == 3
            torch.testing.assert_close(losses, twin_losses, rtol=0, atol=0)


@pytest.mark.timeout(180)
class TestFloat8TensorParallelPipeline:
    """On gloo CPU ranks, ``build_model`` builds float8 pipeline stages under tensor
    parallelism, alone and under FSDP2 with full activation checkpointing as the ``tp = 4``,
    ``pp > 1`` presets run. The config validates; each stage converts the Linears an unsharded
    float8 copy converts, splits each as ``tp_shard_dims`` says for a stage (no
    SequenceParallel, the head whole), and keeps the float8 all-gather off.

    The pipeline trains exactly as the same model built at ``pp = 1`` with tensor parallelism
    and SequenceParallel off: the same loss at each of three AdamW steps of two 1F1B
    micro-batches. Each stage block runs that model's TP math, on the same shards with the
    same partial sums and float8 casts, so the two agree to the bit whatever the seed: in a
    measurement over model seeds s = 0 to 39 with data seed s + 1, on AMD EPYC 9374F, Intel
    Xeon 8480CL and Intel Xeon 8268 CPUs, both layouts agreed at every step, as they did
    over seeds 0 to 9 with data seed 1 and over six steps.

    No loss is compared with the unsharded float8 model's, since no tolerance fits. TP sums
    each row-parallel projection's partial products in another order than one GEMM, which can
    round a later float8 cast to its neighboring value. Over model seeds 0 to 299 on those
    CPUs the first losses, before any update, are equal for about nine seeds in ten and up to
    2.6e-4 apart for the others (2.3e-4 for seed 10), and AdamW and later casts grow the gap,
    up to 1.6e-2 within three steps (seed 4 with data seed 1, on the AMD CPU). A stage
    converted without its TP degree moves the first loss by as much (2.9e-4 for seed 0), which
    the comparison with the ``pp = 1`` model catches. ``TestFloat8TensorParallelTraining``
    compares the ``pp = 1`` build with the unsharded model.

    Both models train with oneDNN off, as in ``TestFloat8TensorParallelTraining``, and compute
    in fp32 (``TrainConfig.param_dtype`` is patched), so the check sees the parallel math, not
    bf16 rounding. Each case trains the pipeline and the ``pp = 1`` model, about twice a
    ``TestFloat8TensorParallelTraining`` case's work, hence the 180 s timeout."""

    @pytest.mark.parametrize(
        ("layout", "ac", "seed"),
        [
            pytest.param("pp2_tp2", "none", 0, id="pp2_tp2-seed0"),
            pytest.param("pp2_tp2", "none", 1, id="pp2_tp2-seed1"),
            pytest.param("pp2_dp_shard2_tp2", "full", 0, id="pp2_dp_shard2_tp2-full_ac-seed0"),
        ],
    )
    def test_trains_as_the_same_model_without_pipeline_stages(self, layout, ac, seed):
        spawn(_check_tp_pipeline, math.prod(PP_TP_LAYOUTS[layout]), layout, ac, seed)

    @pytest.mark.timeout(370)
    def test_a_stage_that_converts_no_linear_fails_the_build_on_every_rank(self, tmp_path):
        """``build_model`` without ``JobConfig.validate``: stage 0's one block has no Linear
        whose shard on a TP rank divides by 16, so ``apply_float8`` refuses it, while stage 1
        converts its output head and builds. Every rank agrees on the stage build, so stage 1's
        ranks raise too instead of waiting for stage 0 in the schedule. The ranks get 240 s to
        start, 60 s to build and 60 s to exit; the 370 s timeout covers all three and the 5 s
        grace period for stopping them."""
        outcomes = run_to_outcomes(
            _build_failing_pipeline_stages,
            4,
            (40, False, False),
            tmp_path / "outcomes",
            part="the pipeline stage build",
            part_s=60,
        )
        for rank in (0, 1):
            assert outcomes[rank].startswith("ValueError: Float8 converted 0 of 7 Linear layers"), (
                outcomes[rank]
            )
        for rank in (2, 3):
            assert outcomes[rank] == (
                "RuntimeError: Pipeline stage build failed on ranks [0, 1]"
            ), outcomes[rank]

    @pytest.mark.timeout(370)
    @pytest.mark.parametrize(
        ("ffn_hidden_dim", "oom_last", "failed", "reason"),
        [
            pytest.param(
                40,
                False,
                [0, 1],
                "ValueError: Float8 converted 0 of 7 Linear layers",
                id="first-stage-fp8-refusal",
            ),
            pytest.param(
                64,
                True,
                [2, 3],
                "OutOfMemoryError: the last stage ran out of memory",
                id="last-stage-out-of-memory",
            ),
        ],
    )
    def test_a_failed_stage_build_is_agreed_on_before_the_weights_are_initialized(
        self, tmp_path, ffn_hidden_dim, oom_last, failed, reason
    ):
        """As on a CUDA mesh, where DTensor's first random op broadcasts rank 0's RNG state
        over the default group, initializing a stage's weights first broadcasts 16 bytes from
        rank 0. One stage's build raises: stage 0's ``apply_float8`` refusal, or the last
        stage running out of memory as it gets its storage. The other stage's ranks must reach
        the agreement, not that broadcast, so every rank raises instead of waiting in a
        collective the others never join. The ranks get 240 s to start, 60 s to build and
        60 s to exit; the 370 s timeout covers all three and the 5 s grace period for stopping
        them."""
        outcomes = run_to_outcomes(
            _build_failing_pipeline_stages,
            4,
            (ffn_hidden_dim, True, oom_last),
            tmp_path / "outcomes",
            part="the pipeline stage build",
            part_s=60,
        )
        for rank in failed:
            assert outcomes[rank].startswith(reason), outcomes[rank]
        for rank in sorted(set(range(4)) - set(failed)):
            assert outcomes[rank] == (
                f"RuntimeError: Pipeline stage build failed on ranks {failed}"
            ), outcomes[rank]


def _build_failing_pipeline_stages(
    rank: int,
    world: int,
    port: int,
    ffn_hidden_dim: int,
    rng_sync: bool,
    oom_last: bool,
    out_dir: str,
) -> None:
    """Build this rank's float8 stage of ``pp = 2 x tp = 2`` with ``build_model``, without
    ``JobConfig.validate``, and write the outcome.

    With ``rng_sync``, a stage's ``init_weights_and_freqs`` first broadcasts 16 bytes from
    rank 0 over the default group, as DTensor's RNG tracker does on a CUDA mesh. With
    ``oom_last``, the last stage raises ``torch.OutOfMemoryError`` as it gets its storage.
    """
    import torch.distributed as dist

    from kempnerforge.config.schema import DistributedConfig, JobConfig
    from kempnerforge.distributed.pipeline_parallel import PipelineStageModule
    from kempnerforge.training.entry import build_model

    if rng_sync:
        initialize = PipelineStageModule.init_weights_and_freqs

        def broadcast_then_initialize(self) -> None:
            dist.broadcast(torch.zeros(16, dtype=torch.uint8), 0)
            initialize(self)

        PipelineStageModule.init_weights_and_freqs = broadcast_then_initialize
    if oom_last:
        to_empty = PipelineStageModule.to_empty

        def to_empty_short_of_memory(self, *, device, recurse=True):
            if self.is_last:
                raise torch.OutOfMemoryError("the last stage ran out of memory")
            return to_empty(self, device=device, recurse=recurse)

        PipelineStageModule.to_empty = to_empty_short_of_memory
    config = JobConfig(
        model=_tp_config(dim=48, n_heads=6, n_kv_heads=6, ffn_hidden_dim=ffn_hidden_dim),
        train=TrainConfig(
            compute_precision="fp8",
            batch_size=1,
            seq_len=32,
            grad_accum_steps=2,
            compile_model=False,
        ),
        distributed=DistributedConfig(pp=2, dp_shard=1, tp=2),
    )
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (2, 1, 2), mesh_dim_names=("pp", "dp_shard", "tp"))
        runtime = RuntimeContext(
            rank=rank,
            local_rank=rank,
            world_size=world,
            device=torch.device("cpu"),
            device_mesh=mesh,
        )
        mark(out_dir, rank)
        try:
            build_model(config, runtime, _cross_entropy)
            outcome = "built"
        except Exception as error:
            outcome = f"{type(error).__name__}: {error}"
        write_outcome(out_dir, rank, outcome)


def _check_vlm_build(rank: int, world: int, port: int, arch: str) -> None:
    from torchao.float8.float8_linear import Float8Linear
    from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor

    from kempnerforge.config.adapter import AdapterConfig
    from kempnerforge.config.vision import VisionEncoderConfig
    from kempnerforge.config.vlm import CrossAttentionConfig, JointDecoderConfig, MoMaConfig
    from kempnerforge.distributed.parallel import build_parallel_model

    vlm = {
        "joint_decoder": lambda: JointDecoderConfig(max_text_len=32),
        "cross_attention": lambda: CrossAttentionConfig(
            max_text_len=32, cross_attention_every_n_layers=1
        ),
        "moma": lambda: MoMaConfig(
            max_text_len=32,
            moma_experts_per_modality={"image": 2, "text": 2},
            moma_gumbel_noise=False,
        ),
    }[arch]()
    with gloo_group(rank, world, port):
        torch.manual_seed(0)
        model = build_parallel_model(
            _tp_config("tied"),
            torch.device("cpu"),
            init_device_mesh("cpu", (2,), mesh_dim_names=("tp",)),
            vision_config=VisionEncoderConfig(type="random", feature_dim=96, num_tokens=8),
            adapter_config=AdapterConfig(),
            vlm_config=vlm,
            param_dtype=torch.float32,
            fp8=True,
        )
        blocks = [model.transformer.layers["0"].attention]
        if arch == "cross_attention":
            blocks.append(model.transformer.cross_attention_layers["0"].attn)
        for attention in blocks:
            for proj, dim in ((attention.q_proj, 0), (attention.o_proj, 1)):
                assert isinstance(proj, Float8Linear), type(proj).__name__
                assert _tp_placement(proj.weight) == Shard(dim), type(proj.weight).__name__
        for param in model.transformer.parameters():
            local = param.to_local() if isinstance(param, DTensor) else param
            assert not isinstance(local, WeightWithDynamicFloat8CastTensor), type(local).__name__
        modules = model.transformer.named_modules()
        assert not [n for n, m in modules if ".experts." in n and isinstance(m, Float8Linear)]

        pixels = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))
        tokens = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(2))
        logits, _ = model(pixels, tokens)
        assert torch.isfinite(logits).all()
        logits.float().logsumexp(-1).mean().backward()
        for attention in blocks:
            assert attention.o_proj.weight.grad.full_tensor().any()


@pytest.mark.timeout(120)
class TestFloat8TensorParallelVLM:
    """The VLM build converts the transformer to float8 before tensor parallelism too, for each
    arch that runs it: the attention projections are float8 and split, the float8 all-gather
    stays off, MoMa's experts stay in high precision, and a forward and backward run on two gloo
    CPU ranks."""

    @pytest.mark.parametrize("arch", ["joint_decoder", "cross_attention", "moma"])
    def test_the_vlm_build_trains_in_float8_under_tp(self, arch):
        spawn(_check_vlm_build, 2, arch)
