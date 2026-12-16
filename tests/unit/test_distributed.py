"""Unit tests for distributed utilities (no GPU/multi-process required)."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, SequenceParallel

from kempnerforge.config.schema import ModelConfig, MoEConfig
from kempnerforge.config.vlm import CrossAttentionConfig
from kempnerforge.distributed import tensor_parallel
from kempnerforge.distributed.pipeline_parallel import PipelineStageModule
from kempnerforge.distributed.setup import _detect_ib_interface, _set_nccl_env, get_world_info
from kempnerforge.distributed.tensor_parallel import _build_block_tp_plan
from kempnerforge.distributed.utils import agree_across_ranks, clip_grad_norm_
from kempnerforge.model.moma import MoMaBlock
from kempnerforge.model.transformer import Transformer, TransformerBlock


def _make_block(activation: str = "silu") -> TransformerBlock:
    """Create a small TransformerBlock on CPU for plan builder testing."""
    config = ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=128, activation=activation)
    return TransformerBlock(config, layer_idx=0)


class TestClipGradNorm:
    """Tests for clip_grad_norm_ on plain (non-FSDP) tensors."""

    def _make_model_with_grad(self, grad_value: float) -> torch.nn.Module:
        """Create a small model with uniform gradients for predictable norms."""
        model = torch.nn.Linear(4, 4, bias=False)
        model.weight.grad = torch.full_like(model.weight, grad_value)
        return model

    def test_returns_total_norm(self):
        model = self._make_model_with_grad(1.0)
        norm = clip_grad_norm_(model, max_norm=100.0)
        assert abs(norm.item() - 4.0) < 1e-5

    def test_clips_when_above_max(self):
        model = self._make_model_with_grad(1.0)
        clip_grad_norm_(model, max_norm=2.0)
        assert torch.allclose(model.weight.grad, torch.full((4, 4), 0.5), atol=1e-5)

    def test_no_clip_when_below_max(self):
        model = self._make_model_with_grad(1.0)
        original_grad = model.weight.grad.clone()
        clip_grad_norm_(model, max_norm=10.0)
        assert torch.allclose(model.weight.grad, original_grad)

    def test_no_grads_returns_zero(self):
        model = torch.nn.Linear(4, 4, bias=False)
        norm = clip_grad_norm_(model, max_norm=1.0)
        assert norm.item() == 0.0


class TestAgreeAcrossRanks:
    """``agree_across_ranks`` when its all-reduce raises, as it does on a rank that waited in it
    past the group's timeout."""

    TIMED_OUT = "Timed out waiting 5000ms for send operation to complete"

    @staticmethod
    def _all_reduce_raises(monkeypatch, failure: BaseException) -> None:
        """Make this rank 0 of 2 in a process group whose all-reduce raises ``failure``."""

        def all_reduce(tensor, group=None):
            raise failure

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
        monkeypatch.setattr(dist, "all_reduce", all_reduce)

    @pytest.fixture
    def collective_error(self, monkeypatch) -> RuntimeError:
        """Make this rank 0 of 2 in a process group whose all-reduce raises the returned error."""
        error = RuntimeError(self.TIMED_OUT)
        self._all_reduce_raises(monkeypatch, error)
        return error

    def test_a_rank_with_an_error_raises_it_noting_the_failure(self, collective_error):
        error = OSError(28, "No space left on device")
        with pytest.raises(OSError) as raised:
            agree_across_ranks(error, "Checkpoint save")
        assert raised.value is error
        assert error.__notes__ == [
            f"Checkpoint save could not be agreed across ranks: RuntimeError: {self.TIMED_OUT}"
        ]
        assert error.__cause__ is None
        assert error.__context__ is None

    def test_a_rank_without_an_error_raises_the_failure_naming_what(self, collective_error):
        with pytest.raises(RuntimeError) as raised:
            agree_across_ranks(None, "Checkpoint save")
        assert raised.value is collective_error
        assert collective_error.__notes__ == [
            "Checkpoint save succeeded on this rank but could not be agreed across ranks"
        ]

    def test_an_error_keeps_the_cause_it_already_has(self, collective_error):
        cause = ValueError("weights must sum to > 0")
        error = ValueError("Data phase at step 0: weights must sum to > 0")
        error.__cause__ = cause
        with pytest.raises(ValueError) as raised:
            agree_across_ranks(error, "Data pipeline build")
        assert raised.value is error
        assert error.__cause__ is cause
        assert error.__notes__ == [
            f"Data pipeline build could not be agreed across ranks: RuntimeError: {self.TIMED_OUT}"
        ]

    def test_an_interrupt_still_raises_the_ranks_own_error(self, monkeypatch):
        self._all_reduce_raises(monkeypatch, KeyboardInterrupt())
        cause = ValueError("weights must sum to > 0")
        error = ValueError("Data phase at step 0: weights must sum to > 0")
        error.__cause__ = cause
        with pytest.raises((ValueError, KeyboardInterrupt)) as raised:
            agree_across_ranks(error, "Data pipeline build")
        assert raised.value is error
        assert error.__cause__ is cause
        assert error.__notes__ == [
            "Data pipeline build could not be agreed across ranks: KeyboardInterrupt"
        ]

    def test_a_failure_python_prints_on_several_lines_is_noted_whole(self, monkeypatch):
        failure = SyntaxError("bad syntax", ("generated.py", 3, 1, "x =\n"))
        self._all_reduce_raises(monkeypatch, failure)
        error = OSError(28, "No space left on device")
        with pytest.raises(OSError) as raised:
            agree_across_ranks(error, "Checkpoint save")
        assert raised.value is error
        (note,) = error.__notes__
        assert note.startswith("Checkpoint save could not be agreed across ranks: ")
        assert 'File "generated.py", line 3' in note
        assert note.endswith("\nSyntaxError: bad syntax")

    @pytest.mark.parametrize(
        ("kwargs", "device"),
        [({}, "cpu"), ({"device": torch.device("cuda", 3)}, torch.device("cuda", 3))],
        ids=["default", "gpu"],
    )
    def test_the_flags_are_made_on_the_given_device(self, monkeypatch, kwargs, device):
        """The flags go to the all-reduce on ``device``, the CPU by default, and a rank
        without an error raises naming the ranks whose flag came back set."""
        zeros = torch.zeros
        made: list = []

        def zeros_on_cpu(*size, device, **rest):
            made.append(device)
            return zeros(*size, **rest)

        def all_reduce(tensor, group=None):
            tensor[0] = 1

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)
        monkeypatch.setattr(dist, "all_reduce", all_reduce)
        monkeypatch.setattr(torch, "zeros", zeros_on_cpu)
        with pytest.raises(RuntimeError, match=r"^Pipeline stage build failed on ranks \[0\]$"):
            agree_across_ranks(None, "Pipeline stage build", **kwargs)
        assert made == [device]


class TestBuildBlockTPPlan:
    def test_plan_with_sequence_parallel(self):
        """Plan should include SequenceParallel for norms and Shard(1) layouts."""
        block = _make_block()
        plan = _build_block_tp_plan(block, sequence_parallel=True)
        assert "attention_norm" in plan
        assert "mlp_norm" in plan
        assert "attention.q_proj" in plan
        assert "attention.o_proj" in plan
        assert "mlp.down_proj" in plan

    def test_plan_without_sequence_parallel(self):
        """Plan should NOT include SequenceParallel norms in basic TP mode."""
        block = _make_block()
        plan = _build_block_tp_plan(block, sequence_parallel=False)
        assert "attention_norm" not in plan
        assert "mlp_norm" not in plan
        assert "attention.q_proj" in plan
        assert "attention.o_proj" in plan

    def test_swiglu_includes_gate_proj(self):
        """SwiGLU blocks should shard both gate_proj and up_proj."""
        block = _make_block(activation="silu")
        plan = _build_block_tp_plan(block, sequence_parallel=False)
        assert "mlp.gate_proj" in plan
        assert "mlp.up_proj" in plan
        assert "mlp.down_proj" in plan

    def test_standard_mlp_excludes_gate_proj(self):
        """Standard MLP blocks should only shard up_proj, not gate_proj."""
        block = _make_block(activation="relu")
        plan = _build_block_tp_plan(block, sequence_parallel=False)
        assert "mlp.gate_proj" not in plan
        assert "mlp.up_proj" in plan
        assert "mlp.down_proj" in plan

    def test_all_attention_projections_present(self):
        """All four attention projections should be in the plan."""
        block = _make_block()
        plan = _build_block_tp_plan(block, sequence_parallel=False)
        for proj in [
            "attention.q_proj",
            "attention.k_proj",
            "attention.v_proj",
            "attention.o_proj",
        ]:
            assert proj in plan, f"{proj} missing from plan"

    def test_plan_key_count_with_sp(self):
        """With SP + SwiGLU: 2 norms + 4 attn + 3 mlp = 9 entries."""
        block = _make_block(activation="silu")
        plan = _build_block_tp_plan(block, sequence_parallel=True)
        assert len(plan) == 9

    def test_plan_key_count_without_sp(self):
        """Without SP + SwiGLU: 4 attn + 3 mlp = 7 entries (no norms)."""
        block = _make_block(activation="silu")
        plan = _build_block_tp_plan(block, sequence_parallel=False)
        assert len(plan) == 7

    @pytest.mark.parametrize(
        ("activation", "projections"),
        [
            pytest.param("silu", ("gate_proj", "up_proj", "down_proj"), id="swiglu"),
            pytest.param("relu", ("up_proj", "down_proj"), id="standard"),
        ],
    )
    def test_moma_block_plan_splits_every_expert(self, activation, projections):
        """A MoMa block's plan has its four attention projections and every expert's
        projections, each key naming a Linear: ``gate_proj`` and ``up_proj`` column-wise and
        ``down_proj`` row-wise, with replicated layouts with or without SequenceParallel,
        since an expert runs on the tokens its router picked from the whole sequence. The
        routers get no entry."""
        block = MoMaBlock(
            ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=128, activation=activation),
            modalities=("image", "text"),
            experts_per_modality={"image": 2, "text": 3},
            capacity_factor_per_modality={"image": 0.5, "text": 0.5},
            gumbel_noise=False,
            layer_idx=0,
        )
        attention = {f"attention.{name}_proj" for name in "qkvo"}
        experts = {
            f"mlp.experts.{modality}.experts.{i}.{name}"
            for modality, count in (("image", 2), ("text", 3))
            for i in range(count)
            for name in projections
        }
        plan = _build_block_tp_plan(block, sequence_parallel=False)
        assert set(plan) == attention | experts
        assert all(isinstance(block.get_submodule(key), torch.nn.Linear) for key in plan)
        with_sp = _build_block_tp_plan(block, sequence_parallel=True)
        assert set(with_sp) == attention | experts | {"attention_norm", "mlp_norm"}
        for each in (plan, with_sp):
            for key in experts:
                style = each[key]
                if key.endswith("down_proj"):
                    assert type(style) is RowwiseParallel, key
                    assert style.input_layouts == (Shard(-1),), key
                    assert style.output_layouts == (Replicate(),), key
                else:
                    assert type(style) is ColwiseParallel, key
                    assert style.input_layouts == (Replicate(),), key
                    assert style.output_layouts == (Shard(-1),), key


class TestApplyTensorParallelSequenceParallel:
    """``apply_tensor_parallel`` takes the sequence-parallel decision from
    ``ModelConfig.tp_sequence_parallel``, which config validation reads too."""

    @staticmethod
    def _config(num_experts: int = 0, tie_embeddings: bool = False) -> ModelConfig:
        return ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            vocab_size=128,
            moe=MoEConfig(num_experts=num_experts, top_k=1),
            tie_embeddings=tie_embeddings,
        )

    @staticmethod
    def _sequence_parallel_norms(monkeypatch, model) -> tuple[list[bool], bool]:
        """Whether each block's norms, and the final norm, get ``SequenceParallel``."""
        calls = []
        monkeypatch.setattr(tensor_parallel, "get_tp_mesh", lambda mesh: mesh)
        monkeypatch.setattr(
            tensor_parallel,
            "parallelize_module",
            lambda module, mesh, plan: calls.append((module, plan)),
        )
        tensor_parallel.apply_tensor_parallel(model, SimpleNamespace(size=lambda: 1))
        blocks = [
            isinstance(plan.get("attention_norm"), SequenceParallel)
            and isinstance(plan.get("mlp_norm"), SequenceParallel)
            for module, plan in calls
            if isinstance(module, TransformerBlock)
        ]
        final = any(
            isinstance(plan.get("norm"), SequenceParallel)
            for module, plan in calls
            if module is model
        )
        return blocks, final

    @pytest.mark.parametrize(
        ("num_experts", "tie_embeddings"),
        [
            pytest.param(0, False, id="dense-untied"),
            pytest.param(2, False, id="moe"),
            pytest.param(0, True, id="tied"),
        ],
    )
    def test_norms_get_sequence_parallel_as_the_config_says(
        self, monkeypatch, num_experts, tie_embeddings
    ):
        config = self._config(num_experts, tie_embeddings)
        blocks, final = self._sequence_parallel_norms(monkeypatch, Transformer(config))
        expected = config.tp_sequence_parallel
        assert blocks == [expected, expected]
        assert final is expected

    def test_a_pipeline_stage_runs_without_sequence_parallel(self, monkeypatch):
        """Pipeline stages hand plain tensors to each other, so even a dense untied model's
        stage gets no ``SequenceParallel``."""
        stage = PipelineStageModule(self._config(), stage_id=1, num_stages=2, layer_range=(1, 2))
        blocks, final = self._sequence_parallel_norms(monkeypatch, stage)
        assert blocks == [False]
        assert final is False

    @pytest.mark.parametrize(
        ("tie_embeddings", "is_moe", "expected"),
        [
            pytest.param(False, False, True, id="dense-untied"),
            pytest.param(False, True, False, id="moe"),
            pytest.param(True, False, False, id="tied"),
        ],
    )
    def test_a_config_without_the_property_keeps_the_tie_and_moe_rule(
        self, monkeypatch, tie_embeddings, is_moe, expected
    ):
        """A model whose config has no ``tp_sequence_parallel`` gets the rule it had before
        the property existed."""
        model = Transformer(self._config())
        model.config = SimpleNamespace(tie_embeddings=tie_embeddings, is_moe=is_moe)
        blocks, final = self._sequence_parallel_norms(monkeypatch, model)
        assert blocks == [expected, expected]
        assert final is expected


def _cross_attention_model(
    *, tie_embeddings: bool = True, activation: str = "silu", num_experts: int = 0
) -> Transformer:
    """A small cross-attention Transformer with a cross-attention block after each layer."""
    config = ModelConfig(
        dim=64,
        n_layers=2,
        n_heads=4,
        vocab_size=128,
        activation=activation,
        moe=MoEConfig(num_experts=num_experts, top_k=1),
        tie_embeddings=tie_embeddings,
    )
    return Transformer(config, vlm_config=CrossAttentionConfig(cross_attention_every_n_layers=1))


class TestBuildCrossAttentionTPPlan:
    """``apply_tensor_parallel`` gives each cross-attention block a plan of its own: the heads
    and the MLP's hidden dim split across TP ranks, with replicated activations, since the
    blocks run without sequence parallelism."""

    @staticmethod
    def _record(monkeypatch) -> list[tuple[torch.nn.Module, dict]]:
        """The ``(module, plan)`` of every ``parallelize_module`` call, which then does nothing."""
        calls = []
        monkeypatch.setattr(tensor_parallel, "get_tp_mesh", lambda mesh: mesh)
        monkeypatch.setattr(
            tensor_parallel,
            "parallelize_module",
            lambda module, mesh, plan: calls.append((module, plan)),
        )
        return calls

    @pytest.mark.parametrize(
        ("activation", "column"),
        [
            pytest.param("silu", {"mlp.gate_proj", "mlp.up_proj"}, id="swiglu"),
            pytest.param("gelu", {"mlp.up_proj"}, id="standard"),
        ],
    )
    def test_plan_splits_the_heads_and_the_mlp_hidden_dim(self, activation, column):
        block = _cross_attention_model(activation=activation).cross_attention_layers["0"]
        plan = tensor_parallel._build_cross_attention_tp_plan(block)
        column = column | {"attn.q_proj", "attn.k_proj", "attn.v_proj"}
        row = {"attn.o_proj", "mlp.down_proj"}
        assert set(plan) == column | row
        for name in column:
            assert type(plan[name]) is ColwiseParallel, name
            assert plan[name].input_layouts == (Replicate(),), name
        for name in row:
            assert type(plan[name]) is RowwiseParallel, name
            assert plan[name].output_layouts == (Replicate(),), name

    @pytest.mark.parametrize(
        ("tie_embeddings", "num_experts"),
        [pytest.param(True, 0, id="tied"), pytest.param(False, 2, id="moe")],
    )
    def test_every_cross_attention_block_gets_its_plan(
        self, monkeypatch, tie_embeddings, num_experts
    ):
        model = _cross_attention_model(tie_embeddings=tie_embeddings, num_experts=num_experts)
        calls = self._record(monkeypatch)
        tensor_parallel.apply_tensor_parallel(model, SimpleNamespace(size=lambda: 2))
        planned = {id(module): set(plan) for module, plan in calls}
        blocks = list(model.cross_attention_layers.values())
        assert len(blocks) == 2
        for block in blocks:
            assert planned[id(block)] == set(tensor_parallel._build_cross_attention_tp_plan(block))

    def test_sequence_parallelism_is_refused_before_the_model_is_touched(self, monkeypatch):
        """A dense model with untied embeddings would run sequence parallelism, which the
        cross-attention blocks have no plan for."""
        model = _cross_attention_model(tie_embeddings=False)
        calls = self._record(monkeypatch)
        with pytest.raises(ValueError, match="cross-attention blocks, which have no sequence"):
            tensor_parallel.apply_tensor_parallel(model, SimpleNamespace(size=lambda: 2))
        assert calls == []
        assert model.token_embedding is not None
        assert not model.token_embedding._forward_hooks


class TestDetectIBInterface:
    def _mock_ip_output(self, stdout: str):
        """Create a mock for subprocess.run returning the given stdout."""
        from unittest.mock import MagicMock

        result = MagicMock()
        result.stdout = stdout
        return result

    def test_detects_ib0(self):
        """Should return 'ib0' when it's UP with an IP address."""
        output = (
            "lo               UNKNOWN        127.0.0.1/8\n"
            "eth0             UP             10.0.0.1/24\n"
            "ib0              UP             172.16.0.1/16\n"
        )
        with patch("subprocess.run", return_value=self._mock_ip_output(output)):
            assert _detect_ib_interface() == "ib0"

    def test_detects_first_ib_interface(self):
        """Should return the first UP IB interface when multiple exist."""
        output = (
            "ib0              DOWN           \n"
            "ib1              UP             172.16.1.1/16\n"
            "ib2              UP             172.16.2.1/16\n"
        )
        with patch("subprocess.run", return_value=self._mock_ip_output(output)):
            assert _detect_ib_interface() == "ib1"

    def test_returns_none_when_no_ib(self):
        """Should return None when no IB interfaces exist."""
        output = (
            "lo               UNKNOWN        127.0.0.1/8\n"
            "eth0             UP             10.0.0.1/24\n"
        )
        with patch("subprocess.run", return_value=self._mock_ip_output(output)):
            assert _detect_ib_interface() is None

    def test_returns_none_when_ib_down(self):
        """Should return None when IB interface exists but is DOWN."""
        output = "ib0              DOWN           \neth0             UP             10.0.0.1/24\n"
        with patch("subprocess.run", return_value=self._mock_ip_output(output)):
            assert _detect_ib_interface() is None

    def test_returns_none_on_subprocess_error(self):
        """Should return None if ip command fails."""
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert _detect_ib_interface() is None


class TestSetNcclEnv:
    def test_sets_ib_env_vars(self):
        """Should set NCCL and GLOO socket interface when IB is detected."""
        env = {}
        with (
            patch.dict(os.environ, env, clear=True),
            patch("kempnerforge.distributed.setup._detect_ib_interface", return_value="ib0"),
        ):
            _set_nccl_env()
            assert os.environ["NCCL_SOCKET_IFNAME"] == "ib0"
            assert os.environ["GLOO_SOCKET_IFNAME"] == "ib0"
            assert os.environ["NCCL_IB_DISABLE"] == "0"

    def test_respects_existing_nccl_socket_ifname(self):
        """Should not override NCCL_SOCKET_IFNAME if already set."""
        env = {"NCCL_SOCKET_IFNAME": "eth0"}
        with patch.dict(os.environ, env, clear=True):
            _set_nccl_env()
            assert os.environ["NCCL_SOCKET_IFNAME"] == "eth0"
            assert os.environ["GLOO_SOCKET_IFNAME"] == "eth0"

    def test_no_ib_detected(self):
        """Should not set socket ifname when no IB interface is found."""
        env = {}
        with (
            patch.dict(os.environ, env, clear=True),
            patch("kempnerforge.distributed.setup._detect_ib_interface", return_value=None),
        ):
            _set_nccl_env()
            assert "NCCL_SOCKET_IFNAME" not in os.environ
            assert "GLOO_SOCKET_IFNAME" not in os.environ
            assert os.environ["NCCL_IB_DISABLE"] == "0"


class TestGetWorldInfo:
    def test_defaults_to_single_process(self):
        """Should return (0, 0, 1) when no env vars are set."""
        env = {}
        with patch.dict(os.environ, env, clear=True):
            rank, local_rank, world_size = get_world_info()
            assert (rank, local_rank, world_size) == (0, 0, 1)

    def test_reads_torchrun_env(self):
        """Should read RANK/LOCAL_RANK/WORLD_SIZE from torchrun."""
        env = {"RANK": "3", "LOCAL_RANK": "1", "WORLD_SIZE": "8"}
        with patch.dict(os.environ, env, clear=True):
            rank, local_rank, world_size = get_world_info()
            assert (rank, local_rank, world_size) == (3, 1, 8)

    def test_falls_back_to_slurm_env(self):
        """Should fall back to SLURM_PROCID/SLURM_LOCALID/SLURM_NTASKS."""
        env = {"SLURM_PROCID": "5", "SLURM_LOCALID": "2", "SLURM_NTASKS": "32"}
        with patch.dict(os.environ, env, clear=True):
            rank, local_rank, world_size = get_world_info()
            assert (rank, local_rank, world_size) == (5, 2, 32)

    def test_torchrun_takes_precedence_over_slurm(self):
        """torchrun env vars should take precedence over SLURM vars."""
        env = {
            "RANK": "1",
            "LOCAL_RANK": "1",
            "WORLD_SIZE": "4",
            "SLURM_PROCID": "99",
            "SLURM_LOCALID": "99",
            "SLURM_NTASKS": "99",
        }
        with patch.dict(os.environ, env, clear=True):
            rank, local_rank, world_size = get_world_info()
            assert (rank, local_rank, world_size) == (1, 1, 4)

    def test_sets_standard_env_vars(self):
        """Should set RANK/LOCAL_RANK/WORLD_SIZE for PyTorch env:// rendezvous."""
        env = {"SLURM_PROCID": "5", "SLURM_LOCALID": "2", "SLURM_NTASKS": "32"}
        with patch.dict(os.environ, env, clear=True):
            get_world_info()
            assert os.environ["RANK"] == "5"
            assert os.environ["LOCAL_RANK"] == "2"
            assert os.environ["WORLD_SIZE"] == "32"


class TestDefaultMpPolicy:
    def test_cast_forward_inputs_is_set(self):
        """The VLM path relies on ``cast_forward_inputs=True`` so adapter
        outputs reach the sharded transformer in matching dtype. Pin the
        contract here so a downgrade in policy defaults can't slip in."""
        from kempnerforge.distributed.parallel import default_mp_policy

        policy = default_mp_policy(torch.bfloat16)
        assert policy.param_dtype == torch.bfloat16
        assert policy.reduce_dtype == torch.float32
        assert policy.cast_forward_inputs is True

    def test_param_dtype_passes_through(self):
        from kempnerforge.distributed.parallel import default_mp_policy

        assert default_mp_policy(torch.float32).param_dtype == torch.float32


class TestApplyFsdpVLMGuards:
    def test_no_dp_mesh_is_noop(self):
        """``has_dp_mesh`` returns False -> early return, no fully_shard call."""
        from unittest.mock import MagicMock

        from kempnerforge.distributed.parallel import _apply_fsdp_vlm

        fake_mesh = MagicMock()
        fake_mesh.mesh_dim_names = ("tp",)
        wrapper = MagicMock()
        _apply_fsdp_vlm(wrapper, fake_mesh, mp_policy=None, encoder_frozen=False)

    def test_assert_on_non_vlm_wrapper(self):
        """Past the dp-mesh guard, the function asserts the input type."""
        from unittest.mock import MagicMock

        from kempnerforge.distributed.parallel import _apply_fsdp_vlm

        fake_mesh = MagicMock()
        fake_mesh.mesh_dim_names = ("dp_shard",)
        with pytest.raises(AssertionError, match="VLMWrapper"):
            _apply_fsdp_vlm(MagicMock(), fake_mesh, mp_policy=None, encoder_frozen=False)


class TestBuildParallelModelVLM:
    def _vlm_configs(self, max_seq_len: int = 64, max_text_len: int = 32, num_tokens: int = 8):
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import VLMConfig

        return (
            ModelConfig(
                dim=64,
                n_layers=2,
                n_heads=4,
                n_kv_heads=4,
                vocab_size=256,
                max_seq_len=max_seq_len,
            ),
            VisionEncoderConfig(type="random", feature_dim=96, num_tokens=num_tokens),
            AdapterConfig(),
            VLMConfig(max_text_len=max_text_len),
        )

    def test_dispatches_to_vlm_branch(self):
        """Passing a non-None ``vlm_config`` routes through ``_build_vlm`` and
        returns a ``VLMWrapper`` (not a bare Transformer)."""
        from kempnerforge.distributed.parallel import build_parallel_model
        from kempnerforge.model.vlm import VLMWrapper

        mc, vc, ac, lc = self._vlm_configs()
        model = build_parallel_model(
            mc,
            torch.device("cpu"),
            device_mesh=None,
            vision_config=vc,
            adapter_config=ac,
            vlm_config=lc,
        )
        assert isinstance(model, VLMWrapper)

    def test_param_dtype_applied_to_transformer_and_adapter(self):
        from kempnerforge.distributed.parallel import build_parallel_model

        mc, vc, ac, lc = self._vlm_configs()
        model = build_parallel_model(
            mc,
            torch.device("cpu"),
            device_mesh=None,
            vision_config=vc,
            adapter_config=ac,
            vlm_config=lc,
            param_dtype=torch.bfloat16,
        )
        assert model.transformer.token_embedding.embedding.weight.dtype == torch.bfloat16
        assert model.adapter.proj1.weight.dtype == torch.bfloat16

    def test_max_seq_len_too_short_raises(self):
        """Cross-check: ``num_image_tokens + max_text_len > max_seq_len`` raises."""
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import VLMConfig
        from kempnerforge.distributed.parallel import build_parallel_model

        mc = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=4,
            vocab_size=256,
            max_seq_len=32,
        )
        vc = VisionEncoderConfig(type="random", feature_dim=96, num_tokens=0)
        ac = AdapterConfig()
        lc = VLMConfig(max_text_len=24)
        with pytest.raises(ValueError, match="max_seq_len.*insufficient"):
            build_parallel_model(
                mc,
                torch.device("cpu"),
                device_mesh=None,
                vision_config=vc,
                adapter_config=ac,
                vlm_config=lc,
            )

    def test_frozen_encoder_set_to_eval(self):
        """When all freeze specs target the vision encoder with frozen=True,
        the encoder is switched to eval() and its params have requires_grad=False."""
        from kempnerforge.distributed.parallel import build_parallel_model

        mc, vc, ac, lc = self._vlm_configs()
        model = build_parallel_model(
            mc,
            torch.device("cpu"),
            device_mesh=None,
            vision_config=vc,
            adapter_config=ac,
            vlm_config=lc,
        )
        assert model.vision_encoder.training is False
        assert all(not p.requires_grad for p in model.vision_encoder.parameters())

    def test_partially_unfrozen_encoder_stays_in_train_mode(self):
        """An unfrozen spec under vision_encoder keeps the encoder in train mode.

        The random encoder has no parameter a pattern could match, so the spec names its
        buffer through an alias, which the build's pattern check leaves alone.
        """
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import DEFAULT_MODULE_PATTERNS, FreezeSpec, VLMConfig
        from kempnerforge.distributed.parallel import build_parallel_model

        mc = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=4,
            vocab_size=256,
            max_seq_len=64,
        )
        vc = VisionEncoderConfig(type="random", feature_dim=96, num_tokens=8)
        ac = AdapterConfig()
        lc = VLMConfig(
            max_text_len=32,
            freeze=[
                FreezeSpec("vision_encoder", True),
                FreezeSpec("vision_encoder.anchor", False),
            ],
            module_patterns={
                **DEFAULT_MODULE_PATTERNS,
                "vision_encoder.anchor": ["vision_encoder._anchor"],
            },
        )
        model = build_parallel_model(
            mc,
            torch.device("cpu"),
            device_mesh=None,
            vision_config=vc,
            adapter_config=ac,
            vlm_config=lc,
        )
        assert model.vision_encoder.training is True

    def test_dispatch_falls_through_for_non_vlm(self):
        """Sanity: omitting vlm_config builds a plain Transformer."""
        from kempnerforge.distributed.parallel import build_parallel_model

        cfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=4, vocab_size=256)
        model = build_parallel_model(cfg, torch.device("cpu"), device_mesh=None)
        from kempnerforge.model.transformer import Transformer

        assert isinstance(model, Transformer)


class TestFsdpWrapTransformerBlocksHelper:
    """Exercise the EP-MoE detection branch without touching FSDP2.

    The helper inspects ``layer`` types with ``_has_ep_moe`` to decide between
    block-level and per-sub-module wrap. We can verify the branching by
    monkey-patching ``fully_shard`` to record what it was called with.
    """

    def test_dense_blocks_get_block_level_wrap(self, monkeypatch):
        from unittest.mock import MagicMock

        import kempnerforge.distributed.parallel as parallel_mod
        from kempnerforge.distributed.parallel import (
            _fsdp_wrap_transformer_blocks,
            default_mp_policy,
        )
        from kempnerforge.model.transformer import Transformer

        captured: list[object] = []

        def fake_fully_shard(mod, **kwargs):  # noqa: ARG001
            captured.append(mod)

        monkeypatch.setattr(parallel_mod, "fully_shard", fake_fully_shard)

        cfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=4, vocab_size=256)
        transformer = Transformer(cfg)
        ep_sub = _fsdp_wrap_transformer_blocks(
            transformer, MagicMock(), default_mp_policy(), reshard_after_forward=True
        )
        assert ep_sub == 0
        assert len(captured) == 2
        for layer in captured:
            assert isinstance(layer, TransformerBlock)


class TestApplyFsdp2GuardedAttributes:
    """Drive the public ``apply_fsdp2`` over the three states of
    ``cross_attention_layers``: absent, empty, populated.

    ``fully_shard`` is monkeypatched and the mesh is a mock, so these run on CPU
    with no process group. Going through ``apply_fsdp2`` rather than the block
    helper is deliberate: it is the call site every run takes, and it also covers
    the top-level wrap the helper does not perform.
    """

    def _capture(self, monkeypatch):
        import kempnerforge.distributed.parallel as parallel_mod

        captured: list[object] = []

        def fake_fully_shard(mod, **kwargs):  # noqa: ARG001
            captured.append(mod)

        monkeypatch.setattr(parallel_mod, "fully_shard", fake_fully_shard)
        return captured

    def _dp_mesh(self):
        from unittest.mock import MagicMock

        mesh = MagicMock()
        mesh.mesh_dim_names = ("dp_shard",)
        return mesh

    def test_pipeline_stage_module_is_wrapped(self, monkeypatch):
        """A PipelineStageModule defines no ``cross_attention_layers``.

        Before the guard, every ``pp > 1`` run raised AttributeError here.
        """
        from kempnerforge.distributed.parallel import apply_fsdp2
        from kempnerforge.distributed.pipeline_parallel import build_stage_module

        captured = self._capture(monkeypatch)
        cfg = ModelConfig(dim=64, n_layers=4, n_heads=4, n_kv_heads=4, vocab_size=256)
        stage = build_stage_module(cfg, pp_rank=0, pp_size=2)
        assert not hasattr(stage, "cross_attention_layers")

        apply_fsdp2(stage, self._dp_mesh(), reshard_after_forward=False)

        assert len(captured) == 3
        assert all(isinstance(m, TransformerBlock) for m in captured[:2])
        assert captured[-1] is stage

    def test_cross_attention_blocks_are_wrapped(self, monkeypatch):
        """Populated ``cross_attention_layers`` -- the loop body the guard protects.

        Without a CA model the loop exits at zero iterations, so nothing ever
        wraps a CrossAttentionBlock.
        """
        from kempnerforge.config.vlm import CrossAttentionConfig
        from kempnerforge.distributed.parallel import apply_fsdp2
        from kempnerforge.model.cross_attention import CrossAttentionBlock
        from kempnerforge.model.transformer import Transformer

        captured = self._capture(monkeypatch)
        cfg = ModelConfig(dim=64, n_layers=4, n_heads=4, n_kv_heads=4, vocab_size=256)
        transformer = Transformer(
            cfg, vlm_config=CrossAttentionConfig(cross_attention_every_n_layers=2)
        )
        assert len(transformer.cross_attention_layers) == 2

        apply_fsdp2(transformer, self._dp_mesh())

        assert len(captured) == 7
        assert sum(isinstance(m, CrossAttentionBlock) for m in captured) == 2
        assert captured[-1] is transformer

    def test_empty_cross_attention_dict_wraps_nothing_extra(self, monkeypatch):
        """A plain Transformer has the attribute but it is empty."""
        from kempnerforge.distributed.parallel import apply_fsdp2
        from kempnerforge.model.transformer import Transformer

        captured = self._capture(monkeypatch)
        cfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=4, vocab_size=256)
        transformer = Transformer(cfg)
        assert len(transformer.cross_attention_layers) == 0

        apply_fsdp2(transformer, self._dp_mesh())

        assert len(captured) == 3
        assert captured[-1] is transformer
