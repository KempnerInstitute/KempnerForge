"""Unit tests for pipeline parallelism (no GPU required)."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from kempnerforge.config.schema import ModelConfig, PipelineSchedule
from kempnerforge.distributed.pipeline_parallel import (
    PipelineStageModule,
    build_stage_group,
    build_stage_module,
    compute_layer_assignment,
)
from kempnerforge.model.transformer import Transformer
from tests.gloo_ranks import gloo_group, mark, run_to_outcomes, spawn, write_outcome

PG_TIMEOUT_S = 60
"""Collective timeout of the ranks' gloo group, which bounds a stage's wait in its receive."""

STEP_DEADLINE_S = 20
"""Seconds each rank may stay in ``pipeline_step`` once every rank has entered it."""


class TestComputeLayerAssignment:
    def test_even_split(self):
        result = compute_layer_assignment(32, 4)
        assert result == [(0, 8), (8, 16), (16, 24), (24, 32)]

    def test_uneven_split(self):
        result = compute_layer_assignment(10, 3)
        assert result == [(0, 4), (4, 7), (7, 10)]

    def test_single_stage(self):
        result = compute_layer_assignment(32, 1)
        assert result == [(0, 32)]

    def test_one_layer_per_stage(self):
        result = compute_layer_assignment(4, 4)
        assert result == [(0, 1), (1, 2), (2, 3), (3, 4)]

    def test_two_stages(self):
        result = compute_layer_assignment(7, 2)
        assert result == [(0, 4), (4, 7)]

    def test_pp_exceeds_layers_raises(self):
        with pytest.raises(ValueError, match="cannot exceed"):
            compute_layer_assignment(4, 8)

    def test_all_layers_covered(self):
        """Every layer index appears in exactly one stage."""
        for n_layers in [8, 12, 17, 32]:
            for pp_size in [1, 2, 3, 4]:
                if pp_size > n_layers:
                    continue
                assignments = compute_layer_assignment(n_layers, pp_size)
                all_layers = []
                for start, end in assignments:
                    all_layers.extend(range(start, end))
                assert all_layers == list(range(n_layers))


@pytest.fixture
def small_config():
    return ModelConfig(dim=64, n_layers=8, n_heads=4, vocab_size=256, max_seq_len=32)


class TestPipelineStageModule:
    def test_first_stage_has_embedding(self, small_config):
        module = PipelineStageModule(small_config, stage_id=0, num_stages=2, layer_range=(0, 4))
        assert module.token_embedding is not None
        assert module.output_head is None
        assert module.norm is None
        assert len(module.layers) == 4

    def test_last_stage_has_output(self, small_config):
        module = PipelineStageModule(small_config, stage_id=1, num_stages=2, layer_range=(4, 8))
        assert module.token_embedding is None
        assert module.output_head is not None
        assert module.norm is not None
        assert len(module.layers) == 4

    def test_middle_stage(self):
        config = ModelConfig(dim=64, n_layers=12, n_heads=4, vocab_size=256, max_seq_len=32)
        module = PipelineStageModule(config, stage_id=1, num_stages=3, layer_range=(4, 8))
        assert module.token_embedding is None
        assert module.output_head is None
        assert module.norm is None
        assert len(module.layers) == 4

    def test_single_stage_has_everything(self, small_config):
        module = PipelineStageModule(small_config, stage_id=0, num_stages=1, layer_range=(0, 8))
        assert module.token_embedding is not None
        assert module.output_head is not None
        assert module.norm is not None
        assert len(module.layers) == 8

    def test_layer_keys_match_global_indices(self, small_config):
        """Layer keys must match the full model for DCP checkpoint compatibility."""
        module = PipelineStageModule(small_config, stage_id=1, num_stages=2, layer_range=(4, 8))
        assert list(module.layers.keys()) == ["4", "5", "6", "7"]

    def test_first_stage_forward_shape(self, small_config):
        module = PipelineStageModule(small_config, stage_id=0, num_stages=2, layer_range=(0, 4))
        tokens = torch.randint(0, 256, (2, 16))
        out = module(tokens)
        assert out.shape == (2, 16, 64)

    def test_last_stage_forward_shape(self, small_config):
        module = PipelineStageModule(small_config, stage_id=1, num_stages=2, layer_range=(4, 8))
        hidden = torch.randn(2, 16, 64)
        out = module(hidden)
        assert out.shape == (2, 16, 256)

    def test_single_stage_forward_shape(self, small_config):
        module = PipelineStageModule(small_config, stage_id=0, num_stages=1, layer_range=(0, 8))
        tokens = torch.randint(0, 256, (2, 16))
        out = module(tokens)
        assert out.shape == (2, 16, 256)

    def test_chained_forward_matches_shapes(self, small_config):
        """First stage output feeds into last stage input correctly."""
        stage0 = PipelineStageModule(small_config, stage_id=0, num_stages=2, layer_range=(0, 4))
        stage1 = PipelineStageModule(small_config, stage_id=1, num_stages=2, layer_range=(4, 8))

        tokens = torch.randint(0, 256, (2, 16))
        hidden = stage0(tokens)
        assert hidden.shape == (2, 16, 64)

        logits = stage1(hidden)
        assert logits.shape == (2, 16, 256)

    def test_stage_fewer_params_than_full_model(self, small_config):
        """Each stage has fewer parameters than the full model."""
        from kempnerforge.model.transformer import Transformer

        full_model = Transformer(small_config)
        full_params = sum(p.numel() for p in full_model.parameters())

        stage = PipelineStageModule(small_config, stage_id=0, num_stages=2, layer_range=(0, 4))
        stage_params = sum(p.numel() for p in stage.parameters())
        assert stage_params < full_params

    @pytest.mark.parametrize("stage_id,layers", [(0, (0, 4)), (1, (4, 8))], ids=["first", "last"])
    def test_a_meta_built_stage_gets_an_eager_stage_s_weights_and_tables(
        self, small_config, stage_id, layers
    ):
        """``init_weights_and_freqs`` gives a stage built on the meta device what ``__init__``
        gives one built on a real device, as the PP build with TP needs after ``to_empty``.

        With the RNG at the same state, its weights match an eager stage's reinitialized by
        ``init_weights``, and its RoPE tables, absent until then, match the eager stage's.
        """
        from kempnerforge.model.init import init_weights

        eager = PipelineStageModule(
            small_config, stage_id=stage_id, num_stages=2, layer_range=layers
        )
        torch.manual_seed(5)
        init_weights(eager, small_config)
        with torch.device("meta"):
            stage = PipelineStageModule(
                small_config, stage_id=stage_id, num_stages=2, layer_range=layers
            )
        stage.to_empty(device="cpu")
        assert stage._rope_cos is None
        torch.manual_seed(5)
        stage.init_weights_and_freqs()
        torch.testing.assert_close(stage._rope_cos, eager._rope_cos, rtol=0, atol=0)
        torch.testing.assert_close(stage._rope_sin, eager._rope_sin, rtol=0, atol=0)
        params, expected = dict(stage.named_parameters()), dict(eager.named_parameters())
        assert params.keys() == expected.keys()
        for name, param in params.items():
            torch.testing.assert_close(param, expected[name], rtol=0, atol=0, msg=name)


class TestBuildStageModule:
    def test_first_stage(self, small_config):
        stage = build_stage_module(small_config, pp_rank=0, pp_size=2)
        assert stage.is_first
        assert not stage.is_last
        assert len(stage.layers) == 4

    def test_last_stage(self, small_config):
        stage = build_stage_module(small_config, pp_rank=1, pp_size=2)
        assert not stage.is_first
        assert stage.is_last
        assert len(stage.layers) == 4

    def test_four_stages(self, small_config):
        stages = [build_stage_module(small_config, pp_rank=i, pp_size=4) for i in range(4)]
        for i, s in enumerate(stages):
            assert len(s.layers) == 2
            assert s.is_first == (i == 0)
            assert s.is_last == (i == 3)

    def test_total_layers_across_stages(self, small_config):
        """All stages together cover all layers."""
        all_keys = []
        for i in range(4):
            stage = build_stage_module(small_config, pp_rank=i, pp_size=4)
            all_keys.extend(stage.layers.keys())
        assert all_keys == [str(i) for i in range(8)]


class TestPipelineScheduleConfig:
    def test_default_schedule(self):
        from kempnerforge.config.schema import DistributedConfig

        dc = DistributedConfig()
        assert dc.pp_schedule == PipelineSchedule.schedule_1f1b

    def test_schedule_values(self):
        assert PipelineSchedule.schedule_1f1b == "1f1b"
        assert PipelineSchedule.gpipe == "gpipe"
        assert PipelineSchedule.interleaved_1f1b == "interleaved_1f1b"


class TestStageModuleDocIds:
    """``doc_ids`` reaches stages as a schedule kwarg, never as a pipe activation.

    A schedule splits kwargs into micro-batches exactly as it splits args, but
    hands them to every stage directly instead of transmitting them between
    stages. That distinction is load-bearing: ``PipelineStage`` calls
    ``requires_grad_(True)`` on every *received* buffer without checking dtype,
    so an integer tensor on the pipe raises as soon as a backward pass exists.

    The end-to-end assertions -- forward parity against a single GPU, and a real
    training step -- need live ranks and live in ``tests/distributed/test_pp.py``.

    FlexAttention has no CPU backward in torch 2.11 and raises as soon as an
    input requires grad, so the flex cases run under ``torch.no_grad()``, the
    same constraint ``tests/unit/test_packing.py`` works under.
    """

    @staticmethod
    def _doc_ids(batch: int, seq_len: int) -> torch.Tensor:
        """Two documents per row, split down the middle."""
        half = seq_len // 2
        return torch.tensor([[0] * half + [1] * (seq_len - half)] * batch)

    @pytest.mark.parametrize("stage_id,layers", [(0, (0, 4)), (1, (4, 8))], ids=["first", "last"])
    def test_forward_returns_a_bare_tensor(self, small_config, stage_id, layers):
        """Nothing rides the pipe but the hidden states -- with or without doc_ids.

        Returning a tuple is how the first attempt at this broke: every extra
        element becomes an inter-stage activation that the backward pass tries
        to grade, which an int64 tensor cannot survive.
        """
        module = PipelineStageModule(
            small_config, stage_id=stage_id, num_stages=2, layer_range=layers
        )
        x = (
            torch.randint(0, 256, (2, 16))
            if stage_id == 0
            else torch.randn(2, 16, small_config.dim)
        )
        for kwargs in ({}, {"doc_ids": self._doc_ids(2, 16)}):
            out = module(x, **kwargs)
            assert isinstance(out, torch.Tensor), f"{kwargs.keys()} produced {type(out)}"

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    def test_doc_ids_reach_attention(self, backend):
        """Packed output must differ from unpacked on the same weights and tokens.

        This is the assertion that would have caught the original bug. A shape
        check still passes if ``doc_ids`` is accepted and then dropped on the
        floor, which is exactly how the leak stayed invisible -- labels carry
        -100 at boundaries, so the loss curve looks fine.
        """
        config = ModelConfig(
            dim=64,
            n_layers=8,
            n_heads=4,
            vocab_size=256,
            max_seq_len=32,
            attention_backend=backend,
        )
        torch.manual_seed(0)
        module = PipelineStageModule(config, stage_id=0, num_stages=2, layer_range=(0, 4))
        tokens = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(7))

        with torch.no_grad():
            packed = module(tokens, self._doc_ids(2, 16))
            unpacked = module(tokens)

        assert not torch.allclose(packed, unpacked, rtol=1e-3, atol=1e-3)

    def test_flex_stage_matches_sdpa_stage(self):
        """The BlockMask a stage builds for itself means what the dense mask means.

        A ``BlockMask`` is not a tensor, so it could not be transmitted between
        stages even if integers could; each stage constructs its own from the
        ``doc_ids`` it was handed. This checks that construction agrees with the
        dense-mask path on identical weights.
        """

        def stage(backend: str) -> PipelineStageModule:
            config = ModelConfig(
                dim=64,
                n_layers=8,
                n_heads=4,
                vocab_size=256,
                max_seq_len=32,
                attention_backend=backend,
            )
            torch.manual_seed(0)
            return PipelineStageModule(config, stage_id=0, num_stages=2, layer_range=(0, 4))

        tokens = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(7))
        doc_ids = self._doc_ids(2, 16)
        with torch.no_grad():
            out_sdpa = stage("sdpa")(tokens, doc_ids)
            out_flex = stage("flex")(tokens, doc_ids)
        torch.testing.assert_close(out_flex, out_sdpa)


class TestStageModuleGroupIds:
    """``attention_group_ids`` reach a stage's mask as ``doc_ids`` do, as a schedule kwarg.

    Forward only, for the reason ``TestStageModuleDocIds`` gives. A real pipeline step
    with the ids runs in ``tests/unit/test_pipeline_grad_clip.py``.
    """

    @staticmethod
    def _ids(batch: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Two documents per row, each opening with a group of four tokens."""
        half = seq_len // 2
        doc_ids = torch.tensor([[0] * half + [1] * (seq_len - half)] * batch)
        groups = torch.full((batch, seq_len), -1, dtype=torch.long)
        groups[:, :4] = 0
        groups[:, half : half + 4] = 1
        return doc_ids, groups

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    def test_two_stages_match_the_full_model(self, backend):
        """Given the batch's doc and group ids, the stages compute the full model's logits.

        Without the group ids they compute other logits, so the groups take part in the match.
        """
        config = ModelConfig(
            dim=64,
            n_layers=8,
            n_heads=4,
            vocab_size=256,
            max_seq_len=32,
            attention_backend=backend,
        )
        torch.manual_seed(0)
        reference = Transformer(config)
        weights = reference.state_dict()
        stages = []
        for pp_rank in range(2):
            stage = build_stage_module(config, pp_rank=pp_rank, pp_size=2)
            stage.load_state_dict({k: v for k, v in weights.items() if k in stage.state_dict()})
            stages.append(stage)
        tokens = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(7))
        doc_ids, groups = self._ids(2, 16)

        def pipelined(**ids: torch.Tensor) -> torch.Tensor:
            return stages[1](stages[0](tokens, **ids), **ids)

        with torch.no_grad():
            grouped = pipelined(doc_ids=doc_ids, attention_group_ids=groups)
            expected = reference(tokens, doc_ids=doc_ids, attention_group_ids=groups)
            causal = pipelined(doc_ids=doc_ids)
        torch.testing.assert_close(grouped, expected)
        assert not torch.allclose(grouped, causal, rtol=1e-3, atol=1e-3)

    def test_group_ids_of_another_dtype_are_refused(self, small_config):
        """A stage refuses the group ids ``Transformer.forward`` refuses."""
        module = PipelineStageModule(small_config, stage_id=0, num_stages=2, layer_range=(0, 4))
        _, groups = self._ids(2, 16)
        with pytest.raises(ValueError, match="attention_group_ids.dtype must be torch.long"):
            module(torch.randint(0, 256, (2, 16)), attention_group_ids=groups.int())


def _pipeline_step_with_ids(rank: int, world: int, port: int, case: str, out_dir: str) -> None:
    """One ``pipeline_step`` of ``build_model``'s pp=2 stages on a packed batch; write its end.

    ``case`` names the batch's ids: ``"well-formed"``, or ids a stage refuses,
    ``"int32-group-ids"`` or ``"short-doc-ids"``.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            import torch.nn.functional as F

            from kempnerforge.config.schema import DistributedConfig, JobConfig, TrainConfig
            from kempnerforge.training.data_pipeline import DataPipeline
            from kempnerforge.training.entry import build_model
            from kempnerforge.training.loop import pipeline_step
            from kempnerforge.training.runtime import RuntimeContext
            from tests.unit.test_train_entry import make_session

            def loss_fn(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                return F.cross_entropy(out.flatten(0, 1).float(), target.flatten())

            micro, seq = 2, 16
            config = JobConfig(
                model=ModelConfig(dim=32, n_layers=2, n_heads=2, vocab_size=64, max_seq_len=seq),
                train=TrainConfig(
                    batch_size=micro,
                    seq_len=seq,
                    grad_accum_steps=2,
                    compile_model=False,
                    compute_precision="fp32",
                ),
                distributed=DistributedConfig(pp=2),
            )
            runtime = RuntimeContext(
                rank=rank,
                local_rank=rank,
                world_size=world,
                device=torch.device("cpu"),
                device_mesh=init_device_mesh("cpu", (2,), mesh_dim_names=("pp",)),
            )
            model, pipeline = build_model(config, runtime, loss_fn)
            doc_ids, groups = TestStageModuleGroupIds._ids(micro, seq)
            if case == "int32-group-ids":
                groups = groups.int()
            if case == "short-doc-ids":
                doc_ids = doc_ids[:, :-1]
            tokens = torch.randint(0, 64, (micro, seq), generator=torch.Generator().manual_seed(0))
            batch = {
                "input_ids": tokens,
                "labels": tokens,
                "doc_ids": doc_ids,
                "attention_group_ids": groups,
            }
            session = make_session(
                config,
                runtime=runtime,
                model=model,
                loss_fn=loss_fn,
                pipeline=pipeline,
                data=DataPipeline(dataloader=[batch] * 2),
            )
            mark(out_dir, rank)
            try:
                pipeline_step(session, 0)
                outcome = "returned"
            except Exception as e:
                outcome = f"{type(e).__name__}: {e}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


class TestPipelineStepRefusesMalformedIds:
    """``pipeline_step`` on ``build_model``'s pp=2 stages over gloo, given a packed batch's ids.

    A stage checks its ids in its forward, which the last stage reaches only once the first
    stage's activations arrive. Ids refused there alone failed the first stage and left the
    last waiting in its receive until the process-group timeout; every stage now refuses them
    before the schedule starts.
    """

    @pytest.mark.timeout(360)
    @pytest.mark.parametrize(
        ("case", "outcome"),
        [
            ("well-formed", "returned"),
            (
                "int32-group-ids",
                "ValueError: attention_group_ids.dtype must be torch.long, got torch.int32",
            ),
            (
                "short-doc-ids",
                "ValueError: doc_ids must have shape (batch, seq_len) = (4, 16), got (4, 15)",
            ),
        ],
        ids=["well-formed", "int32-group-ids", "short-doc-ids"],
    )
    def test_every_stage_ends_the_step_alike_and_at_once(self, tmp_path, case, outcome):
        """Each rank leaves the step within the deadline, the same way as the other."""
        outcomes = run_to_outcomes(
            _pipeline_step_with_ids,
            2,
            (case,),
            tmp_path / "outcomes",
            part="pipeline_step()",
            part_s=STEP_DEADLINE_S,
        )
        assert outcomes == {0: outcome, 1: outcome}


def _check_stage_group_with_pp_second(rank: int, world: int, port: int) -> None:
    """On a ``(dp_shard=2, pp=2)`` mesh, stage 0 is ranks 0 and 2, stage 1 ranks 1 and 3."""
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_shard", "pp"))
        group = build_stage_group(mesh)
        members = [0, 2] if rank % 2 == 0 else [1, 3]
        assert dist.get_process_group_ranks(group) == members
        total = torch.tensor([float(rank)])
        dist.all_reduce(total, group=group)
        assert total.item() == sum(members)


class TestBuildStageGroup:
    def test_stages_follow_the_pp_coordinate_wherever_pp_sits(self):
        """Each rank gets the ranks at its own ``pp`` coordinate, here strided, and only them."""
        spawn(_check_stage_group_with_pp_second, 4)

    @pytest.mark.parametrize("names", [("dp_shard", "tp"), None])
    def test_a_mesh_without_a_pp_dimension_is_rejected(self, names):
        with pytest.raises(ValueError, match="needs a 'pp' mesh dimension"):
            build_stage_group(SimpleNamespace(mesh_dim_names=names))
