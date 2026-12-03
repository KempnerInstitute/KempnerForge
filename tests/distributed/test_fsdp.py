"""Distributed tests for FSDP2 integration.

Run with: torchrun --nproc_per_node=4 -m pytest tests/distributed/test_fsdp.py -v
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist

from kempnerforge.config.schema import ActivationCheckpointing, ModelConfig
from kempnerforge.distributed.parallel import (
    apply_ac,
    apply_fsdp2,
    default_mp_policy,
    get_dp_mesh,
)
from kempnerforge.distributed.setup import get_world_info
from kempnerforge.model.transformer import Transformer

pytestmark = pytest.mark.skipif(
    "RANK" not in os.environ,
    reason="Requires torchrun launcher (RANK not set)",
)

SMALL_CONFIG = ModelConfig(
    dim=256, n_layers=4, n_heads=4, n_kv_heads=4, vocab_size=1000, max_seq_len=128
)


class TestInitDistributed:
    def test_mesh_created(self, distributed_env):
        mesh = distributed_env
        assert mesh is not None
        world_size = int(os.environ["WORLD_SIZE"])
        assert mesh.size() == world_size

    def test_mesh_dim_names(self, distributed_env):
        mesh = distributed_env
        assert "dp_shard" in mesh.mesh_dim_names

    def test_cuda_device_set(self):
        local_rank = int(os.environ["LOCAL_RANK"])
        assert torch.cuda.current_device() == local_rank

    def test_world_info(self):
        rank, local_rank, world_size = get_world_info()
        assert 0 <= rank < world_size
        assert 0 <= local_rank < world_size


class TestFSDP2:
    def test_apply_fsdp2(self, distributed_env):
        mesh = distributed_env
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        tokens = torch.randint(0, 1000, (2, 32), device="cuda")
        with torch.no_grad():
            out = model(tokens)
        assert out.shape == (2, 32, 1000)

    def test_fsdp2_backward(self, distributed_env):
        mesh = distributed_env
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)

        tokens = torch.randint(0, 1000, (2, 32), device="cuda")
        out = model(tokens)
        loss = out.sum()
        loss.backward()

        for name, p in model.named_parameters():
            assert p.grad is not None, f"No gradient for {name}"

    def test_fsdp2_loss_is_finite(self, distributed_env):
        mesh = distributed_env
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)

        tokens = torch.randint(0, 1000, (2, 32), device="cuda")
        out = model(tokens)
        loss = out.sum()
        assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"

    def test_fsdp2_gradient_sync(self, distributed_env):
        """Loss should be identical across DP ranks (proves gradient sync works)."""
        mesh = distributed_env
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)

        torch.manual_seed(0)
        tokens = torch.randint(0, 1000, (2, 32), device="cuda")
        out = model(tokens)
        loss = out.sum()

        loss_val = loss.detach().clone()
        all_losses = [torch.zeros_like(loss_val) for _ in range(dist.get_world_size())]
        dist.all_gather(all_losses, loss_val)
        for other in all_losses[1:]:
            assert torch.allclose(all_losses[0], other, atol=1e-3), (
                f"Losses differ across ranks: {[v.item() for v in all_losses]}"
            )

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        assert torch.isfinite(grad_norm), f"Grad norm not finite: {grad_norm}"


class TestGradReduceDtype:
    """A bf16 ``reduce_dtype`` reduces in bf16 even when the parameters are stored in fp32."""

    @staticmethod
    def _local_grads(mesh, reduce_dtype: torch.dtype) -> list[torch.Tensor]:
        torch.manual_seed(0)
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh, mp_policy=default_mp_policy(torch.bfloat16, reduce_dtype))
        torch.manual_seed(1 + dist.get_rank())
        tokens = torch.randint(0, 1000, (2, 32), device="cuda")
        model(tokens).float().mean().backward()
        grads = []
        for p in model.parameters():
            assert p.dtype == torch.float32
            assert p.grad is not None and p.grad.dtype == torch.float32
            grads.append(p.grad.to_local().flatten())
        return grads

    def test_bf16_reduce_leaves_bf16_values_in_fp32_grads(self, distributed_env):
        if dist.get_world_size() < 2:
            pytest.skip("needs at least two ranks to reduce")
        grads = torch.cat(self._local_grads(distributed_env, torch.bfloat16))
        assert torch.equal(grads, grads.bfloat16().float())

    def test_fp32_reduce_keeps_bits_bf16_cannot_hold(self, distributed_env):
        if dist.get_world_size() < 2:
            pytest.skip("needs at least two ranks to reduce")
        grads = torch.cat(self._local_grads(distributed_env, torch.float32))
        assert not torch.equal(grads, grads.bfloat16().float())

    @staticmethod
    def _accumulated_grads(
        mesh, train_reduce: str, encoder_reduce: str | None = None
    ) -> dict[str, torch.Tensor]:
        """Sharded gradients after one two-micro-step step of the training build, by part.

        A text job runs ``text_step``; with ``encoder_reduce`` a VLM job runs ``vlm_step``. The
        parts are the vision encoder, the adapter and the rest (the language model).
        """
        from kempnerforge.config.registry import registry
        from kempnerforge.config.schema import JobConfig, TrainConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import VLMConfig
        from kempnerforge.training.data_pipeline import DataPipeline
        from kempnerforge.training.entry import build_model
        from kempnerforge.training.runtime import RuntimeContext
        from tests.unit.test_grad_reduce_dtype import ENCODER, _build_linear
        from tests.unit.test_train_entry import make_session

        vlm = encoder_reduce is not None
        if vlm and ENCODER not in registry.list_vision_encoders():
            registry.register("vision_encoder", ENCODER, _build_linear)
        text_len = 16
        config = JobConfig(
            model=SMALL_CONFIG,
            train=TrainConfig(
                batch_size=2,
                seq_len=text_len if vlm else 32,
                grad_accum_steps=2,
                compile_model=False,
                fp32_master_weights=True,
                grad_reduce_dtype=train_reduce,  # type: ignore[arg-type]
                grad_clip_norm=1e9,
            ),
            vision_encoder=(
                VisionEncoderConfig(type=ENCODER, grad_reduce_dtype=encoder_reduce)  # type: ignore[arg-type]
                if vlm
                else None
            ),
            vlm=VLMConfig(max_text_len=text_len, freeze=[]) if vlm else None,
        )
        rank = dist.get_rank()
        device = torch.device("cuda", torch.cuda.current_device())
        runtime = RuntimeContext(
            rank=rank,
            local_rank=rank,
            world_size=dist.get_world_size(),
            device=device,
            device_mesh=mesh,
        )
        torch.manual_seed(0)
        model, _ = build_model(config, runtime, lambda logits, labels: logits.sum())
        torch.manual_seed(1 + rank)
        overrides = {}
        if vlm:
            batches = [
                {
                    "pixel_values": torch.randn(2, 3, 4, 4),
                    "input_ids": torch.randint(0, SMALL_CONFIG.vocab_size, (2, text_len)),
                    "labels": torch.randint(0, SMALL_CONFIG.vocab_size, (2, text_len)),
                }
                for _ in range(2)
            ]
            overrides["data"] = DataPipeline(dataloader=batches)
        session = make_session(config, model=model, runtime=runtime, **overrides)
        session.step_fn(session, 0)
        parts: dict[str, list[torch.Tensor]] = {}
        for name, p in model.named_parameters():
            assert p.dtype == torch.float32
            assert p.grad is not None and p.grad.dtype == torch.float32
            head = name.split(".")[0]
            part = head if head in ("adapter", "vision_encoder") else "lm"
            parts.setdefault(part, []).append(p.grad.to_local().flatten())
        return {part: torch.cat(grads) for part, grads in parts.items()}

    @staticmethod
    def _bf16_only(grads: torch.Tensor) -> bool:
        assert torch.isfinite(grads).all()
        return torch.equal(grads, grads.bfloat16().float())

    @staticmethod
    def _skip_every_unit(monkeypatch) -> None:
        """Make ``maybe_no_sync`` turn every unit's sync off, as it did before bf16 units synced."""
        import kempnerforge.training.grad as grad

        monkeypatch.setattr(grad, "reduces_every_micro_step", lambda unit: False)

    @pytest.mark.parametrize(
        ("train_reduce", "encoder_reduce", "bf16_parts"),
        [
            ("bf16", None, ("lm",)),
            ("bf16", "fp32", ("lm", "adapter")),
            ("fp32", "bf16", ("vision_encoder",)),
        ],
        ids=["text", "vlm_train_bf16", "vlm_encoder_bf16"],
    )
    def test_bf16_reduce_keeps_the_running_sum_out_of_bf16(
        self, distributed_env, train_reduce, encoder_reduce, bf16_parts
    ):
        """Each micro-step of a bf16-reduced unit is reduced and added into its fp32 shard,
        so some sums need fp32; the control, which skips every unit's sync until the last
        micro-step, leaves only bf16 values in those units."""
        if dist.get_world_size() < 2:
            pytest.skip("needs at least two ranks to reduce")
        grads = self._accumulated_grads(distributed_env, train_reduce, encoder_reduce)
        for part in bf16_parts:
            assert not self._bf16_only(grads[part]), part

    @pytest.mark.parametrize(
        ("train_reduce", "encoder_reduce", "bf16_parts"),
        [
            ("bf16", None, ("lm",)),
            ("bf16", "fp32", ("lm", "adapter")),
            ("fp32", "bf16", ("vision_encoder",)),
        ],
        ids=["text", "vlm_train_bf16", "vlm_encoder_bf16"],
    )
    def test_a_skipped_sync_would_hold_the_running_sum_in_bf16(
        self, distributed_env, monkeypatch, train_reduce, encoder_reduce, bf16_parts
    ):
        """The control: skipping the sync until the last micro-step leaves only bf16 values."""
        if dist.get_world_size() < 2:
            pytest.skip("needs at least two ranks to reduce")
        self._skip_every_unit(monkeypatch)
        grads = self._accumulated_grads(distributed_env, train_reduce, encoder_reduce)
        for part in bf16_parts:
            assert self._bf16_only(grads[part]), part


class TestActivationCheckpointing:
    def test_full_ac(self, distributed_env):
        mesh = distributed_env
        model = Transformer(SMALL_CONFIG).cuda()
        apply_ac(model, ActivationCheckpointing.full)
        apply_fsdp2(model, mesh)

        tokens = torch.randint(0, 1000, (2, 32), device="cuda")
        out = model(tokens)
        loss = out.sum()
        loss.backward()

        for name, p in model.named_parameters():
            assert p.grad is not None, f"No gradient for {name} with AC"

    def test_selective_ac(self, distributed_env):
        mesh = distributed_env
        model = Transformer(SMALL_CONFIG).cuda()
        apply_ac(model, ActivationCheckpointing.selective)
        apply_fsdp2(model, mesh)

        tokens = torch.randint(0, 1000, (2, 32), device="cuda")
        out = model(tokens)
        loss = out.sum()
        loss.backward()

        for name, p in model.named_parameters():
            assert p.grad is not None, f"No gradient for {name} with selective AC"


class TestGetDpMesh:
    def test_extracts_dp_shard(self, distributed_env):
        mesh = distributed_env
        dp_mesh = get_dp_mesh(mesh)
        assert dp_mesh is not None


class TestFSDP2FlexAttention:
    """Packed FlexAttention under FSDP2.

    The interaction worth checking is ``default_mp_policy``'s
    ``cast_forward_inputs=True``: at each wrapped module FSDP2 casts the
    floating-point forward inputs to bf16. The int64 ``doc_ids`` and the
    ``BlockMask`` each block receives must come through unchanged, since a
    mangled mask does not raise, it silently stops isolating documents.
    """

    SEQ = 256
    CONFIG = ModelConfig(
        dim=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=4,
        vocab_size=1000,
        max_seq_len=256,
        attention_backend="flex",
    )

    def _batch(self):
        torch.manual_seed(0)
        tokens = torch.randint(0, 1000, (2, self.SEQ), device="cuda")
        half = self.SEQ // 2
        row = [0] * half + [1] * (self.SEQ - half)
        return tokens, torch.tensor([row] * 2, device="cuda"), half

    def _model(self, mesh, backend="flex", ac_mode=None):
        from dataclasses import replace

        torch.manual_seed(42)
        model = Transformer(replace(self.CONFIG, attention_backend=backend)).cuda()
        if ac_mode is not None:
            apply_ac(model, ac_mode)
        apply_fsdp2(model, mesh)
        return model

    def test_flex_matches_sdpa_under_fsdp(self, distributed_env):
        """Sharding parameters must not change which tokens attend to which.

        Tolerance is bf16-sized because ``default_mp_policy`` computes in bf16;
        the exactness claim lives in the isolation test below, which is
        dtype-independent.
        """
        tokens, doc_ids, _ = self._batch()
        with torch.no_grad():
            expected = self._model(distributed_env, backend="sdpa")(tokens, doc_ids=doc_ids)
            actual = self._model(distributed_env, backend="flex")(tokens, doc_ids=doc_ids)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_doc_ids_survive_the_forward_input_cast(self, distributed_env):
        """int64 doc_ids must reach attention unmangled by the bf16 input cast.

        Exact equality, not a tolerance: document 1 may not move *at all* when
        document 0 changes. If the cast corrupted doc_ids the mask would widen
        silently and this is the only thing that would notice. The ids are 256
        and 257, which bf16 rounds to the same value.
        """
        tokens, doc_ids, boundary = self._batch()
        doc_ids += 256
        model = self._model(distributed_env)
        perturbed = tokens.clone()
        perturbed[:, :boundary] = (perturbed[:, :boundary] + 1) % 1000
        with torch.no_grad():
            base = model(tokens, doc_ids=doc_ids)
            moved = model(perturbed, doc_ids=doc_ids)
        torch.testing.assert_close(base[:, boundary:], moved[:, boundary:], rtol=0, atol=0)
        assert not torch.allclose(base[:, :boundary], moved[:, :boundary])

    def test_flex_backward_under_fsdp(self, distributed_env):
        tokens, doc_ids, _ = self._batch()
        model = self._model(distributed_env)
        model(tokens, doc_ids=doc_ids).sum().backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"no gradient for {name}"
            grad = param.grad.to_local() if hasattr(param.grad, "to_local") else param.grad
            assert torch.isfinite(grad).all(), f"non-finite gradient for {name}"

    @pytest.mark.parametrize(
        "ac_mode",
        [ActivationCheckpointing.selective, ActivationCheckpointing.full],
        ids=["ac_selective", "ac_full"],
    )
    def test_flex_with_activation_checkpointing_under_fsdp(self, distributed_env, ac_mode):
        """AC + FSDP2 + flex, the full production stack for a packed run."""
        tokens, doc_ids, boundary = self._batch()
        half_vocab = self.CONFIG.vocab_size // 2
        tokens[:, :boundary] %= half_vocab
        tokens[:, boundary:] = tokens[:, boundary:] % half_vocab + half_vocab
        model = self._model(distributed_env, ac_mode=ac_mode)

        model(tokens, doc_ids=doc_ids)[:, boundary:].sum().backward()
        embedding_grad = model.token_embedding.embedding.weight.grad.full_tensor()
        for name, param in model.named_parameters():
            grad = param.grad.to_local() if hasattr(param.grad, "to_local") else param.grad
            assert grad is not None and torch.isfinite(grad).all(), name

        assert torch.count_nonzero(embedding_grad[:half_vocab]) == 0
        assert torch.count_nonzero(embedding_grad[half_vocab:]) > 0


class TestFSDP2MatchesSingleGPU:
    """Parameter sharding must not change the answer.

    As with TP, the other FSDP tests compare backends against each other under
    FSDP; none check the sharded model against an unsharded one.
    """

    SEQ = 256
    CONFIG = ModelConfig(
        dim=256, n_layers=4, n_heads=4, n_kv_heads=4, vocab_size=1000, max_seq_len=256
    )

    def _inputs(self):
        torch.manual_seed(0)
        tokens = torch.randint(0, 1000, (2, self.SEQ), device="cuda")
        half = self.SEQ // 2
        row = [0] * half + [1] * (self.SEQ - half)
        return tokens, torch.tensor([row] * 2, device="cuda")

    @pytest.mark.parametrize(
        ("backend", "packed"),
        [("sdpa", False), ("sdpa", True), ("flex", True)],
        ids=["unpacked", "sdpa_packed", "flex_packed"],
    )
    def test_matches_unsharded_reference(self, distributed_env, backend, packed):
        from dataclasses import replace

        config = replace(self.CONFIG, attention_backend=backend)
        tokens, doc_ids = self._inputs()
        kwargs = {"doc_ids": doc_ids} if packed else {}

        torch.manual_seed(42)
        reference = Transformer(config).cuda().to(torch.bfloat16).eval()
        torch.manual_seed(42)
        sharded = Transformer(config).cuda()
        apply_fsdp2(sharded, distributed_env)
        sharded.eval()

        with torch.no_grad():
            expected = reference(tokens, **kwargs)
            actual = sharded(tokens, **kwargs)

        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
