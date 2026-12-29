"""Distributed tests for checkpointing.

Run with: torchrun --nproc_per_node=4 -m pytest tests/distributed/test_checkpoint.py -v
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from kempnerforge.checkpoint import manager as mgr_mod
from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.checkpoint.state import RankStateMismatchError
from kempnerforge.config.registry import registry
from kempnerforge.config.schema import AsyncCheckpointMode, CheckpointConfig, ModelConfig
from kempnerforge.data.dataloader import DataPositionError
from kempnerforge.distributed.parallel import apply_fsdp2
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.optimizer import build_optimizer

pytestmark = pytest.mark.skipif(
    "RANK" not in os.environ,
    reason="Requires torchrun launcher (RANK not set)",
)

SMALL_CONFIG = ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=512, max_seq_len=64)
REGISTERED_OPTIMIZERS = sorted(registry.list("optimizer"))

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TEST_TMP = _PROJECT_ROOT / ".test_tmp"


@pytest.fixture
def shared_tmp_dir():
    """Create a temp directory on the shared filesystem, cleaned up after use."""
    rank = dist.get_rank()
    if rank == 0:
        _TEST_TMP.mkdir(exist_ok=True)
        import tempfile

        d = tempfile.mkdtemp(dir=_TEST_TMP)
    else:
        d = ""
    obj_list = [d]
    dist.broadcast_object_list(obj_list, src=0)
    d = obj_list[0]
    yield d
    dist.barrier()
    if rank == 0:
        shutil.rmtree(d, ignore_errors=True)


def _assert_same_local_state_dict(expected, actual, where="state_dict"):
    """Assert two optimizer ``state_dict()``s hold the same values, local shards bit for bit."""
    from torch.distributed.tensor import DTensor

    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), where
        if isinstance(expected, DTensor):
            expected, actual = expected.to_local(), actual.to_local()
        assert torch.equal(expected, actual), where
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys(), f"{where}: keys {set(expected) ^ set(actual)}"
        for key in expected:
            _assert_same_local_state_dict(expected[key], actual[key], f"{where}[{key!r}]")
    elif isinstance(expected, list | tuple):
        assert len(expected) == len(actual), f"{where}: lengths differ"
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            _assert_same_local_state_dict(e, a, f"{where}[{i}]")
    else:
        assert expected == actual, f"{where}: {expected!r} != {actual!r}"


class TestCheckpointRoundTrip:
    def test_save_load_fsdp(self, distributed_env, shared_tmp_dir):
        """Save and load under FSDP — model output should be identical."""
        mesh = distributed_env
        ckpt_dir = shared_tmp_dir

        torch.manual_seed(42)
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        from kempnerforge.config.schema import OptimizerConfig

        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))

        tokens = torch.randint(0, 512, (2, 32), device="cuda")
        out = model(tokens)
        out.sum().backward()
        opt.step()
        opt.zero_grad()

        with torch.no_grad():
            ref_out = model(tokens).clone()

        config = CheckpointConfig(dir=ckpt_dir, keep_last_n=2)
        mgr = CheckpointManager(config, model, opt)
        mgr.save(step=1, tokens_seen=64)

        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.1)

        with torch.no_grad():
            perturbed_out = model(tokens)
        assert not torch.allclose(ref_out, perturbed_out, atol=1e-3)

        mgr.load()

        with torch.no_grad():
            restored_out = model(tokens)
        assert torch.allclose(ref_out, restored_out, atol=1e-5), (
            f"Restored output differs: max diff={(ref_out - restored_out).abs().max().item()}"
        )

    def test_resume_restores_optimizer_moments(self, distributed_env, shared_tmp_dir):
        """Optimizer moments must be restored into a FRESH optimizer on resume.

        Regression for the bug where the manager used raw ``optimizer.state_dict()``
        with DCP: a freshly-constructed optimizer has empty state, so the load
        template had no moment tensors and ``dcp.load`` silently dropped them ->
        AdamW ``exp_avg``/``exp_avg_sq`` reset to zero on every resume. Loading
        into the *same* already-stepped optimizer (as test_save_load_fsdp does)
        hides this, so here we load into a fresh optimizer like a real resume.
        """
        from kempnerforge.config.schema import OptimizerConfig

        mesh = distributed_env
        ckpt_dir = shared_tmp_dir

        def snapshot_moments(optimizer):
            """Per-rank (sharded) (exp_avg, exp_avg_sq) clones, in param order."""
            out = []
            for group in optimizer.param_groups:
                for p in group["params"]:
                    st = optimizer.state.get(p, {})
                    if "exp_avg" in st:
                        out.append(
                            (st["exp_avg"].detach().clone(), st["exp_avg_sq"].detach().clone())
                        )
            return out

        torch.manual_seed(42)
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        for _ in range(3):
            tokens = torch.randint(0, 512, (2, 32), device="cuda")
            model(tokens).sum().backward()
            opt.step()
            opt.zero_grad()

        ref_moments = snapshot_moments(opt)
        assert ref_moments, "optimizer had no moment state to test"
        assert any(ea.abs().sum().item() > 0 for ea, _ in ref_moments), (
            "reference moments are all zero"
        )

        CheckpointManager(CheckpointConfig(dir=ckpt_dir, keep_last_n=2), model, opt).save(
            step=3, tokens_seen=192
        )

        torch.manual_seed(42)
        model2 = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model2, mesh)
        opt2 = build_optimizer(model2, OptimizerConfig(lr=1e-3, fused=False))
        assert not snapshot_moments(opt2), "fresh optimizer should have empty state before load"

        CheckpointManager(CheckpointConfig(dir=ckpt_dir, keep_last_n=2), model2, opt2).load()

        loaded_moments = snapshot_moments(opt2)
        assert loaded_moments, (
            "optimizer moments were not restored (state still empty after load) "
            "-- AdamW momentum reset on resume"
        )
        assert len(loaded_moments) == len(ref_moments)
        for i, ((rea, rev), (lea, lev)) in enumerate(zip(ref_moments, loaded_moments, strict=True)):
            assert torch.equal(rea, lea), f"param {i}: exp_avg not restored bit-exactly"
            assert torch.equal(rev, lev), f"param {i}: exp_avg_sq not restored bit-exactly"

    def test_resume_with_a_never_stepped_parameter(self, distributed_env, shared_tmp_dir):
        """A sharded parameter that never received a gradient has no saved optimizer
        state; resume restores every other parameter's state and leaves it stateless."""
        from torch.distributed.tensor import DTensor

        from kempnerforge.config.schema import OptimizerConfig

        def build(seed):
            torch.manual_seed(seed)
            model = Transformer(SMALL_CONFIG).cuda()
            model.unused = torch.nn.Linear(128, 128).cuda()
            apply_fsdp2(model, distributed_env)
            return model, build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))

        def local(t):
            return t.to_local() if isinstance(t, DTensor) else t

        model, opt = build(42)
        for _ in range(2):
            tokens = torch.randint(0, 512, (2, 32), device="cuda")
            model(tokens).sum().backward()
            opt.step()
            opt.zero_grad()
        config = CheckpointConfig(dir=shared_tmp_dir, keep_last_n=2)
        CheckpointManager(config, model, opt).save(step=2)

        model2, opt2 = build(7)
        assert CheckpointManager(config, model2, opt2).load()[0] == 2
        for (name, p), p2 in zip(model.named_parameters(), model2.parameters(), strict=True):
            assert torch.equal(local(p), local(p2)), name
            state, state2 = opt.state.get(p, {}), opt2.state.get(p2, {})
            assert state.keys() == state2.keys(), name
            assert bool(state2) is not name.startswith("unused."), name
            for key in state:
                assert torch.equal(local(state[key]), local(state2[key])), f"{name}.{key}"

    def test_muon_resume_restores_inner_adamw_state(self, distributed_env, shared_tmp_dir):
        """Muon's inner AdamW must be restored into a FRESH optimizer too."""
        from kempnerforge.config.schema import OptimizerConfig

        mesh = distributed_env
        config = ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=2048, max_seq_len=64)

        def build():
            torch.manual_seed(42)
            model = Transformer(config).cuda()
            apply_fsdp2(model, mesh)
            return model, build_optimizer(model, OptimizerConfig(name="muon", lr=1e-3))

        def snapshot(optimizer):
            """Per-rank (sharded) clones of every state entry, in param order."""
            return [
                (name, value.detach().clone())
                for group in optimizer.param_groups
                for p in group["params"]
                for name, value in sorted(optimizer.state.get(p, {}).items())
            ]

        model, opt = build()
        inner_shapes = {tuple(p.shape) for g in opt._adam.param_groups for p in g["params"]}
        assert (2048, 128) in inner_shapes, "the embedding should be on the inner AdamW"
        for _ in range(3):
            tokens = torch.randint(0, config.vocab_size, (2, 32), device="cuda")
            model(tokens).sum().backward()
            opt.step()
            opt.zero_grad()
        refs = {"Muon": snapshot(opt), "inner AdamW": snapshot(opt._adam)}
        assert all(refs.values()), "optimizer had no state to test"

        CheckpointManager(CheckpointConfig(dir=shared_tmp_dir, keep_last_n=2), model, opt).save(
            step=3, tokens_seen=192
        )

        model2, opt2 = build()
        assert not snapshot(opt2._adam), "fresh inner AdamW should have empty state before load"
        CheckpointManager(CheckpointConfig(dir=shared_tmp_dir, keep_last_n=2), model2, opt2).load()

        loaded = {"Muon": snapshot(opt2), "inner AdamW": snapshot(opt2._adam)}
        for what, ref in refs.items():
            assert [n for n, _ in loaded[what]] == [n for n, _ in ref], f"{what} not restored"
            for (name, r), (_, t) in zip(ref, loaded[what], strict=True):
                assert torch.equal(r, t), f"{what} {name} not restored bit-exactly"

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_save_before_the_first_step_leaves_the_run_unchanged(
        self, distributed_env, shared_tmp_dir, name
    ):
        """A sharded step-0 save and its resume must train like a run that never saved."""
        from torch.distributed.tensor import DTensor

        from kempnerforge.config.schema import OptimizerConfig

        def build():
            torch.manual_seed(42)
            model = Transformer(SMALL_CONFIG).cuda()
            apply_fsdp2(model, distributed_env)
            return model, build_optimizer(model, OptimizerConfig(name=name, lr=1e-3))

        def train(model, opt):
            gen = torch.Generator(device="cuda").manual_seed(7 + dist.get_rank())
            for _ in range(3):
                tokens = torch.randint(0, 512, (2, 32), device="cuda", generator=gen)
                model(tokens).sum().backward()
                opt.step()
                opt.zero_grad()
            return [
                (p.to_local() if isinstance(p, DTensor) else p).detach().clone()
                for p in model.parameters()
            ]

        reference = train(*build())

        config = CheckpointConfig(dir=shared_tmp_dir, keep_last_n=2)
        model, opt = build()
        manager = CheckpointManager(config, model, opt)
        manager.save(step=0)
        assert not any(o.state for o in manager.checkpointed_optimizers), (
            "the save left the getter's dummy state in an optimizer"
        )
        saved = train(model, opt)

        model2, opt2 = build()
        CheckpointManager(config, model2, opt2).load()
        resumed = train(model2, opt2)

        for ref, a, b in zip(reference, saved, resumed, strict=True):
            assert torch.equal(ref, a), "saving at step 0 changed the run"
            assert torch.equal(ref, b), "resuming from the step-0 checkpoint changed the run"

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_resume_restores_the_optimizer_exactly(self, distributed_env, shared_tmp_dir, name):
        """FSDP2 resume restores the optimizer state bit for bit and continues the run exactly."""
        from torch.distributed.tensor import DTensor

        from kempnerforge.config.schema import OptimizerConfig

        def build(seed):
            torch.manual_seed(seed)
            model = Transformer(SMALL_CONFIG).cuda()
            apply_fsdp2(model, distributed_env)
            return model, build_optimizer(model, OptimizerConfig(name=name, lr=1e-3))

        def train(model, opt, segment):
            for tokens in segment:
                model(tokens).sum().backward()
                opt.step()
                opt.zero_grad()

        def local_params(model):
            return [p.to_local() if isinstance(p, DTensor) else p for p in model.parameters()]

        gen = torch.Generator(device="cuda").manual_seed(7 + dist.get_rank())
        batches = [torch.randint(0, 512, (2, 32), device="cuda", generator=gen) for _ in range(4)]
        reference, ref_opt = build(seed=42)
        train(reference, ref_opt, batches)

        config = CheckpointConfig(dir=shared_tmp_dir, keep_last_n=2)
        model, opt = build(seed=42)
        train(model, opt, batches[:2])
        CheckpointManager(config, model, opt).save(step=2)

        model2, opt2 = build(seed=7)
        CheckpointManager(config, model2, opt2).load()
        _assert_same_local_state_dict(opt.state_dict(), opt2.state_dict(), "after the load")
        train(model2, opt2, batches[2:])

        _assert_same_local_state_dict(ref_opt.state_dict(), opt2.state_dict())
        for ref, p in zip(local_params(reference), local_params(model2), strict=True):
            assert torch.equal(ref, p), "the resumed run diverged from the uninterrupted one"

    def test_latest_symlink(self, distributed_env, shared_tmp_dir):
        """The 'latest' symlink should point to the most recent checkpoint."""
        mesh = distributed_env
        ckpt_dir = shared_tmp_dir

        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        from kempnerforge.config.schema import OptimizerConfig

        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        config = CheckpointConfig(dir=ckpt_dir, keep_last_n=3)
        mgr = CheckpointManager(config, model, opt)

        mgr.save(step=10)
        mgr.save(step=20)

        if dist.get_rank() == 0:
            latest = Path(ckpt_dir) / "latest"
            assert latest.exists()
            assert latest.resolve().name == "step_20"


class TestCheckpointSaveBarrier:
    """save() must synchronize all ranks on the rank-0 metadata writes."""

    def test_save_waits_for_rank0_writes(self, distributed_env, shared_tmp_dir):
        """Non-rank-0 must not return from save() before rank 0 finishes.

        Without the end-of-save barrier, non-rank-0 returns immediately
        after the async DCP dispatch, while rank 0 is still writing
        train_state.pt and the latest symlink. We force the race to
        be measurable by slowing rank-0's torch.save.
        """
        mesh = distributed_env
        ckpt_dir = shared_tmp_dir
        rank = dist.get_rank()

        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        from kempnerforge.config.schema import OptimizerConfig

        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        cfg = CheckpointConfig(dir=ckpt_dir, keep_last_n=2)
        mgr = CheckpointManager(cfg, model, opt)

        real_torch_save = torch.save
        sleep_sec = 0.5

        def slow_on_rank0(*args, **kwargs):
            if rank == 0:
                time.sleep(sleep_sec)
            return real_torch_save(*args, **kwargs)

        dist.barrier()
        t0 = time.perf_counter()
        with patch.object(mgr_mod.torch, "save", side_effect=slow_on_rank0):
            mgr.save(step=1, tokens_seen=100)
        elapsed = time.perf_counter() - t0

        assert elapsed >= 0.4 * sleep_sec, (
            f"rank {rank}: save() returned after {elapsed:.3f}s — the "
            f"end-of-save barrier is missing. Expected >= {0.4 * sleep_sec:.3f}s."
        )

        step_dir = Path(ckpt_dir) / "step_1"
        assert (step_dir / "train_state.pt").exists(), (
            f"rank {rank}: train_state.pt not visible after save()"
        )
        assert (step_dir / "metadata.json").exists(), (
            f"rank {rank}: metadata.json not visible after save()"
        )

    def test_a_failed_cleanup_does_not_hang_save(self, distributed_env, shared_tmp_dir):
        """A checkpoint rank 0 cannot remove must not stop the save the other ranks wait on."""
        import errno

        from kempnerforge.config.schema import OptimizerConfig

        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, distributed_env)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        mgr = CheckpointManager(CheckpointConfig(dir=shared_tmp_dir, keep_last_n=1), model, opt)

        busy = OSError(errno.ENOTEMPTY, "Directory not empty")
        with patch.object(mgr_mod.shutil, "rmtree", side_effect=busy):
            mgr.save(step=1)
            mgr.save(step=2)

        if dist.get_rank() == 0:
            assert (Path(shared_tmp_dir) / "step_1").is_dir(), "the failed removal deleted step_1"


class TestCheckpointLoadDivergentExistence:
    """load() must not hang if ranks disagree about train_state.pt existence.

    Simulates attribute-cache skew (NFS/Lustre) by patching Path.exists
    so non-rank-0 sees a missing file. Rank-0's answer must be authoritative
    via broadcast; otherwise only some ranks enter the torch.load branch
    and the subsequent broadcast_object_list deadlocks.
    """

    def test_load_does_not_hang_on_divergent_exists(self, distributed_env, shared_tmp_dir):
        mesh = distributed_env
        ckpt_dir = shared_tmp_dir
        rank = dist.get_rank()

        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        from kempnerforge.config.schema import OptimizerConfig

        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        cfg = CheckpointConfig(dir=ckpt_dir, keep_last_n=2)
        mgr = CheckpointManager(cfg, model, opt)

        mgr.save(step=1, tokens_seen=100)
        dist.barrier()

        real_exists = Path.exists

        def skewed_exists(self):
            if rank != 0 and self.name == "train_state.pt":
                return False
            return real_exists(self)

        with patch.object(Path, "exists", skewed_exists):
            step, tokens_seen, _ = mgr.load()

        assert step == 1, f"rank {rank}: expected step=1 after load, got {step}"
        assert tokens_seen == 100, (
            f"rank {rank}: expected tokens_seen=100 after load, got {tokens_seen}"
        )


class TestCheckpointLoadUnreadableTrainState:
    """Every rank raises at once when rank 0 cannot read ``train_state.pt`` (#546)."""

    def test_a_torn_train_state_fails_every_rank_at_once(self, distributed_env, shared_tmp_dir):
        mesh = distributed_env
        rank = dist.get_rank()
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        from kempnerforge.config.schema import OptimizerConfig

        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        mgr = CheckpointManager(CheckpointConfig(dir=shared_tmp_dir), model, opt)
        mgr.save(step=1, tokens_seen=100)
        dist.barrier()
        path = Path(shared_tmp_dir) / "step_1" / "train_state.pt"
        if rank == 0:
            path.write_bytes(path.read_bytes()[:100])
        dist.barrier()
        reason = "PytorchStreamReader"
        if rank != 0:
            reason = f"Rank 0 could not read {path}: RuntimeError: {reason}"
        start = time.monotonic()
        with pytest.raises(RuntimeError, match=re.escape(reason)):
            mgr.load()
        assert time.monotonic() - start < 60


class TestAsyncCheckpointLatestSafety:
    """Real 2-rank FSDP coverage for the async `latest`-before-flush bug.

    With ``async_with_pinned_mem`` the DCP shards + ``.metadata`` are
    written by a background thread. ``latest`` must never resolve to a
    checkpoint whose ``.metadata`` is not yet durable, and resume must
    recover from the newest durable step.
    """

    def test_latest_only_resolves_to_durable_checkpoints(self, distributed_env, shared_tmp_dir):
        mesh = distributed_env
        ckpt_dir = shared_tmp_dir
        rank = dist.get_rank()

        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        from kempnerforge.config.schema import OptimizerConfig

        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        cfg = CheckpointConfig(
            dir=ckpt_dir,
            keep_last_n=3,
            async_mode=AsyncCheckpointMode.async_pinned,
        )
        mgr = CheckpointManager(cfg, model, opt)

        latest = Path(ckpt_dir) / "latest"

        for s in (10, 20, 30, 40):
            mgr.save(step=s)
            if rank == 0 and latest.exists():
                target = latest.resolve()
                assert (target / ".metadata").exists(), (
                    f"after save({s}): latest -> {target} has no DCP .metadata"
                )

        mgr.wait()
        if rank == 0:
            assert latest.exists(), "latest missing after wait()"
            target = latest.resolve()
            assert target.name == "step_40", f"latest -> {target.name}, want step_40"
            assert (target / ".metadata").exists(), "final latest not durable"

        dist.barrier()
        step, tokens_seen, _ = mgr.load()
        assert step == 40, f"rank {rank}: resumed at step {step}, want 40"

    def test_resume_falls_back_when_latest_incomplete(self, distributed_env, shared_tmp_dir):
        """Defense in depth: if `latest` points at an interrupted async
        flush (no DCP `.metadata`), an exact resume falls back to the newest
        complete checkpoint instead of hard-failing in dcp.load."""
        mesh = distributed_env
        ckpt_dir = shared_tmp_dir
        rank = dist.get_rank()

        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        from kempnerforge.config.schema import OptimizerConfig

        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        cfg = CheckpointConfig(dir=ckpt_dir, keep_last_n=5)
        mgr = CheckpointManager(cfg, model, opt)

        mgr.save(step=1, tokens_seen=64)
        dist.barrier()

        if rank == 0:
            step2 = Path(ckpt_dir) / "step_2"
            step2.mkdir(parents=True, exist_ok=True)
            torch.save({"step": 2, "tokens_seen": 128, "rng": {}}, step2 / "train_state.pt")
            (step2 / "metadata.json").write_text('{"step": 2, "tokens_seen": 128}')
            link = Path(ckpt_dir) / "latest"
            tmp = link.with_suffix(".tmp")
            tmp.unlink(missing_ok=True)
            tmp.symlink_to("step_2")
            tmp.rename(link)
        dist.barrier()

        step, tokens_seen, _ = mgr.load(exact_resume=True)
        assert step == 1, f"rank {rank}: expected fallback to step 1, got {step}"
        assert tokens_seen == 64


class TestTornStageResume:
    """Two pipeline stages of two ranks each: a step one stage cannot load is resumed by none."""

    @pytest.mark.parametrize("torn", [0, 1], ids=["stage_0_torn", "stage_1_torn"])
    def test_every_stage_resumes_the_same_step(self, distributed_env, shared_tmp_dir, torn):
        """Each stage saves through its own group; stage ``torn`` loses its step-20 shards."""
        if dist.get_world_size() != 4:
            pytest.skip("needs 4 ranks, two stages of two")
        rank = dist.get_rank()
        stage = rank // 2
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]

        def manager() -> tuple[torch.nn.Module, CheckpointManager]:
            torch.manual_seed(stage)
            model = torch.nn.Linear(16, 16).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            config = CheckpointConfig(dir=shared_tmp_dir, keep_last_n=3)
            return model, CheckpointManager(
                config,
                model,
                optimizer,
                process_group=groups[stage],
                pp_rank=stage,
                dp_info=(rank % 2, 2),
            )

        model, saver = manager()
        model(torch.ones(2, 16, device="cuda")).sum().backward()
        saver.optimizer.step()
        saver.save(step=10, tokens_seen=100)
        at_10 = model.weight.detach().clone()
        with torch.no_grad():
            model.weight.add_(1.0)
        saver.save(step=20, tokens_seen=200)
        dist.barrier()
        if rank == 2 * torn:
            (Path(shared_tmp_dir) / "step_20" / f"pp{torn}" / ".metadata").unlink()
        dist.barrier()

        model, loader = manager()
        with torch.no_grad():
            model.weight.zero_()
        step, tokens_seen, _ = loader.load(
            path=str(Path(shared_tmp_dir) / "step_20"), exact_resume=True
        )
        outcomes: list = [None] * 4
        dist.all_gather_object(outcomes, (step, tokens_seen, torch.equal(model.weight, at_10)))
        assert outcomes == [(10, 100, True)] * 4, f"(step, tokens, step 10's weights): {outcomes}"


class TestAsyncSaveBarrierNoDeadlock:
    """save()'s end barrier must not deadlock against DCP's async-save
    background collective.

    ``dcp.async_save()`` runs its collective planning (all_gather /
    reduce_scatter) on a background thread using the default process
    group. Pre-fix, save()'s end barrier ran on that same group from the
    main thread; two collectives interleaving on one communicator with
    nondeterministic per-rank ordering deadlock under tightly spaced
    async saves (no training collectives in between to separate them).
    The fix moves the barrier onto a dedicated gloo group.
    """

    def test_back_to_back_async_saves_do_not_deadlock(self, distributed_env, shared_tmp_dir):
        mesh = distributed_env
        ckpt_dir = shared_tmp_dir
        from kempnerforge.config.schema import OptimizerConfig

        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        cfg = CheckpointConfig(
            dir=ckpt_dir,
            keep_last_n=3,
            async_mode=AsyncCheckpointMode.async_pinned,
        )
        mgr = CheckpointManager(cfg, model, opt)

        for s in (10, 20, 30, 40):
            mgr.save(step=s)
        mgr.wait()

        if dist.get_rank() == 0:
            latest = Path(ckpt_dir) / "latest"
            assert latest.exists()
            assert latest.resolve().name == "step_40"
        dist.barrier()


class _CursorLoader:
    """Minimal stateful loader with a rank-local cursor."""

    def __init__(self, cursor: int) -> None:
        self.cursor = cursor
        self.restored: dict | None = None

    def state_dict(self) -> dict:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        self.restored = dict(state)
        self.cursor = state["cursor"]


class TestPerRankState:
    """Each rank must restore ITS OWN dataloader cursor and RNG streams.

    Regression for the rank-0 broadcast bug: ``train_state.pt`` held only
    rank 0's ``rng``/``dataloader`` and ``load()`` broadcast that single copy
    to every rank, so divergent cursors and random streams collapsed onto
    rank 0's on every resume.
    """

    @staticmethod
    def _seed_all(seed: int) -> None:
        import random as pyrandom

        import numpy as np

        pyrandom.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _draw() -> tuple[float, float, float, float]:
        import random as pyrandom

        import numpy as np

        return (
            pyrandom.random(),
            float(np.random.random()),
            float(torch.rand(())),
            float(torch.rand((), device="cuda")),
        )

    def test_each_rank_restores_its_own_loader_and_rng(self, distributed_env, shared_tmp_dir):
        """Each rank saves distinct streams and a distinct cursor, and gets them back.

        Every rank is re-seeded identically before the load, so only a genuinely
        per-rank restore can bring the distinct streams back. A second
        consecutive resume then checks that the resumed run saves a fresh
        envelope and restores that one too.
        """
        from kempnerforge.config.schema import OptimizerConfig

        rank = dist.get_rank()
        world = dist.get_world_size()

        torch.manual_seed(42)
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, distributed_env)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        tokens = torch.randint(0, 512, (2, 32), device="cuda")
        model(tokens).sum().backward()
        opt.step()
        opt.zero_grad()

        mgr = CheckpointManager(
            CheckpointConfig(dir=shared_tmp_dir, keep_last_n=3), model, opt, dp_info=(rank, world)
        )

        self._seed_all(1000 + rank)
        loader = _CursorLoader(cursor=100 + rank)
        mgr.save(step=5, tokens_seen=320, dataloader=loader)

        expected = self._draw()

        saved = torch.load(Path(shared_tmp_dir) / "step_5" / "train_state.pt", weights_only=False)
        assert saved["per_rank"]["data_parallel"] == {r: (r, world) for r in range(world)}

        self._seed_all(7)
        loader2 = _CursorLoader(cursor=-1)
        step, tokens_seen, _ = mgr.load(
            path=str(Path(shared_tmp_dir) / "step_5"), dataloader=loader2, exact_resume=True
        )
        assert step == 5 and tokens_seen == 320
        assert loader2.restored == {"cursor": 100 + rank}, (
            f"rank {rank} restored {loader2.restored}, wanted its own cursor {100 + rank}"
        )
        got = self._draw()
        assert got == expected, f"rank {rank} RNG streams are not its own"

        cursors: list = [None] * world
        dist.all_gather_object(cursors, loader2.cursor)
        assert sorted(cursors) == [100 + r for r in range(world)]
        draws: list = [None] * world
        dist.all_gather_object(draws, got)
        assert len(set(draws)) == world, "rank RNG streams collapsed onto one copy"

        loader2.cursor = 200 + rank
        mgr.save(step=6, tokens_seen=384, dataloader=loader2)
        loader3 = _CursorLoader(cursor=-1)
        step, _, _ = mgr.load(
            path=str(Path(shared_tmp_dir) / "step_6"), dataloader=loader3, exact_resume=True
        )
        assert step == 6
        assert loader3.restored == {"cursor": 200 + rank}
        dist.barrier()

    def test_layout_change_refused_or_overridden_alike_on_every_rank(
        self, distributed_env, shared_tmp_dir, caplog, monkeypatch
    ):
        """Same world size, another data-parallel layout: every rank does the same.

        An exact resume refuses on all ranks. With the override every rank
        resumes, restores no RNG streams and keeps the saved rank 0's data
        position, which goes only to a loader that checks it fits the new
        layout: this cursor loader may hold one rank's own cursor, so with the
        override alone every rank refuses the position, and with
        ``checkpoint.allow_data_restart`` every rank drops it with a warning.
        Never a per-rank mix. A load that is not a resume restores rank 0's
        single copy on every rank, as before. The ``kempnerforge`` logger stops
        propagation once configured, so the test lets records reach ``caplog``.

        The checkpoint is saved as dp x 2 (rank -> rank // 2) and resumed as
        2 x dp (rank -> rank % half), so with 4 ranks only ranks 0 and 3 keep
        their own coordinates. Both layouts are a pure function of the rank,
        so the test skips itself on any world size where they coincide on
        every rank and there is no layout change left to refuse. That needs an
        even world size of at least 4: an odd one puts dp_rank out of range,
        and at 2 ranks both layouts are (0, 1) everywhere.
        """
        from kempnerforge.config.schema import OptimizerConfig

        rank = dist.get_rank()
        world = dist.get_world_size()
        if world % 2:
            pytest.skip(f"needs an even world size of at least 4, got {world}")
        half = world // 2
        if not any((r // 2, half) != (r % half, half) for r in range(world)):
            pytest.skip(
                f"needs an even world size of at least 4: at world_size={world} the saved "
                f"and current data-parallel layouts are identical on every rank, so there "
                f"is no layout change to refuse"
            )

        torch.manual_seed(42)
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, distributed_env)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        model(torch.randint(0, 512, (2, 32), device="cuda")).sum().backward()
        opt.step()
        opt.zero_grad()

        saved_dp = (rank // 2, half)
        current_dp = (rank % half, half)
        path = str(Path(shared_tmp_dir) / "step_5")
        cfg = CheckpointConfig(dir=shared_tmp_dir, keep_last_n=3)
        self._seed_all(1000 + rank)
        CheckpointManager(cfg, model, opt, dp_info=saved_dp).save(
            step=5, tokens_seen=320, dataloader=_CursorLoader(cursor=100 + rank)
        )
        saved_draws: list = [None] * world
        dist.all_gather_object(saved_draws, self._draw())

        loader = _CursorLoader(cursor=-1)
        refusing = CheckpointManager(cfg, model, opt, dp_info=current_dp)
        with pytest.raises(RankStateMismatchError, match="data-parallel layout"):
            refusing.load(path=path, dataloader=loader, exact_resume=True)
        assert loader.restored is None

        lenient = CheckpointConfig(
            dir=shared_tmp_dir, keep_last_n=3, ignore_rank_state_mismatch=True
        )
        strict_data = CheckpointManager(lenient, model, opt, dp_info=current_dp)
        with pytest.raises(DataPositionError, match="checkpoint.allow_data_restart = true"):
            strict_data.load(path=path, dataloader=loader, exact_resume=True)
        assert loader.restored is None

        lenient = replace(lenient, allow_data_restart=True)
        mgr = CheckpointManager(lenient, model, opt, dp_info=current_dp)
        self._seed_all(7)
        fresh = self._draw()
        self._seed_all(7)
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
            step, tokens_seen, _ = mgr.load(path=path, dataloader=loader, exact_resume=True)
        assert (step, tokens_seen) == (5, 320)
        assert loader.restored is None, f"rank {rank} restored a cursor across a layout change"
        assert self._draw() == fresh, f"rank {rank} restored RNG across a layout change"
        assert "Kept: the saved data position" in caplog.text, f"rank {rank}: {caplog.text}"
        assert "Dropping the saved data position" in caplog.text, f"rank {rank}: {caplog.text}"

        plain_loader = _CursorLoader(cursor=-1)
        plain = CheckpointManager(cfg, model, opt, dp_info=current_dp)
        self._seed_all(7)
        step, _, _ = plain.load(path=path, dataloader=plain_loader, exclude_keys=["optimizer"])
        assert step == 5
        assert plain_loader.restored == {"cursor": 100}, f"rank {rank} did not get rank 0's cursor"
        assert self._draw() == saved_draws[0], f"rank {rank} did not restore rank 0's RNG"
        dist.barrier()

    def test_a_flag_resume_on_another_layout_does_not_repeat_the_runs_first_streams(
        self, distributed_env, shared_tmp_dir
    ):
        """A resume that ``checkpoint.ignore_rank_state_mismatch`` lets onto another
        data-parallel layout restores no saved RNG streams, so the generators hold what the
        run's start gave them, and the resumed run would draw what the first run drew from its
        step 1. ``restore_checkpoint`` seeds them anew from ``train.seed`` and the resumed step
        at its end: right after the restore, each rank's CPU and CUDA streams differ from the
        first run's at step 1 and are the ones ``reseed_for_resumed_step`` gives. Later draws,
        such as the data loader's base seed, come from them.

        Both runs seed their generators as the run's start does (``_set_seed``) and build the
        same model, which draws its initial weights from the CPU generator. The checkpoint is
        saved as dp x 2 (rank -> rank // 2) and resumed as 2 x dp (rank -> rank % half), as in
        the test above, which needs an even world size of at least 4.
        """
        from kempnerforge.config.job import JobConfig
        from kempnerforge.config.schema import OptimizerConfig
        from kempnerforge.distributed import setup
        from kempnerforge.training.entry import restore_checkpoint

        rank = dist.get_rank()
        world = dist.get_world_size()
        if world % 2:
            pytest.skip(f"needs an even world size of at least 4, got {world}")
        half = world // 2
        if not any((r // 2, half) != (r % half, half) for r in range(world)):
            pytest.skip(f"needs an even world size of at least 4, got {world}")
        seed = 42

        def started_run():
            setup._set_seed(seed)
            model = Transformer(SMALL_CONFIG).cuda()
            apply_fsdp2(model, distributed_env)
            return model, build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))

        model, opt = started_run()
        first = (torch.get_rng_state(), torch.cuda.get_rng_state())
        model(torch.randint(0, 512, (2, 32), device="cuda")).sum().backward()
        opt.step()
        opt.zero_grad()
        saving = CheckpointConfig(dir=shared_tmp_dir, keep_last_n=3)
        CheckpointManager(saving, model, opt, dp_info=(rank // 2, half)).save(
            step=5, tokens_seen=320
        )

        model, opt = started_run()
        config = JobConfig(
            checkpoint=CheckpointConfig(
                dir=shared_tmp_dir, keep_last_n=3, ignore_rank_state_mismatch=True
            )
        )
        config.train.seed = seed
        mgr = CheckpointManager(config.checkpoint, model, opt, dp_info=(rank % half, half))
        assert restore_checkpoint(config, model, None, mgr) == (5, 320)
        resumed = (torch.get_rng_state(), torch.cuda.get_rng_state())
        repeated = [torch.equal(now, then) for now, then in zip(resumed, first, strict=True)]
        assert not any(repeated), (
            f"rank {rank}: the resumed run repeats the first run's step-1 streams (CPU, CUDA): "
            f"{repeated}"
        )
        setup.reseed_for_resumed_step(seed, 5)
        expected = (torch.get_rng_state(), torch.cuda.get_rng_state())
        assert all(torch.equal(a, b) for a, b in zip(resumed, expected, strict=True)), rank
        dist.barrier()

    @staticmethod
    def _stepped_model(mesh):
        """A sharded model whose optimizer has taken one step, so it holds state."""
        from kempnerforge.config.schema import OptimizerConfig

        torch.manual_seed(42)
        model = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(model, mesh)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        model(torch.randint(0, 512, (2, 32), device="cuda")).sum().backward()
        opt.step()
        opt.zero_grad()
        return model, opt

    @pytest.mark.timeout(120, method="thread")
    @pytest.mark.parametrize(
        "mode",
        [AsyncCheckpointMode.disabled, AsyncCheckpointMode.async_pinned],
        ids=["sync", "async"],
    )
    def test_a_rank_whose_loader_cannot_save_fails_every_rank(
        self, distributed_env, shared_tmp_dir, mode
    ):
        """The last rank's loader raises in ``state_dict()``: that rank raises its error, every
        other rank raises naming it, none waits for another, and ``latest`` stays on the last
        good checkpoint, which still resumes."""
        rank = dist.get_rank()
        world = dist.get_world_size()
        last = world - 1
        model, opt = self._stepped_model(distributed_env)
        cfg = CheckpointConfig(dir=shared_tmp_dir, async_mode=mode)
        mgr = CheckpointManager(cfg, model, opt, dp_info=(rank, world))
        mgr.save(step=1, dataloader=_CursorLoader(cursor=100 + rank))

        class BrokenLoader:
            def state_dict(self):
                raise OSError("cursor unavailable")

        loader = BrokenLoader() if rank == last else _CursorLoader(cursor=200 + rank)
        expected = OSError if rank == last else RuntimeError
        reason = "cursor unavailable" if rank == last else rf"ranks \[{last}\]"
        with pytest.raises(expected, match=reason):
            mgr.save(step=2, dataloader=loader)
        mgr.wait()

        if rank == 0:
            assert (Path(shared_tmp_dir) / "latest").resolve().name == "step_1"
            assert not (Path(shared_tmp_dir) / "step_2" / "train_state.pt").exists()
        resumed = _CursorLoader(cursor=-1)
        step, _, _ = mgr.load(dataloader=resumed, exact_resume=True)
        assert step == 1
        assert resumed.restored == {"cursor": 100 + rank}
        dist.barrier()

    @pytest.mark.timeout(120, method="thread")
    def test_a_rank_that_fails_an_earlier_load_agreement_never_gathers_the_layout(
        self, distributed_env, shared_tmp_dir
    ):
        """The layout gather comes after the load's other agreements on the manager's gloo
        group. When the last rank cannot read its DCP index, the index agreement fails every
        rank before any rank gathers the layout, and the group stays in step: the next exact
        resume on the same managers restores each rank's own state."""
        rank = dist.get_rank()
        world = dist.get_world_size()
        model, opt = self._stepped_model(distributed_env)
        cfg = CheckpointConfig(dir=shared_tmp_dir)
        mgr = CheckpointManager(
            cfg,
            model,
            opt,
            dp_info=(rank, world),
            weight_decay_scope="exclude_norms_and_biases",
        )
        mgr.save(step=5, dataloader=_CursorLoader(cursor=100 + rank))
        path = str(Path(shared_tmp_dir) / "step_5")

        last = world - 1
        read = mgr_mod.dcp.FileSystemReader.read_metadata

        def read_metadata(reader):
            if rank == last:
                raise OSError("index unreadable")
            return read(reader)

        layout_gathers: list[int] = []
        gather_layout = CheckpointManager._gather_rank_checks

        def counting_gather(manager, envelope):
            layout_gathers.append(rank)
            return gather_layout(manager, envelope)

        expected = OSError if rank == last else RuntimeError
        reason = "index unreadable" if rank == last else rf"on ranks \[{last}\]"
        with (
            patch.object(mgr_mod.dcp.FileSystemReader, "read_metadata", read_metadata),
            patch.object(CheckpointManager, "_gather_rank_checks", counting_gather),
            pytest.raises(expected, match=reason),
        ):
            mgr.load(path=path, dataloader=_CursorLoader(cursor=-1), exact_resume=True)
        assert layout_gathers == []

        resumed = _CursorLoader(cursor=-1)
        step, _, _ = mgr.load(path=path, dataloader=resumed, exact_resume=True)
        assert step == 5
        assert resumed.restored == {"cursor": 100 + rank}
        dist.barrier()

    def test_each_pipeline_stage_resumes_its_own_rng(self, distributed_env, shared_tmp_dir):
        """Pipeline stages seed ``seed + pp_rank``, so each stage draws its own random streams,
        shared by its data-parallel replicas. A resume restores each stage's own streams; a
        load that is not a resume restores stage 0's on every stage, as before."""
        from kempnerforge.config.schema import OptimizerConfig

        rank = dist.get_rank()
        world = dist.get_world_size()
        if world % 2:
            pytest.skip(f"needs an even world size for two stages, got {world}")
        group, _ = dist.new_subgroups_by_enumeration(
            [list(range(0, world, 2)), list(range(1, world, 2))]
        )
        stage = rank % 2
        model = Transformer(SMALL_CONFIG).cuda()
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        mgr = CheckpointManager(
            CheckpointConfig(dir=shared_tmp_dir),
            model,
            opt,
            process_group=group,
            pp_rank=stage,
            dp_info=(rank // 2, world // 2),
        )

        self._seed_all(1000 + stage)
        mgr.save(step=3)
        expected = self._draw()
        draws: list = [None] * world
        dist.all_gather_object(draws, expected)
        assert draws[0] != draws[1], "the two stages drew the same streams"
        path = str(Path(shared_tmp_dir) / "step_3")

        self._seed_all(7)
        assert mgr.load(path=path, exact_resume=True)[0] == 3
        assert self._draw() == expected, f"stage {stage} did not resume its own RNG streams"

        self._seed_all(7)
        assert mgr.load(path=path)[0] == 3
        assert self._draw() == draws[0], f"stage {stage} did not restore stage 0's copy"
        dist.barrier()

    def test_hsdp_records_the_partition_each_rank_reads(self, distributed_env, shared_tmp_dir):
        """Under HSDP a rank reads the partition at the row-major index of its
        ``(dp_replicate, dp_shard)`` coordinates. The envelope records the partition
        ``get_dp_info`` gives the data pipeline, and each rank resumes its own state."""
        from torch.distributed.device_mesh import init_device_mesh

        from kempnerforge.distributed.utils import get_dp_info

        rank = dist.get_rank()
        world = dist.get_world_size()
        if world != 4:
            pytest.skip(f"needs 4 ranks for a 2 x 2 HSDP mesh, got {world}")
        mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
        model, opt = self._stepped_model(mesh)
        mgr = CheckpointManager(
            CheckpointConfig(dir=shared_tmp_dir), model, opt, dp_info=get_dp_info(mesh)
        )

        self._seed_all(1000 + rank)
        mgr.save(step=5, dataloader=_CursorLoader(cursor=100 + rank))
        expected = self._draw()
        saved = torch.load(Path(shared_tmp_dir) / "step_5" / "train_state.pt", weights_only=False)
        assert saved["per_rank"]["data_parallel"] == {r: (r, 4) for r in range(4)}

        self._seed_all(7)
        loader = _CursorLoader(cursor=-1)
        step, _, _ = mgr.load(
            path=str(Path(shared_tmp_dir) / "step_5"), dataloader=loader, exact_resume=True
        )
        assert step == 5
        assert loader.restored == {"cursor": 100 + rank}
        assert self._draw() == expected, f"rank {rank} did not resume its own RNG streams"
        dist.barrier()


class TestWeightDecayScopeAcrossStages:
    """The scope check runs on every rank or on none, whichever stages hold optimizer state.

    Under PP each stage saves into its own ``pp{k}`` directory through its own process group,
    so one stage's part of a checkpoint can hold optimizer state while another's holds none.
    """

    DEFAULT, ALL = "exclude_norms_and_biases", "all"

    @staticmethod
    def _stage_run(directory, scope, seed, stepped=()):
        """Build this rank's stage (rank % 2) of a two-stage run; ``stepped`` stages take a step."""
        from kempnerforge.config.schema import OptimizerConfig

        world = dist.get_world_size()
        group, _ = dist.new_subgroups_by_enumeration(
            [list(range(0, world, 2)), list(range(1, world, 2))]
        )
        stage = dist.get_rank() % 2
        torch.manual_seed(seed + stage)
        model = Transformer(SMALL_CONFIG).cuda()
        opt = build_optimizer(
            model, OptimizerConfig(lr=1e-3, fused=False, weight_decay_scope=scope)
        )
        if stage in stepped:
            gen = torch.Generator(device="cuda").manual_seed(stage)
            model(torch.randint(0, 512, (2, 32), device="cuda", generator=gen)).sum().backward()
            opt.step()
            opt.zero_grad()
        manager = CheckpointManager(
            CheckpointConfig(dir=directory),
            model,
            opt,
            process_group=group,
            pp_rank=stage,
            weight_decay_scope=scope,
        )
        return model, opt, manager

    @pytest.mark.parametrize("stepped", [(0,), ()], ids=["one-stage-holds", "none-holds"])
    def test_every_rank_takes_the_same_path(self, distributed_env, shared_tmp_dir, stepped):
        """A stage holding no optimizer state still refuses when another stage holds some."""
        saved, _, manager = self._stage_run(shared_tmp_dir, self.DEFAULT, 0, stepped)
        manager.save(step=1)
        saved_params = [p.detach().clone() for p in saved.parameters()]

        model, _, other_scope = self._stage_run(shared_tmp_dir, self.ALL, 100)
        before = [p.detach().clone() for p in model.parameters()]
        outcome = (
            pytest.raises(ValueError, match="but this run uses 'all'")
            if stepped
            else contextlib.nullcontext()
        )
        with outcome:
            other_scope.load()
        for e, p in zip(before if stepped else saved_params, model.parameters(), strict=True):
            assert torch.equal(e, p)
        assert not any(o.state for o in other_scope.checkpointed_optimizers)

        _, opt, same_scope = self._stage_run(shared_tmp_dir, self.DEFAULT, 100)
        assert same_scope.load()[0] == 1
        assert bool(opt.state) == (dist.get_rank() % 2 in stepped)

    def test_a_rank_that_cannot_read_its_index_fails_every_rank(
        self, distributed_env, shared_tmp_dir
    ):
        """The rank that failed raises its error and every other rank names it; none waits."""
        _, _, manager = self._stage_run(shared_tmp_dir, self.DEFAULT, 0, stepped=(0, 1))
        manager.save(step=1)
        _, _, resumed = self._stage_run(shared_tmp_dir, self.DEFAULT, 100)

        last = dist.get_world_size() - 1
        read = mgr_mod.dcp.FileSystemReader.read_metadata
        failing = dist.get_rank() == last

        def read_metadata(reader):
            if failing:
                raise OSError("index unreadable")
            return read(reader)

        expected = OSError if failing else RuntimeError
        reason = "index unreadable" if failing else rf"on ranks \[{last}\]"
        with (
            patch.object(mgr_mod.dcp.FileSystemReader, "read_metadata", read_metadata),
            pytest.raises(expected, match=reason),
        ):
            resumed.load()


class TestPinnedSnapshot:
    def test_a_pinned_save_snapshots_dtensors_when_it_returns(
        self, distributed_env, shared_tmp_dir, monkeypatch
    ):
        """A sharded weight and a 0-dim replicated DTensor changed right after an
        async_with_pinned_mem save returns load back as they were at save time. The
        background write is held until they have changed."""
        import threading

        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.filesystem import FileSystemWriter
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor

        from kempnerforge.checkpoint.async_save import AsyncCheckpointer

        mesh = distributed_env["dp_shard"]

        def state(weight: float, scale: float) -> dict:
            return {
                "weight": distribute_tensor(
                    torch.full((64, 32), weight, device="cuda"), mesh, [Shard(0)]
                ),
                "scale": distribute_tensor(torch.tensor(scale, device="cuda"), mesh, [Replicate()]),
            }

        release = threading.Event()
        real_write = FileSystemWriter.write_data

        def held_write(writer, plan, planner):
            assert release.wait(timeout=60)
            return real_write(writer, plan, planner)

        monkeypatch.setattr(FileSystemWriter, "write_data", held_write)
        live = state(1.0, 1.0)
        checkpoint_id = os.path.join(shared_tmp_dir, "pinned")
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_pinned)
        try:
            ckpt.save(live, checkpoint_id=checkpoint_id)
            with torch.no_grad():
                for tensor in live.values():
                    tensor.mul_(11.0)
        finally:
            release.set()
        ckpt.wait()
        dist.barrier()
        loaded = state(0.0, 0.0)
        dcp.load(loaded, checkpoint_id=checkpoint_id)
        assert torch.equal(loaded["weight"].full_tensor(), torch.ones(64, 32, device="cuda"))
        assert loaded["scale"].full_tensor().item() == 1.0


def _refusals(call) -> list[str | None]:
    """Each rank's ``ValueError`` message from ``call``, None where it raised none."""
    message = None
    try:
        call()
    except ValueError as error:
        message = str(error)
    messages: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(messages, message)
    return messages


class TestModelFitAcrossRanks:
    """A checkpoint of another model is refused on every rank alike, before DCP reads a tensor."""

    def test_every_rank_refuses_a_shallower_model(self, distributed_env, shared_tmp_dir):
        from kempnerforge.config.schema import OptimizerConfig

        torch.manual_seed(0)
        deep = Transformer(replace(SMALL_CONFIG, n_layers=4)).cuda()
        apply_fsdp2(deep, distributed_env)
        opt = build_optimizer(deep, OptimizerConfig(lr=1e-3, fused=False))
        deep(torch.randint(0, 512, (2, 32), device="cuda")).sum().backward()
        opt.step()
        CheckpointManager(CheckpointConfig(dir=shared_tmp_dir), deep, opt).save(step=1)

        shallow = Transformer(SMALL_CONFIG).cuda()
        apply_fsdp2(shallow, distributed_env)
        opt2 = build_optimizer(shallow, OptimizerConfig(lr=1e-3, fused=False))
        before = [p.to_local().detach().clone() for p in shallow.parameters()]
        manager = CheckpointManager(CheckpointConfig(dir=shared_tmp_dir), shallow, opt2)
        messages = _refusals(manager.load)
        assert messages[0] is not None, "a 2-layer model loaded a 4-layer checkpoint"
        assert messages == [messages[0]] * dist.get_world_size()
        assert "such as ['model.layers.2." in messages[0]
        for b, p in zip(before, shallow.parameters(), strict=True):
            assert torch.equal(b, p.to_local())

    def test_every_pipeline_stage_refuses_when_one_stage_does_not_fit(
        self, distributed_env, shared_tmp_dir
    ):
        """Two stages save into pp0/ and pp1/ through their own groups; stage 1 resumes with
        two layers fewer than it saved, stage 0 with the model it saved."""
        world = dist.get_world_size()
        if world % 2:
            pytest.skip("needs an even number of ranks, two stages")
        group, _ = dist.new_subgroups_by_enumeration(
            [list(range(0, world, 2)), list(range(1, world, 2))]
        )
        stage = dist.get_rank() % 2

        def stage_run(n_layers):
            torch.manual_seed(stage)
            model = Transformer(replace(SMALL_CONFIG, n_layers=n_layers)).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            manager = CheckpointManager(
                CheckpointConfig(dir=shared_tmp_dir),
                model,
                opt,
                process_group=group,
                pp_rank=stage,
                pp_size=2,
            )
            return model, opt, manager

        model, opt, saver = stage_run(4)
        model(torch.randint(0, 512, (2, 32), device="cuda")).sum().backward()
        opt.step()
        saver.save(step=1)

        model, _, loader = stage_run(4 if stage == 0 else 2)
        before = [p.detach().clone() for p in model.parameters()]
        messages = _refusals(loader.load)
        assert messages[0] is not None and messages == [messages[0]] * world
        assert "step_1/pp1 holds" in messages[0]
        assert "such as ['model.layers.2." in messages[0]
        assert "pp0 holds" not in messages[0]
        for b, p in zip(before, model.parameters(), strict=True):
            assert torch.equal(b, p)


class TestStageReadFailure:
    """Two stages save into pp0/ and pp1/ through their own groups, and pp1/'s shards are cut
    short. DCP reports the failed read to stage 1's ranks alone; every rank raises at once."""

    GROUP_TIMEOUT_S = 120

    @pytest.mark.parametrize("exclude", [None, ["optimizer"]], ids=["resume", "no-optimizer"])
    def test_every_rank_raises_when_one_stage_cannot_read(
        self, distributed_env, shared_tmp_dir, exclude
    ):
        from torch.distributed.checkpoint.api import CheckpointException

        world = dist.get_world_size()
        if world % 2:
            pytest.skip("needs an even number of ranks, two stages")
        group, _ = dist.new_subgroups_by_enumeration(
            [list(range(0, world, 2)), list(range(1, world, 2))]
        )
        stage = dist.get_rank() % 2

        def stage_run():
            torch.manual_seed(stage)
            model = Transformer(SMALL_CONFIG).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            manager = CheckpointManager(
                CheckpointConfig(dir=shared_tmp_dir),
                model,
                opt,
                process_group=group,
                pp_rank=stage,
                pp_size=2,
                group_timeout_sec=self.GROUP_TIMEOUT_S,
            )
            return model, opt, manager

        model, opt, saver = stage_run()
        model(torch.randint(0, 512, (2, 32), device="cuda")).sum().backward()
        opt.step()
        saver.save(step=1)
        dist.barrier()
        if dist.get_rank() == 0:
            for shard in Path(shared_tmp_dir, "step_1", "pp1").glob("*.distcp"):
                shard.write_bytes(shard.read_bytes()[:64])
        dist.barrier()

        _, _, loader = stage_run()
        start = time.monotonic()
        raised = None
        try:
            loader.load(exclude_keys=exclude)
        except (Exception, CheckpointException) as error:
            raised = (type(error).__name__, str(error))
        outcomes: list = [None] * world
        dist.all_gather_object(outcomes, (raised, time.monotonic() - start))
        stage_1 = list(range(1, world, 2))
        for rank, (error, seconds) in enumerate(outcomes):
            assert error is not None, f"rank {rank} loaded"
            assert seconds < self.GROUP_TIMEOUT_S / 2, f"rank {rank} waited {seconds:.0f} s"
            if rank % 2:
                assert error[0] == "CheckpointException", f"rank {rank}: {error}"
            else:
                expected = ("RuntimeError", f"Checkpoint load failed on ranks {stage_1}")
                assert error == expected, f"rank {rank}: {error}"
