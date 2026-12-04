"""Checkpoints across pipeline layouts: what a run loads from a checkpoint of another layout.

A pipeline stage loads its own layers' weights from a checkpoint saved without pipeline
parallelism, and its parameters' optimizer state, each of its param groups with the settings
of the saved group that holds its parameters, so the pipeline takes the steps the run that
saved it would have taken. A stage whose groups do not each hold parameters of one saved group
refuses that state before anything is read. A run refuses a stage checkpoint saved at another
pipeline degree, or saved under pipeline parallelism when it has none, naming both layouts and
the dcp-to-hf, hf-to-dcp and load_path route. A run refuses a deeper model's checkpoint on
every rank alike before any tensor is read, also with ``checkpoint.ignore_extra_model_tensors``
set when a stage directory lacks a layer its stage holds. The cases run in one process, with
the stages chained, and across gloo ranks on CPU with real stage modules under FSDP2 and a
real pipeline schedule.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from kempnerforge.checkpoint import manager as manager_module
from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.optimizer import OptimizerConfig
from kempnerforge.config.scheduler import SchedulerConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.distributed.parallel import apply_fsdp2
from kempnerforge.distributed.pipeline_parallel import (
    build_pipeline_schedule,
    build_pipeline_stage,
    build_stage_module,
)
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.entry import build_checkpoint_manager, restore_checkpoint
from kempnerforge.training.optimizer import build_optimizer
from kempnerforge.training.runtime import PipelineBundle, RuntimeContext
from kempnerforge.training.scheduler import build_scheduler
from tests.gloo_ranks import gloo_group, spawn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from convert_checkpoint import dcp_to_hf, hf_to_dcp

MODEL = ModelConfig(dim=32, n_layers=4, n_heads=4, vocab_size=64, max_seq_len=16)
FP32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
STEP = 3
TOKENS = 96
ROUTE = r"dcp-to-hf.*hf-to-dcp.*checkpoint\.load_path"
FRESH_OPTIMIZER = r'exclude_from_loading=\["optimizer"\]'
OVERRIDE = "checkpoint.ignore_extra_model_tensors = true"
GROUP_TIMEOUT_S = 30
STEPS = 6
SCHEDULE = SchedulerConfig(warmup_steps=2)
PATTERNS = {"blocks": ["layers.*"]}
SETUPS: dict[str, dict[str, Any]] = {
    "adamw": {},
    "muon": {"name": "muon"},
    "adamw-multipliers": {"lr_multipliers": {"blocks": 2.0}},
    "muon-multipliers": {"name": "muon", "lr_multipliers": {"blocks": 2.0}},
    "adamw-decay-all": {"weight_decay_scope": "all"},
}


def _source() -> dict[str, torch.Tensor]:
    """The whole model's weights, the same on every rank."""
    torch.manual_seed(0)
    return Transformer(MODEL).state_dict()


def _stepped(model: torch.nn.Module, lr: float = 0.1) -> torch.optim.Optimizer:
    """AdamW after one step, so it holds state to save; at ``lr=0`` the weights stay put."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    return optimizer


def _differs(model: torch.nn.Module, weights: dict[str, torch.Tensor]) -> bool:
    return any(not torch.equal(value, weights[key]) for key, value in model.state_dict().items())


def _stage(stage: int, stages: int, weights: dict[str, torch.Tensor] | None = None):
    torch.manual_seed(1)
    module = build_stage_module(MODEL, stage, stages)
    if weights is not None:
        module.load_state_dict({key: weights[key] for key in module.state_dict()})
    return module


def _save_stages(ckpt_dir: Path, stages: int, *, record: bool = True) -> dict[str, torch.Tensor]:
    """Save the source weights as ``stages`` stages save them, one stage at a time."""
    weights = _source()
    for k in range(stages):
        stage = _stage(k, stages, weights)
        CheckpointManager(
            CheckpointConfig(dir=str(ckpt_dir)),
            stage,
            _stepped(stage, lr=0.0),
            pp_rank=k,
            pp_size=stages if record else None,
        ).save(STEP, tokens_seen=TOKENS)
    return weights


def _save_flat(ckpt_dir: Path, *, stepped: bool = True) -> dict[str, torch.Tensor]:
    """Save the whole model without pipeline parallelism; return the weights it saved."""
    weights = _source()
    model = Transformer(MODEL)
    model.load_state_dict(weights)
    optimizer = _stepped(model) if stepped else torch.optim.AdamW(model.parameters(), lr=0.1)
    CheckpointManager(CheckpointConfig(dir=str(ckpt_dir)), model, optimizer).save(
        STEP, tokens_seen=TOKENS
    )
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _stage_manager(ckpt_dir: Path, stage: int, stages: int, **kwargs: Any):
    module = _stage(stage, stages)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.1)
    config = CheckpointConfig(dir=str(ckpt_dir))
    return module, optimizer, CheckpointManager(config, module, optimizer, pp_rank=stage, **kwargs)


def _settings(setup: str, **overrides: Any) -> OptimizerConfig:
    """The optimizer config of ``setup``, one of ``SETUPS``."""
    return OptimizerConfig(lr=0.01, fused=False, **SETUPS[setup], **overrides)


def _recorded(settings: OptimizerConfig) -> dict[str, Any]:
    """The optimizer settings a manager records with each save and compares on a load."""
    return {
        "weight_decay_scope": settings.weight_decay_scope,
        "lr_multipliers": settings.lr_multipliers,
        "module_patterns": PATTERNS,
    }


def _optimizer(model: torch.nn.Module, settings: OptimizerConfig) -> tuple[Any, Any]:
    """The optimizer training builds for ``model`` under ``settings``, and its LR schedule."""
    optimizer = build_optimizer(model, settings, module_patterns=PATTERNS)
    return optimizer, build_scheduler(optimizer, SCHEDULE, max_steps=STEPS)


def _batches(rows: int = 2) -> list[torch.Tensor]:
    """The token batches of the ``STEPS`` training steps, the same on every rank."""
    generator = torch.Generator().manual_seed(7)
    shape = (rows, MODEL.max_seq_len)
    return [torch.randint(0, MODEL.vocab_size, shape, generator=generator) for _ in range(STEPS)]


def _loss(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten())


def _by_name(model: torch.nn.Module, optimizers: list[Any]) -> dict[str, tuple[dict, dict]]:
    """Each parameter's param group settings and whole optimizer state, by the parameter's name.

    Under FSDP2 the state is gathered, so every rank of the model's mesh calls this.
    """
    names = {param: name for name, param in model.named_parameters()}
    held = {}
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            settings = {key: value for key, value in group.items() if key != "params"}
            for param in group["params"]:
                state = {
                    key: value.full_tensor() if isinstance(value, DTensor) else value.clone()
                    for key, value in optimizer.state[param].items()
                }
                held[names[param]] = (settings, state)
    return held


def _assert_holds_the_saved(loaded: dict, saved: dict) -> None:
    """Each parameter in ``loaded`` has the settings and the state ``saved`` has for it."""
    for name, (settings, state) in loaded.items():
        saved_settings, saved_state = saved[name]
        assert settings == saved_settings, name
        assert state.keys() == saved_state.keys(), name
        for key, value in state.items():
            assert torch.equal(value, saved_state[key]), f"{name} {key}"


def _uninterrupted(root: Path, settings: OptimizerConfig) -> tuple[list[float], dict, dict]:
    """Train the whole model for ``STEPS`` steps, saving it without PP after ``STEP``.

    Returns the loss of every step, each parameter's settings and optimizer state at the save
    (see ``_by_name``), and the weights the last step leaves.
    """
    model = Transformer(MODEL)
    model.load_state_dict(_source())
    optimizer, scheduler = _optimizer(model, settings)
    config = CheckpointConfig(dir=str(root))
    manager = CheckpointManager(config, model, optimizer, **_recorded(settings))
    losses: list[float] = []
    saved: dict = {}
    for step, tokens in enumerate(_batches(), start=1):
        loss = _loss(model(tokens), tokens)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        losses.append(loss.item())
        if step == STEP:
            manager.save(step, tokens_seen=TOKENS, scheduler=scheduler)
            saved = _by_name(model, manager.checkpointed_optimizers)
    return losses, saved, {key: value.detach().clone() for key, value in model.state_dict().items()}


def _resumed_stages(root: Path, settings: OptimizerConfig, stages: int) -> list[tuple]:
    """Each stage of ``stages``, loaded from the checkpoint ``_uninterrupted`` saved in ``root``.

    Each comes with its optimizer, its LR schedule, and its parameters' settings and optimizer
    state after the load (see ``_by_name``).
    """
    resumed = []
    for stage in range(stages):
        module = _stage(stage, stages)
        optimizer, scheduler = _optimizer(module, settings)
        manager = CheckpointManager(
            CheckpointConfig(dir=str(root / "run")),
            module,
            optimizer,
            pp_rank=stage,
            pp_size=stages,
            **_recorded(settings),
        )
        path = str(root / "flat" / f"step_{STEP}")
        assert manager.load(path=path, scheduler=scheduler)[:2] == (STEP, TOKENS)
        assert manager.restored_optimizer
        loaded = _by_name(module, manager.checkpointed_optimizers)
        resumed.append((module, optimizer, scheduler, loaded))
    return resumed


def _chain_losses(stages: list[tuple], batches: list[torch.Tensor]) -> list[float]:
    """Train the stages chained in one process, as the pipeline runs them; each step's loss."""
    losses = []
    for tokens in batches:
        hidden = tokens
        for module, *_ in stages:
            hidden = module(hidden)
        loss = _loss(hidden, tokens)
        loss.backward()
        for _, optimizer, scheduler, _ in stages:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
        losses.append(loss.item())
    return losses


def _save_trained(
    root: Path,
    settings: OptimizerConfig,
    untrained: str = "",
    unstepped: str = "",
    edit_groups: Callable[[list[Any]], None] | None = None,
) -> None:
    """Save the whole model without PP after a step of the optimizer ``settings`` builds.

    The parameters whose names start with ``untrained`` are frozen before it is built, so it
    holds none of them, and those whose names start with ``unstepped`` lose their gradient
    before the step, so it holds them without state. ``edit_groups``, when given, changes the
    param groups of the optimizers the manager checkpoints before the save, as another
    version of them would have saved them.
    """
    model = Transformer(MODEL)
    model.load_state_dict(_source())
    for name, param in model.named_parameters():
        param.requires_grad_(not (untrained and name.startswith(untrained)))
    optimizer = build_optimizer(model, settings)
    tokens = _batches()[0]
    _loss(model(tokens), tokens).backward()
    for name, param in model.named_parameters():
        if unstepped and name.startswith(unstepped):
            param.grad = None
    optimizer.step()
    manager = CheckpointManager(CheckpointConfig(dir=str(root)), model, optimizer)
    if edit_groups is not None:
        edit_groups(manager.checkpointed_optimizers)
    manager.save(STEP, tokens_seen=TOKENS)


def _without_inner_betas(optimizers: list[Any]) -> None:
    """Take ``betas`` out of the param groups of Muon's inner AdamW."""
    for group in optimizers[1].param_groups:
        del group["betas"]


def _with_an_unknown_setting(optimizers: list[Any]) -> None:
    """Give every param group a setting no optimizer here has."""
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["unknown_setting"] = 1


class TestManagerArguments:
    @pytest.mark.parametrize(("pp_rank", "pp_size"), [(None, 2), (2, 2), (-1, 2)])
    def test_pp_size_needs_a_pp_rank_inside_it(self, tmp_path, pp_rank, pp_size):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        config = CheckpointConfig(dir=str(tmp_path))
        with pytest.raises(ValueError, match="pp_size needs a pp_rank"):
            CheckpointManager(config, model, optimizer, pp_rank=pp_rank, pp_size=pp_size)


class TestSavedDegree:
    def test_a_pipeline_save_records_its_degree(self, tmp_path):
        _save_stages(tmp_path, 2)
        meta = json.loads((tmp_path / f"step_{STEP}" / "metadata.json").read_text())
        assert meta["pp"] == 2

    def test_a_save_without_pipeline_parallelism_records_no_degree(self, tmp_path):
        """The default save writes what it wrote before: one index at the top, no new key."""
        _save_flat(tmp_path)
        step_dir = tmp_path / f"step_{STEP}"
        meta = json.loads((step_dir / "metadata.json").read_text())
        assert meta == {"step": STEP, "tokens_seen": TOKENS}
        assert (step_dir / ".metadata").is_file()
        assert not [d for d in step_dir.iterdir() if d.name.startswith("pp")]


class TestStageLoadsAFlatCheckpoint:
    @pytest.mark.parametrize("stage", [0, 1])
    def test_each_stage_loads_its_own_layers(self, tmp_path, stage):
        saved = _save_flat(tmp_path / "flat")
        module, optimizer, manager = _stage_manager(tmp_path / "run", stage, 2, pp_size=2)
        assert _differs(module, saved)
        path = str(tmp_path / "flat" / f"step_{STEP}")
        assert manager.load(path=path, exclude_keys=["optimizer"])[:2] == (STEP, TOKENS)
        assert not _differs(module, saved)
        assert not optimizer.state

    def test_a_checkpoint_with_tied_embeddings_gives_the_last_stage_its_head(self, tmp_path):
        """A save without PP keeps both names of a tied weight, so a stage, which never ties,
        loads the output head as the token embedding it was tied to."""
        tied = Transformer(replace(MODEL, tie_embeddings=True))
        CheckpointManager(
            CheckpointConfig(dir=str(tmp_path / "flat")), tied, _stepped(tied, lr=0.0)
        ).save(STEP, tokens_seen=TOKENS)
        module, _, manager = _stage_manager(tmp_path / "run", 1, 2, pp_size=2)
        path = str(tmp_path / "flat" / f"step_{STEP}")
        manager.load(path=path, exclude_keys=["optimizer"])
        assert module.output_head is not None and tied.token_embedding is not None
        assert torch.equal(module.output_head.proj.weight, tied.token_embedding.embedding.weight)

    @pytest.mark.parametrize("pp_size", [2, None], ids=["degree", "no-degree"])
    def test_each_stage_loads_its_optimizer_state_too(self, tmp_path, pp_size):
        saved = _save_flat(tmp_path / "flat")
        for stage in (0, 1):
            module, optimizer, manager = _stage_manager(tmp_path / "run", stage, 2, pp_size=pp_size)
            assert manager.load(path=str(tmp_path / "flat" / f"step_{STEP}"))[:2] == (STEP, TOKENS)
            assert not _differs(module, saved)
            assert manager.restored_optimizer
            assert len(optimizer.state) == len(list(module.parameters()))

    def test_a_checkpoint_without_optimizer_state_loads_whole(self, tmp_path):
        """Saved before the first step, as an hf-to-dcp import is: the optimizer starts fresh."""
        saved = _save_flat(tmp_path / "flat", stepped=False)
        module, optimizer, manager = _stage_manager(tmp_path / "run", 1, 2, pp_size=2)
        assert manager.load(path=str(tmp_path / "flat" / f"step_{STEP}"))[:2] == (STEP, TOKENS)
        assert not _differs(module, saved)
        assert not optimizer.state


class TestStageResumesAFlatOptimizer:
    @pytest.mark.parametrize("stages", [2, 3])
    @pytest.mark.parametrize("setup", list(SETUPS))
    def test_the_stages_continue_the_run_saved_without_pp(self, tmp_path, setup, stages):
        """Each stage loads the settings and the state the whole model's optimizer held for its
        parameters, and the stages then take the uninterrupted run's steps, bit for bit."""
        settings = _settings(setup)
        losses, saved, final = _uninterrupted(tmp_path / "flat", settings)
        resumed = _resumed_stages(tmp_path, settings, stages)
        loaded = {name: held for *_, part in resumed for name, held in part.items()}
        assert loaded.keys() == saved.keys()
        _assert_holds_the_saved(loaded, saved)
        assert _chain_losses(resumed, _batches()[STEP:]) == losses[STEP:]
        for module, *_ in resumed:
            for key, value in module.state_dict().items():
                assert torch.equal(value, final[key]), key

    def test_a_muon_middle_stage_takes_the_norms_group_by_its_parameters(self, tmp_path):
        """The middle one of three stages holds neither the token embedding nor the output head,
        so Muon gives it no AdamW group of theirs, and its group of norms stands where the whole
        model's group of the embedding and the head stood. It still loads the norms' group."""
        settings = _settings("muon")
        _uninterrupted(tmp_path / "flat", settings)
        path = tmp_path / "flat" / f"step_{STEP}"
        saved_keys = manager_module._dcp_keys(path)
        assert manager_module._saved_optimizer_param_groups(saved_keys) == 3
        module = _stage(1, 3)
        optimizer, scheduler = _optimizer(module, settings)
        (adamw,) = optimizer.inner_optimizers
        assert len(optimizer.param_groups) == len(adamw.param_groups) == 1
        names = {param: name for name, param in module.named_parameters()}
        norms = [names[param] for param in adamw.param_groups[0]["params"]]
        assert norms and all(name.endswith("norm.weight") for name in norms)
        manager = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path / "run")),
            module,
            optimizer,
            pp_rank=1,
            pp_size=3,
            **_recorded(settings),
        )
        manager.load(path=str(path), scheduler=scheduler)
        assert adamw.param_groups[0]["weight_decay"] == 0.0
        assert adamw.param_groups[0]["betas"] == settings.betas
        hidden = module(torch.randn(2, MODEL.max_seq_len, MODEL.dim))
        hidden.square().mean().backward()
        optimizer.step()

    def test_a_setting_only_the_save_has_stays_out_of_every_stage(self, tmp_path):
        """A load without PP reads each group through its own group's keys, so a setting that
        only the saved groups have stays unread; each stage leaves it out too."""
        settings = _settings("muon")
        _save_trained(tmp_path / "flat", settings, edit_groups=_with_an_unknown_setting)
        for stage in range(3):
            module = _stage(stage, 3)
            manager = CheckpointManager(
                CheckpointConfig(dir=str(tmp_path / "run")),
                module,
                build_optimizer(module, settings),
                pp_rank=stage,
                pp_size=3,
            )
            manager.load(path=str(tmp_path / "flat" / f"step_{STEP}"))
            assert manager.restored_optimizer
            groups = [g for opt in manager.checkpointed_optimizers for g in opt.param_groups]
            assert groups and not any("unknown_setting" in group for group in groups)


class TestStageRefusesAFlatOptimizer:
    @staticmethod
    def _refusal(tmp_path: Path, stage: int, optimizer_for: Any, stages: int = 2) -> str:
        """Load the saved checkpoint into stage ``stage`` of ``stages``, with the optimizer
        ``optimizer_for`` builds for it; return the refusal, which leaves its weights as they
        were."""
        module = _stage(stage, stages)
        before = {key: value.clone() for key, value in module.state_dict().items()}
        config = CheckpointConfig(dir=str(tmp_path / "run"))
        optimizer = optimizer_for(module)
        manager = CheckpointManager(config, module, optimizer, pp_rank=stage, pp_size=stages)
        expected = rf"saved without pipeline parallelism.*{FRESH_OPTIMIZER}"
        with pytest.raises(RuntimeError, match=expected) as refusal:
            manager.load(path=str(tmp_path / "flat" / f"step_{STEP}"))
        assert not _differs(module, before)
        return str(refusal.value)

    def test_a_group_with_parameters_of_two_saved_groups_is_refused(self, tmp_path):
        """Saved under the default weight-decay scope, whose decay and no-decay groups split the
        parameters that the stage, decaying them all, holds in one group."""
        _save_trained(tmp_path / "flat", _settings("adamw"))
        decay_all = _settings("adamw-decay-all")
        message = self._refusal(tmp_path, 0, lambda module: build_optimizer(module, decay_all))
        assert "this stage's param group 0 are in the checkpoint's param groups [0, 1]" in message

    def test_a_group_with_parameters_no_saved_group_holds_is_refused(self, tmp_path):
        """The output head did not train at the save, so no saved group lists it, and the last
        stage trains it."""
        _save_trained(tmp_path / "flat", _settings("adamw"), untrained="output_head.")
        settings = _settings("adamw")
        message = self._refusal(tmp_path, 1, lambda module: build_optimizer(module, settings))
        assert (
            "none of the checkpoint's param groups lists 1 parameters of this stage's param "
            "group 0, such as ['output_head.proj.weight']"
        ) in message

    def test_two_groups_with_parameters_of_one_saved_group_are_refused(self, tmp_path):
        """Saved with every parameter decayed in one group, which the stage splits in two."""
        _save_trained(tmp_path / "flat", _settings("adamw-decay-all"))
        settings = _settings("adamw")
        message = self._refusal(tmp_path, 0, lambda module: build_optimizer(module, settings))
        assert (
            "this stage's param groups 0 and 1 both hold parameters of the checkpoint's param "
            "group 0"
        ) in message

    def test_an_empty_group_needs_an_empty_saved_group_in_its_place(self, tmp_path):
        _save_trained(tmp_path / "flat", _settings("adamw"))

        def leading_empty_group(module: torch.nn.Module) -> torch.optim.Optimizer:
            decay = [param for param in module.parameters() if param.ndim > 1]
            rest = [param for param in module.parameters() if param.ndim <= 1]
            groups = [{"params": []}, {"params": decay}, {"params": rest, "weight_decay": 0.0}]
            return torch.optim.AdamW(groups, lr=0.01)

        message = self._refusal(tmp_path, 0, leading_empty_group)
        assert (
            "this stage's param group 0 holds no parameter the saved optimizer held, and the "
            "checkpoint has no empty param group 0"
        ) in message

    def test_a_saved_group_without_a_setting_of_the_stage_group_is_refused(self, tmp_path):
        """The saved groups of Muon's inner AdamW lack ``betas``, as a save made before the
        optimizer gained a setting would. A load without PP fails on it, and the middle one of
        three stages refuses it too, where its first step would have failed."""
        settings = _settings("muon")
        _save_trained(tmp_path / "flat", settings, edit_groups=_without_inner_betas)
        message = self._refusal(
            tmp_path, 1, lambda module: build_optimizer(module, settings), stages=3
        )
        assert "the saved param group this stage's param group 1 takes has no ['betas']" in message

    def test_a_parameter_without_state_or_record_is_refused(self, tmp_path, monkeypatch):
        """Saved before the never-stepped record was kept, the checkpoint lists the output head,
        which never stepped, with neither state nor a record, so the last stage's read would
        fail on that stage alone; it refuses before the read."""
        settings = _settings("adamw")
        with monkeypatch.context() as patch:
            patch.setattr(manager_module, "_never_stepped_record", lambda optim_state: {})
            _save_trained(tmp_path / "flat", settings, unstepped="output_head.")
        message = self._refusal(tmp_path, 1, lambda module: build_optimizer(module, settings))
        assert (
            "holds neither optimizer state nor a never-stepped record for 1 parameters of this "
            "stage, such as ['output_head.proj.weight']"
        ) in message


class TestStageCheckpointRefusals:
    def test_a_run_without_pipeline_parallelism_refuses_it(self, tmp_path):
        _save_stages(tmp_path / "staged", 2)
        model = Transformer(MODEL)
        manager = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path / "run")),
            model,
            torch.optim.AdamW(model.parameters(), lr=0.1),
        )
        path = str(tmp_path / "staged" / f"step_{STEP}")
        for exclude in (None, ["optimizer"]):
            with pytest.raises(ValueError, match=rf"at pp=2.*no pipeline parallelism.*{ROUTE}"):
                manager.load(path=path, exclude_keys=exclude)

    def test_a_train_state_load_reads_no_shards_and_takes_any_layout(self, tmp_path):
        _save_stages(tmp_path / "staged", 2)
        model = Transformer(MODEL)
        manager = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path / "run")),
            model,
            torch.optim.AdamW(model.parameters(), lr=0.1),
        )
        path = str(tmp_path / "staged" / f"step_{STEP}")
        assert manager.load(path=path, exclude_keys=["model", "optimizer"])[:2] == (STEP, TOKENS)

    @pytest.mark.parametrize("record", [True, False], ids=["recorded", "unrecorded"])
    def test_another_degree_is_refused(self, tmp_path, record):
        _save_stages(tmp_path / "staged", 2, record=record)
        _, _, manager = _stage_manager(tmp_path / "run", 0, 4, pp_size=4)
        saved_as = "at pp=2" if record else "2 stage directories"
        with pytest.raises(ValueError, match=rf"{saved_as}.*this run has pp=4.*{ROUTE}"):
            manager.load(path=str(tmp_path / "staged" / f"step_{STEP}"))


class TestStageCheckpointLoads:
    @pytest.mark.parametrize("record", [True, False], ids=["recorded", "unrecorded"])
    @pytest.mark.parametrize("pp_size", [2, None], ids=["degree", "no-degree"])
    def test_the_same_degree_loads_every_stage(self, tmp_path, record, pp_size):
        """A checkpoint saved before the degree was recorded loads at its own layout."""
        weights = _save_stages(tmp_path / "staged", 2, record=record)
        for stage in (0, 1):
            module, optimizer, manager = _stage_manager(tmp_path / "run", stage, 2, pp_size=pp_size)
            path = str(tmp_path / "staged" / f"step_{STEP}")
            assert manager.load(path=path)[:2] == (STEP, TOKENS)
            assert not _differs(module, weights)
            assert optimizer.state


class TestResumeFallback:
    @staticmethod
    def _step(root: Path, step: int, stages: list[int], *, record: int | None = None) -> Path:
        step_dir = root / f"step_{step}"
        for k in stages:
            (step_dir / f"pp{k}").mkdir(parents=True)
            (step_dir / f"pp{k}" / ".metadata").write_text("")
        meta = {"step": step, **({"pp": record} if record else {})}
        (step_dir / "metadata.json").write_text(json.dumps(meta))
        return step_dir

    def test_a_recorded_stage_that_never_saved_is_noticed(self, tmp_path):
        self._step(tmp_path, 5, [0, 1], record=2)
        torn = self._step(tmp_path, 10, [0], record=2)
        assert CheckpointManager._newest_saved_beside(torn) == tmp_path / "step_5"

    def test_an_unrecorded_stage_that_never_saved_is_noticed_with_the_degree(self, tmp_path):
        self._step(tmp_path, 5, [0, 1])
        torn = self._step(tmp_path, 10, [0])
        assert CheckpointManager._newest_saved_beside(torn) == torn
        assert CheckpointManager._newest_saved_beside(torn, 2) == tmp_path / "step_5"


def _mesh(shape: tuple[int, ...], names: tuple[str, ...]) -> DeviceMesh:
    return init_device_mesh("cpu", shape, mesh_dim_names=names)


def _job(
    rank: int,
    world: int,
    mesh: DeviceMesh,
    ckpt_dir: str,
    *,
    optimizer: OptimizerConfig | None = None,
    **checkpoint: Any,
) -> tuple[JobConfig, RuntimeContext, PipelineBundle | None]:
    """The config, runtime and pipeline of a run on ``mesh``, as training builds them."""
    config = JobConfig(
        model=MODEL,
        train=TrainConfig(batch_size=1, seq_len=16),
        checkpoint=CheckpointConfig(dir=ckpt_dir, **checkpoint),
        optimizer=optimizer if optimizer is not None else OptimizerConfig(),
    )
    runtime = RuntimeContext(
        rank=rank, local_rank=rank, world_size=world, device=torch.device("cpu"), device_mesh=mesh
    )
    if "pp" not in (mesh.mesh_dim_names or ()):
        return config, runtime, None
    config.distributed.pp = mesh["pp"].size()
    pipeline = PipelineBundle(rank=mesh.get_local_rank("pp"), size=mesh["pp"].size(), schedule=None)
    return config, runtime, pipeline


def _model(mesh: DeviceMesh, weights: dict[str, torch.Tensor] | None = None) -> torch.nn.Module:
    """This rank's stage on ``mesh``, or the whole model without ``pp``, under FSDP2."""
    torch.manual_seed(1)
    if "pp" in (mesh.mesh_dim_names or ()):
        model = build_stage_module(MODEL, mesh.get_local_rank("pp"), mesh["pp"].size())
    else:
        model = Transformer(MODEL)
    if weights is not None:
        model.load_state_dict({key: weights[key] for key in model.state_dict()})
    apply_fsdp2(model, mesh, mp_policy=FP32)
    return model


def _full(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.full_tensor() if isinstance(value, DTensor) else value.detach().clone()
        for key, value in model.state_dict().items()
    }


def _train_and_save(
    rank: int, world: int, mesh: DeviceMesh, ckpt_dir: str, lr: float = 0.1
) -> tuple[dict[str, torch.Tensor], dict]:
    """Save the source weights after a step at ``lr`` on ``mesh``; return the weights saved, and
    each parameter's optimizer settings and state (see ``_by_name``)."""
    config, runtime, pipeline = _job(rank, world, mesh, ckpt_dir)
    model = _model(mesh, _source())
    optimizer = _stepped(model, lr)
    manager = build_checkpoint_manager(config, runtime, model, optimizer, pipeline)
    manager.save(STEP, tokens_seen=TOKENS)
    manager.wait()
    return _full(model), _by_name(model, [optimizer])


def _restore(
    rank: int, world: int, mesh: DeviceMesh, ckpt_dir: str, **checkpoint: Any
) -> tuple[tuple[int, int], dict[str, torch.Tensor]]:
    """Start a run on ``mesh`` as training does; return the step it resumed and its weights."""
    config, runtime, pipeline = _job(rank, world, mesh, ckpt_dir, **checkpoint)
    model = _model(mesh)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    manager = build_checkpoint_manager(config, runtime, model, optimizer, pipeline)
    resumed = restore_checkpoint(config, model, None, manager)
    return resumed, _full(model)


def _assert_holds(loaded: dict[str, torch.Tensor], saved: dict[str, torch.Tensor]) -> None:
    for key, value in loaded.items():
        assert torch.equal(value, saved[key]), key


def _check_a_flat_checkpoint_warm_starts_stages(rank: int, world: int, port: int, root: str):
    with gloo_group(rank, world, port):
        flat = _mesh((world,), ("dp_shard",))
        saved, held = _train_and_save(rank, world, flat, f"{root}/flat")
        staged = _mesh((2, world // 2), ("pp", "dp_shard"))
        resumed, loaded = _restore(
            rank,
            world,
            staged,
            f"{root}/warm",
            load_path=f"{root}/flat/step_{STEP}",
            exclude_from_loading=["optimizer"],
        )
        assert resumed == (STEP, TOKENS)
        assert loaded.keys() < saved.keys()
        _assert_holds(loaded, saved)
        config, runtime, pipeline = _job(
            rank, world, staged, f"{root}/flat", ignore_rank_state_mismatch=True
        )
        model = _model(staged)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        manager = build_checkpoint_manager(config, runtime, model, optimizer, pipeline)
        assert restore_checkpoint(config, model, None, manager) == (STEP, TOKENS)
        assert manager.restored_optimizer
        _assert_holds(_full(model), saved)
        state = _by_name(model, [optimizer])
        assert state.keys() < held.keys()
        _assert_holds_the_saved(state, held)


def _flat_run(rank: int, world: int, root: str, settings: OptimizerConfig) -> tuple[list, dict]:
    """Train the whole model under FSDP2 over ``world`` ranks for ``STEPS`` steps, saving it
    without PP after ``STEP``, each rank on its share of each batch's rows.

    Returns the mean loss of every step, and each parameter's settings and optimizer state at
    the save (see ``_by_name``).
    """
    mesh = _mesh((world,), ("dp_shard",))
    config, runtime, _ = _job(rank, world, mesh, f"{root}/flat", optimizer=settings)
    model = _model(mesh, _source())
    optimizer, scheduler = _optimizer(model, settings)
    manager = build_checkpoint_manager(config, runtime, model, optimizer, None)
    losses: list[float] = []
    saved: dict = {}
    for step, tokens in enumerate(_batches(rows=2 * world), start=1):
        rows = tokens.chunk(world)[rank]
        loss = _loss(model(rows), rows)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        total = loss.detach().clone()
        dist.all_reduce(total)
        losses.append(total.item() / world)
        if step == STEP:
            manager.save(step, tokens_seen=TOKENS, scheduler=scheduler)
            manager.wait()
            saved = _by_name(model, manager.checkpointed_optimizers)
    return losses, saved


def _pipeline_losses(stage_module: torch.nn.Module, mesh: DeviceMesh, train: tuple) -> list[float]:
    """Train this rank's stage through a 1F1B schedule of one micro-batch per stage.

    ``train`` holds the stage's optimizer and LR schedule. Returns the mean loss of each step on
    the last stage, and nothing on the others.
    """
    optimizer, scheduler = train
    stages = mesh["pp"].size()
    batches = _batches(rows=2 * stages)[STEP:]
    stage = build_pipeline_stage(
        stage_module,
        mesh,
        torch.device("cpu"),
        batch_size=2,
        seq_len=MODEL.max_seq_len,
        param_dtype=torch.float32,
    )
    schedule = build_pipeline_schedule(stage, n_microbatches=stages, loss_fn=_loss)
    first = mesh.get_local_rank("pp") == 0
    losses = []
    for tokens in batches:
        step_losses: list[torch.Tensor] = []
        schedule.step(*([tokens] if first else []), target=tokens, losses=step_losses)
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        if step_losses:
            losses.append(torch.stack(step_losses).mean().item())
    return losses


def _check_stages_continue_a_flat_run(
    rank: int, world: int, port: int, root: str, setup: str, overrides: dict
):
    """A run under FSDP2 over ``world`` ranks saves without PP. A pipeline of ``world`` stages,
    one rank each, resumes it through ``checkpoint.load_path``: each stage holds the settings
    and the state the run's optimizer held for its parameters, and the steps that follow are
    the uninterrupted run's."""
    with gloo_group(rank, world, port):
        settings = _settings(setup, **overrides)
        losses, saved = _flat_run(rank, world, root, settings)
        staged = _mesh((world,), ("pp",))
        load_path = f"{root}/flat/step_{STEP}"
        config, runtime, pipeline = _job(
            rank, world, staged, f"{root}/staged", optimizer=settings, load_path=load_path
        )
        model = _model(staged)
        optimizer, scheduler = _optimizer(model, settings)
        manager = build_checkpoint_manager(config, runtime, model, optimizer, pipeline)
        assert restore_checkpoint(config, model, scheduler, manager) == (STEP, TOKENS)
        loaded = _by_name(model, manager.checkpointed_optimizers)
        assert loaded.keys() < saved.keys()
        _assert_holds_the_saved(loaded, saved)
        resumed = _pipeline_losses(model, staged, (optimizer, scheduler))
        if rank == world - 1:
            expected = torch.tensor(losses[STEP:])
            torch.testing.assert_close(torch.tensor(resumed), expected, rtol=1e-4, atol=1e-6)
        else:
            assert not resumed


HEAD_REFUSALS = {
    "untrained": (
        "none of the checkpoint's param groups lists 1 parameters of this stage's param group "
        "0, such as ['output_head.proj.weight']"
    ),
    "unrecorded": (
        "holds neither optimizer state nor a never-stepped record for 1 parameters of this "
        "stage, such as ['output_head.proj.weight']"
    ),
}


def _check_a_stage_refuses_on_every_rank(rank: int, world: int, port: int, root: str, case: str):
    """The run saved without PP left its optimizer without state of the output head: under
    ``untrained`` the head did not train, so the optimizer held none of it, and under
    ``unrecorded`` it never stepped in a checkpoint saved before the never-stepped record was
    kept, which a stage's read would fail on alone. The last of two stages, which trains the
    head, refuses the optimizer state; every rank raises before any tensor is read, and none
    is left waiting for another."""
    with gloo_group(rank, world, port):
        flat = _mesh((world,), ("dp_shard",))
        config, runtime, _ = _job(rank, world, flat, f"{root}/flat")
        model = Transformer(MODEL)
        model.load_state_dict(_source())
        assert model.output_head is not None
        model.output_head.proj.weight.requires_grad_(case != "untrained")
        apply_fsdp2(model, flat, mp_policy=FP32)
        optimizer = build_optimizer(model, OptimizerConfig(fused=False))
        for param in model.parameters():
            if param.requires_grad and param is not model.output_head.proj.weight:
                param.grad = torch.ones_like(param)
        optimizer.step()
        manager = build_checkpoint_manager(config, runtime, model, optimizer, None)
        recorded = manager_module._never_stepped_record
        if case == "unrecorded":
            manager_module._never_stepped_record = lambda optim_state: {}
        manager.save(STEP, tokens_seen=TOKENS)
        manager.wait()
        manager_module._never_stepped_record = recorded
        staged = _mesh((world,), ("pp",))
        config, runtime, pipeline = _job(
            rank, world, staged, f"{root}/staged", load_path=f"{root}/flat/step_{STEP}"
        )
        config.distributed.nccl_timeout_sec = GROUP_TIMEOUT_S
        stage_module = _model(staged)
        before = _full(stage_module)
        optimizer = build_optimizer(stage_module, OptimizerConfig(fused=False))
        manager = build_checkpoint_manager(config, runtime, stage_module, optimizer, pipeline)
        outcomes = _outcomes(world, lambda: restore_checkpoint(config, stage_module, None, manager))
        assert outcomes[0] == ("RuntimeError", "Checkpoint load failed on ranks [1]"), outcomes
        assert outcomes[1] is not None and outcomes[1][0] == "RuntimeError", outcomes
        assert HEAD_REFUSALS[case] in outcomes[1][1]
        _assert_holds(_full(stage_module), before)


def _check_both_layouts_save_the_same_weights(rank: int, world: int, port: int, root: str):
    with gloo_group(rank, world, port):
        _train_and_save(rank, world, _mesh((world,), ("dp_shard",)), f"{root}/flat", lr=0.0)
        staged = _mesh((2, world // 2), ("pp", "dp_shard"))
        _train_and_save(rank, world, staged, f"{root}/staged", lr=0.0)


def _check_an_import_warm_starts_stages(rank: int, world: int, port: int, root: str):
    with gloo_group(rank, world, port):
        staged = _mesh((world,), ("pp",))
        resumed, loaded = _restore(rank, world, staged, f"{root}/run", load_path=f"{root}/import")
        assert resumed == (0, 0)
        _assert_holds(loaded, _source())


def _check_the_refusals(rank: int, world: int, port: int, root: str):
    """A pp=2 checkpoint, refused by a run without pipeline parallelism and by a pp=4 run,
    recorded or not, and loaded by a pp=2 run when its record is gone."""
    with gloo_group(rank, world, port):
        two = _mesh((2, world // 2), ("pp", "dp_shard"))
        saved, _ = _train_and_save(rank, world, two, f"{root}/two")
        step_dir = Path(root) / "two" / f"step_{STEP}"
        flat = _mesh((world,), ("dp_shard",))
        four = _mesh((world,), ("pp",))
        no_pp = rf"at pp=2.*no pipeline parallelism.*{ROUTE}"
        with pytest.raises(ValueError, match=no_pp):
            _restore(rank, world, flat, f"{root}/flat-run", load_path=str(step_dir))
        with pytest.raises(ValueError, match=no_pp):
            _restore(rank, world, flat, f"{root}/two")
        with pytest.raises(ValueError, match=rf"at pp=2.*this run has pp=4.*{ROUTE}"):
            _restore(rank, world, four, f"{root}/two")
        dist.barrier()
        if rank == 0:
            meta = json.loads((step_dir / "metadata.json").read_text())
            del meta["pp"]
            (step_dir / "metadata.json").write_text(json.dumps(meta))
        dist.barrier()
        with pytest.raises(ValueError, match=rf"2 stage directories.*this run has pp=4.*{ROUTE}"):
            _restore(rank, world, four, f"{root}/two")
        resumed, loaded = _restore(rank, world, two, f"{root}/two")
        assert resumed == (STEP, TOKENS)
        _assert_holds(loaded, saved)


def _unreadable(ckpt_dir: Path) -> Any:
    raise OSError(f"rank 1 cannot read {ckpt_dir}")


def _check_rank_zero_decides(rank: int, world: int, port: int, root: str):
    """Rank 1 cannot read the checkpoint's layout; every rank loads it as rank 0 read it."""
    with gloo_group(rank, world, port):
        two = _mesh((world,), ("pp",))
        saved, _ = _train_and_save(rank, world, two, f"{root}/two")
        if rank == 1:
            manager_module.saved_layout = _unreadable
        resumed, loaded = _restore(rank, world, two, f"{root}/two")
        assert resumed == (STEP, TOKENS)
        _assert_holds(loaded, saved)


def _save_deeper(rank: int, world: int, mesh: DeviceMesh, ckpt_dir: str) -> dict[str, torch.Tensor]:
    """Save a model two layers deeper than ``MODEL`` on ``mesh``, after a step; return what
    this rank's model saved."""
    config, runtime, pipeline = _job(rank, world, mesh, ckpt_dir)
    deeper = replace(MODEL, n_layers=MODEL.n_layers + 2)
    torch.manual_seed(0)
    if pipeline is not None:
        model = build_stage_module(deeper, pipeline.rank, pipeline.size)
    else:
        model = Transformer(deeper)
    apply_fsdp2(model, mesh, mp_policy=FP32)
    manager = build_checkpoint_manager(config, runtime, model, _stepped(model), pipeline)
    manager.save(STEP, tokens_seen=TOKENS)
    manager.wait()
    return _full(model)


def _refusals(world: int, call) -> list[str | None]:
    """Each rank's ``ValueError`` message from ``call``, None where it raised none."""
    message = None
    try:
        call()
    except ValueError as error:
        message = str(error)
    messages: list[str | None] = [None] * world
    dist.all_gather_object(messages, message)
    return messages


def _outcomes(world: int, call) -> list[tuple[str, str] | None]:
    """Each rank's error from ``call`` as its type name and message, None where it raised none."""
    outcome = None
    try:
        call()
    except (Exception, dcp.CheckpointException) as error:
        outcome = (type(error).__name__, str(error))
    outcomes: list[tuple[str, str] | None] = [None] * world
    dist.all_gather_object(outcomes, outcome)
    return outcomes


def _check_a_deeper_checkpoint_is_refused_by_every_stage(
    rank: int, world: int, port: int, root: str
):
    """A pp=2 run of ``MODEL`` refuses a model two layers deeper, on every rank alike: saved
    without pipeline parallelism, its last two layers belong to no stage, and the refusal
    offers the override; saved at pp=2, each stage directory holds layers its stage does not
    have, and stage 1's lacks the layer the shallower split gives stage 1, so that refusal
    names it instead of the override."""
    with gloo_group(rank, world, port):
        staged = _mesh((2, world // 2), ("pp", "dp_shard"))
        _save_deeper(rank, world, _mesh((world,), ("dp_shard",)), f"{root}/flat")
        _save_deeper(rank, world, staged, f"{root}/staged")
        warm = {"load_path": f"{root}/flat/step_{STEP}", "exclude_from_loading": ["optimizer"]}
        messages = _refusals(world, lambda: _restore(rank, world, staged, f"{root}/warm", **warm))
        assert messages[0] is not None and messages == [messages[0]] * world
        assert f"flat/step_{STEP} holds" in messages[0]
        assert "such as ['model.layers.4." in messages[0]
        assert OVERRIDE in messages[0]
        messages = _refusals(world, lambda: _restore(rank, world, staged, f"{root}/staged"))
        assert messages[0] is not None and messages == [messages[0]] * world
        assert f"step_{STEP}/pp0 holds" in messages[0]
        assert f"step_{STEP}/pp1 holds" in messages[0]
        assert "model tensors this run loads, such as ['model.layers.2." in messages[0]
        assert "ignore_extra_model_tensors" not in messages[0]


def _check_the_override_leaves_no_stage_waiting(rank: int, world: int, port: int, root: str):
    """With ``checkpoint.ignore_extra_model_tensors`` set, a pp=2 run of ``MODEL`` resumes its
    checkpoint two layers deeper, whose stage 1 directory lacks the layer the shallower split
    gives stage 1. Stage 1 used to fail inside DCP while stage 0 loaded its layers and waited
    for it until the group timeout. Every rank now refuses alike before any tensor is read,
    and none waits: the run's groups give up after ``GROUP_TIMEOUT_S``, so a rank left waiting
    would raise that timeout instead. The override still warm starts every stage from the
    deeper model saved without pipeline parallelism, which holds every stage's layers."""
    with gloo_group(rank, world, port):
        staged = _mesh((2, world // 2), ("pp", "dp_shard"))
        flat = _save_deeper(rank, world, _mesh((world,), ("dp_shard",)), f"{root}/flat")
        _save_deeper(rank, world, staged, f"{root}/staged")
        config, runtime, pipeline = _job(
            rank, world, staged, f"{root}/staged", ignore_extra_model_tensors=True
        )
        config.distributed.nccl_timeout_sec = GROUP_TIMEOUT_S
        model = _model(staged)
        before = _full(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        manager = build_checkpoint_manager(config, runtime, model, optimizer, pipeline)
        outcomes = _outcomes(world, lambda: restore_checkpoint(config, model, None, manager))
        assert outcomes[0] is not None and outcomes == [outcomes[0]] * world, outcomes
        kind, message = outcomes[0]
        assert kind == "ValueError", outcomes
        assert f"step_{STEP}/pp1 lacks" in message
        assert "such as ['model.layers.2." in message
        assert "ignore_extra_model_tensors" not in message
        _assert_holds(_full(model), before)
        warm = {
            "load_path": f"{root}/flat/step_{STEP}",
            "exclude_from_loading": ["optimizer"],
            "ignore_extra_model_tensors": True,
        }
        resumed, loaded = _restore(rank, world, staged, f"{root}/warm", **warm)
        assert resumed == (STEP, TOKENS)
        _assert_holds(loaded, flat)


class TestAcrossRanks:
    def test_a_flat_checkpoint_warm_starts_every_stage(self, tmp_path):
        """dp_shard=4 save; a pp=2 x dp_shard=2 run loads each stage's layers from it, and its
        auto-resume from it onto the changed data-parallel layout restores each stage's
        optimizer state too."""
        spawn(_check_a_flat_checkpoint_warm_starts_stages, 4, str(tmp_path))

    @pytest.mark.parametrize(
        ("setup", "stages", "overrides"),
        [("adamw", 2, {}), ("muon", 3, {"muon_orthogonalize": "exact"})],
        ids=["adamw-pp2", "muon-pp3"],
    )
    def test_the_stages_continue_a_run_saved_without_pp(self, tmp_path, setup, stages, overrides):
        """Saved under FSDP2 over as many ranks as the pipeline has stages. Muon orthogonalizes
        the whole matrices, so the sharded run and the stages, which shard nothing, step alike."""
        spawn(_check_stages_continue_a_flat_run, stages, str(tmp_path), setup, overrides)

    @pytest.mark.parametrize("case", list(HEAD_REFUSALS))
    def test_a_stage_that_refuses_the_optimizer_state_stops_every_rank(self, tmp_path, case):
        spawn(_check_a_stage_refuses_on_every_rank, 2, str(tmp_path), case)

    def test_a_stage_checkpoint_exports_as_the_one_saved_without_pp(self, tmp_path):
        """The same weights saved at pp=2 x dp_shard=2 and at dp_shard=4 export the same files."""
        spawn(_check_both_layouts_save_the_same_weights, 4, str(tmp_path))
        for name in ("flat", "staged"):
            dcp_to_hf(
                str(tmp_path / name / f"step_{STEP}"),
                str(tmp_path / f"hf-{name}"),
                MODEL,
                dtype=torch.float32,
            )
        for name in ("model.safetensors", "config.json"):
            exported = (tmp_path / "hf-staged" / name).read_bytes()
            assert exported == (tmp_path / "hf-flat" / name).read_bytes(), name
        staged = tmp_path / "staged" / f"step_{STEP}"
        assert json.loads((staged / "metadata.json").read_text())["pp"] == 2

    def test_an_hf_to_dcp_import_warm_starts_every_stage(self, tmp_path):
        """dcp-to-hf, then hf-to-dcp, then checkpoint.load_path into a pp=2 run."""
        dcp.save({"model": _source()}, checkpoint_id=str(tmp_path / "dcp"))
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), MODEL, dtype=torch.float32)
        hf_to_dcp(str(tmp_path / "hf"), str(tmp_path / "import"), MODEL)
        spawn(_check_an_import_warm_starts_stages, 2, str(tmp_path))

    def test_every_rank_refuses_a_layout_it_cannot_load(self, tmp_path):
        spawn(_check_the_refusals, 4, str(tmp_path))

    def test_every_rank_loads_the_layout_rank_0_read(self, tmp_path):
        spawn(_check_rank_zero_decides, 2, str(tmp_path))

    def test_every_stage_refuses_a_deeper_checkpoint_alike(self, tmp_path):
        spawn(_check_a_deeper_checkpoint_is_refused_by_every_stage, 4, str(tmp_path))

    def test_the_override_leaves_no_stage_waiting_on_a_layer_its_directory_lacks(self, tmp_path):
        spawn(_check_the_override_leaves_no_stage_waiting, 4, str(tmp_path))
