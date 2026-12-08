"""What a load checks before it reads any tensor: the model against the checkpoint, and the
VLM freeze against the checkpoint the load settles on.

A checkpoint's DCP index lists every model tensor it holds with its global size. A load refuses,
on every rank and before any tensor is read, a checkpoint that holds model tensors the run's
model does not have, unless ``checkpoint.ignore_extra_model_tensors`` lets it leave the extra
ones unread, or one of another size, or that lacks one the model loads, which the flag does not
cover, so that refusal does not offer it. A VLM resume compares the freeze the checkpoint
records with the run's freeze at the step it records, both from rank 0's one read of its
``metadata.json``. The cases run in one process, and across gloo ranks on CPU under FSDP2.
"""

from __future__ import annotations

import logging
import pathlib
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy

import kempnerforge.checkpoint.manager as manager_module
import kempnerforge.training.entry as entry
from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.config.adapter import AdapterConfig
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig, MoEConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.config.vision import VisionEncoderConfig
from kempnerforge.config.vlm import FreezeSpec, FreezeStage, VLMConfig
from kempnerforge.distributed.parallel import apply_fsdp2
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.freeze import freeze_meta_at_step
from tests.gloo_ranks import gloo_group, spawn

MODEL = ModelConfig(dim=32, n_layers=4, n_heads=4, vocab_size=64, max_seq_len=16)
MOE = replace(MODEL, moe=MoEConfig(num_experts=4, top_k=2))
FP32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
STEP = 3
TOKENS = 96
GROUP_TIMEOUT_S = 30
COMPARISON_FAILURE = "cannot compare the saved sizes"
TIMED_OUT = "Timed out waiting 5000ms for recv operation to complete"
EXTRA = r"holds \d+ model tensors this run's model does not have, such as \['model\.layers\.2\."
OVERRIDE = r"checkpoint\.ignore_extra_model_tensors = true"


def _stepped(model: torch.nn.Module) -> torch.optim.Optimizer:
    """AdamW after one step, so the checkpoint holds optimizer state."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad()
    return optimizer


def _save(ckpt_dir: Path, config: ModelConfig = MODEL) -> dict[str, torch.Tensor]:
    """Save a stepped model of ``config``; return the weights it saved."""
    torch.manual_seed(0)
    model = Transformer(config)
    CheckpointManager(CheckpointConfig(dir=str(ckpt_dir)), model, _stepped(model)).save(
        STEP, tokens_seen=TOKENS
    )
    return _snapshot(model)


def _run(ckpt_dir: Path, config: ModelConfig = MODEL, **checkpoint):
    """A fresh model of ``config`` with its optimizer and a manager over ``ckpt_dir``."""
    torch.manual_seed(1)
    model = Transformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    manager = CheckpointManager(CheckpointConfig(dir=str(ckpt_dir), **checkpoint), model, optimizer)
    return model, optimizer, manager


def _snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _holds(model: torch.nn.Module, weights: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(value, weights[key]) for key, value in model.state_dict().items())


def _manager_warnings(call):
    """Run ``call``; return its result and the warnings the checkpoint manager logged."""
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    target = logging.getLogger("kempnerforge.checkpoint.manager")
    capture = _Capture(level=logging.WARNING)
    target.addHandler(capture)
    try:
        result = call()
    finally:
        target.removeHandler(capture)
    return result, [record.getMessage() for record in records]


class TestModelAgainstTheCheckpoint:
    def test_a_model_with_fewer_layers_is_refused_before_any_tensor_is_read(self, tmp_path):
        """A 2-layer model resumed from a 4-layer checkpoint used to load its layers and
        report the saved step, leaving the other two layers unread without a word."""
        _save(tmp_path)
        model, _, manager = _run(tmp_path, replace(MODEL, n_layers=2))
        before = _snapshot(model)
        with pytest.raises(ValueError, match=rf"step_{STEP} {EXTRA}.*{OVERRIDE}"):
            manager.load()
        assert _holds(model, before)

    def test_a_size_change_is_refused_before_any_tensor_is_read(self, tmp_path):
        """A larger vocabulary used to fail inside DCP's read, after auto-resume had found it."""
        _save(tmp_path)
        model, _, manager = _run(tmp_path, replace(MODEL, vocab_size=128))
        before = _snapshot(model)
        with pytest.raises(ValueError) as caught:
            manager.load()
        message = str(caught.value)
        assert "2 model tensors of another size" in message
        resized = "model.token_embedding.embedding.weight (saved [64, 32], this run [128, 32])"
        assert resized in message
        assert "ignore_extra_model_tensors" not in message
        assert _holds(model, before)

    def test_a_weights_only_warm_start_is_checked_too(self, tmp_path):
        _save(tmp_path)
        _, _, manager = _run(tmp_path, replace(MODEL, n_layers=2))
        with pytest.raises(ValueError, match=EXTRA):
            manager.load(exclude_keys=["optimizer", "train_state"])

    def test_the_override_loads_the_tensors_the_model_has(self, tmp_path):
        saved = _save(tmp_path)
        model, optimizer, manager = _run(
            tmp_path, replace(MODEL, n_layers=2), ignore_extra_model_tensors=True
        )
        (step, tokens, _), warnings = _manager_warnings(manager.load)
        assert (step, tokens) == (STEP, TOKENS)
        assert _holds(model, saved)
        assert optimizer.state
        assert any("model.layers.2." in w and "left unread" in w for w in warnings), warnings

    def test_the_override_does_not_cover_a_size_change(self, tmp_path):
        _save(tmp_path)
        _, _, manager = _run(
            tmp_path, replace(MODEL, vocab_size=128), ignore_extra_model_tensors=True
        )
        with pytest.raises(ValueError, match="model tensors of another size"):
            manager.load()

    @pytest.mark.parametrize("ignore", [False, True], ids=["refused", "override-set"])
    def test_an_moe_warm_start_from_a_dense_checkpoint_names_the_tensors_it_lacks(
        self, tmp_path, ignore
    ):
        """The checkpoint holds dense MLPs the MoE model does not have and lacks the routers
        and experts it loads. The refusal used to offer the override, and with it set the load
        failed inside DCP on the first router. It names what the checkpoint lacks instead, and
        with the override set it is still refused, before any tensor is read."""
        _save(tmp_path / "dense")
        model, _, manager = _run(
            tmp_path / "moe",
            MOE,
            load_path=str(tmp_path / "dense" / f"step_{STEP}"),
            exclude_from_loading=["optimizer"],
            ignore_extra_model_tensors=ignore,
        )
        before = _snapshot(model)
        lacks = r"lacks \d+ model tensors this run loads, such as \['model\.layers\.0\.mlp\."
        with pytest.raises(ValueError, match=lacks) as caught:
            manager.load(exclude_keys=["optimizer"], warm_start=True)
        message = str(caught.value)
        assert "ignore_extra_model_tensors" not in message
        assert ("this run's model does not have" in message) is not ignore
        assert _holds(model, before)

    def test_a_model_with_more_layers_is_refused_naming_the_layers_the_checkpoint_lacks(
        self, tmp_path
    ):
        """It used to pass the check and fail inside DCP's read plan on the first one."""
        _save(tmp_path, replace(MODEL, n_layers=2))
        model, _, manager = _run(tmp_path)
        before = _snapshot(model)
        lacks = (
            rf"step_{STEP} lacks \d+ model tensors this run loads, such as \['model\.layers\.2\."
        )
        with pytest.raises(ValueError, match=lacks) as caught:
            manager.load(exclude_keys=["optimizer"])
        assert "ignore_extra_model_tensors" not in str(caught.value)
        assert _holds(model, before)

    @pytest.mark.parametrize("ignore", [False, True], ids=["default", "override-set"])
    def test_the_model_it_was_saved_from_loads_every_tensor(self, tmp_path, ignore):
        saved = _save(tmp_path)
        model, optimizer, manager = _run(tmp_path, ignore_extra_model_tensors=ignore)
        (step, _, _), warnings = _manager_warnings(manager.load)
        assert step == STEP
        assert _holds(model, saved)
        assert optimizer.state
        assert not [w for w in warnings if "model tensors" in w]

    def test_an_index_rank_0_cannot_read_fails_the_load(self, tmp_path, monkeypatch):
        _save(tmp_path)
        _, _, manager = _run(tmp_path)

        def unreadable(dcp_dir):
            raise OSError(f"cannot read {dcp_dir}")

        monkeypatch.setattr("kempnerforge.checkpoint.manager._dcp_keys", unreadable)
        with pytest.raises(RuntimeError, match="Rank 0 could not read the DCP index"):
            manager.load(exclude_keys=["optimizer"])

    @pytest.mark.parametrize("failing", ["_held_model_entries", "_model_misfit"])
    def test_a_check_that_fails_without_a_process_group_raises_its_own_error(
        self, tmp_path, monkeypatch, failing
    ):
        """Listing the model's entries or comparing them fails, with an error that is false in
        a boolean context, as an exception that is also a container can be. The load raises
        that error itself."""
        _save(tmp_path)
        model, _, manager = _run(tmp_path)
        before = _snapshot(model)
        failure = _FalsyError(f"{failing} failed")

        def fail(*_args):
            raise failure

        monkeypatch.setattr(f"kempnerforge.checkpoint.manager.{failing}", fail)
        with pytest.raises(_FalsyError) as caught:
            manager.load()
        assert caught.value is failure
        assert _holds(model, before)


class _FalsyError(TypeError):
    def __bool__(self) -> bool:
        return False


def _failing_comparison(_held, _saved):
    raise TypeError(COMPARISON_FAILURE)


def _as_rank_0_of_two(monkeypatch, manager: CheckpointManager, failing: str) -> RuntimeError:
    """Run ``manager`` as rank 0 of two, whose ``failing`` collective of the model check raises
    the returned error, as on a rank that waited in it past the group's timeout.

    ``failing`` is ``"gather"``, the gather of every rank's model entries, or ``"broadcast"``,
    rank 0's broadcast of its verdict; before that broadcast the gather hands rank 0 its own
    entries for both ranks. Every other collective finds nothing amiss.
    """
    failure = RuntimeError(TIMED_OUT)

    def gather_object(obj, object_gather_list=None, dst=0, group=None):
        if failing == "gather":
            raise failure
        object_gather_list[:] = [obj, obj]

    def broadcast_object_list(objects, src, group=None):
        if failing == "broadcast" and group is not None:
            raise failure

    monkeypatch.setattr(manager_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(manager_module.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(manager_module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(manager_module.dist, "all_reduce", lambda flags, group=None: None)
    monkeypatch.setattr(manager_module.dist, "gather_object", gather_object)
    monkeypatch.setattr(manager_module.dist, "broadcast_object_list", broadcast_object_list)
    manager._sync_group = "GLOO_GROUP"
    return failure


class TestACollectiveOfTheModelCheckThatFails:
    """A collective of the model check raises: a rank with an error of its own, rank 0's
    refusal of the checkpoint among them, still raises it, with the collective's failure in a
    note, and a rank without one raises that failure, with a note naming the load."""

    NOTE = f"Checkpoint load could not be agreed across ranks: RuntimeError: {TIMED_OUT}"

    def test_a_rank_that_cannot_list_its_entries_keeps_its_error_when_the_gather_fails(
        self, tmp_path, monkeypatch
    ):
        _save(tmp_path)
        _, _, manager = _run(tmp_path)
        _as_rank_0_of_two(monkeypatch, manager, "gather")
        listing = ValueError("duplicated flatten key model.a.b")

        def fail(*_args):
            raise listing

        monkeypatch.setattr(manager_module, "_held_model_entries", fail)
        with pytest.raises(ValueError) as caught:
            manager.load()
        assert caught.value is listing
        assert listing.__notes__ == [self.NOTE]

    def test_a_comparison_that_fails_keeps_its_error_when_the_broadcast_fails(
        self, tmp_path, monkeypatch
    ):
        _save(tmp_path)
        _, _, manager = _run(tmp_path)
        _as_rank_0_of_two(monkeypatch, manager, "broadcast")
        monkeypatch.setattr(manager_module, "_model_misfit", _failing_comparison)
        with pytest.raises(TypeError, match=COMPARISON_FAILURE) as caught:
            manager.load()
        assert caught.value.__notes__ == [self.NOTE]

    def test_rank_0_keeps_its_refusal_when_the_broadcast_fails(self, tmp_path, monkeypatch):
        _save(tmp_path)
        model, _, manager = _run(tmp_path, replace(MODEL, n_layers=2))
        before = _snapshot(model)
        _as_rank_0_of_two(monkeypatch, manager, "broadcast")
        with pytest.raises(ValueError, match=rf"step_{STEP} {EXTRA}") as caught:
            manager.load()
        assert caught.value.__notes__ == [self.NOTE]
        assert _holds(model, before)

    def test_a_check_that_found_nothing_names_the_load_when_the_broadcast_fails(
        self, tmp_path, monkeypatch
    ):
        _save(tmp_path)
        _, _, manager = _run(tmp_path)
        failure = _as_rank_0_of_two(monkeypatch, manager, "broadcast")
        with pytest.raises(RuntimeError) as caught:
            manager.load()
        assert caught.value is failure
        assert failure.__notes__ == [
            "Checkpoint load succeeded on this rank but could not be agreed across ranks"
        ]


class _ExtraState(torch.nn.Module):
    """A module whose extra state is a dict of tensors of the given sizes, which DCP stores as
    one entry per tensor."""

    def __init__(self, sizes: dict[str, int]) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 2)
        self.sizes = sizes
        self.loaded: dict | None = None

    def get_extra_state(self) -> dict[str, torch.Tensor]:
        return {name: torch.full((size,), 1.0) for name, size in self.sizes.items()}

    def set_extra_state(self, state: dict) -> None:
        self.loaded = state


class TestNestedEntries:
    """An entry that nests, as a module's extra state can, is compared by its leaves."""

    @staticmethod
    def _save(tmp_path, sizes):
        torch.manual_seed(0)
        model = _ExtraState(sizes)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, _stepped(model)).save(STEP)

    @staticmethod
    def _load(tmp_path, sizes):
        model = _ExtraState(sizes)
        manager = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path)), model, torch.optim.AdamW(model.parameters())
        )
        return model, manager.load

    def test_a_leaf_the_model_does_not_have_is_refused(self, tmp_path):
        self._save(tmp_path, {"kept": 2, "removed": 3})
        model, load = self._load(tmp_path, {"kept": 2})
        with pytest.raises(ValueError, match=r"such as \['model\._extra_state\.removed'\]"):
            load()
        assert model.loaded is None

    def test_a_leaf_of_another_size_is_refused(self, tmp_path):
        self._save(tmp_path, {"kept": 2})
        _, load = self._load(tmp_path, {"kept": 5})
        resized = r"model\._extra_state\.kept \(saved \[2\], this run \[5\]\)"
        with pytest.raises(ValueError, match=resized):
            load()

    def test_the_same_leaves_load(self, tmp_path):
        self._save(tmp_path, {"kept": 2})
        model, load = self._load(tmp_path, {"kept": 2})
        assert load()[0] == STEP
        assert model.loaded is not None and set(model.loaded) == {"kept"}

    def test_an_entry_saved_whole_before_torch_2_4_loads(self, tmp_path, monkeypatch):
        """Before torch 2.4, DCP saved a nested entry that holds no tensor as one value under
        its own key, and its load planner still reads one saved that way."""
        from torch.distributed.checkpoint import _version

        torch.manual_seed(0)
        model = _Counter(7)
        monkeypatch.setattr(_version, "_derived_version", "2_3")
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, _stepped(model)).save(STEP)
        monkeypatch.setattr(_version, "_derived_version", None)
        index = dcp.FileSystemReader(str(tmp_path / f"step_{STEP}")).read_metadata()
        assert "model._extra_state" in index.state_dict_metadata
        loaded = _Counter(0)
        manager = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path)), loaded, torch.optim.AdamW(loaded.parameters())
        )
        assert manager.load(exclude_keys=["optimizer"])[0] == STEP
        assert loaded.counter == 7

    def test_a_state_that_does_not_flatten_raises_its_own_error(self, tmp_path):
        self._save(tmp_path, {"kept": 2})
        model = _ExtraState({"kept": 2})
        model.get_extra_state = lambda: {"a.b": torch.ones(1), "a": {"b": torch.ones(1)}}
        manager = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path)), model, torch.optim.AdamW(model.parameters())
        )
        with pytest.raises(ValueError, match="duplicated flatten key"):
            manager.load()


class _Counter(torch.nn.Module):
    """A module whose extra state is a dict that holds no tensor."""

    def __init__(self, counter: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 2)
        self.counter = counter

    def get_extra_state(self) -> dict[str, int]:
        return {"counter": self.counter}

    def set_extra_state(self, state: dict) -> None:
        self.counter = state["counter"]


class _GivenExtraState(torch.nn.Module):
    """A module whose extra state is the dict it is built with."""

    def __init__(self, extra: dict) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 2)
        self.extra = extra
        self.loaded: dict | None = None

    def get_extra_state(self) -> dict:
        return self.extra

    def set_extra_state(self, state: dict) -> None:
        self.loaded = state


DOTTED = r"such as \['model\._extra_state\.group\.kept'\]"


class TestTheLayoutThePlannerReads:
    """DCP's load planner reads a whole state in one key layout: the one torch flattens nested
    entries to since 2.4, or, when the index holds a key that only the layout of torch 2.3 and
    earlier gives the state, that layout, which keeps a nested entry holding no tensor whole. A
    saved tensor whose key only the other layout gives is never read, so the load refuses it
    like any other model tensor no rank loads."""

    @staticmethod
    def _save(tmp_path, monkeypatch, group, layout):
        """Save a module whose extra state holds a tensor under ``"group.kept"`` beside
        ``group``, keyed as torch ``layout`` keys it, None for this torch."""
        from torch.distributed.checkpoint import _version

        torch.manual_seed(0)
        extra = {"anchor": torch.ones(2), "group": group, "group.kept": torch.full((3,), 5.0)}
        model = _GivenExtraState(extra)
        monkeypatch.setattr(_version, "_derived_version", layout)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, _stepped(model)).save(
            STEP, tokens_seen=TOKENS
        )
        monkeypatch.setattr(_version, "_derived_version", None)

    @staticmethod
    def _run(tmp_path, extra, **checkpoint):
        model = _GivenExtraState(extra)
        manager = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path), **checkpoint),
            model,
            torch.optim.AdamW(model.parameters()),
        )
        return model, manager

    @pytest.mark.parametrize(
        ("group", "layout", "exclude"),
        [
            (5, None, ["optimizer"]),
            (5, None, ["optimizer", "train_state"]),
            (5, None, None),
            ({"counter": 7}, "2_3", ["optimizer"]),
            ({"counter": 7}, "2_3", ["optimizer", "train_state"]),
            ({"counter": 7}, "2_3", None),
        ],
        ids=[
            "now-warm-start",
            "now-weights-only",
            "now-resume",
            "pre-2.4-warm-start",
            "pre-2.4-weights-only",
            "pre-2.4-resume",
        ],
    )
    def test_a_tensor_the_planner_leaves_unread_is_refused(
        self, tmp_path, monkeypatch, group, layout, exclude
    ):
        """The run's ``{"group": {"kept": 0}}`` gives ``group.kept`` a key only the layout of
        this torch has and ``group`` one only the older layout has, and the index holds
        ``group``, so the planner reads the older layout, where nothing reads the saved
        ``group.kept`` tensor. Each load used to return the saved step with that tensor unread
        and the module's ``group`` replaced by the saved one, except a resume of a checkpoint
        written now, which failed inside DCP on the param groups that layout keeps whole."""
        self._save(tmp_path, monkeypatch, group, layout)
        model, manager = self._run(tmp_path, {"anchor": torch.zeros(2), "group": {"kept": 0}})
        before = model.proj.weight.detach().clone()
        with pytest.raises(ValueError, match=rf"step_{STEP} holds 1 model tensors.*{DOTTED}"):
            manager.load(exclude_keys=exclude)
        assert model.loaded is None
        assert torch.equal(model.proj.weight, before)

    def test_the_refusal_offers_the_override_which_leaves_it_unread(self, tmp_path, monkeypatch):
        self._save(tmp_path, monkeypatch, 5, None)
        _, refused = self._run(tmp_path, {"anchor": torch.zeros(2), "group": {"kept": 0}})
        with pytest.raises(ValueError, match=OVERRIDE):
            refused.load(exclude_keys=["optimizer"])
        model, manager = self._run(
            tmp_path,
            {"anchor": torch.zeros(2), "group": {"kept": 0}},
            ignore_extra_model_tensors=True,
        )
        (step, _, _), warnings = _manager_warnings(lambda: manager.load(exclude_keys=["optimizer"]))
        assert step == STEP
        assert any("model._extra_state.group.kept" in w and "left unread" in w for w in warnings)
        assert model.loaded is not None and model.loaded["group"] == 5

    def test_the_module_it_was_saved_from_reads_every_tensor(self, tmp_path, monkeypatch):
        self._save(tmp_path, monkeypatch, 5, None)
        extra = {"anchor": torch.zeros(2), "group": 0, "group.kept": torch.zeros(3)}
        model, manager = self._run(tmp_path, extra)
        (step, _, _), warnings = _manager_warnings(manager.load)
        assert step == STEP
        assert not warnings
        assert model.loaded is not None and model.loaded["group"] == 5
        assert torch.equal(model.loaded["group.kept"], torch.full((3,), 5.0))


class _OddStateAdamW(torch.optim.AdamW):
    """AdamW that also keeps, for each parameter marked ``odd``, state under a dotted key
    beside a nested one, two entries that DCP flattens to the same key."""

    def step(self, closure=None):
        loss = super().step(closure)
        for group in self.param_groups:
            for param in group["params"]:
                if getattr(param, "odd", False) and param in self.state:
                    self.state[param]["a.b"] = torch.zeros(())
                    self.state[param]["a"] = {"b": torch.zeros(())}
        return loss


class TestTheStateThePlannerIsLeft:
    """The load's planner leaves out of the read the optimizer state of the parameters the
    save recorded as never stepped and of those the saved optimizer did not hold, and the
    model check keys only the state the planner is left with."""

    @staticmethod
    def _state() -> dict:
        names = ["stepped", "never", "left"]
        return {
            "model": {"w": torch.zeros(2)},
            "optimizer": {
                "state": {name: {"exp_avg": torch.zeros(2)} for name in names},
                "param_groups": [{"lr": 0.1, "params": names}],
            },
        }

    def test_read_state_gives_the_state_set_up_planner_leaves(self):
        from torch.distributed.checkpoint.metadata import Metadata

        saved_keys = [
            "model.w",
            "optimizer.state.stepped.exp_avg",
            "optimizer_never_stepped.never",
            "optimizer.param_groups.0.lr",
            "optimizer.param_groups.0.params",
        ]
        planner = manager_module._NeverSteppedStatePlanner(["left"])
        given = self._state()
        view = planner.read_state(given, saved_keys)
        assert set(view["optimizer"]["state"]) == {"stepped"}
        assert set(given["optimizer"]["state"]) == {"stepped", "never", "left"}
        planned = self._state()
        planner.set_up_planner(planned, Metadata(dict.fromkeys(saved_keys)))
        assert planned["optimizer"]["state"].keys() == view["optimizer"]["state"].keys()
        assert planner.never_stepped == {"never"}
        model_only = {"model": {"w": torch.zeros(2)}}
        assert planner.read_state(model_only, saved_keys) is model_only

    def test_state_the_planner_drops_unread_is_not_flattened(self, tmp_path):
        """The run's template gives a parameter the save recorded as never stepped state that
        flattens to one key twice. The planner drops that state unread, so the load goes on."""
        torch.manual_seed(0)
        model = torch.nn.ModuleDict(
            {"used": torch.nn.Linear(2, 2), "unused": torch.nn.Linear(2, 2)}
        )
        optimizer = _OddStateAdamW(model.parameters(), lr=0.1)
        for param in model["used"].parameters():
            param.grad = torch.ones_like(param)
        optimizer.step()
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, optimizer).save(STEP)
        loaded = torch.nn.ModuleDict(
            {"used": torch.nn.Linear(2, 2), "unused": torch.nn.Linear(2, 2)}
        )
        loaded["unused"].weight.odd = True
        loaded_optimizer = _OddStateAdamW(loaded.parameters(), lr=0.1)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), loaded, loaded_optimizer)
        assert manager.load()[0] == STEP
        assert torch.equal(loaded["used"].weight, model["used"].weight)
        assert not loaded_optimizer.state.get(loaded["unused"].weight)


def _optimizer_like(value: float) -> dict:
    """An optimizer entry shaped as ``get_optimizer_state_dict`` gives one."""
    return {
        "state": {"w": {"exp_avg": torch.full((2,), value)}},
        "param_groups": [{"lr": 0.1, "params": ["w"]}],
    }


LAYOUT_CASES = {
    "nested-entry-saved-now": (
        lambda: {"model": {"w": torch.ones(2), "extra": {"n": 1}}},
        None,
        lambda: {"model": {"w": torch.zeros(2), "extra": {"n": 0}}},
        "model.extra",
        False,
    ),
    "nested-entry-saved-before-2.4": (
        lambda: {"model": {"w": torch.ones(2), "extra": {"n": 1}}},
        "2_3",
        lambda: {"model": {"w": torch.zeros(2), "extra": {"n": 0}}},
        "model.extra",
        True,
    ),
    "dotted-key-beside-a-value": (
        lambda: {"model": {"w": torch.ones(2), "group": 5, "group.kept": torch.ones(3)}},
        None,
        lambda: {"model": {"w": torch.zeros(2), "group": {"kept": 0}}},
        "model.group",
        True,
    ),
    "param-groups-saved-before-2.4": (
        lambda: {"model": {"w": torch.ones(2)}, "optimizer": _optimizer_like(1.0)},
        "2_3",
        lambda: {"model": {"w": torch.zeros(2)}, "optimizer": _optimizer_like(0.0)},
        "optimizer.param_groups",
        True,
    ),
    "model-only-load-of-an-index-with-an-optimizer": (
        lambda: {"model": {"w": torch.ones(2), "extra": {"n": 1}}, "optimizer": _optimizer_like(1)},
        None,
        lambda: {"model": {"w": torch.zeros(2), "extra": {"n": 0}}},
        "model.extra",
        False,
    ),
}


class TestTheLayoutRuleAgainstTheInstalledTorch:
    """``_flat_as_planned`` restates a rule of torch's ``DefaultLoadPlanner``; these cases pin
    it to the planner of the torch installed."""

    @pytest.mark.parametrize(
        ("saved", "layout", "run", "whole_key", "earlier"),
        list(LAYOUT_CASES.values()),
        ids=list(LAYOUT_CASES),
    )
    def test_it_keys_the_state_as_the_planner_reads_it(
        self, tmp_path, monkeypatch, saved, layout, run, whole_key, earlier
    ):
        from torch.distributed.checkpoint import DefaultLoadPlanner, _version

        monkeypatch.setattr(_version, "_derived_version", layout)
        dcp.save(saved(), checkpoint_id=str(tmp_path))
        monkeypatch.setattr(_version, "_derived_version", None)
        index = dcp.FileSystemReader(str(tmp_path)).read_metadata()
        planner = DefaultLoadPlanner(allow_partial_load=True)
        planner.set_up_planner(run(), index)
        read = {item.dest_index.fqn for item in planner.create_local_plan().items}
        planned = manager_module._flat_as_planned(run(), lambda: index.state_dict_metadata)
        assert read == planned.keys() & index.state_dict_metadata.keys()
        assert (whole_key in planned) is earlier

    def test_the_index_is_read_only_when_the_two_layouts_differ(self):
        def unread() -> list[str]:
            raise AssertionError("the index was read")

        state = {"model": {"w": torch.ones(2), "b": torch.ones(1)}}
        assert manager_module._flat_as_planned(state, unread).keys() == {"model.w", "model.b"}


class TestFreezeWarningsOnRankZero:
    @pytest.mark.parametrize("ignore", [False, True], ids=["unread", "ignored-mismatch"])
    def test_only_rank_0_warns(self, tmp_path, ignore):
        """Every rank decides from the same record; only rank 0 says so."""
        torch.manual_seed(0)
        model = torch.nn.Linear(2, 2)
        config = CheckpointConfig(dir=str(tmp_path), ignore_freeze_mismatch=ignore)
        manager = CheckpointManager(config, model, torch.optim.AdamW(model.parameters()))
        saved = [{"module": "vision_encoder", "frozen": True}]
        expected = [{"module": "vision_encoder", "frozen": False}]
        record = ({"step": 3, "vlm_freeze": saved}, None) if ignore else (None, "no record")
        for rank, warned in ((0, True), (1, False)):
            manager._rank = rank
            _, warnings = _manager_warnings(
                lambda: manager._check_vlm_freeze(record, tmp_path, expected)
            )
            assert bool(warnings) is warned, (rank, warnings)


def _fsdp(config: ModelConfig, mesh) -> torch.nn.Module:
    torch.manual_seed(0)
    model = Transformer(config)
    apply_fsdp2(model, mesh, mp_policy=FP32)
    return model


def _local(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: (value.to_local() if hasattr(value, "to_local") else value).detach().clone()
        for key, value in model.state_dict().items()
    }


def _check_every_rank_refuses_alike(rank: int, world: int, port: int, root: str):
    """Under FSDP2 each rank holds a shard; every rank refuses with rank 0's verdict."""
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        model = _fsdp(MODEL, mesh)
        CheckpointManager(CheckpointConfig(dir=root), model, _stepped(model)).save(
            STEP, tokens_seen=TOKENS
        )
        shallow = _fsdp(replace(MODEL, n_layers=2), mesh)
        optimizer = torch.optim.AdamW(shallow.parameters(), lr=0.1)
        manager = CheckpointManager(CheckpointConfig(dir=root), shallow, optimizer)
        before = _local(shallow)
        message = None
        try:
            manager.load()
        except ValueError as error:
            message = str(error)
        messages: list = [None] * world
        dist.all_gather_object(messages, message)
        assert messages[0] is not None, "a 2-layer model loaded a 4-layer checkpoint"
        assert messages == [messages[0]] * world
        assert "model.layers.2." in messages[0]
        assert all(torch.equal(value, before[key]) for key, value in _local(shallow).items())


def _check_a_rank_that_cannot_list_its_model_fails_every_rank(
    rank: int, world: int, port: int, root: str
):
    """Rank 1's state does not flatten. It raises its own error and rank 0 one naming it, and
    neither waits for the other in the model check's collectives."""
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        model = _fsdp(MODEL, mesh)
        CheckpointManager(CheckpointConfig(dir=root), model, _stepped(model)).save(
            STEP, tokens_seen=TOKENS
        )
        if rank == 1:

            def duplicated(_state):
                raise ValueError("duplicated flatten key model.a.b")

            manager_module.flatten_state_dict = duplicated
        reloaded = _fsdp(MODEL, mesh)
        optimizer = torch.optim.AdamW(reloaded.parameters(), lr=0.1)
        manager = CheckpointManager(CheckpointConfig(dir=root), reloaded, optimizer)
        outcome = None
        try:
            manager.load()
        except (ValueError, RuntimeError) as error:
            outcome = (type(error).__name__, str(error))
        outcomes: list = [None] * world
        dist.all_gather_object(outcomes, outcome)
        assert outcomes[1] == ("ValueError", "duplicated flatten key model.a.b")
        assert outcomes[0] is not None and outcomes[0][0] == "RuntimeError", outcomes
        expected = "failed on ranks [1]: rank 1: ValueError: duplicated flatten key model.a.b"
        assert expected in outcomes[0][1]


def _check_a_comparison_that_fails_on_rank_0_fails_every_rank(
    rank: int, world: int, port: int, root: str
):
    """Rank 0's comparison raises. Rank 0 raises that error and rank 1 one naming it, and
    neither waits for the other: the loading manager's group gives up after
    ``GROUP_TIMEOUT_S``, so a rank left waiting for the verdict raises that timeout instead."""
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        model = _fsdp(MODEL, mesh)
        CheckpointManager(CheckpointConfig(dir=root), model, _stepped(model)).save(
            STEP, tokens_seen=TOKENS
        )
        if rank == 0:
            manager_module._model_misfit = _failing_comparison
        reloaded = _fsdp(MODEL, mesh)
        optimizer = torch.optim.AdamW(reloaded.parameters(), lr=0.1)
        manager = CheckpointManager(
            CheckpointConfig(dir=root), reloaded, optimizer, group_timeout_sec=GROUP_TIMEOUT_S
        )
        before = _local(reloaded)
        outcome = None
        try:
            manager.load()
        except Exception as error:
            outcome = (type(error).__name__, str(error))
        outcomes: list = [None] * world
        dist.all_gather_object(outcomes, outcome)
        assert outcomes[0] == ("TypeError", COMPARISON_FAILURE), outcomes
        expected = (
            "Rank 0 could not compare the checkpoint with this run's model: "
            f"TypeError: {COMPARISON_FAILURE}"
        )
        assert outcomes[1] == ("RuntimeError", expected), outcomes
        assert all(torch.equal(value, before[key]) for key, value in _local(reloaded).items())


def _vlm_job(root: str) -> JobConfig:
    """A VLM run that freezes the vision encoder until step 5 and trains it from then on."""
    return JobConfig(
        model=ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=64),
        train=TrainConfig(batch_size=1, seq_len=64, max_steps=10),
        vision_encoder=VisionEncoderConfig(type="random", feature_dim=96, num_tokens=8),
        adapter=AdapterConfig(),
        vlm=VLMConfig(
            max_text_len=32,
            freeze_schedule=[
                FreezeStage(start_step=5, specs=(FreezeSpec("vision_encoder", False),))
            ],
        ),
        checkpoint=CheckpointConfig(dir=root),
    )


def _save_both_sides_of_the_transition(config: JobConfig) -> torch.nn.Module:
    """Steps 3 and 6, each with the freeze ``freeze_meta_at_step`` gives at its step."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 4)
    manager = CheckpointManager(config.checkpoint, model, _stepped(model))
    assert config.vlm is not None
    for step in (3, 6):
        manager.save(step, extra={"vlm_freeze": freeze_meta_at_step(step, config.vlm)})
    manager.wait()
    return model


def _resumed(config: JobConfig) -> tuple[int, int]:
    model = torch.nn.Linear(4, 4)
    manager = CheckpointManager(config.checkpoint, model, torch.optim.AdamW(model.parameters()))
    return entry.restore_checkpoint(config, model, None, manager)


class TestFreezeOfTheSettledCheckpoint:
    def test_the_expectation_follows_a_fallback_across_a_freeze_transition(
        self, tmp_path, monkeypatch
    ):
        """The resume resolved step_6, whose shards then turned out incomplete, so load fell
        back to step_3, on the other side of the transition. The expectation used to stay at
        step 6 and refuse the resume."""
        config = _vlm_job(str(tmp_path))
        _save_both_sides_of_the_transition(config)
        (tmp_path / "step_6" / ".metadata").unlink()
        monkeypatch.setattr(entry, "resolve_resume_path", lambda *_: tmp_path / "step_6")
        assert _resumed(config) == (3, 0)

    def test_a_changed_freeze_is_still_refused(self, tmp_path):
        config = _vlm_job(str(tmp_path))
        _save_both_sides_of_the_transition(config)
        assert config.vlm is not None
        config.vlm.freeze_schedule = []
        with pytest.raises(ValueError, match="VLM freeze mismatch"):
            _resumed(config)


def _check_a_rank_that_misses_the_record_resumes_alike(rank: int, world: int, port: int, root: str):
    """Rank 1 misses ``metadata.json`` once, as a transient NFS miss would. Its probe used to
    expect the freeze of step 0 and refuse alone, while rank 0 went on into a collective."""
    with gloo_group(rank, world, port):
        config = _vlm_job(root)
        _save_both_sides_of_the_transition(config)
        dist.barrier()
        if rank == 1:
            read_text = pathlib.Path.read_text
            missed: list[Path] = []

            def miss_once(path, *args, **kwargs):
                if path.name == "metadata.json" and not missed:
                    missed.append(path)
                    raise FileNotFoundError(path)
                return read_text(path, *args, **kwargs)

            pathlib.Path.read_text = miss_once
        outcomes: list = [None] * world
        dist.all_gather_object(outcomes, _resumed(config))
        assert outcomes == [(6, 0)] * world


class TestAcrossRanks:
    def test_every_rank_refuses_a_checkpoint_of_another_model_alike(self, tmp_path):
        spawn(_check_every_rank_refuses_alike, 2, str(tmp_path))

    def test_a_rank_that_misses_the_record_resumes_as_rank_0_read_it(self, tmp_path):
        spawn(_check_a_rank_that_misses_the_record_resumes_alike, 2, str(tmp_path))

    def test_a_rank_that_cannot_list_its_model_fails_every_rank(self, tmp_path):
        spawn(_check_a_rank_that_cannot_list_its_model_fails_every_rank, 2, str(tmp_path))

    def test_a_comparison_that_fails_on_rank_0_fails_every_rank(self, tmp_path):
        spawn(_check_a_comparison_that_fails_on_rank_0_fails_every_rank, 2, str(tmp_path))
