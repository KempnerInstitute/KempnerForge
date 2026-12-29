"""The data position a resume restores, across data-parallel size and batch size changes.

Ranks are simulated with explicit ``num_replicas`` and ``rank``; the gloo tests run a
real process group through ``CheckpointManager``. The resize tests compare the samples
consumed before and after a resume against the epoch's global order: together they
must be one prefix of it, with no sample skipped and none read twice. The mixture,
legacy, state and warm-start tests check refusals and what a resume restores. The reload
tests load again after a load that kept a position: a load that restores none drops it.
The loop tests resume through ``run_training_loop``, which refuses to start while the
position a restore kept is still waiting for ``apply_dataloader_state``. The
changed-topology tests auto-resume each rank's per-rank state, as the training entry
does, with and without ``checkpoint.ignore_rank_state_mismatch``. The gather tests make
the gather of every rank's check of the position fail, as on a rank that waited in it
past the group's timeout: a rank keeps the error its own check would raise, and logs why
its check refused where a refusal would only restart the data. The RNG tests save on 2 and
4 gloo ranks with rank 1's Python RNG state then set to None: every rank refuses it, on the
ranks that saved it and on another world size with the flag. The restore tests make rank
1's restore of its loader or its RNG streams fail after every check has passed, and every
rank raises. The loader tests resume into a plain ``DataLoader``, which cannot take a
position: on a carried position it is refused without ``checkpoint.allow_data_restart``, and
on 2 gloo ranks a rank whose loader can take the position and one whose loader cannot, or that
has none, refuse it together, also when the loaders go to ``load`` itself, one rank handing it
a loader and the other none. A loader that takes a position without checking it and refuses
it as it takes it restarts the data after a warm start and stops a resume.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist

from kempnerforge.checkpoint.state import PER_RANK_KEY, PER_RANK_VERSION
from kempnerforge.config.schema import DataConfig
from kempnerforge.data.dataloader import DataPositionError, StatefulDataLoader
from kempnerforge.data.sampler import DistributedSampler, MixtureSampler
from kempnerforge.metrics.logger import _RankFilter
from kempnerforge.training.hooks import HookRunner, TrainingHook
from tests.gloo_ranks import (
    gloo_group,
    mark,
    run_to_outcomes,
    spawn,
    wait_for_outcome,
    write_outcome,
)

SEED = 42
_CONFIG = DataConfig(num_workers=0, pin_memory=False)
GATHER_TIMEOUT_S = 5
CHECK_NOT_AGREED = "Checking the saved data position could not be agreed across ranks: "
CHECK_SUCCEEDED_HERE = (
    "Checking the saved data position succeeded on this rank but could not be agreed across ranks"
)


class _Indices(torch.utils.data.Dataset):
    """Sample ``i`` is the integer ``i``."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> int:
        return i


def _loader(
    dataset, replicas: int, rank: int, batch: int, cls: type = StatefulDataLoader
) -> StatefulDataLoader:
    sampler = DistributedSampler(dataset, num_replicas=replicas, rank=rank, seed=SEED)
    return cls(dataset, batch_size=batch, sampler=sampler, config=_CONFIG)


def _order(n: int, epoch: int = 0) -> dict[int, int]:
    """Sample index -> its position in the epoch's global order."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEED + epoch)).tolist()
    return {sample: position for position, sample in enumerate(perm)}


def _run(dataset, replicas: int, batch: int, steps: int, state: dict | None = None):
    """Every rank takes ``steps`` batches, after loading ``state`` if given.

    Returns the samples each rank read and rank 0's state afterward, the copy a
    checkpoint holds.
    """
    loaders = [_loader(dataset, replicas, r, batch) for r in range(replicas)]
    if state is not None:
        for loader in loaders:
            loader.load_state_dict(state)
    iterators = [iter(loader) for loader in loaders]
    read = [[i for _ in range(steps) for i in next(it).tolist()] for it in iterators]
    return read, loaders[0].state_dict()


def _positions(read: list[list[int]], order: dict[int, int]) -> list[int]:
    return sorted(order[i] for rank in read for i in rank)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ((16, 4), (64, 4)),
        ((4, 4), (2, 4)),
        ((2, 4), (4, 4)),
        ((4, 4), (2, 8)),
        ((2, 8), (4, 4)),
        ((4, 4), (3, 5)),
        ((4, 4), (4, 8)),
    ],
    ids=["16to64", "4to2", "2to4", "4to2_batch_x2", "2to4_batch_half", "4to3_uneven", "batch_x2"],
)
def test_resume_continues_the_global_order(before, after):
    """(ranks, batch) before and after the resume; the issue's 16 to 64 example first.

    The two cases where ranks x batch is unchanged resumed exactly before the fix too;
    they guard against converting with the batch size of the resumed run.
    """
    dataset = _Indices(65_536)
    order = _order(len(dataset))
    first, state = _run(dataset, before[0], before[1], steps=100)
    second, _ = _run(dataset, after[0], after[1], steps=7, state=state)
    reached = before[0] * before[1] * 100
    assert _positions(first, order) == list(range(reached))
    assert _positions(second, order) == list(range(reached, reached + after[0] * after[1] * 7))


def test_two_resumes_on_three_sizes_stay_one_prefix():
    """An uneven resume saves a position the next resize carries on exactly."""
    dataset = _Indices(8_192)
    order = _order(len(dataset))
    first, state = _run(dataset, 4, 4, steps=50)
    second, state = _run(dataset, 3, 5, steps=11, state=state)
    third, _ = _run(dataset, 2, 4, steps=9, state=state)
    read = _positions(first, order) + _positions(second, order) + _positions(third, order)
    assert sorted(read) == list(range(800 + 165 + 72))


def test_resume_in_a_later_epoch_follows_that_epochs_order():
    dataset = _Indices(1_000)
    loaders = [_loader(dataset, 4, r, 4) for r in range(4)]
    for loader in loaders:
        assert sum(1 for _ in loader) == 62
    iterators = [iter(loader) for loader in loaders]
    first = [[i for _ in range(10) for i in next(it).tolist()] for it in iterators]
    state = loaders[0].state_dict()
    assert state["epoch"] == 1
    second, _ = _run(dataset, 2, 4, steps=5, state=state)
    order = _order(len(dataset), epoch=1)
    assert _positions(first, order) == list(range(160))
    assert _positions(second, order) == list(range(160, 200))


def test_uneven_resume_keeps_ranks_in_step_to_the_epoch_end():
    """Three ranks resuming at sample 1600 all end the epoch on the same step.

    Rank 0 has 132 samples left after the position and ranks 1 and 2 have 133.
    With batch 7 that would be 18 batches against 19, so only the equal count
    ``samples_after`` gives every rank keeps them in step.
    """
    dataset = _Indices(2_000)
    _, state = _run(dataset, 4, 4, steps=100)
    loaders = [_loader(dataset, 3, r, 7) for r in range(3)]
    for loader in loaders:
        loader.load_state_dict(state)
    batches = [sum(1 for _ in loader) for loader in loaders]
    assert batches == [18, 18, 18], f"ranks end the epoch on different steps: {batches}"
    assert {loader.state_dict()["epoch"] for loader in loaders} == {1}


def test_position_without_a_full_batch_left_starts_the_next_epoch():
    """82 batches into a 3-rank epoch, the same position leaves 7 ranks one sample each."""
    dataset = _Indices(1_000)
    _, state = _run(dataset, 3, 4, steps=82)
    loader = _loader(dataset, 7, 0, 4)
    loader.load_state_dict(state)
    assert loader.state_dict()["epoch"] == 1
    assert loader.state_dict()["global_position"] == 0


def test_state_records_the_batch_size_and_the_global_position():
    dataset = _Indices(4_096)
    _, state = _run(dataset, 2, 4, steps=10)
    assert state["batch_size"] == 4
    assert state["dataset_length"] == 4_096
    assert state["global_position"] == 2 * 4 * 10
    assert state["batches_yielded"] == 10
    assert state["sampler"]["num_replicas"] == 2


def _mixture(
    replicas: int, rank: int, batch: int, cls: type = StatefulDataLoader
) -> StatefulDataLoader:
    sampler = MixtureSampler(
        [0, 600, 1000], [0.5, 0.5], num_replicas=replicas, rank=rank, seed=SEED
    )
    return cls(_Indices(1_000), batch_size=batch, sampler=sampler, config=_CONFIG)


def _mixture_order() -> list[int]:
    """The mixture's epoch-0 global order, as one rank draws it."""
    return list(MixtureSampler([0, 600, 1000], [0.5, 0.5], num_replicas=1, rank=0, seed=SEED))


def _per_rank_mixture_state() -> dict:
    """A mixture position as saved before mixtures dealt one global order."""
    return {
        "epoch": 0,
        "batch_size": 4,
        "dataset_length": 1_000,
        "sampler": {
            "epoch": 0,
            "seed": SEED,
            "num_replicas": 4,
            "rank": 0,
            "epoch_weights": [[0, [0.5, 0.5]]],
        },
        "samples_consumed": 40,
        "batches_yielded": 10,
    }


def test_mixture_resumes_the_global_order_on_another_data_parallel_size():
    loaders = [_mixture(4, r, 4) for r in range(4)]
    iterators = [iter(loader) for loader in loaders]
    for _ in range(10):
        for iterator in iterators:
            next(iterator)
    state = loaders[0].state_dict()
    order = _mixture_order()
    for rank in range(2):
        resumed = _mixture(2, rank, 4)
        resumed.load_state_dict(state)
        assert next(iter(resumed)).tolist() == order[160 + rank : 168 : 2]


def test_mixture_continues_each_rank_at_another_batch_size():
    full = [i for batch in _mixture(2, 1, 4) for i in batch.tolist()]
    loader = _mixture(2, 1, 4)
    iterator = iter(loader)
    head = [i for _ in range(10) for i in next(iterator).tolist()]
    resumed = _mixture(2, 1, 8)
    resumed.load_state_dict(loader.state_dict())
    tail = [i for batch in resumed for i in batch.tolist()]
    assert head == full[:40]
    assert tail == full[40 : 40 + len(tail)]


def _legacy_state(replicas: int, batches: int) -> dict:
    """A loader state as written before the batch size was saved."""
    return {
        "epoch": 0,
        "batches_yielded": batches,
        "sampler": {"epoch": 0, "seed": SEED, "num_replicas": replicas, "rank": 0},
    }


@pytest.mark.parametrize(
    ("saved", "remedy"),
    [(16, "Resume on 16 data-parallel ranks with"), (1, "Resume on 1 data-parallel rank with")],
)
def test_legacy_state_on_another_data_parallel_size_is_refused(saved, remedy):
    loader = _loader(_Indices(65_536), 64, 0, 4)
    with pytest.raises(DataPositionError, match="predates the saved batch size") as refused:
        loader.load_state_dict(_legacy_state(saved, 100))
    assert remedy in str(refused.value)


def test_a_mixture_position_in_a_single_dataset_run_names_the_mixture():
    """A mixture's per-rank count, loaded into a run without a mixture, says what it is."""
    with pytest.raises(DataPositionError, match="one rank's samples of a mixture"):
        _loader(_Indices(1_000), 2, 0, 4).load_state_dict(_per_rank_mixture_state())


def test_check_state_refuses_what_load_state_dict_refuses_and_moves_nothing():
    """``CheckpointManager`` checks a position on every rank before any rank applies it.

    So ``check_state`` gives ``load_state_dict``'s verdict without applying the position.
    """
    _, state = _run(_Indices(4_096), 4, 4, steps=10)
    loader = _loader(_Indices(4_096), 2, 0, 4)
    loader.check_state(state)
    assert loader.state_dict()["global_position"] == 0
    _mixture(2, 0, 4).check_state(_mixture_state(4))
    with pytest.raises(DataPositionError, match="per-rank order"):
        _mixture(4, 0, 4).check_state(_per_rank_mixture_state())
    with pytest.raises(DataPositionError, match="streaming data position"):
        loader.check_state({"stream": {}, "epoch": 0, "batches_yielded": 3})


def _warnings(caplog, monkeypatch, action) -> str:
    """Run ``action`` and return the warnings it logged.

    The ``kempnerforge`` logger stops propagation once configured, so this lets
    records reach ``caplog``.
    """
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kempnerforge.data.dataloader"):
        action()
    return caplog.text


def test_a_changed_seed_or_dataset_length_warns(caplog, monkeypatch):
    """The position counts samples of the saved order; another seed or dataset reorders it."""
    _, state = _run(_Indices(4_096), 2, 4, steps=10)
    same = _warnings(
        caplog, monkeypatch, lambda: _loader(_Indices(4_096), 2, 0, 4).load_state_dict(state)
    )
    assert "data seed" not in same and "samples but the checkpoint" not in same

    other_seed = DistributedSampler(_Indices(4_096), num_replicas=2, rank=0, seed=SEED + 1)
    loader = StatefulDataLoader(_Indices(4_096), batch_size=4, sampler=other_seed, config=_CONFIG)
    assert "The data seed is 43 but the checkpoint was saved with 42" in _warnings(
        caplog, monkeypatch, lambda: loader.load_state_dict(state)
    )
    assert "holds 5000 samples but the checkpoint was saved with 4096" in _warnings(
        caplog, monkeypatch, lambda: _loader(_Indices(5_000), 2, 0, 4).load_state_dict(state)
    )


def test_a_pre_change_position_assumes_the_batch_size_is_unchanged(caplog, monkeypatch):
    """An old checkpoint records no batch size, so its count is read at this run's size."""
    logged = _warnings(
        caplog,
        monkeypatch,
        lambda: _loader(_Indices(4_096), 2, 1, 8).load_state_dict(_legacy_state(2, 10)),
    )
    assert "assumes the batch size is unchanged (8)" in logged


def test_legacy_state_on_the_same_data_parallel_size_resumes_as_before():
    dataset = _Indices(4_096)
    loader = _loader(dataset, 2, 1, 4)
    loader.load_state_dict(_legacy_state(2, 10))
    rank_order = list(_loader(dataset, 2, 1, 1).sampler)
    assert next(iter(loader)).tolist() == rank_order[40:44]


def _save_loader_state(directory: Path, loader_state: dict) -> None:
    """Write a step-3 checkpoint into ``directory`` whose train state holds ``loader_state``."""
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig

    class _Saved:
        def state_dict(self) -> dict:
            return loader_state

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    CheckpointManager(CheckpointConfig(dir=str(directory)), model, optimizer).save(
        step=3, dataloader=_Saved()
    )


def _restore(tmp_path: Path, *, warm_start: bool):
    """Restore from ``tmp_path / "saved"`` the way the training entry does.

    An auto-resume finds the checkpoint in ``checkpoint.dir``; a warm start names
    it in ``checkpoint.load_path`` from a new, empty ``checkpoint.dir``.
    """
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig
    from kempnerforge.config.job import JobConfig
    from kempnerforge.training.entry import restore_checkpoint

    saved = tmp_path / "saved"
    if warm_start:
        checkpoint = CheckpointConfig(
            dir=str(tmp_path / "new_run"),
            load_path=str(saved / "step_3"),
            exclude_from_loading=["optimizer"],
        )
    else:
        checkpoint = CheckpointConfig(dir=str(saved))
    config = JobConfig(checkpoint=checkpoint)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    manager = CheckpointManager(config.checkpoint, model, optimizer)
    assert restore_checkpoint(config, model, None, manager)[0] == 3
    return manager


def _mixture_state(replicas: int) -> dict:
    loader = _mixture(replicas, 0, 4)
    iterator = iter(loader)
    for _ in range(10):
        next(iterator)
    return loader.state_dict()


@pytest.mark.parametrize(
    ("saved_state", "resumed_loader", "reason"),
    [
        (lambda: _legacy_state(1, 100), lambda: _loader(_Indices(4_096), 2, 0, 4), "predates"),
        (_per_rank_mixture_state, lambda: _mixture(4, 0, 4), "per-rank order"),
    ],
    ids=["legacy_checkpoint", "mixture"],
)
def test_warm_start_starts_the_data_fresh_when_the_position_cannot_carry_over(
    tmp_path, caplog, monkeypatch, saved_state, resumed_loader, reason
):
    """A ``load_path`` warm start of a position this loader cannot place warns instead of refusing.

    The ``kempnerforge`` logger stops propagation once configured, which importing the
    training entry in ``_restore`` may do first, so the test lets records reach
    ``caplog`` after the restore.
    """
    _save_loader_state(tmp_path / "saved", saved_state())
    manager = _restore(tmp_path, warm_start=True)
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    loader = resumed_loader()
    with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
        manager.apply_dataloader_state(loader)
    assert "starts at its first sample" in caplog.text and reason in caplog.text
    fresh = resumed_loader()
    assert next(iter(loader)).tolist() == next(iter(fresh)).tolist()


def test_warm_start_carries_a_global_position_over(tmp_path):
    """A position that carries over to another data-parallel size does so on a warm start too."""
    dataset = _Indices(4_096)
    _, state = _run(dataset, 4, 4, steps=10)
    _save_loader_state(tmp_path / "saved", state)
    manager = _restore(tmp_path, warm_start=True)
    loader = _loader(dataset, 2, 1, 4)
    manager.apply_dataloader_state(loader)
    order = _order(len(dataset))
    assert [order[i] for i in next(iter(loader)).tolist()] == [161, 163, 165, 167]


@pytest.mark.parametrize("warm_start", [True, False], ids=["warm_start", "resume"])
def test_a_loader_passed_to_load_follows_the_same_rule(tmp_path, caplog, monkeypatch, warm_start):
    """``load(dataloader=...)`` restores the position at once, under the same rule.

    A position that cannot carry over starts the data fresh with a warning on a warm
    start and raises on a resume, as it does through ``apply_dataloader_state``.
    """
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig

    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    _save_loader_state(tmp_path / "saved", _legacy_state(1, 100))
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path / "new_run")), model, optimizer)
    path = str(tmp_path / "saved" / "step_3")
    loader = _loader(_Indices(4_096), 2, 0, 4)
    if not warm_start:
        with pytest.raises(DataPositionError, match="predates the saved batch size"):
            manager.load(path=path, dataloader=loader)
        return
    with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
        assert manager.load(path=path, dataloader=loader, warm_start=True)[0] == 3
    assert "starts at its first sample" in caplog.text
    fresh = _loader(_Indices(4_096), 2, 0, 4)
    assert next(iter(loader)).tolist() == next(iter(fresh)).tolist()


def test_auto_resume_refuses_a_position_that_cannot_carry_over(tmp_path):
    _save_loader_state(tmp_path / "saved", _legacy_state(1, 100))
    manager = _restore(tmp_path, warm_start=False)
    with pytest.raises(DataPositionError, match="predates the saved batch size"):
        manager.apply_dataloader_state(_loader(_Indices(4_096), 2, 0, 4))


def _failing_check(kind: str):
    """A ``check_state`` that raises at once: ``FileNotFoundError`` for ``"failed"``, as for a
    data file this rank cannot see, and ``DataPositionError`` for ``"refused"``, as when this
    rank sees a data file at another size."""

    def check_state(state: dict) -> None:
        if kind == "failed":
            raise FileNotFoundError(2, "No such file or directory", "train-00001.jsonl")
        raise DataPositionError("The data changed since the save: a data file changed size")

    return check_state


def _restore_on_a_changed_topology(tmp_path: Path, allow_data_restart: bool = False):
    """Auto-resume ``tmp_path / "saved"``, saved on one rank, as rank 0 of two.

    ``checkpoint.ignore_rank_state_mismatch`` lets the exact resume onto the changed
    topology and carries the saved data position over to it; ``allow_data_restart`` sets
    ``checkpoint.allow_data_restart``.
    """
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig

    config = CheckpointConfig(
        dir=str(tmp_path / "saved"),
        ignore_rank_state_mismatch=True,
        allow_data_restart=allow_data_restart,
    )
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    manager = CheckpointManager(config, model, optimizer)
    manager._world_size = 2
    assert manager.load(exact_resume=True)[0] == 3
    assert manager._pending_dataloader_carried
    return manager


_RESTORES = {
    "resume": lambda tmp_path: _restore(tmp_path, warm_start=False),
    "warm_start": lambda tmp_path: _restore(tmp_path, warm_start=True),
    "carried": _restore_on_a_changed_topology,
    "carried_restart": lambda tmp_path: _restore_on_a_changed_topology(tmp_path, True),
}


@pytest.mark.parametrize("kind", ["failed", "refused"])
@pytest.mark.parametrize("start", ["resume", "warm_start", "carried", "carried_restart"])
def test_a_failed_gather_keeps_a_ranks_own_error_and_logs_a_refusal_that_does_not_raise(
    tmp_path, caplog, monkeypatch, start, kind
):
    """The gather of the checks raises, as on a rank of two that waited in it past the
    group's timeout. A check that failed is this rank's own error after any restore, and so
    is a refusal on a resume, also of a position that
    ``checkpoint.ignore_rank_state_mismatch`` carried onto a changed topology: the rank
    raises it, with the gather's failure in a note, and logs nothing. After a warm start, or
    on a carried position with ``checkpoint.allow_data_restart``, a refusal only restarts the
    data when the gather completes, so a rank whose check refused logs why as a
    warning that says the run stops, then raises the gather's failure, with a note naming the
    check, as a rank whose check passed does. Only that rank knows why, so the warning must
    pass the training log's rank-0 filter on the other ranks.

    The ``kempnerforge`` logger stops propagation once configured, so the test lets records
    reach ``caplog`` after the restore.
    """
    from kempnerforge.checkpoint import manager as manager_module

    _save_loader_state(tmp_path / "saved", _legacy_state(1, 100))
    manager = _RESTORES[start](tmp_path)
    failure = RuntimeError("Timed out waiting 5000ms for recv operation to complete")

    def all_gather_object(object_list, obj, group=None):
        raise failure

    monkeypatch.setattr(manager_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(manager_module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(manager_module.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    loader = _loader(_Indices(4_096), 2, 0, 4)
    loader.check_state = _failing_check(kind)
    restarts = kind == "refused" and start in ("warm_start", "carried_restart")
    own = FileNotFoundError if kind == "failed" else DataPositionError
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"),
        pytest.raises(RuntimeError if restarts else own) as caught,
    ):
        manager.apply_dataloader_state(loader)
    logged = [record.getMessage() for record in caplog.records]
    if restarts:
        assert caught.value is failure
        assert failure.__notes__ == [CHECK_SUCCEEDED_HERE]
        assert logged == [
            "The saved data position does not carry over to this run on rank 0, and sharing "
            "the ranks' checks of it failed, so the run stops: The data changed since the "
            "save: a data file changed size"
        ]
        monkeypatch.setenv("RANK", "1")
        assert _RankFilter(rank=0).filter(caplog.records[0]), "the training log would drop it"
    else:
        assert caught.value.__notes__ == [f"{CHECK_NOT_AGREED}RuntimeError: {failure}"]
        assert logged == []


def _plain_loader() -> torch.utils.data.DataLoader:
    """A plain PyTorch ``DataLoader``, as a ``data_fn`` may return, with no ``load_state_dict``."""
    return torch.utils.data.DataLoader(_Indices(64), batch_size=4)


@pytest.mark.parametrize("allow_data_restart", [False, True], ids=["refused", "restart"])
def test_a_loader_without_load_state_dict_cannot_take_a_carried_position(
    tmp_path, caplog, monkeypatch, allow_data_restart
):
    """A position that ``checkpoint.ignore_rank_state_mismatch`` carried onto a changed
    topology, and a plain ``DataLoader``, which cannot take it: the data would start again
    while the weights continue, the restart the flag does not allow alone. The resume is
    refused, naming the loader and ``checkpoint.allow_data_restart``, and the position stays
    pending, so the training loop would refuse to start too; with that setting the data
    starts at its first sample, with a warning."""
    _, state = _run(_Indices(4_096), 1, 4, steps=10)
    _save_loader_state(tmp_path / "saved", state)
    manager = _restore_on_a_changed_topology(tmp_path, allow_data_restart)
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    if not allow_data_restart:
        with pytest.raises(DataPositionError) as refused:
            manager.apply_dataloader_state(_plain_loader())
        assert str(refused.value).startswith(
            "The saved data position does not carry over to this run: a DataLoader has no "
            "load_state_dict, so it cannot take the saved position."
        )
        assert "checkpoint.allow_data_restart = true" in str(refused.value)
        assert manager.has_pending_dataloader_state
        return
    with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
        manager.apply_dataloader_state(_plain_loader())
    assert (
        "The saved data position does not carry over to the changed topology: a DataLoader "
        "has no load_state_dict, so the data starts at its first sample "
        "(checkpoint.allow_data_restart=true)"
    ) in caplog.text
    assert not manager.has_pending_dataloader_state


@pytest.mark.parametrize(
    ("start", "lead"),
    [
        ("resume", "The saved data position is not restored"),
        ("warm_start", "The warm start's data position does not carry over to this run"),
    ],
)
def test_a_loader_without_load_state_dict_says_the_data_starts_again(
    tmp_path, caplog, monkeypatch, start, lead
):
    """On the topology that saved it, or after a warm start, a plain ``DataLoader`` starts the
    data at its first sample, as it always has, and now says so."""
    _, state = _run(_Indices(4_096), 1, 4, steps=10)
    _save_loader_state(tmp_path / "saved", state)
    manager = _restore(tmp_path, warm_start=start == "warm_start")
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
        manager.apply_dataloader_state(_plain_loader())
    assert (
        f"{lead}: a DataLoader has no load_state_dict, so the data starts at its first sample"
    ) in caplog.text
    assert not manager.has_pending_dataloader_state


class _TakesUnchecked:
    """A loader that takes a saved position without checking it first, as a custom
    ``data_fn``'s may, and refuses this one as it takes it, with ``DataPositionError``."""

    def __init__(self) -> None:
        self.offered: list[dict] = []

    def load_state_dict(self, state: dict) -> None:
        self.offered.append(state)
        raise DataPositionError("the saved position is past this loader's 64 samples")


@pytest.mark.parametrize("start", ["warm_start", "resume"])
def test_a_position_a_loader_refuses_as_it_takes_it_restarts_only_a_warm_starts_data(
    tmp_path, caplog, monkeypatch, start
):
    """After a warm start, whose position need not fit the new run, the data starts at its
    first sample, with a warning that says why; on a resume the refusal stops the run. The
    position is offered once and is not kept pending either way."""
    _, state = _run(_Indices(4_096), 1, 4, steps=10)
    _save_loader_state(tmp_path / "saved", state)
    manager = _restore(tmp_path, warm_start=start == "warm_start")
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    loader = _TakesUnchecked()
    with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
        if start == "resume":
            with pytest.raises(DataPositionError, match="past this loader's 64 samples"):
                manager.apply_dataloader_state(loader)
        else:
            manager.apply_dataloader_state(loader)
    restarted = (
        "The warm start's data position does not carry over to this run, so the data starts "
        "at its first sample: the saved position is past this loader's 64 samples"
    )
    assert (restarted in caplog.text) == (start == "warm_start")
    assert [offered["global_position"] for offered in loader.offered] == [40]
    assert not manager.has_pending_dataloader_state


def _apply_with_loaders_that_differ(
    rank: int, world: int, port: int, root: str, other: str, out_dir: str
) -> None:
    """One rank of a 2-rank gloo job that auto-resumes the 2-rank single-dataset checkpoint,
    with a ``StatefulDataLoader`` on rank 0 and, on rank 1, a plain ``DataLoader`` (``other``
    is ``plain``) or no loader (``none``). Writes how ``apply_dataloader_state`` ended on this
    rank."""
    with gloo_group(rank, world, port, timeout=timedelta(seconds=60)):
        manager = _manager(root, "single", rank, world)
        manager.load(exact_resume=True)
        loader = _kind_loader("single", world, rank)
        if rank == 1:
            loader = _plain_loader() if other == "plain" else None
        mark(out_dir, rank)
        try:
            manager.apply_dataloader_state(loader)
            outcome = "applied"
        except Exception as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


@pytest.mark.timeout(360)
@pytest.mark.parametrize(
    ("other", "kind"),
    [
        ("plain", "a loader without load_state_dict, which cannot take a position"),
        ("none", "no loader"),
    ],
)
def test_ranks_whose_loaders_differ_in_what_they_can_do_refuse_together(
    two_rank_checkpoints, tmp_path, other, kind
):
    """Rank 0's loader checks a position and rank 1's cannot take one, or rank 1 has none: the
    ranks share what their loaders can do before either takes or drops the position, so rank
    0 does not wait alone in the check of the position, and both refuse it with one message
    naming each rank's loader. The ranks get 240 s to reach the apply, 30 s in it and 60 s to
    exit; the 360 s timeout covers all three and the grace period for stopping the ranks."""
    root, _ = two_rank_checkpoints
    outcomes = run_to_outcomes(
        _apply_with_loaders_that_differ,
        2,
        (root, other),
        tmp_path / "outcomes",
        part="apply_dataloader_state with loaders that differ",
        part_s=30,
    )
    assert outcomes[0] == outcomes[1], outcomes
    assert outcomes[0] == (
        "DataPositionError: The saved data position cannot be resumed alike on every rank: the "
        "ranks' data loaders differ in what they can do with it (ranks [0] have a "
        f"StatefulDataLoader or StreamingDataLoader, which checks it first; ranks [1] have "
        f"{kind}), so some ranks would continue the data and others start it again. Every rank "
        "must build the same kind of loader, as build_data_pipeline does."
    )


def _load_with_and_without_a_loader(
    rank: int, world: int, port: int, root: str, start: str, out_dir: str
) -> None:
    """One rank of a 2-rank gloo job that loads the 2-rank single-dataset checkpoint, rank 0
    handing ``load`` its ``StatefulDataLoader`` and rank 1 handing it none: an auto-resume, or a
    warm start of that checkpoint from a new ``checkpoint.dir`` (``start``). Writes, as JSON,
    the error ``load`` raised, whether a position is still pending, the sampler ranks of the
    states rank 0's loader loaded and the warnings logged."""
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig

    with gloo_group(rank, world, port, timeout=timedelta(seconds=60)):
        warnings: list[str] = []
        logging.getLogger("kempnerforge").addHandler(_Collect(warnings))
        loader = _kind_loader("single", world, rank) if rank == 0 else None
        if start == "resume":
            manager = _manager(root, "single", rank, world)
            load = {"exact_resume": True}
        else:
            model = torch.nn.Linear(2, 2)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            config = CheckpointConfig(dir=str(Path(out_dir) / "warm"))
            manager = CheckpointManager(config, model, optimizer, dp_info=(rank, world))
            load = {"path": str(Path(root) / "single" / "step_1"), "warm_start": True}
        mark(out_dir, rank)
        error = None
        try:
            manager.load(dataloader=loader, **load)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        report = {
            "error": error,
            "pending": manager.has_pending_dataloader_state,
            "loaded_from": None if loader is None else loader.loaded_from,
            "warnings": [w for w in warnings if "differ in what they can do" in w],
        }
        write_outcome(out_dir, rank, json.dumps(report))


MIXED = (
    "the ranks' data loaders differ in what they can do with it (ranks [0] have a "
    "StatefulDataLoader or StreamingDataLoader, which checks it first; ranks [1] have no "
    "loader)"
)


@pytest.mark.timeout(360)
@pytest.mark.parametrize("start", ["resume", "warm_start"])
def test_a_load_given_a_loader_on_one_rank_and_none_on_another_applies_on_both(
    two_rank_checkpoints, tmp_path, start
):
    """Rank 0 hands ``load`` its loader and rank 1 none, so rank 0 would apply the position
    and enter the ranks' exchange of what their loaders can do, while rank 1 went on to the
    restore. The ranks agree first that one of them applies, and both enter the exchange, rank
    1 as a rank with no loader: an auto-resume refuses the position on both with one message,
    keeping it pending, and a warm start starts the data at its first sample on both, with a
    warning. Neither rank waits for the other. The ranks get 240 s to reach the load, 30 s in it
    and 60 s to exit; the 360 s timeout covers all three and the grace period for stopping the
    ranks."""
    root, _ = two_rank_checkpoints
    outcomes = run_to_outcomes(
        _load_with_and_without_a_loader,
        2,
        (root, start),
        tmp_path / "outcomes",
        part="load with a loader on rank 0 and none on rank 1",
        part_s=30,
    )
    reports = [json.loads(outcomes[rank]) for rank in range(2)]
    assert reports[0]["loaded_from"] == [], "rank 0 took the position alone"
    if start == "resume":
        for report in reports:
            assert report["error"] == (
                f"DataPositionError: The saved data position cannot be resumed alike on every "
                f"rank: {MIXED}, so some ranks would continue the data and others start it "
                f"again. Every rank must build the same kind of loader, as build_data_pipeline "
                f"does."
            )
            assert report["pending"] is True
        return
    for report in reports:
        assert report["error"] is None
        assert report["pending"] is False
        assert report["warnings"] == [
            f"The warm start's data position does not carry over to this run: {MIXED}, so the "
            f"data starts at its first sample on every rank"
        ]


_RELOADS = ["weights_only", "no_train_state", "no_position"]


def _reload(tmp_path: Path, second: str):
    """A manager that kept the data position of one load, then loaded again as ``second``.

    The first load reads ``saved/step_3``, 10 batches of 4 into ``_Indices(4_096)``, with no
    loader, so the position stays pending. The second restores no position: it loads that
    step's weights alone (``weights_only``), the step after it lost ``train_state.pt``
    (``no_train_state``), or a step saved without a loader (``no_position``).
    """
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig

    _, state = _run(_Indices(4_096), 1, 4, steps=10)
    _save_loader_state(tmp_path / "saved", state)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path / "new_run")), model, optimizer)
    step_dir = tmp_path / "saved" / "step_3"
    assert manager.load(path=str(step_dir))[0] == 3
    assert manager.has_pending_dataloader_state
    if second == "weights_only":
        manager.load(path=str(step_dir), exclude_keys=["optimizer", "train_state"])
    elif second == "no_train_state":
        (step_dir / "train_state.pt").unlink()
        manager.load(path=str(step_dir), exclude_keys=["optimizer"])
    else:
        plain = CheckpointConfig(dir=str(tmp_path / "plain"))
        CheckpointManager(plain, model, optimizer).save(step=5)
        assert manager.load(path=str(tmp_path / "plain" / "step_5"))[0] == 5
    return manager


@pytest.mark.parametrize("second", _RELOADS)
def test_a_load_that_restores_no_position_drops_the_one_an_earlier_load_kept(tmp_path, second):
    """Each load starts with no kept position, so the loop does not refuse a run whose last
    load restored none."""
    assert not _reload(tmp_path, second).has_pending_dataloader_state


@pytest.mark.parametrize("second", _RELOADS)
def test_a_load_that_restores_no_position_leaves_the_loader_at_its_first_sample(tmp_path, second):
    """``apply_dataloader_state`` does not hand the loader the earlier checkpoint's position."""
    manager = _reload(tmp_path, second)
    loader = _loader(_Indices(4_096), 1, 0, 4)
    manager.apply_dataloader_state(loader)
    fresh = _loader(_Indices(4_096), 1, 0, 4)
    assert next(iter(loader)).tolist() == next(iter(fresh)).tolist()


class _Rows(torch.utils.data.Dataset):
    """Row ``i`` holds the tokens ``i, i + 1, ...`` of a 16-token vocabulary, so no two
    rows are alike."""

    def __len__(self) -> int:
        return 16

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        tokens = (torch.arange(5) + i) % 16
        return {"input_ids": tokens[:-1], "labels": tokens[1:]}


class _Begun(TrainingHook):
    """Counts the runs that reached ``on_train_begin``."""

    def __init__(self) -> None:
        self.calls = 0

    def on_train_begin(self, config) -> None:
        self.calls += 1


def _session(run_dir: Path, max_steps: int, *, with_loader: bool = True):
    """A loop session that trains ``test_train_entry``'s tiny text model to ``max_steps``
    on ``_Rows``, or on random tokens without ``with_loader``, saving every 2 steps
    through a real ``CheckpointManager`` in ``run_dir``.

    Returns the session and the list that collects the input ids of every batch the
    model reads.
    """
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.training.data_pipeline import DataPipeline
    from tests.unit.test_train_entry import make_config, make_session

    config = make_config(max_steps=max_steps)
    config.checkpoint.dir = str(run_dir)
    loader = _loader(_Rows(), 1, 0, 2) if with_loader else None
    session = make_session(config, data=DataPipeline(dataloader=loader))
    session.checkpointer = CheckpointManager(config.checkpoint, session.model, session.optimizer)
    read: list[list[list[int]]] = []
    session.model.register_forward_pre_hook(lambda _module, inputs: read.append(inputs[0].tolist()))
    return session, read


def _resume(session) -> tuple[int, int]:
    """Restore the checkpoint in the session's ``checkpoint.dir`` as the training entry does,
    which leaves the saved data position pending."""
    from kempnerforge.training.entry import restore_checkpoint

    return restore_checkpoint(
        session.config, session.model, session.scheduler, session.checkpointer
    )


def test_a_resume_that_never_applies_the_saved_position_stops_before_its_first_step(tmp_path):
    """Its loader would start at the first sample and train on batches the saved run read,
    so the loop raises on its start, naming the call left out, before any hook runs, and
    reads no batch."""
    from kempnerforge.training.loop import run_training_loop

    run_training_loop(_session(tmp_path, max_steps=2)[0])
    resumed, read = _session(tmp_path, max_steps=4)
    begun = _Begun()
    resumed.hooks = HookRunner([begun])
    step, tokens_seen = _resume(resumed)
    with pytest.raises(RuntimeError, match=r"Call apply_dataloader_state\(loader\)"):
        run_training_loop(resumed, step=step, tokens_seen=tokens_seen)

    assert resumed.checkpointer.has_pending_dataloader_state
    assert (step, read, begun.calls) == (2, [], 0)
    assert sorted(p.name for p in tmp_path.glob("step_*")) == ["step_2"]


def test_a_resume_that_applies_the_saved_position_continues_the_data(tmp_path):
    from kempnerforge.training.loop import run_training_loop

    full, full_read = _session(tmp_path / "full", max_steps=4)
    run_training_loop(full)
    stopped, stopped_read = _session(tmp_path / "split", max_steps=2)
    run_training_loop(stopped)
    resumed, resumed_read = _session(tmp_path / "split", max_steps=4)
    step, tokens_seen = _resume(resumed)
    resumed.checkpointer.apply_dataloader_state(resumed.data.dataloader)

    assert run_training_loop(resumed, step=step, tokens_seen=tokens_seen)[0] == 4
    assert stopped_read + resumed_read == full_read
    assert resumed_read != full_read[:2]


def test_a_run_without_a_loader_starts_with_a_saved_position_pending(tmp_path):
    """A run on random tokens reads no data position, so the one its restore kept does not
    stop it."""
    from kempnerforge.training.loop import run_training_loop

    run_training_loop(_session(tmp_path, max_steps=2)[0])
    resumed, read = _session(tmp_path, max_steps=4, with_loader=False)
    step, tokens_seen = _resume(resumed)

    assert run_training_loop(resumed, step=step, tokens_seen=tokens_seen)[0] == 4
    assert len(read) == 2
    assert resumed.checkpointer.has_pending_dataloader_state


def _save_or_resume(
    rank: int, world: int, port: int, root: str, batch: int, steps: int, out: str, resume: bool
) -> None:
    """One rank of a gloo job: train ``steps`` batches, then save, or resume first."""
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig

    with gloo_group(rank, world, port):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        manager = CheckpointManager(CheckpointConfig(dir=root), model, optimizer)
        loader = _loader(_Indices(4_096), world, rank, batch)
        if resume:
            manager.load(path=str(Path(root) / "step_1"))
            manager.apply_dataloader_state(loader)
        iterator = iter(loader)
        read = [i for _ in range(steps) for i in next(iterator).tolist()]
        if not resume:
            manager.save(step=1, dataloader=loader)
        gathered: list = [None] * world
        dist.all_gather_object(gathered, read)
        if rank == 0:
            Path(out).write_text(json.dumps(gathered))


@pytest.mark.parametrize(
    ("before", "after"), [((4, 4), (2, 4)), ((2, 4), (3, 4))], ids=["4to2", "2to3"]
)
def test_checkpoint_resume_on_another_world_size(tmp_path, before, after):
    """A checkpoint saved by one gloo job resumes in a job of another size."""
    root = str(tmp_path / "ckpt")
    saved, resumed = str(tmp_path / "saved.json"), str(tmp_path / "resumed.json")
    spawn(_save_or_resume, before[0], root, before[1], 50, saved, False)
    spawn(_save_or_resume, after[0], root, after[1], 5, resumed, True)
    order = _order(4_096)
    reached = before[0] * before[1] * 50
    assert _positions(json.loads(Path(saved).read_text()), order) == list(range(reached))
    assert _positions(json.loads(Path(resumed).read_text()), order) == list(
        range(reached, reached + after[0] * after[1] * 5)
    )


class _Recording(StatefulDataLoader):
    """A ``StatefulDataLoader`` that keeps the sampler rank of every state it loads."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.loaded_from: list[int] = []

    def load_state_dict(self, state: dict) -> None:
        self.loaded_from.append(state["sampler"]["rank"])
        super().load_state_dict(state)


class _Collect(logging.Handler):
    """Keeps the message of every warning it handles."""

    def __init__(self, messages: list[str]) -> None:
        super().__init__(logging.WARNING)
        self.messages = messages

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _draw() -> list[float]:
    """One draw from each generator a checkpoint captures on CPU."""
    return [random.random(), float(np.random.random()), float(torch.rand(()))]


def _kind_loader(kind: str, world: int, rank: int) -> _Recording:
    """A mixture loader for a ``kind`` that starts with ``mixture``, else a single dataset's."""
    if kind.startswith("mixture"):
        return _mixture(world, rank, 4, cls=_Recording)
    return _loader(_Indices(4_096), world, rank, 4, cls=_Recording)


def _manager(
    root: str, kind: str, rank: int, world: int, lenient: bool = False, restart: bool = False
):
    """A manager that records this rank's data-parallel coordinates, as the training entry's.

    ``lenient`` sets ``checkpoint.ignore_rank_state_mismatch`` and ``restart``
    ``checkpoint.allow_data_restart``.
    """
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = CheckpointConfig(
        dir=str(Path(root) / kind), ignore_rank_state_mismatch=lenient, allow_data_restart=restart
    )
    return CheckpointManager(config, model, optimizer, dp_info=(rank, world))


def _save_both_kinds(rank: int, world: int, port: int, root: str, out: str) -> None:
    """One rank of a gloo job that saves a single-dataset and a mixture checkpoint.

    Each rank seeds its generators with ``1000 + rank`` and takes 50 batches before
    each save. Rank 0 writes every rank's samples and its next random draw after
    each save, the draw an exact resume of that rank reproduces.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=120)):
        report = {}
        for kind in ("single", "mixture"):
            manager = _manager(root, kind, rank, world)
            loader = _kind_loader(kind, world, rank)
            _seed_all(1_000 + rank)
            iterator = iter(loader)
            read = [i for _ in range(50) for i in next(iterator).tolist()]
            manager.save(step=1, dataloader=loader)
            report[kind] = {"read": read, "draw": _draw()}
        gathered: list = [None] * world
        dist.all_gather_object(gathered, report)
        if rank == 0:
            Path(out).write_text(json.dumps(gathered))


def _auto_resume(
    rank: int,
    world: int,
    port: int,
    root: str,
    out: str,
    kind: str,
    lenient: bool,
    direct: bool,
    restart: bool = False,
) -> None:
    """One rank of a gloo job that auto-resumes ``kind``'s checkpoint.

    It loads with ``exact_resume=True``, as the training entry's auto-resume does, and
    then applies the data position with ``apply_dataloader_state``, or hands the loader
    to ``load`` when ``direct``; ``lenient`` sets
    ``checkpoint.ignore_rank_state_mismatch`` and ``restart``
    ``checkpoint.allow_data_restart``. The rank seeds its generators with
    ``555 + rank`` just before the load. Rank 0 writes every rank's report: the error
    the load raised or the 5 batches read after it, the next random draw and the one
    the fresh seeds give, the sampler ranks of the states the loader loaded, and the
    warnings logged.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=120)):
        warnings: list[str] = []
        manager = _manager(root, kind, rank, world, lenient, restart)
        loader = _kind_loader(kind, world, rank)
        logging.getLogger("kempnerforge").addHandler(_Collect(warnings))
        _seed_all(555 + rank)
        report: dict = {"fresh": _draw(), "error": None, "read": []}
        _seed_all(555 + rank)
        try:
            if direct:
                manager.load(exact_resume=True, dataloader=loader)
            else:
                manager.load(exact_resume=True)
                manager.apply_dataloader_state(loader)
        except ValueError as e:
            report["error"] = f"{type(e).__name__}: {e}"
        report["draw"] = _draw()
        if report["error"] is None:
            iterator = iter(loader)
            report["read"] = [i for _ in range(5) for i in next(iterator).tolist()]
        report["loaded_from"] = loader.loaded_from
        report["warnings"] = warnings
        gathered: list = [None] * world
        dist.all_gather_object(gathered, report)
        if rank == 0:
            Path(out).write_text(json.dumps(gathered))


@pytest.fixture(scope="module")
def four_rank_checkpoints(tmp_path_factory) -> tuple[str, list[dict]]:
    """A single-dataset and a mixture checkpoint saved by a 4-rank gloo job, and its reports."""
    root = tmp_path_factory.mktemp("topology")
    out = str(root / "saved.json")
    spawn(_save_both_kinds, 4, str(root), out)
    return str(root), json.loads(Path(out).read_text())


def _resume_job(
    root: str, world: int, kind: str, lenient: bool, direct: bool = False, restart: bool = False
):
    out = str(Path(root) / f"resumed_{world}_{kind}_{lenient}_{direct}_{restart}.json")
    spawn(_auto_resume, world, root, out, kind, lenient, direct, restart)
    return json.loads(Path(out).read_text())


def test_a_changed_topology_with_the_flag_keeps_the_exact_data_position(four_rank_checkpoints):
    """Saved on 4 ranks, auto-resumed on 2 with ``ignore_rank_state_mismatch``.

    Every rank takes the saved rank 0's position, the samples all 4 ranks consumed,
    so the 2 ranks continue the global order at sample 800; the RNG streams restart
    from this run's seeds; and every rank warns what was kept and what was dropped.
    """
    root, saved = four_rank_checkpoints
    resumed = _resume_job(root, 2, "single", lenient=True)
    order = _order(4_096)
    assert _positions([r["single"]["read"] for r in saved], order) == list(range(800))
    assert [r["error"] for r in resumed] == [None, None]
    assert _positions([r["read"] for r in resumed], order) == list(range(800, 840))
    for rank, report in enumerate(resumed):
        assert report["loaded_from"] == [0], f"rank {rank} did not take the saved position"
        assert report["draw"] == report["fresh"], f"rank {rank} restored a saved RNG stream"
        kept = [w for w in report["warnings"] if "Kept: the saved data position" in w]
        assert kept and "Dropped: every rank's saved RNG state" in kept[0], report["warnings"]
        assert "world_size=4" in kept[0] and "world_size=2" in kept[0]


def test_a_changed_topology_without_the_flag_refuses_on_every_rank(four_rank_checkpoints):
    """The same resume without the flag refuses on every rank before any rank loads.

    The loader goes to ``load`` itself, so a rank that restored its position before
    refusing would show it; no rank does, and no rank restores a random stream.
    """
    root, _ = four_rank_checkpoints
    resumed = _resume_job(root, 2, "single", lenient=False, direct=True)
    for rank, report in enumerate(resumed):
        assert report["error"] is not None, f"rank {rank} resumed onto a changed topology"
        assert report["error"].startswith("RankStateMismatchError: ")
        assert "world_size=4" in report["error"] and "world_size=2" in report["error"]
        assert report["loaded_from"] == [], f"rank {rank} loaded a data position"
        assert report["draw"] == report["fresh"], f"rank {rank} restored a saved RNG stream"
    assert len({r["error"] for r in resumed}) == 1, "the ranks refused for different reasons"


def test_a_mixture_on_a_changed_topology_with_the_flag_keeps_the_exact_data_position(
    four_rank_checkpoints,
):
    """A mixture saved on 4 ranks continues its global order at sample 800 on 2 ranks."""
    root, saved = four_rank_checkpoints
    resumed = _resume_job(root, 2, "mixture", lenient=True)
    order = _mixture_order()
    dealt = [r["mixture"]["read"][i] for i in range(200) for r in saved]
    assert dealt == order[:800]
    for rank, report in enumerate(resumed):
        assert report["error"] is None, report["error"]
        assert report["read"] == order[800 + rank : 840 : 2]
        assert report["draw"] == report["fresh"], f"rank {rank} restored a saved RNG stream"
        assert not [w for w in report["warnings"] if "does not carry over" in w]


@pytest.mark.parametrize("lenient", [True, False], ids=["flag", "no_flag"])
def test_the_saved_layout_restores_each_ranks_own_state(four_rank_checkpoints, lenient):
    """On the 4 ranks that saved it, each rank restores its own entry, the flag set or not.

    Each rank loads the state its own rank saved and continues its own RNG streams,
    together the ranks continue the global order at sample 800, and nothing is logged
    about a mismatch or a moved data position.
    """
    root, saved = four_rank_checkpoints
    resumed = _resume_job(root, 4, "single", lenient=lenient)
    order = _order(4_096)
    assert _positions([r["read"] for r in resumed], order) == list(range(800, 880))
    for rank, report in enumerate(resumed):
        assert report["error"] is None, report["error"]
        assert report["loaded_from"] == [rank], f"rank {rank} took another rank's state"
        assert report["draw"] == saved[rank]["single"]["draw"], f"rank {rank} lost its RNG"
        about_the_position = [
            w
            for w in report["warnings"]
            if "ignore_rank_state_mismatch" in w or "data position" in w.lower()
        ]
        assert about_the_position == [], about_the_position


_UNSOUND_ENVELOPES = {
    "missing_entry": "per-rank state envelope is incomplete: no payload for ranks [2] of "
    "world_size=4",
    "wrong_field": "per-rank state envelope entry for rank 1 has a non-dict 'dataloader' state",
    "empty_cuda": "per-rank state envelope entry for rank 0 has an RNG capture that cannot be "
    "restored: its 'torch_cuda' stream, an empty tensor, which holds no CUDA generator state",
    "newer_version": f"per-rank state envelope version {PER_RANK_VERSION + 1} is newer than "
    "this code reads",
}


def _unsound_copy(root: str, tmp_path: Path, defect: str) -> str:
    """Copy the single-dataset checkpoint under ``root`` into ``tmp_path`` with ``defect`` in its
    envelope.

    Rank 2's entry is removed, rank 1's loader state is not a dict, rank 1's Python RNG state
    is None (``bad_rng``), every rank's CUDA RNG capture is an empty tensor of bytes, alike on
    every rank (``empty_cuda``), or the envelope claims a newer schema version. Returns the
    copy's kind, its directory under ``tmp_path``.
    """
    kind = f"single_{defect}"
    shutil.copytree(Path(root) / "single", tmp_path / kind, symlinks=True)
    path = tmp_path / kind / "step_1" / "train_state.pt"
    raw = torch.load(path, weights_only=False)
    envelope = raw[PER_RANK_KEY]
    if defect == "missing_entry":
        del envelope["ranks"][2]
    elif defect == "wrong_field":
        envelope["ranks"][1]["dataloader"] = None
    elif defect == "bad_rng":
        envelope["ranks"][1]["rng"]["python"] = None
    elif defect == "empty_cuda":
        for entry in envelope["ranks"].values():
            entry["rng"]["torch_cuda"] = torch.zeros(0, dtype=torch.uint8)
    else:
        envelope["version"] = PER_RANK_VERSION + 1
    torch.save(raw, path)
    return kind


@pytest.mark.parametrize("defect", list(_UNSOUND_ENVELOPES))
@pytest.mark.parametrize("world", [4, 2], ids=["saved_topology", "another_world_size"])
def test_an_unsound_envelope_is_refused_on_every_rank_with_the_flag(
    four_rank_checkpoints, tmp_path, defect, world
):
    """``ignore_rank_state_mismatch`` covers a changed topology of sound per-rank state alone.

    The 4-rank checkpoint's envelope lacks rank 2's entry, holds a loader state for rank 1
    that is not a dict, holds an empty CUDA RNG capture on every rank, which no process could
    restore, or claims a newer schema version. Auto-resumed with the flag on the 4 ranks that
    saved it and on 2, every rank refuses together, with one message that names the
    checkpoint, the defect and the warm start, before any rank loads a data position or
    restores a random stream, and no rank is left waiting for another.
    """
    root, _ = four_rank_checkpoints
    kind = _unsound_copy(root, tmp_path, defect)
    resumed = _resume_job(str(tmp_path), world, kind, lenient=True, direct=True)
    errors = {report["error"] for report in resumed}
    assert len(errors) == 1, f"the ranks did not refuse alike: {errors}"
    error = errors.pop()
    assert error is not None, "the ranks resumed past an unsound envelope"
    ckpt = (tmp_path / kind / "step_1").resolve()
    assert error.startswith(f"ValueError: Cannot resume {ckpt}: its per-rank"), error
    assert _UNSOUND_ENVELOPES[defect] in error, error
    assert f"checkpoint.load_path={str(ckpt)!r}" in error, error
    for rank, report in enumerate(resumed):
        assert report["loaded_from"] == [], f"rank {rank} loaded a data position"
        assert report["draw"] == report["fresh"], f"rank {rank} restored a saved RNG stream"


@pytest.fixture(scope="module")
def two_rank_checkpoints(tmp_path_factory) -> tuple[str, list[dict]]:
    """A single-dataset and a mixture checkpoint saved by a 2-rank gloo job, and its reports."""
    root = tmp_path_factory.mktemp("two_ranks")
    out = str(root / "saved.json")
    spawn(_save_both_kinds, 2, str(root), out)
    return str(root), json.loads(Path(out).read_text())


BAD_RNG = (
    "per-rank state envelope entry for rank 1 has an RNG capture that cannot be restored: its "
    "'python' stream (TypeError: "
)


@pytest.mark.parametrize(
    ("saved", "world", "lenient"),
    [(2, 2, False), (2, 4, True), (4, 4, False), (4, 2, True)],
    ids=["2_ranks_as_saved", "2_to_4_with_the_flag", "4_ranks_as_saved", "4_to_2_with_the_flag"],
)
def test_an_rng_capture_rank_1_cannot_restore_is_refused_on_every_rank(
    two_rank_checkpoints, four_rank_checkpoints, tmp_path, saved, world, lenient
):
    """Rank 1's saved Python RNG state is None, which ``random.setstate`` refuses.

    Auto-resumed on the ranks that saved it, rank 1 alone would fail as it restored its
    streams, while the others went on to their next collective; on another world size with
    ``ignore_rank_state_mismatch``, the capture would be dropped unseen. Either way every rank
    refuses the envelope together, as malformed per-rank state, with one message that names
    the checkpoint, rank 1's capture and the warm start, before any rank loads a data position
    or restores a random stream.
    """
    root = (two_rank_checkpoints if saved == 2 else four_rank_checkpoints)[0]
    kind = _unsound_copy(root, tmp_path, "bad_rng")
    resumed = _resume_job(str(tmp_path), world, kind, lenient=lenient, direct=True)
    errors = {report["error"] for report in resumed}
    assert len(errors) == 1, f"the ranks did not refuse alike: {errors}"
    error = errors.pop()
    assert error is not None, "the ranks resumed past rank 1's RNG capture"
    ckpt = (tmp_path / kind / "step_1").resolve()
    assert error.startswith(f"ValueError: Cannot resume {ckpt}: its per-rank"), error
    assert BAD_RNG in error, error
    assert "with the flag or without" in error, error
    assert f"checkpoint.load_path={str(ckpt)!r}, with checkpoint.resume_path unset" in error
    for rank, report in enumerate(resumed):
        assert report["loaded_from"] == [], f"rank {rank} loaded a data position"
        assert report["draw"] == report["fresh"], f"rank {rank} restored a saved RNG stream"


class _FailingLoad(_Recording):
    """A ``_Recording`` loader whose ``load_state_dict`` fails, as on data files moved away."""

    def load_state_dict(self, state: dict) -> None:
        raise RuntimeError("rank 1 could not reopen its data files")


class _TakesAnyPosition:
    """A loader that takes a saved position without checking it first, as a custom
    ``data_fn``'s may; with ``fails`` its ``load_state_dict`` fails, as on data files moved
    away."""

    def __init__(self, fails: bool) -> None:
        self.fails = fails

    def load_state_dict(self, state: dict) -> None:
        if self.fails:
            raise RuntimeError("rank 1 could not reopen its data files")


def _fail_to_set_rng(state: dict) -> None:
    raise RuntimeError("rank 1 could not set its RNG streams")


def _resume_failing_on_rank_1(
    rank: int, world: int, port: int, root: str, out: str, where: str
) -> None:
    """One rank of a gloo job that auto-resumes the single-dataset checkpoint on the ranks that
    saved it, while rank 1's restore of its loader's position (``where`` is ``loader`` for a
    ``StatefulDataLoader``, ``unchecked_loader`` for a loader that takes a position without
    checking it, on every rank) or of its RNG streams (``rng``) fails, after every check has
    passed. Every rank catches what the load raised, and rank 0 writes each rank's error, None
    where the load returned."""
    import kempnerforge.checkpoint.state as state_module

    with gloo_group(rank, world, port, timeout=timedelta(seconds=60)):
        manager = _manager(root, "single", rank, world)
        loader = _kind_loader("single", world, rank)
        if rank == 1 and where == "loader":
            loader = _loader(_Indices(4_096), world, rank, 4, cls=_FailingLoad)
        if where == "unchecked_loader":
            loader = _TakesAnyPosition(fails=rank == 1)
        if rank == 1 and where == "rng":
            state_module.set_rng_state = _fail_to_set_rng
        error = None
        try:
            manager.load(exact_resume=True, dataloader=loader)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        gathered: list = [None] * world
        dist.all_gather_object(gathered, error)
        if rank == 0:
            Path(out).write_text(json.dumps(gathered))


@pytest.mark.parametrize(
    ("where", "what", "own"),
    [
        ("loader", "Restoring the data position", "rank 1 could not reopen its data files"),
        (
            "unchecked_loader",
            "Restoring the data position",
            "rank 1 could not reopen its data files",
        ),
        ("rng", "Restoring the train state", "rank 1 could not set its RNG streams"),
    ],
    ids=["loader", "unchecked_loader", "rng"],
)
def test_a_restore_that_fails_on_one_rank_raises_on_every_rank(
    two_rank_checkpoints, tmp_path, where, what, own
):
    """Rank 1's restore fails once every check has passed, so no check could foresee it.

    The ranks agree on the restore: rank 1 raises its own error, and rank 0 raises one that
    names rank 1, rather than going on to its next collective, where it would wait for rank
    1 until the process group's timeout. A loader that takes a position without checking it
    first, as a custom ``data_fn``'s may, is restored on a path of its own, which agrees the
    same way.
    """
    root, _ = two_rank_checkpoints
    out = str(tmp_path / "errors.json")
    spawn(_resume_failing_on_rank_1, 2, root, out, where)
    errors = json.loads(Path(out).read_text())
    assert errors[1] == f"RuntimeError: {own}", errors
    assert errors[0] == f"RuntimeError: {what} failed on ranks [1]", errors


_POSITIONS_THAT_DO_NOT_CARRY_OVER = {
    "legacy_batch_size": (lambda: _legacy_state(1, 100), "predates the saved batch size"),
    "mixture_per_rank_order": (_per_rank_mixture_state, "per-rank order that mixtures drew"),
    "stream_into_map_style": (
        lambda: {"stream": {}, "epoch": 0, "batches_yielded": 3},
        "holds a streaming data position",
    ),
}


@pytest.mark.parametrize("case", list(_POSITIONS_THAT_DO_NOT_CARRY_OVER))
def test_a_flag_resume_whose_data_position_cannot_carry_over_is_refused_on_every_rank(
    tmp_path, case
):
    """Saved on 1 rank, auto-resumed on 2 with ``ignore_rank_state_mismatch`` alone.

    The saved position does not carry over to 2 ranks: it predates the loader's record of
    its batch size, it is a mixture's in the per-rank order of an earlier version, or it is
    a stream's in a map-style run. Resuming would start the data at its first sample while
    the weights continue, which the flag does not allow on its own: every rank refuses
    together, naming why and ``checkpoint.allow_data_restart``, before any rank loads a
    position, and no rank restores a random stream.
    """
    state, reason = _POSITIONS_THAT_DO_NOT_CARRY_OVER[case]
    _save_loader_state(tmp_path / case, state())
    resumed = _resume_job(str(tmp_path), 2, case, lenient=True)
    errors = {report["error"] for report in resumed}
    assert len(errors) == 1, f"the ranks did not refuse alike: {errors}"
    error = errors.pop()
    assert error is not None, "the ranks started the data again at its first sample"
    assert error.startswith(
        "DataPositionError: The saved data position does not carry over to this run: "
    ), error
    assert reason in error and "checkpoint.allow_data_restart = true" in error, error
    for rank, report in enumerate(resumed):
        assert report["loaded_from"] == [], f"rank {rank} loaded a data position"
        assert report["draw"] == report["fresh"], f"rank {rank} restored a saved RNG stream"


@pytest.mark.parametrize("case", list(_POSITIONS_THAT_DO_NOT_CARRY_OVER))
def test_allow_data_restart_starts_the_data_at_its_first_sample_on_every_rank(tmp_path, case):
    """The same resume with ``checkpoint.allow_data_restart`` goes on.

    Every rank starts the data at its first sample, warns why the position does not carry
    over, and restores no random stream.
    """
    state, reason = _POSITIONS_THAT_DO_NOT_CARRY_OVER[case]
    _save_loader_state(tmp_path / case, state())
    resumed = _resume_job(str(tmp_path), 2, case, lenient=True, restart=True)
    for rank, report in enumerate(resumed):
        assert report["error"] is None, report["error"]
        first = iter(_kind_loader(case, 2, rank))
        assert report["read"] == [i for _ in range(5) for i in next(first).tolist()]
        assert report["loaded_from"] == [], f"rank {rank} loaded a data position"
        assert report["draw"] == report["fresh"], f"rank {rank} restored a saved RNG stream"
        restarted = [w for w in report["warnings"] if "does not carry over to the changed" in w]
        assert restarted, report["warnings"]
        assert reason in restarted[0] and "checkpoint.allow_data_restart=true" in restarted[0]


def _check_with_rank_0_late(
    rank: int, world: int, port: int, kind: str, root: str, out_dir: str
) -> None:
    """One rank of a 2-rank gloo job in which rank 1's check of the kept position fails at once.

    Both ranks save step 1 with a loader and load it, which keeps the loader's position. Rank
    1's check then raises as ``_failing_check(kind)`` does, and rank 0 applies the position
    only once rank 1 has written its outcome, so rank 1's wait in the gather of the checks
    runs past the manager group's ``GATHER_TIMEOUT_S`` first. Writes how
    ``apply_dataloader_state`` ended on this rank: a line for the error and one for each of
    its notes.
    """
    from kempnerforge.checkpoint.manager import CheckpointManager
    from kempnerforge.config.checkpoint import CheckpointConfig

    with gloo_group(rank, world, port):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        config = CheckpointConfig(dir=root)
        manager = CheckpointManager(config, model, optimizer, group_timeout_sec=GATHER_TIMEOUT_S)
        loader = _loader(_Indices(64), world, rank, 4)
        manager.save(step=1, dataloader=loader)
        manager.load()
        if rank == 1:
            loader.check_state = _failing_check(kind)
        mark(out_dir, rank)
        if rank == 0:
            wait_for_outcome(out_dir, 1)
        try:
            manager.apply_dataloader_state(loader)
            outcome = "applied"
        except Exception as e:
            outcome = "\n".join([f"{type(e).__name__}: {e}", *getattr(e, "__notes__", ())])
        write_outcome(out_dir, rank, outcome)


@pytest.mark.timeout(360)
@pytest.mark.parametrize(
    ("kind", "own_error"),
    [
        ("failed", "FileNotFoundError: [Errno 2] No such file or directory: 'train-00001.jsonl'"),
        ("refused", "DataPositionError: The data changed since the save: a data file changed size"),
    ],
    ids=["failed", "refused"],
)
def test_a_check_that_failed_or_refused_raises_its_own_error_when_the_gather_times_out(
    tmp_path, kind, own_error
):
    """Rank 1's check of the kept position fails at once, and rank 0 checks only once rank 1's
    wait in the gather of the checks has timed out. Rank 1 still raises its own error, with
    the gather's failure in a note, and rank 0's error notes the check that could not be
    agreed. The ranks get 240 s to reach the check, 45 s in it and 60 s to exit; the 360 s
    timeout covers all three and the 5 s grace period for stopping the ranks."""
    outcomes = run_to_outcomes(
        _check_with_rank_0_late,
        2,
        (kind, str(tmp_path / "ckpt")),
        tmp_path / "outcomes",
        part="apply_dataloader_state with rank 0 late to the gather",
        part_s=45,
    )
    assert outcomes[1].startswith(f"{own_error}\n{CHECK_NOT_AGREED}"), outcomes[1]
    assert outcomes[0].endswith(f"\n{CHECK_SUCCEEDED_HERE}"), outcomes[0]
