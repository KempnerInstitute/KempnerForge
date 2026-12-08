"""A mixture's epoch has one global sample order, dealt to the data-parallel ranks.

The order depends on the seed, the epoch, the weights and the sub-dataset sizes,
not on the number of ranks, and a saved position counts the samples all ranks
read together. So a mixture resumes exactly on any data-parallel size: the samples
read before and after a resume are together the uninterrupted run's, with none
repeated and none skipped, through weight changes and epoch ends. A mixture
position saved in the per-rank order of an earlier version is refused with the
ways out. A single dataset's path is unchanged.
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.schema import DataConfig
from kempnerforge.data.dataloader import DataPositionError, StatefulDataLoader
from kempnerforge.data.sampler import DistributedSampler, MixtureSampler

SEED = 7
CUMULATIVE = [0, 3, 400, 1000]
WEIGHTS = [1.0, 2.0, 2.0]
BATCH = 5
_CONFIG = DataConfig(num_workers=0, pin_memory=False)


class _Indices(torch.utils.data.Dataset):
    """Sample ``i`` is the integer ``i``."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> int:
        return i


def _sampler(replicas: int, rank: int, **options) -> MixtureSampler:
    return MixtureSampler(CUMULATIVE, WEIGHTS, replicas, rank, seed=SEED, **options)


def _dealt(shares: list[list[int]], position: int = 0) -> list[int]:
    """The ranks' samples in the global order, for a pass that starts at ``position``.

    Rank ``r`` reads positions ``r``, ``r + len(shares)``, ... of the order, so the
    first round from ``position`` starts at rank ``position % len(shares)``.
    """
    first = position % len(shares)
    rotated = shares[first:] + shares[:first]
    return [share[i] for i in range(len(rotated[0])) for share in rotated]


def _loaders(replicas: int, state: dict | None = None) -> list[StatefulDataLoader]:
    loaders = []
    for rank in range(replicas):
        loader = StatefulDataLoader(
            _Indices(CUMULATIVE[-1]),
            batch_size=BATCH,
            sampler=_sampler(replicas, rank),
            config=_CONFIG,
        )
        if state is not None:
            loader.load_state_dict(state)
        loaders.append(loader)
    return loaders


def _read(
    loaders: list[StatefulDataLoader], steps: int | None = None, position: int = 0
) -> list[int]:
    """``steps`` batches on every rank, or the rest of the epoch, in the global order.

    ``position`` is where the loaders' pass starts in the epoch's global order.
    """
    iterators = [iter(loader) for loader in loaders]
    if steps is None:
        shares = [[i for batch in iterator for i in batch.tolist()] for iterator in iterators]
    else:
        shares = [
            [i for _ in range(steps) for i in next(iterator).tolist()] for iterator in iterators
        ]
    assert len({len(share) for share in shares}) == 1
    return _dealt(shares, position)


@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("shuffle", [True, False])
def test_the_global_order_does_not_depend_on_the_number_of_ranks(shuffle, drop_last):
    order = list(_sampler(1, 0, shuffle=shuffle, drop_last=drop_last))
    assert len(order) == CUMULATIVE[-1]
    for replicas in (2, 3, 4, 7, 8, 64):
        shares = [
            list(_sampler(replicas, r, shuffle=shuffle, drop_last=drop_last))
            for r in range(replicas)
        ]
        assert len({len(share) for share in shares}) == 1
        assert _dealt(shares) == (order * 2)[: len(shares[0]) * replicas]


def test_a_weight_change_at_a_global_position_is_the_same_on_any_number_of_ranks():
    def epoch(replicas: int) -> list[int]:
        shares = []
        for rank in range(replicas):
            sampler = _sampler(replicas, rank)
            head = list(sampler)[: 240 // replicas]
            sampler.update_weights([0.0, 1.0, 3.0])
            sampler.set_position(240)
            shares.append(head + list(sampler))
        return _dealt(shares)

    alone = epoch(1)
    assert epoch(4) == alone
    assert epoch(8) == alone
    assert epoch(3)[:240] == alone[:240]
    assert epoch(3)[240:] == alone[240:999]


@pytest.mark.parametrize("after", [2, 8])
def test_a_resume_on_another_data_parallel_size_continues_the_uninterrupted_run(after):
    """Saved on 4 ranks at step 20, resumed on ``after`` ranks to the epoch's end."""
    full = _read(_loaders(4))
    loaders = _loaders(4)
    before = _read(loaders, steps=20)
    state = loaders[0].state_dict()

    rest = _read(_loaders(after, state))

    assert state["global_position"] == 400
    assert state["sampler"]["order"] == "global"
    assert before + rest == full == list(_sampler(1, 0))
    assert Counter(before + rest) == Counter(full)


def _changed_run(replicas: int, resume_at: int | None = None, state: dict | None = None):
    """Read an epoch whose weights change at step 10 of 4 ranks (global sample 200).

    With ``state`` the loaders resume from it, applying the new weights as the
    training entry applies the phases due at the resumed step; else they read
    from the start, apply the change at sample 200, and save at ``resume_at``.
    """
    loaders = _loaders(replicas, state)
    if state is not None:
        for loader in loaders:
            loader.sampler.update_weights([4.0, 1.0, 0.0])
        return _read(loaders, position=state["global_position"]), None
    head = _read(loaders, steps=200 // (BATCH * replicas))
    for loader in loaders:
        loader.sampler.update_weights([4.0, 1.0, 0.0])
    if resume_at is None:
        return head + _read(loaders), None
    middle = _read(loaders, steps=(resume_at - 200) // (BATCH * replicas))
    return head + middle, loaders[0].state_dict()


@pytest.mark.parametrize("after", [2, 8])
def test_a_resume_after_a_weight_change_continues_on_another_data_parallel_size(after):
    full, _ = _changed_run(4)
    before, state = _changed_run(4, resume_at=600)
    assert state is not None

    rest, _ = _changed_run(after, state=state)

    assert [position for position, _ in state["sampler"]["epoch_weights"]] == [0, 200]
    assert before + rest == full
    assert not any(i >= 400 for i in full[200:])


_UNALIGNED = [(3, 995), (7, 970)]


@pytest.mark.parametrize(("after", "end"), _UNALIGNED)
def test_a_resume_at_a_position_the_new_size_does_not_divide_continues_the_run(after, end):
    """Saved on 4 ranks at sample 620, resumed on 3 or 7 ranks, neither of which divides 620.

    Rank ``r`` reads positions ``r``, ``r + after``, ... of the global order, so the
    first round from 620 starts at rank ``620 % after`` and the ranks below it
    start one round later. The samples read before the save and after the resume
    are the uninterrupted run's first ``end``, in its order: none read twice, none
    skipped, until each rank has less than a batch left.
    """
    full = _read(_loaders(4))
    loaders = _loaders(4)
    before = _read(loaders, steps=31)
    state = loaders[0].state_dict()

    rest = _read(_loaders(after, state), position=620)

    assert state["global_position"] == 620 and 620 % after
    assert before + rest == full[:end]


@pytest.mark.parametrize(("after", "end"), _UNALIGNED)
def test_a_resume_after_a_weight_change_at_a_position_the_new_size_does_not_divide(after, end):
    """The same, for a run whose weights changed at sample 200, before the save at 620."""
    full, _ = _changed_run(4)
    before, state = _changed_run(4, resume_at=620)
    assert state is not None

    rest, _ = _changed_run(after, state=state)

    assert [position for position, _ in state["sampler"]["epoch_weights"]] == [0, 200]
    assert before + rest == full[:end]


def test_a_resume_in_a_later_epoch_follows_that_epochs_order():
    loaders = _loaders(4)
    _read(loaders)
    second = _read(loaders, steps=10)
    state = loaders[0].state_dict()
    rest = _read(_loaders(2, state))

    epoch_1 = _sampler(1, 0)
    epoch_1.set_epoch(1)
    assert state["epoch"] == 1 and state["global_position"] == 200
    assert second + rest == list(epoch_1)
    assert second + rest != list(_sampler(1, 0))


def test_a_resume_with_no_full_batch_left_starts_the_next_epoch():
    """Sample 980 leaves 2 samples per rank on 8 ranks, short of a batch of 5."""
    loaders = _loaders(4)
    _read(loaders, steps=49)
    state = loaders[0].state_dict()
    resumed = _loaders(8, state)

    epoch_1 = _sampler(1, 0)
    epoch_1.set_epoch(1)
    assert _read(resumed, steps=1) == list(epoch_1)[:40]


def _per_rank_state(**sampler) -> dict:
    """A mixture loader state as an earlier version saved it, with this rank's count."""
    return {
        "epoch": 0,
        "batch_size": BATCH,
        "dataset_length": CUMULATIVE[-1],
        "sampler": {"epoch": 0, "seed": SEED, "num_replicas": 4, "rank": 0, **sampler},
        "base_seed_rng_state": None,
        "samples_consumed": 100,
        "batches_yielded": 20,
    }


@pytest.mark.parametrize("replicas", [4, 2])
@pytest.mark.parametrize(
    "state",
    [
        _per_rank_state(epoch_weights=[[0, [0.2, 0.4, 0.4]]]),
        _per_rank_state(),
        {
            **_per_rank_state(epoch_weights=[[0, [0.2, 0.4, 0.4]]]),
            "global_position": 400,
        },
    ],
    ids=["per_rank_count", "before_the_first_pass", "record_without_the_marker"],
)
def test_a_mixture_position_in_the_per_rank_order_is_refused_with_the_ways_out(replicas, state):
    """Refused on the saving data-parallel size too, before the loader changes."""
    loader = _loaders(replicas)[0]
    with pytest.raises(DataPositionError) as checked:
        loader.check_state(state)
    with pytest.raises(DataPositionError) as loaded:
        loader.load_state_dict(state)

    message = str(loaded.value)
    assert str(checked.value) == message
    assert "per-rank order" in message
    assert "resume it on the KempnerForge commit that saved the checkpoint" in message
    assert "empty checkpoint.dir, checkpoint.load_path set to the checkpoint" in message
    assert 'checkpoint.exclude_from_loading = ["optimizer", "train_state"]' in message
    assert loader.state_dict()["global_position"] == 0


def test_the_named_warm_start_is_a_valid_config():
    config = CheckpointConfig(
        dir="new_run",
        load_path="old_run/step_10",
        exclude_from_loading=["optimizer", "train_state"],
    )
    assert config.exclude_from_loading == ["optimizer", "train_state"]


def test_the_sampler_refuses_a_weight_record_without_the_marker():
    sampler = _sampler(4, 0)
    with pytest.raises(ValueError, match="per-rank order"):
        sampler.load_state_dict({"epoch": 3, "epoch_weights": [[0, [0.2, 0.4, 0.4]]]})
    assert sampler.state_dict()["epoch"] == 0


def test_a_single_dataset_saves_and_resumes_as_before():
    """No ``order`` key, and its global position resumes into a mixture too."""
    dataset = _Indices(CUMULATIVE[-1])
    sampler = DistributedSampler(dataset, num_replicas=4, rank=0, seed=SEED)
    loader = StatefulDataLoader(dataset, batch_size=BATCH, sampler=sampler, config=_CONFIG)
    iterator = iter(loader)
    for _ in range(3):
        next(iterator)
    state = loader.state_dict()

    assert set(state) == {
        "epoch",
        "batch_size",
        "dataset_length",
        "sampler",
        "base_seed_rng_state",
        "global_position",
        "batches_yielded",
    }
    assert set(state["sampler"]) == {"epoch", "seed", "num_replicas", "rank"}
    assert state["global_position"] == 60
    resumed = _loaders(2, state)
    assert _read(resumed, steps=1) == list(_sampler(1, 0))[60:70]


def test_the_sampler_defaults_to_one_rank_without_a_process_group():
    sampler = MixtureSampler(CUMULATIVE, WEIGHTS, seed=SEED)
    assert (sampler.num_replicas, sampler.rank) == (1, 0)
    assert list(sampler) == list(_sampler(1, 0))


def test_a_single_dataset_takes_a_per_rank_count_on_the_saving_size():
    """An older mixture state's per-rank count, in a single-dataset run on the same 4 ranks."""
    dataset = _Indices(CUMULATIVE[-1])
    sampler = DistributedSampler(dataset, num_replicas=4, rank=1, seed=SEED)
    loader = StatefulDataLoader(dataset, batch_size=BATCH, sampler=sampler, config=_CONFIG)
    loader.load_state_dict(_per_rank_state())

    assert loader.state_dict()["global_position"] == 400
