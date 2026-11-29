"""``iter()`` of a loader starts one pass, and ``iter()`` of the iterator it returns starts none.

``list(iter(loader))``, ``for batch in iter(loader)`` and ``zip(iter(loader), ...)``
call ``iter()`` again on what ``iter(loader)`` returned. Each starts one pass, as
``list(loader)`` does: it draws the CPU RNG as ``list(loader)`` draws it, keeps the
workers its ``iter()`` started, starts one torch iterator and leaves the loader's
state where ``list(loader)`` leaves it.
"""

from __future__ import annotations

import itertools
import json

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from kempnerforge.config.schema import DataConfig
from kempnerforge.data.dataloader import StatefulDataLoader, StreamingDataLoader
from kempnerforge.data.dataset import StreamingHuggingFaceDataset
from kempnerforge.data.sampler import DistributedSampler
from tests.loader_workers import run_to_exit, worker_sockets_fit

KINDS = ["stateful", "streaming"]

LIVE_ITERATOR_AT_EXIT = """
import sys

import torch
from torch.utils.data import TensorDataset

from kempnerforge.config.schema import DataConfig
from kempnerforge.data.dataloader import StatefulDataLoader, StreamingDataLoader
from kempnerforge.data.dataset import StreamingHuggingFaceDataset

if __name__ == "__main__":
    kind, config = sys.argv[1], DataConfig(num_workers=2, pin_memory=False)
    if kind == "stateful":
        loader = StatefulDataLoader(TensorDataset(torch.arange(64)), batch_size=4, config=config)
    else:
        data, tokenizer = sys.argv[2], sys.argv[3]
        dataset = StreamingHuggingFaceDataset(
            data, "train", "text", seq_len=4, tokenizer_path=tokenizer
        )
        loader = StreamingDataLoader(dataset, batch_size=2, config=config)
    batches = iter(loader)
    del loader
    next(batches)
    print("served a batch", flush=True)
"""


class _Numbers(Dataset):
    """Item ``i`` is ``{"input_ids": [i]}``."""

    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([index])}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> tuple[str, str]:
    """Two local JSONL shards, one per worker, and a tokenizer that maps words to documents."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("iter")
    data = root / "corpus"
    data.mkdir()
    documents = 40
    lines = [json.dumps({"text": " ".join([f"w{doc}"] * 3)}) for doc in range(documents)]
    for shard in range(2):
        (data / f"shard_{shard}.jsonl").write_text("\n".join(lines[shard::2]) + "\n")
    vocab = {"<eos>": 0, "<unk>": 1, **{f"w{doc}": doc + 2 for doc in range(documents)}}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>", unk_token="<unk>")
    fast.save_pretrained(str(root / "tokenizer"))
    return str(data), str(root / "tokenizer")


@pytest.fixture
def torch_passes(monkeypatch) -> list[DataLoader]:
    """The ``DataLoader`` of each torch iterator started or reset from here on."""
    started: list[DataLoader] = []
    start = DataLoader.__iter__

    def start_and_record(loader: DataLoader):
        started.append(loader)
        return start(loader)

    monkeypatch.setattr(DataLoader, "__iter__", start_and_record)
    return started


def _skip_without_worker_sockets(workers: int) -> None:
    if workers and not worker_sockets_fit():
        pytest.skip("the temp directory path is too long for DataLoader worker sockets")


def _stateful(workers: int) -> StatefulDataLoader:
    dataset = _Numbers()
    sampler = DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True, seed=0)
    config = DataConfig(num_workers=workers, pin_memory=False)
    return StatefulDataLoader(dataset, batch_size=2, sampler=sampler, config=config)


def _streaming(corpus: tuple[str, str], workers: int) -> StreamingDataLoader:
    data, tokenizer = corpus
    dataset = StreamingHuggingFaceDataset(data, "train", "text", 4, tokenizer)
    config = DataConfig(num_workers=workers, pin_memory=False)
    return StreamingDataLoader(dataset, batch_size=2, config=config)


def _loader(kind: str, workers: int, corpus: tuple[str, str]):
    return _stateful(workers) if kind == "stateful" else _streaming(corpus, workers)


def _workers(loader) -> list[int]:
    """The process ids of the workers of the loader's torch iterator; none without workers."""
    iterator = loader._dataloader._iterator
    return [] if iterator is None else [worker.pid for worker in iterator._workers]


def _take(batches, count: int) -> list:
    return [batch for _, batch in zip(range(count), batches, strict=False)]


def _for_loop(batches) -> list:
    taken = []
    for batch in batches:
        taken.append(batch)
    return taken


def _zip_to_the_end(batches) -> list:
    return [batch for batch, _ in zip(batches, itertools.count(), strict=False)]


IDIOMS = {
    "list(iter(loader))": list,
    "for batch in iter(loader)": _for_loop,
    "zip(iter(loader), ...)": _zip_to_the_end,
}


def _assert_same_batches(got: list, expected: list) -> None:
    assert len(got) == len(expected) > 0
    for have, want in zip(got, expected, strict=True):
        assert torch.equal(have["input_ids"], want["input_ids"])


@pytest.mark.parametrize("idiom", IDIOMS)
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("kind", KINDS)
def test_each_idiom_starts_one_pass_as_list_of_the_loader_does(
    corpus, torch_passes, kind, workers, idiom
):
    """From one seed, the idiom over ``iter(loader)`` and ``list(loader)`` run alike.

    Both draw the CPU RNG the same number of times, the workers the idiom's
    ``iter()`` started serve its whole pass, the pass starts one torch iterator,
    and both yield the same batches and leave the same state.
    """
    _skip_without_worker_sockets(workers)
    reference, loader = _loader(kind, workers, corpus), _loader(kind, workers, corpus)
    try:
        torch.manual_seed(0)
        expected = list(reference)
        expected_rng, expected_state = torch.random.get_rng_state(), reference.state_dict()
        torch_passes.clear()
        torch.manual_seed(0)
        batches = iter(loader)
        started = _workers(loader)
        got = IDIOMS[idiom](batches)
        got_rng, got_state = torch.random.get_rng_state(), loader.state_dict()
        serving = _workers(loader)
    finally:
        reference.close()
        loader.close()
    assert torch.equal(got_rng, expected_rng), "the idiom drew the CPU RNG another number of times"
    assert serving == started
    assert len(torch_passes) == 1
    assert got_state == expected_state
    _assert_same_batches(got, expected)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("kind", KINDS)
def test_an_idiom_that_stops_midway_saves_what_as_many_next_calls_save(
    corpus, torch_passes, kind, workers
):
    """``zip(range(3), iter(loader))`` leaves the loader as 3 ``next`` calls on ``iter(loader)``.

    The saved state holds the CPU RNG state its iterator drew the workers' base
    seed from, so it is the same only if the idiom started one iterator.
    """
    _skip_without_worker_sockets(workers)
    reference, loader = _loader(kind, workers, corpus), _loader(kind, workers, corpus)
    try:
        torch.manual_seed(0)
        batches = iter(reference)
        expected = [next(batches) for _ in range(3)]
        expected_rng, expected_state = torch.random.get_rng_state(), reference.state_dict()
        torch_passes.clear()
        torch.manual_seed(0)
        got = [batch for _, batch in zip(range(3), iter(loader), strict=False)]
        got_rng, got_state = torch.random.get_rng_state(), loader.state_dict()
    finally:
        reference.close()
        loader.close()
    assert torch.equal(got_rng, expected_rng), "the idiom drew the CPU RNG another number of times"
    assert got_state == expected_state
    assert len(torch_passes) == 1
    _assert_same_batches(got, expected)


@pytest.mark.parametrize("kind", KINDS)
def test_the_loaders_next_and_every_iterator_it_returned_go_on_with_its_one_pass(corpus, kind):
    """The loader holds one pass and its position.

    ``next(loader)`` and each iterator ``iter()`` returned take the pass's next
    batch, and a later ``iter()`` starts the pass again at the position reached.
    """
    reference, loader = _loader(kind, 0, corpus), _loader(kind, 0, corpus)
    try:
        expected = list(reference)[:6]
        first = iter(loader)
        got = [next(first), next(loader), next(first)]
        second = iter(loader)
        got += [next(second), next(first), next(loader)]
    finally:
        reference.close()
        loader.close()
    _assert_same_batches(got, expected)


def test_a_stateful_loaders_iterator_has_the_loaders_length_and_a_streams_has_none(corpus):
    """As for a ``DataLoader``'s iterator; ``iter()`` of either iterator returns it."""
    stateful, streaming = _stateful(0), _streaming(corpus, 0)
    batches, stream = iter(stateful), iter(streaming)

    assert iter(batches) is batches
    assert iter(stream) is stream
    assert len(batches) == len(stateful) == 8
    with pytest.raises(TypeError):
        len(stream)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("kind", KINDS)
def test_a_resume_through_the_idioms_goes_on_as_the_uninterrupted_pass(corpus, kind, workers):
    """Saved after ``zip(range(3), batches)``, a resume's ``list(iter(loader))`` finishes the pass.

    It yields what the uninterrupted run's ``list(batches)`` yields and leaves the
    CPU RNG where that run leaves it.
    """
    _skip_without_worker_sockets(workers)
    loaders = [_loader(kind, workers, corpus) for _ in range(3)]
    uninterrupted, saving, resumed = loaders
    try:
        torch.manual_seed(0)
        batches = iter(uninterrupted)
        _take(batches, 3)
        expected = list(batches)
        expected_rng = torch.random.get_rng_state()
        torch.manual_seed(0)
        _take(iter(saving), 3)
        rng, state = torch.random.get_rng_state(), saving.state_dict()
        saving.close()
        torch.random.set_rng_state(rng)
        resumed.load_state_dict(state)
        got = list(iter(resumed))
        got_rng = torch.random.get_rng_state()
    finally:
        for loader in loaders:
            loader.close()
    assert torch.equal(got_rng, expected_rng), "the resume left the CPU RNG elsewhere"
    _assert_same_batches(got, expected)


@pytest.mark.parametrize("kind", KINDS)
def test_a_process_that_holds_only_the_iterator_exits(corpus, tmp_path, kind):
    """At exit the loader still shuts down the workers of the iterator it returned.

    The script keeps the iterator and drops its own name for the loader, so only
    the iterator holds the loader when the process exits.
    """
    _skip_without_worker_sockets(2)
    script = tmp_path / "live_iterator.py"
    script.write_text(LIVE_ITERATOR_AT_EXIT)

    result = run_to_exit(script, kind, *corpus)

    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.splitlines()[-1:] == ["served a batch"]
