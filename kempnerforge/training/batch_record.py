"""A record of the data positions each training step consumed (``data.batch_record``).

With the setting on, rank 0 appends one JSON line per step of the training loop to
``batch_record.jsonl`` in ``checkpoint.dir``. A step's line holds the step count after it,
``tokens_seen``, and the data position before and after it: the epoch, and the samples of that
epoch's global order that all data-parallel ranks together had consumed. These are the
``epoch`` and ``global_position`` of ``StatefulDataLoader.state_dict``, the position a
checkpoint of the step saves. The loader counts a batch when a step takes it, so a batch that
its workers prefetched and no step took is not in the record. A step that runs into the next
epoch also lists where each epoch it finished ended (``epoch_ends``), and a step skipped for a
NaN or Inf loss or gradient norm, which took its batches all the same, is marked
``nan_skipped``. The step attempt whose NaN or Inf brings the run of them to
``train.nan_max_consecutive`` neither trains nor counts as a step, since the loop then rolls
back or stops, but it took its batches too: its ``nan_attempt`` line gives the step count it
was attempted at (``at_step``) and the positions before and after it, and is written before
the rollback or the stop.

The data order is deterministic: an epoch's global order follows from the sampler's seed, the
epoch and the dataset, and for a mixture from the weights it drew the epoch with, never from
the data-parallel size, so positions name samples. The samples of a step that stays in one
epoch are positions ``before`` to ``after`` of that epoch's order, which a
``DistributedSampler`` of one replica over a dataset of the recorded length, seed and epoch
yields in full. A mixture's weights change where a data phase starts, so the record writes
them as the ``MixtureSampler`` keeps them: each run's first line and each rollback line give
the probabilities its next pass draws with (``weights``) and the epoch's record so far, the
one a resume restored (``epoch_weights``, pairs of a position and the probabilities the epoch
draws with from it), and a step's line gives ``epoch_weights`` whenever the record of the epoch
its ``after`` position is in changed in the step: at the epoch's first pass, at a data phase
that reweights the mixture, and in a new epoch. A step that runs into the next epoch also
gives, for each epoch it finished, the record that epoch ended with (``ended_epoch_weights``,
one per entry of ``epoch_ends``), which its first pass may have changed, as when a data phase
reweights the mixture just before the epoch's last samples: the sampler drops an epoch's
record at the next epoch's first pass, so the loop's ``BatchStream`` hands it to the record
(``end_epoch``) as each epoch ends. Positions of a mixture name samples of the order those
weights give.

Every run appends to the file. Its first line opens the run's part of the record: ``start`` for
a run that loaded no checkpoint and ``resume`` for one that did, with the step, token count and
position it starts from, and for a resume the checkpoint and whether it was an exact resume
(an auto-resume, or a start from ``checkpoint.resume_path``) or a warm start
(``checkpoint.load_path``). The line also says what tells this
record from another run's: the data sources, sample count, seed and sampler, and the global
batch with the layout that makes it. A rollback to an earlier checkpoint after NaN steps writes
a ``rollback`` line. Lines after a ``resume`` or ``rollback`` line redo any steps that the lines
above it hold beyond the restored step, which a run that stopped past its last checkpoint wrote.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import IO, Any

from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.config.data import DataConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.data.dataloader import StatefulDataLoader
from kempnerforge.data.sampler import MixtureSampler
from kempnerforge.metrics.logger import get_logger
from kempnerforge.training.data_pipeline import DataPipeline

logger = get_logger(__name__)

BATCH_RECORD_FILE = "batch_record.jsonl"
"""The record's file name in ``checkpoint.dir``."""

_SOURCE_FIELDS = (
    "dataset_path",
    "file_pattern",
    "token_dtype",
    "tokenizer_path",
    "hf_dataset_name",
    "hf_dataset_config",
    "hf_dataset_split",
    "pack_sequences",
    "datasets",
    "mix_temperature",
)
_VIDEO_FIELDS = ("data_root", "dataset_type", "dataset_name", "split", "max_samples")


def check_batch_record(config: JobConfig, loader: Any) -> None:
    """Refuse ``data.batch_record`` on a run whose loader keeps no position to record.

    The record reads a ``StatefulDataLoader``, whose position counts samples of the epoch's
    global order, the same on every data-parallel rank. Every rank builds the same kind of
    loader from the config, so every rank raises together, with no collective.

    Raises:
        ValueError: ``data.batch_record`` is set and the run has no loader, as a run on random
            tokens has none, or another kind of loader, such as one a custom data pipeline
            builds.
    """
    if not config.data.batch_record or isinstance(loader, StatefulDataLoader):
        return
    has = (
        "no data loader, so it trains on random tokens"
        if loader is None
        else f"a {type(loader).__name__}"
    )
    raise ValueError(
        "data.batch_record = True records the position each step reaches in the epoch's "
        f"sample order, which a StatefulDataLoader keeps, but this run has {has}. Set "
        "data.batch_record = False, or train on a map-style dataset through a StatefulDataLoader, "
        "as data.dataset_path, data.datasets and data.hf_dataset_name without streaming build."
    )


def read_batch_record(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The lines of a batch record, in order, each parsed from its JSON.

    A line that does not parse, as a write that a kill cut short leaves, is skipped with a
    warning; the next run starts its own lines after it.
    """
    lines = []
    with open(path, encoding="utf-8") as f:
        for number, text in enumerate(f, start=1):
            try:
                lines.append(json.loads(text))
            except json.JSONDecodeError:
                logger.warning(f"Skipping line {number} of {path}, which is not whole JSON")
    return lines


def _sources(config: JobConfig) -> dict[str, Any]:
    """The settings that say what the run's samples are, by their config keys.

    Each ``[data]`` source setting that differs from its default, a ``datasets`` mixture as one
    table per source, and on a ``[video]`` run the dataset settings of ``[video]``.
    """
    defaults = DataConfig()
    sources: dict[str, Any] = {}
    for name in _SOURCE_FIELDS:
        value = getattr(config.data, name)
        if value == getattr(defaults, name):
            continue
        sources[f"data.{name}"] = (
            [asdict(source) for source in value] if name == "datasets" else value
        )
    if config.video is not None:
        for name in _VIDEO_FIELDS:
            sources[f"video.{name}"] = getattr(config.video, name)
    return sources


def _loader_state(loader: Any) -> dict[str, Any]:
    """A ``StatefulDataLoader``'s ``state_dict``, the state each line reads."""
    return loader.state_dict()


def _position(state: dict[str, Any]) -> dict[str, int]:
    """The position a ``StatefulDataLoader`` state records, as a checkpoint saves it: the epoch,
    and the samples of its global order consumed in it."""
    return {"epoch": state["epoch"], "position": state["global_position"]}


def _epoch_weights(state: dict[str, Any]) -> tuple[Any, list[Any]] | None:
    """The epoch a loader state's mixture sampler is in and its record of the weights it draws
    that epoch with (``epoch_weights``); None when the state holds none, as another sampler's,
    or a mixture's before the epoch's first pass, does."""
    sampler = state.get("sampler")
    if not isinstance(sampler, dict) or sampler.get("epoch_weights") is None:
        return None
    return sampler.get("epoch"), sampler["epoch_weights"]


def _mixture_weights(loader: StatefulDataLoader, state: dict[str, Any]) -> dict[str, Any]:
    """For a mixture, the weights that order its epoch: ``weights``, the probabilities the next
    pass draws with, and ``epoch_weights``, the epoch's record so far when the sampler holds
    one. Empty for another sampler."""
    if not isinstance(loader.sampler, MixtureSampler):
        return {}
    weights: dict[str, Any] = {"weights": loader.sampler.probabilities}
    record = _epoch_weights(state)
    if record is not None:
        weights["epoch_weights"] = record[1]
    return weights


def _identity(config: JobConfig, loader: StatefulDataLoader) -> dict[str, Any]:
    """What tells this run's record from another's: its data, global batch and layout."""
    state = loader.state_dict()
    dp_size = loader.sampler.num_replicas
    accum = config.train.grad_accum_steps
    return {
        "data": {
            "sources": _sources(config),
            "dataset": type(loader.dataset).__name__,
            "samples": state["dataset_length"],
            "sampler": type(loader.sampler).__name__,
            "seed": state["sampler"].get("seed"),
            "seq_len": config.train.seq_len,
            **_mixture_weights(loader, state),
        },
        "global_batch": dp_size * loader.batch_size * accum,
        "layout": {
            "dp_size": dp_size,
            "batch_size": loader.batch_size,
            "grad_accum_steps": accum,
        },
    }


def _epoch_ends(
    loader: StatefulDataLoader, before: dict[str, int], after: dict[str, int]
) -> list[int]:
    """Where each epoch a step finished ended: the first from ``before``, any others whole."""
    whole = loader.epoch_end(0)
    first = loader.epoch_end(before["position"])
    return [first] + [whole] * (after["epoch"] - before["epoch"] - 1)


def _open_for_append(path: Path) -> IO[str]:
    """Open ``path`` to append lines, line-buffered, creating it and its directory if needed.

    A last line that a kill cut short is ended first, so the next line starts on its own.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    with contextlib.suppress(FileNotFoundError), path.open("rb") as f:
        size = f.seek(0, os.SEEK_END)
        if size:
            f.seek(size - 1)
            torn = f.read(1) != b"\n"
    file = path.open("a", buffering=1, encoding="utf-8")
    if torn:
        file.write("\n")
    return file


class BatchRecord:
    """Rank 0's append-only record of the data positions each training step consumed.

    ``open_batch_record`` opens it and writes the line that opens the run's part of it.
    ``write_step`` writes a step's line once the step has taken its batches: the position
    before the step is where the record's previous line left the data, and the position after
    it is the loader's when the line is written, so the loop calls it before any later batch is
    taken. On a mixture the line also gives the sampler's ``epoch_weights`` when they differ
    from those the record last wrote, and on a step that ran into the next epoch the record
    each epoch it finished ended with, which ``end_epoch`` keeps as the epoch ends.
    ``write_nan_attempt`` writes the line of a step attempt that the loop rolls back or stops
    after, the same way. ``rollback`` writes the line of a rollback to an earlier checkpoint.
    The file is line-buffered, so each line reaches it whole as it is written.

    Rank 0 alone writes, so a write that fails during training does not raise: the other ranks
    would wait in the next collective for a rank 0 that had stopped. It logs an error and ends
    the record, and training goes on without it. A training loader swapped mid-run for one that
    is not a ``StatefulDataLoader`` ends the record the same way.

    Args:
        path: The record's file, appended to, and created with its directory if missing.
        pipeline: The run's data pipeline. Its loader, a ``StatefulDataLoader``, is read at
            every line; its position now is where the run starts.
    """

    def __init__(self, path: Path, pipeline: DataPipeline) -> None:
        self.path = path
        self._pipeline = pipeline
        state = _loader_state(pipeline.dataloader)
        self._position = _position(state)
        self._weights = _epoch_weights(state)
        self._ended: dict[int, list[Any]] = {}
        self._file: IO[str] | None = _open_for_append(path)

    @property
    def closed(self) -> bool:
        """Whether the record has ended: closed, or stopped after a failed write."""
        return self._file is None

    def open_run(
        self,
        config: JobConfig,
        step: int,
        tokens_seen: int,
        checkpoint: Path | None,
        exact: bool,
    ) -> None:
        """Write the line that opens this run's part of the record, at the position it starts.

        Raises:
            OSError: The line could not be written.
        """
        loader = self._loader()
        if loader is None or self._file is None:
            return
        line: dict[str, Any] = {"event": "start" if checkpoint is None else "resume"}
        if checkpoint is not None:
            line.update(checkpoint=str(checkpoint), exact=exact)
        line.update(step=step, tokens_seen=tokens_seen, position=self._position)
        line.update(_identity(config, loader))
        self._file.write(json.dumps(line) + "\n")

    def write_step(self, step: int, tokens_seen: int, *, nan_skipped: bool = False) -> None:
        """Write the line of the step that ends at ``step``, with the run's ``tokens_seen``.

        ``nan_skipped`` marks a step the loop skipped for a NaN or Inf loss or gradient norm.
        """
        line: dict[str, Any] = {"event": "step", "step": step, "tokens_seen": tokens_seen}
        self._write_taken(line, {"nan_skipped": True} if nan_skipped else {})

    def write_nan_attempt(self, at_step: int, tokens_seen: int) -> None:
        """Write the line of the step attempt at step ``at_step`` that the loop rolls back or stops
        after, with the run's ``tokens_seen``, before it does.

        Its NaN or Inf loss or gradient norm made the run of them reach
        ``train.nan_max_consecutive``, so it trains nothing and does not count as a step, but it
        took its batches, so the line gives the positions before and after them, as a step's
        line does.
        """
        line = {"event": "nan_attempt", "at_step": at_step, "tokens_seen": tokens_seen}
        self._write_taken(line, {})

    def end_epoch(self) -> None:
        """Keep the weights record a mixture's sampler holds for the epoch whose pass just ended.

        The loop's ``BatchStream`` calls it each time a pass of the training loader ends, before
        the next pass starts. Once the epoch has ended, the sampler holds the record that epoch
        ended with until the next epoch's first pass replaces it, so the record is kept here
        for the line of the step that ran into the next epoch (``ended_epoch_weights``). A pass
        that ended inside its epoch, as when the loader was closed, and another sampler's, keep
        nothing.
        """
        loader = self._loader()
        if loader is None or not isinstance(loader.sampler, MixtureSampler):
            return
        state = loader.state_dict()
        record = _epoch_weights(state)
        if record is not None and record[0] < state["epoch"]:
            self._ended[record[0]] = record[1]

    def _write_taken(self, line: dict[str, Any], tail: dict[str, Any]) -> None:
        """Write ``line`` with the positions before and after the batches it took, then ``tail``.

        Between them come ``epoch_ends`` when the batches ran into the next epoch, with, on a
        mixture, the record each epoch they finished ended with (``ended_epoch_weights``, as
        ``end_epoch`` kept it, None for an epoch whose end it did not see), and on a mixture
        the sampler's ``epoch_weights`` when they differ from those last written.
        """
        loader = self._loader()
        if loader is None:
            return
        state = loader.state_dict()
        before, after = self._position, _position(state)
        line.update(before=before, after=after)
        if after["epoch"] > before["epoch"]:
            line["epoch_ends"] = _epoch_ends(loader, before, after)
            if isinstance(loader.sampler, MixtureSampler):
                finished = range(before["epoch"], after["epoch"])
                line["ended_epoch_weights"] = [self._ended.get(epoch) for epoch in finished]
        self._ended = {}
        weights = _epoch_weights(state)
        if weights is not None and weights != self._weights:
            line["epoch_weights"] = weights[1]
        line.update(tail)
        self._write(line)
        self._position = after
        self._weights = weights or self._weights

    def rollback(self, at_step: int, step: int, tokens_seen: int, checkpoint: Path | None) -> None:
        """Write the line of a rollback, after step ``at_step``, to the checkpoint of ``step``.

        The position, and on a mixture the weights, are the loader's once the checkpoint has
        restored it and the data phase of ``step`` applies.
        """
        loader = self._loader()
        if loader is None:
            return
        state = loader.state_dict()
        position = _position(state)
        self._write(
            {
                "event": "rollback",
                "at_step": at_step,
                "checkpoint": None if checkpoint is None else str(checkpoint),
                "step": step,
                "tokens_seen": tokens_seen,
                "position": position,
                **_mixture_weights(loader, state),
            }
        )
        self._position = position
        self._weights = _epoch_weights(state)
        self._ended = {}

    def close(self) -> None:
        """Close the file; idempotent."""
        file, self._file = self._file, None
        if file is not None:
            with contextlib.suppress(OSError):
                file.close()

    def _loader(self) -> StatefulDataLoader | None:
        """The training loader, None once the record has ended or when it can no longer read it."""
        if self._file is None:
            return None
        loader = self._pipeline.dataloader
        if isinstance(loader, StatefulDataLoader):
            return loader
        self._stop(
            f"the training loader is now a {type(loader).__name__}, which keeps no position "
            "in the epoch's sample order"
        )
        return None

    def _write(self, line: dict[str, Any]) -> None:
        """Write ``line`` to the file; a write that fails ends the record.

        Its callers write only after ``_loader`` found the record open, so the file is set.
        """
        assert self._file is not None
        try:
            self._file.write(json.dumps(line) + "\n")
        except OSError as error:
            step = line.get("step", line.get("at_step"))
            self._stop(f"writing the line of step {step} failed: {error}")

    def _stop(self, reason: str) -> None:
        """End the record, logging why."""
        logger.error(
            f"The batch record {self.path} ends here, and training goes on without it: {reason}"
        )
        self.close()


def open_batch_record(
    config: JobConfig,
    pipeline: DataPipeline,
    checkpointer: CheckpointManager,
    *,
    rank: int,
    step: int,
    tokens_seen: int,
) -> BatchRecord | None:
    """Open the run's batch record on rank 0, and write the line that opens its part of it.

    Returns None with ``data.batch_record`` off, which costs nothing more, and on every rank
    but 0. Otherwise every rank first checks the run's loader (``check_batch_record``), and then
    agrees through ``checkpointer.agree`` that rank 0 opened the file and wrote the line, so a
    rank 0 that could not, as in a ``checkpoint.dir`` it cannot write to, fails the run on every
    rank before the first step. The line is ``resume`` when ``checkpointer`` loaded a
    checkpoint (``loaded_checkpoint``), exact when that load was an exact resume
    (``resumed_step``, or ``resumed_from`` for a start from ``checkpoint.resume_path``, which
    sets no ``resumed_step``), and ``start`` otherwise.

    Args:
        config: The job config; the record is ``batch_record.jsonl`` in ``checkpoint.dir``.
        pipeline: The run's data pipeline, whose loader the record reads at every step.
        checkpointer: The run's checkpoint manager, after any load.
        rank: This process's global rank.
        step: The step the run starts from.
        tokens_seen: The token count the run starts from.

    Raises:
        ValueError: On every rank, as ``check_batch_record`` raises.
        OSError: On rank 0, when the file could not be opened or written; every other rank
            raises ``RuntimeError`` naming rank 0.
    """
    if not config.data.batch_record:
        return None
    check_batch_record(config, pipeline.dataloader)
    record: BatchRecord | None = None
    error: OSError | None = None
    if rank == 0:
        try:
            record = BatchRecord(Path(config.checkpoint.dir) / BATCH_RECORD_FILE, pipeline)
            record.open_run(
                config,
                step,
                tokens_seen,
                checkpointer.loaded_checkpoint,
                checkpointer.resumed_step is not None or checkpointer.resumed_from is not None,
            )
        except OSError as e:
            if record is not None:
                record.close()
            record, error = None, e
    try:
        checkpointer.agree(error, "Opening the batch record")
    except BaseException:
        if record is not None:
            record.close()
        raise
    return record
