"""Compare two checkpoints entry by entry, however they were sharded.

``compare_checkpoints`` reads two ``step_N`` directories in one process, without a process
group, and compares:

- every DCP entry, by name: a tensor by shape, dtype and value, bitwise unless a tolerance is
  given, and any other value, such as an optimizer param group's settings, by equality;
- the train state in ``train_state.pt``: the step, ``tokens_seen``, the scheduler state, the
  data position in the epoch's sample order, and the run's other records;
- ``metadata.json``.

DCP keeps each tensor as the chunks the saving ranks held and reads it back whole, whatever
layout saved it, so a checkpoint saved on 2 ranks compares with one saved on 4. Entries are read
one at a time, so the process holds at most one tensor of each checkpoint, and a part of it at
a time while the two are compared. A checkpoint saved under pipeline parallelism keeps an index
per stage, and its entries go by ``pp<k>/`` and their name, so it compares with one of the same
pipeline degree only.

Some fields describe the layout or the run that saved a checkpoint rather than the state it
holds, and are listed as not compared, with whether they differ: each rank's RNG streams and
loader state (``rng`` and the per-rank envelope), the loader's batch size, batch count and base
seed state, the sampler's replica count and rank (except in a loader state saved before
``global_position`` was recorded, whose count and replica count are its position, see
``_per_rank_position``), the runs of the tracking backends, the
checkpoint a run started from with ``checkpoint.resume_path`` (``resumed_from``), and the
data-parallel size, ``batch_size`` and ``grad_accum_steps`` of the global batch record, which a
resume on another layout changes while ``global_batch_size`` stays.

``digest_checkpoint`` records a checkpoint as JSON: a SHA-256 digest of each tensor with its
shape and dtype, every other entry's value, the compared train state and ``metadata.json``
fields, and a digest of each field not compared. ``compare_checkpoints`` takes such a record in
place of either checkpoint and compares digests, so a checkpoint can be recorded once, before it
is changed or deleted, and compared later; a tolerance needs the tensors' values, so it needs
two checkpoints.

Reading a checkpoint unpickles its DCP index, its entries that are not tensors and its
``train_state.pt``, as a load does (see ``CheckpointManager``), so compare only checkpoints you
trust.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader
from torch.distributed.checkpoint.metadata import Metadata, TensorStorageMetadata

from kempnerforge.checkpoint.layout import (
    DCP_INDEX_FILE,
    METADATA_FILE,
    TRAIN_STATE_FILE,
    SavedLayout,
    saved_layout,
    stage_dirs,
)
from kempnerforge.checkpoint.manager import _load_train_state
from kempnerforge.checkpoint.state import PER_RANK_KEY

DIGEST_FORMAT = "kempnerforge.checkpoint_digest"
DIGEST_VERSION = 1

_CHUNK_ELEMENTS = 1 << 24
_SECTIONS = ("model", "optimizer", "other", "train_state", "metadata")
_RANK_STATE_KEYS = frozenset({"rng", PER_RANK_KEY})
_RUN_KEYS = frozenset({"wandb_run_id", "mlflow_run_id", "tracking", "resumed_from"})
_LOADER_LAYOUT_KEYS = frozenset({"batch_size", "batches_yielded", "base_seed_rng_state"})
_SAMPLER_LAYOUT_KEYS = frozenset({"num_replicas", "rank"})
_GLOBAL_BATCH_LAYOUT_KEYS = frozenset({"dp_size", "batch_size", "grad_accum_steps"})
_TORCH_DIST_WARNING = "torch.distributed is disabled, unavailable or uninitialized"


class CheckpointCompareError(ValueError):
    """A comparison that cannot run: a path that is no checkpoint or digest, or bad options."""


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def tensor_digest(tensor: torch.Tensor) -> dict[str, Any]:
    """``tensor``'s shape, dtype and the SHA-256 digest of its bytes in row-major order."""
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return {
        "shape": list(tensor.shape),
        "dtype": _dtype_name(tensor.dtype),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _canonical(value: Any) -> Any:
    """``value`` as JSON holds it and ``==`` compares it.

    Tuples become lists, mapping keys strings, NaN the string ``"nan"``, a tensor or NumPy array
    and a bytes value their digests, and any other object its ``repr``.
    """
    if isinstance(value, torch.Tensor):
        return {"tensor": tensor_digest(value)}
    if isinstance(value, np.ndarray):
        return {"array": [list(value.shape), str(value.dtype), _sha256(value.tobytes())]}
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": _sha256(bytes(value))}
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _value_digest(value: Any) -> str:
    """A digest of ``value``'s canonical form, to tell later whether it changed."""
    return _sha256(json.dumps(_canonical(value), sort_keys=True).encode())


def _flatten(value: Any, prefix: str, out: dict[str, Any]) -> None:
    """Put each leaf of the nested mapping ``value`` in ``out`` under its dotted path."""
    if isinstance(value, Mapping) and value:
        for key, item in value.items():
            _flatten(item, f"{prefix}.{key}", out)
    else:
        out[prefix] = _canonical(value)


def _split(
    mapping: Mapping[str, Any], layout_keys: frozenset[str], prefix: str
) -> tuple[dict[str, Any], dict[str, str]]:
    """``mapping`` without ``layout_keys``, and a digest of each of those it holds by path."""
    kept = {key: value for key, value in mapping.items() if key not in layout_keys}
    left = {
        f"{prefix}.{key}": _value_digest(value)
        for key, value in mapping.items()
        if key in layout_keys
    }
    return kept, left


def _data_position(state: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The saved data position a comparison checks, and a digest of each loader field it does not.

    A map-style loader's position, the epoch and ``global_position``, with the dataset length
    and the sampler's seed, order and weights, counts samples of the epoch's global order, the
    same on any layout. A stream's position is each data-parallel rank's epoch and batch count,
    which the per-rank envelope holds, so it is compared rank by rank with rank 0's stream. A
    map-style position saved before ``global_position`` was recorded counts one rank's part of
    the epoch, and is compared as ``_per_rank_position`` says.
    """
    loader = state["dataloader"]
    if not isinstance(loader, Mapping):
        return {"dataloader": loader}, {}
    prefix = "dataloader"
    kept, left = _split(loader, _LOADER_LAYOUT_KEYS, prefix)
    sampler = kept.get("sampler")
    if isinstance(sampler, Mapping):
        kept["sampler"], sampler_left = _split(sampler, _SAMPLER_LAYOUT_KEYS, f"{prefix}.sampler")
        left.update(sampler_left)
    if "stream" in loader:
        kept["batches_yielded"] = loader.get("batches_yielded")
        left.pop(f"{prefix}.batches_yielded", None)
        positions = _stream_positions(state.get(PER_RANK_KEY))
        if positions:
            kept["data_parallel_ranks"] = positions
    elif "global_position" not in loader:
        _per_rank_position(loader, kept, left, prefix)
    return {"dataloader": kept}, left


def _is_count(value: Any) -> bool:
    """Whether ``value`` is a whole number of zero or more, not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _per_rank_position(
    loader: Mapping[str, Any], kept: dict[str, Any], left: dict[str, str], prefix: str
) -> None:
    """Compare the position of a map-style loader state saved before ``global_position``.

    Such a state counts the part of the epoch one of ``num_replicas`` ranks consumed: a
    mixture's ``samples_consumed``, in the per-rank order of an earlier version, or
    ``batches_yielded``, in batches of the loader's ``batch_size``, which the oldest states do
    not record. ``StatefulDataLoader.load_state_dict`` resumes either at that count of this
    rank's order, so the count and the sampler's ``num_replicas`` are compared rather than
    listed: ``kept`` takes them from ``left``. Only ``batches_yielded`` with a ``batch_size``
    and a ``num_replicas`` gives the samples all ranks consumed, ``batches_yielded x
    batch_size x num_replicas``, which is compared as ``global_position``, as a newer state
    records it, so the same position saved on another layout matches; the three stay listed.
    """
    sampler = loader.get("sampler")
    replicas = sampler.get("num_replicas") if isinstance(sampler, Mapping) else None
    batches = loader.get("batches_yielded")
    in_batches = "samples_consumed" not in loader and "batches_yielded" in loader
    if in_batches and all(_is_count(v) for v in (batches, loader.get("batch_size"), replicas)):
        kept["global_position"] = batches * loader["batch_size"] * replicas
        return
    if in_batches:
        kept["batches_yielded"] = batches
        left.pop(f"{prefix}.batches_yielded", None)
    if isinstance(sampler, Mapping) and "num_replicas" in sampler:
        kept["sampler"]["num_replicas"] = replicas
        left.pop(f"{prefix}.sampler.num_replicas", None)


def _stream_positions(envelope: Any) -> dict[str, list[Any]]:
    """Each data-parallel rank's stream epoch and batch count, from the per-rank envelope."""
    ranks = envelope.get("ranks") if isinstance(envelope, Mapping) else None
    if not isinstance(ranks, Mapping):
        return {}
    positions: dict[str, list[Any]] = {}
    for entry in ranks.values():
        loader = entry.get("dataloader") if isinstance(entry, Mapping) else None
        if isinstance(loader, Mapping) and "data_parallel_rank" in loader:
            dp_rank = str(loader["data_parallel_rank"])
            positions[dp_rank] = [loader.get("epoch"), loader.get("batches_yielded")]
    return dict(sorted(positions.items(), key=lambda item: int(item[0])))


def train_state_view(state: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The train state fields a comparison checks, by dotted path, and the digests of the rest.

    Every field but those that describe the layout or the saving run is checked, each leaf of a
    nested record on its own: the step, ``tokens_seen``, the scheduler state, the data position
    (see ``_data_position``), and the run's other records, such as ``phase_idx``. The rest are
    each rank's RNG streams and loader state, the tracking run ids, the ``resumed_from``
    lineage, and the layout fields of the loader and of the global batch record.
    """
    compared: dict[str, Any] = {}
    left: dict[str, str] = {}
    for key, value in state.items():
        if key in _RANK_STATE_KEYS or key in _RUN_KEYS:
            left[key] = _value_digest(value)
            continue
        if key == "dataloader":
            position, loader_left = _data_position(state)
            _flatten(position["dataloader"], "dataloader", compared)
            left.update(loader_left)
            continue
        if key == "global_batch" and isinstance(value, Mapping):
            value, record_left = _split(value, _GLOBAL_BATCH_LAYOUT_KEYS, key)
            left.update(record_left)
        _flatten(value, key, compared)
    return compared, left


def metadata_view(meta: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The ``metadata.json`` fields a comparison checks, by dotted path, and digests of the rest.

    Not checked: the tracking runs, the ``resumed_from`` lineage, and the layout fields of the
    global batch record.
    """
    compared: dict[str, Any] = {}
    left: dict[str, str] = {}
    for key, value in meta.items():
        if key in _RUN_KEYS:
            left[key] = _value_digest(value)
            continue
        if key == "global_batch" and isinstance(value, Mapping):
            value, record_left = _split(value, _GLOBAL_BATCH_LAYOUT_KEYS, key)
            left.update(record_left)
        _flatten(value, key, compared)
    return compared, left


class _IndexReader(FileSystemReader):
    """A ``FileSystemReader`` that reads its directory's DCP index once and keeps it."""

    def __init__(self, path: Path) -> None:
        super().__init__(str(path))
        self._index: Metadata | None = None

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        if self._index is None:
            self._index = super().read_metadata(*args, **kwargs)
        return self._index


@dataclass
class _Entry:
    """A DCP entry: a tensor of ``shape`` and ``dtype``, or another value when ``shape`` is None."""

    shape: list[int] | None = None
    dtype: str | None = None

    def describe(self) -> str:
        if self.shape is None:
            return "a value that is not a tensor"
        return f"{self.dtype} {self.shape}"


class _Checkpoint:
    """A checkpoint step directory, its DCP entries read one at a time."""

    def __init__(self, path: Path) -> None:
        self.path = path
        layout = saved_layout(path)
        if layout is None:
            raise CheckpointCompareError(
                f"{path} holds no DCP index ({DCP_INDEX_FILE}), at its top or in pp<k>/ stage "
                "directories, so it is not a checkpoint step directory"
            )
        self.layout = layout
        self._entries: dict[str, tuple[_IndexReader, str, Any]] = {}
        for directory in [path] if layout.flat else stage_dirs(path, layout):
            if not (directory / DCP_INDEX_FILE).exists():
                raise CheckpointCompareError(
                    f"{directory} holds no DCP index ({DCP_INDEX_FILE}): the save of that stage "
                    "did not complete"
                )
            reader = _IndexReader(directory)
            prefix = "" if layout.flat else f"{directory.name}/"
            for key, meta in reader.read_metadata().state_dict_metadata.items():
                self._entries[prefix + key] = (reader, key, meta)
        self.train_state = self._read_train_state()
        self.metadata = self._read_metadata()

    def _read_train_state(self) -> Mapping[str, Any] | None:
        path = self.path / TRAIN_STATE_FILE
        if not path.exists():
            return None
        try:
            return _load_train_state(path)
        except PermissionError as error:
            raise CheckpointCompareError(str(error)) from error

    def _read_metadata(self) -> Mapping[str, Any] | None:
        path = self.path / METADATA_FILE
        if not path.exists():
            return None
        try:
            meta = json.loads(path.read_text())
        except ValueError as error:
            raise CheckpointCompareError(f"{path} is not valid JSON: {error}") from error
        if not isinstance(meta, dict):
            raise CheckpointCompareError(f"{path} holds {type(meta).__name__}, not an object")
        return meta

    def names(self) -> set[str]:
        return set(self._entries)

    def entry(self, name: str) -> _Entry:
        meta = self._entries[name][2]
        if isinstance(meta, TensorStorageMetadata):
            return _Entry(list(meta.size), _dtype_name(meta.properties.dtype))
        return _Entry()

    def read(self, name: str) -> Any:
        """The entry's value: a whole tensor, however the saving ranks sharded it, or an object."""
        reader, key, meta = self._entries[name]
        placeholder: Any = None
        if isinstance(meta, TensorStorageMetadata):
            placeholder = torch.empty(meta.size, dtype=meta.properties.dtype)
        state = {key: placeholder}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_TORCH_DIST_WARNING)
            dcp.load(state, storage_reader=reader, planner=DefaultLoadPlanner(), no_dist=True)
        return state[key]

    def sha256(self, name: str) -> str:
        return tensor_digest(self.read(name))["sha256"]

    def value(self, name: str) -> Any:
        return _canonical(self.read(name))

    def views(self) -> dict[str, tuple[dict[str, Any], dict[str, str]] | None]:
        return {
            "train_state": None if self.train_state is None else train_state_view(self.train_state),
            "metadata": None if self.metadata is None else metadata_view(self.metadata),
        }


class _Digest:
    """A checkpoint as ``digest_checkpoint`` recorded it."""

    def __init__(self, path: Path, record: Mapping[str, Any]) -> None:
        self.path = path
        self.layout = SavedLayout(int(record["layout"]["stages"]))
        self._entries: Mapping[str, Mapping[str, Any]] = record["entries"]
        self._views = {
            section: None
            if record[section] is None
            else (record[section], record[f"{section}_left"])
            for section in ("train_state", "metadata")
        }

    def names(self) -> set[str]:
        return set(self._entries)

    def entry(self, name: str) -> _Entry:
        entry = self._entries[name]
        if "sha256" in entry:
            return _Entry(list(entry["shape"]), entry["dtype"])
        return _Entry()

    def sha256(self, name: str) -> str:
        return self._entries[name]["sha256"]

    def value(self, name: str) -> Any:
        return self._entries[name]["value"]

    def views(self) -> dict[str, tuple[dict[str, Any], dict[str, str]] | None]:
        return dict(self._views)


def _open(path: str | Path) -> _Checkpoint | _Digest:
    """A checkpoint step directory, or a digest file ``digest_checkpoint`` wrote."""
    resolved = Path(path).resolve()
    if resolved.is_dir():
        return _Checkpoint(resolved)
    if not resolved.is_file():
        raise CheckpointCompareError(f"{path} does not exist")
    try:
        record = json.loads(resolved.read_text())
    except (UnicodeDecodeError, ValueError) as error:
        raise CheckpointCompareError(
            f"{path} is neither a checkpoint step directory nor a digest JSON file: {error}"
        ) from error
    if not isinstance(record, dict) or record.get("format") != DIGEST_FORMAT:
        raise CheckpointCompareError(
            f'{path} is a file but not a checkpoint digest: it has no "format": "{DIGEST_FORMAT}"'
        )
    if record.get("version") != DIGEST_VERSION:
        raise CheckpointCompareError(
            f"{path} is a digest of version {record.get('version')!r}, and this version reads "
            f"version {DIGEST_VERSION}"
        )
    return _Digest(resolved, record)


def digest_checkpoint(path: str | Path) -> dict[str, Any]:
    """A JSON record of the checkpoint at ``path`` that ``compare_checkpoints`` compares later.

    It holds each tensor entry's shape, dtype and the SHA-256 digest of its bytes, every other
    entry's value, the train state and ``metadata.json`` fields a comparison checks, and a
    digest of each field it lists without checking. Entries are read one at a time.

    Raises:
        CheckpointCompareError: ``path`` is not a checkpoint step directory.
    """
    resolved = Path(path).resolve()
    if not resolved.is_dir():
        raise CheckpointCompareError(f"{path} is not a checkpoint step directory")
    checkpoint = _Checkpoint(resolved)
    entries: dict[str, Any] = {}
    for name in sorted(checkpoint.names()):
        value = checkpoint.read(name)
        if isinstance(value, torch.Tensor):
            entries[name] = tensor_digest(value)
        else:
            entries[name] = {"value": _canonical(value)}
    record: dict[str, Any] = {
        "format": DIGEST_FORMAT,
        "version": DIGEST_VERSION,
        "path": str(resolved),
        "layout": {"stages": checkpoint.layout.stages},
        "entries": entries,
    }
    for section, view in checkpoint.views().items():
        record[section] = None if view is None else view[0]
        record[f"{section}_left"] = None if view is None else view[1]
    return record


@dataclass
class Comparison:
    """The outcome of ``compare_checkpoints``.

    ``differences`` holds one mapping per difference, with its ``key`` and ``kind``: ``value``,
    with ``differing`` of ``numel`` elements and ``max_abs_diff`` for a tensor, or the two
    values ``a`` and ``b``; ``digest``, a tensor whose digests differ where a side is a digest;
    ``shape``, ``dtype`` and ``type``; ``only_in_a`` and ``only_in_b``; and ``layout``, when
    the checkpoints have different pipeline layouts, whose entries are then not compared.
    ``compared`` counts what was compared: model tensors, optimizer entries, other DCP entries,
    train state fields and ``metadata.json`` fields. ``not_compared`` lists the fields that
    describe the layout or the saving run, each with whether it differs.
    """

    a: str
    b: str
    atol: float | None = None
    rtol: float | None = None
    compared: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_SECTIONS, 0))
    differences: list[dict[str, Any]] = field(default_factory=list)
    not_compared: list[dict[str, Any]] = field(default_factory=list)

    @property
    def match(self) -> bool:
        """Whether nothing compared differs."""
        return not self.differences

    def to_json(self) -> dict[str, Any]:
        """The comparison as JSON."""
        return {
            "a": self.a,
            "b": self.b,
            "match": self.match,
            "atol": self.atol,
            "rtol": self.rtol,
            "compared": dict(self.compared),
            "differences": list(self.differences),
            "not_compared": list(self.not_compared),
        }

    def report(self) -> str:
        """The comparison as text: each difference with its key, then a summary."""
        lines = [f"A: {self.a}", f"B: {self.b}"]
        lines += [_describe(difference) for difference in self.differences]
        changed = [entry["key"] for entry in self.not_compared if entry["differs"]]
        if changed:
            lines.append(
                "Not compared, as they describe the layout or the saving run, and differ: "
                + ", ".join(changed)
            )
        kinds = [difference["kind"] for difference in self.differences]
        only_a, only_b = kinds.count("only_in_a"), kinds.count("only_in_b")
        counts = self.compared
        lines.append(
            f"Compared {counts['model']} model tensors, {counts['optimizer']} optimizer entries, "
            f"{counts['other']} other entries, {counts['train_state']} train state fields and "
            f"{counts['metadata']} metadata.json fields: "
            f"{len(kinds) - only_a - only_b} differ, {only_a} only in A, {only_b} only in B."
        )
        lines.append("The checkpoints match." if self.match else "The checkpoints differ.")
        return "\n".join(lines)


def _short(value: Any) -> str:
    text = json.dumps(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _describe(difference: Mapping[str, Any]) -> str:
    """One difference as a line of the report."""
    key, kind = difference["key"], difference["kind"]
    if kind == "value" and "numel" in difference:
        return (
            f"{key}: {difference['differing']} of {difference['numel']} values differ, largest "
            f"absolute difference {difference['max_abs_diff']:.6g}"
        )
    if kind == "value":
        return f"{key}: {_short(difference['a'])} in A, {_short(difference['b'])} in B"
    if kind == "digest":
        return (
            f"{key}: the values differ (SHA-256 {difference['a'][:12]} in A, "
            f"{difference['b'][:12]} in B)"
        )
    if kind in ("shape", "dtype"):
        return f"{key}: {kind} {difference['a']} in A, {difference['b']} in B"
    if kind == "type":
        return f"{key}: {difference['a']} in A, {difference['b']} in B"
    if kind == "layout":
        return (
            f"layout: {difference['a']} in A, {difference['b']} in B, so their entries are not "
            "compared"
        )
    side = "A" if kind == "only_in_a" else "B"
    what = difference.get("what")
    return f"{key}: only in {side}" + (f" ({what})" if what else "")


def _section(name: str) -> str:
    """Which part of a checkpoint a DCP entry belongs to: model, optimizer or other."""
    key = name.split("/", 1)[-1]
    if key.startswith("model."):
        return "model"
    if key.startswith(("optimizer.", "optimizer_never_stepped.")):
        return "optimizer"
    return "other"


def _differing(
    x: torch.Tensor, y: torch.Tensor, atol: float | None, rtol: float | None
) -> torch.Tensor:
    """Which elements of the flat ``x`` and ``y`` differ: bitwise, or beyond the tolerance."""
    if (atol is None and rtol is None) or x.dtype == torch.bool:
        size = x.element_size()
        return (x.view(torch.uint8).view(-1, size) != y.view(torch.uint8).view(-1, size)).any(1)
    wide = torch.complex128 if x.is_complex() else torch.float64
    return ~torch.isclose(
        x.to(wide), y.to(wide), rtol=rtol or 0.0, atol=atol or 0.0, equal_nan=True
    )


def _largest_difference(x: torch.Tensor, y: torch.Tensor) -> float:
    """The largest absolute difference of the flat ``x`` and ``y``; NaN against NaN counts 0."""
    if x.dtype == torch.bool:
        return float((x != y).any())
    wide = torch.complex128 if x.is_complex() else torch.float64
    a, b = x.to(wide), y.to(wide)
    gap = (a - b).abs()
    gap = gap.masked_fill(a.isnan() & b.isnan(), 0.0)
    return float(gap.nan_to_num(nan=math.inf).max()) if gap.numel() else 0.0


def tensor_difference(
    x: torch.Tensor, y: torch.Tensor, atol: float | None = None, rtol: float | None = None
) -> dict[str, Any] | None:
    """How tensors of one shape and dtype differ, None when they match.

    Bitwise when neither ``atol`` nor ``rtol`` is given, so ``-0.0`` differs from ``0.0`` and
    one NaN from another of other bits. With either, element ``i`` matches when
    ``|x_i - y_i| <= atol + rtol * |y_i|``, NaN matching NaN, as ``torch.isclose`` decides in
    float64; a bool tensor is always compared bitwise. The elements are compared in chunks, so
    the work takes little memory beyond the two tensors.

    Returns:
        ``numel``, the elements that ``differing`` and the ``max_abs_diff`` over all of them,
        when any element differs.
    """
    flat_x, flat_y = x.contiguous().reshape(-1), y.contiguous().reshape(-1)
    numel = flat_x.numel()
    differing, largest = 0, 0.0
    for start in range(0, numel, _CHUNK_ELEMENTS):
        a = flat_x[start : start + _CHUNK_ELEMENTS]
        b = flat_y[start : start + _CHUNK_ELEMENTS]
        differing += int(_differing(a, b, atol, rtol).sum())
        largest = max(largest, _largest_difference(a, b))
    if not differing:
        return None
    return {"numel": numel, "differing": differing, "max_abs_diff": largest}


def _compare_entry(
    name: str,
    left: _Checkpoint | _Digest,
    right: _Checkpoint | _Digest,
    atol: float | None,
    rtol: float | None,
) -> dict[str, Any] | None:
    """How entry ``name`` differs between the two sides, None when it matches."""
    a, b = left.entry(name), right.entry(name)
    if (a.shape is None) != (b.shape is None):
        return {"key": name, "kind": "type", "a": a.describe(), "b": b.describe()}
    if a.shape is None:
        value_a, value_b = left.value(name), right.value(name)
        if value_a == value_b:
            return None
        return {"key": name, "kind": "value", "a": value_a, "b": value_b}
    if a.shape != b.shape:
        return {"key": name, "kind": "shape", "a": a.shape, "b": b.shape}
    if a.dtype != b.dtype:
        return {"key": name, "kind": "dtype", "a": a.dtype, "b": b.dtype}
    if isinstance(left, _Checkpoint) and isinstance(right, _Checkpoint):
        difference = tensor_difference(left.read(name), right.read(name), atol, rtol)
        return None if difference is None else {"key": name, "kind": "value", **difference}
    digest_a, digest_b = left.sha256(name), right.sha256(name)
    if digest_a == digest_b:
        return None
    return {"key": name, "kind": "digest", "a": digest_a, "b": digest_b}


def _compare_views(
    section: str,
    label: str,
    left: tuple[dict[str, Any], dict[str, str]] | None,
    right: tuple[dict[str, Any], dict[str, str]] | None,
    result: Comparison,
) -> None:
    """Compare one section's fields, by path, and list the fields it does not compare."""
    if left is None or right is None:
        if left is not right:
            kind = "only_in_a" if right is None else "only_in_b"
            result.differences.append({"key": label, "kind": kind})
        return
    (fields_a, left_a), (fields_b, left_b) = left, right
    for path in sorted(set(fields_a) | set(fields_b)):
        key = f"{section}.{path}"
        if path not in fields_b:
            result.differences.append({"key": key, "kind": "only_in_a"})
        elif path not in fields_a:
            result.differences.append({"key": key, "kind": "only_in_b"})
        else:
            result.compared[section] += 1
            if fields_a[path] != fields_b[path]:
                result.differences.append(
                    {"key": key, "kind": "value", "a": fields_a[path], "b": fields_b[path]}
                )
    for path in sorted(set(left_a) | set(left_b)):
        result.not_compared.append(
            {"key": f"{section}.{path}", "differs": left_a.get(path) != left_b.get(path)}
        )


def compare_checkpoints(
    a: str | Path, b: str | Path, *, atol: float | None = None, rtol: float | None = None
) -> Comparison:
    """Compare two checkpoints, each a ``step_N`` directory or a digest, entry by entry.

    Each DCP entry by name, read one at a time from each side, then the train state and the
    ``metadata.json`` fields (see the module docstring for what is compared and what is not).
    Two checkpoints of different pipeline layouts are reported as such, and their entries are
    not compared.

    Raises:
        CheckpointCompareError: A path is neither a checkpoint step directory nor a digest, a
            tolerance is negative, or a tolerance is given with a digest, which holds no
            values.
    """
    for name, tolerance in (("atol", atol), ("rtol", rtol)):
        if tolerance is not None and not tolerance >= 0:
            raise CheckpointCompareError(f"{name} must be a number >= 0, got {tolerance}")
    left, right = _open(a), _open(b)
    tolerant = atol is not None or rtol is not None
    if tolerant and (isinstance(left, _Digest) or isinstance(right, _Digest)):
        raise CheckpointCompareError(
            "atol and rtol compare the tensors' values, which a digest does not hold: compare two "
            "checkpoint step directories, or leave the tolerances out to compare digests"
        )
    result = Comparison(a=str(left.path), b=str(right.path), atol=atol, rtol=rtol)
    if left.layout.stages != right.layout.stages:
        result.differences.append(
            {
                "key": "layout",
                "kind": "layout",
                "a": left.layout.describe(),
                "b": right.layout.describe(),
            }
        )
    else:
        names_a, names_b = left.names(), right.names()
        for name in sorted(names_a | names_b):
            if name not in names_b:
                what = left.entry(name).describe()
                result.differences.append({"key": name, "kind": "only_in_a", "what": what})
                continue
            if name not in names_a:
                what = right.entry(name).describe()
                result.differences.append({"key": name, "kind": "only_in_b", "what": what})
                continue
            result.compared[_section(name)] += 1
            difference = _compare_entry(name, left, right, atol, rtol)
            if difference is not None:
                result.differences.append(difference)
    views_a, views_b = left.views(), right.views()
    for section, label in (("train_state", TRAIN_STATE_FILE), ("metadata", METADATA_FILE)):
        _compare_views(section, label, views_a[section], views_b[section], result)
    return result
