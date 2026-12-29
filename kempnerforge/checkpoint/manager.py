"""Checkpoint manager for distributed checkpointing.

Uses PyTorch Distributed Checkpoint (DCP) for model and optimizer state,
which supports automatic resharding: a checkpoint saved on N GPUs loads on M,
under another ``dp_shard``, ``dp_replicate`` (HSDP), ``tp`` or ``ep`` layout,
with the model and optimizer state as saved. A stage checkpoint loads only at
the pipeline degree it was saved with (see ``SavedLayout``), and a checkpoint
of an MoE model only into the expert layout, packed or not, that saved it (see
``check_saved_experts``).

Non-distributed state (scheduler, dataloader, training meta, RNG) is saved
separately as a torch file written by rank 0 and broadcast from rank 0 on
load. Scheduler and training meta restore from that single copy on every
rank. Dataloader and RNG state are per-rank: every rank's payload is gathered
into a versioned envelope at save time, and on an exact resume
(``load(exact_resume=True)``) each rank restores its own entry from the
broadcast (see ``kempnerforge.checkpoint.state``). Any other load (a
``load_path`` warm start, evaluation) restores rank 0's single copy on every
rank. A weights-only warm start (``exclude_keys=["optimizer", "train_state"]``)
reads no ``train_state.pt``, so it restores neither and checks no topology.

Resharding model and optimizer state is therefore free, but an exact resume
is not: a rank's RNG streams, and a loader cursor kept per rank, are valid
only on the world size and data-parallel layout that saved them, so an exact
resume under a changed topology raises on every rank. Setting
``checkpoint.ignore_rank_state_mismatch`` resumes it anyway: step, model,
optimizer and scheduler resume onto the new topology, no rank restores saved
RNG state (``rng_state_dropped``), so the run seeds the random streams anew
from ``train.seed`` and the resumed step (``reseed_dropped_rng_state``), and
the saved data position carries over where every rank's loader can place it
on the new layout. Where one cannot, every rank refuses the resume, unless
``checkpoint.allow_data_restart`` lets every rank start the data at its first
sample. That position is the one the saved rank 0 reached, which a
``StatefulDataLoader`` counts across all data-parallel ranks,
or for a stream on the saved data-parallel size the one each data-parallel
rank saved for its own part. The flag covers that change alone: an envelope
that is malformed, such as one whose RNG capture for some rank its restore
would refuse, incomplete or of a newer schema version is refused on every
rank, with the flag or without. A checkpoint saved before per-rank state was
recorded cannot show whether the topology changed, so under the flag it
resumes as if it had. Every rank restores its own part of the train state and
its loader's position, and the ranks agree that each restore succeeded, so a
restore that fails on one rank stops every rank together.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import pickle
import re
import shutil
import socket
import stat
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Collection, Container, Iterable, Iterator, Mapping, Sequence
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import IO, Any, Protocol, TypeGuard, cast

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import _CHECKPOINT_PREFIX
from torch.distributed.checkpoint import DefaultLoadPlanner, DefaultSavePlanner
from torch.distributed.checkpoint._nested_dict import flatten_state_dict
from torch.distributed.checkpoint._traverse import traverse_state_dict_v_2_3
from torch.distributed.checkpoint.metadata import STATE_DICT_TYPE, Metadata, TensorStorageMetadata
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

from kempnerforge.checkpoint.async_save import AsyncCheckpointer
from kempnerforge.checkpoint.expert_layout import (
    ExpertLayout,
    check_saved_experts,
    expert_layout,
    moe_layers,
    state_dict_name,
)
from kempnerforge.checkpoint.layout import (
    METADATA_FILE,
    PP_DEGREE_KEY,
    TRAIN_STATE_FILE,
    SavedLayout,
    _holds_optimizer,
    _incomplete_reason,
    is_complete_checkpoint,
    saved_layout,
    stage_dir,
)
from kempnerforge.checkpoint.ownership import claim_checkpoint_dir, release_checkpoint_dir
from kempnerforge.checkpoint.state import (
    PER_RANK_KEY,
    RankStateMismatchError,
    build_per_rank_envelope,
    build_train_state,
    capture_rank_state,
    cuda_rng_problem,
    dp_coordinates,
    restore_train_state,
    saved_data_position,
    select_rank_state,
)
from kempnerforge.config.checkpoint import is_weights_only, validate_exclude_keys
from kempnerforge.config.optimizer import WEIGHT_DECAY_SCOPES, checked_lr_multipliers
from kempnerforge.config.schema import AsyncCheckpointMode, CheckpointConfig
from kempnerforge.data.dataloader import (
    DataPositionError,
    StatefulDataLoader,
    StreamingDataLoader,
)
from kempnerforge.distributed.setup import reseed_for_resumed_step
from kempnerforge.distributed.utils import agree_across_ranks, any_rank, run_keeping_own_error

logger = logging.getLogger(__name__)

_TRAIN_STATE_FILE = TRAIN_STATE_FILE
_METADATA_FILE = METADATA_FILE
_OPTIM_STATE_PREFIX = "optimizer.state."
_OPTIM_PARAM_GROUPS_PREFIX = "optimizer.param_groups."
_NEVER_STEPPED_KEY = "optimizer_never_stepped"
_NEVER_STEPPED_PREFIX = f"{_NEVER_STEPPED_KEY}."
_OPTIM_PREFIX = "optimizer."
_MODEL_PREFIX = "model."
_RESUMED_FROM_KEY = "resumed_from"
_UNRECORDED_WEIGHT_DECAY_SCOPE = "exclude_norms_and_biases"
_TRANSIENT_REMOVE_ERRNOS = frozenset({errno.ENOTEMPTY, errno.EBUSY, errno.ENOENT})
_REMOVE_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4)
TrackingSource = Callable[[], list[dict[str, str]]]
CheckpointRecord = Callable[[str, dict[str, str]], None]
_MetadataOutcome = tuple[dict[str, Any] | None, str | None]
_FreezeExpectation = list[dict[str, Any]] | Callable[[int], list[dict[str, Any]]]


class CheckpointRegistrar(Protocol):
    """Records checkpoints with the logging backends, which this module never imports."""

    def checkpoint_fields(self, step: int) -> dict[str, dict[str, str]]:
        """Fields each backend adds to its record of the checkpoint saved at ``step``, by backend.

        Called on rank 0 inside ``save()``, so it must answer from what it holds, never a server.
        """
        ...

    def register_checkpoint(self, step: int, directory: Path, record: CheckpointRecord) -> None:
        """Register the checkpoint at ``directory`` once ``latest`` points at it.

        Called on rank 0 when the checkpoint is committed, so it must not block. ``record`` adds
        fields to a backend's record in that checkpoint's ``metadata.json``, from any thread, later.
        """
        ...


def _saved_optimizer_param_groups(saved_keys: Iterable[str]) -> int:
    """Count the optimizer param groups among a DCP checkpoint's keys."""
    return len(
        {
            key.removeprefix(_OPTIM_PARAM_GROUPS_PREFIX).split(".", 1)[0]
            for key in saved_keys
            if key.startswith(_OPTIM_PARAM_GROUPS_PREFIX)
        }
    )


def derived_buffer_owners(model: torch.nn.Module) -> dict[str, tuple[torch.nn.Module, str]]:
    """Map the state-dict key of each buffer a module lists in ``derived_buffers`` to its owner.

    A module lists there the buffers it gained after its checkpoints were first written
    and derives from its other state when a load lacks them, as the sigmoid router does
    for its FP32 masters. Each key maps to the module and the buffer's name; a buffer
    another module holds under the same name is not one of them. The keys are named as
    ``get_model_state_dict`` names them (see ``state_dict_name``).
    """
    owners: dict[str, tuple[torch.nn.Module, str]] = {}
    for name, module in model.named_modules():
        prefix = state_dict_name(name)
        for buffer in getattr(module, "derived_buffers", ()):
            owners[f"{prefix}.{buffer}" if prefix else buffer] = (module, buffer)
    return owners


def drop_derived_model_keys(
    model_state: dict[str, Any], model: torch.nn.Module, saved_keys: Container[str]
) -> dict[str, Any]:
    """Take out of a load template the derived buffers its checkpoint predates.

    Only the buffers ``derived_buffer_owners`` maps are taken out, and only those the
    checkpoint, whose keys prefix the model's with ``model.``, lacks; any other key a
    checkpoint lacks still fails the load. Returns the entries taken out. Put back after
    the read, they let the strict ``set_model_state_dict`` find every key, under
    ``torch.compile`` too, and ``derive_buffers`` then recomputes them from the loaded
    state.
    """
    owners = derived_buffer_owners(model)
    return {
        key: model_state.pop(key)
        for key in list(model_state)
        if key in owners and f"model.{key}" not in saved_keys
    }


def derive_buffers(model: torch.nn.Module, keys: Iterable[str]) -> None:
    """Have the owner of each derived buffer at ``keys`` recompute it from its loaded state.

    Only those buffers are derived; every other entry keeps the value loaded. Deriving
    may gather a parameter that FSDP2 shards, so every rank calls this with the same keys.

    Raises:
        TypeError: A module lists ``derived_buffers`` but has no ``derive_buffers``.
    """
    owners = derived_buffer_owners(model)
    wanted: dict[torch.nn.Module, list[str]] = {}
    for key in keys:
        module, name = owners[key]
        wanted.setdefault(module, []).append(name)
    for module, names in wanted.items():
        derive = getattr(module, "derive_buffers", None)
        if derive is None:
            raise TypeError(
                f"{type(module).__name__} lists derived_buffers but has no derive_buffers"
            )
        derive(names)


def _saved_inner_groups(
    saved_keys: Iterable[str],
    outer: torch.optim.Optimizer,
    inner: Sequence[torch.optim.Optimizer],
) -> bool:
    """Whether a checkpoint's optimizer param groups include groups of ``inner``.

    ``outer`` is the optimizer that wraps ``inner``, such as Muon around its AdamW fallback.
    A group of ``inner`` shows by a setting that no group of ``outer`` has, such as AdamW's
    ``betas``, so the count of saved groups alone does not decide it: ``outer`` can have as
    many groups as the checkpoint holds of both.

    Args:
        saved_keys: The keys the checkpoint's DCP index lists.
        outer: The optimizer that wraps ``inner``.
        inner: The optimizers ``outer`` wraps.

    Returns:
        True when a saved group holds a setting only ``inner``'s groups have.
    """
    own = {key for group in outer.param_groups for key in group}
    theirs = {key for opt in inner for group in opt.param_groups for key in group} - own
    for key in saved_keys:
        if not key.startswith(_OPTIM_PARAM_GROUPS_PREFIX):
            continue
        parts = key.removeprefix(_OPTIM_PARAM_GROUPS_PREFIX).split(".")
        if len(parts) > 1 and parts[1] in theirs:
            return True
    return False


def _drop_legacy_group_keys(
    optim_state: dict[str, Any],
    owners: Sequence[torch.optim.Optimizer],
    saved_keys: Container[str],
) -> dict[str, Any]:
    """Drop from a load template the param-group keys its checkpoint predates.

    An optimizer lists in ``LEGACY_GROUP_DEFAULTS`` the keys its param groups gained
    after its checkpoints were first written, and fills each one in when it loads a
    group without it. Only those keys are dropped, and only from the groups whose
    saved copy lacks them; any other key a checkpoint lacks still fails the load.

    Args:
        optim_state: The load template; its ``param_groups`` lose the dropped keys.
        owners: The optimizer of each template group, in order.
        saved_keys: The keys the checkpoint's DCP index lists.

    Returns:
        The dropped keys with the values they resume with.
    """
    dropped: dict[str, Any] = {}
    for index, (group, owner) in enumerate(zip(optim_state["param_groups"], owners, strict=True)):
        for key, value in getattr(owner, "LEGACY_GROUP_DEFAULTS", {}).items():
            if key in group and f"{_OPTIM_PARAM_GROUPS_PREFIX}{index}.{key}" not in saved_keys:
                del group[key]
                dropped[key] = value
    return dropped


def _take_groups_the_save_lacks(
    optim_state: dict[str, Any],
    owners: list[torch.optim.Optimizer],
    fixed: torch.optim.Optimizer | None,
    left_out: set[str],
    saved_groups: int,
) -> list[tuple[int, dict[str, Any]]] | None:
    """Take out of a load template the param groups that hold only parameters the save left out.

    An optimizer that keeps no empty param group, such as Muon's inner AdamW, saved no group
    for them, and neither does one whose groups follow the trainable modules, as under
    ``optimizer.lr_multipliers``, so the template has more groups than the checkpoint; without
    them, the template groups line up with the saved ones by position. Each taken group leaves
    ``owners`` too.

    Args:
        optim_state: The load template; its ``param_groups`` lose the taken groups.
        owners: The optimizer of each template group, kept in step with ``optim_state``.
        fixed: The optimizer none of whose groups may be taken, or None. It is the one the LR
            scheduler drives when the scheduler is not a ``LambdaLR``, whose saved per-group
            state is restored by position instead of laid out for the groups the optimizer
            has (see ``restore_train_state``).
        left_out: The parameters with neither saved state nor a never-stepped record.
        saved_groups: The number of param groups the checkpoint's index lists, 0 when it
            stores the optimizer as one opaque entry; nothing is taken then.

    Returns:
        The index and the group of each taken group, in ascending order of index. None, with
        nothing taken, when the checkpoint holds fewer groups than the template and taking
        the groups of ``left_out`` does not leave as many, or takes a group of ``fixed``.
    """
    groups = optim_state["param_groups"]
    if not saved_groups or len(groups) <= saved_groups:
        return []
    taken = [i for i, g in enumerate(groups) if g["params"] and set(g["params"]) <= left_out]
    if len(groups) - len(taken) != saved_groups or any(owners[i] is fixed for i in taken):
        return None
    for i in reversed(taken):
        del owners[i]
    return [(i, groups.pop(i)) for i in reversed(taken)][::-1]


def _rate_taken_groups(optimizer: torch.optim.Optimizer, scheduler: Any, taken: list[int]) -> None:
    """Give the param groups a load took out the rate the restored schedule runs them at.

    A taken group comes back with the rate ``optimizer`` was built at, while a saved group
    comes back with the rate of its save, which the schedule set and an active phase's
    ``lr_scale`` scaled. Each taken group gets the rate a ``LambdaLR`` sets, its restored base
    rate times its lambda at the restored step, scaled as the first saved group with a
    nonzero rate is. Nothing changes for a scheduler without per-group lambdas.

    Args:
        optimizer: The optimizer ``scheduler`` drives.
        scheduler: The LR scheduler, its state restored.
        taken: The indices of the taken groups among ``optimizer``'s param groups.

    Raises:
        ValueError: ``scheduler`` holds other than one base rate and one lambda per param
            group of ``optimizer``, as a restored ``LambdaLR`` always does.
    """
    groups = optimizer.param_groups
    base_lrs = getattr(scheduler, "base_lrs", None)
    lambdas = getattr(scheduler, "lr_lambdas", None)
    if not (isinstance(base_lrs, list) and isinstance(lambdas, list)):
        return
    epoch = scheduler.last_epoch
    rates = [base * fn(epoch) for _, base, fn in zip(groups, base_lrs, lambdas, strict=True)]
    saved = next((i for i, rate in enumerate(rates) if i not in taken and rate), None)
    scale = groups[saved]["lr"] / rates[saved] if saved is not None else 1.0
    for i in taken:
        groups[i]["lr"] = rates[i] * scale


def _intersect_freeze_meta_by_module(
    saved: list[dict[str, Any]],
    expected: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter both freeze-metadata lists to the intersection of module keys.

    Used at checkpoint load time to make cross-arch resumes work cleanly:
    a Joint-Decoder checkpoint's ``vlm_freeze`` has only
    ``vision_encoder``; a Cross-Attention config's expected metadata has
    ``vision_encoder`` + ``cross_attention`` (auto-default in
    ``CrossAttentionConfig.module_patterns``). Loading JD into CA: the
    ``cross_attention`` entry is in ``expected`` but not in ``saved``,
    so it gets dropped from ``expected``; the remaining
    ``vision_encoder`` entries compare cleanly.

    Real semantic mismatches on shared keys are preserved. If both
    sides have ``vision_encoder`` but with different ``frozen`` values,
    the filtered lists differ and the caller raises.

    The lists are already canonicalized (sorted, deduped) by
    ``canonical_freeze_meta``, so the filter preserves canonical order.
    """
    saved_keys = {e["module"] for e in saved}
    expected_keys = {e["module"] for e in expected}
    shared = saved_keys & expected_keys
    return (
        [e for e in saved if e["module"] in shared],
        [e for e in expected if e["module"] in shared],
    )


def _never_stepped_record(optim_state: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Record the parameters the optimizer holds without any state.

    An optimizer keeps state only for parameters that have received a gradient,
    and a checkpoint stores only what it keeps. A missing state and a state that
    never existed look the same once the optimizer is gone, so the save writes
    the distinction down while it still has it: one entry per parameter the
    param groups list and the state omits. The entries are tensors so that they
    stay separate keys in the checkpoint's own index, which is all the load
    reads; the value itself is never loaded.
    """
    state = optim_state["state"]
    return {
        fqn: torch.zeros((), dtype=torch.bool)
        for group in optim_state["param_groups"]
        for fqn in group["params"]
        if not state.get(fqn)
    }


def _params_recorded_never_stepped(fqns: set[str], saved_keys: Iterable[str]) -> set[str]:
    """Return the parameters in ``fqns`` the save recorded as holding no state.

    A record entry names one whole parameter, so the name is the rest of its
    key. A parameter whose state is simply absent is not recorded and stays in
    the load, which then fails on it, and a recorded parameter that also has
    saved state makes the two disagree, so the load fails rather than drop the
    state it does have. Each state key counts toward the longest parameter name
    it starts with, so a state of any layout marks its parameter.
    """
    recorded: set[str] = set()
    with_state: set[str] = set()
    for key in saved_keys:
        if key.startswith(_NEVER_STEPPED_PREFIX):
            recorded.add(key.removeprefix(_NEVER_STEPPED_PREFIX))
        elif key.startswith(_OPTIM_STATE_PREFIX):
            name = key.removeprefix(_OPTIM_STATE_PREFIX)
            while name and name not in fqns:
                name = name.rpartition(".")[0]
            with_state.add(name)
    recorded &= fqns
    contradicted = sorted(recorded & with_state)
    if contradicted:
        raise ValueError(
            f"{len(contradicted)} parameters are recorded as never stepped but have saved "
            f"optimizer state: {contradicted[:8]}"
        )
    return recorded


def _weights_route(ckpt_dir: Path) -> str:
    """How to carry the weights of a stage checkpoint into a run of another layout."""
    return (
        f"To carry its weights over, export them with scripts/convert_checkpoint.py dcp-to-hf "
        f"--dcp-dir {ckpt_dir} --dtype float32, which assembles every stage, import the export "
        f"with hf-to-dcp, which writes a checkpoint saved without pipeline parallelism, and set "
        f"checkpoint.load_path to that: a run at any pipeline degree, or none, starts from its "
        f"weights with a fresh optimizer, at step 0."
    )


def _dcp_keys(dcp_dir: Path) -> dict[str, Any]:
    """Return the keys the DCP index in ``dcp_dir`` lists, each with its storage metadata."""
    return dcp.FileSystemReader(str(dcp_dir)).read_metadata().state_dict_metadata


def _flat_as_planned(state: STATE_DICT_TYPE, index: Callable[[], Iterable[str]]) -> dict[str, Any]:
    """``state`` keyed as DCP's load planner reads it from the DCP index ``index`` returns.

    ``DefaultLoadPlanner`` reads the whole state in the key layout DCP has flattened nested
    entries to since torch 2.4, or, when the index holds a key that only the layout of torch
    2.3 and earlier gives the state, in that layout, which keeps each nested entry that holds
    no tensor whole. ``index`` is called only when that older layout gives the state a key the
    current one does not.

    Raises:
        ValueError: The state flattens to the same key twice in the current layout.
    """
    current, _ = flatten_state_dict(state)
    earlier: dict[str, Any] = {}

    def keep(path: tuple[str | int, ...], value: Any) -> None:
        earlier.setdefault(".".join(map(str, path)), value)

    traverse_state_dict_v_2_3(state, keep)
    only_earlier = earlier.keys() - current.keys()
    if only_earlier and not only_earlier.isdisjoint(index()):
        return earlier
    return current


def _held_model_entries(
    state: STATE_DICT_TYPE, every_rank: Iterable[str], index: Callable[[], Iterable[str]]
) -> dict[str, tuple[int, ...] | None]:
    """The entries a load reads into the model, keyed as DCP's load planner reads them.

    ``state`` is the whole state the load reads, its ``"model"`` entry and any other, which
    the planner keys in one layout, picked against the DCP index ``index`` returns (see
    ``_flat_as_planned``). Each entry of the model is listed under its key with its global
    shape, None for one that is not a tensor, and so is each name in ``every_rank``.

    Raises:
        ValueError: The state flattens to the same key twice.
    """
    held: dict[str, tuple[int, ...] | None] = {}
    for key, value in _flat_as_planned(state, index).items():
        if key.startswith(_MODEL_PREFIX):
            held[key] = tuple(value.shape) if isinstance(value, torch.Tensor) else None
    for name in every_rank:
        held.setdefault(f"{_MODEL_PREFIX}{name}", None)
    return held


def _model_misfit(
    held: Mapping[str, tuple[int, ...] | None], saved: Mapping[str, Any]
) -> tuple[list[str], list[str], list[str]]:
    """Compare the model entries a load reads from a DCP index with what the index holds.

    ``held`` maps the key DCP's load planner reads each entry under to its global shape, None
    for an entry that is not a tensor (see ``_held_model_entries``); ``saved`` is the index's
    ``state_dict_metadata``.

    Returns:
        The model keys of the index that no held entry takes, sorted; a description of each
        held tensor the index holds at another size, in key order; and the keys of the held
        tensors the index does not hold, sorted.
    """
    extra = sorted(key for key in saved if key.startswith(_MODEL_PREFIX) and key not in held)
    resized = []
    missing = []
    for key, shape in sorted(held.items()):
        if shape is None:
            continue
        if key not in saved:
            missing.append(key)
            continue
        meta = saved[key]
        if isinstance(meta, TensorStorageMetadata) and tuple(meta.size) != shape:
            resized.append(f"{key} (saved {list(meta.size)}, this run {list(shape)})")
    return extra, resized, missing


def _misfit_message(
    where: Path,
    extra: Sequence[str],
    resized: Sequence[str],
    missing: Sequence[str],
    offer_override: bool,
) -> str:
    """Why the DCP index in ``where`` does not fit the model a load would read into it.

    ``offer_override`` names ``checkpoint.ignore_extra_model_tensors`` as the way to load the
    tensors the model shares with the checkpoint, for a load whose indexes hold every tensor
    it reads, each at its size.
    """
    found = []
    if extra:
        found.append(
            f"{len(extra)} model tensors this run's model does not have, such as {list(extra[:5])}"
        )
    if resized:
        examples = ", ".join(resized[:5])
        found.append(f"{len(resized)} model tensors of another size, such as {examples}")
    clauses = [f"holds {' and '.join(found)}"] if found else []
    if missing:
        clauses.append(
            f"lacks {len(missing)} model tensors this run loads, such as {list(missing[:5])}"
        )
    route = ""
    if offer_override:
        route = (
            ", or, to start this model from the tensors it shares with the checkpoint and leave "
            "the others unread, set checkpoint.ignore_extra_model_tensors = true"
        )
    return (
        f"{where} {' and '.join(clauses)}, so it was saved from another model than this run "
        "builds (another model config, plugins list or component), and nothing is loaded. Resume "
        f"or warm start it with the model it was saved from{route}."
    )


def _read_metadata(ckpt_dir: Path) -> dict[str, Any]:
    """Return the JSON object a checkpoint's ``metadata.json`` holds.

    Raises:
        ValueError: ``metadata.json`` is absent or cannot be read, or does not hold a JSON
            object.
    """
    metadata_path = ckpt_dir / _METADATA_FILE
    if not metadata_path.exists():
        raise ValueError(f"{ckpt_dir} has no {_METADATA_FILE}")
    try:
        meta = json.loads(metadata_path.read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read {metadata_path}: {e}") from e
    if not isinstance(meta, dict):
        raise ValueError(f"{metadata_path} does not hold a JSON object")
    return meta


def _metadata_outcome(ckpt_dir: Path) -> _MetadataOutcome:
    """A read of a checkpoint's ``metadata.json``: the JSON object it holds, or why there is
    none, as ``(None, reason)``, the file being absent, unreadable or not a JSON object."""
    try:
        return _read_metadata(ckpt_dir), None
    except ValueError as e:
        return None, str(e)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _recorded_weight_decay_scope(meta: Mapping[str, Any], metadata_path: Path) -> str:
    """Return the weight-decay scope a checkpoint's metadata ``meta`` records.

    A checkpoint whose metadata lacks the field was written under ``"exclude_norms_and_biases"``,
    the only grouping that existed before the scope was recorded.

    Raises:
        ValueError: ``meta`` records a scope outside ``WEIGHT_DECAY_SCOPES``.
    """
    scope = meta.get("weight_decay_scope", _UNRECORDED_WEIGHT_DECAY_SCOPE)
    if scope not in WEIGHT_DECAY_SCOPES:
        raise ValueError(
            f"{metadata_path} records weight_decay_scope={scope!r}, which is not one of "
            f"{WEIGHT_DECAY_SCOPES}"
        )
    return scope


def _recorded_step(meta: Mapping[str, Any]) -> int | None:
    """The step a checkpoint's metadata ``meta`` records, None unless a non-negative integer."""
    step = meta.get("step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return None
    return step


def _lineage_record(value: object) -> dict[str, Any] | None:
    """``value`` as a ``resumed_from`` record, ``{"path": str, "step": int}``; None if it is not.

    The copy holds those two keys alone, so a save can always write it to ``metadata.json``.
    """
    if not isinstance(value, dict):
        return None
    path, step = value.get("path"), value.get("step")
    if not isinstance(path, str) or not path:
        return None
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return None
    return {"path": path, "step": step}


def lineage_refusal(
    ckpt_dir: Path,
    expected: str,
    checkpoint_dir: str,
    metadata: _MetadataOutcome | None = None,
) -> str | None:
    """Why ``ckpt_dir`` does not continue the run that ``checkpoint.resume_path`` started, or None.

    A run started with ``checkpoint.resume_path`` records the checkpoint it started from in
    the ``metadata.json`` of every checkpoint it saves, as ``resumed_from`` (see
    ``CheckpointManager.resumed_from``). Each later start of the run resumes its own newest
    checkpoint, ``ckpt_dir`` in ``checkpoint_dir``, which must record ``expected``, the
    checkpoint the setting names, links followed: one that records another source, or none,
    continues another run, and one whose ``metadata.json`` cannot be read cannot show which.
    The paths compare as recorded, so the source need not exist any more. ``metadata`` is a
    read of ``ckpt_dir``'s ``metadata.json`` that the caller made (see ``_metadata_outcome``),
    which this reads when it is None. A load refuses what this returns on every rank (see
    ``CheckpointManager._check_resumed_from``), and the supervisor checks it before it counts
    a run finished.

    Returns:
        The refusal, naming the checkpoint, both sources and what to change; None when the
        checkpoint records ``expected``.
    """
    meta, error = _metadata_outcome(ckpt_dir) if metadata is None else metadata
    setting = f"checkpoint.resume_path = {expected!r}"
    new_run = f"To start a new run from {expected}, set checkpoint.dir to a new, empty directory."
    if meta is None:
        return (
            f"Cannot check that {ckpt_dir} continues the run started from {setting}: "
            f"{error}. Restore its {_METADATA_FILE} as the save wrote it, or unset "
            f"checkpoint.resume_path to resume {ckpt_dir} without the check. {new_run}"
        )
    record = meta.get(_RESUMED_FROM_KEY)
    lineage = _lineage_record(record)
    if lineage is not None and lineage["path"] == expected:
        return None
    if record is None:
        found = "records no source, so its run was not started from checkpoint.resume_path"
        resume = "To resume that run, unset checkpoint.resume_path."
    elif lineage is None:
        found = f"records {_RESUMED_FROM_KEY} = {record!r}, which names no source"
        resume = f"To resume {ckpt_dir} as it is, unset checkpoint.resume_path."
    else:
        found = f"continues a run started from {lineage['path']!r}"
        resume = (
            f"To resume that run, set checkpoint.resume_path = {lineage['path']!r}, or unset it."
        )
    return (
        f"{setting}, but {ckpt_dir}, the checkpoint this run resumes from checkpoint.dir = "
        f"{checkpoint_dir!r}, {found} ({_RESUMED_FROM_KEY} in its {_METADATA_FILE}). "
        f"{resume} {new_run}"
    )


def _global_batch_text(record: Mapping[str, Any], sequences: int) -> str:
    """A global batch of ``sequences`` as the settings ``record`` gives it with, for an error."""
    requested = record.get("global_batch_size")
    lead = (
        f"train.global_batch_size unset: {sequences}"
        if requested is None
        else f"train.global_batch_size {requested}"
    )
    return (
        f"{lead} = data-parallel size {record.get('dp_size')} x train.batch_size "
        f"{record.get('batch_size')} x train.grad_accum_steps {record.get('grad_accum_steps')}"
    )


def _fresh_optimizer_route(ckpt_dir: Path) -> str:
    """How to continue from ``ckpt_dir`` with a fresh optimizer, as a refusal names it.

    The route unsets ``checkpoint.resume_path``, which the config refuses beside
    ``checkpoint.load_path`` and ``checkpoint.exclude_from_loading``.
    """
    return (
        f"continue from the checkpoint with a fresh optimizer: "
        f"checkpoint.load_path={str(ckpt_dir)!r} with "
        f'checkpoint.exclude_from_loading=["optimizer"] (add "train_state" to also restart the '
        f"step, schedule and data position), with checkpoint.resume_path unset, and a "
        f"checkpoint.dir that holds no checkpoint, since training auto-resumes from a "
        f"checkpoint there in place of load_path, optimizer state included."
    )


def _unusable_rank_state(ckpt_dir: Path, error: ValueError) -> str:
    """The refusal of an exact resume whose per-rank state cannot be restored on any topology.

    ``error`` says why: the envelope is malformed, incomplete or of a newer schema version.
    ``checkpoint.ignore_rank_state_mismatch`` does not cover that, so the refusal names the warm
    start that goes on without the per-rank state, with ``checkpoint.resume_path`` unset, since
    the config refuses it beside ``checkpoint.load_path``.
    """
    return (
        f"Cannot resume {ckpt_dir}: its per-rank dataloader/RNG state cannot be restored "
        f"({error}). checkpoint.ignore_rank_state_mismatch covers only a changed world size or "
        f"data-parallel layout of sound per-rank state, so every rank stops, with the flag or "
        f"without. To go on without that state, start a new run from the checkpoint: "
        f"checkpoint.load_path={str(ckpt_dir)!r}, with checkpoint.resume_path unset, and a "
        f"checkpoint.dir that holds no checkpoint, since training auto-resumes from a "
        f"checkpoint there in place of load_path. That warm start restores the model, "
        f"optimizer, scheduler and step, and rank 0's single copy of the data position and RNG "
        f"state on every rank."
    )


_LOADER_KIND_TEXT = {
    "none": "no loader",
    "no_state": "a loader without load_state_dict, which cannot take a position",
    "unchecked": "a loader that takes a position without checking it",
    "checked": "a StatefulDataLoader or StreamingDataLoader, which checks it first",
}


def _loader_kind(dataloader: Any) -> str:
    """What ``dataloader`` can do with a saved data position, a key of ``_LOADER_KIND_TEXT``.

    ``none`` for no loader, ``no_state`` for one without ``load_state_dict``, such as a plain
    PyTorch ``DataLoader``, ``checked`` for a ``StatefulDataLoader`` or ``StreamingDataLoader``,
    which check a position before taking it, and ``unchecked`` for any other.
    """
    if dataloader is None:
        return "none"
    if not hasattr(dataloader, "load_state_dict"):
        return "no_state"
    if isinstance(dataloader, (StatefulDataLoader, StreamingDataLoader)):
        return "checked"
    return "unchecked"


def _some_ranks(ranks: Sequence[int]) -> str:
    """``ranks`` for a message: the first eight, and how many more there are."""
    shown = ", ".join(str(rank) for rank in ranks[:8])
    more = f" and {len(ranks) - 8} more" if len(ranks) > 8 else ""
    return f"[{shown}]{more}"


def _mixed_loaders(kinds: Mapping[int, str]) -> str | None:
    """The ranks of each kind of loader in ``kinds``, every rank's, when there is more than
    one kind, in the order of each kind's lowest rank; None when every rank's loader is of one
    kind."""
    if len(set(kinds.values())) < 2:
        return None
    groups: dict[str, list[int]] = {}
    for rank in sorted(kinds):
        groups.setdefault(kinds[rank], []).append(rank)
    return "; ".join(
        f"ranks {_some_ranks(ranks)} have {_LOADER_KIND_TEXT[kind]}"
        for kind, ranks in groups.items()
    )


def _data_restart_refusal(reason: str, where: str = "") -> str:
    """The refusal of a resume that ``checkpoint.ignore_rank_state_mismatch`` let through and
    that would start the data again at its first sample, naming why and the setting that allows
    it."""
    return (
        f"The saved data position does not carry over to this run{where}: "
        f"{reason.rstrip('.')}. Resuming anyway would start the data again at its first sample "
        f"while the model, optimizer and schedule continue, which "
        f"checkpoint.ignore_rank_state_mismatch does not do on its own: set "
        f"checkpoint.allow_data_restart = true for that."
    )


def _restart_lead(warm_start: bool, carried: bool = True) -> str:
    """How a warning that a saved data position restarts the data opens: after a warm start,
    on a position carried onto a changed topology, or on any other resume."""
    if warm_start:
        return "The warm start's data position does not carry over to this run"
    if carried:
        return "The saved data position does not carry over to the changed topology"
    return "The saved data position is not restored"


@contextlib.contextmanager
def _evaluation_point(optimizer: torch.optim.Optimizer) -> Iterator[None]:
    """Hold the parameters at ``optimizer``'s evaluation point inside the block.

    An optimizer that evaluates at another point than it trains at, as schedule-free AdamW
    does, has ``eval_params`` and ``train_params``: the block runs between them, and the
    parameters leave it at the training point again, bit for bit, also when the swap or
    the block raises. Any other optimizer leaves them as they are.

    ``kempnerforge.training.optimizer.evaluation_point`` does the same for the training
    loop; importing it here would close an import cycle. This one takes no model: no
    forward runs in a save, and FSDP2's state-dict hooks reshard every unit before the
    state is read.
    """
    to_eval = getattr(optimizer, "eval_params", None)
    to_train = getattr(optimizer, "train_params", None)
    if to_eval is None or to_train is None:
        yield
        return
    try:
        to_eval()
        yield
    finally:
        to_train()


def _canonical_patterns(record: object) -> dict[str, list[str]]:
    """Return a ``{module: patterns}`` record with each module's patterns sorted and unique.

    Raises:
        ValueError: ``record`` does not map module names to lists of strings.
    """
    if not isinstance(record, dict) or not all(
        isinstance(module, str)
        and isinstance(patterns, list)
        and all(isinstance(pattern, str) for pattern in patterns)
        for module, patterns in record.items()
    ):
        raise ValueError(f"expected module names mapped to lists of patterns, got {record!r}")
    return {module: sorted(set(patterns)) for module, patterns in record.items()}


def _checked_group_modules(record: object) -> list[str | None] | None:
    """Return a record of the module each optimizer param group names, None when there is none.

    Raises:
        ValueError: ``record`` is not a list of module names and nulls.
    """
    if record is None:
        return None
    if not isinstance(record, list) or not all(
        module is None or isinstance(module, str) for module in record
    ):
        raise ValueError(f"expected a module name or null per param group, got {record!r}")
    return record


def _recorded_lr_multipliers(meta: Mapping[str, Any], metadata_path: Path) -> dict[str, float]:
    """Return the ``lr_multipliers`` a checkpoint's metadata ``meta`` records.

    A checkpoint whose metadata lacks the field was saved without any.

    Raises:
        ValueError: The field does not hold a valid record.
    """
    try:
        return checked_lr_multipliers(meta.get("lr_multipliers", {}))
    except ValueError as e:
        raise ValueError(f"{metadata_path} records an invalid LR multipliers record: {e}") from e


def _recorded_lr_layout(
    meta: Mapping[str, Any], metadata_path: Path
) -> tuple[dict[str, list[str]], list[str | None] | None]:
    """Return the ``lr_module_patterns`` and ``lr_group_modules`` a checkpoint's metadata records.

    The first maps each module of its ``lr_multipliers`` to its patterns; the second names the
    module of each optimizer param group, in the order the checkpoint keeps them, None for a
    group of no listed module, and is None itself when the save recorded none.

    Raises:
        ValueError: A field does not hold a valid record.
    """
    try:
        patterns = _canonical_patterns(meta.get("lr_module_patterns", {}))
        group_modules = _checked_group_modules(meta.get("lr_group_modules"))
    except ValueError as e:
        raise ValueError(f"{metadata_path} records an invalid LR multipliers record: {e}") from e
    return patterns, group_modules


def _lr_record(
    metadata: _MetadataOutcome, ckpt_dir: Path, layout: bool
) -> tuple[dict[str, float], dict[str, list[str]], list[str | None] | None]:
    """Return the LR multipliers record of rank 0's read of a checkpoint's ``metadata.json``.

    That is its ``lr_multipliers`` and, with ``layout``, its ``lr_module_patterns`` and
    ``lr_group_modules`` (see ``_recorded_lr_layout``); without ``layout`` they come back empty
    and None, unread.

    Raises:
        ValueError: Rank 0 could not read ``metadata.json``, or a field read is not a valid
            record.
    """
    meta, error = metadata
    if meta is None:
        raise ValueError(error)
    metadata_path = ckpt_dir / _METADATA_FILE
    multipliers = _recorded_lr_multipliers(meta, metadata_path)
    if not layout:
        return multipliers, {}, None
    return multipliers, *_recorded_lr_layout(meta, metadata_path)


def _reset_to_fresh(optimizer: torch.optim.Optimizer) -> None:
    """Return ``optimizer`` to its freshly built state, keeping its param groups."""
    optimizer.load_state_dict({"state": {}, "param_groups": optimizer.state_dict()["param_groups"]})


class _NeverSteppedStatePlanner(DefaultLoadPlanner):
    """Load planner that leaves out the optimizer state a checkpoint does not hold.

    Drops from the load the parameters the save recorded as never stepped, kept in
    ``never_stepped`` for the caller to confirm against the saved ``param_groups``, and the
    parameters in ``left_out``. Every other key stays required, including one whose state
    is missing without a record.

    Args:
        left_out: Names of parameters the saved optimizer did not hold.
    """

    def __init__(self, left_out: Iterable[str] = ()) -> None:
        super().__init__()
        self.left_out = frozenset(left_out)
        self.never_stepped: set[str] = set()

    def set_up_planner(
        self,
        state_dict: STATE_DICT_TYPE,
        metadata: Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        optim_state = state_dict.get("optimizer")
        if optim_state is not None and metadata is not None:
            self.never_stepped, unread = self._unread(optim_state, metadata.state_dict_metadata)
            for fqn in unread:
                del optim_state["state"][fqn]
        super().set_up_planner(state_dict, metadata, is_coordinator)

    def read_state(self, state_dict: STATE_DICT_TYPE, saved_keys: Iterable[str]) -> STATE_DICT_TYPE:
        """``state_dict`` as ``set_up_planner`` leaves it to read from an index of ``saved_keys``.

        ``state_dict`` itself is left as it is.

        Raises:
            ValueError: A parameter the save recorded as never stepped has saved state too.
        """
        optim_state = state_dict.get("optimizer")
        if optim_state is None:
            return state_dict
        _, unread = self._unread(optim_state, saved_keys)
        kept = {fqn: value for fqn, value in optim_state["state"].items() if fqn not in unread}
        return {**state_dict, "optimizer": {**optim_state, "state": kept}}

    def _unread(
        self, optim_state: Mapping[str, Any], saved_keys: Iterable[str]
    ) -> tuple[set[str], set[str]]:
        fqns = set(optim_state["state"])
        never_stepped = _params_recorded_never_stepped(fqns, saved_keys)
        return never_stepped, never_stepped | (self.left_out & fqns)


def _restore_never_stepped(
    optim_state: dict[str, Any], never_stepped: set[str], where: Path
) -> None:
    """Give the recorded parameters empty optimizer state once the saved optimizer lists them.

    ``optim_state`` holds the loaded ``param_groups``, which list every parameter the saved
    optimizer held, stepped or not. A recorded parameter they do not list was never part of
    that optimizer, so the load fails instead of guessing its state.
    """
    held = {fqn for group in optim_state["param_groups"] for fqn in group["params"]}
    unheld = sorted(never_stepped - held)
    if unheld:
        raise RuntimeError(
            f"Missing optimizer state in {where} for {len(unheld)} trainable parameters "
            f"the saved optimizer did not hold: {unheld[:8]}"
        )
    optim_state["state"].update({fqn: {} for fqn in never_stepped})


def _params_the_save_left_out(
    fqns: Iterable[str], saved_keys: Iterable[str], layout: ExpertLayout | None = None
) -> set[str]:
    """Return the names in ``fqns`` that a checkpoint's optimizer did not hold.

    Names are compared without the activation-checkpoint wrapper's prefix, as DCP writes
    them, and under ``layout`` by the global names the checkpoint keeps each expert under,
    since a rank's local name for an expert names another expert on another rank. A
    checkpoint that stores the optimizer as one opaque entry leaves none out.

    Args:
        fqns: This rank's parameter names of the uncompiled model, with or without the
            activation-checkpoint wrapper's prefix.
        saved_keys: The keys the checkpoint's DCP index lists.
        layout: The model's expert-parallel layout, or None without expert parallelism.

    Returns:
        The names, without the wrapper's prefix and as this rank spells them, that have
        neither saved optimizer state nor a never-stepped record.
    """
    keys = list(saved_keys)
    if "optimizer" in keys:
        return set()
    local = sorted({fqn.replace(_CHECKPOINT_PREFIX, "") for fqn in fqns})
    saved_names = layout.global_names(local) if layout is not None else local
    needed = set(saved_names)
    covered: set[str] = set()
    for key in keys:
        if key.startswith(_NEVER_STEPPED_PREFIX):
            covered.add(key.removeprefix(_NEVER_STEPPED_PREFIX))
        elif key.startswith(_OPTIM_STATE_PREFIX):
            fqn = key.removeprefix(_OPTIM_STATE_PREFIX)
            while fqn and fqn not in needed:
                fqn = fqn.rpartition(".")[0]
            covered.add(fqn)
    return {name for name, saved in zip(local, saved_names, strict=True) if saved not in covered}


def _restore_left_out(
    optim_state: dict[str, Any],
    template_groups: list[list[str]],
    left_out: set[str],
    where: Path,
) -> None:
    """Give the parameters the saved optimizer did not hold empty state in a saved group.

    Each joins the saved group that holds another parameter of its group in the optimizer
    being loaded or, when no saved group does and the saved optimizer has as many groups,
    the saved group in its group's place if that group is empty, and takes that group's
    saved hyperparameters.

    Args:
        optim_state: The loaded optimizer state; its ``param_groups`` list the saved names.
        template_groups: The parameter names of each group of the optimizer being loaded,
            with every EP rank's experts under expert parallelism (see
            ``ExpertLayout.group_names``), as the save lists its groups.
        left_out: The names with neither saved state nor a never-stepped record. One in no
            group of ``template_groups`` only gets empty state.
        where: The checkpoint directory, named in the errors.

    Raises:
        RuntimeError: The saved groups list one of ``left_out``, so the saved optimizer held
            it and its state is missing, or no saved group fits a group of ``left_out``.
    """
    saved_groups = optim_state["param_groups"]
    listed = {name for group in saved_groups for name in group["params"]}
    held_without_state = sorted(left_out & listed)
    if held_without_state:
        raise RuntimeError(
            f"Missing optimizer state in {where} for {len(held_without_state)} parameters "
            f"the saved optimizer held: {held_without_state[:8]}"
        )
    same_layout = len(saved_groups) == len(template_groups)
    for index, names in enumerate(template_groups):
        missing = [name for name in names if name in left_out]
        if not missing:
            continue
        others = set(names) - left_out
        group = next((g for g in saved_groups if others & set(g["params"])), None)
        if group is None and same_layout and not saved_groups[index]["params"]:
            group = saved_groups[index]
        if group is None:
            raise RuntimeError(
                f"{where} has no param group for {len(missing)} parameters its optimizer did "
                f"not hold: {missing[:8]}. No saved group holds another parameter of their "
                "group or stands empty in its place."
            )
        group["params"] = [*group["params"], *missing]
    optim_state["state"].update({name: {} for name in left_out})


def _check_saved_state_matches(
    optim_state: dict[str, Any], saved_keys: Iterable[str], where: Path
) -> None:
    """Fail if a parameter's saved optimizer state is not the state its optimizer now keeps.

    The save holds either another optimizer's state, or only part of this one's, as a
    ``schedule_free_adamw`` checkpoint written before each parameter kept its own ``step``
    does, or a Lion checkpoint does for AdamW. Either way the run cannot continue exactly,
    so the load stops before DCP reads anything and says how to continue from the weights
    alone.
    """
    kept = {fqn: set(state) for fqn, state in optim_state["state"].items()}
    saved: dict[str, set[str]] = {}
    for key in saved_keys:
        if not key.startswith(_OPTIM_STATE_PREFIX):
            continue
        name = key.removeprefix(_OPTIM_STATE_PREFIX)
        fqn = name
        while fqn and fqn not in kept:
            fqn = fqn.rpartition(".")[0]
        if fqn:
            saved.setdefault(fqn, set()).add(name.removeprefix(f"{fqn}.").split(".", 1)[0])
    moved = sorted(fqn for fqn, entries in saved.items() if entries - kept[fqn] and kept[fqn])
    if moved:
        first = moved[0]
        raise RuntimeError(
            f"{where} holds another optimizer's state for {len(moved)} parameters: "
            f"{moved[:8]}. {first} was saved with "
            f"{sorted(saved[first])} and is now kept with {sorted(kept[first])}: its optimizer "
            "changed since the save, e.g. optimizer.name, optimizer.muon_router or "
            "optimizer.muon_packed_experts changed, or Muon used to orthogonalize it before "
            "it routed parameters by module. A packed-MoE Muon checkpoint saved before "
            "optimizer.muon_packed_experts existed holds AdamW state for the packed expert "
            "weights: set optimizer.muon_packed_experts = false to resume it as it was saved. "
            "To continue from these weights with a fresh optimizer instead, set "
            "checkpoint.load_path to this checkpoint and checkpoint.exclude_from_loading = "
            '["optimizer"], with a checkpoint.dir that holds no checkpoint yet.'
        )
    short = sorted(fqn for fqn, entries in saved.items() if kept[fqn] - entries)
    if short:
        first = short[0]
        raise RuntimeError(
            f"{where} holds partial optimizer state for {len(short)} parameters: "
            f"{short[:8]}. {first} was saved without {sorted(kept[first] - saved[first])}, "
            "which its optimizer now keeps: another optimizer saved it (optimizer.name "
            "changed since the save), or an earlier version of this one did, e.g. "
            "schedule_free_adamw before each parameter kept its own step count, so the run "
            "cannot continue exactly. To continue from these weights with a fresh "
            "optimizer, set checkpoint.load_path to this checkpoint and "
            'checkpoint.exclude_from_loading = ["optimizer"], with a checkpoint.dir that '
            "holds no checkpoint yet."
        )


def _group_of(module: str | None) -> str:
    """Name the module of a param group, as the layout check reports it."""
    return "no listed module" if module is None else f"module {module!r}"


def _module_change(saved: Sequence[str | None], current: Sequence[str | None]) -> str | None:
    """Describe the first param group whose module differs between the save and this run."""
    for index, (then, now) in enumerate(zip(saved, current, strict=False)):
        if then != now:
            return (
                f"has optimizer param group {index} of {_group_of(then)}, where this run's "
                f"group {index} is of {_group_of(now)}"
            )
    if len(saved) != len(current):
        return f"records {len(saved)} optimizer param groups, and this run has {len(current)}"
    return None


def _check_saved_param_groups(
    optim_state: dict[str, Any],
    saved_keys: Collection[str],
    where: Path,
    groups_vary: bool,
    saved_modules: Sequence[str | None] | None = None,
) -> None:
    """Fail unless the checkpoint holds the param groups this run's optimizers hold.

    A checkpoint keeps each param group's settings under the group's position among its
    optimizers' groups, and the load maps a loaded group to this run's by the parameters it
    lists. When the groups are laid out otherwise than at the save, as under
    ``optimizer.lr_multipliers`` when other parameters are trainable, a position can hold
    another group, and a group can come back without settings. Checked when ``groups_vary``,
    as it is for a run with ``optimizer.lr_multipliers``, or when this run's groups or the
    saved ones name a module: the checkpoint must hold as many groups, each with every
    setting of this run's group there, and each naming a module exactly where this run's
    group does. ``saved_modules``, the module of each saved group as the save recorded them,
    None for a group of no listed module, must also match this run's groups one by one.
    """
    groups = optim_state["param_groups"]
    names_module = any(
        key.startswith(_OPTIM_PARAM_GROUPS_PREFIX) and key.endswith(".module") for key in saved_keys
    )
    if not (groups_vary or names_module or any("module" in group for group in groups)):
        return
    saved_count = _saved_optimizer_param_groups(saved_keys)
    if saved_count != len(groups):
        found = f"holds {saved_count} optimizer param groups, and this run {len(groups)}"
    else:
        for index, group in enumerate(groups):
            prefix = f"{_OPTIM_PARAM_GROUPS_PREFIX}{index}."
            missing = sorted(key for key in group if f"{prefix}{key}" not in saved_keys)
            if missing:
                found = f"has no {missing} in optimizer param group {index}, which this run's has"
                break
            if "module" not in group and f"{prefix}module" in saved_keys:
                found = f"names a module in optimizer param group {index}, and this run's does not"
                break
        else:
            change = None
            if saved_modules is not None:
                change = _module_change(saved_modules, [group.get("module") for group in groups])
            if change is None:
                return
            found = change
    raise RuntimeError(
        f"{where} {found}: the param groups are laid out otherwise than at the save, as when "
        "other parameters are trainable under optimizer.lr_multipliers (a sigmoid router's "
        "expert_bias, which is no longer trained, for one), or their settings changed. "
        "Resume with the parameters trained at the save, or continue from these "
        "weights with a fresh optimizer: set checkpoint.load_path to this checkpoint and "
        'checkpoint.exclude_from_loading = ["optimizer"], with a checkpoint.dir that holds '
        "no checkpoint yet."
    )


def _fit_saved_optimizer(
    optim_state: dict[str, Any],
    owners: list[torch.optim.Optimizer],
    fixed: torch.optim.Optimizer | None,
    left_out: set[str],
    saved_keys: Collection[str],
    where: Path,
    groups_vary: bool,
    saved_modules: Sequence[str | None] | None = None,
    layout: ExpertLayout | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    """Fit a load template to the checkpoint's optimizer state, then check that it fits.

    Checks that each parameter's saved state is of the kind it now keeps (see
    ``_check_saved_state_matches``), each of this rank's experts under the global name the
    checkpoint holds its state by when ``layout`` gives one, takes out the template groups
    the save kept no group for (see ``_take_groups_the_save_lacks``), drops the param-group
    keys the checkpoint predates (see ``_drop_legacy_group_keys``) and checks the groups
    that are left against the saved ones (see ``_check_saved_param_groups``). When the groups the
    save lacks cannot be taken, that check runs on the whole template first, so a layout it
    explains, such as other parameters trainable under ``optimizer.lr_multipliers``, fails
    with its message.

    Returns:
        The taken groups with their template positions, to put back after the load.

    Raises:
        RuntimeError: The checkpoint's optimizer state does not fit the template, or its
            param groups cannot be matched to the template's.
    """
    states = optim_state
    if layout is not None:
        states = layout.to_global({"optimizer": optim_state})["optimizer"]
    _check_saved_state_matches(states, saved_keys, where)
    saved_groups = _saved_optimizer_param_groups(saved_keys)
    taken = _take_groups_the_save_lacks(optim_state, owners, fixed, left_out, saved_groups)
    if taken is None:
        _check_saved_param_groups(optim_state, saved_keys, where, groups_vary, saved_modules)
        raise RuntimeError(
            f"{where} holds {saved_groups} optimizer param groups and the optimizer being "
            f"loaded has {len(optim_state['param_groups'])}, so its groups cannot be matched "
            "to the saved ones. To continue from these weights with a fresh optimizer, set "
            "checkpoint.load_path to this checkpoint and checkpoint.exclude_from_loading = "
            '["optimizer"], with a checkpoint.dir that holds no checkpoint yet.'
        )
    filled = _drop_legacy_group_keys(optim_state, owners, saved_keys)
    if filled:
        logger.warning(
            f"{where} is missing optimizer param-group keys {sorted(filled)}; "
            f"resuming with {filled}"
        )
    _check_saved_param_groups(optim_state, saved_keys, where, groups_vary, saved_modules)
    return taken


def _saved_param_groups(dcp_dir: Path, saved_keys: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read every optimizer param group of the DCP checkpoint in ``dcp_dir``, in saved order.

    Each group holds its saved settings and ``params``, the names of the parameters it held.
    ``saved_keys`` is the checkpoint's index. The read is this rank's alone, outside any
    process group, so no other rank waits on it.
    """
    entries = {
        key: torch.empty(meta.size, dtype=meta.properties.dtype)
        if isinstance(meta, TensorStorageMetadata)
        else None
        for key, meta in saved_keys.items()
        if key.startswith(_OPTIM_PARAM_GROUPS_PREFIX)
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "torch.distributed is disabled", UserWarning)
        dcp.load(entries, checkpoint_id=str(dcp_dir), no_dist=True)
    groups: dict[int, dict[str, Any]] = {}
    for key, value in entries.items():
        index, _, name = key.removeprefix(_OPTIM_PARAM_GROUPS_PREFIX).partition(".")
        groups.setdefault(int(index), {})[name] = value
    return [groups.get(index, {}) for index in range(max(groups, default=-1) + 1)]


def _stage_group_refusal(where: Path, found: str) -> RuntimeError:
    """Why a pipeline stage refuses the optimizer state of ``where``, saved without PP."""
    return RuntimeError(
        f"{where} was saved without pipeline parallelism, and {found}. Each param group of a "
        "pipeline stage takes the settings of the saved group that holds its parameters, so "
        "every group must hold parameters of one saved group, and no two groups of the same "
        "one: build the stage's optimizer as the checkpoint's was built (the same optimizer, "
        f"weight_decay_scope and parameters trained), or {_fresh_optimizer_route(where)}"
    )


def _stage_group_sources(
    stage_groups: Sequence[Sequence[str]],
    saved_groups: Sequence[Mapping[str, Any]],
    left_out: Container[str],
    where: Path,
) -> list[int]:
    """The saved param group each param group of a pipeline stage loads its settings from.

    ``where`` was saved without pipeline parallelism, so its groups are the whole model's, and
    a stage's group holds part of one, not always at that group's position: Muon keeps no empty
    group, so a stage that holds neither the token embedding nor the output head has no AdamW
    group of theirs before its group of norms. Each group of the stage takes the saved group
    that lists its parameters, and a group that holds none, or only names in ``left_out``, the
    saved group in its own position when that one is empty.

    Args:
        stage_groups: The parameter names of each of the stage's param groups.
        saved_groups: The checkpoint's param groups (see ``_saved_param_groups``).
        left_out: Names the saved optimizer did not hold, which no saved group lists.
        where: The checkpoint directory, named in the errors.

    Returns:
        The position of the saved group that each of the stage's groups takes.

    Raises:
        RuntimeError: No saved group lists some of a group's parameters, several list them, two
            of the stage's groups take the same saved group, or a group without such parameters
            has no empty saved group in its position.
    """
    holders = {
        name: index for index, group in enumerate(saved_groups) for name in group.get("params", ())
    }
    sources: list[int] = []
    for index, names in enumerate(stage_groups):
        held = [name for name in names if name not in left_out]
        unlisted = [name for name in held if name not in holders]
        found = sorted({holders[name] for name in held if name in holders})
        if unlisted:
            raise _stage_group_refusal(
                where,
                f"none of the checkpoint's param groups lists {len(unlisted)} parameters of "
                f"this stage's param group {index}, such as {unlisted[:5]}",
            )
        if len(found) > 1:
            raise _stage_group_refusal(
                where,
                f"the parameters of this stage's param group {index} are in the checkpoint's "
                f"param groups {found}",
            )
        if not found:
            if index >= len(saved_groups) or saved_groups[index].get("params"):
                raise _stage_group_refusal(
                    where,
                    f"this stage's param group {index} holds no parameter the saved optimizer "
                    f"held, and the checkpoint has no empty param group {index}",
                )
            found = [index]
        if found[0] in sources:
            raise _stage_group_refusal(
                where,
                f"this stage's param groups {sources.index(found[0])} and {index} both hold "
                f"parameters of the checkpoint's param group {found[0]}",
            )
        sources.append(found[0])
    return sources


def _keys_for_stage(saved_keys: Mapping[str, Any], sources: Sequence[int]) -> dict[str, Any]:
    """``saved_keys`` with the param group at each of ``sources`` renumbered as the stage's group.

    The group at ``sources[k]`` is listed as group ``k``, and a group no group of the stage takes
    is not listed, so the checks of ``_fit_saved_optimizer`` read the checkpoint as holding the
    stage's param groups.
    """
    renumbered = {str(source): str(index) for index, source in enumerate(sources)}
    keys: dict[str, Any] = {}
    for key, meta in saved_keys.items():
        if not key.startswith(_OPTIM_PARAM_GROUPS_PREFIX):
            keys[key] = meta
            continue
        group, _, name = key.removeprefix(_OPTIM_PARAM_GROUPS_PREFIX).partition(".")
        if group in renumbered:
            keys[f"{_OPTIM_PARAM_GROUPS_PREFIX}{renumbered[group]}.{name}"] = meta
    return keys


def _stage_view(
    dcp_dir: Path,
    saved_keys: Mapping[str, Any],
    stage_groups: Sequence[Sequence[str]],
    left_out: Container[str],
    saved_modules: Sequence[str | None] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], Sequence[str | None] | None]:
    """How a pipeline stage loads the optimizer of a checkpoint saved without PP.

    Reads the checkpoint's param groups (see ``_saved_param_groups``) and gives each of the
    stage's groups the saved group that holds its parameters (see ``_stage_group_sources``).

    Args:
        dcp_dir: The checkpoint, saved without pipeline parallelism.
        saved_keys: Its DCP index.
        stage_groups: The parameter names of each of the stage's param groups.
        left_out: Names the saved optimizer did not hold.
        saved_modules: The module each saved group names, as its ``metadata.json`` records
            them, or None.

    Returns:
        The param groups the stage loads, each the saved group one of its groups takes, with
        every setting saved, of which ``_keep_stage_settings`` keeps the stage group's own, and
        the stage's own parameters of the names saved; ``saved_keys`` with those groups
        renumbered in the stage's order (see ``_keys_for_stage``); and ``saved_modules`` in
        that order, or as given when it does not name one module per saved group.

    Raises:
        RuntimeError: The stage's groups cannot take saved groups (see
            ``_stage_group_sources``).
    """
    saved_groups = _saved_param_groups(dcp_dir, saved_keys)
    sources = _stage_group_sources(stage_groups, saved_groups, left_out, dcp_dir)
    names = {name for group in stage_groups for name in group}
    loaded = [
        {
            **saved_groups[source],
            "params": [name for name in saved_groups[source].get("params", ()) if name in names],
        }
        for source in sources
    ]
    if saved_modules is not None and len(saved_modules) == len(saved_groups):
        saved_modules = [saved_modules[source] for source in sources]
    return loaded, _keys_for_stage(saved_keys, sources), saved_modules


def _keep_stage_settings(
    template_groups: Sequence[Mapping[str, Any]], loaded: list[dict[str, Any]], where: Path
) -> None:
    """Keep in each param group a pipeline stage loads the settings of its own group alone.

    ``loaded`` holds the saved group each of the stage's groups takes (see ``_stage_view``),
    in the order of ``template_groups``, the stage's own groups once ``_fit_saved_optimizer``
    has dropped the keys their checkpoint predates (see ``_drop_legacy_group_keys``). A load
    without pipeline parallelism reads each group through its own group's keys, so a setting
    the save lacks fails it and one only the save has stays unread; a stage's load does the
    same here.

    Raises:
        RuntimeError: A saved group lacks a setting of the stage's group that takes it.
    """
    for index, (group, taken) in enumerate(zip(template_groups, loaded, strict=True)):
        missing = sorted(set(group) - set(taken))
        if missing:
            raise RuntimeError(
                f"{where} was saved without pipeline parallelism, and the saved param group "
                f"this stage's param group {index} takes has no {missing}, which this "
                "stage's group has, as when the optimizer gained a setting since the save. "
                "Build the stage's optimizer as the checkpoint's was built, or "
                f"{_fresh_optimizer_route(where)}"
            )
        loaded[index] = {key: taken[key] for key in group}


def _check_stage_state_saved(
    names: Iterable[str], saved_keys: Iterable[str], left_out: Container[str], where: Path
) -> None:
    """Refuse a stage's load of a checkpoint without state or a record for one of ``names``.

    A checkpoint written before the save recorded the parameters held without state has
    neither for a parameter that never stepped. DCP's read of the stage's shards would fail
    on that stage alone, so the stage refuses it here instead, while every rank still agrees,
    before any read. Names in ``left_out`` are the ones a freeze stage unfreezes, which
    resume without state.

    Raises:
        RuntimeError: The checkpoint holds neither optimizer state nor a never-stepped record
            for a name in ``names`` outside ``left_out``.
    """
    unsaved = sorted(
        name for name in _params_the_save_left_out(names, saved_keys) if name not in left_out
    )
    if unsaved:
        raise RuntimeError(
            f"{where} was saved without pipeline parallelism, and holds neither optimizer "
            f"state nor a never-stepped record for {len(unsaved)} parameters of this stage, "
            f"such as {unsaved[:5]}, as a checkpoint saved before that record was kept holds "
            "a parameter that never stepped, so the read would fail on this stage alone. "
            f"Instead, {_fresh_optimizer_route(where)}"
        )


def _load_train_state(path: Path) -> dict[str, Any]:
    """Load ``train_state.pt`` under an explicit trust boundary.

    ``train_state.pt`` carries scheduler state, dataloader state and the
    caller's extra keys, so it is loaded with ``weights_only=False`` (i.e.
    full pickle): an object in the file whose class defines ``__reduce__``
    can run arbitrary Python during ``torch.load``. On shared filesystems
    this is a real attack surface: anyone who can write into another user's
    checkpoint directory can run code in that user's training process on
    the next resume.

    Refuses to load a file not owned by the current UID, and warns about,
    but still loads, one that is group- or world-writable. It checks only the
    file's owner and mode, which makes the trust boundary visible but does
    not enforce it: a checkpoint the current user downloaded, copied or
    extracted from an archive is theirs and loads, and an attacker who can
    write as that user already wins. PyTorch also unpickles the DCP files'
    ``.metadata`` index and the shards' non-tensor values, unchecked, before
    this file is read. Load only checkpoints you trust.
    """
    st = path.stat()
    uid = os.getuid()
    if st.st_uid != uid:
        raise PermissionError(
            f"Refusing to load {path}: owned by uid={st.st_uid}, current uid={uid}. "
            f"train_state.pt is a pickle and loading it executes arbitrary Python. "
            f"If you trust this checkpoint, chown it to the current user after inspection."
        )
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        logger.warning(
            f"{path} is group/world-writable (mode={oct(st.st_mode & 0o777)}); "
            f"train_state.pt is a pickle and any writer can inject arbitrary code "
            f"at load time. Consider chmod g-w,o-w on the checkpoint directory."
        )
    return torch.load(path, map_location="cpu", weights_only=False)


def _names_backends(tracking: object) -> TypeGuard[list[dict[str, Any]]]:
    """True for a list of mappings that each name a ``backend``, the shape readers select on."""
    return isinstance(tracking, list) and all(
        isinstance(entry, dict)
        and isinstance(entry.get("backend"), str)
        and entry["backend"].strip()
        for entry in tracking
    )


def _string_fields(fields: object) -> bool:
    """True for a mapping of strings to strings, what a tracking record can hold."""
    return isinstance(fields, dict) and all(
        isinstance(key, str) and isinstance(value, str) for key, value in fields.items()
    )


def _replace_file(path: Path, content: str | Callable[[IO[bytes]], object]) -> None:
    """Replace ``path`` atomically: a temp file beside it, synced, then a rename over it.

    ``content`` is the text to write, or a function that writes the bytes into the open temp
    file, as ``partial(torch.save, obj)`` does. The temp file, ``.<name>.<32 hex digits>.tmp``,
    is flushed and fsynced before the rename, so a crash or a kill leaves the old file or the new
    one, never a torn one. The rename survives a crash once the caller syncs the directory (see
    ``_sync_dir``). A write that raises removes the temp file; one that a ``SIGKILL`` cuts short
    leaves it, for ``_remove_stale_temp_files`` to remove.

    An existing file keeps its mode, and its replacement is never readable more widely while it is
    written; a new one gets the mode a plain write would give it.
    """
    try:
        mode: int | None = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = None
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            if mode is not None:
                os.fchmod(f.fileno(), mode)
            if isinstance(content, str):
                f.write(content.encode())
            else:
                content(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_DIR_SYNC_REFUSALS = frozenset(
    {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EBADF}
)


def _sync_dir(directory: Path) -> None:
    """fsync ``directory``, so the names renamed or created in it survive a crash; never raises.

    Best effort: a filesystem that refuses to sync a directory, with ``EINVAL`` or ``ENOTSUP``
    for example, is logged at debug level, and any other error as a warning, since what the
    sync makes durable has happened either way.
    """
    try:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as e:
        log = logger.debug if e.errno in _DIR_SYNC_REFUSALS else logger.warning
        log(f"Could not fsync directory {directory}: {e}")


def _sync_checkpoint_dirs(ckpt_dir: Path) -> None:
    """``_sync_dir`` each stage directory of ``ckpt_dir``, then ``ckpt_dir``; never raises.

    DCP renames its ``.metadata`` into place and creates its shards without syncing their
    directory, ``ckpt_dir`` or under pipeline parallelism each ``pp{k}`` in it, and rank 0
    renames ``train_state.pt`` and ``metadata.json`` into ``ckpt_dir`` without syncing it.
    """
    with contextlib.suppress(OSError):
        for stage in [d for d in ckpt_dir.iterdir() if d.name.startswith("pp") and d.is_dir()]:
            _sync_dir(stage)
    _sync_dir(ckpt_dir)


_STEP_DIR_NAME = re.compile(r"step_([0-9]+)")

ROLLED_BACK_DIR = "rolled_back"
"""Where ``CheckpointManager.rewind`` moves the checkpoints newer than the one it rolls back to."""


def _saved_nan_count(ckpt_dir: Path) -> int:
    """The NaN count ``ckpt_dir``'s ``train_state.pt`` records; 0 when it records none.

    Only an emergency checkpoint that a shutdown writes inside a run of NaN steps records one
    (see ``checkpoint_extra``). The file must exist, and is read as a load reads it (see
    ``_load_train_state``).
    """
    return int(_load_train_state(ckpt_dir / _TRAIN_STATE_FILE).get("consecutive_nans", 0))


def _step_dirs(base: Path) -> list[tuple[int, Path]]:
    """The checkpoint directories in ``base``, as ``(step, path)`` pairs sorted by step.

    Only a directory whose whole name is ``step_`` followed by ASCII digits counts, so an entry
    such as ``step_best`` or ``step_3_old`` is never read as a step.
    """
    found: list[tuple[int, Path]] = []
    for entry in base.iterdir():
        match = _STEP_DIR_NAME.fullmatch(entry.name)
        if match is not None and entry.is_dir():
            found.append((int(match.group(1)), entry))
    return sorted(found)


_LATEST_TEMP_NAME = re.compile(r"latest\..+-[0-9]+-[0-9a-f]{32}\.tmp")
_SIDECAR_TEMP_NAME = re.compile(
    rf"\.(?:{re.escape(_TRAIN_STATE_FILE)}|{re.escape(_METADATA_FILE)})\.[0-9a-f]{{32}}\.tmp"
)


def _remove_stale_temp_files(base: Path) -> None:
    """Remove the temp files that saves killed mid-write left in ``base``; never raises.

    A ``SIGKILL``, or a node going down, stops ``_replace_file`` before it removes its temp file
    and ``_commit_latest`` before it removes its temp link. Only those names are removed:
    ``.train_state.pt.<hex>.tmp`` and ``.metadata.json.<hex>.tmp`` at the top of each ``step_N``
    directory (see ``_step_dirs``), and ``latest.<host>-<pid>-<hex>.tmp`` in ``base``, each logged
    at INFO. A ``step_N`` that is a link is skipped, since it can lead into another run's
    directory. A directory that cannot be listed, or a file that cannot be removed, is logged as a
    warning and the rest are swept. Only the run that owns ``base`` may call this, since a live
    save of another run would lose its temp file.
    """
    try:
        step_dirs = [d for _, d in _step_dirs(base) if not d.is_symlink()]
    except OSError as e:
        logger.warning(f"Could not list {base} for the temp files of killed saves: {e}")
        return
    listings = [(base, _LATEST_TEMP_NAME)] + [(d, _SIDECAR_TEMP_NAME) for d in step_dirs]
    stale: list[Path] = []
    for directory, name in listings:
        try:
            stale += [path for path in directory.iterdir() if name.fullmatch(path.name)]
        except OSError as e:
            logger.warning(f"Could not list {directory} for the temp files of killed saves: {e}")
    for path in stale:
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError as e:
            logger.warning(f"Could not remove {path}, left by a killed save: {e}")
            continue
        logger.info(f"Removed {path}, a temp file left by a save that was killed")


def _remove_tree(path: Path, lock: threading.Lock, delays: Iterator[float]) -> None:
    """Remove the directory ``path``, retrying while NFS briefly keeps it non-empty.

    ``ENOTEMPTY``, ``EBUSY`` and ``ENOENT`` are retried while ``path`` exists, each retry
    after waiting the next of ``delays``.

    Args:
        path: The directory to remove.
        lock: Held for each attempt and released during the waits.
        delays: The waits left, in seconds, which removals can share.

    Raises:
        OSError: Any other error, or a retried one once ``path`` is gone or
            ``delays`` is spent.
    """
    while True:
        try:
            with lock:
                shutil.rmtree(path)
            return
        except OSError as e:
            if e.errno not in _TRANSIENT_REMOVE_ERRNOS or not path.exists():
                raise
            delay = next(delays, None)
            if delay is None:
                raise
            time.sleep(delay)


_URI_USERINFO = re.compile(r"(?<=://)[^/?#\s]+@")


def _error_text(error: BaseException) -> str:
    """``error``'s message with the userinfo of every URI in it removed; never raises."""
    try:
        return _URI_USERINFO.sub("", str(error))
    except Exception:
        return f"<unprintable {type(error).__name__}>"


def _attempt(action: Callable[..., object], *args: Any, **kwargs: Any) -> BaseException | None:
    """Call ``action(*args, **kwargs)``; return the error it raised, or ``None``.

    The error is an ``Exception`` or DCP's ``CheckpointException``, which derives from
    ``BaseException`` only; anything else, such as ``KeyboardInterrupt``, propagates.
    """
    try:
        action(*args, **kwargs)
    except (Exception, dcp.CheckpointException) as e:
        return e
    return None


class CheckpointManager:
    """Manages save/load/cleanup of distributed checkpoints.

    Each checkpoint is stored in a subdirectory: ``{dir}/step_{N}/``
    containing DCP shards and a non-distributed training state file.

    A ``latest`` symlink always points to the most recent checkpoint.

    Args:
        config: Checkpoint configuration.
        model: The model (FSDP-wrapped or plain).
        optimizer: The optimizer.
        pp_rank: This rank's pipeline stage, None without pipeline parallelism. Each stage
            saves its DCP shards in ``pp{pp_rank}/`` of the checkpoint (see
            ``kempnerforge.checkpoint.layout``), through ``process_group``.
        pp_size: The run's pipeline degree, which needs ``pp_rank``. Every save then records
            it in ``metadata.json`` as ``pp``. A load refuses, with a ``ValueError`` on every
            rank before anything is loaded, a stage checkpoint of another degree: one that
            records its degree, or, saved before the record existed, holds another number of
            stage directories. Without it, the degree is neither recorded nor compared. A
            pipeline-parallel run loads its stage's model weights and optimizer state from a
            checkpoint saved without pipeline parallelism, and a run without pipeline
            parallelism refuses a stage checkpoint (see ``load``).
        dp_info: This rank's ``(dp_rank, dp_size)``, the data partition its
            loader reads. Recorded with the per-rank loader/RNG state and
            checked on load, so a resume under a different data-parallel
            layout is refused even at the same world size. None records no
            layout and checks only the world size.
        weight_decay_scope: The run's ``optimizer.weight_decay_scope``. When set, every save
            records it in ``metadata.json``, and a load that restores optimizer state on any
            rank raises ``ValueError`` on every rank, before anything is loaded, when the
            checkpoint was saved under a different scope. A checkpoint that holds no optimizer
            state, such as a converted one or one saved before the first step, loads under any
            scope with a fresh optimizer. A checkpoint whose ``metadata.json`` records no scope
            counts as ``"exclude_norms_and_biases"``, and one without the file is refused, since
            it records nothing.
        lr_multipliers: The run's ``optimizer.lr_multipliers``. When set, every save records
            a non-empty one in ``metadata.json``, with the patterns of its modules and, without
            pipeline parallelism, the module each optimizer param group names. A load of a
            checkpoint saved with other multipliers or patterns raises ``ValueError`` on every
            rank when it restores the checkpoint's optimizer state on any rank, before anything
            is loaded, or the scheduler state in its ``train_state.pt``, before anything from
            that file is restored. A load that restores neither, such as a weights-only warm
            start (``exclude_keys=["optimizer", "train_state"]``), goes ahead without checking
            the record. A checkpoint that records none counts as saved without multipliers.
            One whose ``metadata.json`` cannot be read, or holds an invalid record, is refused
            the same way when multipliers are set; without them it loads as one saved without
            multipliers, with a warning, and only a record of some is refused. With multipliers
            set, a load that restores optimizer state into param groups laid out otherwise than
            at the save, a group of another module at a position included, raises on every rank
            before anything is loaded. A restored scheduler state carries the saved schedule on
            in every group, a group of a module the checkpoint holds no group of at the saved
            peak times its multiplier (see ``restore_train_state``).
        module_patterns: Module name to fnmatch patterns, such as ``VLMConfig.module_patterns``.
            Required for every module ``lr_multipliers`` lists.
        group_timeout_sec: Collective timeout of the gloo group the manager creates to order
            its saves across ranks, ``distributed.nccl_timeout_sec`` in training. None leaves
            PyTorch's default. It also bounds the agreement that follows each wait for an
            async write, so with ``checkpoint.wait_timeout_sec`` a rank that never reaches it
            cannot hold the others there longer.
    """

    def __init__(
        self,
        config: CheckpointConfig,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        process_group=None,
        pp_rank: int | None = None,
        dp_info: tuple[int, int] | None = None,
        weight_decay_scope: str | None = None,
        lr_multipliers: Mapping[str, float] | None = None,
        module_patterns: Mapping[str, Sequence[str]] | None = None,
        group_timeout_sec: float | None = None,
        pp_size: int | None = None,
    ) -> None:
        self._dp_info = dp_coordinates(dp_info) if dp_info is not None else None
        if dp_info is not None and self._dp_info is None:
            raise ValueError(
                f"dp_info must be (dp_rank, dp_size) ints with 0 <= dp_rank < dp_size, "
                f"got {dp_info!r}"
            )
        if pp_size is not None and (pp_rank is None or not 0 <= pp_rank < pp_size):
            raise ValueError(
                f"pp_size needs a pp_rank with 0 <= pp_rank < pp_size, got pp_rank={pp_rank!r} "
                f"and pp_size={pp_size!r}"
            )
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.checkpointed_optimizers: list[torch.optim.Optimizer] = [
            optimizer,
            *getattr(optimizer, "inner_optimizers", ()),
        ]
        self.base_dir = Path(config.dir)
        self._rank = dist.get_rank() if dist.is_initialized() else 0
        self._world_size = dist.get_world_size() if dist.is_initialized() else 1
        self._async_ckpt = AsyncCheckpointer(
            mode=config.async_mode, wait_timeout_sec=config.wait_timeout_sec
        )
        self._process_group = process_group
        self._pp_rank = pp_rank
        self._pp_size = pp_size
        self._weight_decay_scope = weight_decay_scope
        self._lr_multipliers = None if lr_multipliers is None else dict(lr_multipliers)
        listed = sorted(self._lr_multipliers or ())
        patterns = module_patterns or {}
        missing = [module for module in listed if module not in patterns]
        if missing:
            raise ValueError(f"lr_multipliers needs module_patterns for {missing}")
        self._lr_module_patterns = {module: sorted(set(patterns[module])) for module in listed}
        self._pending_dataloader_state: dict[str, Any] | None = None
        self._pending_dataloader_warm_start = False
        self._pending_dataloader_carried = False
        self._pending_dataloader_missing = False
        self._restored_extra: dict[str, Any] = {}
        self._restored_optimizer = False
        self._resumed_step: int | None = None
        self._accepted_global_batch: int | None = None
        self._resumed_from: dict[str, Any] | None = None
        self._loaded_checkpoint: Path | None = None
        self._rng_state_dropped = False
        self._pending_finalize: tuple[int, Path] | None = None
        self._inflight_dir: Path | None = None
        self._tracking_source: TrackingSource | None = None
        self._registrar: CheckpointRegistrar | None = None
        self._claim: str | None = None
        self._sidecar_lock = threading.Lock()
        self._sync_group: dist.ProcessGroup | None = None
        if dist.is_initialized():
            self._sync_group = cast(
                "dist.ProcessGroup",
                dist.new_group(backend="gloo")
                if group_timeout_sec is None
                else dist.new_group(backend="gloo", timeout=timedelta(seconds=group_timeout_sec)),
            )

    def _checkpoint_dir(self, step: int) -> Path:
        return self.base_dir / f"step_{step}"

    def _latest_link(self) -> Path:
        return self.base_dir / "latest"

    def _dcp_dir(self, ckpt_dir: Path) -> Path:
        """DCP shard directory for a checkpoint (per-stage subdir under PP)."""
        return ckpt_dir / f"pp{self._pp_rank}" if self._pp_rank is not None else ckpt_dir

    def _shard_dir(self, ckpt_dir: Path, layout: SavedLayout | None) -> Path:
        """The directory this rank reads ``ckpt_dir``'s DCP shards from, given its saved layout.

        ``layout`` is the one rank 0 found (see ``_agreed_load_dir``), so every rank takes the
        same branch. A flat checkpoint is read at its top, also by a pipeline stage, which
        loads its own layers and their optimizer state from it, and a stage checkpoint in this
        rank's ``pp{k}/``. With no layout, the shards are read where this run's own layout keeps
        them.

        Raises:
            ValueError: ``layout`` is a stage layout, and this run has no pipeline parallelism
                or a pipeline degree, ``pp_size``, other than the checkpoint's.
        """
        if layout is None:
            return self._dcp_dir(ckpt_dir)
        if layout.flat:
            return ckpt_dir
        if self._pp_rank is None:
            raise ValueError(
                f"{ckpt_dir} was {layout.describe()}, and this run has no pipeline parallelism, "
                f"so it reads one DCP index at the top of the checkpoint. "
                f"{_weights_route(ckpt_dir)}"
            )
        if self._pp_size is not None and layout.stages != self._pp_size:
            raise ValueError(
                f"{ckpt_dir} was {layout.describe()}, and this run has pp={self._pp_size}: each "
                f"stage reads the stage directory of its own number, and another degree gives "
                f"each stage other layers. {_weights_route(ckpt_dir)}"
            )
        return stage_dir(ckpt_dir, self._pp_rank)

    def _commit_latest(self, step: int, ckpt_dir: Path) -> None:
        """Atomically point `latest` at a now-durable checkpoint, register it, then prune.

        Rank 0 only. Called either inline (sync mode, DCP already durable) or
        deferred (async mode, after the flush future has resolved). Raises only
        while `latest` still names the previous checkpoint: once it names this
        one the checkpoint is committed, so an error while pruning is logged and
        the next commit prunes again. The new link is made under a temporary name of
        this host, process and call, so no other writer shares it, and is removed if
        the rename fails. The checkpoint's directories are synced before the rename, so
        what DCP and ``_write_train_state`` put there survives a crash once `latest` names
        it, and the base directory after it, so the rename does (see ``_sync_dir``).
        """
        _sync_checkpoint_dirs(ckpt_dir)
        self._point_latest(ckpt_dir)
        logger.info(f"Checkpoint committed: {ckpt_dir} (step={step})")
        self._register_committed(step, ckpt_dir)
        try:
            self._cleanup()
        except Exception as e:
            logger.warning(f"Could not prune old checkpoints after committing {ckpt_dir} ({e})")

    def _point_latest(self, ckpt_dir: Path) -> None:
        """Point `latest` at ``ckpt_dir`` in one rename, then sync the base directory.

        The new link is made under a temporary name of this host, process and call, so no other
        writer shares it, and is removed if the rename fails.
        """
        latest = self._latest_link()
        tag = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex}"
        tmp_link = latest.with_name(f"{latest.name}.{tag}.tmp")
        tmp_link.symlink_to(ckpt_dir.name)
        try:
            tmp_link.rename(latest)
        except BaseException:
            tmp_link.unlink(missing_ok=True)
            raise
        _sync_dir(latest.parent)

    def rewind(self, step: int, depth: int) -> tuple[Path | None, list[Path]]:
        """Make an earlier checkpoint the run's newest, for a rollback to it; collective.

        Rank 0 picks, among the complete ``step_N`` directories of ``checkpoint.dir`` (see
        ``is_complete_checkpoint``) with ``N <= step``, the ``depth``-th newest, or the oldest
        when there are fewer. It never picks one without ``train_state.pt``, such as an
        ``hf-to-dcp`` import: its load restores the weights alone, so the run would go on from
        its step with the schedule, data position and RNG streams of the step that tripped. Nor
        does it pick one whose ``train_state.pt`` records a NaN count, as the emergency checkpoint
        a shutdown writes inside a run of NaN steps does: that holds the weights from before the
        run under a later step, so a rollback to it would replay the rest of the run with no
        update before it trips again. ``depth`` counts the others alone. When there are fewer of
        them than ``depth``, a WARNING gives how many there are and how many it skipped for each
        reason: retention also counts the emergency checkpoints it skips, so a ``keep_last_n``
        equal to the depth can leave it short. It points `latest` at the checkpoint picked, as a
        commit does, then moves every ``step_N`` newer than it, complete or not, skipped or not,
        into ``rolled_back/<k>/`` of the directory, ``<k>`` the first number not taken there, and
        syncs both directories. So a requeued run resumes the checkpoint picked, retention counts
        none of the moved ones, and no later save writes into one of them. `latest` moves first,
        so a failure partway leaves it naming a complete checkpoint. Nothing is removed. Rank 0
        broadcasts what it did, or why it failed, over the manager's gloo group.

        Every rank must call this once no save is in flight, after ``wait()``.

        Returns:
            On every rank, the checkpoint picked and the directories moved, as their new paths;
            ``(None, [])`` when no complete checkpoint with a ``train_state.pt`` that records no
            NaN count has a step at or below ``step``, in which case nothing changes.

        Raises:
            Exception: On rank 0, what listing the checkpoints, reading a train state, pointing
                `latest` or a move raised, such as an ``OSError``.
            RuntimeError: On every other rank, naming rank 0's error.
        """
        outcome: list[dict[str, Any]] = [{"target": None, "moved": [], "error": None}]
        error: Exception | None = None
        if self._rank == 0:
            try:
                target, moved = self._rewind_on_rank_zero(step, depth)
                outcome[0] = {
                    "target": None if target is None else str(target),
                    "moved": [str(path) for path in moved],
                    "error": None,
                }
            except Exception as e:
                error = e
                outcome[0] = {
                    "target": None,
                    "moved": [],
                    "error": f"{type(e).__name__}: {_error_text(e)}",
                }
        if dist.is_initialized():
            run_keeping_own_error(
                lambda: dist.broadcast_object_list(outcome, src=0, group=self._sync_group),
                error,
                "Checkpoint rewind",
            )
        if error is not None:
            raise error
        if outcome[0]["error"] is not None:
            raise RuntimeError(f"Rank 0 could not rewind the checkpoints: {outcome[0]['error']}")
        target_path = outcome[0]["target"]
        moved_paths = [Path(path) for path in outcome[0]["moved"]]
        return (None if target_path is None else Path(target_path)), moved_paths

    def _rewind_on_rank_zero(self, step: int, depth: int) -> tuple[Path | None, list[Path]]:
        """Rank 0's part of ``rewind``: pick the checkpoint, point `latest` at it, move the rest."""
        found = _step_dirs(self.base_dir)
        complete = [
            (number, path)
            for number, path in found
            if number <= step and is_complete_checkpoint(path, self._pp_size)
        ]
        eligible: list[tuple[int, Path]] = []
        stateless = inside_nan_run = 0
        for number, path in reversed(complete):
            if not (path / _TRAIN_STATE_FILE).exists():
                stateless += 1
                logger.info(
                    f"Not rolling back to {path}: it has no {_TRAIN_STATE_FILE}, as an "
                    "hf-to-dcp import does, so its load would restore the weights alone"
                )
                continue
            nans = _saved_nan_count(path)
            if nans:
                inside_nan_run += 1
                logger.info(
                    f"Not rolling back to {path}: its train state records {nans} NaN steps in a "
                    "row, so a shutdown saved it inside a run of NaN steps"
                )
                continue
            eligible.append((number, path))
            if len(eligible) == depth:
                break
        if len(eligible) < depth:
            outcome = f"goes back to {eligible[-1][1]}" if eligible else "has none to go back to"
            logger.warning(
                f"A rollback at step {step} {outcome}: of the checkpoints in {self.base_dir} at "
                f"or before the step, {len(eligible)} can be rolled back to, fewer than "
                f"train.nan_rollback_depth = {depth}. It skipped {inside_nan_run} saved inside a "
                f"run of NaN steps and {stateless} without {_TRAIN_STATE_FILE}. Retention "
                "(checkpoint.keep_last_n) also counts the emergency checkpoints a rollback skips, "
                "so keep keep_last_n above the depth"
            )
        if not eligible:
            return None, []
        target_step, target = eligible[-1]
        latest = self._latest_link()
        if not latest.exists() or latest.resolve() != target.resolve():
            self._point_latest(target)
        newer = [path for number, path in found if number > target_step]
        if not newer:
            return target, []
        aside_root = self.base_dir / ROLLED_BACK_DIR
        index = 1
        while (aside_root / str(index)).exists():
            index += 1
        aside = aside_root / str(index)
        aside.mkdir(parents=True)
        moved: list[Path] = []
        for path in newer:
            with self._sidecar_lock:
                path.rename(aside / path.name)
            moved.append(aside / path.name)
            logger.info(f"Moved {path} to {aside / path.name}, after the rollback to {target}")
        _sync_dir(aside)
        _sync_dir(self.base_dir)
        return target, moved

    def claim_dir(self) -> None:
        """Make this run the owner of the checkpoint directory before it resumes or saves.

        Rank 0 records the run in ``<dir>/.owner`` (see ``claim_checkpoint_dir``), and
        every rank raises when that fails, so two live runs never share the directory.
        Once the directory is this run's, rank 0 removes the temp files that saves killed
        mid-write left in it (see ``_remove_stale_temp_files``). Rank 0 keeps its claim as
        soon as it holds it, before that sweep and the agreement, so a start that fails from
        there on, the sweep included, can release it (``release_dir``). Every rank must call
        this.
        """
        claims: list[str] = []
        error: BaseException | None = None
        if self._rank == 0:
            error = _attempt(lambda: claims.append(claim_checkpoint_dir(self.base_dir)))
            if error is None:
                self._claim = claims[0]
                error = _attempt(_remove_stale_temp_files, self.base_dir)
        self.agree(error, "Checkpoint directory claim")

    def release_dir(self) -> None:
        """Mark released the ``<dir>/.owner`` record that this rank's ``claim_dir`` wrote."""
        if self._claim is not None:
            release_checkpoint_dir(self.base_dir, self._claim)
            self._claim = None

    def _drain_pending_finalize(
        self,
        overwriting: Path | None = None,
        error: BaseException | None = None,
        agreed: bool = False,
    ) -> BaseException | None:
        """Commit a deferred async checkpoint once its flush is durable.

        Invoked on every rank after its pending DCP future has been awaited
        (next save() or an explicit wait()/flush), with the error that wait
        raised on this rank, if any. Under PP every rank first agrees that
        every stage's flush is durable, so a flush that failed on any rank
        raises on every rank and nothing is committed. Rank 0 then performs
        the symlink + cleanup; other ranks never touch the symlink, mirroring
        save(). A checkpoint pending in ``overwriting``, the directory a new
        save's flush is rewriting, is dropped uncommitted and unregistered;
        that save's own deferred commit points `latest` at it and registers it.

        With ``agreed`` the ranks have already agreed that every rank's flush
        ended well, as ``save()`` does before its own write (see
        ``_agree_to_write``), so no stage agreement runs.

        Returns the error this rank still has to report: ``error``, or the one
        rank 0's commit raised.
        """
        if self._pending_finalize is None:
            return error
        step, ckpt_dir = self._pending_finalize
        self._pending_finalize = None
        if not agreed:
            self._await_every_stage(error)
        if self._rank == 0 and error is None and ckpt_dir != overwriting:
            return _attempt(self._commit_latest, step, ckpt_dir)
        return error

    def _await_every_stage(self, error: BaseException | None) -> None:
        """Under PP, agree that every stage's DCP write is durable; a no-op otherwise.

        Each stage saves through its own process group, so this rank's write
        being durable covers its own stage only; without PP the save spans every
        rank. Every rank calls this once its own write has ended, with the error
        it raised, if any; under PP it then raises on every rank when any rank's
        write failed (see ``agree``).
        """
        if self._pp_rank is not None:
            self.agree(error)

    def agree(self, error: BaseException | None, what: str = "Checkpoint save") -> None:
        """Agree on the manager's dedicated gloo group that every rank's ``what`` succeeded.

        See ``agree_across_ranks``. The group is not the default process group
        that DCP's async-save background thread issues collectives on.
        """
        agree_across_ranks(error, what, group=self._sync_group)

    def _agree_to_write(
        self, error: BaseException | None, flush_error: BaseException | None
    ) -> None:
        """Agree, before any rank dispatches a save's DCP write, that every rank can make it.

        Every rank passes what its part of the save raised so far: ``error`` from creating
        the checkpoint's directories or building the state DCP writes (see
        ``_prepare_save``), and ``flush_error`` from the wait for its previous async write.
        One all-reduce on the manager's gloo group tells every rank which ranks failed, and
        whether any rank's previous write did, so a failure on one rank stops every rank
        before DCP's collectives, which that rank would never join.

        On a failure every rank first settles the checkpoint still waiting for its
        ``latest`` commit: rank 0 commits it when every rank's write of it ended well, and
        it is dropped when any rank's failed, or was still running when the wait for it ran
        out of ``checkpoint.wait_timeout_sec`` (``CheckpointWriteTimeout``). Then a rank with
        an error re-raises its own, and every other rank raises a ``RuntimeError`` naming the
        ranks that failed (see ``agree``). If the all-reduce itself raises, that checkpoint
        stays pending, and a rank with an error still raises its own, with the all-reduce's
        failure in a note (see ``run_keeping_own_error``).
        """
        own = error if error is not None else flush_error
        if error is not None and flush_error is not None:
            logger.warning(
                f"The previous async checkpoint write also failed on this rank: "
                f"{type(flush_error).__name__}: {_error_text(flush_error)}"
            )
        failed: list[int] = []
        flush_failed = flush_error is not None
        if dist.is_initialized():
            flags = torch.zeros(2, dist.get_world_size(self._sync_group), dtype=torch.int32)
            rank = dist.get_rank(self._sync_group)
            flags[0, rank] = int(own is not None)
            flags[1, rank] = int(flush_failed)
            run_keeping_own_error(
                lambda: dist.all_reduce(flags, group=self._sync_group), own, "Checkpoint save"
            )
            failed = flags[0].nonzero().flatten().tolist()
            flush_failed = bool(flags[1].any())
        if own is None and not failed:
            return
        if flush_failed:
            self._pending_finalize = None
        else:
            commit_error = self._drain_pending_finalize(agreed=True)
            if commit_error is not None:
                logger.warning(
                    f"Could not commit the previous checkpoint after a save failed before its "
                    f"write: {type(commit_error).__name__}: {_error_text(commit_error)}"
                )
        if own is not None:
            raise own
        raise RuntimeError(f"Checkpoint save failed on ranks {failed}")

    def _prepare_save(
        self, ckpt_dir: Path, dcp_dir: Path
    ) -> tuple[dict[str, Any], ExpertLayout | None]:
        """Create ``ckpt_dir`` and ``dcp_dir``; return the state DCP writes there, and its layout.

        This rank's part of ``save()`` before the write. It makes no collective call, so the
        ranks agree on its outcome once (see ``_agree_to_write``). Under expert parallelism
        each rank's experts are placed among all of them (see ``ExpertLayout``), and the
        layout that placed them comes back with the state; otherwise the layout is ``None``.
        """
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        dcp_dir.mkdir(parents=True, exist_ok=True)
        dcp_state: dict[str, Any] = {"model": get_model_state_dict(self.model)}
        if any(optimizer.state for optimizer in self.checkpointed_optimizers):
            optim_state = get_optimizer_state_dict(self.model, self.checkpointed_optimizers)
            dcp_state["optimizer"] = optim_state
            dcp_state[_NEVER_STEPPED_KEY] = _never_stepped_record(optim_state)
        layout = expert_layout(self.model)
        if layout is not None:
            dcp_state = layout.to_global(dcp_state)
        return dcp_state, layout

    def _present_experts(
        self,
        dcp_state: dict[str, Any],
        load_from: Path,
        saved_keys: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], ExpertLayout | None]:
        """``dcp_state`` as the checkpoint holds it, and the layout that translated it.

        Under expert parallelism each rank's experts are placed among all of them (see
        ``ExpertLayout``); otherwise ``dcp_state`` comes back with ``None``. Before a load
        from ``load_from``, a checkpoint whose MoE layers hold fewer experts than the
        model's, or hold them in the other expert layout, packed or not, is refused (see
        ``check_saved_experts``), reading its DCP index unless ``saved_keys`` holds it. Every
        rank must call this: they agree on the outcome before DCP's collectives, so a rank
        that fails raises on every rank.
        """
        layout = expert_layout(self.model)
        check = any(True for _ in moe_layers(self.model))
        if layout is None and not check:
            return dcp_state, None

        def present() -> dict[str, Any]:
            if check:
                saved = saved_keys or _dcp_keys(load_from)
                check_saved_experts(self.model, saved, load_from)
            return layout.to_global(dcp_state) if layout is not None else dcp_state

        presented: list[dict[str, Any]] = []
        self.agree(_attempt(lambda: presented.append(present())), "Checkpoint load")
        return presented[0], layout

    def _check_model_fits(
        self,
        dcp_state: STATE_DICT_TYPE,
        every_rank: Iterable[str],
        dcp_dir: Path,
        restaged: bool,
        saved_keys: Mapping[str, Any],
        planner: _NeverSteppedStatePlanner,
    ) -> None:
        """Refuse, on every rank before any tensor is read, a checkpoint of another model.

        ``dcp_state`` is the state a load reads from ``dcp_dir``, as the checkpoint holds it
        (see ``_present_experts``), ``planner`` the planner it reads it with, and
        ``every_rank`` names, as the checkpoint does, the experts that every expert-parallel
        rank of this rank's layers holds. Every rank sends rank 0 the index it reads with the
        global shape of each model entry, keyed as DCP's load planner reads the state it is
        left with (see ``_NeverSteppedStatePlanner.read_state``) from that index (see
        ``_held_model_entries``), which takes the index from ``saved_keys``, this rank's read
        of ``dcp_dir``, or reads it when that is empty and the planner's layout depends on it.
        Rank 0 reads each index once, or takes ``saved_keys``, and compares it with what the
        ranks that read it load together: every expert-parallel rank's experts and, when
        ``restaged``, every pipeline stage's layers. A model tensor the index holds that none
        of them loads, as a deeper model's layer, a tensor of another size, or a tensor a rank
        loads that the index lacks, as the router of an MoE layer that the checkpoint holds as
        a dense one, refuses the load, and rank 0 broadcasts the verdict, so every rank raises
        the same error or goes on. A pipeline stage that loads a checkpoint saved without
        pipeline parallelism outside a process group holds only its own layers, so the tensors
        the index holds beyond them are not counted. With
        ``checkpoint.ignore_extra_model_tensors``, rank 0 warns of the tensors no rank loads,
        which stay unread, and only a size change or a tensor an index lacks refuses. A refusal
        names that flag only when the indexes hold every tensor the ranks load, each at its
        size, so the flag would let the load through.

        A rank that cannot list its entries still enters every collective, sending why in
        their place, and rank 0 still broadcasts a verdict when comparing them fails, with why
        in its place: the rank that failed raises its own error and every other rank a
        ``RuntimeError`` naming it. If one of these collectives itself raises, a rank with an
        error still raises its own, as rank 0 does its refusal, with the collective's failure
        in a note (see ``run_keeping_own_error``).

        Raises:
            ValueError: The checkpoint does not fit the model.
            Exception: On a rank that could not list its entries, or on rank 0 when comparing
                them failed, that error.
            RuntimeError: On every other rank, naming the ranks that failed; on every rank when
                rank 0 could not read an index.
        """
        local_error: Exception | None = None
        held: dict[str, tuple[int, ...] | None] | str
        try:
            held = _held_model_entries(
                planner.read_state(dcp_state, saved_keys),
                every_rank,
                lambda: saved_keys or _dcp_keys(dcp_dir),
            )
        except Exception as e:
            local_error = e
            held = f"{type(e).__name__}: {_error_text(e)}"
        mine = (str(dcp_dir), held)
        distributed = dist.is_initialized()
        gathered: list[Any] | None = [mine]
        if distributed:
            gathered = [None] * dist.get_world_size(self._sync_group) if self._rank == 0 else None
            run_keeping_own_error(
                lambda: dist.gather_object(mine, gathered, dst=0, group=self._sync_group),
                local_error,
                "Checkpoint load",
            )
        outcome: list[Exception | None] = [None]
        comparison_error: Exception | None = None
        if gathered is not None:
            try:
                known = {str(dcp_dir): saved_keys} if saved_keys else {}
                outcome[0] = self._model_misfit_error(gathered, known, restaged and not distributed)
            except Exception as e:
                comparison_error = e
                outcome[0] = RuntimeError(
                    "Rank 0 could not compare the checkpoint with this run's model: "
                    f"{type(e).__name__}: {_error_text(e)}"
                )
        if distributed:
            own = local_error if local_error is not None else comparison_error
            run_keeping_own_error(
                lambda: dist.broadcast_object_list(outcome, src=0, group=self._sync_group),
                own if own is not None else outcome[0],
                "Checkpoint load",
            )
        for error in (local_error, comparison_error, outcome[0]):
            if error is not None:
                raise error

    def _model_misfit_error(
        self,
        gathered: Sequence[tuple[str, Mapping[str, tuple[int, ...] | None] | str]],
        known: Mapping[str, Mapping[str, Any]],
        lone_stage: bool,
    ) -> Exception | None:
        """Rank 0's verdict for ``_check_model_fits``: the error every rank raises, or None.

        ``gathered`` holds, by rank, each rank's index and the shapes of the model entries it
        loads from it, or why it could not list them; ``known`` holds the indexes already read,
        by directory. With ``lone_stage`` the entries are one pipeline stage's part of the
        model the index holds, so tensors none of them loads are expected and not counted.
        """
        failed = {rank: held for rank, (_, held) in enumerate(gathered) if isinstance(held, str)}
        if failed:
            first = min(failed)
            return RuntimeError(
                f"Comparing the model with the checkpoint failed on ranks {sorted(failed)}: "
                f"rank {first}: {failed[first]}"
            )
        listed = [(index, held) for index, held in gathered if not isinstance(held, str)]
        held_by_index: dict[str, dict[str, tuple[int, ...] | None]] = {}
        for index, held in listed:
            merged = held_by_index.setdefault(index, {})
            for key, shape in held.items():
                if merged.get(key) is None:
                    merged[key] = shape
        verdicts: list[tuple[str, list[str], list[str], list[str]]] = []
        for index, held in held_by_index.items():
            try:
                saved = known.get(index) or _dcp_keys(Path(index))
            except Exception as e:
                return RuntimeError(
                    f"Rank 0 could not read the DCP index in {index} to compare it with this "
                    f"run's model: {type(e).__name__}: {_error_text(e)}"
                )
            extra, resized, missing = _model_misfit(held, saved)
            verdicts.append((index, [] if lone_stage else extra, resized, missing))
        complete = not any(resized or missing for _, _, resized, missing in verdicts)
        ignore_extra = self.config.ignore_extra_model_tensors
        if complete and ignore_extra:
            for index, extra, _, _ in verdicts:
                if extra:
                    logger.warning(
                        f"{index} holds {len(extra)} model tensors this run's model does not "
                        f"have, such as {extra[:5]}; they are left unread, since "
                        "checkpoint.ignore_extra_model_tensors is set"
                    )
            return None
        refusals = [
            _misfit_message(Path(index), [] if ignore_extra else extra, resized, missing, complete)
            for index, extra, resized, missing in verdicts
            if (extra and not ignore_extra) or resized or missing
        ]
        return ValueError(" ".join(refusals)) if refusals else None

    def set_tracking_source(self, source: TrackingSource | None) -> None:
        """Record the logging runs ``source`` reports in every later ``metadata.json``.

        ``source`` returns one JSON-ready record per live run, and is called on rank 0 only,
        inside ``save()``, so it must return promptly. The ``tracking`` key is omitted when it
        reports none, raises, or returns what JSON cannot write. ``None`` detaches it.
        """
        if source is not None and not callable(source):
            raise TypeError(
                f"tracking source must be callable or None, got {type(source).__name__}"
            )
        self._tracking_source = source

    def set_checkpoint_registrar(self, registrar: CheckpointRegistrar | None) -> None:
        """Record every later checkpoint with the logging backends through ``registrar``.

        Both of its methods run on rank 0 only. ``checkpoint_fields`` is asked inside ``save()``
        when a backend has a live run, and its fields join that save's ``tracking`` records.
        ``register_checkpoint`` gets each checkpoint once it is committed, with a
        ``record(backend, fields)`` that later adds fields to that backend's record, atomically
        and from any thread. A registrar that raises, or answers what a record cannot hold, costs
        only those fields or that registration, never the save or the commit. ``None`` detaches it.
        """
        if registrar is not None and not all(
            callable(getattr(registrar, name, None))
            for name in ("checkpoint_fields", "register_checkpoint")
        ):
            raise TypeError(
                "checkpoint registrar must have callable checkpoint_fields and "
                f"register_checkpoint, or be None; got {type(registrar).__name__}"
            )
        self._registrar = registrar

    def _with_checkpoint_fields(
        self, tracking: list[dict[str, str]], step: int
    ) -> list[dict[str, str]]:
        """``tracking`` plus the fields each backend adds for this save; as given if none."""
        if self._registrar is None:
            return tracking
        try:
            added = self._registrar.checkpoint_fields(step)
            if not isinstance(added, dict):
                raise TypeError(f"expected a dict of fields by backend, got {type(added).__name__}")
            merged = [{**entry, **added.get(entry["backend"], {})} for entry in tracking]
            if not all(_string_fields(entry) for entry in merged):
                raise TypeError("fields must be strings")
        except Exception as e:
            logger.warning(
                "Could not add the checkpoint fields of step %s: %s", step, _error_text(e)
            )
            return tracking
        return merged

    def _sidecar_text(self, meta: dict[str, Any]) -> str:
        """``meta`` as JSON, plus the run's ``weight_decay_scope`` when the manager has one, its
        ``lr_multipliers`` and their ``lr_module_patterns`` when it has a non-empty one, with
        the module of each checkpointed param group as ``lr_group_modules`` when every rank
        holds rank 0's groups, as without pipeline parallelism, the pipeline degree as ``pp``
        when the manager has one, and the live tracking runs when the source can supply them.

        Everything that depends on the source sits inside one guard: it runs on rank 0 alone,
        so a raise here would strand the other ranks. A bad source costs the ``tracking`` key.
        """
        if self._pp_size is not None:
            meta = {**meta, PP_DEGREE_KEY: self._pp_size}
        if self._weight_decay_scope is not None:
            meta = {**meta, "weight_decay_scope": self._weight_decay_scope}
        if self._lr_multipliers:
            meta = {
                **meta,
                "lr_multipliers": dict(sorted(self._lr_multipliers.items())),
                "lr_module_patterns": dict(sorted(self._lr_module_patterns.items())),
            }
            if self._pp_rank is None:
                meta["lr_group_modules"] = [
                    group.get("module")
                    for optimizer in self.checkpointed_optimizers
                    for group in optimizer.param_groups
                ]
        if self._tracking_source is not None:
            try:
                tracking = self._tracking_source()
                if tracking:
                    if not _names_backends(tracking):
                        raise TypeError("expected a list of mappings that each name a backend")
                    tracking = self._with_checkpoint_fields(tracking, meta["step"])
                    return json.dumps({**meta, "tracking": tracking}, indent=2)
            except Exception as e:
                logger.warning(
                    "Could not record the tracking runs in %s: %s", _METADATA_FILE, _error_text(e)
                )
        return json.dumps(meta, indent=2)

    def _register_committed(self, step: int, ckpt_dir: Path) -> None:
        """Hand a just-committed checkpoint to the registrar, which must not block."""
        if self._registrar is None:
            return
        try:
            self._registrar.register_checkpoint(
                step, ckpt_dir, partial(self._record, step, ckpt_dir)
            )
        except Exception as e:
            logger.warning(
                "Could not register %s with the tracking backends: %s",
                ckpt_dir.name,
                _error_text(e),
            )

    def _record(self, step: int, ckpt_dir: Path, backend: str, fields: dict[str, str]) -> None:
        """Add ``fields`` to ``backend``'s record in the ``metadata.json`` of step ``step``.

        The registrar's ``record``: callable from any thread, and it never raises. The file is read
        and replaced atomically under the sidecar lock, so a reader always sees a whole file and an
        amend never overwrites a newer save of the step, and its directory is synced after, so the
        amend survives a crash. Only an existing record in that step's own sidecar is amended: a
        checkpoint removed since, or saved without that backend's record, is skipped quietly.
        """
        path = ckpt_dir / _METADATA_FILE
        try:
            if not isinstance(backend, str) or not _string_fields(fields):
                raise TypeError("expected a backend name and fields of strings")
            with self._sidecar_lock:
                try:
                    meta = json.loads(path.read_text())
                except FileNotFoundError:
                    logger.debug("%s is gone; the %s fields are not recorded", path, backend)
                    return
                if not isinstance(meta, dict) or meta.get("step") != step:
                    raise ValueError(f"it is not the metadata of step {step}")
                tracking = meta.get("tracking")
                if not _names_backends(tracking) or all(e["backend"] != backend for e in tracking):
                    logger.debug("%s has no %s record; its fields are not recorded", path, backend)
                    return
                meta["tracking"] = [
                    {**entry, **fields} if entry["backend"] == backend else entry
                    for entry in tracking
                ]
                _replace_file(path, json.dumps(meta, indent=2))
                _sync_dir(ckpt_dir)
        except Exception as e:
            logger.warning(
                "Could not record the %s fields in %s: %s", backend, path, _error_text(e)
            )

    def _gather_rank_states(
        self, dataloader: Any | None, error: BaseException | None
    ) -> tuple[dict[str, Any] | None, BaseException | None]:
        """Collect every rank's own loader/RNG payload into a versioned envelope.

        Collective: every rank calls it once per ``save()``, whatever its own part of
        the save has raised so far, which it passes as ``error``. Uses the dedicated gloo
        group so the gather cannot interleave with DCP collectives an in-flight async
        flush is issuing on the default group from its background thread. Each rank
        captures and serializes its payload before the gather, and a rank whose capture
        raises enters the gather with no payload, so no rank is left waiting in it.
        Entries are keyed by each payload's own global rank rather than by gather
        position, so the envelope is correct under any group ordering. Each rank's
        ``dp_info`` rides along to record the data-parallel layout. If the gather itself
        raises, a rank with ``error``, or else with an error from its own capture, still
        raises that error, with the gather's failure in a note (see
        ``run_keeping_own_error``).

        Returns:
            The envelope and ``None``; or ``None`` and the error this rank reports:
            what its own capture raised, a ``RuntimeError`` naming the ranks whose
            capture failed, or what building the envelope raised, which every rank
            meets alike since it builds from the same gathered payloads.
        """
        payload: bytes | None = None
        capture_error: Exception | None = None
        try:
            payload = pickle.dumps(capture_rank_state(dataloader))
        except Exception as e:
            capture_error = e
        mine = (self._rank, self._dp_info, payload)
        gathered: list[Any] = [mine]
        if dist.is_initialized():
            gathered = [None] * self._world_size
            run_keeping_own_error(
                lambda: dist.all_gather_object(gathered, mine, group=self._sync_group),
                error if error is not None else capture_error,
                "Checkpoint save",
            )
        if capture_error is not None:
            return None, capture_error
        failed = sorted(int(rank) for rank, _, data in gathered if data is None)
        if failed:
            return None, RuntimeError(
                f"Checkpoint save failed on ranks {failed}: they could not capture their "
                f"dataloader/RNG state"
            )
        try:
            return self._build_envelope(gathered), None
        except Exception as e:
            return None, e

    def _build_envelope(self, gathered: list[Any]) -> dict[str, Any]:
        """The per-rank envelope from every rank's ``(rank, dp_info, serialized payload)``."""
        entries = {int(rank): pickle.loads(data) for rank, _, data in gathered}
        coords = {int(rank): dp for rank, dp, _ in gathered}
        layout = coords if all(dp is not None for dp in coords.values()) else None
        return build_per_rank_envelope(entries, world_size=self._world_size, data_parallel=layout)

    def _gather_rank_checks(
        self, envelope: Any
    ) -> tuple[dict[int, tuple[int, int]] | None, dict[int, str | None]]:
        """This run's data-parallel layout, and what each rank's CUDA generator makes of the
        envelope's ``torch_cuda`` captures.

        Collective on the dedicated gloo group: each rank knows only its own
        coordinates, and only a rank's own CUDA generator can say whether it
        takes a saved capture, while the envelope check needs every rank's of
        both so every rank reaches the same verdict. One gather carries both.
        A rank's CUDA check (``cuda_rng_problem``) sets every saved rank's
        capture on a throwaway generator where CUDA is available, never raises,
        and is None elsewhere.

        Returns:
            Global rank -> ``(dp_rank, dp_size)``, or None if unknown; and global
            rank -> why its CUDA generator refused a capture, or None.
        """
        mine = (self._rank, self._dp_info, cuda_rng_problem(envelope, self._rank))
        gathered: list[Any] = [mine]
        if dist.is_initialized():
            gathered = [None] * self._world_size
            dist.all_gather_object(gathered, mine, group=self._sync_group)
        coords = {int(rank): dp for rank, dp, _ in gathered}
        problems = {int(rank): problem for rank, _, problem in gathered}
        layout = coords if all(dp is not None for dp in coords.values()) else None
        return layout, problems

    def _per_rank_view(
        self, train_state: dict[str, Any], ckpt_dir: Path
    ) -> tuple[dict[str, Any], bool]:
        """This rank's view of the broadcast train state on an exact resume.

        A checkpoint with a per-rank envelope: the view replaces the legacy
        single-copy ``rng``/``dataloader`` keys (always rank 0's) with this
        rank's own entry, selected by global rank. With an envelope it gathers
        the current data-parallel layout and each rank's check of the saved
        CUDA RNG captures in one collective (see ``_gather_rank_checks``), so
        every rank must call it. ``load()`` calls it after the train-state
        broadcast, which every rank must reach, and after the checks of the
        broadcast state, which every rank passes or fails together; whether to
        gather depends on the broadcast state alone, so no rank waits in the
        gather for one that failed earlier in ``load()``. A sound envelope saved on another
        world size or data-parallel layout refuses the load unless
        ``checkpoint.ignore_rank_state_mismatch`` downgrades it to a warning
        (see ``_resume_past_mismatch``). An envelope that is malformed,
        incomplete or of a newer schema version refuses it with the flag or
        without, naming ``ckpt_dir`` and the warm start that goes on without
        that state (see ``_unusable_rank_state``). The envelope check reads only
        state every rank shares, so all ranks restore, refuse or keep the data
        position together, before any rank restores loader or RNG state. A
        legacy checkpoint (no envelope) keeps its old behavior, rank 0's single
        copy restoring on every rank, unless that flag is set (see
        ``_resume_without_rank_state``).

        Returns:
            The view, and whether its ``dataloader`` state is a saved data
            position carried onto a changed topology (see
            ``saved_data_position``) rather than this rank's own state.

        Raises:
            RankStateMismatchError: A sound envelope saved on another world size or
                data-parallel layout, without ``checkpoint.ignore_rank_state_mismatch``.
            ValueError: An envelope that is malformed, incomplete or of a newer schema
                version, with the flag or without.
        """
        envelope = train_state.get(PER_RANK_KEY)
        if envelope is None:
            if self.config.ignore_rank_state_mismatch:
                return self._resume_without_rank_state(train_state)
            if self._world_size > 1 and self._rank == 0:
                logger.info(
                    "Checkpoint has no per-rank state (legacy format); rank 0's "
                    "dataloader/RNG state restores on every rank"
                )
            return train_state, False
        view = {k: v for k, v in train_state.items() if k not in ("rng", "dataloader")}
        layout, cuda_problems = self._gather_rank_checks(envelope)
        try:
            entry = select_rank_state(
                envelope,
                rank=self._rank,
                world_size=self._world_size,
                data_parallel=layout,
                cuda_problems=cuda_problems,
            )
        except RankStateMismatchError as e:
            if not self.config.ignore_rank_state_mismatch:
                raise
            return self._resume_past_mismatch(view, envelope, e)
        except ValueError as e:
            raise ValueError(_unusable_rank_state(ckpt_dir, e)) from e
        view["rng"] = entry["rng"]
        if "dataloader" in entry:
            view["dataloader"] = entry["dataloader"]
        return view, False

    def _resume_past_mismatch(
        self, view: dict[str, Any], envelope: Any, error: RankStateMismatchError
    ) -> tuple[dict[str, Any], bool]:
        """The view when ``checkpoint.ignore_rank_state_mismatch`` lets a changed topology through.

        ``select_rank_state`` raises ``RankStateMismatchError`` only for an
        envelope that is sound on the topology that saved it, so the data
        position is kept: the view holds the saved loader state this rank
        resumes from, rank 0's, or for a stream on the saved data-parallel size
        the one its own data-parallel rank saved (see ``saved_data_position``),
        which ``apply_dataloader_state`` resumes on every rank where the loaders
        can place it on this layout. Where one cannot, every rank refuses the
        resume, unless ``checkpoint.allow_data_restart`` lets every rank start
        the data at its first sample. No RNG state is restored, which
        ``rng_state_dropped`` reports, so the run seeds the random streams anew from
        ``train.seed`` and the resumed step (``reseed_dropped_rng_state``). Whether a position is
        kept depends only on the broadcast envelope and the configured layout, so
        every rank keeps it or none does.
        """
        self._rng_state_dropped = True
        reason = error.mismatch
        position = saved_data_position(envelope, self._dp_info)
        if position is None:
            logger.warning(
                f"Resuming on a changed topology because checkpoint.ignore_rank_state_mismatch="
                f"true: {reason}. The checkpoint holds no data position. Dropped: every "
                f"rank's saved RNG state, so the run seeds the random streams anew from "
                f"train.seed and the resumed step. Model, optimizer, scheduler and step "
                f"resume."
            )
            return view, False
        view["dataloader"] = position
        logger.warning(
            f"Resuming on a changed topology because checkpoint.ignore_rank_state_mismatch="
            f"true: {reason}. Kept: the saved data position, which every rank resumes from "
            f"where the loaders can place it on this layout, a stream on the saved "
            f"data-parallel size from the position its own data-parallel rank saved. Dropped: "
            f"every rank's saved RNG state, so the run seeds the random streams anew from "
            f"train.seed and the resumed step. Model, optimizer, scheduler and step resume."
        )
        return view, True

    def _resume_without_rank_state(
        self, train_state: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """The view of a checkpoint with no per-rank state under ``ignore_rank_state_mismatch``.

        Such a checkpoint, saved before per-rank state was recorded, cannot show
        whether the world size or data-parallel layout changed, so the flag
        resumes it as if they had: the view keeps rank 0's single-copy data
        position, which ``apply_dataloader_state`` resumes on every rank where
        the loader can place it on this layout and refuses where it cannot,
        unless ``checkpoint.allow_data_restart`` restarts the data, and drops
        rank 0's RNG state, which ``rng_state_dropped`` reports, so the run seeds
        the random streams anew from ``train.seed`` and the resumed step
        (``reseed_dropped_rng_state``). Reads only the broadcast train state, so every
        rank resumes alike.
        """
        self._rng_state_dropped = True
        view = {k: v for k, v in train_state.items() if k != "rng"}
        carried = "dataloader" in view
        kept = (
            "Kept: rank 0's data position, which every rank resumes from where its loader "
            "can place it on this layout. "
            if carried
            else ""
        )
        logger.warning(
            f"The checkpoint holds no per-rank state, so whether the world size or "
            f"data-parallel layout changed is unknown, and checkpoint."
            f"ignore_rank_state_mismatch=true resumes it as if they did. {kept}Dropped: "
            f"rank 0's saved RNG state, so the run seeds the random streams anew from "
            f"train.seed and the resumed step."
        )
        return view, carried

    def save(
        self,
        step: int,
        tokens_seen: int = 0,
        scheduler: Any | None = None,
        dataloader: Any | None = None,
        extra: dict | None = None,
    ) -> None:
        """Save a checkpoint at the given step.

        A save of a step that is already saved writes into the same ``step_N``. Its
        ``train_state.pt`` and ``metadata.json`` are replaced atomically, but DCP rewrites the
        shard files in place, so a save killed during that write can leave a checkpoint that
        does not load, under a ``latest`` that may name it. The training loop saves each step
        at most once per run, and a run whose load resumed step 0 (see ``resumed_step``) does
        not save step 0 again.

        An optimizer that evaluates at another point than it trains at, as schedule-free
        AdamW does, has the model saved at its evaluation point, the averaged weights ``x``,
        so every reader of the model entry alone gets them; the parameters are back at the
        training point when this returns, and ``load`` rebuilds that point. The swap back
        runs as soon as ``AsyncCheckpointer.save`` returns, which is safe only because the
        state is staged by then: both async modes stage synchronously, so every tensor is
        copied to CPU memory before ``dcp.async_save`` returns. The ``async`` mode passes
        no stager and gets torch's default,
        ``DefaultStager(StagingOptions(False, False, False, False))``;
        ``async_with_pinned_mem`` passes its pinned ``DefaultStager``, built with
        ``use_async_staging=False``, whose ``stage`` waits for its copies to finish. An
        asynchronous stager would let the write read the parameters after the swap back,
        so adding one means moving the swap back after staging completes.

        Under expert parallelism each EP rank holds a copy of every weight outside the
        routed experts. The training step keeps the copies equal, but a model stepped
        without ``average_non_expert_grads_`` can hold copies that differ in the last
        bits. DCP writes each chunk that several ranks hold from one of them, by default
        the one with the least to write so far, which could join chunks of different
        copies into one tensor. An EP save writes each such chunk from its lowest rank
        instead, so the checkpoint holds one EP rank's copy whole.

        Before any rank dispatches the write, every rank creates the checkpoint's directories,
        builds the state DCP writes and waits for its previous async write, and the ranks
        agree on the outcome (see ``_agree_to_write``). A failure on one rank, such as a full
        disk at ``mkdir``, then raises on every rank at once: no rank writes this step, and
        ``latest`` never names it. With ``checkpoint.wait_timeout_sec``, a previous write
        still running when the wait for it runs out is such a failure: that rank raises
        ``CheckpointWriteTimeout``, the previous checkpoint is never committed, and its
        write stays pending.

        Args:
            step: Current training step.
            tokens_seen: Total tokens processed.
            scheduler: LR scheduler to save.
            dataloader: Stateful dataloader to save.
            extra: Additional metadata.
        """
        ckpt_dir = self._checkpoint_dir(step)
        dcp_dir = self._dcp_dir(ckpt_dir)

        with _evaluation_point(self.optimizer):
            prepared: list[tuple[dict[str, Any], ExpertLayout | None]] = []
            error = _attempt(lambda: prepared.append(self._prepare_save(ckpt_dir, dcp_dir)))
            flush_error = _attempt(self._async_ckpt.wait)
            self._agree_to_write(error, flush_error)
            dcp_state, layout = prepared[0]
            self._inflight_dir = ckpt_dir
            save = self._async_ckpt.save
            if layout is not None:
                save = partial(save, planner=DefaultSavePlanner(dedup_save_to_lowest_rank=True))
            error = _attempt(
                save,
                dcp_state,
                checkpoint_id=str(dcp_dir),
                process_group=self._process_group,
            )

        sync_mode = self.config.async_mode == AsyncCheckpointMode.disabled

        drain_error = self._drain_pending_finalize(overwriting=ckpt_dir, agreed=True)
        if drain_error is not None:
            error = drain_error

        per_rank, gather_error = self._gather_rank_states(dataloader, error)
        if error is None:
            error = gather_error

        if self._rank == 0 and error is None:
            error = _attempt(
                self._write_train_state,
                ckpt_dir,
                step,
                tokens_seen,
                scheduler,
                dataloader,
                extra,
                per_rank,
            )

        if sync_mode:
            self._await_every_stage(error)
            if self._rank == 0 and error is None:
                error = _attempt(self._commit_latest, step, ckpt_dir)

        self.agree(error)

        if not sync_mode:
            self._pending_finalize = (step, ckpt_dir)

    def _write_train_state(
        self,
        ckpt_dir: Path,
        step: int,
        tokens_seen: int,
        scheduler: Any | None,
        dataloader: Any | None,
        extra: dict | None,
        per_rank: dict[str, Any] | None = None,
    ) -> None:
        """Write ``train_state.pt`` and ``metadata.json`` into ``ckpt_dir``: rank 0's save() part.

        Each replaces its file atomically (see ``_replace_file``), so a save killed while it
        writes them, a save of a step that is already saved included, leaves the files it found.
        ``_commit_latest`` syncs ``ckpt_dir`` before `latest` names it, so both renames survive a
        crash once the checkpoint is committed.

        ``extra["vlm_freeze"]``, when present, is recorded in ``metadata.json`` as given:
        ``canonical_freeze_meta`` has already sorted and deduplicated it, so the comparison
        on load does not depend on order. ``extra["plugins"]`` and ``extra["global_batch"]``,
        when present, are recorded there too, for ``load`` to compare before reading any
        state. A run started from ``checkpoint.resume_path`` records its lineage in both files
        as ``resumed_from`` (see ``resumed_from``), whatever ``extra`` holds.

        ``per_rank`` is the envelope ``save()`` gathered from every rank; omitting it writes
        a legacy train state carrying rank 0's loader/RNG state only.
        """
        if self._resumed_from is not None:
            extra = {**(extra or {}), _RESUMED_FROM_KEY: dict(self._resumed_from)}
        train_state = build_train_state(
            step=step,
            tokens_seen=tokens_seen,
            scheduler=scheduler,
            dataloader=dataloader,
            extra=extra,
            per_rank=per_rank,
        )
        _replace_file(ckpt_dir / _TRAIN_STATE_FILE, partial(torch.save, train_state))
        meta: dict[str, Any] = {"step": step, "tokens_seen": tokens_seen}
        for key in ("vlm_freeze", "plugins", "global_batch", _RESUMED_FROM_KEY):
            if extra is not None and key in extra:
                meta[key] = extra[key]
        text = self._sidecar_text(meta)
        with self._sidecar_lock:
            _replace_file(ckpt_dir / _METADATA_FILE, text)

    @property
    def has_pending_save(self) -> bool:
        """Whether ``wait()`` has an async save to drain or a ``latest`` commit to make.

        Always False with synchronous saves, which commit inside ``save()``.
        """
        return self._async_ckpt.is_pending or self._pending_finalize is not None

    @property
    def flushing(self) -> bool:
        """Whether this rank's background write of the pending async save is still running.

        Never blocks. False with synchronous saves, and once the write has ended, whether
        it succeeded or failed. The training loop reduces it over every rank at each step
        and, once no rank's write is still running, calls ``wait()``, which moves
        ``latest`` to the save then rather than at the next save.
        """
        return self._async_ckpt.is_flushing

    def wait(self) -> None:
        """Block until any pending async checkpoint save completes.

        Once the flush is durable, commit its deferred `latest` symlink +
        cleanup. The training loop calls this at the first step boundary at
        which no rank's write is still running (see ``flushing``), and after
        the loop exits, so the final checkpoint's `latest` is committed before
        process teardown. A flush that failed on any rank raises on every
        rank, and nothing is committed.

        With ``checkpoint.wait_timeout_sec``, a write still running when the
        wait for it runs out raises ``CheckpointWriteTimeout`` on that rank,
        and the agreement that follows on the manager's gloo group, whose
        timeout is ``group_timeout_sec``, raises on every other rank. Under PP
        that checkpoint is not committed. Without PP rank 0 commits it before
        the agreement when its own wait saw the write end, as for any flush,
        which one DCP write over every rank allows only once every rank's
        write has ended. The write stays pending on a rank that timed out, so
        its next wait or save waits for it again.
        """
        error = _attempt(self._async_ckpt.wait)
        self.agree(self._drain_pending_finalize(error=error))

    def flush_pending_save(self) -> None:
        """Drain any in-flight async save before mutating model state.

        Called from the FreezeStage transition hook in the training
        loop: when a transition fires at step S, any save started at
        step S-1 must have written ``metadata.json`` with the
        pre-transition spec before the transition flips
        ``requires_grad``. Otherwise ``metadata.json`` lands with the
        post-transition spec attached to the pre-transition shards.

        Also commits the deferred `latest` symlink for that save, so a
        transition (or any caller draining the queue) leaves `latest`
        pointed at the now-durable checkpoint. A flush that failed on any
        rank raises on every rank, and nothing is committed. One still
        running when ``checkpoint.wait_timeout_sec`` runs out raises on every
        rank too (see ``wait``).
        """
        error = _attempt(self._async_ckpt.wait)
        self.agree(self._drain_pending_finalize(error=error))

    def peek_saved_step(self, path: str | None = None) -> int | None:
        """Read ``step`` from a candidate checkpoint's ``metadata.json``, on this rank alone.

        Returns ``None`` if no checkpoint resolves, or its ``metadata.json`` is absent, cannot
        be read, does not hold a JSON object, or records no step that is a non-negative
        integer. ``load`` does not use it: a load takes the step its checks need from rank 0's
        read of the checkpoint it settles on (see ``vlm_freeze_expected``).
        """
        ckpt_dir = self._resolve_load_path(path)
        if ckpt_dir is None:
            return None
        meta, _ = _metadata_outcome(ckpt_dir)
        return None if meta is None else _recorded_step(meta)

    def load(
        self,
        path: str | None = None,
        scheduler: Any | None = None,
        dataloader: Any | None = None,
        exclude_keys: list[str] | None = None,
        vlm_freeze_expected: _FreezeExpectation | None = None,
        fresh_if_unheld: Iterable[str] = (),
        warm_start: bool = False,
        exact_resume: bool = False,
        plugins_expected: list[str] | None = None,
        global_batch_expected: Mapping[str, Any] | None = None,
        resumed_from: str | None = None,
    ) -> tuple[int, int, dict[str, Any]]:
        """Load a checkpoint and restore all state.

        A load that restores optimizer state then calls the optimizer's ``train_params``, if
        it has one, so a schedule-free run resumes at the training point it was saved at.

        Args:
            path: Checkpoint path. If None, loads from ``config.load_path``
                or the ``latest`` symlink.
            scheduler: LR scheduler to restore.
            dataloader: Stateful dataloader to restore. Without one, the saved data
                position is kept until ``apply_dataloader_state`` takes it (see
                ``has_pending_dataloader_state``). Each load first drops a position an
                earlier load kept. Ranks that pass a loader and ranks that pass none agree
                first, and then every rank applies the position, those without a loader as
                having none, so they refuse it or start the data again together (see
                ``_applies_now``).
            exclude_keys: State to skip: the DCP keys ``"model"`` and
                ``"optimizer"`` (e.g. ``["optimizer"]`` for fine-tuning), or
                ``["optimizer", "train_state"]`` for a weights-only warm start
                that loads the model alone and ignores ``train_state.pt`` (step,
                token count, scheduler, dataloader position, RNG) and the saved
                freeze metadata, so the new run starts at step 0 with its own
                schedule, data order and freeze. ``"train_state"`` in any other
                combination raises ``ValueError``.
            vlm_freeze_expected: Canonical freeze metadata (output of
                ``canonical_freeze_meta``) for the current run's VLMConfig, or a
                function that gives it for a step, such as ``freeze_meta_at_step``
                with that config, which is called with the step the checkpoint's
                ``metadata.json`` records. It is compared with the freeze that file
                records, both from rank 0's read of the checkpoint the load settles
                on (see ``_check_vlm_freeze``), so every rank raises or goes on
                together; every rank must pass it or none. A mismatch raises
                ``ValueError`` unless the checkpoint config has
                ``ignore_freeze_mismatch=True``, in which case the load proceeds
                with a warning.
            fresh_if_unheld: Names of parameters the saved optimizer may not hold,
                the ones a freeze stage unfreezes after the build froze them. One
                with neither saved state nor a never-stepped record resumes with
                empty optimizer state, in the saved group of its group's other
                parameters or, when the saved optimizer has as many groups, in the
                empty saved group in its group's place. A group that holds only such
                parameters and that the saved optimizer did not keep, as Muon's inner
                AdamW keeps no empty group, resumes with the settings the optimizer
                being loaded gives it and empty state.
            warm_start: True when this load starts a new run from another
                run's checkpoint (``checkpoint.load_path``) rather than
                resuming this one. A data position that cannot carry over to
                this run's loader, passed here as ``dataloader`` or later to
                ``apply_dataloader_state``, then starts the data at its first
                sample with a warning, instead of raising ``DataPositionError``.
            exact_resume: True only when the run resumes from its own
                checkpoint (auto-resume), or starts from the checkpoint
                ``checkpoint.resume_path`` names, which it continues as its own (see
                ``resumed_from``). Each rank then restores its own
                dataloader/RNG state from the per-rank envelope, which must
                match this run's world size and data-parallel layout unless
                ``checkpoint.ignore_rank_state_mismatch`` is set: a changed
                topology, or a checkpoint with no per-rank state, then keeps
                the saved data position where the loader can place it and
                restores no RNG state (``rng_state_dropped``), so the run seeds
                the random streams anew (``reseed_dropped_rng_state``). Where no
                loader can place it, the resume stops, unless
                ``checkpoint.allow_data_restart`` starts the data at its first
                sample (see ``apply_dataloader_state``). An
                envelope that is malformed, incomplete or of a newer schema
                version is refused with the flag or without. Every
                rank must pass the same value. Such a load that restores a train
                state records its step as ``resumed_step``, unless it loads the checkpoint
                ``checkpoint.resume_path`` names, another run's, and the lineage its saves
                carry as the property ``resumed_from``. False (a ``load_path`` warm
                start, evaluation, any other load) restores the single-copy
                ``rng``/``dataloader`` keys (rank 0's) on every rank with no
                topology check. The weights-only ``exclude_keys`` pair reads no
                train state: no rank restores loader/RNG state or enters the
                train-state broadcasts or the layout gather, and with
                ``exact_resume`` it raises. Every load takes the checkpoint rank 0 resolves
                (see ``_agreed_load_dir``); an exact resume that reads DCP shards falls back,
                when that checkpoint is not a complete save (see ``is_complete_checkpoint``),
                to the newest ``step_N`` beside it that is. Any other load takes its
                checkpoint as is.
                Whichever it takes, a load that reads DCP shards reads them as the layout
                rank 0 found there: a pipeline stage loads its model weights and optimizer
                state from a checkpoint saved without pipeline parallelism too (see
                ``_shard_dir``).
            plugins_expected: The run's ``plugins`` list, compared with the one the
                checkpoint's ``metadata.json`` records before any state is read (see
                ``_check_plugins``). Every rank must pass the same value. A weights-only
                warm start, which reads no train state, is not compared.
            global_batch_expected: The run's ``train.global_batch_size`` (None when unset),
                ``batch_size`` and ``grad_accum_steps``, under those names, which a resume
                passes. The run's global batch, ``global_batch_size`` when it is set and
                otherwise the product of the other two with the data-parallel size, is
                compared with the global batch the checkpoint's ``metadata.json`` records
                before any state is read (see ``_check_global_batch``). Every rank must pass
                the same value. A weights-only warm start, which reads no train state, is
                not compared. A global batch the comparison accepts is kept as
                ``accepted_global_batch``.
            resumed_from: For a run with ``checkpoint.resume_path``, on an exact resume, the
                checkpoint that setting names, as rank 0 resolved it, links followed; every
                rank must pass the same value. When the load settles on that checkpoint,
                which happens only while ``checkpoint.dir`` holds none, the run starts there:
                its lineage, ``{"path": resumed_from, "step": <the step loaded>}``, becomes
                ``resumed_from`` and every later save records it. When it settles on another,
                a checkpoint of the run's own, that checkpoint's ``metadata.json`` must
                record the same source, or every rank refuses before any state is read (see
                ``_check_resumed_from``). None, the default, compares nothing, and an exact
                resume then carries on the lineage its checkpoint records, if any.

        Returns:
            Tuple of (step, tokens_seen, extra) where extra contains any
            additional keys saved via ``build_train_state(extra=...)``.

        Raises:
            FileNotFoundError: No checkpoint resolves although one was named, or the
                checkpoint holds optimizer state that this load restores but has no
                ``train_state.pt``. Raised before any state is loaded.
            ValueError: ``exclude_keys`` is not a list of distinct DCP keys, names
                ``"train_state"`` outside ``["optimizer", "train_state"]``, or is that
                pair with ``exact_resume``, or ``resumed_from`` comes without
                ``exact_resume``, raised before the path is resolved; with ``resumed_from``,
                the checkpoint is another one than it names and records another source or
                none (see ``_check_resumed_from``); the
                checkpoint was saved under another weight-decay scope, LR multipliers or
                patterns of their modules (see ``__init__``), with another ``plugins``
                list (see ``plugins_expected``), or with another global batch than
                ``global_batch_expected`` gives; or, on an exact resume, its per-rank state
                is malformed, as an RNG capture its rank's restore would refuse, incomplete
                or of a newer schema version, or does not fit this run's topology and
                ``checkpoint.ignore_rank_state_mismatch`` is off (see ``exact_resume``),
                before any rank restores loader or RNG state.
                Also, for a load that reads DCP shards, before any is read: the checkpoint
                was saved under pipeline parallelism and this run has none, or another
                pipeline degree (see ``pp_size`` in ``__init__``). Each message names both
                layouts and the way to carry the weights over. And, for a load that reads
                the model, before any tensor is read: the checkpoint holds model tensors this
                run's model does not have, unless ``checkpoint.ignore_extra_model_tensors``
                is set, or one of another size, or lacks one this run loads (see
                ``_check_model_fits``). It also records another VLM freeze (see
                ``vlm_freeze_expected``).
            RuntimeError: The saved optimizer state does not fit this run's optimizers, as
                when a name in ``fresh_if_unheld`` with neither saved state nor a
                never-stepped record is listed in the saved param groups, or no saved
                param group fits it, or the checkpoint holds fewer param groups than the
                optimizer and the missing ones are not groups of such names; or, for a
                pipeline stage that loads a checkpoint saved without pipeline parallelism, no
                saved param group lists some of the parameters of one of the stage's groups,
                as when the stage trains parameters the saved run did not, or several do, or
                two of its groups hold parameters of the same saved group, or a group holding
                none of the saved run's parameters has no empty saved group in its position
                (see ``_stage_group_sources``); or a saved group lacks a setting of the
                stage's group that takes it (see ``_keep_stage_settings``); or the checkpoint
                holds neither state nor a never-stepped record for one of the stage's
                parameters (see ``_check_stage_state_saved``). Also, on every rank, when rank
                0 could not read a DCP index to compare it with the model.
                Also when DCP's read of the shards failed, on every rank that does not raise
                the ``CheckpointException``, naming the ranks that do.
            torch.distributed.checkpoint.CheckpointException: DCP's read of the shards failed
                on a rank that read them with this one: any rank without pipeline parallelism,
                a rank of this one's stage under it.

        A pipeline stage that loads the optimizer state of a checkpoint saved without pipeline
        parallelism finds the whole model's param groups there, not always at the positions
        of its own: Muon keeps no empty group, so a stage without the token embedding and the
        output head has a group fewer. The stage reads the saved groups first and gives each
        of its groups, from the saved group that lists its parameters, the settings its own
        group has (see ``_stage_view``); DCP then reads the per-parameter state of the
        stage's parameters alone.

        A load that restores optimizer state refuses it on every rank together, before any
        state is loaded: each rank checks its own part of the checkpoint, and one all-reduce
        on the manager's gloo group, which every rank enters, has the other ranks raise a
        ``RuntimeError`` naming the ranks that refused. Every load that reads DCP shards ends
        the read with a second such all-reduce, before any state is set, once each rank has
        restored the state of the parameters its checkpoint left out or never stepped. Every
        rank enters it, also a pipeline stage whose checkpoint holds no optimizer state, so a
        read that fails on one stage, which DCP reports to that stage's ranks alone, raises on
        every rank at once. A load of the model without optimizer state, of a model whose
        modules derive buffers from the other state, reads the DCP index for them under one
        more such all-reduce (see ``_agreed_dcp_keys``). A load that restores a train state
        ends with one more: each rank restores its step, scheduler and RNG streams, and the
        ranks agree that every rank's restore succeeded, so one that fails on a single rank,
        as on a CUDA RNG state that rank's torch refuses, raises on every rank (see
        ``agree``), and no rank goes on to wait for it in a later collective.
        """
        self._restored_optimizer = False
        self._resumed_step = None
        self._accepted_global_batch = None
        self._resumed_from = None
        self._loaded_checkpoint = None
        self._rng_state_dropped = False
        self._pending_dataloader_state = None
        self._pending_dataloader_warm_start = False
        self._pending_dataloader_carried = False
        self._pending_dataloader_missing = False
        if exclude_keys is not None:
            validate_exclude_keys(exclude_keys, "exclude_keys")
        if exact_resume and is_weights_only(exclude_keys):
            raise ValueError(
                "exact_resume restores each rank's dataloader/RNG state from train_state.pt, "
                "which exclude_keys=['optimizer', 'train_state'] skips: a weights-only warm "
                "start begins a new run at step 0. Load it with exact_resume=False, or drop "
                "'train_state' from exclude_keys to resume."
            )
        if resumed_from is not None and not exact_resume:
            raise ValueError(
                f"resumed_from={resumed_from!r} names the checkpoint a run started with "
                "checkpoint.resume_path continues exactly, so it needs exact_resume=True"
            )
        will_load_dcp = (
            exclude_keys is None or "model" not in exclude_keys or "optimizer" not in exclude_keys
        )
        ckpt_dir, ckpt_layout, metadata_read = self._agreed_load_dir(
            path, fall_back=exact_resume and will_load_dcp
        )
        if ckpt_dir is None:
            requested = path if path is not None else self.config.load_path
            if requested:
                raise FileNotFoundError(f"Checkpoint not found: {requested}")
            logger.info("No checkpoint found; starting from scratch")
            self._restored_extra = {}
            return 0, 0, {}

        logger.info(f"Loading checkpoint: {ckpt_dir}")
        dcp_dir = self._shard_dir(ckpt_dir, ckpt_layout if will_load_dcp else None)
        restaged = (
            will_load_dcp
            and self._pp_rank is not None
            and ckpt_layout is not None
            and ckpt_layout.flat
        )
        load_train_state = not is_weights_only(exclude_keys)
        if not load_train_state and vlm_freeze_expected is not None:
            logger.warning(
                f"vlm_freeze_expected is not compared with {ckpt_dir}: a weights-only warm start "
                "applies the new run's freeze"
            )

        metadata: _MetadataOutcome | None = None
        starts_run = resumed_from is not None and ckpt_dir == Path(resumed_from)
        if resumed_from is not None and not starts_run:
            metadata = self._broadcast_metadata(ckpt_dir, metadata_read)
            self._check_resumed_from(metadata, ckpt_dir, resumed_from)
        if vlm_freeze_expected is not None and load_train_state:
            if metadata is None:
                metadata = self._broadcast_metadata(ckpt_dir, metadata_read)
            self._check_vlm_freeze(metadata, ckpt_dir, vlm_freeze_expected)
        if plugins_expected is not None and load_train_state:
            if metadata is None:
                metadata = self._broadcast_metadata(ckpt_dir, metadata_read)
            self._check_plugins(metadata, ckpt_dir, plugins_expected)
        if global_batch_expected is not None and load_train_state:
            if metadata is None:
                metadata = self._broadcast_metadata(ckpt_dir, metadata_read)
            self._accepted_global_batch = self._check_global_batch(
                metadata, ckpt_dir, global_batch_expected
            )

        load_model = exclude_keys is None or "model" not in exclude_keys
        optimizer_requested = exclude_keys is None or "optimizer" not in exclude_keys
        load_optim = optimizer_requested

        saved_keys, restored_on_any_rank = (
            self._read_saved_keys(dcp_dir) if load_optim else ({}, False)
        )
        saved_modules: list[str | None] | None = None
        lr_checked = False
        if restored_on_any_rank and (
            self._weight_decay_scope is not None or self._lr_multipliers is not None
        ):
            if metadata is None:
                metadata = self._broadcast_metadata(ckpt_dir, metadata_read)
            if self._weight_decay_scope is not None:
                self._check_weight_decay_scope(metadata, ckpt_dir)
            if self._lr_multipliers is not None:
                saved_modules = self._check_lr_multipliers(metadata, ckpt_dir)
                lr_checked = True
        fresh_optimizer = load_optim and not _holds_optimizer(saved_keys)
        if fresh_optimizer:
            load_optim = False

        train_state_path = ckpt_dir / _TRAIN_STATE_FILE
        train_state_exists = load_train_state and self._train_state_exists(train_state_path)

        dcp_state: dict[str, Any] = {}
        optimizers = (
            self._optimizers_saved_in(dcp_dir, saved_keys)
            if load_optim and train_state_exists
            else []
        )
        derived: dict[str, Any] = {}
        if load_model:
            dcp_state["model"] = get_model_state_dict(self.model)
            if derived_buffer_owners(self.model):
                model_keys = saved_keys if optimizer_requested else self._agreed_dcp_keys(dcp_dir)
                derived = drop_derived_model_keys(dcp_state["model"], self.model, model_keys)
            if derived:
                logger.info(
                    f"{dcp_dir} predates {len(derived)} derived buffers, such as "
                    f"{next(iter(derived))}; they start from the loaded state"
                )
        check_error: BaseException | None = None
        left_out: set[str] = set()
        template_groups: list[list[str]] = []
        unsaved_groups: list[tuple[int, dict[str, Any]]] = []
        taken_scheduled: list[int] = []
        stage_groups: list[dict[str, Any]] = []
        if load_optim and not train_state_exists:
            check_error = FileNotFoundError(
                f"Cannot resume {ckpt_dir}: it holds optimizer state but no {_TRAIN_STATE_FILE}, "
                f"so loading it would continue its weights and optimizer moments from step 0 and "
                f"restart the LR schedule and the data stream. Its save stopped before writing "
                f"{_TRAIN_STATE_FILE}, or the file was lost. Restore the file, or set a new "
                f"checkpoint.dir with checkpoint.load_path pointing at an earlier complete "
                f"step_N to resume from it, or at this checkpoint with "
                f'checkpoint.exclude_from_loading = ["optimizer"] to start from its weights alone.'
            )
        elif load_optim:
            dcp_state["optimizer"] = get_optimizer_state_dict(self.model, optimizers)
            template = cast("dict[str, Any]", dcp_state["optimizer"])
            left_out = _params_the_save_left_out(
                fresh_if_unheld, saved_keys, expert_layout(self.model)
            ) & set(template["state"])
            positions = [(o, k) for o in optimizers for k in range(len(o.param_groups))]
            owners = [optimizer for optimizer, _ in positions]
            positional = scheduler is not None and not isinstance(
                scheduler, torch.optim.lr_scheduler.LambdaLR
            )
            fitted: list[list[tuple[int, dict[str, Any]]]] = []

            def fit() -> list[tuple[int, dict[str, Any]]]:
                keys: Collection[str] = saved_keys
                modules: Sequence[str | None] | None = saved_modules
                if restaged:
                    names = [list(group["params"]) for group in template["param_groups"]]
                    groups, keys, modules = _stage_view(
                        dcp_dir, saved_keys, names, left_out, saved_modules
                    )
                    stage_groups.extend(groups)
                taken = _fit_saved_optimizer(
                    template,
                    owners,
                    self.optimizer if positional else None,
                    left_out,
                    keys,
                    dcp_dir,
                    bool(self._lr_multipliers),
                    modules,
                    expert_layout(self.model),
                )
                if restaged:
                    _keep_stage_settings(template["param_groups"], stage_groups, dcp_dir)
                    _check_stage_state_saved(template["state"], saved_keys, left_out, dcp_dir)
                return taken

            check_error = _attempt(lambda: fitted.append(fit()))
            unsaved_groups = fitted[0] if fitted else []
            taken_scheduled = [
                positions[index][1]
                for index, _ in unsaved_groups
                if positions[index][0] is self.optimizer
            ]
            template_groups = [list(group["params"]) for group in template["param_groups"]]
        if optimizer_requested:
            self.agree(check_error, "Checkpoint load")

        layout: ExpertLayout | None = None
        read_error: BaseException | None = None
        restore_error: BaseException | None = None
        if dcp_state:
            local_names = list(dcp_state.get("model", ()))
            dcp_state, layout = self._present_experts(dcp_state, dcp_dir, saved_keys)
            saved_left_out, saved_template_groups = left_out, template_groups
            if layout is not None:
                saved_left_out = set(layout.global_names(left_out))
                saved_template_groups = [layout.group_names(names) for names in template_groups]
            planner = _NeverSteppedStatePlanner(saved_left_out)
            if restaged and load_optim:
                del dcp_state["optimizer"]["param_groups"]
            if load_model:
                every_rank = layout.group_names(local_names) if layout is not None else ()
                self._check_model_fits(
                    dcp_state, every_rank, dcp_dir, restaged, saved_keys, planner
                )
            read_error = _attempt(
                dcp.load,
                dcp_state,
                checkpoint_id=str(dcp_dir),
                process_group=self._process_group,
                planner=planner,
            )

            if load_optim and read_error is None:
                optim_state = cast("dict[str, Any]", dcp_state["optimizer"])
                if restaged:
                    optim_state["param_groups"] = stage_groups

                def restore_unsaved() -> None:
                    _restore_never_stepped(optim_state, planner.never_stepped, dcp_dir)
                    _restore_left_out(optim_state, saved_template_groups, saved_left_out, dcp_dir)

                restore_error = _attempt(restore_unsaved)
            if planner.never_stepped and read_error is None:
                logger.info(
                    f"{len(planner.never_stepped)} parameters the saved optimizer held were never "
                    f"stepped and resume without state: {sorted(planner.never_stepped)[:8]}"
                )
        if will_load_dcp:
            self.agree(read_error if read_error is not None else restore_error, "Checkpoint load")
        if dcp_state:
            if layout is not None:
                dcp_state = layout.to_local(dcp_state)
            if load_optim:
                loaded_groups = cast("dict[str, Any]", dcp_state["optimizer"])["param_groups"]
                for index, group in unsaved_groups:
                    loaded_groups.insert(index, group)
            if load_model:
                set_model_state_dict(self.model, {**dcp_state["model"], **derived})
                if derived:
                    derive_buffers(self.model, derived)
            if load_optim:
                set_optimizer_state_dict(
                    self.model, optimizers, optim_state_dict=dcp_state["optimizer"]
                )
                to_train = getattr(self.optimizer, "train_params", None)
                if to_train is not None:
                    to_train()
            if left_out:
                logger.info(
                    f"{len(left_out)} parameters that a freeze stage unfreezes were not in the "
                    f"saved optimizer and resume without state: {sorted(left_out)[:8]}"
                )
        if fresh_optimizer:
            for optimizer in self.checkpointed_optimizers:
                _reset_to_fresh(optimizer)

        if not load_train_state:
            logger.info(
                f"Weights-only warm start from {ckpt_dir}: its step, schedule, data position "
                "and RNG are not restored, and its freeze metadata is not compared"
            )
            step, tokens_seen, extra = 0, 0, {}
        elif train_state_exists:
            train_state = self._broadcast_train_state(train_state_path)
            if (
                self._lr_multipliers is not None
                and not lr_checked
                and scheduler is not None
                and "scheduler" in train_state
            ):
                if metadata is None:
                    metadata = self._broadcast_metadata(ckpt_dir, metadata_read)
                self._check_lr_multipliers(metadata, ckpt_dir)
            held_position = "dataloader" in train_state
            carried = False
            if exact_resume:
                train_state, carried = self._per_rank_view(train_state, ckpt_dir)
            if "dataloader" in train_state:
                position = train_state["dataloader"]
                if dataloader is not None:
                    del train_state["dataloader"]
                self._pending_dataloader_state = position
                self._pending_dataloader_warm_start = warm_start
                self._pending_dataloader_carried = carried
            self._pending_dataloader_missing = not held_position
            if self._applies_now(dataloader):
                self.apply_dataloader_state(dataloader)
            restored: list[tuple[int, int, dict[str, Any]]] = []
            restore_error = _attempt(
                lambda: restored.append(
                    restore_train_state(
                        train_state,
                        scheduler=scheduler,
                        dataloader=dataloader,
                        lr_multipliers=self._lr_multipliers,
                    )
                )
            )
            self.agree(restore_error, "Restoring the train state")
            step, tokens_seen, extra = restored[0]
            if scheduler is not None and "scheduler" in train_state and taken_scheduled:
                _rate_taken_groups(self.optimizer, scheduler, taken_scheduled)
            if exact_resume:
                self._resumed_step = None if starts_run else step
                self._resumed_from = (
                    {"path": resumed_from, "step": step}
                    if starts_run and resumed_from is not None
                    else self._carried_lineage(extra, ckpt_dir)
                )
            logger.info(f"Resumed from step {step}, {tokens_seen:,} tokens seen")
        else:
            step, tokens_seen, extra = 0, 0, {}
            logger.info(
                f"{ckpt_dir} has no {_TRAIN_STATE_FILE}; the step counter, token count, LR "
                f"schedule, data position and RNG state start fresh at step 0"
            )

        if fresh_optimizer and step > 0:
            logger.warning(
                f"{dcp_dir} holds no optimizer state at step {step}: resuming with a fresh "
                f"optimizer, so its moments restart from zero and this resume does not "
                f"continue the saved run exactly."
            )
        elif fresh_optimizer:
            logger.info(f"{dcp_dir} holds no optimizer state; the optimizer starts fresh")
        self._restored_extra = dict(extra)
        self._restored_optimizer = load_optim
        self._loaded_checkpoint = ckpt_dir
        return step, tokens_seen, extra

    def _train_state_exists(self, path: Path) -> bool:
        """Whether ``path`` exists, as rank 0 sees it, on every rank.

        On NFS/Lustre independent stat() calls can disagree briefly across ranks. Ranks that
        disagree take different branches of ``load()``: some raise or skip the train state while
        the others wait in its broadcast and hang. Rank 0 checks, and its answer is broadcast.
        """
        if not dist.is_initialized():
            return path.exists()
        exists_flag = [path.exists() if self._rank == 0 else False]
        dist.broadcast_object_list(exists_flag, src=0)
        return bool(exists_flag[0])

    def _agreed_dcp_keys(self, dcp_dir: Path) -> dict[str, Any]:
        """Return the keys this rank's DCP index in ``dcp_dir`` lists; every rank calls this.

        One all-reduce on the manager's gloo group, which every rank enters even when its own
        read failed, follows the read (see ``agree``), so no rank waits for one that raised.

        Raises:
            Exception: Whatever this rank's read of its DCP index raised.
            RuntimeError: On every other rank, naming the ranks whose read failed.
        """
        read: list[dict[str, Any]] = []
        self.agree(_attempt(lambda: read.append(_dcp_keys(dcp_dir))), "Checkpoint load")
        return read[0]

    def _read_saved_keys(self, dcp_dir: Path) -> tuple[dict[str, Any], bool]:
        """Return the keys this rank's DCP index in ``dcp_dir`` lists, and whether any rank's
        index holds optimizer state.

        With a weight-decay scope or LR multipliers every rank must call this. One all-reduce
        on the manager's gloo group, which every rank enters even when its own read failed,
        then tells every rank whether any rank's index holds optimizer state, so every rank
        gets the same answer; under PP each stage has its own index. Without either, no
        collective is issued and the answer is this rank's own.

        Raises:
            RuntimeError: Another rank could not read its DCP index.
            Exception: Whatever this rank's read of its DCP index raised.
        """
        if self._weight_decay_scope is None and self._lr_multipliers is None:
            keys = _dcp_keys(dcp_dir)
            return keys, _holds_optimizer(keys)
        keys: dict[str, Any] = {}
        error: Exception | None = None
        try:
            keys = _dcp_keys(dcp_dir)
        except Exception as e:
            error = e
        return keys, self._optimizer_saved_on_any_rank(error, _holds_optimizer(keys))

    def _optimizer_saved_on_any_rank(self, error: Exception | None, holds: bool) -> bool:
        """Return whether any rank's DCP index holds optimizer state, the same on every rank.

        Every rank passes the error its read of its index raised, or ``None``, and whether its
        index holds optimizer state. After one all-reduce on the manager's gloo group a rank
        with an error re-raises it, and every other rank raises a ``RuntimeError`` naming the
        ranks that failed. If the all-reduce itself raises, a rank with an error still raises
        it, with the all-reduce's failure in a note (see ``run_keeping_own_error``). Without an
        initialized process group, ``error`` is raised if set.
        """
        if not dist.is_initialized():
            if error is not None:
                raise error
            return holds
        flags = torch.zeros(2, dist.get_world_size(self._sync_group), dtype=torch.int32)
        rank = dist.get_rank(self._sync_group)
        flags[0, rank] = int(error is not None)
        flags[1, rank] = int(holds)
        run_keeping_own_error(
            lambda: dist.all_reduce(flags, group=self._sync_group), error, "Checkpoint load"
        )
        if error is not None:
            raise error
        failed = flags[0].nonzero().flatten().tolist()
        if failed:
            raise RuntimeError(f"Could not read the DCP index of the checkpoint on ranks {failed}")
        return bool(flags[1].any())

    def _broadcast_train_state(self, path: Path) -> dict[str, Any]:
        """Return rank 0's read of the ``train_state.pt`` at ``path`` on every rank.

        Rank 0 alone reads the file (``_load_train_state``) and broadcasts the state, or in its
        place why it could not read it, such as a torn file or one the ownership check refuses.
        Every rank then fails at once, instead of the others waiting in the broadcast until the
        process-group timeout. Every rank calls this or none does.

        Raises:
            Exception: On rank 0, or without a process group, what reading the file raised.
            RuntimeError: On every other rank, naming rank 0's error.
        """
        state: dict[str, Any] | None = None
        error: Exception | None = None
        if self._rank == 0 or not dist.is_initialized():
            try:
                state = _load_train_state(path)
            except Exception as e:
                error = e
        if dist.is_initialized():
            reason = None if error is None else f"{type(error).__name__}: {_error_text(error)}"
            outcome: list[tuple[dict[str, Any] | None, str | None]] = [(state, reason)]
            dist.broadcast_object_list(outcome, src=0)
            state, reason = outcome[0]
            if error is None and reason is not None:
                raise RuntimeError(f"Rank 0 could not read {path}: {reason}")
        if error is not None:
            raise error
        assert state is not None
        return state

    def _broadcast_metadata(
        self, ckpt_dir: Path, read: _MetadataOutcome | None = None
    ) -> _MetadataOutcome:
        """Return rank 0's read of the checkpoint's ``metadata.json`` on every rank: the JSON
        object it holds, or why rank 0 could not read one.

        Every rank calls this or none does. Rank 0 alone reads the file, or takes ``read``, the
        read ``_agreed_load_dir`` made for the same load, and broadcasts the outcome once, so
        every check of a load decides from the same record on every rank and none is left
        waiting on the broadcast.
        """
        outcome: list[_MetadataOutcome] = [(None, None)]
        if self._rank == 0 or not dist.is_initialized():
            outcome[0] = read if read is not None else _metadata_outcome(ckpt_dir)
        if dist.is_initialized():
            dist.broadcast_object_list(outcome, src=0)
        return outcome[0]

    def _check_plugins(
        self, metadata: _MetadataOutcome, ckpt_dir: Path, expected: list[str]
    ) -> None:
        """Refuse a checkpoint saved with a ``plugins`` list other than ``expected``.

        A plugin can register a component the model is built from, so another list can
        build another model from the same TOML, and DCP loads a model whose parameter names
        are a subset of the saved ones without an error. The lists compare in order, each
        module counted once, since importing a module again does nothing. ``metadata`` is
        what ``_broadcast_metadata`` returned on every rank, so every rank raises or goes
        on together, and rank 0 alone warns. A checkpoint whose ``metadata.json`` records
        no list, or cannot be read, is not compared.

        Raises:
            ValueError: The lists differ and ``checkpoint.ignore_plugins_mismatch`` is off.
        """
        meta, error = metadata
        saved = None if meta is None else meta.get("plugins")
        if not isinstance(saved, list) or not all(isinstance(p, str) for p in saved):
            if self._rank == 0:
                if meta is None:
                    reason = error
                elif saved is None:
                    reason = f"its {_METADATA_FILE} records no plugins list"
                else:
                    reason = f"its {_METADATA_FILE} records plugins = {saved!r}"
                logger.warning(
                    f"plugins = {list(expected)!r} is not compared with {ckpt_dir}: {reason}"
                )
            return
        if list(dict.fromkeys(saved)) == list(dict.fromkeys(expected)):
            return
        message = (
            f"{ckpt_dir} was saved with plugins = {saved!r}, but this run sets plugins = "
            f"{list(expected)!r}: a plugin can register a component the model is built from, "
            "and a model whose parameters are a subset of the saved ones loads without an error."
        )
        if self.config.ignore_plugins_mismatch:
            if self._rank == 0:
                logger.warning(
                    f"{message} Going on, since checkpoint.ignore_plugins_mismatch is set"
                )
            return
        raise ValueError(
            f"{message} Set plugins as the checkpoint has them, or, if the plugins that differ "
            "build no part of the model, set checkpoint.ignore_plugins_mismatch = true."
        )

    def _check_global_batch(
        self, metadata: _MetadataOutcome, ckpt_dir: Path, expected: Mapping[str, Any]
    ) -> int | None:
        """Refuse a checkpoint saved with another global batch than the run's.

        A run that sets ``train.global_batch_size`` records it in ``metadata.json`` as
        ``global_batch``, with the accumulation it derived (see ``checkpoint_extra``). The
        run's global batch is ``expected``'s ``global_batch_size`` when it is set, and
        otherwise the product of its ``batch_size`` and ``grad_accum_steps`` with the
        data-parallel size, ``dp_info``'s, or the world size for a manager built without it.
        ``metadata`` is what ``_broadcast_metadata`` returned on every rank, so every rank
        raises or goes on together, and rank 0 alone warns. A checkpoint that records no
        global batch, as one saved without ``train.global_batch_size``, is not compared; one
        whose ``metadata.json`` cannot be read, or whose record holds no positive
        ``global_batch_size``, is not compared either, with a warning.

        Returns:
            The recorded global batch, in sequences, when it equals the run's; None when
            nothing was compared.

        Raises:
            ValueError: The global batches differ; the message names both, with the
                settings that give each, and the warm start that trains on with another, with
                ``checkpoint.resume_path`` unset, since the config refuses it beside
                ``checkpoint.load_path``.
        """
        meta, error = metadata
        if meta is None:
            if self._rank == 0:
                logger.warning(f"The global batch is not compared with {ckpt_dir}: {error}")
            return None
        record = meta.get("global_batch")
        if record is None:
            return None
        saved = record.get("global_batch_size") if isinstance(record, dict) else None
        if isinstance(saved, bool) or not isinstance(saved, int) or saved <= 0:
            if self._rank == 0:
                logger.warning(
                    f"The global batch is not compared with {ckpt_dir}: its "
                    f"{_METADATA_FILE} records global_batch = {record!r}"
                )
            return None
        dp_size = self._dp_info[1] if self._dp_info is not None else self._world_size
        current = expected.get("global_batch_size")
        if current is None:
            current = dp_size * expected["batch_size"] * expected["grad_accum_steps"]
        if saved == current:
            return saved
        run = _global_batch_text({**expected, "dp_size": dp_size}, current)
        raise ValueError(
            f"{ckpt_dir} was saved with a global batch of {saved} sequences "
            f"({_global_batch_text(record, saved)}), but this run's is {current} sequences "
            f"({run}). A resume keeps the global batch: set train.global_batch_size = {saved} "
            "with train.grad_accum_steps unset or 1, so that it is derived for this run's "
            "data-parallel size. To train on with another global batch, start a new run from "
            "the checkpoint: set checkpoint.load_path to it, with checkpoint.resume_path unset, "
            "and checkpoint.dir to a new, empty directory."
        )

    def _check_resumed_from(
        self, metadata: _MetadataOutcome, ckpt_dir: Path, expected: str
    ) -> None:
        """Refuse a checkpoint that does not continue the run started from ``expected``.

        ``lineage_refusal`` says why, from ``metadata``, what ``_broadcast_metadata`` returned
        on every rank, so every rank raises or goes on together.

        Raises:
            ValueError: The checkpoint records another source or none, or its record cannot
                be read. The message names the checkpoint, both sources and what to change.
        """
        refusal = lineage_refusal(ckpt_dir, expected, str(self.config.dir), metadata)
        if refusal is not None:
            raise ValueError(refusal)

    def _carried_lineage(self, extra: Mapping[str, Any], ckpt_dir: Path) -> dict[str, Any] | None:
        """The lineage the train state of an exact resume records, for this run's saves to carry.

        None for a checkpoint that records none. One that records something other than a
        ``{"path": str, "step": int}`` record is not carried, with a warning on rank 0.
        """
        record = extra.get(_RESUMED_FROM_KEY)
        if record is None:
            return None
        lineage = _lineage_record(record)
        if lineage is None and self._rank == 0:
            logger.warning(
                f"{ckpt_dir} records {_RESUMED_FROM_KEY} = {record!r}, which names no source "
                "checkpoint, so this run's checkpoints do not record it"
            )
        return lineage

    def _check_vlm_freeze(
        self,
        metadata: _MetadataOutcome,
        ckpt_dir: Path,
        expected: _FreezeExpectation,
    ) -> None:
        """Refuse a checkpoint whose recorded VLM freeze differs from the run's.

        ``metadata`` is what ``_broadcast_metadata`` returned on every rank, so every rank
        compares the same record and raises or goes on together, and rank 0 alone warns.
        ``expected`` is the run's canonical freeze metadata, or a function that gives it for a
        step, called with the step the record holds. Only the modules both freezes name are
        compared (see ``_intersect_freeze_meta_by_module``). A record that cannot be read, a
        checkpoint without one included, or that holds no step for ``expected`` to take, is not
        compared, with a warning; one that records no freeze is not compared.

        Raises:
            ValueError: The freezes differ and ``checkpoint.ignore_freeze_mismatch`` is off.
        """
        meta, error = metadata
        saved = None if meta is None else meta.get("vlm_freeze")
        step = None if meta is None else _recorded_step(meta)
        if meta is not None and saved is not None and callable(expected) and step is None:
            error = f"its {_METADATA_FILE} records step={meta.get('step')!r}, which is not a step"
        if error is not None:
            if self._rank == 0:
                logger.warning(f"The VLM freeze is not compared with {ckpt_dir}: {error}")
            return
        if saved is None:
            return
        wanted = expected(cast(int, step)) if callable(expected) else expected
        saved_filt, expected_filt = _intersect_freeze_meta_by_module(saved, wanted)
        if saved_filt == expected_filt:
            return
        dropped_from_saved = sorted(
            {e["module"] for e in saved} - {e["module"] for e in saved_filt}
        )
        dropped_from_expected = sorted(
            {e["module"] for e in wanted} - {e["module"] for e in expected_filt}
        )
        cross_arch_note = ""
        if dropped_from_saved or dropped_from_expected:
            cross_arch_note = (
                f" (cross-arch keys ignored: saved-only={dropped_from_saved}, "
                f"current-only={dropped_from_expected})"
            )
        msg = (
            f"VLM freeze mismatch at {ckpt_dir}: saved={saved_filt}, current={expected_filt}"
            f"{cross_arch_note}"
        )
        if getattr(self.config, "ignore_freeze_mismatch", False):
            if self._rank == 0:
                logger.warning(msg + "; proceeding because checkpoint.ignore_freeze_mismatch=True")
            return
        raise ValueError(msg + " (set checkpoint.ignore_freeze_mismatch=true to override)")

    def _check_weight_decay_scope(self, metadata: _MetadataOutcome, ckpt_dir: Path) -> None:
        """Refuse a checkpoint saved under a weight-decay scope other than this manager's.

        ``metadata`` is what ``_broadcast_metadata`` returned on every rank, so every rank
        raises or proceeds together. A checkpoint without ``metadata.json``, as one whose save
        stopped before writing it or a copy that lost it, records no scope, so it is refused
        like one whose record cannot be read, never taken for the legacy scope.

        Raises:
            ValueError: The checkpoint's scope differs from this manager's, or it has no
                ``metadata.json`` holding a valid scope record.
        """
        meta, error = metadata
        saved: str | None = None
        if meta is not None:
            try:
                saved = _recorded_weight_decay_scope(meta, ckpt_dir / _METADATA_FILE)
            except ValueError as e:
                error = str(e)
        if error is not None:
            raise ValueError(
                f"Cannot check the weight_decay_scope of {ckpt_dir}: {error}. A checkpoint's "
                f"{_METADATA_FILE} records the scope its optimizer state was saved under, which "
                f"decides the optimizer's param groups, so that state is not loaded without a "
                f"valid record. Restore the file as the save wrote it, or "
                f"{_fresh_optimizer_route(ckpt_dir)}"
            )
        if saved != self._weight_decay_scope:
            raise ValueError(
                f"{ckpt_dir} was saved with optimizer.weight_decay_scope={saved!r}, but this "
                f"run uses {self._weight_decay_scope!r}. The scope decides the optimizer's "
                f"param groups, so the saved optimizer state cannot be loaded into this run's "
                f"groups. Resume with weight_decay_scope={saved!r}, or "
                f"{_fresh_optimizer_route(ckpt_dir)}"
            )

    def _check_lr_multipliers(
        self, metadata: _MetadataOutcome, ckpt_dir: Path
    ) -> list[str | None] | None:
        """Refuse a checkpoint saved with LR multipliers, or patterns of their modules, other
        than this manager's.

        The multipliers and the patterns decide the optimizer's param groups and their learning
        rates, which the saved optimizer state and the scheduler state in ``train_state.pt``
        are laid out for. ``metadata`` is what ``_broadcast_metadata`` returned on every rank,
        so every rank raises or proceeds together. A manager with multipliers refuses a
        ``metadata.json`` that cannot be read or holds an invalid record; one without refuses
        only a record of multipliers, and loads past any other with a warning, as from a
        checkpoint saved without them.

        Returns:
            The module each of the checkpoint's optimizer param groups names, None for a group
            of no listed module, as its save recorded them; None when it recorded none or this
            manager has no multipliers.

        Raises:
            ValueError: The checkpoint's multipliers or patterns differ from this manager's, or,
                for a manager with multipliers, its ``metadata.json`` does not hold a valid
                record.
        """
        try:
            multipliers, patterns, group_modules = _lr_record(
                metadata, ckpt_dir, layout=bool(self._lr_multipliers)
            )
        except ValueError as e:
            if self._lr_multipliers:
                raise ValueError(f"Cannot check the lr_multipliers of {ckpt_dir}: {e}") from e
            logger.warning(
                f"Cannot read the lr_multipliers record of {ckpt_dir} ({e}); this run has no "
                f"lr_multipliers, so it loads the checkpoint as one saved without them"
            )
            return None
        if multipliers != self._lr_multipliers:
            change = (
                f"optimizer.lr_multipliers={multipliers}, but this run uses {self._lr_multipliers}"
            )
        elif patterns != self._lr_module_patterns:
            change = (
                f"the module patterns {patterns} for its optimizer.lr_multipliers, but this run "
                f"has {self._lr_module_patterns}"
            )
        else:
            return group_modules
        raise ValueError(
            f"{ckpt_dir} was saved with {change}. The multipliers and the patterns of their "
            f"modules decide the optimizer's param groups and their learning rates, and the "
            f"checkpoint's optimizer and scheduler state belong to the groups it was saved with. "
            f"Resume with the saved values, or start from its weights alone under the new ones: "
            f"checkpoint.load_path={str(ckpt_dir)!r} with "
            f'checkpoint.exclude_from_loading=["optimizer", "train_state"] (which restarts '
            f"the step, schedule and data position), with checkpoint.resume_path unset, and a "
            f"checkpoint.dir that holds no checkpoint, since training auto-resumes from a "
            f"checkpoint there in place of load_path."
        )

    @property
    def restored_extra(self) -> dict[str, Any]:
        """The extra keys the last ``load()`` restored from ``train_state.pt``.

        Empty before a load, and after one that restored no train state.
        """
        return dict(self._restored_extra)

    @property
    def restored_optimizer(self) -> bool:
        """Whether the last ``load()`` restored this rank's optimizer state, its rates included.

        False before a load, and after one that left the optimizer out or found no optimizer
        state in the checkpoint, as one saved before the first update holds none.
        """
        return self._restored_optimizer

    @property
    def accepted_global_batch(self) -> int | None:
        """The global batch, in sequences, that the last ``load()`` compared and accepted.

        It is the one the checkpoint's ``metadata.json`` records, equal to the run's (see
        ``_check_global_batch``). None before a load, and after a load that compared none: one
        without ``global_batch_expected``, a weights-only load, and a load of a checkpoint that
        records no global batch or whose record could not be read. Every rank reads the same
        value, since every rank decides from rank 0's read of ``metadata.json``.
        """
        return self._accepted_global_batch

    @property
    def resumed_from(self) -> dict[str, Any] | None:
        """The lineage of a run started with ``checkpoint.resume_path``, which its saves record.

        ``{"path": <the checkpoint it started from, links followed>, "step": <its step>}``,
        which every later ``save()`` writes to ``metadata.json`` and ``train_state.pt`` as
        ``resumed_from``. The last ``load()`` sets it, on an exact resume that restores a
        train state: the load of the checkpoint its ``resumed_from`` argument names starts
        it, and any other carries on the one its checkpoint records, if any. None before a
        load, after any other load, and for a run that did not start from
        ``checkpoint.resume_path``. Every rank reads the same value, since every rank decides
        from rank 0's broadcasts.
        """
        return None if self._resumed_from is None else dict(self._resumed_from)

    @property
    def loaded_checkpoint(self) -> Path | None:
        """The checkpoint directory the last ``load()`` restored state from.

        None before a load, after one that found no checkpoint, and after one that raised.
        It is the directory rank 0 resolved, after the fallback of an exact resume to the
        newest complete step (see ``_agreed_load_dir``), so every rank reads the same path.
        A load of any kind sets it, a weights-only warm start included; ``resumed_step``, or
        ``resumed_from`` for a start from ``checkpoint.resume_path``, tells an exact resume
        from the others.
        """
        return self._loaded_checkpoint

    @property
    def resumed_step(self) -> int | None:
        """The step of the train state the last ``load()`` restored on an exact resume.

        None before a load, and after a load that resumed no step: a warm start or any other
        load without ``exact_resume``, a weights-only load, a load of a checkpoint without
        ``train_state.pt``, and one that found no checkpoint. None too after the load that
        starts a run from ``checkpoint.resume_path`` (see ``load``'s ``resumed_from``): that
        checkpoint is another run's, so a save of its step into this run's ``checkpoint.dir``
        rewrites none of the shards loaded. Every rank reads the same value, since every rank
        loads the checkpoint rank 0 resolves and takes the step from the train state rank 0
        broadcasts. ``run_training_loop`` does not save step 0 again when it is 0.
        """
        return self._resumed_step

    @property
    def rng_state_dropped(self) -> bool:
        """Whether the last ``load()`` restored no saved RNG state on an exact resume.

        True after one that ``checkpoint.ignore_rank_state_mismatch`` let onto a changed
        topology (``_resume_past_mismatch``), or past a checkpoint with no per-rank state
        (``_resume_without_rank_state``): the generators then hold whatever this process left
        in them, and ``reseed_dropped_rng_state`` seeds them anew. False before a load and
        after any other. Every rank reads the same value, since every rank decides from the
        broadcast train state.
        """
        return self._rng_state_dropped

    def reseed_dropped_rng_state(self, seed: int, step: int) -> bool:
        """Seed the generators anew when the last ``load()`` dropped the saved RNG state.

        After such a load (``rng_state_dropped``) the generators hold whatever this process
        left in them, so this seeds the four that ``_set_seed`` seeds from ``seed`` and
        ``step``, the step the load restored, with this rank's pipeline stage added as at the
        run's start (``reseed_for_resumed_step``), and rank 0 logs it. The training entry's
        ``restore_checkpoint`` calls it at the end of a resume, and the NaN rollback right
        after its load, so both give a step the same streams. Draws made later come from
        them, such as the base seed the data loader's first iterator draws.

        Returns:
            Whether it seeded them; False when the last load did not drop the saved state.
        """
        if not self.rng_state_dropped:
            return False
        reseed_for_resumed_step(seed, step, self.pp_rank or 0)
        if self._rank == 0:
            logger.info(
                f"The load restored no saved RNG state, so the random streams are seeded anew "
                f"from train.seed = {seed} and step {step}"
            )
        return True

    @property
    def pp_rank(self) -> int | None:
        """This rank's pipeline stage, None without pipeline parallelism."""
        return self._pp_rank

    @property
    def has_pending_dataloader_state(self) -> bool:
        """Whether ``load()`` kept a data position that ``apply_dataloader_state`` has not taken.

        A load given no ``dataloader`` keeps the position its train state holds, and
        ``apply_dataloader_state`` takes it whatever loader it is given, even one that cannot
        hold a position. Each load first drops a position an earlier load kept, so a load that
        restores none, such as a weights-only warm start or a load of a step without
        ``train_state.pt``, leaves none pending. ``run_training_loop`` raises while a position
        is pending and the session has a data loader, since that loader would start at its
        first sample.
        """
        return self._pending_dataloader_state is not None

    def _applies_now(self, dataloader: Any) -> bool:
        """Whether ``load()`` applies the data position now, the same on every rank.

        A load given a ``dataloader`` applies the position to it at once, and one given none
        keeps it for ``apply_dataloader_state``. Ranks can pass different arguments, and while a
        position is pending ``apply_dataloader_state`` enters the ranks' exchange of what their
        loaders can do (``_position_refusals``), so the ranks first agree, in one all-reduce on
        the gloo group, whether any rank passed a loader. If one did, every rank applies, a
        rank that passed none with no loader, which the exchange refuses beside another
        rank's loader, or restarts the data with it after a warm start or with
        ``checkpoint.allow_data_restart``; if none did, every rank keeps the position. Whether
        a position is pending comes from the broadcast train state, the same on every rank;
        with none pending, ``apply_dataloader_state`` takes no collective, so there is nothing
        to agree on and a rank given a loader applies alone.
        """
        if self._pending_dataloader_state is None:
            return dataloader is not None
        return any_rank(dataloader is not None, self._sync_group)

    def apply_dataloader_state(self, dataloader: Any) -> None:
        """Apply any dataloader state stashed during load().

        A load given no ``dataloader`` keeps the saved position (see
        ``has_pending_dataloader_state``), since a run can build its loader after the
        restore, as ``run_training`` does: it builds the data after the model, whose
        ``tokens_per_image`` a VLM run's data reads, and after the restore. Call this after
        ``load()`` and before the loader's first batch; ``run_training_loop`` raises if a
        position is still pending when it starts and the session has a data loader.

        No-op if no state is pending. Otherwise every rank reports what its loader can do
        with a position, after the check below where its loader makes one, and the ranks
        share their reports in one gather (``_position_refusals``) before any rank takes or
        drops the position; every rank reaches it, since every rank keeps a position or none
        does. Loaders that differ in that across ranks would leave some ranks continuing the data
        and others starting it again, so every rank refuses the position with a
        ``DataPositionError`` naming the ranks of each kind, keeping it pending, unless the
        data may restart, after a ``warm_start`` load or on a carried position with
        ``checkpoint.allow_data_restart``, where every rank starts at its first sample, with a
        warning. A loader without ``load_state_dict``, such as a plain PyTorch
        ``DataLoader`` a ``data_fn`` returns, cannot take the position, so the data starts at
        its first sample, with a warning; on a position carried onto a changed topology, which
        ``checkpoint.ignore_rank_state_mismatch`` lets through, that is the restart the flag
        does not allow alone, so every rank refuses it as a position no loader can place,
        unless ``checkpoint.allow_data_restart`` is set. With no loader, as in a run on random
        tokens, the position is dropped. A
        ``StatefulDataLoader`` or ``StreamingDataLoader`` checks the position on
        every rank first (``check_state``), and the ranks share their verdicts
        before any rank applies it, since a rank's view of the data, such as a
        data file's size, can differ from another's: every rank applies the
        position, or none does. A position that some rank's loader cannot place
        raises ``DataPositionError`` on every rank on a resume, also on an exact
        resume that ``checkpoint.ignore_rank_state_mismatch`` let onto a changed
        topology or past a checkpoint with no per-rank state, where the error
        names ``checkpoint.allow_data_restart``. After a ``warm_start`` load, and
        on such a flag resume with ``checkpoint.allow_data_restart`` set, every
        rank starts the data at its first sample instead, with a warning that
        names the ranks that cannot place it and why. On such a flag
        resume only these two loaders take the saved position, since they check
        that it fits the new layout; another loader's state may be rank 0's own,
        so every rank refuses it, as a position no loader can place, or with
        ``checkpoint.allow_data_restart`` drops it with a warning and starts the
        data at its first sample. A restored checkpoint that holds no data
        position, such as a streaming checkpoint saved before streaming positions
        were recorded, leaves a stateful loader at its first sample, with a
        warning.

        If sharing the verdicts itself fails, as on a rank that waited in it past
        the group's timeout, a rank whose check failed, or refused where a refusal
        raises, still raises its own error, with that failure in a note (see
        ``run_keeping_own_error``). After a ``warm_start`` load, or on a carried
        position that ``checkpoint.allow_data_restart`` lets restart, a rank whose
        check refused logs why as a warning in its own log, then raises that
        failure, as a rank whose check passed does.

        Once every rank goes on to apply the position, the ranks agree that each one's
        ``load_state_dict`` succeeded (see ``agree``), so a load that fails on one rank
        alone, unexpectedly or as a loader that does not check positions refuses one,
        raises on every rank: that rank's own error, and a ``RuntimeError`` naming it on the
        others. A warm start's ``DataPositionError`` from a loader that does not check
        positions still starts that rank's data at its first sample, with a warning.
        """
        missing, self._pending_dataloader_missing = self._pending_dataloader_missing, False
        if self._pending_dataloader_state is None:
            if missing and dataloader is not None and hasattr(dataloader, "load_state_dict"):
                start = (
                    "the stream restarts at its first document"
                    if isinstance(dataloader, StreamingDataLoader)
                    else "the data starts at its first sample"
                )
                logger.warning(f"The restored checkpoint holds no data position, so {start}")
            return
        state = self._pending_dataloader_state
        carried = self._pending_dataloader_carried
        warm_start = self._pending_dataloader_warm_start
        restart = carried and self.config.allow_data_restart
        kind = _loader_kind(dataloader)
        refusals, kinds, world = self._position_refusals(
            dataloader, kind, state, refusal_raises=not (warm_start or restart)
        )
        mixed = _mixed_loaders(kinds)
        if mixed is not None and not (warm_start or restart):
            raise DataPositionError(
                f"The saved data position cannot be resumed alike on every rank: the ranks' "
                f"data loaders differ in what they can do with it ({mixed}), so some ranks "
                f"would continue the data and others start it again. Every rank must build the "
                f"same kind of loader, as build_data_pipeline does."
            )
        name = type(dataloader).__name__
        if carried and not restart and kind in ("no_state", "unchecked"):
            raise DataPositionError(
                _data_restart_refusal(
                    f"a {name} has no load_state_dict, so it cannot take the saved position"
                    if kind == "no_state"
                    else f"a {name} does not check that a saved position fits its rank, and "
                    f"the saved one may be one rank's own, which does not fit the others"
                )
            )
        self._pending_dataloader_state = None
        self._pending_dataloader_carried = False
        if mixed is not None:
            logger.warning(
                f"{_restart_lead(warm_start)}: the ranks' data loaders differ in what they can "
                f"do with it ({mixed}), so the data starts at its first sample on every rank"
                f"{'' if warm_start else ' (checkpoint.allow_data_restart=true)'}"
            )
            return
        if kind == "none":
            return
        if kind == "no_state":
            logger.warning(
                f"{_restart_lead(warm_start, carried)}: a {name} has no load_state_dict, so "
                f"the data starts at its first sample"
                f"{' (checkpoint.allow_data_restart=true)' if carried else ''}"
            )
            return
        if kind == "unchecked":
            if carried:
                logger.warning(
                    f"Dropping the saved data position on the changed topology: a {name} may "
                    f"keep one rank's own position, which does not fit the other ranks, so the "
                    f"data starts at its first sample (checkpoint.allow_data_restart=true)"
                )
                return
            error = _attempt(dataloader.load_state_dict, state)
            restarted = warm_start and isinstance(error, DataPositionError)
            if restarted:
                logger.warning(
                    f"The warm start's data position does not carry over to this run, so the "
                    f"data starts at its first sample: {error}"
                )
                error = None
            self.agree(error, "Restoring the data position")
            if not restarted:
                logger.info("Applied stashed dataloader state")
            return
        if refusals:
            mine = refusals.get(self._rank)
            first = min(refusals)
            reason = mine if mine is not None else f"rank {first}: {refusals[first]}"
            where = "" if len(refusals) == world else f" on ranks {sorted(refusals)}"
            if warm_start:
                logger.warning(
                    f"The warm start's data position does not carry over to this run{where}, so "
                    f"the data starts at its first sample on every rank: {reason}"
                )
                return
            if restart:
                logger.warning(
                    f"The saved data position does not carry over to the changed topology"
                    f"{where}, so the data starts at its first sample on every rank "
                    f"(checkpoint.allow_data_restart=true): {reason}"
                )
                return
            if carried:
                raise DataPositionError(_data_restart_refusal(reason, where))
            if mine is not None:
                raise DataPositionError(mine)
            raise DataPositionError(f"The saved data position cannot be resumed{where}: {reason}")
        self.agree(_attempt(dataloader.load_state_dict, state), "Restoring the data position")
        logger.info("Applied stashed dataloader state")

    def _position_refusals(
        self, dataloader: Any, kind: str, state: dict[str, Any], *, refusal_raises: bool
    ) -> tuple[dict[int, str], dict[int, str], int]:
        """What each rank's loader can do with ``state``, and why one that checks it cannot
        place it, gathered on every rank.

        Every rank reports ``kind``, its loader's ``_loader_kind``, and a rank whose loader
        checks positions, a ``StatefulDataLoader`` or ``StreamingDataLoader``, first checks
        the position against it with ``check_state``, which changes nothing. A rank's view
        of the data, such as a data file's size, can differ from another's, and so can its
        loader, as one a ``data_fn`` builds, so the ranks gather their kinds and verdicts
        before any rank takes or drops a position. A check that fails some other way is
        gathered too, so every rank raises together. Collective on the dedicated gloo group;
        ``apply_dataloader_state`` calls it whenever a position is pending, which the
        broadcast train state decides alike on every rank. ``refusal_raises`` says whether
        a refusal raises ``DataPositionError``, as on a resume, rather than restarting
        the data. If the gather itself raises, as on a rank that waited in it past the
        group's timeout, a rank whose check failed, or refused where ``refusal_raises``,
        still raises that error, with the gather's failure in a note, and any other
        rank raises the gather's failure, with a note naming the check (see
        ``run_keeping_own_error``). A rank whose check refused where ``refusal_raises``
        is false logs why as a warning in its own log first.

        Returns:
            Global rank -> why its loader cannot place the position (empty when every
            rank's can, or checks none); global rank -> its loader's kind; and the number of
            ranks that reported.

        Raises:
            Exception: On a rank whose check failed other than with
                ``DataPositionError``, that error; ``RuntimeError`` on every other rank.
            DataPositionError: If the gather itself raises, on a rank whose check
                refused where ``refusal_raises``.
            BaseException: If the gather itself raises, on a rank whose check passed, or
                refused where ``refusal_raises`` is false, what the gather raised, with a
                note naming the check.
        """
        failure: Exception | None = None
        refusal: DataPositionError | None = None
        verdict: tuple[str, str] | None = None
        try:
            if kind == "checked":
                dataloader.check_state(state)
        except DataPositionError as e:
            verdict = ("refused", str(e))
            if refusal_raises:
                refusal = DataPositionError(str(e))
        except Exception as e:
            failure = e
            verdict = ("failed", f"{type(e).__name__}: {_error_text(e)}")
        reports: dict[int, tuple[str, tuple[str, str] | None]] = {self._rank: (kind, verdict)}
        if dist.is_initialized():
            gathered: list[Any] = [None] * dist.get_world_size(self._sync_group)
            try:
                run_keeping_own_error(
                    lambda: dist.all_gather_object(
                        gathered, (kind, verdict), group=self._sync_group
                    ),
                    failure if failure is not None else refusal,
                    "Checking the saved data position",
                )
            except BaseException:
                if not refusal_raises and verdict is not None and verdict[0] == "refused":
                    logger.warning(
                        f"The saved data position does not carry over to this run on rank "
                        f"{self._rank}, and sharing the ranks' checks of it failed, so the run "
                        f"stops: {verdict[1]}",
                        extra={"every_rank": True},
                    )
                raise
            reports = dict(enumerate(gathered))
        if failure is not None:
            raise failure
        verdicts = {rank: report[1] for rank, report in reports.items()}
        failed = {rank: v[1] for rank, v in verdicts.items() if v is not None and v[0] == "failed"}
        if failed:
            first = min(failed)
            raise RuntimeError(
                f"Checking the saved data position failed on ranks {sorted(failed)}: "
                f"rank {first}: {failed[first]}"
            )
        refusals = {rank: v[1] for rank, v in verdicts.items() if v is not None}
        kinds = {rank: report[0] for rank, report in reports.items()}
        return refusals, kinds, len(reports)

    def _resolve_load_path(self, path: str | None = None) -> Path | None:
        """Resolve the checkpoint path to load from.

        Returns the raw resolution (explicit path, ``load_path``, or the
        ``latest`` symlink target). The DCP-durability fallback for an
        interrupted async flush is applied separately in ``load()``,
        scoped to the case where DCP state is actually being loaded — so
        it never interferes with DCP-excluded loads (e.g. fine-tuning).
        """
        if path is not None:
            p = Path(path)
            return p if p.exists() else None

        if self.config.load_path:
            p = Path(self.config.load_path)
            return p if p.exists() else None

        latest = self._latest_link()
        if latest.exists():
            return latest.resolve()

        return None

    def _agreed_load_dir(
        self, path: str | None, fall_back: bool
    ) -> tuple[Path | None, SavedLayout | None, _MetadataOutcome | None]:
        """Return the checkpoint rank 0 resolves for a load, and its layout, on every rank.

        Rank 0 resolves ``path`` (see ``_resolve_load_path``), following symlinks, and, with
        ``fall_back`` (an exact resume that reads DCP shards), takes the newest complete
        ``step_N`` beside it when that one is not a complete save (see
        ``_newest_saved_beside``). It then reads the chosen checkpoint's ``metadata.json``, and
        how the checkpoint lays out its DCP shards (see ``saved_layout``), None for one that
        holds no DCP index. It broadcasts the directory and the layout, or why it could not
        choose, so every rank loads the same directory as the same layout, or returns or raises
        together, whatever its own view of the filesystem. Every rank must call this.

        Returns:
            The directory and the layout, both None when no checkpoint resolves, and on rank 0
            its read of ``metadata.json`` (see ``_broadcast_metadata``), None on every other
            rank, so the whole load decides from one read of the record.

        Raises:
            Exception: On rank 0, what resolving the checkpoint raised.
            RuntimeError: On every other rank, naming rank 0's error.
        """
        outcome: list[dict[str, Any]] = [{"dir": None, "layout": None, "error": None}]
        read: _MetadataOutcome | None = None
        error: Exception | None = None
        if self._rank == 0 or not dist.is_initialized():
            try:
                resolved = self._resolve_load_path(path)
                if resolved is not None:
                    resolved = resolved.resolve()
                if resolved is not None and fall_back:
                    resolved = self._newest_saved_beside(resolved, self._pp_size).resolve()
                layout = None
                if resolved is not None:
                    read = _metadata_outcome(resolved)
                    layout = saved_layout(resolved, read[0] or {})
                outcome[0] = {
                    "dir": None if resolved is None else str(resolved),
                    "layout": layout,
                    "error": None,
                }
            except Exception as e:
                error = e
                outcome[0] = {
                    "dir": None,
                    "layout": None,
                    "error": f"{type(e).__name__}: {_error_text(e)}",
                }
        if dist.is_initialized():
            dist.broadcast_object_list(outcome, src=0)
        if error is not None:
            raise error
        chosen, reason = outcome[0]["dir"], outcome[0]["error"]
        if reason is not None:
            raise RuntimeError(f"Rank 0 could not pick the checkpoint to load: {reason}")
        if chosen is None:
            return None, None, None
        return Path(chosen), outcome[0]["layout"], read

    @staticmethod
    def _newest_saved_beside(resolved: Path, num_stages: int | None = None) -> Path:
        """``resolved``, or the newest ``step_N`` beside it that is complete if it is not.

        A checkpoint is complete when ``is_complete_checkpoint`` accepts it with ``num_stages``,
        the run's pipeline degree, and with the train state an exact resume restores: the rule
        ``resolve_resume_path`` applies, so the two never disagree on a checkpoint. A switch is
        logged, so resume degrades to the last complete step instead of failing in
        ``dcp.load`` with "metadata is None" or on the missing train state; ``resolved`` comes
        back when no step beside it qualifies.
        """
        reason = _incomplete_reason(resolved, num_stages)
        if reason is None:
            return resolved
        saved = {
            int(number): d
            for d in resolved.parent.iterdir()
            if d.name.startswith("step_")
            and (number := d.name.removeprefix("step_")).isdigit()
            and is_complete_checkpoint(d, num_stages)
        }
        if not saved:
            return resolved
        fallback = saved[max(saved)]
        logger.warning(
            f"{resolved} is not a complete save ({reason}), so the save that wrote it was "
            f"likely cut short, or it lost a file since. Resuming from {fallback} instead, the "
            f"newest checkpoint beside it whose save completed."
        )
        return fallback

    def _optimizers_saved_in(
        self, dcp_dir: Path, keys: Collection[str]
    ) -> list[torch.optim.Optimizer]:
        """Return the optimizers saved in ``dcp_dir``; warn if the inner ones are missing.

        The inner ones are missing from a checkpoint saved before they were checkpointed,
        whose param groups are as many as the outer optimizer's and hold none of the inner
        ones' settings (see ``_saved_inner_groups``).
        """
        inner = self.checkpointed_optimizers[1:]
        if (
            not inner
            or _saved_optimizer_param_groups(keys) != len(self.optimizer.param_groups)
            or _saved_inner_groups(keys, self.optimizer, inner)
        ):
            return self.checkpointed_optimizers
        name = type(self.optimizer).__name__
        n_params = sum(p.numel() for opt in inner for g in opt.param_groups for p in g["params"])
        logger.warning(
            f"{dcp_dir} holds only {name}'s own optimizer state: it was saved before "
            f"{name}'s inner optimizer was checkpointed. Resuming {name}'s state alone; the "
            f"{n_params:,} parameters its inner optimizer updates start from fresh moments, "
            f"so this resume is not bit-exact. Checkpoints saved from now on include them."
        )
        return self.checkpointed_optimizers[:1]

    def _cleanup(self) -> None:
        """Remove old checkpoints beyond the retention limit.

        Never removed regardless of retention: the current ``latest`` target,
        the directory the last ``save()`` writes into (``_inflight_dir``), whose
        async flush may still be running, a deferred async checkpoint
        (``_pending_finalize``), and any dynamic-window milestone
        (``CheckpointConfig.is_dynamic_milestone``), so the dense early-dynamics
        checkpoints survive even with a finite ``keep_last_n``. A save drains
        ``_pending_finalize``, which runs this cleanup, only after its own
        flush is dispatched, or when it fails before writing anything, so
        ``_inflight_dir`` is what keeps a checkpoint that is not among the
        newest, as after a rewind, from being deleted while it is written.

        A directory that NFS briefly keeps non-empty is retried after 0.05, 0.1,
        0.2 and 0.4 s, waits that all the removals of one cleanup share, so a
        cleanup requests at most 0.75 s of retry sleep. One that still cannot be
        removed is logged and left for the next cleanup.

        Only the directories named ``step_<N>`` are checkpoints here (see ``_step_dirs``):
        another entry, such as ``step_best`` or ``step_3_old``, is neither counted toward
        ``keep_last_n`` nor removed.
        """
        keep = self.config.keep_last_n
        if keep <= 0:
            return

        ckpt_dirs = _step_dirs(self.base_dir)

        protected: set[Path] = set()
        latest = self._latest_link()
        if latest.exists():
            protected.add(latest.resolve())
        if self._pending_finalize is not None:
            protected.add(self._pending_finalize[1].resolve())
        if self._inflight_dir is not None:
            protected.add(self._inflight_dir.resolve())

        for step, d in ckpt_dirs:
            if self.config.is_dynamic_milestone(step):
                protected.add(d.resolve())

        to_remove = ckpt_dirs[:-keep] if len(ckpt_dirs) > keep else []
        delays = iter(_REMOVE_RETRY_DELAYS)
        for _, d in to_remove:
            if d.resolve() in protected:
                continue
            try:
                _remove_tree(d, self._sidecar_lock, delays)
            except OSError as e:
                logger.warning(
                    f"Could not remove old checkpoint {d} ({e}); the next cleanup retries it"
                )
                continue
            logger.info(f"Removed old checkpoint: {d}")
