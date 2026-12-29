"""Distributed sampler with deterministic shuffling and skip-ahead.

Correctly partitions data across data-parallel ranks with:
  - Epoch-based re-shuffling with deterministic seeds
  - Skip-ahead for exact resumption after checkpoint load
  - Handling of uneven dataset sizes (drop last partial batch)
"""

from __future__ import annotations

import logging
import math

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler

logger = logging.getLogger(__name__)

GLOBAL_ORDER = "global"


def _validate_weights(weights: list[float], context: str) -> None:
    """Fail fast on empty, negative, or all-zero weight lists.

    The two normalization branches in ``MixtureSampler`` disagree on all-zero
    input: the ``temperature == 1.0`` branch divides by ``sum(weights)`` and
    raises ``ZeroDivisionError``; the ``temperature != 1.0`` branch clamps via
    ``max(w, 1e-12)`` and silently produces uniform sampling. Reject both
    cases up-front with a clear error so misconfigured phase transitions
    surface immediately instead of crashing mid-run or drifting silently.
    """
    if not weights:
        raise ValueError(f"{context}: weights list is empty")
    if any(w < 0 for w in weights):
        raise ValueError(f"{context}: weights must be non-negative, got {weights}")
    if sum(weights) <= 0:
        raise ValueError(
            f"{context}: weights must sum to > 0 (at least one dataset must have "
            f"weight > 0), got {weights}"
        )


def _mixture_probs(weights: list[float], temperature: float) -> list[float]:
    """Normalize ``weights`` into sampling probabilities, flattened by ``temperature``."""
    if temperature != 1.0:
        log_w = [math.log(max(w, 1e-12)) / temperature for w in weights]
        max_lw = max(log_w)
        scaled = [math.exp(lw - max_lw) for lw in log_w]
        total = sum(scaled)
        return [s / total for s in scaled]
    total_w = sum(weights)
    return [w / total_w for w in weights]


def _apportion(total: int, probs: list[float]) -> list[int]:
    """Split ``total`` draws across datasets in proportion to ``probs``.

    Each share is rounded, then the rounding difference moves one draw at a
    time across the datasets in order of decreasing probability.
    """
    counts = [round(p * total) for p in probs]
    diff = total - sum(counts)
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    for i in range(abs(diff)):
        counts[order[i % len(probs)]] += 1 if diff > 0 else -1
    return counts


def _capped_shares(total: int, probs: list[float], caps: list[int]) -> list[int]:
    """Split ``total`` draws in proportion to ``probs`` with no dataset above its cap.

    The draws a cap turns away go to the datasets with room left, in order of
    decreasing probability. The caps must add up to at least ``total``.
    """
    counts = [min(share, cap) for share, cap in zip(_apportion(total, probs), caps, strict=True)]
    left = total - sum(counts)
    for i in sorted(range(len(probs)), key=lambda i: -probs[i]):
        more = min(left, caps[i] - counts[i])
        counts[i] += more
        left -= more
    return counts


def _pick(count: int, unseen: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """``count`` samples: ``unseen`` in order, then ``pool`` from its start, repeated as needed."""
    if count <= len(unseen):
        return unseen[:count]
    extra = count - len(unseen)
    return torch.cat([unseen, pool.repeat(extra // len(pool) + 1)[:extra]])


def _pad_to_multiple(indices: list[int], multiple: int) -> list[int]:
    """``indices`` extended to a multiple of ``multiple`` entries by repeating it from its start.

    A list shorter than its padding repeats as many times as needed, so the
    ``multiple`` strided shares of the result all have the same length.
    """
    padding = -len(indices) % multiple
    return indices + [indices[i % len(indices)] for i in range(padding)]


def _samples_after(num_samples: int, num_replicas: int, position: int) -> int:
    """Samples each rank yields from global ``position`` on, out of ``num_samples`` per rank."""
    q, m = divmod(position, num_replicas)
    return max(0, num_samples - q - (1 if m else 0))


def _first_after(position: int, num_replicas: int, rank: int) -> int:
    """Index in ``rank``'s share of its first sample at or after global ``position``."""
    q, m = divmod(position, num_replicas)
    return q + (1 if rank < m else 0)


class DistributedSampler(Sampler[int]):
    """Deterministic distributed sampler with skip-ahead support.

    Partitions dataset indices across data-parallel ranks. Each rank
    sees a unique, non-overlapping subset of the data. Every epoch has
    one global order, the same at any ``num_replicas``, and rank ``r``
    reads positions ``r``, ``r + num_replicas``, ... of it, so a resume
    position counted in that order (``set_position``) carries over to
    another number of ranks.

    Args:
        dataset: Dataset to sample from.
        num_replicas: Number of data-parallel ranks (default: world_size).
        rank: Current rank (default: from dist).
        shuffle: Whether to shuffle indices.
        seed: Base random seed for deterministic shuffling.
        drop_last: Drop samples that don't divide evenly across ranks.
    """

    def __init__(
        self,
        dataset: Dataset,
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last

        total = len(dataset)  # type: ignore[reportArgumentType]
        if drop_last:
            self.num_samples = total // num_replicas
            self.total_size = self.num_samples * num_replicas
        else:
            self.num_samples = math.ceil(total / num_replicas)
            self.total_size = self.num_samples * num_replicas

        self._epoch = 0
        self._skip = 0
        self._position = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for deterministic re-shuffling."""
        self._epoch = epoch

    def set_skip(self, skip: int) -> None:
        """Set number of samples to skip (for resumption after checkpoint)."""
        self._skip = skip
        self._position = 0

    def set_position(self, position: int) -> None:
        """Start the next pass at sample ``position`` of the epoch's global order.

        ``position`` counts the samples all ranks have read together, so it
        means the same at any ``num_replicas``. Rank ``r`` starts at its first
        sample at or after ``position``, and every rank yields
        ``samples_after(position)`` samples, so the ranks stay in step and none
        reads a sample before ``position`` again. Applies to the next pass only.
        """
        self._position = position
        self._skip = 0

    def samples_after(self, position: int) -> int:
        """How many samples each rank yields in a pass that starts at ``position``."""
        return _samples_after(self.num_samples, self.num_replicas, position)

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self._epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()  # type: ignore[reportArgumentType]
        else:
            indices = list(range(len(self.dataset)))  # type: ignore[reportArgumentType]

        if self.drop_last:
            indices = indices[: self.total_size]
        else:
            indices = _pad_to_multiple(indices, self.num_replicas)

        indices = indices[self.rank : self.total_size : self.num_replicas]
        assert len(indices) == self.num_samples

        if self._position > 0:
            start = _first_after(self._position, self.num_replicas, self.rank)
            indices = indices[start : start + self.samples_after(self._position)]
            self._position = 0
        elif self._skip > 0:
            indices = indices[self._skip :]
            self._skip = 0

        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def state_dict(self) -> dict:
        """Return checkpoint state. Keys: ``epoch``, ``seed``, ``num_replicas``, ``rank``."""
        return {
            "epoch": self._epoch,
            "seed": self.seed,
            "num_replicas": self.num_replicas,
            "rank": self.rank,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore from checkpoint. Only ``epoch`` is restored; rank info is local."""
        self._epoch = state.get("epoch", 0)


PER_RANK_ORDER_REFUSAL = (
    "The checkpoint holds a mixture data position in the per-rank order that mixtures drew "
    "before they dealt one global sample order to the ranks. This version no longer builds "
    "that order, so the position would read other samples than the saving run. To finish the "
    "run, resume it on the KempnerForge commit that saved the checkpoint. To continue from its "
    "weights, start a new run with an empty checkpoint.dir, checkpoint.load_path set to the "
    'checkpoint and checkpoint.exclude_from_loading = ["optimizer", "train_state"]; the data '
    "then starts at its first sample."
)


def _deal(order: torch.Tensor, num_replicas: int, rank: int, drop_last: bool) -> torch.Tensor:
    """``rank``'s share of the global ``order``: entries ``rank``, ``rank + num_replicas``, ...

    With ``drop_last`` the tail that does not fill a round is cut; without it
    the order repeats from its start to fill the last round.
    """
    length = len(order)
    if drop_last:
        order = order[: length - length % num_replicas]
    elif length % num_replicas:
        order = order[torch.arange(length + (-length % num_replicas)) % length]
    return order[rank::num_replicas]


class MixtureSampler(Sampler[int]):
    """Weighted sampler over a :class:`MixtureDataset`.

    Every epoch has one global sample order, built from the seed, the epoch,
    the weights and the sub-dataset sizes alone, so it is the same at any
    ``num_replicas``. The ``weights`` control what fraction of the epoch is
    drawn from each dataset: one with a larger share than its size is
    oversampled. The epoch holds as many draws as the mixture holds samples,
    and rank ``r`` reads positions ``r``, ``r + num_replicas``, ... of it, as
    :class:`DistributedSampler` deals its order. A resume position counts the
    samples all ranks read together (``set_position``), so it carries over to
    another number of ranks.

    Weights set by ``update_weights`` apply from the next pass. A pass that
    starts inside the epoch, at a position set after the change, draws the
    rest of the epoch's global order with the new weights, from the samples
    the epoch has not drawn first, so a dataset that no weighting of the epoch
    oversamples draws no sample twice in the epoch. The state dict records the
    weights the epoch drew with from its start and from each such global
    position, so a resume on any number of ranks draws what the uninterrupted
    run draws, and weights that differ at a resume apply from the saved
    position.

    A positive weight on an empty sub-dataset raises ``ValueError``, at
    construction and in ``update_weights`` (``check_weights`` tests weights
    the same way), naming it. An empty sub-dataset takes no draws even when a
    temperature gives its zero weight a small probability: its share of the
    epoch goes to the others.

    Args:
        cumulative_sizes: ``[0, len(ds0), len(ds0)+len(ds1), ...]``
            from ``MixtureDataset.cumulative_sizes``.
        weights: Per-dataset sampling weights (normalized internally).
        num_replicas: Number of data-parallel ranks.
        rank: Current rank.
        shuffle: Whether to shuffle indices.
        seed: Base random seed.
        drop_last: Drop the end of the epoch's order that does not fill a round
            of all ranks; without it the order repeats from its start to fill one.
        temperature: Weight temperature (1.0 = as-is, >1 → more uniform).
        names: Name of each sub-dataset in error messages (default: its index).
    """

    def __init__(
        self,
        cumulative_sizes: list[int],
        weights: list[float],
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
        temperature: float = 1.0,
        names: list[str] | None = None,
    ) -> None:
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0

        n = len(cumulative_sizes) - 1
        self._dataset_sizes = [cumulative_sizes[i + 1] - cumulative_sizes[i] for i in range(n)]
        self._offsets = list(cumulative_sizes[:n])

        if len(weights) != n:
            raise ValueError(f"Expected {n} weights, got {len(weights)}")
        _validate_weights(weights, "MixtureSampler(weights=...)")
        if names is not None and len(names) != n:
            raise ValueError(f"Expected {n} names, got {len(names)}")

        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self._names = list(names) if names is not None else None
        self._refuse_undrawable(weights)

        self._total = sum(self._dataset_sizes)
        if drop_last:
            self.num_samples = self._total // num_replicas
        else:
            self.num_samples = math.ceil(self._total / num_replicas)
        self._probs = _mixture_probs(weights, temperature)
        self._epoch = 0
        self._position = 0
        self._epoch_weights: list[tuple[int, list[float]]] = []
        self._weights_epoch: int | None = None

    def _refuse_undrawable(self, weights: list[float]) -> None:
        """Refuse a positive weight on an empty sub-dataset."""
        for i, (size, weight) in enumerate(zip(self._dataset_sizes, weights, strict=True)):
            if weight <= 0 or size > 0:
                continue
            name = f"Sub-dataset {i}" if self._names is None else f"Sub-dataset {self._names[i]!r}"
            raise ValueError(
                f"{name} has no samples, so no rank would draw from it and its weight "
                f"{weight:g} would be ignored. Give it samples, leave it out of the "
                f"mixture, or give it weight 0 (in a training run, through a data phase)."
            )

    def _targets(self, probs: list[float]) -> list[int]:
        """Draws per sub-dataset under ``probs``; none from an empty one."""
        caps = [self._total if size > 0 else 0 for size in self._dataset_sizes]
        return _capped_shares(self._total, probs, caps)

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for deterministic re-shuffling."""
        self._epoch = epoch

    def set_position(self, position: int) -> None:
        """Start the next pass at sample ``position`` of the epoch's global order.

        ``position`` counts the samples all ranks have read together, so it
        means the same at any ``num_replicas``. Rank ``r`` starts at its first
        sample at or after ``position``, and every rank yields
        ``samples_after(position)`` samples. Weights set by ``update_weights``
        since the last pass apply from ``position``. Applies to the next pass only.
        """
        self._position = position

    def samples_after(self, position: int) -> int:
        """How many samples each rank yields in a pass that starts at ``position``."""
        return _samples_after(self.num_samples, self.num_replicas, position)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        position, self._position = self._position, 0
        self._note_weights(position)
        share = _deal(self._epoch_order(), self.num_replicas, self.rank, self.drop_last)
        start = _first_after(position, self.num_replicas, self.rank)
        return iter(share[start : start + self.samples_after(position)].tolist())

    def _note_weights(self, position: int) -> None:
        """Record that the epoch draws with the current weights from ``position`` on."""
        if position == 0 or self._weights_epoch != self._epoch:
            self._epoch_weights = [(0, list(self._probs))]
            self._weights_epoch = self._epoch
            return
        kept = [entry for entry in self._epoch_weights if entry[0] < position]
        if kept[-1][1] != self._probs:
            kept.append((position, list(self._probs)))
        self._epoch_weights = kept

    def _shuffled(self, order: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        if not self.shuffle:
            return order
        return order[torch.randperm(len(order), generator=g)]

    def _rest(
        self,
        drawn: torch.Tensor,
        length: int,
        probs: list[float],
        pools: list[torch.Tensor],
        oversampled: list[bool],
        g: torch.Generator,
    ) -> torch.Tensor:
        """``length`` more samples under ``probs``, those not in ``drawn`` first."""
        seen = torch.zeros(self._total, dtype=torch.bool)
        seen[drawn] = True
        unseen = [
            pool[~seen[pool + offset]] for pool, offset in zip(pools, self._offsets, strict=True)
        ]
        caps = [
            length if over and len(pool) else len(left)
            for over, pool, left in zip(oversampled, pools, unseen, strict=True)
        ]
        counts = _capped_shares(length, probs, caps)
        rest = [
            offset + _pick(count, left, pool)
            for pool, left, offset, count in zip(pools, unseen, self._offsets, counts, strict=True)
        ]
        return self._shuffled(torch.cat(rest), g)

    def _epoch_order(self) -> torch.Tensor:
        """The epoch's global order, under the weights it recorded.

        Each sub-dataset is permuted once with the epoch's generator, seeded by
        the seed and the epoch alone; a dataset's draws take its permutation
        from the start, repeating it when its share exceeds its size, and the
        draws of all datasets are then shuffled together. After a change of
        weights at a position, the rest of the order is drawn the same way,
        from the samples the order before that position has not drawn first.
        """
        g = torch.Generator().manual_seed(self.seed + self._epoch)
        pools = [
            torch.randperm(size, generator=g) if self.shuffle else torch.arange(size)
            for size in self._dataset_sizes
        ]
        targets = self._targets(self._epoch_weights[0][1])
        order = self._shuffled(
            torch.cat(
                [
                    offset + _pick(target, pool, pool)
                    for pool, offset, target in zip(pools, self._offsets, targets, strict=True)
                ]
            ),
            g,
        )
        oversampled = [
            target > size for target, size in zip(targets, self._dataset_sizes, strict=True)
        ]
        for position, probs in self._epoch_weights[1:]:
            targets = self._targets(probs)
            oversampled = [
                over or target > size
                for over, target, size in zip(
                    oversampled, targets, self._dataset_sizes, strict=True
                )
            ]
            drawn = order[:position]
            length = max(0, self._total - position)
            order = torch.cat([drawn, self._rest(drawn, length, probs, pools, oversampled, g)])
        return order

    def state_dict(self) -> dict:
        """Return checkpoint state.

        Keys: ``epoch``, ``seed``, ``num_replicas``, ``rank``, ``order`` (always
        ``"global"``: the positions count samples of the epoch's global order),
        and, from the epoch's first pass or a loaded record of it on,
        ``epoch_weights``: the sampling probabilities the epoch drew with, as
        ``[position, probabilities]`` pairs from position 0, at global positions.
        """
        state: dict = {
            "epoch": self._epoch,
            "seed": self.seed,
            "num_replicas": self.num_replicas,
            "rank": self.rank,
            "order": GLOBAL_ORDER,
        }
        if self._weights_epoch == self._epoch:
            state["epoch_weights"] = [[pos, list(probs)] for pos, probs in self._epoch_weights]
        return state

    @property
    def probabilities(self) -> list[float]:
        """The sampling probabilities the next pass draws with, one per sub-dataset.

        The weights the sampler was built with or ``update_weights`` set last, normalized and
        flattened by their temperature. A pass inside an epoch whose record holds other ones
        draws the rest of the epoch with these (see ``state_dict``'s ``epoch_weights``).
        """
        return list(self._probs)

    def update_weights(self, weights: list[float], temperature: float = 1.0) -> None:
        """Update sampling weights for phase transitions.

        Takes effect on the next ``__iter__()`` call: a pass at the start of an
        epoch draws the epoch with the new weights, and a pass that starts
        inside the epoch draws the rest of it with them (see the class).
        Weights ``check_weights`` refuses raise ``ValueError`` and leave the
        sampler unchanged.
        """
        self.check_weights(weights)
        self._probs = _mixture_probs(weights, temperature)

    def check_weights(self, weights: list[float]) -> None:
        """Raise ``ValueError`` for weights ``update_weights`` would refuse; change nothing.

        Refused: a count other than one weight per sub-dataset, a negative or
        all-zero list, and a positive weight on an empty sub-dataset, which
        the error names. A caller can check weights it will apply later, such
        as a later data phase's, before training starts.
        """
        n = len(self._dataset_sizes)
        if len(weights) != n:
            raise ValueError(f"Expected {n} weights, got {len(weights)}")
        _validate_weights(weights, "MixtureSampler.update_weights")
        self._refuse_undrawable(weights)

    def load_state_dict(self, state: dict) -> None:
        """Restore from checkpoint: the epoch and the weights it recorded.

        A record of ``epoch_weights`` for another number of datasets is
        dropped with a warning; the epoch then continues as one drawn with the
        current weights from its start, as a state without the record does.

        Raises:
            ValueError: ``state`` records ``epoch_weights`` without
                ``order = "global"``: its positions count one rank's samples of
                the per-rank order an earlier version drew, which this sampler
                does not build. The message names the ways out.
        """
        saved = state.get("epoch_weights")
        if saved is not None and state.get("order") != GLOBAL_ORDER:
            raise ValueError(PER_RANK_ORDER_REFUSAL)
        self._epoch = state.get("epoch", 0)
        if saved and any(len(probs) != len(self._dataset_sizes) for _, probs in saved):
            logger.warning(
                f"The checkpoint records the mixture weights of epoch {self._epoch} for "
                f"{len(saved[0][1])} datasets but this mixture has {len(self._dataset_sizes)}, "
                f"so the rest of the epoch is drawn as if the current weights had held from "
                f"its start, which can skip or repeat samples"
            )
            saved = None
        self._epoch_weights = [(position, list(probs)) for position, probs in saved or []]
        self._weights_epoch = self._epoch if saved else None
