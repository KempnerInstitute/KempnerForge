# Sampler

Two sampler classes in
[`kempnerforge/data/sampler.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/data/sampler.py):

- **`DistributedSampler`** — rank-partitioned, deterministic shuffle,
  skip-ahead for resume. The default.
- **`MixtureSampler`**: weighted sampling over a `MixtureDataset`, one
  global order per epoch dealt to the ranks.

Both expose `set_epoch(epoch)`, `set_position(position)`,
`samples_after(position)`, and `state_dict()` / `load_state_dict()`, the
contract that `StatefulDataLoader` assumes. `set_position` resumes at a
position in the epoch's global order, the same on any number of ranks
(see [Resume position](#resume-position)).

## `DistributedSampler`

Indices are partitioned across DP ranks with a stride pattern, not a
contiguous block. Rank `r` of `N` ranks gets indices
`perm[r], perm[r+N], perm[r+2N], ...`:

```python
# kempnerforge/data/sampler.py — DistributedSampler.__iter__
if self.shuffle:
    g = torch.Generator()
    g.manual_seed(self.seed + self._epoch)
    indices = torch.randperm(len(self.dataset), generator=g).tolist()
else:
    indices = list(range(len(self.dataset)))

if self.drop_last:
    indices = indices[: self.total_size]   # total = num_samples * num_replicas
else:
    indices = _pad_to_multiple(indices, self.num_replicas)

# Stride partition
indices = indices[self.rank : self.total_size : self.num_replicas]
```

Why stride, not contiguous? With stride, changing `num_replicas`
between runs *does* change which rank sees which samples — but every
sample is still seen exactly once per epoch and the seed-derived
shuffle is identical. Contiguous block partitions are more sensitive
to dataset-size / rank-count interactions.

### Shuffle seeding

The shuffle is keyed on `seed + epoch`, where `seed` is
`TrainConfig.seed` (default 42) and `epoch` is set via
`set_epoch(self._epoch)` at the top of every `StatefulDataLoader.__iter__`.
Two runs with the same seed and the same number of ranks produce
identical shuffle orders every epoch.

### Drop-last vs pad-wrap

```python
if drop_last:
    self.num_samples = total // num_replicas
    self.total_size  = self.num_samples * num_replicas      # shorter than total
else:
    self.num_samples = math.ceil(total / num_replicas)
    self.total_size  = self.num_samples * num_replicas      # padded by wrap-around
```

Without `drop_last`, the padding repeats the shuffled list from its
start, as many times as it takes to reach `total_size`, so even a
dataset with fewer samples than half the ranks gives every rank
`num_samples` indices (torch's `DistributedSampler` pads the same way).
`MixtureSampler` cuts or pads its epoch's global order the same way
before it deals it.

KempnerForge defaults to `drop_last=True` in every call site. Losing
a handful of samples per epoch at world sizes of 16-64 is a
rounding-error effect at pretraining scale; the upside is every rank
does exactly the same amount of work, every step.

### Skip-ahead

```python
# At the end of __iter__
if self._skip > 0:
    indices = indices[self._skip :]
    self._skip = 0   # one-shot — resets after being applied
```

`DistributedSampler.set_skip(k)` tells the sampler "drop the first `k`
samples from this rank's index list". `StatefulDataLoader` resumes with
`set_position` instead (see [Resume position](#resume-position)). The
reset after application is important: on the *next* epoch, no skip is
applied, and iteration starts from index 0.

### Resume position

`set_skip(k)` counts this rank's samples, so it is right only on the
data-parallel size that saved it. `set_position(G)` counts the samples of
the epoch's global order that all ranks consumed together, which means
the same on any `num_replicas`. With `G = q * num_replicas + m`, rank `r`
skips its `q + (1 if r < m else 0)` samples that come before position `G`,
and every rank yields `samples_after(G) = num_samples - q - (1 if m else 0)`
samples, so no rank runs out of batches early. Like the skip, the position
applies to the next pass only. `MixtureSampler.set_position` works the same
way on its global order. `StatefulDataLoader` uses it for every resume; see
[Stateful dataloader § Resuming on another data-parallel size](stateful-dataloader.md#resuming-on-another-data-parallel-size).

## `MixtureSampler`

Used when `data.datasets` contains multiple sources. Every epoch has one
global sample order, built from the seed, the epoch, the weights and the
sub-dataset sizes alone, so it is the same at any `num_replicas`. Rank `r`
reads positions `r, r + N, r + 2N, ...` of it, as `DistributedSampler`
deals its permutation, and a resume position counts the samples all ranks
read together.

In `__init__` (and in `update_weights`, for the probabilities):

1. **Probabilities**: `weights` normalized, with optional temperature
   scaling; see [Mixing and annealing](mixing-and-annealing.md).
2. **Epoch length**: the global order holds as many draws as the mixture
   holds samples. Each rank yields `total // num_replicas` of them (or the
   `ceil` with `drop_last=False`), as `DistributedSampler` does.

A positive weight on an empty sub-dataset gives no draw anything to take,
so `__init__` and `update_weights` refuse it with a `ValueError` that names
it (the pipeline passes each `[[data.datasets]]` source's name as
`names`) and lists the fixes: give it samples, leave it out of the
mixture, or give it weight 0. `check_weights` refuses the same weights
without changing the sampler. A sub-dataset with fewer samples than ranks
is drawn like any other: its draws sit in the global order, and the ranks
deal them. A zero-weight sub-dataset of any size is allowed, and an empty
one takes no draws, also when a temperature gives a zero weight a small
probability.

The training pipeline builds the sampler with the weights a data phase at
step 0 sets, so such a phase can give an empty source weight 0; weights the
sampler refuses there stop the build with an error that names the phase.
`check_phase_weights` checks every phase's weights with `check_weights`
before training starts, also against a mixture a `data_fn` built, so a
phase that would weight an empty source stops the run then, not when it
begins. `run_training` runs it with the data build on every rank, and
`build_phase_state` runs it too.

Each `__iter__()` then builds the epoch's global order:

3. **Shuffled indexes**: every sub-dataset is permuted once with a
   generator seeded with `seed + epoch`.
4. **Target counts**: `round(p * total)` per dataset, with a rounding-fix
   pass that adds or subtracts 1 from datasets in probability order until
   the total matches exactly; an empty dataset's share goes to the others.
5. **Oversample if needed**: a dataset takes its permutation from the
   start, repeated when its target exceeds its size.
6. **Global offset**: each sub-dataset's local index is added to its
   offset so the final list indexes into the parent `MixtureDataset`.
7. **Final shuffle**: the assembled list is shuffled once more so samples
   from different sources are interleaved, not grouped.
8. **Weights changed inside the epoch**: when the weights changed after
   the epoch began and the pass starts at a position inside the epoch, the
   order keeps its first `position` entries and draws the rest under the
   new weights, from the samples not drawn in the epoch first. Every
   earlier change of the epoch is replayed the same way, in order (see
   [Mixing and annealing § Phase changes inside an epoch](mixing-and-annealing.md#phase-changes-inside-an-epoch)).
9. **Deal**: the order is cut to whole rounds of `num_replicas` (or padded
   from its start without `drop_last`), and rank `r` takes every
   `num_replicas`-th entry from `r`, from its first one at or after the
   pass's position.

### `update_weights(weights, temperature)`

Called by the training loop at phase boundaries. Recomputes the
probabilities; takes effect on the next `__iter__()` call, which draws a
new epoch with them, or the rest of the current one when it starts inside
it (step 8). The sampler's internal `seed + epoch` behavior is
unchanged: weight changes don't re-seed. The `probabilities` property
gives the ones the next pass draws with, which the batch record writes
(see [Stateful dataloader § Recording what each step trained on](stateful-dataloader.md#recording-what-each-step-trained-on)).

### Resume behavior

The state dict records the weights the epoch drew with from its start and
from each global position where they changed, so a resume on any number of
ranks rebuilds the same order, phase changes before the saved position
included, and weights that differ at the resume apply from the saved
position as a change of their own.

Mixture checkpoints saved before mixtures used one global order hold a
position in a per-rank order this version no longer builds. Their sampler
state has no `order` key, and `StatefulDataLoader` refuses them on any
data-parallel size with a `DataPositionError` that names the two ways out:
finish the run on the KempnerForge commit that saved the checkpoint, or
start a new run from its weights with an empty `checkpoint.dir`,
`checkpoint.load_path` set to the checkpoint and
`checkpoint.exclude_from_loading = ["optimizer", "train_state"]`.

## What's in `state_dict`

Both samplers return these keys:

```python
{
    "epoch": self._epoch,
    "seed": self.seed,
    "num_replicas": self.num_replicas,
    "rank": self.rank,
}
```

`MixtureSampler` adds `"order": "global"`, which marks its positions as
positions in the epoch's global order, and `epoch_weights` from its
epoch's first pass on:
the sampling probabilities the epoch drew with, as
`[position, probabilities]` pairs from position 0, such as
`[[0, [0.5, 0.5]]]` for an epoch without a change and
`[[0, [0.5, 0.5]], [1000, [0.6, 0.4]]]` after one. Its `load_state_dict`
restores that record with `epoch`, and drops it with a warning when it
covers another number of datasets. A state without it draws the epoch
with the current weights from its start. A record without
`"order": "global"` holds per-rank positions, which `load_state_dict`
refuses with a `ValueError`.

Apart from that record, `load_state_dict` restores **only** `epoch`.
`num_replicas` and `rank` are local to this process and are re-derived
from the current world size, not transplanted from the save;
`StatefulDataLoader` compares the saved `num_replicas` with the current
one to decide whether a single-dataset position saved per rank by an
older version still applies. `seed` comes
from `TrainConfig`;
`StatefulDataLoader` logs a warning when the saved seed or the dataset
length differs from the run's, since its position counts samples of the
saved order.

## Eval sampler

Evaluation uses `DistributedSampler(eval_dataset, shuffle=False)`:

```python
# training/data_pipeline.py::build_eval_dataloader
eval_sampler = DistributedSampler(
    eval_dataset, num_replicas=dp_size, rank=dp_rank,
    shuffle=False, seed=tc.seed,
)
```

`shuffle=False` makes the order deterministic (no permutation),
which is what you want for reproducible eval loss numbers.

## See also

- [Stateful dataloader](stateful-dataloader.md) — the caller that
  drives `set_epoch`, `set_position`, and the state dict.
- [Mixing and annealing](mixing-and-annealing.md) — `update_weights`
  and how phase transitions interact with the sampler.
- [Checkpointing § Train state](../checkpointing/train-state.md) —
  the sampler state is captured inside the dataloader state dict.
