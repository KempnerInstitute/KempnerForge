# Stateful dataloader

[`StatefulDataLoader`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/data/dataloader.py)
wraps `torch.utils.data.DataLoader` with three additions:

1. Tracks the epoch and how far into it training has read, across
   iterator boundaries.
2. Exposes `state_dict()` / `load_state_dict()` that capture that
   position with the sampler state, in a form that survives a change of
   data-parallel size or batch size.
3. On resume, tells the sampler where to start, so training continues
   at the sample it reached within the current epoch.

Streaming datasets use `StreamingDataLoader` from the same module, which
resumes by replaying its stream: see [Streaming loader](#streaming-loader).

## Construction

```python
# training/data_pipeline.py
dataloader = StatefulDataLoader(
    dataset,
    batch_size=tc.batch_size,
    sampler=sampler,             # DistributedSampler or MixtureSampler
    config=config.data,
)
```

Internally it builds a plain `DataLoader` with these options wired
from `DataConfig`:

```python
DataLoader(
    dataset,
    batch_size=batch_size,
    sampler=self.sampler,
    num_workers=config.num_workers,
    pin_memory=config.pin_memory,
    prefetch_factor=config.prefetch_factor if config.num_workers > 0 else None,
    persistent_workers=config.num_workers > 0,
    drop_last=True,
)
```

Two choices worth calling out:

- **`drop_last=True`** — ensures all DP ranks see the same number of
  batches per epoch. The `DistributedSampler` already trims the
  per-rank index list for this case, so `drop_last` is effectively
  double-insurance.
- **`persistent_workers=num_workers > 0`** — workers are kept alive
  across epochs. This avoids re-importing the tokenizer and
  re-mapping shards every epoch, but means any mutable state in a
  worker process persists too.

## Iteration

```python
def __iter__(self):
    self.sampler.set_epoch(self._epoch)
    consumed = self._consumed()
    if consumed > 0:
        self.sampler.set_position(consumed)
    self._iterator = iter(self._dataloader)
    return _SizedLoaderIterator(self)

def __next__(self):
    batch = next(self._iterator)
    self._batches_yielded += 1
    return batch
```

`_consumed()` is how far into the epoch training has read: the samples of
the epoch's global order all ranks read together, with either sampler. On
`StopIteration`, `_epoch` increments, the position resets, and the next
`__iter__` call rebuilds the underlying iterator (and reseeds the
sampler via `set_epoch`).

`iter(loader)` returns an iterator over the pass it starts, and that
iterator's own `iter()` returns it, as a `DataLoader` iterator's does, so
`list(iter(loader))`, `for batch in iter(loader)` and
`zip(iter(loader), ...)` start one pass, as `list(loader)` does. The
loader holds one pass and its position, so the iterator's `next()` is the
loader's: `next(loader)` and every iterator the loader returned take the
pass's next batch, and a later `iter(loader)` starts the pass again at the
position reached. The iterator's `len()` is the loader's. The streaming
loader's iterator works the same way, without a `len()`.

## State capture

`state_dict()` returns the epoch, the batch size, the sampler state,
and the position:

- `global_position`: the samples of the epoch's global order that all
  data-parallel ranks have consumed together, `batches × batch_size ×
  num_replicas` in a run that never changed size, with a
  `DistributedSampler` and a `MixtureSampler` alike.

It also keeps the dataset length and `batches_yielded`, the position in
whole batches of this loader's size, for versions that predate the
position: this rank's batches in the epoch in a run that never changed
size, and the position divided by `batch_size × num_replicas`, one
micro-batch on every data-parallel rank, rounded down, after a resize.
And it keeps `base_seed_rng_state`, the CPU generator state the loader's
iterator drew its workers' base seed from (see [Worker RNG](#worker-rng)).

`load_state_dict` first closes the loader, so workers started before the
load stop and the next `__iter__` starts new ones from the loaded state.
It restores the epoch and the sampler state and records
the position, which the next `__iter__` applies. It logs a warning when
the shuffle seed or the dataset length differs from the checkpoint's,
since the position counts samples of the saved order. A checkpoint
written before the batch size was recorded holds only `batches_yielded`;
on the saved data-parallel size it resumes as before, `batches_yielded ×
batch_size` samples into this rank's list, which is right only at the
batch size it was saved with. The loader cannot check that, so it logs
the assumption.

## Resuming on another data-parallel size

`DistributedSampler` shuffles the whole dataset with `seed + epoch` and
gives rank `r` the positions `r`, `r + num_replicas`, ... of that order.
`MixtureSampler` deals its epoch's weighted global order the same way.
Neither order depends on `num_replicas`, so `global_position` means
the same thing on any number of ranks. `set_position(G)` starts rank `r`
at its first position at or after `G`, and every rank yields the same
number of samples, `samples_after(G)`, so the ranks stay in step to the
end of the epoch. Together they read the order from `G` on, with no
sample skipped or read twice, whatever data-parallel size and batch size
saved the checkpoint. Keeping the ranks in step can drop up to one more
sample per rank at the end of that epoch, beside the partial batch
`drop_last` already drops. A position with no full batch left at the new
size starts the next epoch, and a resume onto another data-parallel size
or batch size logs both.

A checkpoint written before the batch size was recorded cannot say how
many samples of the global order were consumed, so it cannot carry over to
another data-parallel size, and `load_state_dict` raises
`DataPositionError`, naming both sizes. Resume it once on its saved
data-parallel size and batch size; the checkpoints saved after that carry
over to any size.

A mixture checkpoint saved before mixtures used one global order holds a
position in a per-rank order this version no longer builds: its sampler
state has no `"order": "global"`, and it has no `global_position`. A
`MixtureSampler` loader refuses it with `DataPositionError` on any
data-parallel size, the saving one included, rather than read other
samples than the saving run would have. The error names the two ways out:
finish the run on the KempnerForge commit that saved the checkpoint, or
start a new run from its weights with an empty `checkpoint.dir`,
`checkpoint.load_path` set to the checkpoint and
`checkpoint.exclude_from_loading = ["optimizer", "train_state"]`, which
starts the data, the optimizer and the schedule fresh.

A resume loads the checkpoint before it builds the loader, so
`CheckpointManager.load()` keeps the position, and
`CheckpointManager.apply_dataloader_state` hands it to the loader once it
is built, before its first batch. A run that leaves the call out does not
start: `run_training_loop` raises a `RuntimeError` that names it, rather
than let the loader begin again at its first sample (see
[Auto-resume](../checkpointing/auto-resume.md#where-its-called)).

`CheckpointManager.apply_dataloader_state` checks the position on every
rank with `check_state`, which changes nothing, and the ranks share their
verdicts before any rank applies it, so every rank raises together and none
is left waiting on the others, even where one rank's view of the data
differs. A `checkpoint.load_path` warm start does not raise: it logs the
reason and every rank starts the data at its first sample (see
[Auto-resume](../checkpointing/auto-resume.md#where-its-called)).
An auto-resume onto another world size or data-parallel layout stops
earlier, before any rank applies a position, unless
`checkpoint.ignore_rank_state_mismatch` is set. A checkpoint saved before
per-rank state was recorded cannot show the change, so without the flag its
position meets the rules above and raises where it cannot carry over. With
the flag, every rank applies the position the saved rank 0 reached by the
rules above and, where it cannot carry over, every rank raises
`DataPositionError`, naming the reason and `checkpoint.allow_data_restart`:
the flag lets the weights move to the new layout, not the data start
again. With `checkpoint.allow_data_restart = true` too, every rank starts
the data at its first sample with a warning instead, as a warm start does
(see
[Resharding § Scaling a run to a different world size](../checkpointing/resharding.md#scaling-a-run-to-a-different-world-size)).

## Save and restore

The training loop passes `dataloader=` at every save site, so the loader
position travels with the checkpoint:

```python
# training/loop.py::run_training_loop
ckpt_mgr.save(
    step=step,
    tokens_seen=tokens_seen,
    scheduler=scheduler,
    dataloader=data.dataloader,
    extra=ckpt_extra,
)
```

An emergency checkpoint taken mid-epoch on 64 data-parallel ranks records
e.g. `{'epoch': 7, 'batch_size': 4, 'dataset_length': 1000000, 'global_position': 3584, 'batches_yielded': 14, 'sampler': {...}, 'base_seed_rng_state': b'...'}`,
and `__iter__` re-applies the position on resume, so training picks up at
the same sample rather than at batch 0. See
[Checkpointing § Train state](../checkpointing/train-state.md#dataloader-state).

## Recording what each step trained on

With `data.batch_record = true`, rank 0 appends one JSON line per training
step to `batch_record.jsonl` in `checkpoint.dir`, with the position the
step started and ended at. The position is the one `state_dict()` gives a
checkpoint, the epoch and `global_position`, so the line of step `N` ends
where the data position of `step_N` stands. The loader counts a batch when
the step takes it, so batches its workers prefetched for later steps are
not counted. The setting is off by default, and then no file is written
and the loop reads nothing.

A run on one rank, with 3 micro-steps of 2 sequences of 8 tokens a step
over a dataset of 20 samples, records:

```json
{"event": "start", "step": 0, "tokens_seen": 0, "position": {"epoch": 0, "position": 0}, "data": {"sources": {"data.dataset_path": "/data/tokens"}, "dataset": "MemoryMappedDataset", "samples": 20, "sampler": "DistributedSampler", "seed": 42, "seq_len": 8}, "global_batch": 6, "layout": {"dp_size": 1, "batch_size": 2, "grad_accum_steps": 3}}
{"event": "step", "step": 1, "tokens_seen": 48, "before": {"epoch": 0, "position": 0}, "after": {"epoch": 0, "position": 6}}
{"event": "step", "step": 2, "tokens_seen": 96, "before": {"epoch": 0, "position": 6}, "after": {"epoch": 0, "position": 12}}
{"event": "step", "step": 3, "tokens_seen": 144, "before": {"epoch": 0, "position": 12}, "after": {"epoch": 0, "position": 18}}
{"event": "step", "step": 4, "tokens_seen": 192, "before": {"epoch": 0, "position": 18}, "after": {"epoch": 1, "position": 4}, "epoch_ends": [20]}
```

Step 4 trained on samples 18 and 19 of epoch 0's order, then 0 to 3 of
epoch 1's.

Each run appends to the file, and its first line opens its part of the
record:

- `start`, for a run that loaded no checkpoint, or `resume`, for one that
  did, with the `checkpoint` it loaded and `exact`: `true` for an
  auto-resume of the run's own checkpoint, on another layout with
  `checkpoint.ignore_rank_state_mismatch` too, and for a new run's start
  from `checkpoint.resume_path`, and `false` for a `checkpoint.load_path`
  warm start. Either gives the `step`, `tokens_seen`
  and `position` the run starts from.
- The same line says what tells this record from another run's: the
  settings that name the data (`data.dataset_path`, the `[[data.datasets]]`
  sources, the Hugging Face dataset or the `[video]` dataset, each where it
  differs from its default), the dataset class, the number of `samples`,
  the sampler and its `seed`, `train.seq_len`, and the `global_batch` in
  sequences with the `layout` that makes it, the data-parallel size,
  `batch_size` and `grad_accum_steps`. For a mixture it also gives the
  `weights` its next pass draws with, one sampling probability per source
  after the data phases active at the step it starts from, and the
  `epoch_weights` the sampler holds for the epoch, which a resume
  restored (below).

Then one `step` line per step: the step count after it, `tokens_seen`, and
the positions `before` and `after` it. A step that runs into the next epoch
also lists `epoch_ends`, the position at which each epoch it finished
ended, and on a mixture `ended_epoch_weights`, the weights each of those
epochs ended with (below), and a step skipped for a NaN or Inf loss or gradient norm, which
took its batches all the same, has `"nan_skipped": true`. The attempt
whose NaN or Inf brings the run of them to `train.nan_max_consecutive`
neither trains nor counts as a step, since the loop then rolls back or
stops, but it took its batches too: its line, written before the rollback
or the stop, is a `nan_attempt` line with the step count it was attempted
`at_step`, `tokens_seen`, and the positions `before` and `after` it. A
rollback to an earlier checkpoint after NaN steps
(`train.nan_max_rollbacks`) writes a `rollback` line with the step it
happened `at_step`, the `checkpoint`, and the step and position it goes on
from, and for a mixture the same `weights` and `epoch_weights` as a first
line. A run killed after its last
checkpoint leaves lines past it, and the run that resumes from that
checkpoint writes those steps again after its `resume` line, so the last
line of a step is the one that stands. Each line is written and flushed
as its step ends, before the step's checkpoint is saved; a line that a
kill cut short stays on a line of its own, and `read_batch_record` skips
it with a warning.

Positions name samples because an epoch's global order depends on the
sampler's seed, the epoch and the dataset, never on the number of ranks
(see [Resuming on another data-parallel size](#resuming-on-another-data-parallel-size)).
For a `DistributedSampler`, a sampler of one replica over a dataset of the
recorded length yields the whole order, and a step's samples are its
positions in it:

```python
from kempnerforge.data.sampler import DistributedSampler
from kempnerforge.training.batch_record import read_batch_record

lines = read_batch_record("/checkpoints/my_run/batch_record.jsonl")
last = max(i for i, line in enumerate(lines) if line.get("step") == 1000 and line["event"] == "step")
data = next(line["data"] for line in reversed(lines[:last]) if "data" in line)


def order(epoch: int) -> list[int]:
    sampler = DistributedSampler(range(data["samples"]), num_replicas=1, rank=0, seed=data["seed"])
    sampler.set_epoch(epoch)
    return list(sampler)


step = lines[last]
epoch, start = step["before"]["epoch"], step["before"]["position"]
indices = []
for end in step.get("epoch_ends", []):
    indices += order(epoch)[start:end]
    epoch, start = epoch + 1, 0
indices += order(epoch)[start : step["after"]["position"]]
```

`dataset[i]` for each of `indices` is a sequence step 1000 trained on.
Which rank and micro-step took each one depends on the layout; the set does
not. A `MixtureSampler` deals its order the same way, but the order also
depends on the weights the epoch drew with, which change from the position
at which a data phase starts (see [Sampler](sampler.md)). The record
writes them as the sampler keeps them, `epoch_weights`: pairs of a
position and the sampling probabilities the epoch draws with from there,
the first from position 0. A step's line gives them whenever they changed
in the step, at the epoch's first pass, at a data phase that reweights the
mixture, and in a new epoch, for the epoch its `after` position is in;
otherwise the last ones written for that epoch, on a step line or in the
`data` of the line that opened the run or the rollback, hold. A step that
runs into the next epoch also gives, in `ended_epoch_weights`, the weights
each epoch it finished ended with, one per entry of `epoch_ends`: a data
phase that starts just before an epoch's end reweights its last samples,
and the sampler keeps only the current epoch's weights, so the record
reads each one as its epoch ends. A `MixtureSampler` of one replica over
the recorded sources, loaded with an epoch's weights, gives that epoch's
order, and positions name its samples: a step's samples up to each of its
`epoch_ends` come from the order of the matching `ended_epoch_weights`,
and the rest from the order of its `after` epoch's weights, those its line
gives or else the last ones written for that epoch.
Two records whose lines match, weights included, trained on the
same samples. Two mixture runs that differ only in their data phases
draw the same samples until the first step that draws with weights only
one of them has, and their records first differ at that step's line,
which gives those weights, or at the opening line for a phase active
when the run starts.

Two runs that record the same positions at every step trained on the same
samples, as long as they read the same data with the same seed, which the
opening lines show. Within an epoch that holds on any data-parallel size
with the same global batch. The end of an epoch drops the samples that do
not fill a micro-step on every rank, which depends on the data-parallel
size and `batch_size`, so the `epoch_ends` of two layouts can differ and
their later steps read other samples (see
[Resuming on another data-parallel size](#resuming-on-another-data-parallel-size)).

Rank 0 alone writes, after one agreement at startup that it opened the
file, so a `checkpoint.dir` it cannot write to fails the run on every rank
before the first step. A write that fails later logs an error and ends the
record, and training goes on: raising on rank 0 would leave the other ranks
waiting in the next collective. The training loop refuses the setting,
before its first step, on a run whose loader is not a
`StatefulDataLoader`, such as one that trains on random tokens. A streamed
dataset (`data.hf_streaming = true`) is refused when the config is built:
its position is each data-parallel rank's count of batches in its own part
of the stream, which names no sample, and a stream resumes only on the
data-parallel size that saved it, so recording the counts, with a gather
on every step, would show nothing a checkpoint does not already hold.

To compare the state two checkpoints hold, tensor by tensor, see
[Comparing checkpoints](../checkpointing/compare.md).

## Streaming loader

`StreamingDataLoader` wraps the `torch.utils.data.DataLoader` over a
`StreamingHuggingFaceDataset`. A stream has no index to seek to, so its
position is the number of batches training took in the current pass. On
resume it rebuilds the pass and discards that many batches before
yielding, which lands on the exact next sample because the shuffle, the
split across ranks and DataLoader workers, and the packing are
deterministic. A pass restarted midway gets fresh workers, since
persistent workers keep their own copy of the dataset.

The position is saved with what decides the stream's order, and
`load_state_dict` raises `DataPositionError` when any of it changed,
since the same count would then land on different samples:

- the source: for a local directory, the data files `datasets` resolves
  for the split, by name relative to the directory and by size, so the
  same files moved to another directory still match; for a Hub dataset,
  its name and config as given; for both, the split, the text field and
  the shard count;
- the data-parallel size, the seed and shuffle buffer, `seq_len`, the
  tokenizer as named and `pack_sequences`;
- the batch size and `num_workers`.

The check does not see a file rewritten at the same size, a new revision
of a Hub dataset with the same shard count, or a new version of
`datasets` or of the tokenizer files, and any of those can shift the
replay. A map-style position meeting a stream, or the reverse, raises too.
Each rank checks the stream as it sees it, the sizes of its data files
included, and the ranks share their verdicts before any rank replays, so a
rank whose copy of a file differs stops every rank, not only itself, also
under the flag onto another layout, where `checkpoint.allow_data_restart`
restarts every rank's stream instead.
A `checkpoint.load_path` warm start does not raise: it logs the reason and
every rank starts its stream at the first document (see
[Auto-resume](../checkpointing/auto-resume.md#where-its-called)). A
replay that runs off the end of the stream starts the next pass with a
warning instead of failing on one rank.

### Replay cost

The replay reads and tokenizes the consumed part of the pass again
before the first step, and logs its progress with a rate and an estimate
of the time left. A resume at batch `k` costs about
`k × batch_size × seq_len / rate`. Measured on local JSONL with the
Llama 3.1 tokenizer, batch 4 and `seq_len` 2048 on a busy node, the rate
was about 0.88M tokens/s per rank with `num_workers = 0` and 3.2M
tokens/s with `num_workers = 4`, so a resume 10,000 batches (82M tokens)
into a pass waits about 26 s with 4 workers and 93 s without. From the
Hub, the replay downloads the consumed part again, and when the shard
count does not divide by the data-parallel size every rank downloads the
whole consumed prefix. Ranks replay at their own pace, and a difference
longer than `distributed.nccl_timeout_sec` (1800 s by default) fails the
first collective of the resumed run; a requeue then repeats the same
replay. Pre-tokenized data resumes without a replay.

### Several ranks

Every rank saves its own pass and count, with the data-parallel rank that
saved them, in the checkpoint's per-rank state
([Train state](../checkpointing/train-state.md#per-rank-state-schema-v1)).
An auto-resume restores each rank's own, so every rank replays its own
stream to where it stopped, in any pass. The ranks' parts of the stream
can differ by many batches: a rank reads whole shards when the shard
count divides by the data-parallel size, and shards differ in size. So
once the first rank finishes a pass, the ranks are in different passes
or at different counts, which their own saved positions record.

An auto-resume that `checkpoint.ignore_rank_state_mismatch` lets onto
another layout of the same data-parallel size gives each rank the position
its own data-parallel rank saved, found by the `data_parallel_rank` saved
with it, so it is exact in every pass too. On another data-parallel size
the saved positions have no counterpart, so every rank refuses the resume,
naming the changed data-parallel size, unless
`checkpoint.allow_data_restart` starts every rank's stream at the first
document, with a warning.

A `checkpoint.load_path` warm start gives every rank rank 0's position
instead, which is exact only while every rank started its current pass on
the same step, which in practice means until the first rank finishes a
pass. Past that, a rank that had fallen behind rank 0
skips data and a rank that was ahead reads data again, up to the
difference between their parts of the stream. Such a rank logs a
warning: a rank whose part of the pass is shorter than rank 0's count
runs off its end during the replay, says that the stream ended and
starts the next pass at its first batch, and in a later pass every rank
that takes another rank's position warns when it loads it. Both
warnings show in every rank's log, past the training log's rank-0
filter.

## Worker RNG

PyTorch's `DataLoader` seeds worker `k` with `base_seed + k`, and draws
`base_seed` from the parent process's CPU generator each time it starts
an iterator: at every pass with `num_workers = 0`, and with persistent
workers at the first pass and the first after `close()`. Any other pass
resets the running iterator, which keeps its base seed. Both loaders
record the CPU generator state each new iterator drew its base seed
from, and save it as `base_seed_rng_state`. After `load_state_dict`,
the next iterator draws its base seed from the saved state through a
generator of its own, so a resume neither draws from the CPU generator
where the uninterrupted run did not nor gives its workers other seeds.
With the CPU generator restored too
([Checkpointing § Train state](../checkpointing/train-state.md#rng-capture)),
the resumed run continues it as the uninterrupted run does. The
exception is a position that starts the next pass of a loader without
persistent workers: the uninterrupted run starts a new iterator there,
drawing a new base seed, and the resume does the same.

`close()` keeps the saved state, so the training loop's final
checkpoint, written after it closes the loader, resumes as a run that
never closed. The next `iter()` in the same process starts new workers
with a base seed drawn from the CPU generator, as any start of workers
does.

When a data phase changes a mixture's weights, the training loop resets
its stream (`BatchStream.reset()`), and the next step starts the pass
again at the same position. The reset calls the loader's `restart()`,
which records that restart, so a checkpoint saved before that step
resumes as the step goes on. Without persistent workers the step's new
iterator draws a new base seed, after one for the empty rest of an epoch
whose last batch was already read; with them, the workers keep their
seeds.

What a resume does not reproduce:

- A worker's position in its own random streams. A resumed worker
  starts from its seed, while a persistent worker of the uninterrupted
  run has already drawn for the samples it loaded, and the resumed
  iterator hands batches to its workers in turn from its first batch
  on. A dataset that draws random numbers in its workers, such as a
  random augmentation, draws differently after a resume.
- A run that changes `num_workers`: the count decides when a pass draws
  a new base seed and how many workers take one, so neither the CPU
  generator nor the workers' seeds follow the uninterrupted run. Keep
  the count stable through a run.
- A checkpoint saved before `base_seed_rng_state` was recorded. Its
  resume draws a new base seed from the CPU generator, and the load
  warns where the uninterrupted run would have drawn none.

## Shutting the workers down

Both loaders start their workers with a `worker_init_fn` that ignores
`SIGTERM` and `SIGUSR1`. SLURM preemption signals the whole process
group, and a worker that died on the signal would fail the step in
progress before the emergency checkpoint is written. The same shield
keeps `multiprocessing` from stopping the workers at exit: its exit hook
sends leftover workers `SIGTERM` and then waits for them.

`close()` shuts the workers down through the loader's own sentinel path
instead, and kills a worker still alive after it. The loader keeps its
position: `state_dict()` does not change, and the next `iter()` starts new
workers where it stopped. The training loop calls `close()` on every exit
path. A process also calls it at exit, before `multiprocessing` stops its
leftover workers, for every loader whose workers are still alive, so a
script, or a `multiprocessing` child process, that ends or raises with an
iterator alive still exits. `shutdown_workers(loader)` from the same module
stops a plain `DataLoader`'s persistent workers the same way, but nothing
closes a plain `DataLoader` at exit: when its workers use
`ignore_shutdown_signals_in_worker`, the caller has to call
`shutdown_workers` itself.

## Eval dataloader

The eval path uses a plain `torch.utils.data.DataLoader` (not
`StatefulDataLoader`), because eval is stateless — the full eval set
is replayed from the top at every evaluation interval:

```python
eval_dataloader = TorchDataLoader(
    eval_dataset,
    batch_size=tc.batch_size,
    sampler=eval_sampler,          # DistributedSampler with shuffle=False
)
```

## See also

- [Sampler](sampler.md) — `set_epoch`, `set_skip`, and how the
  sampler actually carries out the resume-aware iteration.
- [Checkpointing § Train state](../checkpointing/train-state.md#dataloader-state):
  the position the training loop saves with every checkpoint, through
  `dataloader=` at each save site, for both loaders.
- [Checkpointing § Auto-resume](../checkpointing/auto-resume.md) —
  the symlink-based restart that triggers this load path.
