# Train state

DCP covers model and optimizer; everything else — scheduler, RNG,
training metadata, user extras — goes in a separate
`train_state.pt` file written by rank 0.

Entry points, both in
[`kempnerforge/checkpoint/state.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/checkpoint/state.py):

- `build_train_state(step, tokens_seen, scheduler, dataloader, extra)`
  — builds the save dict.
- `restore_train_state(state, scheduler, dataloader)` — reloads into
  the scheduler / dataloader, returns `(step, tokens_seen, extra)`.

## What's inside `train_state.pt`

```python
{
    "step":        int,                   # current training step
    "tokens_seen": int,                   # cumulative token count across DP ranks
    "rng": {                              # rank 0's RNG capture (see below)
        "python":     random.getstate(),
        "numpy":      np.random.get_state(),
        "torch_cpu":  torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(),   # if CUDA available
    },
    "scheduler":   scheduler.state_dict(),            # present if scheduler passed
    "scheduler_group_modules": [None, "adapter", ...],  # if a param group names a module
    "dataloader":  dataloader.state_dict(),           # rank 0's; present if dataloader passed
    "per_rank": {                         # schema v1: every rank's own state
        "version": 1,
        "world_size": W,
        "data_parallel": {0: (dp_rank, dp_size), ...},  # or None if unrecorded
        "ranks": {
            0: {"rng": {...}, "dataloader": {...}},   # global rank -> payload
            # ... one entry per global rank 0..W-1
        },
    },
    # ... plus whatever was in the `extra` dict
}
```

## Who writes it

```python
# manager.py, inside save() (abridged)
per_rank, gather_error = self._gather_rank_states(dataloader, error)  # every rank
if error is None:
    error = gather_error

if self._rank == 0 and error is None:
    train_state = build_train_state(
        step=step, tokens_seen=tokens_seen,
        scheduler=scheduler, dataloader=dataloader, extra=extra,
        per_rank=per_rank,
    )
    _replace_file(ckpt_dir / "train_state.pt", partial(torch.save, train_state))
```

Only global rank 0 writes; the file is not sharded. Before the
write, every rank's own dataloader/RNG payload is gathered
collectively (on the manager's dedicated gloo group) into the
versioned `per_rank` envelope, so the single file still carries every
rank's state. Each rank captures and pickles its payload before the
gather. A rank whose capture fails (its loader's `state_dict()`
raises, or the payload cannot be pickled) still enters the gather,
without a payload, so the save fails on every rank instead of leaving
the others waiting: that rank raises its own error, every other rank
raises a `RuntimeError` naming it, rank 0 writes no `train_state.pt`,
and `latest` stays on the previous checkpoint.

Rank 0 writes the file as it writes `metadata.json`: into a temp file
beside it, `.train_state.pt.<hex>.tmp`, which it flushes, fsyncs and
renames over `train_state.pt`. The directory is fsynced before
`latest` moves to the checkpoint (see
[Auto-resume § Symlink updates](auto-resume.md#symlink-updates)). A save
killed while it writes the file, a save of a step already saved
included, leaves the file it found whole, so `latest` never names a
torn one. A temp file that a `SIGKILL` leaves behind is removed when
the next run claims the directory (see
[Auto-resume § One run per checkpoint directory](auto-resume.md#one-run-per-checkpoint-directory)).

On load, rank 0 reads the file and broadcasts it to every rank
via `dist.broadcast_object_list`; all ranks agree on `step` and
scheduler state. When rank 0 cannot read it, a torn file or one the
ownership check refuses, it broadcasts why in place of the state: it
raises its own error, and every other rank raises a `RuntimeError`
naming it at once, instead of waiting in the broadcast until the
process-group timeout. On an exact resume (the training entry's auto-resume
of the run's own checkpoint, or its start from the checkpoint
`checkpoint.resume_path` names, `load(..., exact_resume=True)`) each rank
then restores **its own** entry from `per_rank["ranks"]`, keyed by
global rank. Any other load (a `load_path` warm start,
`scripts/eval.py`) restores the single-copy `rng`/`dataloader` keys
(rank 0's) on every rank with no topology check, exactly as before.
A weights-only warm start
(`exclude_from_loading = ["optimizer", "train_state"]`) never reads
the file, so no rank restores either copy or enters the broadcast or
the layout gather.

## Per-rank state (schema v1)

Dataloader cursors and RNG streams are rank-local: pipeline stages
seed `seed + pp_rank`, CUDA streams diverge during training, and a
stateful loader's state can be its own rank's, such as the pass and
the batch count this rank reached in its part of a streamed dataset.
The gather spans every rank of every pipeline stage, so each stage
resumes its own streams rather than stage 0's. The `per_rank`
envelope records each rank's payload:

- `version`: schema version, currently `1`. A newer version than
  the running code understands refuses to load.
- `world_size`: the topology that saved the checkpoint. Resuming
  under a **different world size raises** with an actionable error:
  every rank's own data and RNG state exists only on the saved
  topology, while model/optimizer resharding via DCP is unaffected.
- `data_parallel`: every global rank's `(dp_rank, dp_size)`, the data
  partition its loader read. The same world size can split into a
  different partition per rank (for example DP=4 vs DP=2 x TP=2), so
  resuming under a **different layout also raises**: a rank's saved
  loader and RNG state belong to the partition it read. `None` when the saving
  `CheckpointManager` was built without `dp_info` (the training entry
  always passes it); the layout check is then skipped and only the
  world size is checked.
- `ranks`: one payload per global rank, holding that rank's `rng`
  capture plus, when its loader is stateful, its `dataloader` state
  (on every rank or none).

The whole envelope is checked first on the topology that saved it,
before any rank selects its entry: a missing, extra or incomplete entry
(no full `rng` capture, an RNG stream such as `torch_cuda` or
`dataloader` state on only some ranks), a malformed field or layout, an
RNG capture that its rank's restore would refuse, or a newer schema
version refuses the resume on every rank, with
`checkpoint.ignore_rank_state_mismatch` or without, since no topology
could restore it. Every rank's `python`, `numpy` and `torch_cpu`
captures are set on throwaway generators of their kind, which refuse
what the live ones would, so the check changes no stream. A `torch_cuda`
capture must be a contiguous CPU tensor of bytes that is not empty, the
size of rank 0's, on every process. Where CUDA is available, each
process also sets every rank's `torch_cuda` capture on a throwaway
generator of its current CUDA device, which refuses what
`torch.cuda.set_rng_state` would, and the ranks share what their CUDA
generators found in the gather of their data-parallel coordinates, so a
capture any rank's generator refuses is refused on every rank, before
the topology is compared. A process without CUDA never restores a CUDA
stream, so it checks only that form and size: a capture of that form
that only a CUDA generator would refuse passes there. The error names the checkpoint, what is wrong and the
way to go on without that state: a warm start, with
`checkpoint.load_path` set to the checkpoint, `checkpoint.resume_path`
unset, since the config refuses it beside `load_path`, and a
`checkpoint.dir` that holds no checkpoint, which restores rank 0's
single copy (below) on every rank. Only a sound envelope is compared with this run's world
size and data-parallel layout. The check reads only what every rank
shares (the broadcast envelope, the world size, the gathered current
layout and CUDA verdicts), so all ranks restore, refuse or keep the data
position together, before any rank restores loader or RNG state. The ranks then
agree that each one's restore of its loader position and of its RNG
streams succeeded, so a restore that fails on one rank alone, such as a
CUDA capture that rank's torch refuses, raises on every rank instead of
leaving the others waiting in their next collective.

A changed world size or data-parallel layout raises
`RankStateMismatchError`, the one refusal that
`checkpoint.ignore_rank_state_mismatch = true` lets a resume go past.
Model, optimizer, scheduler and step still resume, no rank restores
saved RNG state, so the training entry seeds the random streams anew
from `train.seed` and the resumed step (`restore_checkpoint`), and a
warning names what was kept and what was dropped. Every rank keeps the data
position the saved rank 0 reached, `per_rank["ranks"][0]["dataloader"]`.
With a `DistributedSampler` that position counts the samples all
data-parallel ranks consumed, so it means the same on every rank. A
stream's count is one data-parallel rank's, so on the saved
data-parallel size each rank keeps the entry whose stream state records
its own `data_parallel_rank`. Every rank's loader checks the position
and the ranks agree before any rank applies it: every rank applies it
where it fits the new layout, and otherwise every rank refuses the
resume with a `DataPositionError`, unless
`checkpoint.allow_data_restart = true` lets every rank start at its
first sample with a warning (see
[Stateful dataloader § Resuming on another data-parallel size](../data/stateful-dataloader.md#resuming-on-another-data-parallel-size)).
Only `StatefulDataLoader` and `StreamingDataLoader` take it, since they
check the fit; another loader's state, and a loader without
`load_state_dict` that cannot take a position, such as a plain
`DataLoader` a `data_fn` returns, are refused the same way, or dropped
with `checkpoint.allow_data_restart`. On any resume the ranks first share
what their loaders can do with the position, before any rank takes or
drops it: loaders that differ in that across ranks are refused on every
rank, or start the data at its first sample on every rank after a warm
start or with `checkpoint.allow_data_restart`.

See
[Scaling a run to a different world size](resharding.md#scaling-a-run-to-a-different-world-size)
for the scale-up recipe and what it costs.

Compatibility:

- **Old checkpoint, new reader**: no `per_rank` key, so rank 0's
  single-copy `rng`/`dataloader` keys restore on every rank, exactly
  as before. Such a checkpoint cannot show whether the topology
  changed, so with `checkpoint.ignore_rank_state_mismatch = true` an
  auto-resume treats it as changed: rank 0's data position carries over
  where the loader can place it, and is refused where it cannot unless
  `checkpoint.allow_data_restart = true`, and the RNG streams are seeded
  anew from `train.seed` and the resumed step.
- **New checkpoint, old reader**: the single-copy keys (rank 0's)
  are still written beside the envelope, so pre-envelope readers
  keep loading. Their documented limitation is unchanged: they
  restore rank 0's copy on every rank and ignore `per_rank`.
- **Not a resume**: a `load_path` warm start or an evaluation load
  ignores `per_rank` and restores the single-copy keys (rank 0's) on
  every rank, exactly as before, on any world size or layout. A
  weights-only warm start skips the whole file, `per_rank` included:
  every rank keeps the RNG streams seeded at startup and starts its
  loader from the first sample, on any world size or layout.

## RNG capture

`get_rng_state()` snapshots **four** generators:

| Key | Generator | What it controls |
|-----|-----------|------------------|
| `python` | `random.getstate()` | Any use of the `random` module |
| `numpy` | `np.random.get_state()` | Data loader sampling seeds, augmentations |
| `torch_cpu` | `torch.random.get_rng_state()` | Dropout, random init on CPU, the data loader workers' base seed |
| `torch_cuda` | `torch.cuda.get_rng_state()` | Any CUDA-side randomness (dropout on GPU) |

On load, `set_rng_state()` restores them all, so the random draws after
a resume, such as dropout masks, continue the uninterrupted run's
streams.

That holds only while nothing else draws from these generators after
the restore. The MLflow backend keeps MLflow's usage telemetry off for
that reason, since it would draw from `random` on a background thread;
[MLflow § Usage telemetry](../metrics-and-profiling/mlflow.md#usage-telemetry)
lists what can still draw and how a hook keeps its own stream
reproducible.

### Data loader workers

Data loader worker processes have generators of their own. torch seeds
worker `k` with `base_seed + k`, and draws `base_seed` from the CPU
generator each time the loader starts an iterator: every pass with
`num_workers = 0`, and with persistent workers the first pass and the
first after `close()`. The loader's state records the CPU generator
state its iterator drew `base_seed` from, and a resumed loader draws
`base_seed` from that state instead of from the CPU generator. With the
same `num_workers`, a resume therefore leaves the CPU generator where
the uninterrupted run has it, and gives the workers the same seeds (see
[Stateful dataloader § Worker RNG](../data/stateful-dataloader.md#worker-rng)).
The state travels with the data position, so a load that applies the
position, a warm start or a carried position included, applies it too.

A resumed worker starts its generators from its seed, while a
persistent worker of the uninterrupted run has already drawn for the
samples it loaded before the save. A dataset that draws random numbers
in its workers, such as a random augmentation, therefore draws
differently after a resume. A checkpoint saved before the loader
recorded this state resumes with a new `base_seed` from the CPU
generator, and the load warns where the uninterrupted run would have
drawn none.

### Bitwise reproducibility on GPU

Restoring the generators makes the random draws repeat, not the
arithmetic. On GPU some kernels are nondeterministic, such as
reductions that accumulate with atomic adds, so two runs of the same
configuration can differ from the first step, and the difference can
grow over training. A resumed run differs from the uninterrupted one in
the same way, so compare their losses against the difference between
two runs of the same configuration, not bit for bit. Bitwise repeatable
GPU runs need deterministic algorithms
(`torch.use_deterministic_algorithms(True)`, with the
`CUBLAS_WORKSPACE_CONFIG` environment variable set for cuBLAS), which
cost speed; KempnerForge does not turn them on.

## Scheduler state

Passed through verbatim: whatever `scheduler.state_dict()` returns.
For `LambdaLR` (the base of every registered scheduler — cosine,
linear, wsd, rex, constant) the dict contains the step count and
base LR, which together determine the next LR value. Restoring it
gets you back the same LR schedule from that step. The schedule's
shape, its factor at each step, is not saved: the resumed run builds it
from its own `train.max_steps` and `[scheduler]` settings. A resume
that changes them runs every step on the new schedule from the restored
step count and base LR, its first step included (see
[Training loop § Optimizer step](../training/training-loop.md#optimizer-and-scheduler-step)).

The base LR is kept per param group, in the order of the optimizer's
groups. When a group names a module under `"module"`, as
`build_optimizer` names the groups of
[`optimizer.lr_multipliers`](../training/optimizers.md#per-module-learning-rates),
`scheduler_group_modules` records the module of every group, None for
one outside the listed modules. A load into groups laid out otherwise,
because other parameters are trainable or the weight-decay scope
changed, carries the saved schedule on in every group, as a load into
the same groups does: each group gets the saved entries of its
module's groups, and a group of a module the state holds no group of
gets those of the first saved group, its rates scaled from that
group's multiplier to its own, so it runs at the saved peak times its
multiplier. Without a recorded module on either side, the state loads
as saved, unless the number of groups changed: a `LambdaLR` state is
then laid out the same way, its groups all of no module. Either way
the saved base LRs win over the ones the optimizer was built with, so
a changed `optimizer.lr` takes no effect; a load whose groups name a
module logs the peak of each module's groups, and warns when they
differ from the ones the optimizer was built with. The load also sets
each param group's `initial_lr` to the base LR it restored, as building
the scheduler sets it, and Muon takes its AdamW fallback's schedule
factor from it, so a set `muon_adam_lr` runs at that rate times the
restored schedule's factor.

Pure `phase.lr_scale` overlays live in the training loop and are
recomputed from the current phase, so they don't need to be saved.

See [Training § Schedulers](../training/schedulers.md).

## Dataloader state

`StatefulDataLoader` and, on the streaming path, `StreamingDataLoader` expose
`state_dict()` / `load_state_dict()`, and the training loop passes
`dataloader=` at every save site, so `build_train_state` records the loader
position under the `dataloader` key:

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

A checkpoint taken mid-epoch on 64 data-parallel ranks carries e.g.
`{'epoch': 7, 'batch_size': 4, 'dataset_length': 1000000, 'global_position': 3584, 'batches_yielded': 14, 'sampler': {...}, 'base_seed_rng_state': b'...'}`.
`global_position` counts the samples of the epoch's order that all ranks
consumed, so on resume `StatefulDataLoader.__iter__` continues at the same
sample rather than restarting the epoch, on this or another data-parallel
size and batch size. A mixture saves its position the same way, in the
epoch's global order; a mixture checkpoint saved before mixtures used one
global order holds a per-rank `samples_consumed` instead, which a mixture
run refuses (see
[Stateful dataloader](../data/stateful-dataloader.md#resuming-on-another-data-parallel-size)).
The streaming loader saves how many batches training took and replays its
stream to that point. Both save `base_seed_rng_state`, the CPU generator
state their iterator drew the workers' base seed from (see
[Data loader workers](#data-loader-workers)). The eval loader is a plain `torch.utils.data.DataLoader`
with no `state_dict`; it is skipped, and it reads the full eval set at every
evaluation anyway.

## The `extra` dict

Anything that isn't step / tokens / RNG / scheduler / dataloader
can be threaded through `extra`:

```python
# training/loop.py::checkpoint_extra
extra = {"phase_idx": phases.next_idx} if phases.phases else {}
extra["plugins"] = list(config.plugins)
global_batch = global_batch_record(config.train)
if global_batch is not None:
    extra["global_batch"] = global_batch
if config.metrics.wandb_run_id:
    extra["wandb_run_id"] = config.metrics.wandb_run_id
if config.metrics.mlflow_run_id:
    extra["mlflow_run_id"] = config.metrics.mlflow_run_id
if consecutive_nans:
    extra["consecutive_nans"] = consecutive_nans
if nan_rollbacks:
    extra["nan_rollbacks"] = nan_rollbacks
...
return extra

# training/loop.py::run_training_loop (documents_seen: a VLM run's documents)
ckpt_extra = checkpoint_extra(
    config, step, phases, session.documents_seen,
    consecutive_nans=session.nan_detector.state.consecutive_nans,
    nan_rollbacks=session.nan_rollbacks,
)
ckpt_mgr.save(step=step, tokens_seen=tokens_seen, scheduler=scheduler,
              dataloader=data.dataloader, extra=ckpt_extra)
```

On load, `restore_train_state` strips out the "standard" keys
(`step`, `tokens_seen`, `rng`, `scheduler`, `scheduler_group_modules`,
`dataloader`, `per_rank`) and returns the rest as the third tuple element:

```python
step, tokens_seen, extra = ckpt_mgr.load(path=..., scheduler=scheduler)
if own_checkpoint is not None:  # an auto-resume of the run's own checkpoint
    if extra.get("wandb_run_id"):
        config.metrics.wandb_run_id = extra["wandb_run_id"]
    if extra.get("mlflow_run_id"):
        config.metrics.mlflow_run_id = extra["mlflow_run_id"]
```

KempnerForge uses this for:

- `phase_idx`: the index of the next data phase at save time, for
  inspection only. Nothing reads it: a resume re-derives the phases from
  the restored step in `build_phase_state`.
- `plugins`: the run's `plugins` list, which the save also records in
  `metadata.json`. A resume, or a warm start that reads the train state,
  compares it with that record before reading any state and refuses a
  checkpoint saved with another list, unless
  `checkpoint.ignore_plugins_mismatch` is set (see
  [Registry § The plugins config key](../configuration/registry.md#the-plugins-config-key)).
- `global_batch`: saved only by a run that sets `train.global_batch_size`,
  or that resumed a checkpoint recording it and so took the recorded value
  on, as `{"global_batch_size": 256, "dp_size": 4, "batch_size": 4,
  "grad_accum_steps": 16}`: the requested global batch in sequences, the
  accumulation the run derived from it, and the data-parallel size and
  `batch_size` it divided by. The save also records it in
  `metadata.json`. An auto-resume compares its own global batch with
  `global_batch_size` there before reading any state, and refuses another
  one, whatever its data-parallel size (see
  [Auto-resume](auto-resume.md#where-its-called)).
- `resumed_from`: saved by a run started from `checkpoint.resume_path`,
  in every checkpoint it writes, as `{"path": "/runs/a/step_150",
  "step": 150}`: the checkpoint the run started from, with links
  followed, and its step. The save adds it from
  `CheckpointManager.resumed_from`, whatever the caller's `extra` holds,
  and also records it in `metadata.json`. An exact resume of such a
  checkpoint carries it on into the checkpoints it saves, and while
  `resume_path` stays set, a later start refuses a checkpoint in
  `checkpoint.dir` whose `metadata.json` records another source or none
  (see
  [Auto-resume § Starting a new run from a named checkpoint](auto-resume.md#starting-a-new-run-from-a-named-checkpoint)).
  A warm start from it does not carry it on. Only the source the run
  started from is recorded: when that source was itself started from a
  `resume_path`, its own checkpoints record its source, so the chain can
  be followed from one `metadata.json` to the next.
- `wandb_run_id`: so an auto-resumed run appends to the same W&B run
  rather than starting a new one. A `checkpoint.load_path` warm start
  does not restore it, nor does the first start from
  `checkpoint.resume_path`, since each is a new run with runs of its own.
- `mlflow_run_id`: the same for MLflow; on resume, steps up to the last
  `train/loss` step the run already holds are not logged again (best
  effort: if reading the run's history fails, nothing is skipped). A
  warm start instead tags its new run with this id, as
  `kempnerforge.warm_start.source_run_id`, and a start from
  `checkpoint.resume_path` as `kempnerforge.resumed_from.source_run_id`. The checkpoint's
  `metadata.json` also records the live run as plain JSON, for tools
  that read it without loading this file.
- `consecutive_nans`: the NaN detector's count of NaN steps in a row,
  saved only when it is not zero, so only by an emergency checkpoint
  written partway through a run of NaN steps. `run_training` restores it
  whenever a load reads this file, so the resumed run stops at the step
  the uninterrupted run stops at; a checkpoint without it resumes the
  count at zero (see
  [NaN detection § State tracking](../resilience/nan-detection.md#state-tracking)).
  An automatic rollback sets the count to the one its checkpoint saved.
- `nan_rollbacks`: the automatic rollbacks the run has made, saved only
  when it is not zero. `run_training` restores it with the train state,
  so a resumed run makes no more than `train.nan_max_rollbacks` in all,
  unless it was stopped between a rollback and its next save, and a
  rollback cuts the learning rate by the factor once for each rollback
  made since the checkpoint it returns to (see
  [NaN detection § Automatic rollback](../resilience/nan-detection.md#automatic-rollback)).

Custom training workflows can use it for anything
`torch.save`-serializable.

## Save failures

`torch.save` uses `pickle` under the hood. If any object in the
train state isn't picklable (an `extra` value, or any rank's
dataloader state), the save raises on every rank: the DCP shard is
already on disk, but the non-distributed state file is missing and
`latest` does not move to it.

Practical implication: keep `extra=` values and a custom loader's
`state_dict()` to primitives, lists, dicts, and tensors. Don't stuff
a live logger, process group, or generator in there.

## When `train_state.pt` is missing

`save()` writes `train_state.pt` with the DCP shards (right after them in
a synchronous save, while an async save's shards are still flushing), and
moves `latest` only once both are written, so every checkpoint it
completes has one. A checkpoint whose shards hold
optimizer state but that has no `train_state.pt` was cut short between
the two writes, or lost the file afterwards. Resuming it would continue
its weights and optimizer moments from step 0, with the LR schedule
restarting its warmup and the data stream starting over. So:

- `CheckpointManager.load` raises `FileNotFoundError`, naming the
  directory, before it loads anything, whenever the load would restore
  that optimizer state: on auto-resume through a `latest` that no
  complete checkpoint replaces, and from `checkpoint.load_path`. Rank 0
  checks for the file and broadcasts its answer, so every rank raises
  together.
- [Auto-resume](auto-resume.md) skips such a directory, `latest`
  included, with a warning and takes the newest complete one (see
  [A complete save](index.md#a-complete-save)). Rank 0 writes
  `metadata.json` after `train_state.pt`, so one that has
  `train_state.pt` but no `metadata.json` is skipped the same way. When
  none is complete, training starts from step 0 (or from
  `checkpoint.load_path`, if set), which it reports at ERROR level,
  unless `latest` names such a directory whose shards are all there:
  that one is chosen after the ERROR, and the load refuses it as
  above when it has no `train_state.pt`. `scripts/eval.py` loads the
  weights alone, so its scan keeps such a directory
  (`require_train_state=False`).
- To start from its weights alone, warm-start a new run from it: a new
  `checkpoint.dir`, `checkpoint.load_path` pointing at it, and
  `checkpoint.exclude_from_loading = ["optimizer"]`.

A checkpoint whose shards hold no optimizer state needs no
`train_state.pt`: an `hf-to-dcp` import, for example. It loads at step
0 with a fresh optimizer. A load that excludes the optimizer is not
refused either (`scripts/eval.py` passes `exclude_keys=["optimizer"]`):
without `train_state.pt` it loads the weights alone at step 0. Either
way an INFO line says that the step counter, token count, LR schedule,
data position and RNG state start fresh.

## See also

- [DCP model + optimizer](dcp-model.md) — what DCP handles that
  train state does not.
- [Auto-resume](auto-resume.md) — how the training loop reads
  `train_state.pt` on startup.
- [Training § Schedulers](../training/schedulers.md) — what's in
  `scheduler.state_dict()`.
- [Data § Stateful dataloader](../data/stateful-dataloader.md): the
  loader state the training loop saves at every checkpoint and restores
  on resume.
- [Metrics § WandB resume](../metrics-and-profiling/index.md) — how
  `wandb_run_id` in `extra` enables resumed W&B runs.
- [MLflow backend](../metrics-and-profiling/mlflow.md): how
  `mlflow_run_id` resumes the same MLflow run.
