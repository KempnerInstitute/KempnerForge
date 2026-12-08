# DCP model + optimizer

KempnerForge uses
[`torch.distributed.checkpoint`](https://pytorch.org/docs/stable/distributed.checkpoint.html)
(DCP) to save and load model and optimizer state. DCP is designed
for sharded state: each rank writes only its local slice, and the
reader reshards into whatever parallelism the loader has, except a
change of `pp` (see [Resharding § PP](resharding.md#pp-the-one-special-case)).
No "rank 0 gathers everything" step.

Entry point:
[`CheckpointManager.save()`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/checkpoint/manager.py)
in `kempnerforge/checkpoint/manager.py`.

## What goes into the DCP shard

```python
optim_state = get_optimizer_state_dict(self.model, self.checkpointed_optimizers)
dcp_state = {
    "model":                   get_model_state_dict(self.model),
    "optimizer":               optim_state,
    "optimizer_never_stepped": _never_stepped_record(optim_state),
}
layout = expert_layout(self.model)
if layout is not None:
    dcp_state = layout.to_global(dcp_state)
save = self._async_ckpt.save
if layout is not None:
    save = partial(save, planner=DefaultSavePlanner(dedup_save_to_lowest_rank=True))
save(dcp_state, checkpoint_id=str(dcp_dir), process_group=self._process_group)
```

`expert_layout` is `None` unless a layer splits its experts with expert
parallelism. Then `to_global` places each rank's experts, and their
optimizer state, among all of the layer's experts, so the checkpoint
holds every expert; `load` does the same before DCP and undoes it
after. Such a save also writes each chunk that several ranks hold from
its lowest rank, so the EP ranks' copies of the other weights are not
mixed. See
[Expert parallelism § Checkpoints](../distributed/expert-parallelism.md#checkpoints).

Every rank creates the step's directory and builds this state before
any rank calls `save`, and the ranks first agree that every one of them
did, so a rank that fails here fails the save on every rank before
DCP's collectives (see
[Auto-resume § Symlink updates](auto-resume.md#symlink-updates)).

`checkpointed_optimizers` is the optimizer plus any inner optimizers it
hands parameters to — see [Inner optimizers](#inner-optimizers).

`get_model_state_dict` / `get_optimizer_state_dict` are the DCP-aware
helpers from `torch.distributed.checkpoint.state_dict` — **not** raw
`model.state_dict()` / `optimizer.state_dict()`. They key the
optimizer state by parameter fully-qualified name (not positional
index) and keep the FSDP/DTensor sharding intact, which is what makes
load (and resharding) line up by name. See [Loading](#loading) for why
the raw calls break resume.

Three top-level keys. DCP introspects the state dicts, finds
`DTensor` / `ShardedTensor` parameters, and writes each shard to disk
with enough metadata to reassemble. The third is empty whenever every
parameter has optimizer state, and an empty entry writes no key at all,
so an ordinary run's checkpoints keep the two-key shape any reader
already expects. A save before the first optimizer step writes the model
alone (see below).

What's in each:

- **model state** — every parameter and buffer: weights,
  RMSNorm scales, learned RoPE frequencies (if present), and any
  registered buffer. Under FSDP2 these are `DTensor`s; under TP
  they're `DTensor`s on a 2D mesh. DCP handles both. A
  `schedule_free_adamw` run saves its averaged weights `x` here rather
  than the training point `y` its parameters hold between steps: the
  save swaps `x` in with the optimizer's `eval_params()` and back with
  `train_params()` once DCP has staged the state.
- **optimizer state** — AdamW's `exp_avg`, `exp_avg_sq`,
  `step` counters; Lion's `exp_avg`; Muon's `momentum_buffer`s plus
  its inner AdamW's moments; Schedule-Free AdamW's `z`, `v`, `x`,
  `weight_sum` and each parameter's `step`. All per-parameter state
  tensors except the scalar `step` counts (and Schedule-Free's float
  `weight_sum`) live on the same device and parallelism shape as the
  parameter, so DCP saves them symmetrically.
- **never-stepped record** — one entry per parameter the optimizer
  holds without any state, i.e. one that had not yet received a
  gradient. An optimizer creates per-parameter state lazily, so there
  is nothing to save for those, and once the checkpoint is written
  that is indistinguishable from state that went missing. The record
  keeps the distinction for the load — see [Loading](#loading).

Before the first optimizer step (the step-0 checkpoint of a
`dyn_ckpt_window` from step 0) none of the `checkpointed_optimizers`
holds state, so the save writes neither the optimizer nor the record.
There is nothing to save then, and reading the optimizer would create
state: `get_optimizer_state_dict` first gives an optimizer that holds
none a dummy `lr=0` step, which leaves AdamW and `ScheduleFreeAdamW`
one step ahead in their bias correction. A load that
finds no optimizer in a checkpoint — this one, or one holding model
weights alone — loads it like a pretrained model: the weights and train
state, with every checkpointed optimizer reset to its freshly built
state. It reads that from the DCP metadata before building any optimizer
template, so no optimizer takes the dummy step. Past step 0 it warns,
because the run's optimizer moments are then missing and the resume
does not continue it exactly.

Not in the DCP shard: scheduler, dataloader, RNG, and training
metadata. Those go in `train_state.pt` alongside —
[see Train state](train-state.md).

### Inner optimizers

`get_optimizer_state_dict` keeps only an optimizer's own `state` and
`param_groups`; any other key its `state_dict()` returns is dropped.
Muon hands every parameter it does not orthogonalize (the embedding and
output head, conv kernels, packed expert weights when
`optimizer.muon_packed_experts` is off, MoE router gates unless
`optimizer.muon_router` is set, norms and biases) to an inner
`torch.optim.AdamW` that its own `param_groups` do not list, so
passing Muon alone would leave that AdamW's moments out of the
checkpoint and restart them from zero on every resume.

`Muon.inner_optimizers` names the inner AdamW, and the manager's
`checkpointed_optimizers` — `[optimizer, *optimizer.inner_optimizers]` —
go to both the getter and the setter. Their state shares the `"optimizer"` entry, keyed by parameter
name like the rest, with the inner AdamW's param groups after Muon's —
so a reader that passes Muon alone still finds Muon's state where it
expects it.

A Muon checkpoint saved before the inner AdamW was checkpointed holds
only Muon's own param groups. The load detects that from the DCP
metadata, restores Muon alone, leaves the inner AdamW fresh — as every
resume from such a checkpoint did before — and logs a warning that the
resume is not bit-exact. The next checkpoint it writes is complete.

## On-disk layout

```
checkpoints/
├── step_1000/
│   ├── .metadata                         ← DCP global manifest
│   ├── __0_0.distcp                      ← rank-0 model shard
│   ├── __1_0.distcp                      ← rank-1 model shard
│   ├── ...                               ← one `.distcp` per rank
│   ├── train_state.pt                    ← non-distributed state
│   └── metadata.json                     ← human-readable step info
├── step_2000/                            ← same layout
└── latest -> step_2000                   ← symlink
```

`.distcp` files are the actual tensor storage (one per rank, written
in parallel). `.metadata` is the global index that lets the reader
figure out which `.distcp` file contains what.

### With pipeline parallelism

PP makes each stage hold a different set of parameters — DCP needs
disjoint shards per stage, so `save()` writes to a per-stage
subdirectory:

```python
# manager.py
dcp_dir = ckpt_dir / f"pp{self._pp_rank}" if self._pp_rank is not None else ckpt_dir
```

```
checkpoints/step_1000/
├── pp0/                           ← stage 0 shards (embedding + first layers)
│   ├── .metadata
│   └── __*_0.distcp
├── pp1/                           ← stage 1 shards
│   ├── .metadata
│   └── __*_0.distcp
├── pp2/                           ← ...
├── pp3/                           ← last stage (final norm + output head)
├── metadata.json                  ← records "pp": 4
└── train_state.pt                 ← one per checkpoint, written by global rank 0
```

`metadata.json` records the degree as `pp`, and a load compares it
with the run's before it reads any shard: a stage checkpoint loads
only at the `pp` it was saved with, and a PP run loads each stage's
own layers from a checkpoint saved without PP, with their optimizer
state: each of the stage's param groups takes the settings of the
saved group that lists its parameters, since the saved groups are the
whole model's. The
module `kempnerforge/checkpoint/layout.py` reads a checkpoint's
layout; see
[Resharding § PP](resharding.md#pp-the-one-special-case) for what each
mismatch does and how to move weights to another `pp`.

Each stage also gets a process group of its own ranks: every rank at
the same `pp` coordinate, whatever the other mesh dimensions are (all
of the stage's DP and TP ranks, or the rank alone under pure PP).
`build_checkpoint_manager` in `training/entry.py` builds it:

```python
ckpt_pg = build_stage_group(device_mesh)
ckpt_mgr = CheckpointManager(config.checkpoint, model, optimizer,
                             process_group=ckpt_pg, pp_rank=pipeline.rank)
```

`build_stage_group` (in `distributed/pipeline_parallel.py`) creates
every stage's group on every rank, in stage order, and returns the one
that holds this rank, since `torch.distributed.new_group` is collective
over the default group.

Without a per-stage group, DCP coordinates the save over every rank:
it writes a single `.metadata`, into `pp0/`, that indexes the shards
written into the other stages' directories, so the save succeeds and
the other stages cannot load their checkpoint.

## Save modes

[`AsyncCheckpointer`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/checkpoint/async_save.py)
wraps DCP's `save` / `async_save` behind a mode flag:

| Config | Behavior | Use |
|--------|----------|-----|
| `async_mode = "disabled"` (the default) | `dcp.save()`, blocking | Simple, debugging, small models |
| `async_mode = "async"` | `dcp.async_save()`: snapshots to CPU, writes in the background | Runs where the save stall matters |
| `async_mode = "async_with_pinned_mem"` | Like `"async"`, with the snapshot copied into pinned CPU memory by a reused `DefaultStager`; saves as `"async"` without a CUDA device | Large states, where the copy to CPU dominates the save stall |

Every `save()` call first does `self.wait()` — the previous async
save must fully complete before starting a new one. This avoids
holding two CPU snapshots at once and avoids racing on the same
directory. `wait()` lets go of a save only once it returns or raises
the write's own error, so a save whose write failed raises its error
once, from the first `wait()` or `save()` that finds it, and the next
`save()` writes again. A wait interrupted, as by `KeyboardInterrupt`,
keeps the save pending, also when the write has already ended: a write
that is still running is not dropped and still reads as flushing (see
below), and the next `wait()` raises the error of a write that failed,
so `latest` never names its step.

With `"async_with_pinned_mem"`, the first save allocates and pins a CPU
copy of the rank's state. Later saves refill the copy of every tensor whose
storage is unchanged, as for parameters and optimizer state updated in
place, and pin a new copy only for new storage, so about the size of each
rank's model and optimizer state stays pinned until the checkpointer is
closed or collected. On torch 2.12 the stager cannot be reused, so each
save pins a new copy. The copy itself is synchronous: `save()` returns once
the snapshot is in CPU memory, and planning, serialization and the write
run in the background. Timed around `CheckpointManager.save()` with torch
2.14.1, FSDP2 over 4 H200s and 4 GB of model and optimizer state per rank,
the slowest rank stalled for 0.67 s on the first pinned save and 0.13 to
0.18 s on later ones, against about 0.6 s for `"async"`.

`dcp.async_save()` returns a future, and `wait()` calls its `.result()`,
which blocks until the background writer has flushed to disk, then moves
`latest` to the save. The training loop does not leave that to the next
save: at the end of every step its shutdown vote also all-reduces each
rank's `CheckpointManager.flushing`, which reads the future's `done()`
without blocking, and at the first step at which no rank is still
writing, every rank calls `ckpt_mgr.wait()`, which no longer blocks on
the write (see
[Auto-resume § Symlink updates](auto-resume.md#symlink-updates)). The
loop calls `ckpt_mgr.wait()` once more before shutdown
(`training/loop.py::run_training_loop`) to flush a save still pending.

### A bounded wait

The waits that can block on a write are the next `save()`'s, a freeze
stage's `flush_pending_save()`, the loop's final `wait()` and a
shutdown's. Each lasts as long as the write takes, so a write that hangs,
as on a stalled filesystem, stops the run with no error.
`checkpoint.wait_timeout_sec` bounds each of them. On a rank whose write
is still running when it runs out, the wait raises
`CheckpointWriteTimeout`, a `TimeoutError` whose message names the
checkpoint being written (its `step_N` directory, or `step_N/ppK` under
pipeline parallelism) and the timeout. The agreement that already
follows each wait (see
[Auto-resume § Symlink updates](auto-resume.md#symlink-updates)) then
raises a `RuntimeError` naming those ranks on every other rank, so the
ranks fail together. That agreement runs on the manager's gloo group,
whose collectives time out after `distributed.nccl_timeout_sec`, so a
rank that never reaches it cannot hold the others longer, and the
timeout adds no collective. Keep `checkpoint.wait_timeout_sec` below
`distributed.nccl_timeout_sec`. A rank whose own wait has ended, such as
one on a pipeline stage whose write did not hang, waits in that
agreement for the ranks still waiting, so a longer timeout lets the
agreement time out first, and the ranks fail with gloo timeout errors
instead of `CheckpointWriteTimeout`.

The write's thread cannot be stopped. It keeps running, and its save
stays pending: the next wait or save waits for the same write again
instead of starting a second one beside it. `save()`, and every wait
under pipeline parallelism, agree on the timeout before rank 0 commits,
so `latest` never moves to that step, even if the write ends later.
Without pipeline parallelism, `wait()` and `flush_pending_save()` let
rank 0 commit before their agreement, as for any flush, so rank 0 still
moves `latest` there when its own wait ended well. DCP's write is then
one collective that ends on rank 0 only once every rank's write has
ended, so `latest` never names a step whose write did not finish.

A process that gets the error should exit. Python waits for the write's
thread when the process exits, so a write that never ends still holds
the process until a shutdown's forced-exit timer (see
[SLURM preemption § Forced-exit timer](../resilience/slurm-preemption.md#forced-exit-timer))
or the launcher ends it. Set the timeout above the longest write you
expect, since a write that is only slow fails the run the same way once
it passes. Left unset, every wait lasts as long as the write.

## Process groups

The `process_group=` kwarg on `dcp.save` and `dcp.load` scopes the
all-gather / all-reduce calls that DCP uses internally. Rules:

- Non-PP: use the default global group (`process_group=None`). Every
  rank holds a slice of the same state.
- PP: use a per-stage group. Stage `i`'s ranks (all DP × TP ranks at
  PP position `i`) coordinate alone — they produce one DCP shard set
  under `pp{i}/`.

`CheckpointManager` stores the group at construction time and passes
it through on every save/load.

## Loading

Load is the mirror image of save:

```python
dcp_state = {
    "model":     get_model_state_dict(self.model),
    "optimizer": get_optimizer_state_dict(self.model, self.checkpointed_optimizers),
}
local_names = list(dcp_state["model"])
dcp_state, layout = self._present_experts(dcp_state, dcp_dir, saved_keys)
saved_left_out = set(layout.global_names(left_out)) if layout is not None else left_out
planner = _NeverSteppedStatePlanner(saved_left_out)
every_rank = layout.group_names(local_names) if layout is not None else ()
self._check_model_fits(dcp_state, every_rank, dcp_dir, restaged, saved_keys, planner)
read_error = _attempt(
    dcp.load,
    dcp_state,
    checkpoint_id=str(dcp_dir),
    process_group=self._process_group,
    planner=planner,
)
self.agree(read_error, "Checkpoint load")
if layout is not None:
    dcp_state = layout.to_local(dcp_state)
set_model_state_dict(self.model, dcp_state["model"])
set_optimizer_state_dict(
    self.model, self.checkpointed_optimizers, optim_state_dict=dcp_state["optimizer"]
)
```

Under expert parallelism `_present_experts` places each rank's experts
among all of them before `dcp.load`, as on save, and `layout.to_local`
gives the setters this rank's names and tensors back. For any model with
MoE layers it first refuses a checkpoint that holds fewer experts than
the model. See
[Expert parallelism § Checkpoints](../distributed/expert-parallelism.md#checkpoints).

Before `dcp.load` reads anything, `_check_model_fits` compares the model
entry with the checkpoint's DCP index, which lists each tensor's global
size. Every rank sends rank 0 the index it reads and the shape of each
model tensor it loads, keyed as DCP's load planner will read the state
from that index, with the names of every expert-parallel rank's experts;
rank 0 reads each index once and broadcasts one verdict, so every rank
refuses alike a checkpoint that holds a model tensor none of them loads,
or one of another size, or that lacks one a rank loads, before any rank's
`dcp.load` could fail on it alone. The planner reads the whole state in
one key layout: the one torch flattens nested entries to since 2.4, or,
when the index holds a key that only the layout of torch 2.3 and earlier
gives the state, that layout, which keeps a nested entry holding no
tensor whole. A saved tensor that only the other layout keys is never
read, so it counts as one no rank loads. See
[Resharding § What to check if resharding fails](resharding.md#what-to-check-if-resharding-fails).

Under pipeline parallelism each stage reads its `pp{i}/` shards through
its own group, so DCP reports a read that fails, as on a shard cut short,
to that stage's ranks alone. Every rank therefore agrees on the read's
outcome on the manager's gloo group before any state is set: the ranks
DCP reported the failure to raise its error, and every other rank a
`RuntimeError` naming them, instead of waiting for them in a later
collective.

A Muon checkpoint saved before the inner AdamW was checkpointed is the
one exception: the load passes Muon alone — see
[Inner optimizers](#inner-optimizers).

The getter call gives DCP the **shape** to fill — it doesn't contain
the saved data, just the tensor metadata (and, crucially, the
*allocated* optimizer moment tensors) DCP needs to know what to load
where. `dcp.load` mutates those tensors in place with the loaded
values; the setters then write them back into the live model and
optimizer. An optimizer with a `train_params()` method, as
`ScheduleFreeAdamW` has, is then put back at its training point: the
model entry held the averaged weights `x`, and `train_params()` rebuilds
`y = (1 - beta1) * z + beta1 * x` from the loaded `z` and `x`: exactly
the point the run was at when the parameter dtype is unchanged, and
recomputed from the cast `z` and `x` in the new dtype when it changed.
Excluding `model` does not keep the live weights of such an optimizer:
restoring `z` and `x` restores `y`.

> **Why the DCP-aware helpers, not `optimizer.state_dict()`?** On
> resume the optimizer is freshly built, so `optimizer.state_dict()`
> has *no* `exp_avg` / `exp_avg_sq` tensors yet — AdamW creates the
> per-parameter state lazily on the first `.step()`. Passing that
> empty dict as the load template gives `dcp.load` nothing to fill, so
> the saved moments are silently dropped and Adam momentum resets to
> zero at every resume (a non-bit-exact resume). `get_optimizer_state_dict`
> allocates the moment tensors up front in the right sharded layout, so
> `dcp.load` repopulates them. The model side would work with either
> call — its parameters are always allocated — but we use the matching
> getter/setter for symmetry.

The template allocates state for every trainable parameter, while the
checkpoint has none for the parameters recorded as never stepped. A
load planner drops exactly those from the template and gives them
empty state afterwards, so a run in which part of the model has not
yet been reached resumes. Every other state the template asks for
stays required: a parameter with missing or partial state, or one the
saved optimizer did not hold, fails the load.

A checkpoint written before the record existed carries no such evidence,
and an absent state cannot be told apart from one that went missing, so
a never-stepped parameter in one of those still fails the load. Start
from it in a new `checkpoint.dir`, with `[checkpoint].load_path`
pointing at it and `exclude_from_loading = ["optimizer"]`, which
restores the weights and begins with a fresh optimizer
(`["optimizer", "train_state"]` also starts the step, schedule and data
order fresh). In the old
`checkpoint.dir` the resume would take precedence over `load_path`.

A parameter whose optimizer changed since the save holds another
optimizer's state. An embedding or output head that Muon
orthogonalized before it routed parameters by module has a saved
`momentum_buffer` where its AdamW now keeps `exp_avg`, `exp_avg_sq` and
`step`. The same holds for any other parameter that change moved, such
as a vision tower's position table or an MQA key projection, for a
router gate when `optimizer.muon_router` changes, for the packed expert
weights when `optimizer.muon_packed_experts` changes, and for every
parameter when `optimizer.name` changes. The load compares the template's state
entries with the checkpoint's metadata before reading anything and fails
naming those parameters, instead of leaving `dcp.load` to stop at the
first missing key. A packed-MoE Muon checkpoint saved before
`optimizer.muon_packed_experts` existed holds AdamW state for the packed
expert weights, so it resumes as it was saved with that option off.
Continuing from the weights takes the same warm start,
from a `checkpoint.dir` that holds no checkpoint yet. A parameter saved
with only part of the state its optimizer keeps now fails the same way,
before anything is read: a `schedule_free_adamw` checkpoint written
before each parameter kept its own `step` has `z`, `v`, `x` and
`weight_sum` but no `step`, so its run's step counts are gone and it
cannot be continued exactly. The comparison
covers only the optimizers the load restores, so a Muon checkpoint saved
before the inner AdamW was checkpointed is not checked: a parameter that
moved to the inner AdamW starts fresh, and one that moved to Muon still
fails inside `dcp.load`.

Each rank runs these checks on its own part of the checkpoint, so under
pipeline parallelism one stage can fail them while the others pass. A
load that restores optimizer state therefore ends its checks with one
all-reduce on the manager's gloo group, which every rank enters: a rank
whose check failed raises its error, and every other rank raises a
`RuntimeError` naming the ranks that failed, before any rank loads
anything.

The template also holds every param-group key the optimizer has now,
and DCP requires each one. An optimizer whose param groups gained a key
after its checkpoints were first written lists it in
`LEGACY_GROUP_DEFAULTS`, with the value those checkpoints were trained
with: Muon lists `orthogonalize` as `"local"`, `nesterov` as `False` and
`adjust_lr` as `"original"`, the update it made before those options
existed. Where a checkpoint lacks a listed key, the load drops it
from the template, the optimizer fills in the listed value as it loads
the groups, and the manager logs it. A checkpoint that lacks any other
key still fails the load.

Loading with a different GPU count triggers DCP's automatic
resharding — see [Resharding](resharding.md).

To skip loading the optimizer (e.g. for fine-tuning), pass
`exclude_keys=["optimizer"]`:

```python
ckpt_mgr.load(path=..., exclude_keys=["optimizer"])   # scripts/eval.py does this
```

## See also

- [Resharding](resharding.md) — the save-at-N, load-at-M mechanics
  that make DCP worth the extra files.
- [Train state](train-state.md) — what else is in each checkpoint
  directory.
- [Auto-resume](auto-resume.md) — how KempnerForge finds the right
  `step_N` on restart.
- [HF conversion](hf-conversion.md) — exporting DCP shards to
  HuggingFace safetensors.
- [Configuration § CheckpointConfig](../configuration/config-sections.md) —
  `async_mode`, `interval`, `keep_last_n`, `dir`.
