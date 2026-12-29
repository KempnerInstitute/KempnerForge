# Auto-resume

KempnerForge resumes a training run automatically on restart — no
flag to pass, no manual path to point at. Every SLURM requeue, every
preemption-and-restart, every "I killed the job and started it
again" just works, as long as a checkpoint directory exists.

## The resolution order

[`resolve_resume_path`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/resilience/elastic.py):

```python
# kempnerforge/resilience/elastic.py (abridged: logging calls elided)
def resolve_resume_path(
    checkpoint_dir: str, num_stages: int | None = None, *, require_train_state: bool = True
) -> Path | None:
    base = Path(checkpoint_dir)
    if not base.exists():
        return None

    # 1. latest symlink, if it is a complete save (the rule of is_complete_checkpoint)
    latest = base / "latest"
    committed = None
    if latest.exists():
        resolved = latest.resolve()
        reason = _incomplete_reason(resolved, num_stages, require_train_state)
        if reason is None:
            return resolved
        if _incomplete_reason(resolved, num_stages, require_train_state=False) is None:
            committed = resolved, reason  # every shard there, a train-state file lost

    # 2. newest step_N directory whose save completed
    step_dirs = sorted(
        (d for d in base.iterdir() if d.is_dir() and re.fullmatch(r"step_[0-9]+", d.name)),
        key=lambda d: int(d.name.removeprefix("step_")),
        reverse=True,
    )
    short_of_stages = None
    for path in step_dirs:
        if _incomplete_reason(path, num_stages, require_train_state) is None:
            return path
        if num_stages is not None and num_stages > 1:
            if _incomplete_reason(path, None, require_train_state) is None:
                short_of_stages = short_of_stages or path  # every stage present is complete

    # 3. nothing complete: keep the old choices (logged as errors)
    if committed is not None:
        return committed[0]
    return short_of_stages
```

A checkpoint counts when
[`is_complete_checkpoint`](index.md#a-complete-save) accepts it, with the
same `num_stages` and `require_train_state`; `_incomplete_reason` is the
private function behind it that also says why not. Two fallbacks:

1. **`latest` symlink**: the canonical pointer, updated atomically
   after every successful save (see [Symlink updates](#symlink-updates)
   below). Used in all healthy cases. Its target is checked like a
   `step_N` below, every stage's `.metadata`, `train_state.pt` and
   `metadata.json` included, so one that lost files after it was
   committed is skipped with a warning and the scan picks the
   checkpoint. When nothing is complete and the target holds all its
   shards but lost `train_state.pt` or `metadata.json`, it is chosen
   anyway, after an error log, instead of the run starting over from
   step 0: the load then refuses a target without `train_state.pt`,
   and the optimizer state of one without `metadata.json`, the only
   record of the weight-decay scope that state was saved under.
2. **Newest complete `step_N` directory**: a safety net. If the symlink
   is missing (disk corruption, manual `rm`, never created because
   no save has completed), the resolver scans the `step_N` directories
   from the highest number down and uses the first whose save completed.
   It skips, with a warning, a directory without DCP's `.metadata` (a
   save cut short while writing its shards) and one whose shards hold
   optimizer state, or that has a `train_state.pt`, but that lacks
   `train_state.pt` or `metadata.json` (a save cut short before rank 0
   wrote both, `metadata.json` last, or a copy that lost one). Resuming
   the second kind would continue its weights and optimizer moments from
   step 0, or, without `metadata.json`, stop the run on every requeue:
   the load restores no optimizer state without the weight-decay scope
   that file records. A directory whose shards hold no optimizer state
   and that has no `train_state.pt`, such as an `hf-to-dcp` import,
   needs neither file. A caller that loads
   the weights alone, such as `scripts/eval.py`, passes
   `require_train_state=False` and keeps the second kind.

   Under pipeline parallelism, DCP's `.metadata` means every stage's
   `pp{k}/.metadata`, for `pp0` through `pp{n-1}` where `n` is the
   degree the checkpoint's `metadata.json` records as `pp`, so a step
   that one stage never started saving is skipped instead of resumed
   with that stage loading an older step. A checkpoint of another
   layout counts as complete when its own shards are, so the newest
   one is resumed as found, never passed over for an older one, and
   the load applies the layout checks it applies to any checkpoint
   (see [Resharding § PP](resharding.md#pp-the-one-special-case)): a
   stage checkpoint of another `pp`, or one resumed without PP, is
   refused, naming both layouts, while each stage resumes its own
   layers and their optimizer state from a checkpoint saved without
   PP. Moving onto PP usually changes the world size or the
   data-parallel layout, and then that resume also needs
   `checkpoint.ignore_rank_state_mismatch` (see
   [Resharding § Scaling a run to a different world size](resharding.md#scaling-a-run-to-a-different-world-size));
   it does not when neither changes, as when a run without data
   parallelism moves from TP to PP on the same ranks.

   A checkpoint saved before the degree was recorded takes `n` from
   `distributed.pp`. When no step has every stage, the newest one that
   is otherwise complete (neither of the two kinds skipped above) is
   resumed as before, after an error log, instead of the run starting
   over. Such a checkpoint saved with another `distributed.pp` looks
   the same, and the load refuses it, naming the stage directories it
   holds.

If neither path finds anything, the function returns `None` and
training starts from `checkpoint.resume_path` or `checkpoint.load_path`
when one is set, else from step 0. When `step_N` directories exist but
none holds a complete save, it says so at ERROR level.

## Where it's called

`training/entry.py::restore_checkpoint` calls this **once**, right after creating the
`CheckpointManager`; with a process group, rank 0 calls it and broadcasts the
path, or the error it raised, to every rank. It then checks `checkpoint.resume_path`,
if set, the same way (see
[Starting a new run from a named checkpoint](#starting-a-new-run-from-a-named-checkpoint)):

```python
num_stages = config.distributed.pp if config.distributed.pp > 1 else None
if dist.is_initialized():
    own_checkpoint = _resume_path_on_rank_zero(config.checkpoint.dir, num_stages)
else:
    own_checkpoint = resolve_resume_path(config.checkpoint.dir, num_stages)
source = _resume_source(config, own_checkpoint, num_stages)  # checkpoint.resume_path, or None
resume = own_checkpoint
if resume is None and source is not None:
    resume = Path(source)
step, tokens_seen = 0, 0
if own_checkpoint and config.checkpoint.load_path:
    logger.warning(...)  # rank 0, unless load_path is own_checkpoint: load_path is not used
if resume or config.checkpoint.load_path:
    warm_start_exclude = (
        (config.checkpoint.exclude_from_loading or None) if resume is None else None
    )
    vlm_freeze_expected = partial(freeze_meta_at_step, config=config.vlm)  # VLM, not weights-only
    global_batch_expected = (
        {
            "global_batch_size": config.train.global_batch_size,
            "batch_size": config.train.batch_size,
            "grad_accum_steps": config.train.grad_accum_steps,
        }
        if resume is not None
        else None
    )
    with _trainable_for_the_run(model, config) as unfrozen_later:
        step, tokens_seen, ckpt_extra_loaded = ckpt_mgr.load(
            path=str(resume) if resume is not None else None,
            scheduler=scheduler,
            warm_start=resume is None,
            exclude_keys=warm_start_exclude,
            vlm_freeze_expected=vlm_freeze_expected,
            fresh_if_unheld=unfrozen_later,
            exact_resume=resume is not None,
            plugins_expected=list(config.plugins),
            global_batch_expected=global_batch_expected,
            resumed_from=source,
        )
    if own_checkpoint is not None:
        if ckpt_extra_loaded.get("wandb_run_id"):
            config.metrics.wandb_run_id = ckpt_extra_loaded["wandb_run_id"]
        if ckpt_extra_loaded.get("mlflow_run_id"):
            config.metrics.mlflow_run_id = ckpt_extra_loaded["mlflow_run_id"]
    elif source is not None and rank_zero:  # a new run from checkpoint.resume_path
        _tag_new_run(config, ckpt_extra_loaded, Path(source), "resume_path")
    elif rank_zero:  # a load_path warm start
        load_path = Path(os.path.realpath(str(config.checkpoint.load_path)))
        _tag_new_run(config, ckpt_extra_loaded, load_path, "load_path")
    if resume is not None:
        if ckpt_mgr.accepted_global_batch is not None and config.train.global_batch_size is None:
            config.train.global_batch_size = ckpt_mgr.accepted_global_batch
```

The load runs before the data pipeline exists, so it keeps the saved data
position rather than applying it. `run_training` hands the position to the
loader with `ckpt_mgr.apply_dataloader_state(data.dataloader)` right after
it builds the data, before the first batch, on every rank, with a loader
or without one: the ranks first share what their loaders can do with the
position, and refuse it together when those differ. A load handed the
loader itself, `ckpt_mgr.load(dataloader=...)`, applies the position
during the load instead. The ranks first agree whether any rank handed it
one: if only some did, every rank enters that exchange, the others as
ranks with no loader, so the ranks refuse the position together, or, after
a warm start, all begin the data at its first sample, and none waits for
another. A run assembled from these pieces must make the same call: while
a kept position waits for it
(`CheckpointManager.has_pending_dataloader_state`) and the run has a data
loader, `run_training_loop` raises a `RuntimeError` that names
`apply_dataloader_state` before its first step, since the loader would
start at its first sample and train again on batches the saved run read.

So three things can trigger a resume, the first that applies winning:

- **A checkpoint in `checkpoint.dir`** (`own_checkpoint` above):
  auto-resume; user passed nothing. It continues the run, its MLflow
  and W&B runs included.
- **`config.checkpoint.resume_path` set**: an exact resume of that
  checkpoint into a new run, used only while `checkpoint.dir` holds no
  checkpoint. It loads and checks the checkpoint as an auto-resume of
  it would, but logs to new MLflow and W&B runs, its MLflow run tagged
  with the checkpoint it started from (see
  [Starting a new run from a named checkpoint](#starting-a-new-run-from-a-named-checkpoint)).
- **`config.checkpoint.load_path` set**: a warm start from that
  path, used only while `checkpoint.dir` holds no checkpoint. Useful
  for loading pretrained weights, fine-tuning from a specific
  checkpoint, or debugging. It is a new run, so it logs to new MLflow
  and W&B runs, and its MLflow run is tagged with the checkpoint it
  started from ([MLflow § Run ID and resume](../metrics-and-profiling/mlflow.md#run-id-and-resume)).

With none of them, the run starts fresh at step 0. The config refuses
`resume_path` together with `load_path`.

A warm start restores the saved data position where it carries over to
the new run: a single pre-tokenized, eager Hugging Face or VLM dataset
continues at the same sample on any data-parallel size. Where it cannot,
as with a streamed dataset on another data-parallel size, a mixture
checkpoint saved before mixtures used one global order, a switch of
`data.hf_streaming`, a changed stream, or a checkpoint saved
before the loader recorded its batch size on another data-parallel size,
the warm start logs a warning that names the reason and every rank
starts the data at its first sample. A resume from `checkpoint.dir`
stops instead, on every rank. Every rank checks the position before any
rank applies it and the ranks agree, so one rank whose view of the data
differs, such as a stream's data file at another size, cannot leave the
others resuming without it. A
checkpoint with per-rank state refuses a resume onto another world size
or data-parallel layout with a `RankStateMismatchError`, before any data
position is applied; on the topology that saved it, a position that
does not fit, after a switch of `data.hf_streaming` or a changed
stream, raises `DataPositionError`. A checkpoint saved before per-rank
state was recorded applies rank 0's position on every rank and raises
`DataPositionError` where it cannot carry over. With
`checkpoint.ignore_rank_state_mismatch` set, a resume onto another world
size or layout, and any resume of a checkpoint saved before per-rank
state was recorded, even on the topology that saved it, carries the data
position over as a warm start does, except that a stream on the saved
data-parallel size resumes each data-parallel rank from the position it
saved, and restarts the RNG streams. Unlike a warm start, it does not
start the data at its first sample where the position cannot carry
over: every rank raises `DataPositionError`, naming the reason and
`checkpoint.allow_data_restart`, and only with that setting too does
every rank start the data at its first sample, with a warning. The flag
covers a changed topology alone. Per-rank state that is unreadable or
malformed, such as an RNG capture that a rank's restore would refuse,
incomplete or of a newer schema version is refused on every rank with
the flag or without, before any rank restores loader or RNG state,
naming the checkpoint and the warm start that goes on without that
state; and a position that does not fit on the topology that saved
per-rank state still raises `DataPositionError`. The ranks agree that
each one's restore succeeded, so a restore that fails on one rank stops
every rank together (see
[Scaling a run to a different world size](resharding.md#scaling-a-run-to-a-different-world-size)).

If `dir` holds a checkpoint and `load_path` is set, the checkpoint in
`dir` wins (auto-resume takes precedence
over the static config). This is deliberate: SLURM requeues should
always pick up where they left off, not re-load the initial
`load_path` every time. Rank 0 logs a warning that names both paths,
so a `load_path` meant as a rollback does not go unnoticed (unless
`load_path` names the very checkpoint being resumed and excludes
nothing, since the resume then does what it asks): see
[Loading a specific step](#loading-a-specific-step).
`exclude_from_loading` follows the same rule: it applies only to the
`load_path` warm start, so when a resume wins it is dropped with
`load_path` and a weights-only warm start becomes a full resume, which
the same warning states. Use an empty `dir` to guarantee the warm start.
Per-rank dataloader/RNG state follows it too: only the auto-resume, and
a start from `resume_path`, are exact resumes, where each rank restores
its own state and a changed
world size or data-parallel layout is refused; a `load_path` warm
start restores rank 0's single copy on every rank on any topology, and
a weights-only one (below) restores neither
(see [Train state](train-state.md#per-rank-state-schema-v1)). To
auto-resume onto a different topology anyway, set
`checkpoint.ignore_rank_state_mismatch`: the data position then carries
over where the loader can place it on the new layout, the resume stops
where it cannot unless `checkpoint.allow_data_restart` restarts the
data, and the RNG streams are seeded anew from `train.seed` and the
resumed step. See
[Scaling a run to a different world size](resharding.md#scaling-a-run-to-a-different-world-size).

A run that sets `train.global_batch_size` records it in each checkpoint's
`metadata.json` and `train_state.pt`, as `global_batch`, with the
`grad_accum_steps` it derived (see
[Train state § The `extra` dict](train-state.md#the-extra-dict)). An
auto-resume of such a checkpoint, or a start from it with `resume_path`,
compares its own global batch in
sequences with the record before reading any state: the configured
`global_batch_size` when it is set, otherwise `batch_size ×
grad_accum_steps ×` its data-parallel size. Equal, it resumes, and a run
that sets `global_batch_size` does so on any data-parallel size that
divides it into whole micro-steps, with `grad_accum_steps` derived for
that size (and `checkpoint.ignore_rank_state_mismatch`, as any resume on
another topology needs); different, every rank refuses, naming both
global batches and the settings that give each. A run that leaves
`global_batch_size` unset takes the recorded value on when its resume is
accepted, so its own checkpoints record it too and a later resume of them
is compared as well. A `load_path` warm start is a new run and is not
compared, so to train on with another global batch, start one from the
checkpoint with `load_path`, `resume_path` unset, and a new, empty `dir`.
A checkpoint saved
without `global_batch_size` records nothing, and its resume compares
nothing.

A training checkpoint also holds `train_state.pt`, and `load_path` restores
it: the step, token count, LR schedule, dataloader position and RNG state
continue from the saved run, and the freeze the checkpoint records is compared
with the new run's at the step it records. To start a new stage from a
previous stage's weights alone, add `"train_state"`:

```toml
[checkpoint]
load_path = "/runs/stage1/step_50000"
exclude_from_loading = ["optimizer", "train_state"]
```

The new run then begins at step 0 with its own warmup, data order and
freeze specs, and only the model weights come from the checkpoint.
`"train_state"` is accepted only in that pair: with the optimizer kept, a
restarted warmup would apply the saved moments and step counters, and a
changed freeze would fail inside the optimizer load instead of at the
freeze check; with the model excluded too, nothing would load. A MoT run
with `mot_warm_start_from_text` keeps the loaded weights: the text warm
start runs only when no checkpoint supplied the model, that is on a run
with nothing to resume from or a warm start that excludes `"model"` and
starts at step 0, and never on a resume. A weights-only warm start also skips
the freeze check, since the new run's own freeze applies, and the `plugins`
comparison. The freeze check takes the step and the freeze from rank 0's read
of the `metadata.json` of the checkpoint `load` settles on, the one it falls
back to included, so every rank compares the same record. Any other warm
start, like a resume, compares the run's `plugins` list with the one
`metadata.json` records before reading any state, and refuses another list
unless `checkpoint.ignore_plugins_mismatch` is set.

## Starting a new run from a named checkpoint

`checkpoint.resume_path` names a complete checkpoint step directory, such
as `/runs/a/step_150`, that a new run continues exactly. The new run
writes its own checkpoints to `checkpoint.dir`, so several runs can start
from one checkpoint, each in a directory of its own, without a copy of
the checkpoint in each:

```bash
uv run torchrun --nproc_per_node=4 scripts/train.py configs/train/my_run.toml \
    --checkpoint.resume_path=/runs/a/step_150 \
    --checkpoint.dir=/runs/b
```

Every start of a run takes the first of these that applies:

1. `checkpoint.dir` holds a checkpoint: auto-resume from it, as above.
   `resume_path` is used only for the run's first start, as `load_path`
   is.
2. `resume_path` is set: an exact resume of the checkpoint it names.
3. `load_path` is set: a warm start from it.
4. A fresh start at step 0.

The start from `resume_path` makes the same load, with the same checks,
as an auto-resume of that checkpoint: each rank restores its own RNG
streams and data position from the per-rank state, a changed world size
or data-parallel layout is refused unless
`checkpoint.ignore_rank_state_mismatch` is set, the global batch is
compared with the one the checkpoint records, and the model, optimizer,
scheduler and train state load in full. Two things differ:

- **Tracking runs.** The ids of the runs that saved the source are not
  restored: the new run logs to new W&B and MLflow runs, unless
  `metrics.wandb_run_id` or `metrics.mlflow_run_id` names one, and its
  own checkpoints record them, so its later starts continue them. As on
  a warm start, rank 0 names the runs it does not continue and, with
  MLflow on, tags the new MLflow run with the source,
  `kempnerforge.resumed_from.checkpoint`, and the MLflow run that saved
  it, `kempnerforge.resumed_from.source_run_id`
  ([MLflow § Run ID and resume](../metrics-and-profiling/mlflow.md#run-id-and-resume)).
- **Lineage.** Every checkpoint the new run saves records where the run
  started, in `metadata.json` and `train_state.pt`, as `resumed_from`:

  ```json
  {"step": 200, "resumed_from": {"path": "/runs/a/step_150", "step": 150}}
  ```

  `path` is the source step directory, with links followed, as rank 0
  resolved it, and `step` the step the run started at. A later start
  that auto-resumes one of these checkpoints, or an automatic rollback to
  one, carries the record on into the checkpoints it saves, whether
  `resume_path` is still set or not. Only the source the run started
  from is recorded. A source that was itself started from a
  `resume_path` records its own source in its checkpoints, so a chain of
  runs can be followed from one `metadata.json` to the next, as long as
  those checkpoints are kept.

Each refusal below is raised on every rank, before any tensor is read,
and names the setting, the path and what to change:

- When the config is built: `resume_path` together with
  `checkpoint.load_path`, or with a non-empty
  `checkpoint.exclude_from_loading`, since an exact resume loads all of
  the checkpoint.
- On every start: a `resume_path` inside `checkpoint.dir`, the run's own
  directory, which auto-resume loads from and whose older checkpoints its
  retention removes, or a `checkpoint.dir` inside `resume_path`.
- On the first start, a `resume_path` that is not a complete checkpoint
  step directory: one that does not exist; a run's `latest` link, which
  moves to each checkpoint that run saves (name the step directory it
  points to); a run's checkpoint directory, with a `latest` link or
  `step_N` directories (name one of its step directories); a step
  directory that is not a complete save by the rule of
  [`is_complete_checkpoint`](index.md#a-complete-save), such as one whose
  save was cut short; and one without `train_state.pt`, such as an
  `hf-to-dcp` import, which has no step, schedule, data position or RNG
  state to continue (set `load_path` to it instead to start from its
  weights). Also a source whose step, as its `metadata.json` records it,
  is at or past `train.max_steps`: the run would train no step and save
  no checkpoint, so the error says to raise `train.max_steps`.
- On a later start, while `resume_path` stays set: a checkpoint in
  `checkpoint.dir` whose `metadata.json` records another source, or
  none, or cannot be read. The directory then holds another run, and the
  error names both sources: set `resume_path` to the recorded one, or
  unset it, to resume that run, or set `checkpoint.dir` to a new, empty
  directory to start a new run from the named checkpoint. A run never
  goes on from another checkpoint than the one it names.

Rank 0 checks the path and broadcasts what it found, and the lineage
check reads the `metadata.json` rank 0 broadcasts, so every rank refuses
or goes on alike.

`run_training` makes the checks that need no load with
`check_resume_path`, before it claims `checkpoint.dir` (see
[One run per checkpoint directory](#one-run-per-checkpoint-directory)):
the nesting on every start, and the first start's while
`checkpoint.dir` holds no `latest` link and no `step_N` directory. So a
start they refuse writes nothing, neither into the source's directory
nor a `checkpoint.dir` of its own. A run assembled from the training
entry's pieces calls it before `claim_dir` as well. The checks only the
restore can make, such as the lineage check or the global batch, come
after the claim, and a start they refuse releases its claim, since it
has saved nothing.

**The source stays untouched.** The new run's saves, its `latest` link,
its retention (`keep_last_n`), the sweep of temp files after it claims
its directory and an automatic rollback act on its own `checkpoint.dir`
alone, and neither directory may lie inside the other, which is checked
before the claim, so nothing of the new run writes to, removes or
relinks anything in the source's directory. The run that saved the
source may go on training, and its retention may remove the source step
later: the new run's later starts resume its own checkpoints and only
compare the path they record.

**Under the [supervisor](../resilience/supervisor.md)**, which submits
each job with the same arguments, the first job starts from
`resume_path`, and later jobs auto-resume the run's own checkpoints,
which pass the lineage check. A job stopped before the run's first save
starts from `resume_path` again.

## Symlink updates

Inside `CheckpointManager.save` (rank 0 only):

```python
# manager.py
latest = self._latest_link()                # <dir>/latest
_sync_checkpoint_dirs(ckpt_dir)             # fsync step_N and its pp{k}, best effort
tag = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex}"
tmp_link = latest.with_name(f"{latest.name}.{tag}.tmp")
tmp_link.symlink_to(ckpt_dir.name)          # relative link: "step_1000"
try:
    tmp_link.rename(latest)                 # atomic rename
except BaseException:
    tmp_link.unlink(missing_ok=True)
    raise
_sync_dir(latest.parent)                    # fsync <dir>, best effort
```

Three details that matter:

- **Relative target**: the symlink points at `step_1000`, not
  `/abs/path/checkpoints/step_1000`. Checkpoint directories stay
  portable when moved or bind-mounted.
- **Atomic rename**: `tmp_link.rename(latest)` is a single atomic
  syscall (`rename(2)` on POSIX). Either the old symlink is still
  there or the new one is, never a half-written state. Safe against
  crashes mid-save. Rank 0 fsyncs `<dir>` after the rename, so the
  rename survives a node crash or power loss, and before it the
  checkpoint's own directories, `step_N` and under pipeline
  parallelism each `pp{k}`, where DCP creates its shards and renames
  its `.metadata` into place, and rank 0 renames `train_state.pt` and
  `metadata.json` into place, none of them syncing the directory.
  These directory syncs are best effort: a filesystem that refuses
  one is logged at debug level, any other error as a warning, and
  neither fails the save.
- **A temporary name of its own**: the new link is made under a name
  of this host, process and call, so no other writer removes or
  replaces it before the rename, and a rename that fails removes it.

The symlink is updated **after** the DCP save completes, so `latest`
only ever points at a fully-flushed checkpoint. A synchronous save
moves it before `save()` returns. An async save moves it once its
background write has ended on every rank: at the end of every step the
training loop's shutdown vote also all-reduces each rank's
`CheckpointManager.flushing`, which reads the write's future without
blocking, and at the first step at which no rank is still writing,
every rank calls `wait()`, which no longer blocks on the write and
moves `latest`. The check adds no collective to the step, since it
rides on the vote. The next `save()`, a freeze stage's flush and the
loop's final `wait()` move `latest` too, if they come first. A crash
after that step resumes from the async save rather than from the
checkpoint before it. Under pipeline parallelism each stage saves
through its own process group, so every rank first waits at a barrier
until every stage's save has completed; only then does rank 0 move
`latest` and prune.

A save that fails on any rank (a DCP write or async flush, a rank's
capture of its own dataloader and RNG state, or rank 0's
`train_state.pt`, `metadata.json` or move of `latest`) fails on every
rank, and `latest` never points at it. An async write that fails raises
at the first step at which no rank is still writing, through the same
`wait()`. The barriers that end `save()`,
`wait()` and `flush_pending_save()` carry each rank's outcome: a rank
whose own part failed raises that error, and every other rank raises a
`RuntimeError` naming the ranks that failed, so no rank is left waiting
for one that has already raised. Pruning runs only once `latest` has
moved, so an error while pruning fails no rank (see
[Retention cleanup](#retention-cleanup)).

Before any rank writes a step, every rank creates its directory, builds
the state DCP writes and waits for its own previous async write, and
the ranks agree on the outcome in one more small all-reduce, like the
barriers above. A failure there on one rank, such as a full disk at
`mkdir`, then fails every rank at once, with the same errors, rather
than leaving the others in DCP's collectives or the rank-state gather until
`distributed.nccl_timeout_sec` runs out, and no rank writes the step.
An async save still waiting for its `latest` is then committed if every
rank's write of it ended well, and dropped if one failed. A write that
failed raises once, from the first `save()`, `wait()` or
`flush_pending_save()` that finds it, and the next save writes again.

With `checkpoint.wait_timeout_sec` set, a write still running when the
wait for it runs out fails the same way: its rank raises
`CheckpointWriteTimeout`, naming the checkpoint, every other rank raises
naming that rank, and `latest` never names a step whose write did not
finish. The write stays pending, since its thread cannot be stopped (see
[DCP model § A bounded wait](dcp-model.md#a-bounded-wait)).

## One run per checkpoint directory

Two live runs pointed at one `checkpoint.dir`, such as one config
launched twice from the same working directory, would overwrite each
other's checkpoints, prune each other's `step_*` directories and resume
from each other's `latest`. So before a training run resumes or saves,
rank 0 records it in `<checkpoint.dir>/.owner`, and every rank stops
when that fails. The record holds a claim id of its own, a random id of
the process, by which a process knows its own records, the host, pid,
pid namespace and start time, and under SLURM the job (`SLURM_JOB_ID`, or
`<SLURM_ARRAY_JOB_ID>_<SLURM_ARRAY_TASK_ID>` for a job array element),
its cluster (`SLURM_CLUSTER_NAME`) and its requeue count
(`SLURM_RESTART_COUNT`). A run finds one of these:

- **No record**: the run claims the directory. The record is written to
  a temporary file and linked into place, so it appears whole and only
  one of two runs claiming at once creates it.
- **A record this process wrote**: replaced, as when a run that raised
  is followed by another in the same process, unless the process
  released it; a released record goes through the token below.
- **A record of a run that is still alive**: the run stops with an error
  that names the owner.
- **A released record**: replaced, as below but without a warning.
- **A record of a run that has ended**: replaced, with a warning. Of two
  runs that find it at once, only the one that creates
  `.owner.<that record's claim id>.takeover` replaces it, and the other
  then finds the new owner alive. The run renames a link of its own
  temporary file, under a name only its claim uses, so a rename that NFS
  replays finds nothing to move, and it reads the record back before it
  counts the claim.
- **A record of a run this process cannot check**: the run stops, and the
  error names the file to remove if that run has ended.

Whether the owner is alive depends on where it ran:

- **An earlier attempt of this SLURM job**, the same job with another
  requeue count, has ended: a requeued job goes back to pending before
  it runs again.
- **Another run in this SLURM job**, such as a second training in one
  allocation, is alive while its pid runs. Only a process on its host
  and in its pid namespace can check, since containers that share the
  host name but not the pid namespace reuse pids, and a host where
  `/proc` does not show the namespace cannot check at all.
- **Another SLURM job** is alive until `squeue` lists it in a final
  state, such as `COMPLETED`, `CANCELLED`, `FAILED` or `TIMEOUT`, or no
  longer lists it. `squeue` runs without the `SQUEUE_*` and
  `SLURM_CLUSTERS` settings that narrow what it lists, and a run outside
  SLURM asks the owner's cluster by name. A job of another cluster than
  the run's own, or one `squeue` cannot answer for, cannot be checked.
- **A run outside SLURM** is alive while its pid runs. Only a process on
  its host and in its pid namespace can check.

A run that ends cleanly marks its record released, replacing it the
same way with a released record, and so does a run whose start fails
before its training loop begins, such as a resume the restore refuses,
since it has saved nothing; nothing removes `.owner`, so a removal NFS
replays cannot remove a later run's record. An error marking it is
logged, not raised. A run that crashes once its loop has begun leaves
its record, and the next run takes it over once the first has ended. A
run that dies while it holds a `.takeover` file leaves that file, and
the next run takes the file over the same way once that run has ended;
while its run is alive, or cannot be checked, the next run stops with an
error that names the file. Claims and releases in one process run one at
a time. Scripts that
only read checkpoints, such as `scripts/eval.py`, do not claim the
directory.

The protocol assumes that the filesystem applies each request once, and
that a request from a process that has died is not applied after another
process has taken the directory over. Local filesystems, NFSv4.1
sessions and NFSv3 servers with a duplicate request cache give both; on
a server that loses its reply cache, rare orderings could still admit
two owners.

Once the directory is the run's, rank 0 removes the temp files of
saves that were killed mid-write, for example by the `SIGKILL` that
follows SLURM's `SIGTERM`, and logs each removal at INFO:
`.train_state.pt.<hex>.tmp` and `.metadata.json.<hex>.tmp` at the top
of each `step_N` directory, and `latest.<host>-<pid>-<hex>.tmp` beside
`latest`. It removes no other name, and no other run can be writing
these files then, since the run owns the directory. A `step_N` that is
a link is skipped, since it can lead into another run's directory, and
one that cannot be listed is logged as a warning while the others are
still swept.

## Retention cleanup

After updating the symlink, `CheckpointManager._cleanup()` keeps the
`config.checkpoint.keep_last_n` highest-numbered `step_N` directories
and removes the older ones, except three kinds it never removes:

- the checkpoint `latest` points at;
- the directory the last `save()` writes into, so an async save keeps it
  while its flush runs, even when newer `step_*` directories are
  present, as after the manual rewind below;
- every `dyn_ckpt_window` milestone, so the dense early checkpoints
  survive a finite `keep_last_n`.

A `step_N` directory here is one whose whole name is `step_` followed
by digits, as in the `step_N` scan of auto-resume. Any other entry, such
as a `step_best` directory or link, or a `step_3_old` copy, is neither
counted toward `keep_last_n` nor removed. So is `rolled_back/`, where an
[automatic rollback](../resilience/nan-detection.md#automatic-rollback)
moves the checkpoints newer than the one it returns to.

Default `keep_last_n = 3`. Set `keep_last_n = 0`, or any value `<= 0`,
to keep every checkpoint: cleanup then removes nothing.

On NFS, a file deleted a moment after it was written can stay behind as
a `.nfs*` placeholder until the client lets go of it, so removing its
directory fails for a short while. Cleanup retries such a removal after
0.05, 0.1, 0.2 and 0.4 s. All the removals of one cleanup share these
waits, so a cleanup requests at most 0.75 s of retry sleep.

A checkpoint it still cannot remove is logged as a warning and left for
the next cleanup to retry, so on a server that keeps the placeholder
longer, old checkpoints can remain, also after the last cleanup of a run.
Any other error while removing a checkpoint is logged the same way:
cleanup runs after `latest` has moved, so the checkpoint is already
committed and the save still succeeds on every rank.

## Edge cases

- **A rank wedged in the train-state broadcast**: PyTorch's
  `broadcast_object_list` takes no `async_op`, so this call carries no
  per-operation timeout and inherits the process group's 1800 s default.
  A wedged rank still surfaces, just later than the other fast-fail
  paths in resume.
- **Empty checkpoint directory** — `resolve_resume_path` returns
  `None`, training starts from step 0. No error.
- **A resume from `step_0`**: a run that resumes the train state of
  the step-0 checkpoint of a `dyn_ckpt_window` that starts at 0 does
  not save step 0 again, and logs that at INFO, since that save would
  rewrite in place the DCP shards of the checkpoint it just loaded. A
  `step_0` without `train_state.pt` restores no train state, so the run
  still saves step 0 again. So does a new run started from another
  run's `step_0` with `resume_path`: its save goes to its own
  `checkpoint.dir`, which holds none of the source's shards.
- **`latest` points at a removed or damaged checkpoint**: if the link's
  target is gone, the resolver goes straight to the `step_N` scan; if
  the target is there but is not a complete save, it warns, naming
  what is missing, and falls through to the scan. This catches the
  case where someone rm-rf'd a checkpoint, or part of one, but left the
  symlink.
- **The checkpoint being resumed loses files after it was resolved**:
  on an auto-resume, rank 0 checks again in `ckpt_mgr.load` that it is
  a complete save, by the same rule (`is_complete_checkpoint`, with the
  train state an exact resume restores). If not, it picks the newest
  complete `step_N` beside it and logs a warning; with none, it keeps
  the checkpoint as resolved, and the load fails on the stage that lacks
  its shards, or refuses its optimizer state, which needs
  `train_state.pt` for the step it was saved at and `metadata.json` for
  the weight-decay scope it was saved under.
  A stage that never
  created its directory is noticed here too, by the degree the
  checkpoint records or, for one saved before that record, by the
  run's `distributed.pp`. Every rank loads
  the checkpoint rank 0 picked, as the layout rank 0 read in it, whatever
  its own view of the filesystem, so no stage resumes a different step
  or layout than another. A checkpoint named by `load_path` is loaded as
  named.
- **A rank that cannot see the checkpoint**: every load, a `load_path`
  warm start or an evaluation as well as a resume, takes the directory
  rank 0 resolves (the path passed to it, `load_path`, or `latest`,
  links followed), broadcast to the other ranks with any error rank 0
  hit. A rank whose view of a shared filesystem lags neither fails alone
  at that point nor starts from scratch while the others load. The
  agreement covers which directory to load, not reading it: a rank that
  cannot read the files still fails when it reads them.
- **Corrupted `step_N` directory**: `resolve_resume_path` checks
  only that a save completed (DCP's `.metadata`, and `train_state.pt`
  and `metadata.json` when the shards hold optimizer state), not the
  contents. If DCP can't load from the resolved path, `ckpt_mgr.load`
  raises on every rank and training aborts. Under pipeline parallelism,
  where each stage reads its own shards, the stages whose read succeeded
  raise too, naming the ranks whose read failed, instead of waiting for
  them.
- **Checkpoint without `train_state.pt`**: when `load_path` names a
  checkpoint whose shards hold optimizer state but that has no
  `train_state.pt`, or `latest` does and no checkpoint in `dir` is
  complete, `ckpt_mgr.load` raises
  `FileNotFoundError` before it loads anything, instead of resuming its
  weights and optimizer moments at step 0. To start from its weights
  alone, use a new `dir` with `load_path` pointing at it and
  `exclude_from_loading = ["optimizer"]`. See
  [Train state](train-state.md#when-train_statept-is-missing).
- **`load_path` set and `dir` already has a checkpoint**: the
  checkpoint in `dir` is resumed, `load_path` is not used, and rank 0
  warns, naming both paths, unless `load_path` names that checkpoint
  and excludes nothing.
- **Fresh checkpoint dir, `load_path` set** — `load_path` is used
  (the else branch). Training starts from the step in that
  checkpoint.
- **`resume_path` set and `dir` already has a checkpoint**: the
  checkpoint in `dir` is resumed when its `metadata.json` records the
  checkpoint `resume_path` names as `resumed_from`, and refused on every
  rank otherwise (see
  [Starting a new run from a named checkpoint](#starting-a-new-run-from-a-named-checkpoint)).
- **Multi-node NFS vs local disk** — the `latest` symlink lives on
  disk along with the shards. For a shared filesystem (Lustre, NFS)
  this just works. For local scratch, every node needs its own copy
  of the checkpoint directory, which KempnerForge does not manage
  automatically — use a shared filesystem.

## Loading a specific step

To rewind to an earlier checkpoint manually:

```bash
# Delete the symlink and let resolve_resume_path pick up step_5000
cd checkpoints
rm latest
ln -s step_5000 latest
```

Move the abandoned `step_*` directories newer than step 5000 out of
`checkpoints/` as well. Retention counts them among the newest, so they
take the `keep_last_n` places of the rerun's own checkpoints. An
[automatic rollback](../resilience/nan-detection.md#automatic-rollback)
makes this same rewind within the run: it points `latest` at the
checkpoint it returns to and moves the newer `step_*` directories into
`checkpoints/rolled_back/<k>/`.

Or start a new run from it in a checkpoint directory of its own, which
leaves the original run untouched:

```toml
[checkpoint]
dir = "checkpoints_from_5000"
resume_path = "checkpoints/step_5000"
```

`resume_path` is used only while `dir` holds no checkpoint. It continues
step 5000 exactly, each rank with its own data position and RNG streams,
and requeues of the new run resume from its own checkpoints in the new
`dir` (see
[Starting a new run from a named checkpoint](#starting-a-new-run-from-a-named-checkpoint)).
`load_path` in its place warm starts from step 5000: with
`exclude_from_loading` empty it restores the full state of step 5000 too,
but rank 0's data position and RNG streams on every rank, and compares
neither the topology nor the global batch. Either way the new run logs to
new MLflow and W&B runs, its MLflow run tagged with the checkpoint it
started from
([MLflow § Run ID and resume](../metrics-and-profiling/mlflow.md#run-id-and-resume)),
while rewinding `latest` as above continues the original runs, where
MLflow drops the rerun's steps up to the last `train/loss` step the run
already holds. Neither setting rolls back while `dir` stays
`checkpoints`: with `load_path` the run resumes from the newest
checkpoint there, and rank 0 warns that `load_path` is not used, and a
`resume_path` inside `dir` is refused.

## Resilience interaction

Auto-resume pairs with the SLURM preemption handler in
[`kempnerforge/resilience/`](../resilience/index.md):

1. SLURM sends `SIGTERM` on preemption.
2. `ShutdownHandler` flags shutdown; the training loop finishes the
   current step and saves an emergency checkpoint.
3. `ckpt_mgr.wait()` flushes any async save before `destroy_distributed()`.
4. SLURM requeues the job.
5. New job starts, `resolve_resume_path` finds `latest`, training
   resumes from the emergency checkpoint.

See [Resilience § Signal handling](../resilience/index.md).

## See also

- [DCP model + optimizer](dcp-model.md) — the checkpoint format
  that `ckpt_mgr.load` consumes.
- [Train state](train-state.md) — what gets restored alongside the
  model weights.
- [Resharding](resharding.md) — what auto-resume does when the
  GPU count changes between save and load.
- [Configuration § CheckpointConfig](../configuration/config-sections.md) —
  `load_path`, `resume_path`, `keep_last_n`, `dir`.
- [Resilience](../resilience/index.md) — the preemption handler
  that drives the emergency save.
