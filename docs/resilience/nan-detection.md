# NaN detection

[`NaNDetector`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/resilience/health.py)
watches for NaN / Inf in the loss and the gradient norm every step. When it fires
with the default `nan_action`, the training loop zeros gradients, skips the
optimizer step, and increments a consecutive-NaN counter; `"raise"` stops the
run instead (see [Three actions](#three-actions)). The skipped step still
counts as a step (see
[What a skipped step still does](#what-a-skipped-step-still-does)). If
too many consecutive NaNs pile up, the loop stops so a human can roll
back to an earlier checkpoint, or, with `train.nan_max_rollbacks` set,
rolls back on its own and lowers the learning rate (see
[Automatic rollback](#automatic-rollback)). Every skipped step first
runs the `on_nan_step` training hooks, the step that trips that stop or
rollback included, so a hook can alert or try a recovery policy of its
own (see [Hooks § `NaNStepContext`](../training/hooks.md#nanstepcontext)).

## Wiring

```python
# training/entry.py::run_training
nan_detector = NaNDetector(
    action=config.train.nan_action, max_consecutive=config.train.nan_max_consecutive
)
...
nan_detector.state.consecutive_nans = ckpt_mgr.restored_extra.get("consecutive_nans", 0)
...
# Inside the training loop, after backward:
if not nan_detector.check_loss(result.loss, step, grad_norm=result.grad_norm):
    optimizer.zero_grad()
    stop = nan_detector.rollback_recommended
    if train.nan_max_rollbacks:              # every rank agrees on it first
        stop = any_rank(stop, control_group)
    hook_runner.on_nan_step(NaNStepContext(step=step + 1, ...))   # on every skipped step
    if stop:
        rolled_back = _roll_back(session, step) if train.nan_max_rollbacks else None
        if rolled_back is None:              # stops without a checkpoint
            break
        step, tokens_seen = rolled_back      # goes on from the checkpoint's step
        continue
    step += 1
    _apply_step_transitions(session, step)   # FreezeStages and data phases due at step
    _advance_lr_schedule(session)            # scheduler.step(), then the phase lr_scale
    if _shutdown_if_requested(               # saves only finite weights
        session, step, tokens_seen, saved_this_step=False, nan_skipped=True
    ):
        break
    continue
```

Three things to note:

- **The action and the threshold come from `[train]`.** `nan_action`
  (default `"warn"`, see [Three actions](#three-actions)) and
  `nan_max_consecutive` (default `10`, see
  [Rollback recommendation](#rollback-recommendation)):

  ```toml
  [train]
  nan_action = "raise"         # fail fast on the first NaN / Inf step
  # or keep "warn" and tolerate a longer run of them:
  # nan_max_consecutive = 20
  ```

  The automatic rollback's settings, `nan_max_rollbacks`,
  `nan_rollback_depth` and `nan_rollback_lr_factor`, are there too (see
  [Automatic rollback](#automatic-rollback)).
- **The gradient norm is checked with the loss.** A finite loss can come with
  non-finite gradients: a micro-batch whose labels are all `-100` has an exact
  zero cross-entropy loss whatever its activations, and without the norm check
  its NaN gradients would reach `optimizer.step()`. The norm goes into the same
  all-reduced flag as the loss, so every rank skips the step together even when
  a non-finite gradient reaches only some ranks' norms.
- **`check_gradients` is *not* called by the training loop.** The gradient
  norm check above covers non-finite gradients. Like `check_loss`, it is a
  collective that gives every rank the same verdict (see
  [Manual use](#manual-use)).

## What a skipped step still does

A skipped step has consumed its batch, so it counts as a step: the step
counter advances, and the LR schedule and the step-keyed transitions
move with it. The update, the per-step reporting and every periodic
tick except the shutdown check are dropped:

| Work | On a skipped step |
|------|-------------------|
| Optimizer update | Skipped. Gradients are zeroed and the sigmoid routers' expert counts dropped; weights, optimizer state and the routers' balancing state stay as they were, unless an `on_nan_step` hook changes them. |
| `tokens_seen`, metrics, `on_step_end` hooks | Skipped. |
| `on_nan_step` hooks | Run on every rank, once the gradients are zeroed and before everything below (see [Hooks § `NaNStepContext`](../training/hooks.md#nanstepcontext)). |
| `FreezeStage` and data phases due at the new step | Applied. A `FreezeStage` waits behind the same async-save fence as on a finite step. |
| LR schedule | Advanced: `scheduler.step()`, then the `lr_scale` of the phase active at the new step, so warmup and decay stay on the step counter. |
| Shutdown check | Run. A pending SIGTERM / SIGUSR1 writes the emergency checkpoint at the new step, unless the weights are not finite (see [A shutdown after a bad update](#a-shutdown-after-a-bad-update)), then the loop stops. |
| Eval, NCCL health check, scheduled checkpoint | Skipped until their next interval. |
| Profiler step | Skipped; the profiler steps on the next finite step. |

The checkpoint holds the weights as the skipped step left them, and the
schedule, freeze state, data phase, data position and consecutive-NaN
count are all those of the new step, so resuming from that emergency
checkpoint continues as the uninterrupted run would have, and stops at
the step it stops at (see [State tracking](#state-tracking)).

A checkpoint written before the run's first optimizer update holds no
optimizer state. The resumed optimizer starts fresh, as the
uninterrupted run's still is at that step, and at the LR the restored
schedule sets for the step, times the active phase's `lr_scale`.

Two edge cases:

- **The NaN that trips the stop.** Its `on_nan_step` hooks run, with
  `rollback_recommended` True, and then the step ends the run before
  anything else, so it writes no checkpoint, even with a shutdown
  pending (see [Rollback recommendation](#rollback-recommendation)).
  With a rollback left, it rolls back instead, and the loop goes on
  from the checkpoint's step (see [Automatic rollback](#automatic-rollback)).
- **A fresh run whose first step is skipped.** PyTorch warns
  "Detected call of `lr_scheduler.step()` before `optimizer.step()`".
  That is expected: the skipped step uses up its LR value like any
  other step.

### A shutdown after a bad update

A run of NaN steps can start with a bad update: an optimizer step that
writes NaN / Inf into the weights although its loss and gradient norm
were finite, so the NaN check let it through, and every loss after it
is NaN. Non-finite gradients never get that far: they make the gradient
norm non-finite, and the check skips that step. The steps that follow
are skipped, but the weights they leave are not finite, and an
emergency checkpoint of one of them would become `latest` and count
toward `checkpoint.keep_last_n`. With `keep_last_n = 1` it would prune
the last good checkpoint, and the requeued run would resume from NaN
weights.

So before it saves a skipped step, the shutdown check calls
`params_are_finite` (`kempnerforge/resilience/health.py`): each rank
checks the parameters it holds, and one all-reduce gives every rank the
same answer. The check runs only when a shutdown is pending on a
skipped step. If any parameter is not finite, the loop logs an ERROR,
writes no checkpoint, finishes the shutdown and stops: `latest` still
names the last checkpoint saved, and no older one is pruned to make
room. A skipped step whose weights are finite, such as one whose NaN
came from the data, writes its emergency checkpoint as before. Like any
save, that checkpoint becomes `latest` and counts toward
`checkpoint.keep_last_n`, so with `keep_last_n = 1` it replaces the
checkpoint saved before the NaN run (see
[Rollback recommendation](#rollback-recommendation)).

The bad update's own step passed the NaN check, so a shutdown or a
scheduled save on that step is not checked and writes the weights it
produced.

## Three actions

```python
# kempnerforge/resilience/health.py — NaNDetector.__init__
if action not in ("warn", "skip", "raise"):
    raise ValueError(f"Invalid NaN action: {action!r} (expected warn/skip/raise)")
```

| Action | Behavior | When to pick it |
|--------|----------|-----------------|
| `"warn"` | Log a warning, return `False`. Loop zeros grads and continues. | Default. NaN-tolerant training where a single bad step shouldn't kill the run. |
| `"skip"` | Same as `"warn"` but logs `"; skipping optimizer step"` explicitly. | Same as warn; the two are nearly equivalent since the caller already skips the optimizer step on `False`. |
| `"raise"` | Raise `RuntimeError` immediately, on every rank (the raise comes after the cross-rank reduction). | Early development when you want the run to die loudly on first NaN. |

The training loop takes its action from `train.nan_action`, in the TOML
`[train]` table or as `--train.nan_action=raise` on the command line.
In the shipped training loop, `"warn"` and `"skip"` produce the same
outcome (the caller already zeros grads and advances the step). The
distinction exists for callers that only call `check_loss` and let the
return value drive their own logic.

## Cross-rank sync

The critical detail. On a distributed run, a NaN on one rank must stop
*every* rank — otherwise one rank zeros grads while the others keep
optimizing and FSDP gets an inconsistent view of the parameter sharding
on the next step.

```python
# kempnerforge/resilience/health.py — check_loss
bad_loss = not _is_finite(loss)
bad_grad_norm = grad_norm is not None and not _is_finite(grad_norm)
local_nan = bad_loss or bad_grad_norm
any_nan = _any_rank_flagged(local_nan, self._vote_group())

# _any_rank_flagged(flag, group)
if not dist.is_initialized():
    return flag
device = "cuda" if torch.cuda.is_available() else "cpu"
reduced = torch.tensor([1.0 if flag else 0.0], device=device)
dist.all_reduce(reduced, group=group)
return reduced.item() > 0
```

Four bytes per step — dwarfed by the gradient all-reduce. The
`all_reduce` is a `SUM` (the default) — any rank with NaN lifts the
flag above zero on every rank. The flag goes on the current CUDA device
when CUDA is available, so NCCL reduces it, and on the CPU otherwise,
so a gloo process group without CUDA (a CPU-only test) reduces it too.

With CUDA, `group` is `None`, the default process group. Under the
default `cpu:gloo,cuda:nccl` backend its NCCL side reduces the flag,
while DCP's async save runs its collectives on its gloo side, or on the
stage group under pipeline parallelism, from a background thread, so the
two do not meet. Without CUDA both would be gloo collectives on the
default group, and a check made while a save is in flight could pair
with one of the save's on another rank and deadlock. So without CUDA the
detector votes over a gloo group of its own, with PyTorch's default
timeout, made for the current default process group: when the detector
is constructed, or at its first check under a default group it has made
none for, as when the process group starts after the detector, or is
destroyed and started again. Every later check under that default group
reuses it. Making a group is collective, so without CUDA every rank must
construct the detector, or make that first check, in the same order
relative to the other groups the ranks create. The group is left to
process-group teardown, as the checkpoint manager's is. The detector
refers to it, and to the default group it was made under, only weakly,
so a detector that outlives its process group does not keep that
process group alive. A live group would keep its store's server
listening, and a new process group started through `env://` on the
same port would reuse that server, with the old group's keys still in
it.

If `any_nan` is true but `local_nan` is false, the log line mentions
"detected on another rank" so you can correlate which rank blew up from
per-rank logs.

## State tracking

```python
@dataclass
class NaNState:
    consecutive_nans: int = 0       # reset on a good step
    total_nans: int = 0             # monotonic across the run
    last_good_loss: float = inf     # last finite loss value
    last_good_step: int = 0
    nan_steps: list[int] = []       # capped at max_history (default 100)
```

`consecutive_nans` resets on any finite step. It's the one that drives
rollback: when it reaches `max_consecutive` (default 5 in the class;
the training loop's detector takes `train.nan_max_consecutive`, default
10), `rollback_recommended` flips to `True`.

A checkpoint saves `consecutive_nans` in its `train_state.pt` when it is
not zero, which only an emergency checkpoint written partway through a
run of NaN steps does, and `run_training` restores it whenever a load
reads `train_state.pt`: an auto-resume, or a `checkpoint.load_path` warm
start that is not weights-only. A run resumed partway through a run of
NaN steps therefore stops at the step the uninterrupted run stops at.
Every rank counts the same steps, since the NaN flag is reduced over the
ranks (see [Cross-rank sync](#cross-rank-sync)), and every rank restores
the count rank 0 saved, so the ranks still stop together. A checkpoint
without the count, such as one saved before it was recorded, resumes it
at zero. An [automatic rollback](#automatic-rollback) sets the count to
the one its checkpoint saved, as a resume does. The other fields are
diagnostics that no stop reads, and they start over in each process; a
rollback keeps them, so `total_nans` and `nan_steps` also count the
steps it skips again.

`nan_steps` is a diagnostic — a post-hoc "which steps actually failed"
list. Capped at 100 entries to bound memory on pathological runs.

## Rollback recommendation

```python
@property
def rollback_recommended(self) -> bool:
    return self.state.consecutive_nans >= self.max_consecutive
```

The property recommends a rollback and does none. It used to be named
`should_rollback`, which reads as if the detector rolled back;
`should_rollback` still works as a deprecated alias that emits a
`DeprecationWarning`.

When this trips with `train.nan_max_rollbacks` at its default of 0, the
training loop *stops*; it doesn't roll back (with rollbacks allowed, see
[Automatic rollback](#automatic-rollback)):

```python
# training/loop.py::run_training_loop
stop = nan_detector.rollback_recommended
hook_runner.on_nan_step(NaNStepContext(..., rollback_recommended=stop))
if stop:
    logger.error(
        f"Too many consecutive NaNs at step {step}: stopping without a "
        "checkpoint. Nothing rolls back on its own; to roll back, resubmit "
        "with a new, empty checkpoint.dir and checkpoint.load_path set to "
        "an earlier step_N"
    )
    break
```

The `on_nan_step` hooks run before the stop and see
`rollback_recommended` True, so a hook can alert or record what it
needs, but it cannot keep the run going.

Rolling back is manual: resubmit with a new, empty `checkpoint.dir` and
`checkpoint.load_path` pointing at an earlier `step_N` directory; with
`exclude_from_loading` empty this restores its full state. Its
`train_state.pt` restores the scheduler's base LR whatever
`exclude_from_loading` says, so a lower `optimizer.lr` in the resubmitted
config does not take effect; schedule settings such as
`scheduler.warmup_steps` do, from the first resumed step on, whether the
optimizer is restored or left out, and rank 0 warns with that step's LR
under the saved schedule and under the new one. Keep the old
`checkpoint.dir` and the run does not roll back: a checkpoint there takes
precedence over `load_path`, so it resumes from the newest one, and rank 0
warns that `load_path` is not used. The reason it's not automatic is that
the *source* of the NaN determines what's safe:

- **LR spike** — lower the LR and restart from an earlier checkpoint. A
  rollback through `load_path` brings back the saved base LR, so a lower
  `optimizer.lr` does not take effect there. A longer
  `scheduler.warmup_steps` does, but it can raise the LR as well as
  lower it. One that ends before the restored step starts the decay
  later, which never lowers the LR there. One that extends past it
  scales the saved base LR by `step / warmup_steps` (with the default
  `warmup_start_factor = 0`), so right after the restored step it lowers
  the LR only when that ratio falls below the old schedule's factor
  there (its LR at that step over the base LR). Restoring a 1000-step
  cosine run (`optimizer.lr = 3e-4`, `min_lr_ratio = 0.1`, 10 warmup
  steps) at step 500 with a warmup of 100 or 800 raises the LR at step
  501 from 1.67e-4 to 1.88e-4; only a warmup longer than about 900 steps
  lowers it.
- **Bad data** — skip the offending shard, restart from the same
  checkpoint.
- **FP8 overflow** — reduce `distributed.fp8_interval` or disable FP8
  for sensitive layers, restart.

A rule-of-thumb: if you hit `rollback_recommended`, don't resume from the
most recent checkpoint. It holds the weights from just before the NaN
storm, so whatever state caused the explosion is baked in. That also
holds for an emergency checkpoint a shutdown wrote during the storm:
skipped steps leave the weights as they were, so it carries the
pre-storm weights under a later step. An
[automatic rollback](#automatic-rollback) never goes back to such a
checkpoint. A storm that a bad update started leaves no such checkpoint
(see [A shutdown after a bad update](#a-shutdown-after-a-bad-update)).

## Automatic rollback

With `train.nan_max_rollbacks` above 0, the loop rolls back on
`rollback_recommended` instead of stopping, up to that many times, and
lowers the learning rate at each rollback:

```toml
[train]
nan_max_consecutive = 10
nan_max_rollbacks = 3          # roll back at most 3 times; 0, the default, stops instead
nan_rollback_depth = 1         # 1: the newest checkpoint; 2: the one before it
nan_rollback_lr_factor = 0.5   # each rollback multiplies the base learning rates by 0.5
```

On a NaN-skipped step with rollbacks allowed:

1. **The ranks agree.** The step reduces the recommendation over the
   loop's control group (one all-reduce of a flag) before its
   `on_nan_step` hooks run, so the hooks get the agreed value, every rank
   rolls back when any rank's count calls for it, and no rank rolls back
   alone. The counts are equal on every rank anyway, since the NaN flag
   is reduced over the ranks; the vote keeps the ranks together should
   the counts ever differ. The step that trips it then runs its
   `on_nan_step` hooks, as without rollbacks.
2. **A rollback is left?** The run counts its rollbacks, and each
   checkpoint saves the count when it is not zero, so a resumed run
   carries it on and makes no more than `nan_max_rollbacks` in all,
   unless it was stopped between a rollback and its next save (see
   below). With none left, the loop stops as without rollbacks, logging
   `Too many consecutive NaNs at step N after K rollbacks`.
3. **The checkpoint.** Any async save still in flight is drained. Then
   rank 0 picks, among the complete `step_N` directories of
   `checkpoint.dir` at or before the current step, the
   `nan_rollback_depth`-th newest, or the oldest when there are fewer
   (`CheckpointManager.rewind`). It never picks one without a
   `train_state.pt`, such as an `hf-to-dcp` import kept as `step_0`: its
   load restores the weights alone, so the run would go on with the
   schedule, data position and RNG streams of the step that tripped. A
   `step_0` that the loop saved has a `train_state.pt`, so a rollback can
   go back to it. Nor does it pick one whose `train_state.pt` records a
   NaN count, as the emergency checkpoint of a shutdown inside a run of
   NaN steps does: that holds the weights from before the run under a
   later step, so a rollback to it would replay the rest of the run with
   no update before it trips again. `nan_rollback_depth` counts the other
   checkpoints alone, and one whose `train_state.pt` lacks the count is
   picked as any other. With fewer of them than the depth, rank 0 logs a
   WARNING with how many there are and how many it skipped for each
   reason. Rank 0 points `latest` at
   the checkpoint picked, then moves every `step_N` newer than it, a
   skipped one included, into `<checkpoint.dir>/rolled_back/<k>/`, `<k>`
   the first number not taken there, as the
   [manual rewind](../checkpointing/auto-resume.md#loading-a-specific-step)
   asks you to. Every rank gets what rank 0 did, or its error. With no
   such checkpoint at or before the step, the loop stops.
4. **The load.** Each rank loads the checkpoint as an auto-resume does
   (`CheckpointManager.load` with `exact_resume`): the model, or under
   FSDP2 this rank's shards, the optimizer state, the scheduler, this
   rank's RNG streams and the data position, then the data phase of its
   step. A checkpoint saved on another topology, which
   `checkpoint.ignore_rank_state_mismatch` lets the load take, as one the
   run resumed from before it was resized, restores no RNG streams: they
   are seeded anew from `train.seed` and its step, as at the end of a
   resume. The NaN count and the documents seen are the checkpoint's; the
   rollback count is not, so it only grows.
5. **The learning rate.** Each param group starts at the rate a resume
   from that checkpoint starts at, and the scheduler's base rates, each
   group's `initial_lr` and its `lr` are then multiplied by
   `nan_rollback_lr_factor` to the power of the rollbacks made since that
   checkpoint was saved. The `k`-th rollback therefore runs at
   `nan_rollback_lr_factor ** k` times the run's first schedule,
   whichever checkpoint it goes back to.
6. **The event.** Rank 0 logs one `Recovery event` line of JSON at
   WARNING. If the loaded parameters are not finite, as when an update
   wrote NaN into the weights on the very step a scheduled save kept,
   the loop then stops with an error; otherwise it goes on from the
   checkpoint's step. From a run with `nan_max_consecutive = 2`,
   `nan_rollback_depth = 2` and a save every 2 steps:

   ```text
   Recovery event: {"event": "nan_rollback", "step": 8, "consecutive_nans": 2, "rollback": 1, "max_rollbacks": 3, "to_step": 4, "checkpoint": "checkpoints/step_4", "lr_factor": 0.5, "lr": [0.00015], "moved": ["checkpoints/rolled_back/1/step_6"]}
   ```

   `step` is the step that tripped, in the numbering of the stop message
   and the NaN warnings, `consecutive_nans` the count that tripped,
   `to_step` the checkpoint's step, `lr_factor` the factor applied to its
   rates, `lr` the rate of each param group for the next update, and
   `moved` the directories moved aside.

The state after a rollback is the state a requeued run would resume:
`latest` names the checkpoint, so a job preempted right after the
rollback resumes it too. That job resumes it without the cut and with
the checkpoint's own rollback count, since both reach a checkpoint only
with the next save. With `nan_rollback_lr_factor = 1` nothing is cut:
the steps after the checkpoint run again on the same weights, data and
random streams, so a NaN that those produce is likely to come back. The
cut is what changes the run, from the first update on: the first step
after the checkpoint runs on the checkpoint's own weights, before any
update at the cut rate, so a NaN in that step comes back on every
rollback to the checkpoint. A larger `nan_rollback_depth` goes back past
it.

### How the cut composes with the schedule

The cut multiplies the scheduler's base rates, and every built-in
scheduler is a `LambdaLR`, which sets each rate as the base rate times
its schedule factor at the step. So warmup, decay and a data phase's
`lr_scale` keep their shape, scaled by the cut: after two rollbacks with
the default factor, a cosine schedule runs at a quarter of its first
curve from the step it went back to. A later checkpoint saves the cut
base rates with the scheduler's state, and a resume restores them with
each group's `initial_lr`, so the cut lasts across a resume. This is the
cut [Hooks § What the hook may change](../training/hooks.md#what-the-hook-may-change)
shows, and it has the same edges:

- With `optimizer.muon_adam_lr` set, Muon's AdamW fallback takes its
  schedule factor from `initial_lr`, so the cut lowers Muon's own groups
  only; without `muon_adam_lr` the fallback takes the cut with them.
- With `optimizer.lr_multipliers` set, a resume after a cut logs a
  warning that the restored peak rates differ from those the optimizer
  was built with. That is expected: the resumed run keeps the cut. A
  rollback to a checkpoint saved before an earlier cut logs the same
  warning, naming the cut rates as those the optimizer was built at;
  the rollback still applies the full cut.
- Under `schedule_free_adamw` the rate also weighs each step in the
  average the optimizer keeps, so after a cut later steps move that
  average less.
- The load restores the scheduler state the checkpoint saved, so a cut
  an `on_nan_step` hook made after that checkpoint is undone.

The cut needs the scheduler's base rates. A scheduler a plugin registers
may have none, as a `SequentialLR` does not. With a
`nan_rollback_lr_factor` below 1 the loop refuses such a scheduler
before the first step, naming its class, since its first rollback would
otherwise fail after the newer checkpoints were moved aside. A factor of
1 cuts nothing and needs none.

### What a rollback leaves as it was

- **The data.** The data position is the checkpoint's, so the run reads
  the same batches again, now at the lower rate. Nothing skips the
  batches that led to the NaN steps.
- **The logged metrics.** The steps from the checkpoint to the trip are
  logged again under their numbers. TensorBoard and MLflow keep both
  values; WandB, whose steps must increase, drops them until the run
  passes the last step it logged before the rollback.
- **The moved checkpoints.** Nothing under `rolled_back/` is pruned or
  read again, by retention, auto-resume or a later rollback; remove it
  once you no longer need those checkpoints.

### Settings a rollback refuses

A config refuses, when it loads (and `JobConfig.validate` again, for a
config changed after it was built):

- `nan_max_rollbacks` above 0 with `nan_action = "raise"`, which raises
  at the first NaN step, before any rollback;
- `nan_max_rollbacks` above 0 with a `nan_rollback_depth` above a
  positive `checkpoint.keep_last_n`, which removes the checkpoint the
  depth names;
- `nan_max_rollbacks` above 0 with a `vlm.freeze_schedule`, since a
  rollback past a freeze stage would not undo it.

A `keep_last_n` equal to the depth passes, but retention also counts the
emergency checkpoints a rollback skips. After a shutdown inside a run of
NaN steps, a requeued run's rollback can then find fewer checkpoints
than the depth and go back to a newer one than the depth names, with the
WARNING above. Keep `keep_last_n` above `nan_rollback_depth` to leave
room for them.

`nan_rollback_depth` must be at least 1, and `nan_rollback_lr_factor`
in `(0, 1]`. Before its first step, the loop also refuses a
`nan_rollback_lr_factor` below 1 with a scheduler that has no base rates
(see [How the cut composes with the schedule](#how-the-cut-composes-with-the-schedule)).

## Manual use

Call the detector outside the training loop for ad-hoc checks:

```python
from kempnerforge.resilience import NaNDetector

det = NaNDetector(action="raise", max_consecutive=1)  # fail fast
for step, batch in enumerate(loader):
    loss = model(batch).item()
    det.check_loss(loss, step)    # raises on first NaN
```

`check_gradients(model, step)` does the same for the gradients. Each
rank walks `model.named_parameters()` and checks the gradients it holds
(the local shard of a `DTensor`); when running distributed, one
all-reduce of a flag gives every rank the same verdict, so every rank
must call it. It returns `False` on every rank if any rank holds a
NaN / Inf gradient, and the `action="raise"` mode raises `RuntimeError`
on every rank instead. Unlike `check_loss`, it leaves the consecutive-NaN
count as it is.

`params_are_finite(model, device)` from
`kempnerforge.resilience.health` checks the parameters themselves and
returns `False` if any rank holds a NaN / Inf one. When running
distributed it all-reduces a flag on `device` (CUDA under NCCL), so
every rank must call it.

## Limitations

- **Recovery is a rollback with a cut, off by default.** On
  `rollback_recommended` the loop stops unless `train.nan_max_rollbacks`
  allows a rollback (see [Automatic rollback](#automatic-rollback)). A
  rollback lowers the LR for the rest of the run, with no ramp back up;
  it does not skip the batches that led to the NaN steps, and nothing
  reacts to a finite loss or gradient spike or retries a step after an
  out-of-memory error. An `on_nan_step` hook can try a policy of its
  own, such as restoring weights it kept (see
  [Hooks § What the hook may change](../training/hooks.md#what-the-hook-may-change)).
- **No gradient scan in the hot path.** `check_gradients` exists but
  isn't wired in. Add it if you're hunting a specific gradient
  pathology, on every rank; expect a small per-step cost (one
  `isfinite` + `.all()` per parameter, plus one all-reduce).
- **Loss is already a CPU scalar.** `check_loss` gets a Python float, so
  the distributed sync creates a new tensor on CUDA (on the CPU when CUDA
  is unavailable) and all-reduces it
  — a negligible one-off each step but not free. If you optimize this
  path, aggregate the NaN flag into the existing grad-norm all-reduce.

## See also

- [SLURM preemption](slurm-preemption.md) — the other "stop cleanly"
  mechanism; both rely on the training loop polling a flag between
  steps.
- [GPU health](gpu-health.md) — coarser health check; run it at
  startup and after any NCCL failure.
- [Checkpointing § Auto-resume](../checkpointing/auto-resume.md#loading-a-specific-step) —
  how to roll back to an earlier checkpoint.
- [Hooks § `NaNStepContext`](../training/hooks.md#nanstepcontext): the
  hook every skipped step runs, and what it may change.
