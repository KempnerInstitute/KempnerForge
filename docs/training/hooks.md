# Hooks

The `TrainingHook` interface in
[`kempnerforge/training/hooks.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/hooks.py)
is the supported way to run custom logic during training without
forking the [training loop](training-loop.md).

## Interface

```python
from kempnerforge.training.hooks import TrainingHook, StepContext, NaNStepContext, HookRunner

class MyHook(TrainingHook):
    def on_train_begin(self, config): ...
    def on_step_end(self, ctx: StepContext): ...
    def on_nan_step(self, ctx: NaNStepContext): ...
    def on_eval_end(self, metrics: dict[str, float], step: int): ...
    def on_checkpoint_save(self, step: int, path: str): ...
    def on_train_end(self, step: int, tokens_seen: int): ...
```

`TrainingHook` is a concrete base class with empty method bodies —
subclass and override only what you need. The `HookRunner` dispatches
calls to a list of hooks; when the list is empty, each entry point
short-circuits on an `if not self.hooks: return` check, so an unused
runner costs one branch per call site.

## `StepContext`

Passed to `on_step_end`, every step that updates the model (a step
skipped for a NaN / Inf loss or gradient norm fires
[`on_nan_step`](#nanstepcontext) instead):

```python
@dataclass
class StepContext:
    step: int
    loss: float
    grad_norm: float
    lr: float
    tokens_seen: int
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
```

`loss` is the step's loss averaged over the data-parallel ranks, the
same value on every rank, and `lr` is the learning rate the step's
update used (with the default warmup, `0` at step 1). For
`schedule_free_adamw`, the optimizer applies its own warmup
(`schedule_free_warmup_steps`) inside `step()`, so `lr` shows the rate
before that warmup.

`model` and `optimizer` are the live references: you can read
parameter values, gradients and optimizer state. `on_step_end` fires
after the optimizer step and before the loop clears the gradients:

```python
optimizer.step()
step += 1
_apply_step_transitions(session, step)   # freeze stages and data phases due at step
_advance_lr_schedule(session)            # scheduler.step(), then the phase lr_scale
tracker.end_step(...)
hook_runner.on_step_end(StepContext(...))
optimizer.zero_grad()                    # grads cleared here, before eval and checkpointing
```

Each parameter's `p.grad` therefore holds the gradient the update
applied: accumulated over the step's micro-steps, averaged over the EP
group for a parameter every EP rank holds a copy of, and clipped to
`train.grad_clip_norm`. `grad_norm` is their norm before clipping, and
clipping scales every gradient by the same factor,
`min(1, grad_clip_norm / (grad_norm + 1e-6))`. A freeze stage due at
the new step has already run, so a parameter it froze still holds its
gradient but no longer requires grad. A step skipped for a NaN / Inf
loss or gradient norm fires `on_nan_step`, not `on_step_end`, and
clears its gradients before it does, so the next `on_step_end` sees
only the next step's gradients.

The schedule has already advanced when `on_step_end` runs, so a rate a
hook writes to `ctx.optimizer.param_groups[i]["lr"]` sets the next
update's rate, and the `scheduler.step()` after that update replaces it.
A resume does not keep such a rate: the first resumed step runs at the
rate the schedule gives it, and rank 0 warns with both rates (see
[Training loop § Optimizer and scheduler step](training-loop.md#optimizer-and-scheduler-step)).

### Gradients under FSDP2, TP, PP and EP

Under FSDP2 or tensor parallelism, `p.grad`, like `p`, is a DTensor
that holds this rank's shard. A reduction of it, such as
`p.grad.norm()`, stays partial: `.item()` on it reads this rank's
share, not the parameter's value. Call `full_tensor()` on the reduction
first, as the [example](#example-per-parameter-gradient-norms) does.
That call is a collective, so every rank must run the same hooks and
make the same calls in the same order, or the run hangs. Gate only the
logging on the rank, not the reduction. Reducing a statistic moves one
number, while `p.grad.full_tensor()` gathers the whole gradient on every
rank, on top of the step's gradients and optimizer state. Under
pipeline parallelism `ctx.model` is this rank's stage, so a hook sees
that stage's parameters only. Under expert parallelism a routed expert
parameter holds this rank's experts only, so its norm covers those
experts, not every expert.

## `NaNStepContext`

Passed to `on_nan_step`, every step skipped for a NaN / Inf loss or
gradient norm (see [NaN detection](../resilience/nan-detection.md)):

```python
@dataclass
class NaNStepContext:
    step: int
    consecutive_nans: int
    rollback_recommended: bool
    loss: float
    grad_norm: float
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
```

`step` is the number `StepContext.step` would have given the step, so
each step reaches one of the two hooks under its own number: with a NaN
in the second step, `on_step_end` gets 1, `on_nan_step` 2 and
`on_step_end` 3. The NaN detector's warning, its `state.nan_steps` and
the loop's stop message name the same step one lower, by the count of
steps done before it. `consecutive_nans` counts the skipped steps in a
row, this one included; a resumed run carries on the count its
checkpoint saved. `loss` and `grad_norm` are this rank's, as the step
body reported them, not averaged over the ranks as `StepContext.loss`
is: at least one of them is NaN / Inf on some rank, and when both are
finite here, the bad value came from another rank.

The hooks run once the loop has cleared the skipped step's gradients,
before anything else happens to the step:

```python
if not nan_detector.check_loss(result.loss, step, grad_norm=result.grad_norm):
    _route_balance(session, step_ran=False)
    optimizer.zero_grad()                    # p.grad is None from here on
    stop = nan_detector.rollback_recommended  # agreed over the ranks with rollbacks on
    hook_runner.on_nan_step(NaNStepContext(step=step + 1, ..., rollback_recommended=stop))
    if stop:
        ...                                  # roll back, or stop with no checkpoint
    step += 1
    _apply_step_transitions(session, step)
    _advance_lr_schedule(session)            # scheduler.step(), then the phase lr_scale
    ...                                      # the shutdown check
```

A hook therefore sees no gradients, the weights and optimizer state the
last update left, and the learning rate the skipped step would have
applied: the step counter, the schedule, the freeze stages and the data
phases have not moved yet. When `rollback_recommended` is True, the
loop stops as soon as the hooks return, with no checkpoint and without
counting the step, so `on_train_end` then gets `ctx.step - 1`. With a
rollback that `train.nan_max_rollbacks` allows left, it rolls back to an
earlier checkpoint instead, and the next `on_step_end` reports the step
after that checkpoint's (see
[NaN detection § Automatic rollback](../resilience/nan-detection.md#automatic-rollback)).
With rollbacks allowed, `rollback_recommended` is the value the ranks
agreed on, True on every rank when any rank's count reached the
threshold.

Every rank fires `on_nan_step` at the same step, a rank whose own loss
is finite included, since the NaN flag is reduced over the ranks. A
hook may run collectives there under the rule `on_step_end` follows:
every rank runs the same hooks and makes the same calls in the same
order.

With `train.nan_action = "raise"` no step is skipped: the check raises
on every rank first, and no `on_nan_step` runs.

### What the hook may change

The other events observe. `on_nan_step` is also the place to try a
recovery policy without forking the loop, since its context holds the
live model, optimizer and scheduler:

- Log, alert or record the event, for example why each step was
  skipped: this rank's `loss` or `grad_norm`, or another rank's.
- Change optimizer state, or hyperparameters the schedule does not set,
  such as zeroing AdamW's moments in place or lowering `weight_decay`.
- Change the weights in place, such as restoring a copy a hook kept at
  an earlier `on_step_end`. Each rank restores the shard, or under
  pipeline parallelism the stage, it holds. Under `schedule_free_adamw`
  each update rebuilds the weights from the optimizer's `z` and `x`
  state, so change those and then call `ctx.optimizer.train_params()`;
  a change to the weights alone lasts only until the next update.
- Lower the learning rate through the scheduler's base rates, and set
  each param group's `initial_lr` to its new base rate:

  ```python
  ctx.scheduler.base_lrs = [lr * 0.5 for lr in ctx.scheduler.base_lrs]
  for group, lr in zip(ctx.optimizer.param_groups, ctx.scheduler.base_lrs, strict=True):
      group["initial_lr"] = lr
  ```

  The schedule advances right after the hooks, so the next update
  already uses the lower rate, and a later checkpoint saves it with the
  scheduler's state. A resume sets each `initial_lr` to the restored
  base rate, and with `optimizer.muon_adam_lr` set, Muon's AdamW
  fallback takes its schedule's factor from the `initial_lr` of Muon's
  first param group. With the base rates cut alone, the fallback runs
  at the cut rate until a resume and at the full rate after it. With
  `initial_lr` set as well, it stays on `muon_adam_lr`'s schedule
  before and after a resume, so the cut lowers Muon's own groups only;
  without `muon_adam_lr` the fallback takes the cut with them. Setting
  `ctx.optimizer.param_groups[i]["lr"]` instead does not last:
  `scheduler.step()` rewrites it before the next update. With
  `optimizer.lr_multipliers` set, a resume after a cut also logs a
  warning that the restored peak rates differ from those the optimizer
  was built with. That is expected: the resumed run keeps the cut.

Every rank must make the same change, or the ranks' copies and shards
drift apart. A hook cannot keep the run going once
`rollback_recommended` is True, and it must not call `optimizer.step()`
or `scheduler.step()`: the loop steps the schedule once per step itself.
An automatic rollback loads the weights, the optimizer state and the
schedule its checkpoint saved, so it undoes what a hook changed after
that checkpoint.
A hook that raises ends the run with its error, as a hook in any other
event does, and the loop saves nothing on the way out.

## Lifecycle events

| Event | Fires at | What you get |
|-------|----------|--------------|
| `on_train_begin(config)` | Once, after setup, before the loop | Full `JobConfig` |
| `on_step_end(ctx)` | Every training step that updates the model, after metrics and before its gradients are cleared; not a NaN-skipped step | `StepContext` |
| `on_nan_step(ctx)` | Every step skipped for a NaN / Inf loss or gradient norm, after its gradients are cleared and before the loop stops or rolls back on `rollback_recommended`; never with `train.nan_action = "raise"` | `NaNStepContext` |
| `on_eval_end(metrics, step)` | After every eval round | `{"eval/loss": ..., "eval/perplexity": ...}` |
| `on_checkpoint_save(step, path)` | After a DCP checkpoint is written | `path` is `config.checkpoint.dir` |
| `on_train_end(step, tokens_seen)` | Once, after the loop exits (normal, shutdown or NaN stop) | Final counters |

Ordering at step boundaries:

```
… step body …
tracker.end_step(...)                   # metrics dispatched to WandB/TB
hook_runner.on_step_end(StepContext(...))
optimizer.zero_grad()                   # the step's gradients cleared
# MoE-specific metrics logged
# NCCL health / eval / profiler / checkpoint / shutdown
```

`on_step_end` fires **after** the metrics tracker — logging from a
hook into WandB happens on the same step number, not a step off. At
the end of a checkpoint-save step, the order is `on_step_end` first,
then `on_checkpoint_save`. A NaN-skipped step fires no metrics and no
`on_step_end`: its gradients are cleared, `on_nan_step` fires, and the
loop stops, rolls back or moves on to the next step (see
[`NaNStepContext`](#nanstepcontext)).

## Registering hooks

Hooks are created in-process, not from TOML:

```python
from kempnerforge.training import run_training
from kempnerforge.training.hooks import HookRunner

run_training(config, hooks=HookRunner([MyHook1(), MyHook2()]))
```

`scripts/train.py` calls `run_training(config)` with no hooks, so a
default run has none. Pass `hooks=` from your own launcher to register
them. A config-driven hook registry is not yet wired up.

## When to write a hook vs fork `train.py`

| Task | Hook or fork |
|------|--------------|
| Custom WandB logging (histograms, attention maps from eval) | **Hook** (`on_step_end`, `on_eval_end`) |
| External heartbeat / health ping | **Hook** (`on_step_end`) |
| Upload checkpoint to S3 after save | **Hook** (`on_checkpoint_save`) |
| Inspect gradients | **Hook** (`on_step_end`; `p.grad` holds the step's clipped gradients) |
| Alert on, or recover from, a NaN / Inf step (reset optimizer state, lower the LR) | **Hook** (`on_nan_step`) |
| Inject a custom optimizer step | **Fork** (no `on_pre_optimizer_step` event) |
| Change the loss function mid-run | **Fork** (`loss_fn` is closed over once at setup) |
| Custom learning-rate schedule not in the registry | Register a new scheduler, not a hook |

The guiding principle: hooks observe, they don't intervene, except
`on_nan_step`, where a recovery policy may change the optimizer, the
weights or the schedule (see
[What the hook may change](#what-the-hook-may-change)). Anything else
that needs to modify the step (not just log about it) belongs in a fork
or a new registry entry.

## Example: per-parameter gradient norms

```python
import wandb
from torch.distributed.tensor import DTensor

from kempnerforge.training.hooks import StepContext, TrainingHook


class GradNormHook(TrainingHook):
    """Log each parameter's gradient norm every ``interval`` steps."""

    def __init__(self, interval: int = 100) -> None:
        self.interval = interval

    def on_step_end(self, ctx: StepContext) -> None:
        if ctx.step % self.interval != 0:
            return
        norms = {}
        for name, p in ctx.model.named_parameters():
            if p.grad is not None:
                norm = p.grad.norm()
                if isinstance(norm, DTensor):
                    norm = norm.full_tensor()
                norms[f"grad_norm/{name}"] = norm.item()
        if wandb.run is not None:
            wandb.log(norms, step=ctx.step)
```

Every rank computes the norms, and only rank 0, which holds the WandB
run, logs them. Under pipeline parallelism those are the first stage's
parameters, and under expert parallelism the routed experts are rank
0's own, which every EP rank names by local index. They are norms of
the clipped gradients: on a step whose `ctx.grad_norm` is above
`train.grad_clip_norm`, divide each by the clipping factor above to get
its norm before clipping.

## See also

- [Training loop § Metrics and hooks](training-loop.md#metrics-and-hooks)
  — exact ordering of `tracker.end_step`, `hook_runner.on_step_end` and
  `optimizer.zero_grad()`.
- [Metrics and profiling](../metrics-and-profiling/index.md) —
  `MetricsTracker`, the out-of-the-box logger your hook complements.
- [Evaluation § In-loop](evaluation.md#in-loop-evaluation) — where
  `on_eval_end` fires.
- [Checkpointing](../checkpointing/index.md) — where
  `on_checkpoint_save` fires.
- [NaN detection](../resilience/nan-detection.md): when a step is
  skipped, where `on_nan_step` fires, and the stop or rollback on
  `rollback_recommended`.
