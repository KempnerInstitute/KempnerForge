# Hooks

The `TrainingHook` interface in
[`kempnerforge/training/hooks.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/hooks.py)
is the supported way to run custom logic during training without
forking the [training loop](training-loop.md).

## Interface

```python
from kempnerforge.training.hooks import TrainingHook, StepContext, HookRunner

class MyHook(TrainingHook):
    def on_train_begin(self, config): ...
    def on_step_end(self, ctx: StepContext): ...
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
skipped for a NaN / Inf loss fires no hooks):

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
loss fires no hook and clears its gradients itself, so the next
`on_step_end` sees only the next step's gradients.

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

## Lifecycle events

| Event | Fires at | What you get |
|-------|----------|--------------|
| `on_train_begin(config)` | Once, after setup, before the loop | Full `JobConfig` |
| `on_step_end(ctx)` | Every training step that updates the model, after metrics and before its gradients are cleared; not a NaN-skipped step | `StepContext` |
| `on_eval_end(metrics, step)` | After every eval round | `{"eval/loss": ..., "eval/perplexity": ...}` |
| `on_checkpoint_save(step, path)` | After a DCP checkpoint is written | `path` is `config.checkpoint.dir` |
| `on_train_end(step, tokens_seen)` | Once, after the loop exits (normal or shutdown) | Final counters |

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
then `on_checkpoint_save`.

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
| Inject a custom optimizer step | **Fork** (no `on_pre_optimizer_step` event) |
| Change the loss function mid-run | **Fork** (`loss_fn` is closed over once at setup) |
| Custom learning-rate schedule not in the registry | Register a new scheduler, not a hook |

The guiding principle: hooks observe, they don't intervene. Anything
that needs to modify the step (not just log about it) belongs in a
fork or a new registry entry.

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
[`examples/custom_hook.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/examples/custom_hook.py)
has a hook like this one, one that tracks weight norms and gradient
signal-to-noise ratios, and two more.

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
