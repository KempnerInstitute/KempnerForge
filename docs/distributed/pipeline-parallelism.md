# Pipeline parallelism

Pipeline parallelism (PP) splits the Transformer across stages so each
rank in the `pp` mesh dimension holds a contiguous chunk of layers —
plus the embedding on stage 0 and the final norm + output head on the
last stage. Activations flow forward through the pipeline in
microbatches; `torch.distributed.pipelining` handles the schedule.

Entry points, all in
[`kempnerforge/distributed/pipeline_parallel.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/pipeline_parallel.py):

- `compute_layer_assignment(n_layers, pp_size)` — list of
  `(start, end)` tuples, one per stage.
- `build_stage_module(config, pp_rank, pp_size)` — instantiates a
  `PipelineStageModule` with only the params for this rank.
- `build_stage_group(device_mesh)`: the process group of this rank's
  stage, which checkpointing uses (see [Checkpointing](#checkpointing)).
- `build_pipeline_stage(stage_module, ...)` — wraps it in
  `torch.distributed.pipelining.PipelineStage`.
- `check_stage_ids(batch, seq_len, doc_ids, attention_group_ids)`:
  refuses ids a stage cannot build its attention mask from (see
  [Training step under PP](#training-step-under-pp)).
- `build_pipeline_schedule(stage, n_microbatches, loss_fn, schedule)`
  — creates `Schedule1F1B`, `ScheduleGPipe`, or
  `ScheduleInterleaved1F1B`.

## Stage layout

Given `n_layers` and `pp_size`,
`compute_layer_assignment` distributes layers evenly. Remainder layers
go to the **earlier** stages:

```python
base = n_layers // pp_size
remainder = n_layers % pp_size
# stage i gets base + 1 layers if i < remainder else base
```

For Llama-3 70B (80 layers) with `pp=4`: stages 0-3 each get 20
layers. For Llama-3 8B (32 layers) with `pp=3`: stage 0 and 1 get
11 each, stage 2 gets 10.

### What each stage holds

| Stage | Token embed | Transformer blocks | Final norm | Output head |
|-------|:-----------:|:------------------:|:----------:|:-----------:|
| 0 (first) | yes | `layers[0:k]` | no | no |
| middle | no | `layers[k:m]` | no | no |
| N-1 (last) | no | `layers[m:n_layers]` | yes | yes |

The layer keys in `PipelineStageModule.layers` match the full
`Transformer` — stage 1 has keys `"11", "12", ..."21"`, not
`"0", "1", ...`. Each stage saves only its own `pp{N}/` subdirectory,
and the checkpoint records the degree, so a stage checkpoint resumes
only at the `pp` it was saved with; any other `pp` is refused with an
error that names both. The full model's names also let each stage
load its own layers and their optimizer state from a checkpoint saved
without PP, so a run can move onto PP and keep its optimizer moments
(see
[Resharding § PP](../checkpointing/resharding.md#pp-the-one-special-case),
which also shows how to move weights to another `pp`).

## Application order with PP

The non-PP path goes through `build_parallel_model`. PP has its own
path in `training/entry.py::build_model`:

```python
# PP + TP
with torch.device("meta"):
    stage_mod = build_stage_module(config.model, pp_rank, pp_size)
model = stage_mod
if tc.is_fp8:
    apply_float8(model, tp=device_mesh["tp"].size())
apply_tensor_parallel(model, device_mesh)
apply_ac(model, tc.activation_checkpointing)
apply_fsdp2(model, device_mesh, mp_policy=mp_policy)
model.to_empty(device=device)
agree_across_ranks(error, "Pipeline stage build", device=device)
model.init_weights_and_freqs()

# PP without TP
stage_mod = build_stage_module(config.model, pp_rank, pp_size)
model = stage_mod.to(device=device, dtype=tc.param_dtype)
if tc.is_fp8:
    apply_float8(model)
apply_ac(model, tc.activation_checkpointing)
apply_fsdp2(model, device_mesh, mp_policy=mp_policy)
agree_across_ranks(error, "Pipeline stage build", device=device)
```

With FP8, a stage under TP converts to float8 before its TP plan, with
the TP degree, so the plan gives its projections torchao's float8 styles
and the FSDP2 float8 all-gather stays off; a stage without TP converts
once it is on the device, with that all-gather on (see
[FP8 § Under tensor parallelism](fp8.md#under-tensor-parallelism)).
Every stage must convert some `Linear`, which config validation checks
(see
[Validation rules § FP8 pipeline stages](../configuration/validation-rules.md#fp8-pipeline-stages)).

Every rank agrees on its stage's build before any goes on
(`agree_across_ranks`): a stage whose build raises, on its own ranks,
makes every other rank raise a `RuntimeError` naming them, instead of
leaving them to wait for it in the schedule; a rank whose build raised
logs its error before the agreement. The agreement is one all-reduce
over the default process group, of a flag per rank on the rank's
device, in every pipeline build, with or without FP8; a build without
pipeline stages runs none. Under TP, no step of the stage build before
the agreement communicates: the stage is built on the meta device and
then given storage, and its weights are initialized only after the
agreement, since on a CUDA mesh DTensor's first random op broadcasts
rank 0's RNG state over the default process group, which a rank whose
build had raised would not join.

With `train.compile_model` (the default), `build_model` then compiles
the stage in place with `model.compile()`, so it stays the FSDP2 module
the schedule looks for (see [FSDP2 interaction](#fsdp2-interaction)).
After that, `build_pipeline_stage` wraps the model in a
`PipelineStage` (using a zero-filled example input for shape
inference — token IDs on stage 0, hidden states elsewhere), and
`build_pipeline_schedule` picks the 1F1B / GPipe / interleaved
schedule.

## Schedules

`pp_schedule` is a `DistributedConfig` enum with three values:

| Value | Class | Behavior |
|-------|-------|----------|
| `"1f1b"` (default) | `Schedule1F1B` | Warmup fills the pipe with `pp_size` forwards, then alternates `1F, 1B, 1F, 1B, ...` — steady-state memory is `pp_size` activations, same as GPipe but lower peak |
| `"gpipe"` | `ScheduleGPipe` | All forwards first, then all backwards — simpler, higher peak activation memory |
| `"interleaved_1f1b"` | `ScheduleInterleaved1F1B` | Virtual pipeline stages: each rank holds **multiple** non-contiguous chunks. Reduces pipeline bubble at the cost of extra communication |

Interleaved 1F1B requires passing a list of stages to
`build_pipeline_schedule` — the builder currently raises if you pass
a single stage:

```python
if schedule == "interleaved_1f1b":
    if not isinstance(stage, (list, tuple)):
        raise ValueError(
            "interleaved_1f1b schedule requires a list of PipelineStage objects"
        )
```

The virtual-stage construction isn't wired through the rest of
`train.py` yet — if you want interleaved, you have to build stage
list manually. 1F1B is the default for shipped configs.

## `n_microbatches`

`build_pipeline_schedule` takes `n_microbatches=tc.grad_accum_steps`
— gradient accumulation and PP microbatches are the same number.
Every value in a step's `grad_accum_steps` corresponds to one
microbatch entering the pipeline. That is why `train.global_batch_size`,
which derives `grad_accum_steps` from the data-parallel size, is
refused with `pp > 1`: set `grad_accum_steps` itself.

**Constraint**: `n_microbatches >= pp_size` for 1F1B to fill the
pipeline. With `n_microbatches = pp_size`, there is no steady-state
phase (only warmup and drain) and the bubble overhead is maximal;
`2x` or `4x` is the practical range for amortizing the bubble.

## Training step under PP

The PP branch in
[`training/loop.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/loop.py)
looks very different from the non-PP step:

```python
full_input  = torch.cat(input_ids_list, dim=0)    # concat microbatches
full_labels = torch.cat(labels_list, dim=0)

if is_first:
    pp_schedule.step(full_input, target=full_labels, losses=pp_losses)
elif is_last:
    pp_schedule.step(target=full_labels, losses=pp_losses)
else:
    pp_schedule.step()

# Loss lives only on the last stage
avg_loss = sum(l.item() for l in pp_losses) / len(pp_losses) if is_last else 0.0

grad_norm = clip_grad_norm_(model, tc.grad_clip_norm, pp_group=pp_group)

# Broadcast the loss to every PP stage for consistent logging
loss_tensor = torch.tensor([avg_loss], device=device)
dist.broadcast(loss_tensor, group_src=pp_size - 1, group=pp_group)
```

`schedule.step()` handles forward, backward, and gradient accumulation
across all microbatches internally. The training loop skips
`maybe_no_sync`, `loss_fn`, and the manual microbatch loop — the
schedule owns all of that. See
[Training loop § PP step](../training/training-loop.md).

A packed batch's `doc_ids`, and its `attention_group_ids` when a
collator emits them, go to `schedule.step()` on every stage as keyword
arguments. The schedule splits them into microbatches with the tokens
and hands each stage its rows, and each stage builds its own attention
mask from them and from `model.sliding_window`, as `Transformer.forward`
does. They never travel between
stages as activations: `PipelineStage` makes every tensor it receives
require grad, which an integer tensor cannot.

Before the schedule starts, every stage checks the step's ids with
`check_stage_ids`, the check a stage's forward makes: group ids must be
int64, and each tensor must be shaped like the tokens. A stage after
the first reaches its forward only once the previous stage's
activations arrive, so ids that only the forward refused would fail the
first stage at once and leave the others waiting in their receive until
the process-group timeout (`distributed.nccl_timeout_sec`, 1800 s by
default). The stages of one pipeline load the same batch, so each of
them refuses it at once. The ranks do not agree on a verdict across
data-parallel replicas, so ids malformed in only some replicas' batches
still leave the other replicas waiting until the timeout.

The clip passes `pp_group`, so the squared stage norms are summed over
the stages and every stage scales by the whole model's coefficient.
Each stage then returns the same `grad_norm`, and only the loss needs
the broadcast. See
[Gradient utilities § Under pipeline parallelism](../training/gradient-utilities.md#under-pipeline-parallelism).

## FSDP2 interaction

With a data-parallel dimension, `build_model` wraps each stage with
`apply_fsdp2(stage_mod, device_mesh, mp_policy=mp_policy,
reshard_after_forward=False)`.

The schedule sends every microbatch of a step through each stage. With
FSDP2's default, `True`, a unit reshards after every microbatch's
forward, so the backward or forward that follows all-gathers its
parameters again. With `False` it stays gathered after each forward, so
the next forward or backward through it does not all-gather again. The
`PipelineStage` the schedule runs, which treats a stage module that is
an `FSDPModule` as FSDP, also turns resharding off for each
microbatch's backward and reshards the module once, after the last
one, so the stage is all-gathered once per step. The cost is memory: a
unit holds its unsharded parameters, in the param dtype, from its first
forward until that reshard.

When the stage reduce-scatters its gradients depends on
`train.grad_reduce_dtype` (see
[FSDP2 § Gradient reduce dtype](fsdp2.md#gradient-reduce-dtype)):

- `"fp32"`, the default: the stage is a `PipelineStage`, which also
  turns FSDP2's gradient sync off for each microbatch's backward and
  reduce-scatters once, after the last one. Until then a unit holds its
  unsharded gradients, accumulated in fp32 from its first backward:
  about 4 bytes per stage parameter on each rank.
- `"bf16"`: `build_pipeline_stage` builds a `_ReduceEachMicrobatchStage`
  instead, which leaves the sync on for each microbatch's backward.
  FSDP2 reduce-scatters that microbatch's gradients in bf16 and adds
  them into the sharded gradient, in `master_dtype`, so the stage
  reduce-scatters once per microbatch and keeps no unsharded gradient
  from one backward to the next, only its 1/`dp_shard` share.

A compiled stage (`train.compile_model`) takes the same path as an
eager one, with either dtype: `build_model` compiles it in place with
`Module.compile`, so the schedule still holds the FSDP2 module. Wrapped
by `torch.compile` instead, the stage would reach the schedule as an
`OptimizedModule`, which it does not treat as FSDP, and FSDP2 would
reduce-scatter and reshard it after every microbatch's backward, with
either dtype.

The training loop evaluates inside `evaluation_point(optimizer, model)`,
which reshards every unit around the schedule-free swap, so a unit left
gathered by an eval forward does not hand the averaged weights `x` to
the next training step. See [FSDP2](fsdp2.md), the
**`reshard_after_forward`** section.

## Checkpointing

Each stage saves a complete DCP checkpoint of its own into its own
subdirectory (`checkpoints/step_N/pp0/`, `pp1/`, …), each with its own
`.metadata`. DCP coordinates that save over the ranks that share the
stage's parameters: every rank at the same `pp` coordinate, whatever
the other mesh dimensions are, and the rank alone under pure PP.
`build_checkpoint_manager` (in `training/entry.py`) gets the group
from `build_stage_group(device_mesh)`. `torch.distributed.new_group`
is collective over the default group, so every rank creates every
stage's group, in stage order, and keeps the one that holds it. See
[Checkpointing](../checkpointing/index.md).

## Config

```toml
[distributed]
pp = 4                                    # pipeline stages
pp_schedule = "1f1b"                      # "1f1b", "gpipe", "interleaved_1f1b"

[train]
grad_accum_steps = 16                     # = n_microbatches; must be >= pp
```

Validation checks (from
[`DistributedConfig`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/distributed.py)
and [JobConfig](../configuration/validation-rules.md)):

- `pp_size <= n_layers` — enforced in `compute_layer_assignment`.
- `pp > 1` is incompatible with `tie_embeddings=True` — the tied
  weights live on both stage 0 and the last stage, which PP can't
  reconcile. See [Tie embeddings vs pipeline parallel](../configuration/validation-rules.md#tie-embeddings-vs-pipeline-parallel).
- `pp > 1` with MoE (`moe.num_experts > 0`) is rejected by
  `JobConfig.validate`: MoE routing is data-dependent and incompatible
  with pipeline stage splitting, so use FSDP, TP, or EP for MoE models
  (FSDP alone for a VLM arch that runs neither TP nor EP, such as MoT or a
  plugin's arch that has turned neither on).
  See [Validation rules](../configuration/validation-rules.md) (the
  **MoE + PP** section).

## Example: `70b_32gpu_tp4_pp4.toml`

```
dp_shard=2, tp=4, pp=4
n_layers=80, grad_accum_steps=4

mesh: ("pp", "dp_shard", "tp") → (4, 2, 4)
```

- `pp=4` splits 80 layers into `[0:20]`, `[20:40]`, `[40:60]`,
  `[60:80]`.
- `tp=4` shards each stage's Linears within a single node.
- `dp_shard=2` doubles the throughput by splitting the batch
  across two pipeline replicas.
- `grad_accum_steps=4` → 4 microbatches per step. With `pp=4`, that
  exactly fills the 1F1B pipeline (no steady-state phase) — the
  minimum allowed. Bumping to `8` or `16` would amortize the bubble
  further at the cost of extra activation memory.

See [Parallelism recipes § 70B](../reference/parallelism-recipes.md).

## See also

- [Device mesh](device-mesh.md) — see the 70B TP+PP+FSDP example for
  how the `pp` sub-mesh is extracted.
- [FSDP2](fsdp2.md) — the **`reshard_after_forward`** section
  covers why PP sets it to `False`.
- [Training loop § PP step](../training/training-loop.md) — the
  `schedule.step()` path.
- [Checkpointing](../checkpointing/index.md) — per-stage DCP shards.
- [Validation rules](../configuration/validation-rules.md) (see
  **MoE + PP**) — MoE / PP compatibility constraint.
- [Parallelism recipes](../reference/parallelism-recipes.md) —
  which model sizes need PP.
