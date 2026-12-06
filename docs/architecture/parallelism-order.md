# Parallelism Order

Parallelisms are applied in a strict order. The wrong order silently
produces wrong gradients or crashes at runtime with an unhelpful
error — it is *not* a case where PyTorch prints a clear message and
refuses. Get the order right.

The canonical source is
[`kempnerforge/distributed/parallel.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py)
(the module docstring and `build_parallel_model`). This page explains
*why* each step sits where it does.

## The five steps

```
1. Float8 Training                apply_float8         [optional]
2. Tensor Parallelism (TP)        apply_tensor_parallel
3. Expert Parallelism (EP)        apply_expert_parallel
4. Activation Checkpointing (AC)  apply_ac             [optional]
5. FSDP2                          apply_fsdp2
```

## Why this order

### 1 · Float8 first

`apply_float8` replaces `nn.Linear` with `Float8Linear` (torchao,
TENSORWISE recipe: E4M3 forward, E5M2 backward, master weights left
in their dtype, bf16, or fp32 with `fp32_master_weights`). It runs on
the meta-device model when TP is on, as torchtitan's converters do.
Order matters on each side:

- **Before TP**: the TP plan gives each `Float8Linear` it finds
  torchao's `Float8ColwiseParallel` or `Float8RowwiseParallel`, which
  cast the input to float8 before the all-gather. Converting after TP
  would replace the modules `parallelize_module` had already given
  their input and output hooks, and with the float8 all-gather on, wrap
  their sharded weights in torchao's float8 weight tensor.
  `apply_float8(model, tp=tp)` also checks each `Linear`'s shard on a
  rank rather than its whole weight (see
  [FP8 § Exclusion rules](../distributed/fp8.md#exclusion-rules)).
- **Before EP**: either order works, since the filter excludes the
  experts by FQN and EP touches nothing else.
- **Before FSDP**: with `enable_fsdp_float8_all_gather=True`, FSDP
  all-gathers the params already in float8 rather than bf16, halving
  communication volume. That only works if Float8 ran first. It is on
  by default without TP and off with it.

The filter function excludes any FQN containing `"experts"`,
`"shared_expert"`, or `"router"`. Routed experts use grouped GEMM (no
`Linear.forward`); the shared expert is a plain `Linear` call, excluded
with them by convention; routers have small output dims (often not a
multiple of 16, which `torch._scaled_mm` requires) and aren't
compute-bound. It also keeps any `Linear` with a dimension not
divisible by 16 in bf16, since `torch._scaled_mm` rejects it.

### 2 · Tensor Parallelism second

`apply_tensor_parallel` walks the model tree, finds the `Linear`
modules by name (e.g. `attention.q_proj`, `mlp.gate_proj`), and shards
them with `ColwiseParallel` / `RowwiseParallel` plans, or their float8
counterparts for a `Float8Linear`. It must see the modules before AC
and FSDP2 wrap them.

If FSDP2 or activation checkpointing have already run, those `Linear`
modules are no longer where the sharding plan expects them: they are
wrapped in `CheckpointWrapper` or owned by FSDP2's flat-parameter
machinery. `parallelize_module` silently skips entries it can't match.

TP also needs meta-device init: the full, unsharded parameter never has
to be allocated on any one GPU. `build_parallel_model` creates the model
under `with torch.device("meta"):`, applies TP, then materializes just
the local shards via `model.to_empty(device=...)`.

:::{danger}
Applying FSDP before TP yields a correct-looking run with **wrong gradients** — TP's plan matches zero modules, the model stays data-parallel only, and the loss curve looks fine.
:::

### 3 · Expert Parallelism third

`apply_expert_parallel` walks the MoE layers and partitions experts
across an `ep` sub-mesh. Each rank keeps `num_experts / ep_world_size`
experts; dispatch becomes all-to-all.

It runs **after** TP because TP on the attention projections is
orthogonal to how experts are partitioned, and because EP modifies the
routed `experts` ModuleList in place; TP's plan already skipped the
`mlp.*` names on MoE blocks (see the check in `_build_block_tp_plan`).
The Float8 filter has already excluded the experts by FQN (they use
`torch._grouped_mm`, not the Linear forward path).

### 4 · Activation Checkpointing before FSDP

`apply_ac` wraps every block in `layers` and `cross_attention_layers`
(mode `full`), whatever its class, or just the `Attention`,
`MoTAttention` and `CrossAttention` modules inside them (mode
`selective`, the balanced trade-off) in `CheckpointWrapper`. Mode
`none` is a no-op.

Under `full`, a block that holds an `MoEMLP` gets a wrapper whose
recompute takes the routers' `torch.topk` outputs from the forward
instead of computing them again, so it routes every token as the forward
did even where the GPU computes the scores a little differently, and
leaves the routers' `aux_loss`, `z_loss`, `expert_counts` and
`pending_counts` as the forward set them. Under `torch.compile` that
block runs eagerly, since the saved top-k outputs come from the eager
ops only and the recompute runs eagerly in any case. The recompute uses
the saved outputs up, so a forward's graph through such a block takes one
backward: a second one, after `backward(retain_graph=True)`, raises. The
training loop runs one.

AC must run **before** FSDP2. FSDP2 bucketizes parameters at the
`fully_shard` boundary; wrapping a layer in `CheckpointWrapper` *after*
FSDP has taken ownership of its parameters breaks the bucket layout and
the reduce-scatter that depends on it.

### 5 · FSDP2 last

`apply_fsdp2` calls `fully_shard(layer, mesh=dp_mesh, mp_policy=...)` on
each `TransformerBlock`, then once on the top-level model for the
remaining parameters (embedding, final norm, output head).

- Default mixed-precision policy: `param_dtype=bf16, reduce_dtype=fp32`
  (bf16 compute, fp32 gradient reduction).
- `reshard_after_forward=True` frees the all-gathered parameters after
  each forward pass (the default, with the smallest memory footprint).
  `False` keeps them gathered; pipeline stages use it to reuse them
  across microbatches. An integer `N` reshards them to groups of `N`
  ranks, a divisor of the `dp_shard` size, so the backward all-gather
  runs within a group.

**EP-MoE special case.** When a block contains MoE with `ep_world_size >
1`, FSDP2 wraps `layer.attention` and `layer.mlp` as separate units
instead of wrapping the whole block. Per-block wrapping would fire
`reduce_scatter` between EP's two backward `all_to_all` calls — a
deadlock where every rank waits on a peer that is waiting on it. The
per-sub-module split guarantees each FSDP reduce-scatter fires after
both EP all-to-alls complete.

## `build_parallel_model` in full

The whole sequence, from
[`kempnerforge/distributed/parallel.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py):

**TP path** (mesh contains a `"tp"` dim):
```
with torch.device("meta"): model = registry.get_model(...)(config)
if fp8:  apply_float8(model, tp=mesh["tp"].size())
apply_tensor_parallel(model, mesh)
apply_expert_parallel(model, mesh)
apply_ac(model, ac_mode)
apply_fsdp2(model, mesh, mp_policy)
model.to_empty(device=device)
model.init_weights_and_freqs()
model.to(dtype=param_dtype)
```

**Non-TP path:**
```
model = registry.get_model(...)(config).to(device, dtype=param_dtype)
if fp8:  apply_float8(model)
apply_expert_parallel(model, mesh)
apply_ac(model, ac_mode)
apply_fsdp2(model, mesh, mp_policy)
```

`torch.compile` wraps the final model when `compile_model=True`.

## Adding a new parallelism mode

If you are adding a sixth step, follow
[CONTRIBUTING § New parallelism mode](https://github.com/KempnerInstitute/KempnerForge/blob/main/CONTRIBUTING.md#new-parallelism-mode):
decide where it fits in the dependency chain above, extend
`build_parallel_model` with an explicit step, and add a distributed test
that exercises the new mode in combination with the adjacent ones.

## Quick reference: what goes wrong where

| You did | What happens |
|---------|--------------|
| FSDP before TP | TP finds no `nn.Linear` to shard; run "works" with wrong gradients |
| AC after FSDP | FSDP bucket boundaries break; reduce-scatter misfires |
| Float8 after FSDP | FSDP cannot all-gather in float8; comms revert to bf16 |
| Float8 after TP | The converted modules lose the TP hooks, and with the float8 all-gather on their sharded weights end up inside torchao's float8 weight tensor; the model builds, and its first forward fails, for example with `aten.mm.default got mixed torch.Tensor and DTensor` |
| FP8 + TP + PP | Rejected at config validation until FP8 with TP is tested on pipeline stages |
| MoE+EP with per-block FSDP wrap | Backward deadlock between EP all-to-all and FSDP reduce-scatter |
| MoE + Pipeline Parallelism | Rejected at config validation — data-dependent routing is incompatible with static stage splitting |

## Where to read next

- [Data flow](data-flow.md) — how a batch travels through the
  parallelized model at step time.
- [Reference § Parallelism recipes](../reference/index.md) — proven
  `(model, GPU count, parallelism)` combinations.
