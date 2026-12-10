# Expert parallelism

Expert parallelism (EP) partitions MoE experts across an EP process
group — each rank holds `num_experts / ep` experts and tokens are
shuffled between ranks by all-to-all so every token reaches its
assigned expert. With `ep=1` (the default), experts are replicated on
every rank and EP is a no-op.

Entry points:

- [`apply_expert_parallel(model, device_mesh)`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/expert_parallel.py)
  — prunes each `MoEMLP` to the local expert slice and stores EP
  metadata (`ep_group`, `ep_mesh`, `ep_world_size`, `local_expert_start`,
  `num_local_experts`).
- `ep_dispatch_and_compute(x, weights, indices, moe, ...)` — runs
  inside `MoEMLP.forward()` when `ep_world_size > 1` and implements the
  all-to-all dispatch / local compute / all-to-all combine.

## When EP kicks in

```python
# kempnerforge/model/moe.py, MoEMLP.forward
if self.ep_world_size > 1:
    output = ep_dispatch_and_compute(
        x, weights, indices, self,
        self.ep_group, self.local_expert_start,
        self.num_local_experts, self.ep_world_size,
        gradient_scale=self.gradient_scale,
    )
```

With `ep=1`, `ep_world_size` stays at 1 (the default set in
`MoEMLP.__init__`) and the forward path runs experts locally. With
`ep>1`, `apply_expert_parallel` bumps `ep_world_size` to the EP mesh
size and populates the other metadata.

## Dispatch / combine flow

`ep_dispatch_and_compute` is a seven-step sequence:

| # | Step | What it does |
|---|------|--------------|
| 1 | Expand | `(num_tokens, top_k)` → flat `(num_tokens · top_k,)` list of `(token_id, expert_id, weight)` entries |
| 2 | Sort | Stable-sort entries by target EP rank so same-destination tokens are contiguous |
| 3 | Exchange counts | `dist.all_to_all_single` on `send_counts` → every rank learns `recv_counts` |
| 4 | Dispatch | `_AllToAll` sends `x_sorted` to expert-owning ranks; a second all-to-all ships the expert IDs |
| 5 | Local compute | Grouped GEMM over received tokens (sorted by local expert) when `torch._grouped_mm` is available; fallback is per-expert masked forward |
| 6 | Combine | Reverse all-to-all sends processed tokens back to the originating ranks |
| 7 | Weighted sum | `scatter_add_` combines the `top_k` expert outputs per token with their router weights |

The dispatch all-to-all is wrapped in
[`_AllToAll`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/expert_parallel.py)
— a custom `torch.autograd.Function` whose backward is the same
all-to-all with send/recv counts swapped. That's what makes the
forward path differentiable.

## Unused-expert kludge

FSDP2's reduce-scatter fires only after every parameter in a unit has
accumulated a gradient. With the grouped GEMM every local expert's
weight enters the kernel even when its token group is empty, so
gradients (zeros) exist for all of them. The one exception is a rank
that receives **no tokens at all** in a step: the grouped GEMM
short-circuits and the local expert parameters never enter the graph.
`ep_dispatch_and_compute` then adds a zero-valued sum of those
parameters into the output so their `AccumulateGrad` hooks still fire:

```python
if sorted_recv.shape[0] == 0:
    local_output = local_output + sum(p.sum() for p in params) * 0
```

The sequential fallback (fp32) keeps its per-expert version of the
same trick.

A similar zero-contribution handles the
case where the dispatch all-to-all would otherwise have no gradient
edge back from `local_output` to `received_tokens` (which would
cause the backward all-to-all to be skipped on one side —
positional mismatch in NCCL → deadlock).

## Apply step

[`apply_expert_parallel`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/expert_parallel.py):

```python
for module in model.modules():
    if not isinstance(module, MoEMLP):
        continue
    assert num_experts % ep_size == 0
    start = ep_rank * (num_experts // ep_size)
    end   = start + (num_experts // ep_size)
    if module.packed_experts:
        # replace Parameter with sliced view (can't resize in place)
        module.up_w   = Parameter(module.up_w.data[start:end].clone())
        module.down_w = Parameter(module.down_w.data[start:end].clone())
        ...
    else:
        module.experts = ModuleList([module.experts[i] for i in range(start, end)])
    module.ep_world_size = ep_size
    module.ep_group = ep_group
    module.ep_mesh = ep_mesh
    module.local_expert_start = start
    module.num_local_experts = num_experts // ep_size
```

The router (`moe.router`) is **not** sharded — every rank keeps the
full router weights so it can make the routing decision locally
before dispatch. The shared experts (`moe.shared_expert`, one MLP
`moe.shared_experts` times the expert width) are also kept whole on
every EP rank.

## Initialization

Without tensor parallelism, `build_parallel_model` builds and
initializes the whole model before the apply step, so each EP rank keeps
its slice of one draw. Under tensor parallelism the model is built on
the meta device and initialized after the apply step, when each rank
holds only its own experts. `init_weights` then draws every expert of
the layer, in order, and keeps the rank's own, the others going to a
spare tensor shaped like them. The EP ranks start with different
experts, and the routers, shared experts and every other weight start
equal on every rank. Unpacked experts, and every weight drawn after
them, get the values of the same build without EP. See
[Model § Weight initialization](../architecture/model.md#weight-initialization)
for what packed experts, and the weights drawn after them, get on a GPU
and on a CPU mesh.

## Checkpoints

After the apply step every EP rank numbers its unpacked experts from 0
and holds its own rows of each packed weight, so each rank's state dict
names and shapes its experts as if they were the layer's only ones.
DCP writes one copy of each name and offset, so saving those state
dicts as they are would keep one rank's experts in place of all of
them ([#202](https://github.com/KempnerInstitute/KempnerForge/issues/202)).
`CheckpointManager` instead saves and loads through
[`ExpertLayout`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/checkpoint/expert_layout.py),
which places each rank's experts among all `num_experts`:

- **Unpacked experts** take their global index. With 8 experts and
  `ep=2`, rank 1's `experts.0` is saved as `experts.4`, with its
  optimizer state. Each optimizer param group lists every rank's
  experts, so the saved list is the same whichever rank writes it.
- **Packed weights** (`up_w`, `down_w`, `gate_w`) and their optimizer
  state are presented as a DTensor of all `num_experts` rows over the
  FSDP mesh and `ep`: `ep` splits the rows, and FSDP shards each EP
  rank's block of them. That is how FSDP2 lays out a parameter that
  tensor parallelism shards on the same dimension, with FSDP's
  `Shard(0)` becoming `_StridedShard(0, split_factor=ep)`.

Packed weights that FSDP shards need torch 2.10 or newer for this:
joining the EP mesh to FSDP's uses `DeviceMesh._get_root_mesh`, which
arrived in 2.10. The torch floor in `pyproject.toml` is 2.12, so every
supported install has it; on an older torch a save or load of such a
layer raises and names the version it needs. Unpacked experts need no
particular torch version.

The presented tensors are views of each rank's own, so a save copies,
gathers and sends nothing more than DCP writes, and each expert is
written once, by a rank that holds it. The checkpoint is the one an
`ep=1` run writes, with the same names and one tensor of `num_experts`
rows per packed weight, so DCP reshards it like any other parameter:
it loads at any `ep` that divides `num_experts`, under FSDP, HSDP or
TP, and [`dcp-to-hf`](../checkpointing/hf-conversion.md) exports every
expert. An `ep=1` checkpoint loads into an EP run the same way, each
rank taking its own experts.

Every EP rank also holds a copy of each weight outside the routed
experts. The training step keeps the copies bitwise equal (see
[Gradients and clipping](#gradients-and-clipping)), but a loop that
steps the model without `clip_grads` can let them differ in the last
bits, and DCP writes each chunk that several ranks hold from one of
them, by default the one with the least to write so far, which could
then join chunks of different copies into one tensor. An EP save
writes each such chunk from its lowest rank instead, so the checkpoint
holds EP rank 0's copy whole, and a resume gives every EP rank that
copy. The
lowest rank also writes every other chunk that several ranks share:
under HSDP (`dp_replicate > 1`) replica 0 writes all of them, and
under TP, which leaves the MoE layers whole, `tp` rank 0 writes every
routed expert. The bytes written are the same as with DCP's default,
but fewer ranks write them, so a save can take longer on those
layouts.

A checkpoint saved with `ep>1` before this layout holds
`num_experts / ep` experts per layer, one rank's, under every rank's
names; the other experts' weights were never written. A load,
`dcp-to-hf`, `scripts/generate.py` and the lmms-eval adapter in
`examples/vlm` refuse it with an error that says how many experts it
holds, instead of giving every rank one rank's experts or failing on a
missing key.

Do not resume an EP checkpoint saved this way with an older
KempnerForge at `ep>1`: it loads an unpacked checkpoint without error
but gives every EP rank the first rank's experts, and it fails on a
packed one. An older version loads such a checkpoint correctly at
`ep=1`.

## Composition with other parallelisms

EP runs after TP and before FSDP2 — see
[Parallelism order](../architecture/parallelism-order.md).

- **EP + TP**: TP shards attention q/k/v/o, and the MLPs of dense
  layers, along the `tp` mesh dim. EP shards the routed experts along
  `ep`. The TP plan leaves an MoE layer's whole `mlp` alone, so its
  router and shared expert stay replicated on every TP rank. Dense TP
  layers are untouched by `apply_expert_parallel`. The model is
  initialized after both (see [Initialization](#initialization)).
- **EP + FSDP2**: FSDP2 wraps the MoE layer's `attention` and `mlp`
  **separately** (per-sub-module wrapping) rather than the whole
  block — see [FSDP2 § EP-MoE](fsdp2.md#ep-moe-per-sub-module-wrapping).
  Per-block wrapping would cause FSDP2's reduce-scatter to fire
  between the two EP all-to-alls in backward, deadlocking.
- **EP + FP8**: expert Linears are excluded from the Float8 pass
  (`"experts" in fqn → False` in the filter). The grouped GEMM path
  (`torch._grouped_mm`) doesn't go through `Float8Linear.forward`, so
  FP8 applied there is ineffective and adds surprise failures.
  See [FP8 § Exclusion rules](fp8.md#exclusion-rules).
- **EP + VLM**: `JobConfig.validate` rejects `ep > 1` for a VLM arch
  whose config class does not turn on `supports_expert_parallel`, which
  is off for a class derived directly from `VLMConfig` until it overrides
  it, so an arch a plugin registers that way runs EP only once its author
  turns it on; a subclass of an in-tree config class inherits that class's
  answer. `joint_decoder` and `cross_attention` turn it on. It stays off for
  `vlm.arch = "mot"`, whose blocks the per-sub-module wrap above cannot
  take (it expects `layer.attention` and `layer.mlp`, and `MoTBlock` has
  `attn` and per-modality experts), and for `vlm.arch = "moma"`, whose
  per-modality expert groups are not `MoEMLP`s, so `apply_expert_parallel`
  would leave every expert on every rank. See
  [Validation rules § Expert parallel](../configuration/validation-rules.md#expert-parallel).

## Config

```toml
[distributed]
ep = 2                           # expert parallelism degree

[model.moe]
num_experts = 8                  # global expert count
top_k = 2                        # experts per token
shared_experts = 1               # optional always-on expert
packed_experts = false           # grouped GEMM with packed weights (opt-in)
gradient_scale = false           # per-expert gradient normalization (opt-in)
```

`moe.num_experts % ep == 0` is checked at apply time. The parallelism
arithmetic (see [DistributedConfig](../configuration/config-sections.md))
requires `dp_replicate · dp_shard · tp · pp · cp · ep == world_size`.

## Example: `moe_ep_32gpu.toml`

```
dp_shard=4, tp=4, ep=2, pp=1
moe.num_experts=8, moe.top_k=2

mesh: ("dp_shard", "ep", "tp") → (4, 2, 4)
```

- Each EP group (size 2) splits the 8 experts as `experts 0-3` on
  rank 0 and `experts 4-7` on rank 1.
- Within each EP group, TP shards the attention projections along
  `tp=4`; the TP plan leaves the MoE layers whole, so their experts
  are replicated over `tp`.
- FSDP shards the remaining params across the `dp_shard=4` axis with
  per-sub-module wrapping.

Benchmark and reproducer: [Benchmarks § MoE Expert
Parallelism](../reference/benchmarks.md#moe-expert-parallelism).

## Gradients and clipping

The ranks of an EP group differ only in `ep`, so they share a DP rank
and read the same batch: `ep` splits the experts, not the data. The
global batch, and the tokens counted per step, are those of the DP
dimensions alone, as without EP.

Each local expert therefore receives every token routed to it once
from each rank of its EP group, and its weight gradient sums the
gradients of `ep` ranks' losses, while FSDP2 averages over the DP mesh
only. `ep_dispatch_and_compute` divides the gradient that enters the
local expert compute by `ep` and multiplies the gradient it hands back
to the tokens by `ep`. The routed-expert gradients are then the mean
over the EP group, equal to one process's on the same batch, and every
other gradient is unchanged. Both factors are exact when `ep` is a
power of two. For other sizes the gradient handed back to the tokens,
which reaches every parameter outside the routed experts, takes two
extra roundings, which shows in bf16.

The routers, the shared experts and every parameter outside the MoE
layers have a copy on each EP rank. FSDP2 reduces their gradients over
the DP mesh only, and on GPU the EP ranks' backward passes can round
them differently, so stepped as they are the copies drift apart.
`clip_grads`, which every step body calls after the backward, therefore
first gives every EP rank the EP group's mean of those gradients
(`average_non_expert_grads_` in
[`kempnerforge/distributed/expert_parallel.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/expert_parallel.py)):
one all-reduce over the EP group per gradient dtype, of each rank's
FSDP shards. `clip_grad_norm_` then sums the routed experts' squared
norms over the EP group and averages the copies', and every EP rank
clips by the whole model's norm with the same coefficient; see
[Gradient utilities § Under expert parallelism](../training/gradient-utilities.md#under-expert-parallelism).
The copies are equal at initialization and after a load, so with the
same gradients they take the same optimizer step and stay bitwise
equal. Without EP, `average_non_expert_grads_` does nothing and
communicates nothing.

## Gradient scaling (optional)

When `moe.gradient_scale = true`, the output of each local expert is
multiplied by `avg_tokens / tokens_for_this_expert` so high-traffic
experts don't dominate the gradient. The scaling happens on
`local_output` before the combine all-to-all, so the adjusted
gradient flows back through the dispatch all-to-all to the router
and expert params correctly. Disabled by default — it changes
gradient magnitudes and should be validated against a baseline run
before flipping on.

`avg_tokens` is the average load over all `num_experts` experts, as in
`MoEMLP._local_forward`, and as there the scale applies in training
mode only, whether or not gradients are on. A local expert receives a
copy of its tokens from each EP rank, so in those units the average is
`num_tokens · top_k / num_local_experts`, and EP leaves the scale, and
with it the forward pass, unchanged.

## See also

- [MoE overview](../moe/index.md) — architecture, routers, auxiliary
  losses. This distributed/ page is the canonical EP reference; the
  MoE pages link here.
- [FSDP2 § EP-MoE](fsdp2.md#ep-moe-per-sub-module-wrapping) — the
  per-sub-module wrapping pattern.
- [FP8 § Exclusion rules](fp8.md#exclusion-rules) — why experts +
  router + shared_expert are skipped by `apply_float8`.
- [Parallelism order](../architecture/parallelism-order.md) —
  EP's place in the apply sequence.
- [Validation rules § Expert parallel](../configuration/validation-rules.md#expert-parallel) —
  the `moe.num_experts % ep == 0` check.
- [Benchmarks § MoE Expert Parallelism](../reference/benchmarks.md#moe-expert-parallelism) —
  measured EP speedup.
