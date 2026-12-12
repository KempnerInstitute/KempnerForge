# Tensor parallelism

`apply_tensor_parallel(model, device_mesh)` in
[`kempnerforge/distributed/tensor_parallel.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/tensor_parallel.py)
shards attention and MLP weights across the `tp` mesh dimension using
PyTorch's `parallelize_module` + DTensor.

## What gets sharded

Per `TransformerBlock`:

| Module | Style | Reason |
|--------|-------|--------|
| `attention.q_proj`, `k_proj`, `v_proj` | `ColwiseParallel` | Split attention heads across TP ranks |
| `attention.o_proj` | `RowwiseParallel` | Gather heads, reduce-scatter back to sequence-sharded |
| `mlp.gate_proj`, `mlp.up_proj` (SwiGLU) | `ColwiseParallel` | Split hidden dim |
| `mlp.down_proj` | `RowwiseParallel` | Gather hidden, reduce-scatter |
| `attention_norm`, `mlp_norm` | `SequenceParallel` | Norm computed on sequence-sharded input (see below) |

MoE blocks omit the MLP entries: an `MoEMLP`'s experts are replicated
across TP, and EP handles that dimension separately (MoMa's experts are
split, as described below).

Per `CrossAttentionBlock` (the `cross_attention` VLM arch, in
`model.cross_attention_layers`), always without SequenceParallel:

| Module | Style | Reason |
|--------|-------|--------|
| `attn.q_proj` | `ColwiseParallel` | Split the heads; reads the text hidden state |
| `attn.k_proj`, `attn.v_proj` | `ColwiseParallel` | Split the key/value heads; read the image features, the same on every TP rank |
| `attn.o_proj` | `RowwiseParallel` | Gather heads, all-reduce to a replicated output |
| `mlp.gate_proj`, `mlp.up_proj` (SwiGLU) | `ColwiseParallel` | Split hidden dim |
| `mlp.down_proj` | `RowwiseParallel` | Gather hidden, all-reduce |

`attn_norm` and `mlp_norm` stay whole on every rank. The image features
are not sharded along the sequence, so the blocks have no
SequenceParallel plan, and `apply_tensor_parallel` raises for a model
with cross-attention blocks whose config would turn SequenceParallel on.

Per `MoMaBlock` (the `moma` VLM arch), which runs only without
SequenceParallel, the attention is split as in a `TransformerBlock`, and
so is every expert of every modality's group:

| Module | Style | Reason |
|--------|-------|--------|
| `mlp.experts.<modality>.experts.<i>.gate_proj`, `up_proj` (SwiGLU) | `ColwiseParallel` | Split the expert's hidden dim |
| `mlp.experts.<modality>.experts.<i>.down_proj` | `RowwiseParallel` | Gather hidden, all-reduce the expert's output |

The expert entries keep replicated layouts: an expert runs on the tokens
its router picked from the whole sequence, so each expert's output is
all-reduced on its own. The routers (`mlp.experts.<modality>.router.gate`)
stay whole on every rank. Every TP rank must pick the same tokens, so in
training `apply_tensor_parallel` makes each router add the Gumbel noise of
the TP group's first rank, received over a functional broadcast
(`torch.distributed._functional_collectives.broadcast`, which
`torch.compile` can trace), rather than rely on the ranks' random number
streams staying aligned. Eval needs no broadcast, since it adds no noise.

At the model level:

| Module | Style | When |
|--------|-------|------|
| `token_embedding` | Forward hook wraps output as `DTensor(Replicate())` | When sequence parallel is on |
| `norm` (final) | `SequenceParallel` | When sequence parallel is on |
| `output_head.proj` | `ColwiseParallel(input_layouts=Shard(1), output_layouts=Replicate())` | When sequence parallel is on and embeddings not tied |

## SequenceParallel

When enabled, norms operate on the **sequence-sharded** tensor (each
TP rank holds `seq_len / tp` positions) rather than the
replicated one. Activations flow like this through a block:

```
residual:          Shard(1)                       (seq-sharded)
  attention_norm:  Shard(1) → Shard(1)            (SequenceParallel)
  q/k/v_proj:      Shard(1) → Shard(2)            (Colwise all-gathers seq, shards heads)
  attention:       Shard(2) compute
  o_proj:          Shard(2) → Shard(1)            (Rowwise gathers heads, reduce-scatters seq)
  + residual:      Shard(1)
  mlp_norm:        Shard(1) → Shard(1)
  gate/up_proj:    Shard(1) → Shard(2)
  down_proj:       Shard(2) → Shard(1)
  + residual:      Shard(1)
```

Net effect: activations are kept sequence-sharded everywhere *except*
inside attention and MLP compute. Memory for activations drops by
`tp`× at block boundaries, and the extra all-gathers are overlapped
with compute.

### When SequenceParallel is disabled

Three cases, all handled automatically by `apply_tensor_parallel`:

| Condition | Why SP is off |
|-----------|---------------|
| `is_pp_stage` (model has `stage_id` attribute) | DTensor state at PP stage boundaries causes type-coercion issues |
| `config.tie_embeddings` | ColwiseParallel on the tied output head needs a different sharding than the embedding forward hook can provide |
| `config.is_moe` | Boolean indexing in MoE dispatch (`indices == expert_i`) breaks `Shard(1)` DTensors, and SP-on/SP-off block mixing creates DTensor transition errors |

In these cases the block gets "basic TP" — column/row parallel on the
Linears, no sharding of the sequence dimension. Activations are fully
replicated across the TP group, which costs more memory but works.

## Token embedding hook

With SequenceParallel on, the final norm expects its input to be
`Replicate()`-placed (so it can redistribute to `Shard(1)` internally).
The token embedding output is a plain tensor by default — without a
hook, `SequenceParallel` would reinterpret it as `Shard(1)` without
actually scattering, inflating the global sequence dim by `tp`.

`apply_tensor_parallel` installs a forward hook on `token_embedding`:

```python
def _embed_hook(module, input, output):
    return DTensor.from_local(output, mesh, placements=[Replicate()])
```

Effect: the embedding output is labeled as already-replicated, so
`SequenceParallel` redistributes to `Shard(1)` correctly.

## Post-hooks on attention and MLP

Operations inside attention (SDPA, `view`, `contiguous`) and MLP
strip DTensor metadata on their outputs — you get a plain `Tensor`
where the next `+ residual` expects a `Shard(1)` DTensor.

`apply_tensor_parallel` wraps the outputs back into DTensors via
forward post-hooks:

```python
def _wrap_shard1(module, input, output):
    return DTensor.from_local(output, mesh, placements=[Shard(1)])
```

Without this, you get "mixed Tensor and DTensor" errors at the
residual add. With it, DTensor metadata is restored and the rest of
the block flows correctly.

## Meta-device init

When TP is active, the model is built on `torch.device("meta")`
first — no storage is allocated yet. `apply_tensor_parallel` wraps
the (still-meta) parameters as DTensors, then `apply_fsdp2` further
shards them, and only `model.to_empty(device=device)` allocates real
storage afterward.

The sequence is in [FSDP2 § Application order](fsdp2.md#application-order-inside-build_parallel_model).

## FP8

With `train.compute_precision = "fp8"`, `apply_float8(model, tp=tp)`
converts the meta-device model's `Linear` layers to torchao's
`Float8Linear` **before** `apply_tensor_parallel` runs. The plan builders
then give each converted projection `Float8ColwiseParallel` in place of
`ColwiseParallel`, or `Float8RowwiseParallel` in place of
`RowwiseParallel`, with the same input and output layouts
(`_with_float8_styles`), and keep the plain style for a projection left in
bf16. That covers the block, cross-attention and output-head plans.

The float8 styles cast a projection's input to float8 before it is
redistributed, so under SequenceParallel each projection's all-gather of
its sequence-sharded input moves float8 values, half the bytes of bf16,
and they cast the gradient of the projection's output in the backward.
Each tensor is cast with one scale computed over the whole tensor, not
per shard, as the unsharded float8 model casts it. A row-parallel
projection still sums its partial products in another order than one
GEMM, which can round a later float8 cast to its neighboring value, so
the losses can drift apart over the steps, by an amount that depends on
the seed and the CPU (see
[FP8 § Under tensor parallelism](fp8.md#under-tensor-parallelism)). The
CPU test of this build compares them over three steps, for one model
seed, to within 1e-4.

`torch._scaled_mm` needs both dimensions of each rank's shard to be
multiples of 16. `apply_float8` reads which `Linear`s the plan splits, and
along which dimension, from `tp_shard_dims`, and keeps a `Linear` whose
shard is not aligned in bf16, with a startup warning that shows the
shard, such as
`layers.*.attention.k_proj (16x64, 8x64 per TP rank) x32` (see
[FP8 § Exclusion rules](fp8.md#exclusion-rules)). The FSDP2 float8
all-gather stays off under TP. A pipeline stage takes the same styles,
without SequenceParallel, and keeps its output head whole (see
[FP8 § Under tensor parallelism](fp8.md#under-tensor-parallelism)).

## Head divisibility

`n_heads % tp == 0` and `n_kv_heads % tp == 0` are required —
`ColwiseParallel` splits heads evenly across TP ranks, and uneven
splits are rejected.

For Llama-3 70B (`n_heads=64, n_kv_heads=8`), `tp` must be in `{1, 2,
4, 8}` — and `tp=8` means 1 KV head per TP rank, which is usually
where the GQA sharing stops paying off.

Cross-attention blocks have head counts of their own,
`vlm.cross_attention_n_heads` and `vlm.cross_attention_n_kv_heads` as
`CrossAttentionConfig.resolved_heads` resolves them (`0` takes
`model.n_heads`, then the resolved heads), and both must divide by `tp`
as well, as must their MLP's hidden dim (`model.computed_ffn_hidden_dim`).
MoMa's experts split their hidden dim
(`model.computed_expert_ffn_hidden_dim`), which must divide by `tp` too;
it is a multiple of 16, so a `tp` of 2, 4, 8 or 16 always divides it.

See
[Validation rules § Tensor-parallel head divisibility](../configuration/validation-rules.md#tensor-parallel-head-divisibility).

## VLM architectures

The plan is written for `TransformerBlock`, `MoMaBlock` and
`CrossAttentionBlock`. Each VLM config class says whether its arch runs
under tensor parallelism with `supports_tensor_parallel`, which is off for
a class derived directly
from `VLMConfig` until the class turns it on (a subclass of an in-tree
config class inherits that class's answer). `JobConfig.validate` rejects `tp > 1`, ahead
of the head-divisibility check, for an arch that has not turned it on,
and for every arch while SequenceParallel is on:

| `vlm.arch` | SequenceParallel on (dense, untied embeddings) | SequenceParallel off (MoE or tied embeddings) |
|------------|------------------------------------------------|-----------------------------------------------|
| `mot` | Rejected: the build fails with a `KeyError` | Rejected: nothing is sharded |
| `joint_decoder` | Rejected: the first forward fails where the image prefix joins the token embeddings | Trains |
| `moma` | Rejected: the first forward fails where the image prefix joins the token embeddings | Trains with tied embeddings (MoMa keeps `model.moe.num_experts = 0`), with the expert hidden dim divisible by `tp` |
| `cross_attention` | Rejected: the cross-attention blocks have no SequenceParallel plan | Trains, with both cross-attention head counts and the MLP hidden dim divisible by `tp` |
| A plugin's arch | Rejected | Rejected until its config class turns `supports_tensor_parallel` on |

`mot` keeps `supports_tensor_parallel` off; the other three turn it on.
With SequenceParallel off the plan shards the transformer blocks, the
cross-attention blocks and every MoMa expert, while each MoMa router stays
whole and takes the routing noise of the TP group's first rank (see
[What gets sharded](#what-gets-sharded)). See
[Validation rules § VLM architectures under tensor parallelism](../configuration/validation-rules.md#vlm-architectures-under-tensor-parallelism).

## TP across vs within nodes

- **Within a node** (NVLink): TP's all-gathers and reduce-scatters
  are on 900 GB/s links — fast enough to overlap with compute.
- **Across nodes** (InfiniBand): TP over IB is slow; you'll see
  it in the MFU numbers as soon as `tp > GPUs_per_node`.

Shipped recipes keep `tp ≤ 4` (single-node TP on 4×H200 per node) —
see [Parallelism recipes](../reference/parallelism-recipes.md).

## When to use TP

| Situation | Use TP? |
|-----------|---------|
| FSDP alone fits | No — at 7B on 4 GPUs, `tp=4` loses ~18 MFU points vs pure FSDP |
| `n_layers` blocks FSDP (e.g. 70B on 32 GPUs) | Yes — memory forces it |
| Need to shard attention weights (huge `dim`, few layers) | Yes |
| MoE | Yes, for attention only — TP on experts is replaced by EP |
| VLM | Only with SequenceParallel off (MoE or tied embeddings, and only tied embeddings for `moma`), and never for `mot` (see [VLM architectures](#vlm-architectures)) |

The rule of thumb and supporting benchmarks are in
[Parallelism recipes § Choosing a parallelism combination](../reference/parallelism-recipes.md#choosing-a-parallelism-combination).

## See also

- [Device mesh](device-mesh.md) — how the `tp` sub-mesh is built.
- [FSDP2](fsdp2.md) — runs after TP and shards the remaining params.
- [Expert parallelism](expert-parallelism.md) — what happens to MoE
  experts (TP replicates, EP shards).
- [FP8](fp8.md#under-tensor-parallelism): FP8 training under TP.
- [Parallelism order](../architecture/parallelism-order.md) — the
  full sequence with reasoning.
- [Configuration § Validation rules](../configuration/validation-rules.md#tensor-parallel-head-divisibility) —
  the head-divisibility check.
