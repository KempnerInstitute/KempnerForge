# FP8

FP8 training converts `nn.Linear` modules to `torchao.float8.Float8Linear`,
which runs E4M3 forward / E5M2 backward matmuls with dynamic
tensorwise scaling. FP8 is a compute mode, not a storage dtype: master
weights stay in bf16, or fp32 with `train.fp32_master_weights = true`.

Entry point:
[`apply_float8(model, enable_fsdp_float8_all_gather=None, *, tp=1)`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py)
from `kempnerforge/distributed/parallel.py`. Gated by
`TrainConfig.compute_precision = "fp8"`. FP8 trains with FSDP2, with
tensor parallelism, or with both; see
[Under tensor parallelism](#under-tensor-parallelism).

## What gets converted

`torchao.float8.convert_to_float8_training` walks the model and
replaces `nn.Linear` with `Float8Linear`. A filter function selects
which modules to convert (simplified here; the real one also counts the
`Linear` layers and records each one the shape check keeps out, for a
startup warning):

```python
split = tp_shard_dims(model) if tp > 1 else {}   # weight dim TP splits, by Linear name

def _filter_fn(module, fqn):
    if "experts" in fqn or "shared_expert" in fqn or "router" in fqn:
        return False
    if "latent_down" in fqn or "latent_up" in fqn:
        return False
    parts = [1, 1]                                 # (out_features, in_features)
    if fqn in split:
        parts[split[fqn]] = tp
    shape = (module.out_features, module.in_features)
    return all(size % (16 * n) == 0 for size, n in zip(shape, parts))
```

`apply_float8` hands this filter to torchao through `_keep_tied_head`,
which also keeps out an output head tied to the token embedding (see
below).

So the converted set is:

| Module | Converted | Reason |
|--------|:---------:|--------|
| Attention `q_proj`, `k_proj`, `v_proj`, `o_proj` | yes | Standard `Linear` call path |
| Dense MLP `gate_proj`, `up_proj`, `down_proj` | yes | Standard `Linear` call path |
| Final `output_head.proj` | yes | Standard `Linear` call path |
| A `Linear` from the three rows above with `in_features` or `out_features` not a multiple of 16, or, under tensor parallelism, a shard on each rank that is not | **no** | `torch._scaled_mm` rejects it; kept in bf16 and named in a startup warning |
| MoE `experts.*.{gate,up,down}_proj` | **no** | Bypass — uses `torch._grouped_mm` |
| `shared_expert.*` | **no** | By convention, to match the routed experts (a plain `Linear` call path) |
| `router.gate` | **no** | Small output dim, not compute-bound |
| A latent MoE layer's `latent_down`, `latent_up` | **no** | They carry the routed experts' inputs and outputs, kept in the experts' precision |
| `token_embedding` | no | Not a `Linear` — `nn.Embedding` |
| Norms (RMSNorm) | no | Not a `Linear` |
| `output_head.proj` tied to the token embedding | **no** | Kept in high precision so that it stays tied (see below) |

## Exclusion rules

**`"experts"` in fqn**: the routed experts' forward uses
`torch._grouped_mm` (grouped GEMM over stacked expert weights) when
available. That call bypasses `Float8Linear.forward`, so wrapping
the expert Linears does nothing useful and would surprise debugging.
See [Expert parallelism § Local compute](expert-parallelism.md#dispatch--combine-flow).

**`"shared_expert"` in fqn**: the shared expert never takes the
grouped-GEMM path; `MoEMLP.forward` calls it as a plain module, so its
projections are ordinary `Linear` calls. It is excluded by convention,
to match the routed experts (see
[MoE FP8 § Why the shared expert is excluded](../moe/moe-fp8.md#why-the-shared-expert-is-excluded)).

**`"router"` in fqn**: the router gate's output dim is
`num_experts`, typically 8-64. `torch._scaled_mm` (used inside
`Float8Linear`) requires output dim divisible by 16 and gives no
speedup on such small matmuls. The router is also routing-decision
logic, not a compute bottleneck.

**`"latent_down"` or `"latent_up"` in fqn**: a latent MoE layer projects
each routed token down to `moe.latent_dim` before dispatch and the
combined expert output back up; the routed experts' inputs and outputs
pass through these two, so they stay in the precision the experts run in
(see
[MoE FP8 § Why a latent layer's projections are excluded](../moe/moe-fp8.md#why-a-latent-layers-projections-are-excluded)).

**A dimension not divisible by 16**: `torch._scaled_mm` needs both
dimensions of an FP8 weight to be multiples of 16 and raises on CUDA
otherwise. Common cases are `k_proj` and `v_proj` when
`n_kv_heads * head_dim` is small (8 for `dim = 64, n_heads = 8,
n_kv_heads = 1`), an output head with the GPT-2 vocabulary
(`vocab_size = 50257`, as in `configs/train/hf_wikitext.toml`), and an
explicit `ffn_hidden_dim` that is not a multiple of 16. The filter
keeps such a `Linear` in bf16, and `apply_float8` logs one warning that
names each kept layer with its shape and count, for example
`layers.*.attention.k_proj (8x64) x32`.

Under tensor parallelism the rule applies to each rank's shard of the
weight. `apply_float8(model, tp=...)` reads which `Linear`s the TP plan
splits from `tp_shard_dims`: a column-parallel one (`q_proj`, `k_proj`,
`v_proj`, `gate_proj`, `up_proj`, and the output head under
SequenceParallel) holds `out_features / tp` rows on each rank, and a
row-parallel one (`o_proj`, `down_proj`) `in_features / tp` columns. So
that dimension must be a multiple of `16 * tp`. A `Linear` that is not
stays in bf16, and the warning shows its shard too, for example
`layers.*.attention.k_proj (16x64, 8x64 per TP rank) x32`, or `split
unevenly over 3 TP ranks` for a dimension `tp` does not divide. A
`Linear` the plan leaves whole, such as the output head without
SequenceParallel, is checked whole.

Config validation rejects the two cases the filter cannot fix (see
[Validation rules § FP8 geometry](../configuration/validation-rules.md#fp8-geometry)):
`model.dim` not a multiple of 16, where no layer could convert, and, in
a text run, `train.batch_size * train.seq_len` not a multiple of 16,
because the FP8 weight gradient multiplies over the micro-batch's
tokens. If a model passes both checks and still converts no `Linear`,
for example `dim = 64` with `n_heads = 4`, `head_dim_override = 10`,
`ffn_hidden_dim = 200` and `vocab_size = 50257`, `apply_float8` raises
a `ValueError` rather than let an FP8 run train entirely in bf16. Under
pipeline parallelism `apply_float8` converts each stage alone, so each
stage must convert some `Linear`, and config validation refuses a
pipeline with a stage that would not (see
[Validation rules § FP8 pipeline stages](../configuration/validation-rules.md#fp8-pipeline-stages)). A
packed VLM run (`data.pack_sequences = true`) is refused with FP8 when
`JobConfig` is built, because its head's token count changes from
batch to batch.

**Embeddings & norms**: not `Linear` — `convert_to_float8_training`
skips them automatically (no filter entry needed).

**An output head tied to the embedding** (`model.tie_embeddings = true`):
kept in high precision, the master weights' dtype. With
`enable_fsdp_float8_all_gather`, torchao gives a converted `Linear`'s
weight a parameter of its own, which would untie the head from the
embedding and train two weights; `apply_float8` keeps the tied head out
of conversion instead and logs an info line that says so.

## `enable_fsdp_float8_all_gather`

```python
apply_float8(model)          # default None: on without TP, off with tp > 1
```

With this flag, FSDP2's all-gather communicates **FP8** weights
instead of bf16 — halves the all-gather bandwidth per layer. The
scale factors travel separately in a second tensor.

The default, `None`, turns it on when FP8 is enabled without tensor
parallelism and off with it. `build_parallel_model` passes only the
TP degree, so it gets that default (see
[`parallel.py` § apply_float8](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py)).

### Under tensor parallelism

`build_parallel_model` converts the model to float8 on the meta device,
**before** `apply_tensor_parallel`, so the TP plan finds each
`Float8Linear`, and passes `tp` so the shape check reads each rank's
shard (see
[Exclusion rules](#exclusion-rules)). The TP plan then gives each
converted projection torchao's `Float8ColwiseParallel` or
`Float8RowwiseParallel`, with the layouts of the plain style it
replaces, and keeps the plain style for a projection left in bf16.
These styles cast a projection's input to float8 before it is
redistributed, so under SequenceParallel the all-gather of the
sequence-sharded input moves float8 values, and they cast the gradient
of the projection's output in the backward. See
[Tensor parallelism § FP8](tensor-parallelism.md#fp8).

The FSDP2 float8 all-gather stays off under tensor parallelism, and
`apply_float8(model, enable_fsdp_float8_all_gather=True, tp=2)` raises a
`ValueError`. Unless torchao's `precompute_float8_dynamic_scale_for_fsdp`
runs after each optimizer step, which the training loop does not do,
the float8 all-gather reduces a weight's amax over the FSDP mesh only,
so under tensor parallelism each TP rank casts its shard with a scale
of its own instead of the weight's tensorwise scale. In a gloo CPU
check with torch 2.14 and torchao 0.18 (`dp_shard = 2, tp = 2`), that
put the losses about 0.01 apart from the unsharded float8 model's by
the second step; with the all-gather off, or on with that function
called before each step, the two matched to within 1e-6, and without
TP the float8 all-gather matched exactly. Calling it in the training
loop would let the all-gather run under TP.

Pipeline stages follow the same order: with `distributed.pp > 1`,
`build_model` converts each stage to float8 on the meta device, with the
TP degree, before `apply_tensor_parallel` (see
[Pipeline parallelism § Application order with PP](pipeline-parallelism.md#application-order-with-pp)).
A stage runs TP without SequenceParallel, so its activations stay
replicated between blocks, and its output head stays whole on every TP
rank, in float8 when both of its dimensions are multiples of 16. Each
stage must convert some `Linear`: config validation builds the stages on
the meta device and refuses a geometry in which one would keep all of
its projections in bf16 (see
[Validation rules § FP8 pipeline stages](../configuration/validation-rules.md#fp8-pipeline-stages)).

On gloo CPU ranks, computing in fp32 with oneDNN off, a pipeline of two
such stages (`pp = 2, tp = 2`, and `pp = 2, dp_shard = 2, tp = 2` with
full activation checkpointing) trains exactly as the same model does at
`pp = 1` with TP and SequenceParallel off: the same loss at every step,
for each of model seeds 0 to 39, on AMD EPYC 9374F, Intel Xeon 8480CL
and Intel Xeon 8268 CPUs. The CPU test checks that, and nothing against
the unsharded float8 model, which no tolerance fits: TP sums a
row-parallel projection's partial products in another order than one
GEMM, which can round a later float8 cast to its neighboring value, and
each AdamW step and cast grows that. Over model seeds 0 to 299 on those
CPUs, the first losses equal the unsharded model's for about nine seeds
in ten and are up to 2.6e-4 apart for the others, and later steps drift
apart, up to 1.6e-2 within three steps, depending on the seed and the
CPU.

## Application order

FP8 conversion runs **first**, before TP / EP and AC / FSDP2:

```
apply_float8(model, tp=tp)          # ← here
apply_tensor_parallel(model, mesh)
apply_expert_parallel(model, mesh)
apply_ac(model, ac_mode)
apply_fsdp2(model, mesh, ...)
```

Rationale: the TP plan picks torchao's float8 styles for the
`Float8Linear`s it finds, and converting after TP would replace the
modules `parallelize_module` had already given their input and output
hooks. Expert parallelism never touches a `Linear` that FP8 converts.
AC needs to recompute through `Float8Linear.forward` (not the plain
`Linear` it replaced), and FSDP2 needs to know each parameter's true
dtype (FP8 for converted Linears, bf16 for the rest). See
[Parallelism order](../architecture/parallelism-order.md) (the
**Float8 first** section).

## Master weights vs compute dtype

The confusing part of FP8 training is that parameters are still
stored in bf16 — FP8 quantization happens at the matmul boundary:

- Parameter storage: `bfloat16` (matches `compute_precision: "bf16"`
  master weights), or `float32` with `fp32_master_weights = true`
  (see [FSDP2 § fp32 master weights](fsdp2.md#fp32-master-weights)).
- Forward matmul: quantize to `E4M3` → `torch._scaled_mm` →
  dequantize output.
- Backward matmul: quantize to `E5M2` → `torch._scaled_mm` →
  dequantize output.
- Gradient: accumulate in `float32`, reduce-scatter in `float32`
  (same as standard FSDP2 mixed precision).

So from FSDP2's perspective, FP8 params look the same as bf16 params
— except when `enable_fsdp_float8_all_gather=True`, in which case
FSDP2's all-gather collective receives an FP8 tensor + a scale
tensor (torchao handles the interop).

`TrainConfig.param_dtype` returns `bfloat16` for `"fp8"`:

```python
_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp8":  torch.bfloat16,  # FP8 compute; bf16 masters unless fp32_master_weights
}
```

## Config

```toml
[train]
compute_precision = "fp8"        # E4M3/E5M2 matmul, bf16 master weights
fp32_master_weights = false      # true keeps the master weights in fp32
```

That's the entire surface. The recipe is always `TENSORWISE`
(per-tensor scaling), and the filter rules (the names above and the
divisible-by-16 rule) are hard-coded. Custom
recipes / filters require editing `apply_float8` directly.

## Hardware

FP8 needs `torch._scaled_mm`, which runs on GPUs of compute capability
8.9 (Ada) or 9.0 and newer (Hopper, such as H100 and H200). On older
GPUs such as the A100 it raises in the first forward,
`torch._scaled_mm is only supported on CUDA devices with compute
capability >= 9.0 or 8.9`, so an FP8 run stops there instead of falling
back to bf16. Train in bf16 on those GPUs.

## Example: `7b_16gpu_fp8.toml`

```toml
[train]
compute_precision = "fp8"
batch_size = 8
compile_model = true

[distributed]
dp_shard = -1                     # auto — fills the mesh
tp = 1
```

With 16 H200s and TP off, `enable_fsdp_float8_all_gather=True` is the
full FP8 path: FSDP2 all-gathers ride FP8, matmuls run on Hopper
tensor cores, and master weights stay bf16 (fp32 with
`fp32_master_weights`).

## Accuracy notes

Tensorwise FP8 has measurable loss-curve divergence from bf16 for
the first few hundred steps — usually catches up to within noise
by step 1000. For production runs, the standard pattern is:

1. Warmup in bf16 for `warmup_steps` (LR ramp-up).
2. Hand off to FP8 for the bulk of training.
3. (Optional) last-mile bf16 for the final cooldown if the min
   loss matters.

KempnerForge doesn't automate this switch — you'd restart with a
different `compute_precision` to transition phases.

## See also

- [FSDP2 § Mixed precision policy](fsdp2.md#mixed-precision-policy) —
  how `MixedPrecisionPolicy` interacts with FP8 (it doesn't — FSDP2
  sees FP8 as bf16 with an attached scale).
- [Tensor parallelism § FP8](tensor-parallelism.md#fp8): the float8
  styles the TP plan gives converted projections.
- [Parallelism order](../architecture/parallelism-order.md) (see
  **Float8 first**): why FP8 runs before TP.
- [Pipeline parallelism § Application order with PP](pipeline-parallelism.md#application-order-with-pp):
  where a stage converts to float8, with and without TP.
