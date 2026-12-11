# MoE + FP8

FP8 training (via `torchao.float8`) converts dense `nn.Linear` modules
to `Float8Linear`. Five classes of Linear in an MoE model get
**excluded** from that conversion:

1. Routed experts (`experts.*`)
2. Shared expert (`shared_expert.*`)
3. Router gate (`router.gate`)
4. A latent MoE layer's projections (`latent_down`, `latent_up`)
5. Any other Linear with a dimension not divisible by 16, which
   `torch._scaled_mm` rejects (see
   [FP8 § Exclusion rules](../distributed/fp8.md#exclusion-rules))

Everything else — attention projections, output head, dense-layer
MLPs — converts normally.

## Filter rule

From
[`apply_float8`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py):

```python
# kempnerforge/distributed/parallel.py — apply_float8._filter_fn
def _filter_fn(module, fqn):
    if "experts" in fqn or "shared_expert" in fqn or "router" in fqn:
        return False
    if "latent_down" in fqn or "latent_up" in fqn:
        return False
    return module.in_features % 16 == 0 and module.out_features % 16 == 0
```

`convert_to_float8_training` walks the model, asks the filter for
each `Linear`, and only replaces the module when the filter returns
True. The real filter also counts the `Linear` layers and records each
one the shape check keeps out, for a startup warning, and under tensor
parallelism it checks each rank's shard of a `Linear` the TP plan
splits (see [FP8 § Exclusion rules](../distributed/fp8.md#exclusion-rules)).

## Why experts are excluded

The grouped GEMM path uses `torch._grouped_mm`, which is a distinct
kernel from `torch._scaled_mm` (what `Float8Linear.forward` calls
into). Even if an expert's `nn.Linear` *were* wrapped in `Float8Linear`,
the wrap would be bypassed:

- The forward path stacks per-expert weights into a single
  `(E, dim, hidden)` tensor (or reads them from pre-packed
  parameters) and calls `torch._grouped_mm` directly.
- `Float8Linear.forward` is never called on the expert weights.

The result would be FP8 *parameter storage* but bf16 *compute* — the
worst of both worlds (lost precision at storage, no matmul speedup).

See [Capacity and dispatch § Path A](capacity-and-dispatch.md#path-a-grouped-gemm-bf16fp16)
for the grouped GEMM call site.

## Why the router is excluded

Two reasons:

1. **Tiny output dim.** Router gate is `Linear(dim, num_experts)`.
   `num_experts` is often not a multiple of 16, which
   `torch._scaled_mm` requires (it raises otherwise), and the matmul is
   too small to gain from FP8.
2. **Not compute-bound.** Routing is essentially a decision — the
   gate matmul is a tiny fraction of total FLOPs. FP8 quantization
   error on the routing decision could measurably perturb which
   experts get picked, which is a stability risk.

## Why the shared expert is excluded

By convention, not because of the grouped GEMM. The shared expert is a
`SwiGLUMLP` (or `StandardMLP`) whose hidden width is
`moe.shared_experts` times a routed expert's, and it never takes the
grouped-GEMM path: `MoEMLP.forward` calls it as a plain module, so its
projections are ordinary `Linear` calls. The filter matches it by name
and keeps it FP8-excluded for consistency with the routed experts.

In practice the shared expert runs on every token (not dispatched),
so it *could* use `Float8Linear`. The decision to exclude it is
conservative: keep the expert codepaths uniform, avoid a surprise if
the shared expert is later routed through the grouped path.

## Why a latent layer's projections are excluded

A [latent MoE layer](latent-moe.md) projects each routed token from
`dim` down to `moe.latent_dim` with `latent_down` before dispatch, and
the weighted sum of its experts' outputs back up with `latent_up`. Both
are plain `Linear` calls, but every input the routed experts see and
every output they give passes through them, so they stay in the
precision the experts run in: the filter matches them by name. Their
weights are `dim x latent_dim`, and the matmuls run once per token, not
once per routed expert.

## What stays FP8

Everything not caught by the five filter rules:

| Module | Converted | FQN pattern |
|--------|:---------:|-------------|
| Attention Q/K/V/O | yes | `*.attention.{q_proj,k_proj,v_proj,o_proj}` |
| Dense MLP gate/up/down | yes | `*.mlp.{gate_proj,up_proj,down_proj}` (dense layers only) |
| Output head | yes | `output_head.proj` |
| Any of the three above with a dimension not a multiple of 16 | no | named in the startup warning |
| Router gate | no | `*.router.gate` |
| Routed experts | no | `*.experts.*.{gate,up,down}_proj` |
| Shared expert | no | `*.shared_expert.*` |
| Latent MoE projections | no | `*.latent_down`, `*.latent_up` |
| Embeddings | no | not `Linear` |
| RMSNorm | no | not `Linear` |

With `moe.frequency = 2` (alternating dense / MoE layers), the dense
layers' MLPs get FP8 and the MoE layers' MLPs don't. That leaves both
the routed experts' grouped GEMM and the shared expert in bf16: with
`moe.shared_experts = N`, the shared expert does `N` expert-widths of
work per token beside the `moe.top_k` routed ones, so at
`N = moe.top_k` it is half of the MoE layers' MLP FLOPs.

## Memory and throughput

Excluding expert Linears means FP8 gives smaller gains for MoE than
for dense training. A 4B-active MoE where half the FLOPs are in
grouped-GEMM experts sees FP8 speedup at most on the remaining half,
and there only on attention, the output head and dense-layer MLPs:
the shared expert is part of that half but is excluded too, so it
stays bf16.

## Config

One switch:

```toml
[train]
compute_precision = "fp8"  # flips the conversion on
```

No separate MoE knob. The expert/router exclusions are hardcoded in
`_filter_fn`. If you want to experiment with FP8 on a specific
expert path — for example, trying FP8 on the shared expert — you'd
edit `apply_float8` directly.

## FP8 + EP + TP: what actually composes

Three separate constraints:

- **FP8 + TP**: Fine, except on pipeline stages. The build converts to
  float8 before the TP plan, which gives the attention projections
  torchao's float8 styles; an MoE block's experts get no TP plan, so they
  stay whole and in bf16 on every TP rank. MoE runs without
  SequenceParallel, so the output head stays whole too and converts if
  its dimensions are multiples of 16. The FSDP2 float8 all-gather stays
  off under TP. See
  [FP8 § Under tensor parallelism](../distributed/fp8.md#under-tensor-parallelism).
- **FP8 + EP**: Fine. Experts are excluded from FP8, so EP — which
  operates on experts — is orthogonal to the conversion.
- **FP8 + MoE without EP**: Fine. Non-expert Linears convert, expert
  Linears stay bf16, grouped GEMM continues to work.

## See also

- [FP8](../distributed/fp8.md) — the canonical FP8 reference (full
  conversion details, `enable_fsdp_float8_all_gather`, master weights,
  hardware requirements).
- [Expert parallelism § EP + FP8](../distributed/expert-parallelism.md#composition-with-other-parallelisms)
  — EP compatibility notes with FP8.
- [Capacity and dispatch § Path A](capacity-and-dispatch.md#path-a-grouped-gemm-bf16fp16)
  — the grouped-GEMM path that bypasses `Float8Linear`.
- [Parallelism order § Float8 first](../architecture/parallelism-order.md):
  where FP8 conversion sits in the apply sequence.
- [Validation rules § FP8 + TP + PP](../configuration/validation-rules.md#fp8--tp--pp):
  the config check that refuses FP8 with TP on pipeline stages.
