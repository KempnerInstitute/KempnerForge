# LatentMoE

`moe.type = "latent"` builds a `LatentMoEMLP`: an MoE layer whose routed
experts run in a narrower latent space, `moe.latent_dim` wide, as in
LatentMoE ([arXiv:2601.18089](https://arxiv.org/abs/2601.18089)). Under
expert parallelism the all-to-all moves latent rows, and each routed
expert holds `latent_dim / dim` of the weights a standard expert of the
same hidden width holds. The layer is registered under the `moe` registry
category beside core's `"standard"` layer (see
[MoE layer type](index.md#moe-layer-type)).

## What the layer computes

For a token `x` of width `dim`, with router weights `p_i` over the
selected experts `i` and shared experts `S_j`:

```text
y = latent_up( sum_i p_i * E_i( latent_down(x) ) ) + sum_j S_j(x)
```

1. The router scores the full `dim`-wide token, exactly as in the
   `"standard"` layer, and the capacity factor drops routes as there.
2. `latent_down`, a bias-free `Linear(dim, latent_dim)`, projects every
   token to the latent width.
3. Dispatch carries `latent_dim`-wide rows: the local grouped-GEMM and
   sequential paths, packed experts, and the expert-parallel all-to-all.
4. Each routed expert is an MLP from `latent_dim` to `latent_dim`, with the
   hidden width (`computed_expert_ffn_hidden_dim`) and activation the
   `"standard"` layer's experts have.
5. The router weights sum the selected experts' outputs at the latent
   width, and `latent_up`, a bias-free `Linear(latent_dim, dim)`, projects
   that sum back to `dim`, once per token. No normalization runs between
   the sum and `latent_up`.
6. The shared experts, if any, take the full-width token, as in the
   `"standard"` layer, and their output is added.

Everything else is the `"standard"` layer's: both routers, the auxiliary
and router z-losses, the sequence-level auxiliary loss, router bias
balancing, expert counts, per-expert gradient scaling and packed experts.

At `latent_dim = dim` with both projections set to the identity, the layer
computes what the `"standard"` layer computes from the same router, expert
and shared-expert weights.

## Recipes

The paper keeps the expert hidden width and scales the expert count by
`alpha = dim / latent_dim`, so the routed expert weights of a layer stay
as many as the standard layer's. Its two recipes differ only in `top_k`:

| Recipe | `num_experts` | `top_k` | All-to-all rows per token | Weights per routed expert | Routed FLOPs per token |
|--------|---------------|---------|---------------------------|---------------------------|------------------------|
| Standard MoE | `N` | `K` | `K` rows of `dim` | `dim x m` per matrix | `K` experts at `dim` |
| Efficiency | `alpha * N` | `K` | `K` rows of `latent_dim`, `1 / alpha` as much | `latent_dim x m`, `1 / alpha` | `1 / alpha` of the standard, plus the projections |
| Accuracy (the paper's default) | `alpha * N` | `alpha * K` | as much as the standard | `latent_dim x m`, `1 / alpha` | as much as the standard, plus the projections |

Here `m` is the expert hidden width. The projections add `2 * dim *
latent_dim` weights per MoE layer, which every token passes through once.
The paper reports quality held for `alpha <= 4`.

At the paper's 16B-total, 2B-active ablation shape (`dim` 2048, 27
layers, 64 experts of hidden width 1408, top-6, 2 shared experts), the
accuracy recipe with `alpha = 4` reads:

```toml
[model]
dim = 2048
n_layers = 27
n_heads = 16
ffn_hidden_dim = 1408

[model.moe]
type = "latent"
latent_dim = 512
num_experts = 256
top_k = 24
shared_experts = 2
```

`top_k = 6` gives the efficiency recipe.

## Config fields

| Field | Default | What it controls |
|-------|---------|------------------|
| `type` | `"standard"` | `"latent"` builds this layer |
| `latent_dim` | `0` | The width the routed experts run at |

With `type = "latent"`, `latent_dim` must be a positive multiple of 8, at
most `model.dim`: the routed experts run through grouped GEMMs, whose bf16
and fp16 rows must span a multiple of 16 bytes. Every other `type` leaves
it at 0, and a nonzero value there is refused with a message that names
`type = "latent"` (see
[Validation rules](../configuration/validation-rules.md#modelconfig)). A
dense model (`num_experts = 0`) checks neither. All other `[model.moe]`
fields mean what they mean for the `"standard"` layer.

## With the rest of KempnerForge

- **Initialization.** `latent_down` is drawn at `model.init_std` and
  `latent_up` at the residual scale `init_std / sqrt(2 * n_layers)`, as
  `o_proj` and `down_proj` are. The routed experts, packed or not, are
  drawn after both projections, so one seed gives both layouts the same
  weights (see
  [Model § Weight initialization](../architecture/model.md#weight-initialization)).
- **Expert parallelism.** The all-to-all moves `latent_dim`-wide rows.
  The projections are not experts: every expert-parallel rank holds a
  copy of them, as of the router and the shared experts, and their
  gradients are averaged over the expert-parallel group with those (see
  [Expert parallelism](../distributed/expert-parallelism.md)).
- **Tensor parallelism.** As in the `"standard"` layer, the MoE layer has
  no tensor-parallel plan, so the projections, like the experts, stay
  whole on every tensor-parallel rank.
- **FP8.** The filter keeps `latent_down` and `latent_up` out of the
  conversion by name, with the experts, the shared experts and the router
  (see [MoE + FP8](moe-fp8.md#why-a-latent-layers-projections-are-excluded)).
- **MoT and MoMa.** A MoT model builds one latent layer per modality. A
  MoMa run builds its own expert-choice experts and refuses any `type`
  but `"standard"`.
- **Estimates.** `num_params_estimate` and the MFU's FLOPs per token count
  the routed experts at `latent_dim` and add the two projections (see
  [MFU](../metrics-and-profiling/mfu.md#moe)).
- **HF conversion.** `convert_checkpoint` writes and reads Mixtral's
  experts, the `"standard"` layer's tensors, which have no place for the
  projections or for experts at `latent_dim`, so it refuses a latent model
  both ways, before anything is read, even with `--no-architecture-check`
  (see [HF conversion](../checkpointing/hf-conversion.md)).
