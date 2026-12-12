# Mixture of Experts

KempnerForge's MoE implementation covers Mixtral-style (softmax top-k,
Switch aux loss) and DeepSeek-V3-style (sigmoid top-k with bias-based
balancing) routing. Everything MoE-specific lives under
[`kempnerforge/model/moe.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/moe.py)
and
[`kempnerforge/model/router.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/router.py);
the distributed mechanics (all-to-all, expert parallelism) live under
{doc}`../distributed/index`.

## What's on this section

- [**Routers**](routers.md) — `softmax_topk` vs `sigmoid_topk`, registry
  selection, shared-expert composition.
- [**Aux loss and balancing**](aux-loss-and-balancing.md) — Switch-style
  aux loss, bias-based EMA balancing, sequence-level aux loss,
  per-expert gradient scaling.
- [**Capacity and dispatch**](capacity-and-dispatch.md) — capacity
  factor, token drop policy, grouped GEMM vs sequential path, packed
  experts.
- [**MoE + FP8**](moe-fp8.md) — which Linears get excluded from Float8
  conversion and why.
- [**LatentMoE**](latent-moe.md): the `"latent"` MoE layer type, whose
  routed experts run at a narrower width, `moe.latent_dim`.

## Config at a glance

The MoE fields form the `[model.moe]` table (`ModelConfig.moe`, a `MoEConfig`):

```toml
[model.moe]
num_experts = 8
top_k       = 2
```

On the command line they are `--model.moe.<field>=<value>`, such as
`--model.moe.top_k=4`.

| Field | Default | What it controls |
|-------|---------|------------------|
| `num_experts` | `0` | `>0` enables MoE layers |
| `top_k` | `2` | Number of experts each token routes to |
| `router` | `"softmax_topk"` | Router type (see [Routers](routers.md)) |
| `type` | `"standard"` | MoE layer type, a builder registered under `moe` (see [MoE layer type](#moe-layer-type)) |
| `latent_dim` | `0` | Width the routed experts of `type = "latent"` run at, a positive multiple of 8 up to `dim`; `0` with every other type (see [LatentMoE](latent-moe.md)) |
| `frequency` | `1` | Every Nth layer is MoE; others are dense |
| `shared_experts` | `0` | Number of experts applied to every token on top of routed, built as one MLP that many times the expert width (see [Routers § Shared experts](routers.md#shared-experts)) |
| `capacity_factor` | `0.0` | `>0` caps the routes each expert keeps across its top-`k` slots (see [Capacity and dispatch](capacity-and-dispatch.md)) |
| `aux_loss_weight` | `0.01` | Coefficient on `aux_loss` added to main loss |
| `packed_experts` | `false` | Packed weight tensors instead of `ModuleList` |
| `gradient_scale` | `false` | Per-expert output scaling by utilization |
| `sequence_aux_loss_weight` | `0.0` | Sigmoid-only: sequence-level balance penalty |
| `bias_schedule` | `"constant"` | Sigmoid-only: bias update rate schedule |
| `expert_ffn_multiplier` | `1.0` | Per-expert FFN hidden = `multiplier × dense FFN`; `0.5` = fine-grained, so top-2 matches the dense FFN's activated FLOPs |
| `router_z_loss_weight` | `0.0` | `>0` adds the ST-MoE router z-loss `(logsumexp logits)²` to stabilize router logits (see [Aux loss and balancing](aux-loss-and-balancing.md)) |

All fields live in
[`kempnerforge/config/model.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/model.py)
(`MoEConfig`). The flat names they had under `[model]` before, `num_experts` and
`moe_<field>` such as `moe_top_k`, still load with a deprecation warning; `type`
and `latent_dim` never had one. See
[Config sections § `[model.moe]`](../configuration/config-sections.md#modelmoe-moeconfig-all-defaults-produce-a-dense-model).

## MoE layer placement

`moe.frequency = 1` makes every transformer block an MoE block.
`moe.frequency = 2` alternates dense / MoE layers, matching the
DeepSeek-V2/V3 recipe. The dense layers use a plain `SwiGLUMLP`; only
the MoE blocks hit the routing, dispatch, and aux-loss machinery on
this section.

## MoE layer type

Each MoE block builds its layer with `build_moe_layer(config)`, once per
modality in a MoT block: it calls the builder registered under `moe` for
`moe.type`. Core's `"standard"` is the `MoEMLP` this section describes,
built by `build_moe` from the `[model.moe]` settings. Core's `"latent"` is
a `LatentMoEMLP`, which runs the routed experts at `moe.latent_dim` (see
[LatentMoE](latent-moe.md)). A plugin can
register another layer, an `MoEMLP` or a subclass of it, and build its
router with `build_router`; see
[Build a model § Register an MoE layer](../how-to/build-a-model.md#register-an-moe-layer).
On an MoE model a `type` or `router` that nothing registers fails to
load, and a MoMa run, whose expert-choice experts the registry does not
build, refuses any `type` but `"standard"`.

## Cross-section constraints

- **MoE + TP on experts**: not supported. Expert weights stay replicated
  across the TP group.
- **MoE + PP**: not supported — the config validator raises in
  `JobConfig.validate`.
- **MoE + EP**: supported. `moe.num_experts` must be divisible by
  `ep_world_size`, and VLMs whose config class keeps
  `supports_expert_parallel` off (`mot`, `moma`, and a plugin's arch until
  it turns it on) are rejected (see
  [Validation rules § Expert parallel](../configuration/validation-rules.md#expert-parallel)).
  See [Expert parallelism](../distributed/expert-parallelism.md).
- **MoE + FP8**: supported with exclusions. Experts, shared expert,
  router gate, and a latent layer's two projections stay bf16 (see
  [MoE + FP8](moe-fp8.md)).

## Pages

```{toctree}
:maxdepth: 1

routers
aux-loss-and-balancing
capacity-and-dispatch
moe-fp8
latent-moe
```

## See also

- [Expert parallelism](../distributed/expert-parallelism.md) — the
  all-to-all dispatch/combine used when `ep_world_size > 1`.
- [MoE experiments](../how-to/moe-experiments.md) — end-to-end workflow
  and diagnosis recipes.
- [Validation rules](../configuration/validation-rules.md) — cross-section
  config checks (MoE + PP unsupported, `moe.num_experts % ep == 0`).
- [Benchmarks § MoE Expert Parallelism](../reference/benchmarks.md#moe-expert-parallelism)
  — measured throughput across EP sizes.
