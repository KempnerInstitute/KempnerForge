# Routers

KempnerForge ships two routers, registered under the `"router"` category
of the component registry:

| Registry key | Class | Style |
|--------------|-------|-------|
| `softmax_topk` | [`SoftmaxTopKRouter`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/router.py) | Mixtral — softmax probabilities + Switch-Transformer aux loss |
| `sigmoid_topk` | [`SigmoidTopKRouter`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/router.py) | DeepSeek-V3 style: per-expert sigmoid scores and bias balancing, with a bias the optimizer never trains |

Both produce the same output shape — `(weights, indices)` of shape
`(num_tokens, top_k)` — so `MoEMLP` works with either. They differ in
*how* load balancing is maintained and *what* loss signal (if any) gets
added to the training loss.

## `SoftmaxTopKRouter` — Mixtral-style

```python
# kempnerforge/model/router.py — forward
logits = self.gate(x)                                # (T, E)
probs  = F.softmax(logits, dim=-1)                   # (T, E)
weights, indices = torch.topk(probs, k=self.top_k)   # (T, K)
weights = weights / weights.sum(dim=-1, keepdim=True)
```

Each token gets softmax probabilities over all experts; the top `K`
are kept and renormalized. The auxiliary load-balancing loss is
Switch-Transformer's:

```
L_aux = num_experts · Σ_i (f_i · P_i)
```

where `f_i` is the fraction of tokens assigned to expert *i* (hard
counts, detached) and `P_i` is the mean softmax probability for
expert *i* (differentiable through the gate). Gradient flows through
`P_i` and pushes the gate to lower scores for over-utilized experts.

`self.aux_loss` is updated on every forward; the training loop picks
it up via `Transformer.get_moe_aux_loss()` and adds
`moe.aux_loss_weight · aux_loss` to the main loss (see
[Aux loss and balancing](aux-loss-and-balancing.md)).

**Use when**: default, Mixtral-style runs, or when you want the
balancing signal explicit in the loss. The aux loss coefficient is
well-studied territory (Switch set 0.01, Mixtral uses similar).

## `SigmoidTopKRouter` — DeepSeek-V3 style

```python
# kempnerforge/model/router.py — forward
logits = self.gate(x)                                # (T, E)
scores = torch.sigmoid(logits + self.expert_bias)    # (T, E) — bias added
weights, indices = torch.topk(scores, k=self.top_k)
weights = weights / weights.sum(dim=-1, keepdim=True)
```

Three things differ from the softmax router:

1. **Sigmoid, not softmax.** Expert scores are independent per expert —
   no competition for normalization. Raising expert *i*'s score doesn't
   lower expert *j*'s.
2. **`expert_bias` is an `nn.Parameter` the optimizer never trains**
   (`requires_grad=False`), added to the logits before sigmoid. Once per
   optimizer step, the training loop moves it from an EMA of per-expert
   utilization summed over the step's micro-batches and all ranks (see
   [Aux loss and balancing § Bias adjustment](aux-loss-and-balancing.md#bias-adjustment)).
3. **No auxiliary loss by default.** `self.aux_loss = 0.0` unless
   `sequence_aux_loss_weight > 0` (opt-in lightweight balance penalty,
   covered on the aux-loss page).

The claim from DeepSeek-V3 is that bias-based balancing reaches
uniform expert utilization without injecting a balance-loss gradient
into the main loss — so the routed experts learn a slightly cleaner
signal. Empirically both approaches train; the sigmoid router is the
one you pick when chasing DeepSeek-V3's recipe specifically.

**Use when**: DeepSeek-V3-style routing (the bias rule and gate weights differ from the paper's; see [Aux loss and balancing](aux-loss-and-balancing.md)), or long MoE runs where
auxiliary-loss coefficient tuning is annoying and you want the
balancer off the main loss path.

## Side effects

Both routers store two tensors as forward-time side effects (and a
training forward of the sigmoid router also adds its expert counts to
`pending_counts`, which balancing consumes):

```python
self.aux_loss:       torch.Tensor  # scalar, picked up by Transformer.get_moe_aux_loss()
self.expert_counts:  torch.Tensor  # (num_experts,), picked up by get_expert_counts()
```

A MoT model has one router per modality in each MoE layer:
`get_moe_aux_loss()` sums every one of them, and their counts come
from `get_mot_expert_counts()`, keyed by layer and modality, since
`get_expert_counts()` covers flat MoE layers only.

`expert_counts` holds per-expert token counts (hard, detached) for the
most recent forward. It's how hot/cold expert diagnosis works — see
[MoE experiments § Hot/cold expert diagnosis](../how-to/moe-experiments.md).

Under `activation_checkpointing = "full"` the backward runs each block's
forward again, routers included. That recompute sets none of these: the
attributes and the sigmoid router's `pending_counts` stay as the forward
set them, and it routes every token as the forward did (see
[Parallelism order § Activation checkpointing](../architecture/parallelism-order.md#4--activation-checkpointing-before-fsdp)).
Once the training loop has added the routers' losses to the loss, it
detaches `aux_loss` and `z_loss`, so that a term the loss leaves out,
such as the z-loss at weight 0, keeps no graph.

## Builders

Builders live in the same file and are registered at import time:

```python
# kempnerforge/model/router.py
def _build_softmax_topk(dim, num_experts, top_k): ...
def _build_sigmoid_topk(dim, num_experts, top_k, **kwargs): ...

registry.register("router", "softmax_topk", _build_softmax_topk)
registry.register("router", "sigmoid_topk", _build_sigmoid_topk)
```

Selection is config-driven:

```toml
[model.moe]
num_experts = 8
top_k       = 2
router      = "sigmoid_topk"   # or "softmax_topk" (default)
```

[`build_router()`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/moe.py)
forwards the right kwargs to whichever router is selected (only
`sigmoid_topk` consumes `sequence_aux_loss_weight` and
`bias_schedule`). Every MoE layer builder makes its router there,
`build_moe` included, so each registered router works with each layer
`moe.type` names. On an MoE model, a `router` that nothing registers
fails to load with a `ValueError` listing the registered names; a
plugin's router is registered by listing its module in `plugins`.

## Shared experts

Independent of the router. `moe.shared_experts = N` adds `N` shared
experts that run on **every token**; their output is *added* to the
routed experts' weighted sum:

```python
# kempnerforge/model/moe.py — MoEMLP.forward
output = routed_experts_forward(...)        # (B, L, D) from top-k routing
if self.shared_expert is not None:
    output = output + self.shared_expert(x_flat)
```

The `N` shared experts are built as **one** `SwiGLUMLP` (or
`StandardMLP`) whose hidden width is `N` times the routed expert's,
`N × computed_expert_ffn_hidden_dim`. Hidden units do not interact, so
this MLP computes exactly the sum of `N` separate expert-width MLPs:
the rows of its input projections (`gate_proj` and `up_proj` under
SwiGLU, `up_proj` otherwise) and the columns of its `down_proj` are
theirs, stacked. DeepSeek-V2/V3 build theirs the same way (in Hugging
Face, `intermediate_size = moe_intermediate_size * n_shared_experts`).
The state-dict keys stay `mlp.shared_expert.*` for every `N`, so
checkpoints saved with `moe.shared_experts = 1` load unchanged; the
shapes grow with `N`, so a checkpoint loads only into a model built
with the same `N`. A negative `N` is rejected at config load and by
`build_moe`.

Under [Muon](../training/optimizers.md#muon) the fused MLP is one
matrix per projection, and it stays on Muon for every `N`: Muon routes
by module, not by shape. With `muon_orthogonalize = "exact"`, or without
sharding, it is orthogonalized as a whole rather than as `N` expert
matrices; under the default `"local"`, each rank orthogonalizes its
own FSDP2 row shard and takes the update scale from the shard's shape.
The default `muon_adjust_lr = "original"` scales an update by
`sqrt(max(1, rows / cols))`, which offsets the smaller entries of the
taller orthogonalized matrix, so the per-entry update stays near one
expert's. `down_proj` is wider, so its factor is 1, and its per-entry
update is about `1/sqrt(N)` of one expert's. On
`configs/model/moe_small.toml` with `N = 3`, `gate_proj` and `up_proj`
are 21504 × 2048 and `down_proj` is 2048 × 21504.

DeepSeek's original motivation: the shared expert absorbs the
"universal" capacity so routed experts can specialize. In practice,
`moe.shared_experts=1` with `sigmoid_topk` reproduces the DeepSeek-V3
pattern (DeepSeek-V2-Lite uses 2); `0` (the default) is Mixtral-style
"all experts are routed."

## Picking a router

|  | `softmax_topk` | `sigmoid_topk` |
|---|---|---|
| Balance mechanism | Auxiliary loss adds a term to main loss | EMA-driven bias adjustment; no loss term (by default) |
| Coefficient to tune | `moe.aux_loss_weight` (typical 0.01) | `bias_update_rate` (0.001 default) + optional `sequence_aux_loss_weight` |
| Best for | Mixtral baseline, pre-tuned aux-loss recipes | DeepSeek-V3-style routing, minimal main-loss interference |
| Aux-loss-free | No — aux loss always non-zero | Yes by default |
| Shared experts | Works, but less common in published recipes | Standard DeepSeek pattern (`moe.shared_experts = 1`) |

## See also

- [Aux loss and balancing](aux-loss-and-balancing.md) — how the two
  routers' balance signals flow into training.
- [Capacity and dispatch](capacity-and-dispatch.md) — what happens to
  the `(weights, indices)` tuple after routing.
- [MoE + FP8](moe-fp8.md) — why `router.gate` is excluded from
  Float8 conversion.
- [Registry](../configuration/registry.md) — how the `"router"`
  category fits with the other registry categories.
- [MoE experiments](../how-to/moe-experiments.md) — end-to-end
  workflow using one or both routers.
