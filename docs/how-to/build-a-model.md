# Build a model

KempnerForge builds a `Transformer` from a `ModelConfig` via a
component registry. Its `mlp`, `moe`, `router`, `norm` and `model` categories
build the model and `optimizer`, `scheduler` and `loss` train it, each
swappable by name; [Registry](../configuration/registry.md) lists every
category. This page walks through the common cases: choose the
activation, flip on MoE, toggle QK-norm, and register your own MLP
variant.

## The minimal model

```python
from kempnerforge.config import load_config
from kempnerforge.distributed import init_distributed
from kempnerforge.distributed.parallel import build_parallel_model

config  = load_config("configs/train/debug.toml")
mesh    = init_distributed(config.distributed)
model   = build_parallel_model(config.model, device="cuda", device_mesh=mesh)
```

[`build_parallel_model`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py)
looks up `config.model.model_type` (default `"transformer"`) in the
`model` registry, constructs a `Transformer`, and applies parallelism
in the canonical
[5-step order](../architecture/parallelism-order.md). Only a text run
without pipeline parallelism reads `model_type`: a VLM run builds core's
`Transformer` inside its wrapper and a pipeline-parallel run builds each
stage from its blocks, so `JobConfig` refuses another `model_type`
there (see
[Validation rules](../configuration/validation-rules.md#model-type)). The
`Transformer` itself is composition:

```
TokenEmbedding
→ [TransformerBlock × n_layers]          # attention + MLP (or MoE)
→ RMSNorm
→ OutputHead (tied or separate)
```

Every sub-component it uses is pulled from a registry at import time.

## Registry categories

```python
# Every category follows the same register(cat, name, fn) pattern
# kempnerforge/config/registry.py
registry.register("norm",      "rmsnorm",    _build_rmsnorm)
registry.register("norm",      "layernorm",  _build_layernorm)
registry.register("mlp",       "swiglu",     _build_swiglu)
registry.register("mlp",       "standard_gelu", _build_standard_gelu)
registry.register("mlp",       "standard_relu", _build_standard_relu)
registry.register("router",    "softmax_topk",  _build_softmax_topk)
registry.register("router",    "sigmoid_topk",  _build_sigmoid_topk)
registry.register("moe",       "standard",      _build_standard_moe)
registry.register_model("transformer")(Transformer)
# + optimizer, scheduler, loss (see Registry reference)
```

Full list and the registration mechanics:
[Registry](../configuration/registry.md).

## Swap the activation / MLP flavor

```toml
[model]
activation = "silu"    # "silu" (SwiGLU), "gelu", or "relu"
```

The activation string maps to an MLP registry key:

| `activation` | MLP class | Projections |
|--------------|-----------|:-----------:|
| `silu` | `SwiGLUMLP` | 3 (gate + up + down) |
| `gelu` | `StandardMLP` | 2 (up + down) |
| `relu` | `StandardMLP` | 2 (up + down) |

```python
# kempnerforge/model/mlp.py — build_mlp
_ACTIVATION_TO_MLP = {"silu": "swiglu", "gelu": "standard_gelu", "relu": "standard_relu"}

def build_mlp(dim, hidden_dim, activation="silu"):
    key = _ACTIVATION_TO_MLP.get(activation, activation)
    return registry.get("mlp", key)(dim, hidden_dim)
```

No other config knob decides the MLP — change `activation` and the
right class gets built.

## Flip a model to MoE

```toml
[model.moe]
num_experts = 8     # >0 enables MoE layers
top_k       = 2
router      = "sigmoid_topk"   # or "softmax_topk"
frequency   = 1                # every layer; 2 = alternating dense/MoE
type        = "standard"
```

`TransformerBlock.__init__` picks MoE per-layer based on
`config.is_moe` and `moe.frequency`:

```python
# kempnerforge/model/transformer.py — TransformerBlock.__init__
use_moe = config.is_moe and ((layer_idx + 1) % config.moe.frequency == 0)
if use_moe:
    self.mlp = build_moe_layer(config)
else:
    self.mlp = build_mlp(...)
```

With `moe.frequency = 2`, odd-indexed layers (1, 3, 5…) are MoE and
the rest are dense. `build_moe_layer` builds the layer `moe.type` names
with the builder registered under `moe`, as `MoTBlock` does for each
modality; core's `standard` is `build_moe` with the `[model.moe]`
settings. See [MoE § overview](../moe/index.md), and
[Register an MoE layer](#register-an-moe-layer) for a layer of your own.

## Toggle QK-norm

```toml
[model]
qk_norm = true    # Gemma / DeepSeek-V3 style per-head RMSNorm on Q/K before RoPE
```

When set, `Attention.__init__` adds `self.q_norm` and `self.k_norm`
(RMSNorm on `head_dim`, with `eps = model.norm_eps`) and applies them
per-head before RoPE:

```python
# kempnerforge/model/attention.py — Attention.__init__
if qk_norm:
    self.q_norm = RMSNorm(head_dim, eps=norm_eps)
    self.k_norm = RMSNorm(head_dim, eps=norm_eps)
```

Default is `false` (plain Llama / Mixtral). Flip it on for
reproductions of Gemma or DeepSeek-V3.

## Swap the norm

```toml
[model]
norm_type = "rmsnorm"    # or "layernorm"
norm_eps  = 1e-5
```

Used by both the attention pre-norm and the MLP pre-norm on every
block (cross-attention blocks included), plus the final norm before the
output head; `norm_eps` also sets the q/k norms, which are always RMSNorm.
Same two keys (`rmsnorm`, `layernorm`) — flip via config, no code change.

## Register a new MLP variant

All five component categories pulled from the registry at block
construction (`mlp`, `moe`, `router`, `norm`, `model`) accept new entries at
import time. Example — a gated MLP with a custom gate function:

```python
# my_project/mlp_variants.py
import torch.nn as nn
from kempnerforge.config import registry

class MyCustomMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.up   = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)
        # ... whatever you want ...

    def forward(self, x):
        return self.down(self.up(x).tanh())   # or your gate

def _build_my_mlp(dim: int, hidden_dim: int) -> MyCustomMLP:
    return MyCustomMLP(dim, hidden_dim)

registry.register("mlp", "my_mlp", _build_my_mlp)
```

List the module in the config's `plugins` key, so `load_config` imports
it before it reads `[model]`, then:

```toml
plugins = ["my_project.mlp_variants"]

[model]
activation = "my_mlp"   # matches the registry key
```

The activation-name → MLP-key mapping covers `silu`/`gelu`/`relu`; any
other string is looked up directly in the `"mlp"` category, so your
key just works in dense layers. Two limits apply:

- **Not inside MoE experts.** With `moe.num_experts > 0` the config is
  rejected: the MoE expert kernels (grouped GEMM, packed experts and
  expert parallelism; MoT's MoE layers included) compute core's SwiGLU
  or standard MLP from the expert weights instead of calling your
  module. MoMa's experts do call it, so a MoMa run can use it.
- **Not core's own keys.** `activation = "swiglu"`, `"standard_gelu"`
  or `"standard_relu"` is rejected; use `silu`, `gelu` or `relu`,
  which select those MLPs.

```{note}
The registry is a global singleton. If the module containing the
`register()` call wasn't imported before `load_config`, the loader
rejects `activation = "my_mlp"` with a `ValueError` that lists the
registered `mlp` names. List the module in `plugins`, or import it at
the top of your entry point before it calls `load_config`.
```

## Register an MoE layer

`model.moe.type` names the MoE layer every MoE block builds, a builder
registered under `moe`. The builder takes the `ModelConfig` and returns
an `MoEMLP` or a subclass of it. A module such as
`my_project/moe_layers.py`:

```python
import torch.nn as nn
from kempnerforge.config import registry
from kempnerforge.model.mlp import build_mlp
from kempnerforge.model.moe import MoEMLP, build_router

class MyMoE(MoEMLP):
    pass

def _build_my_moe(config) -> MyMoE:
    moe = config.moe
    router = build_router(
        config.dim,
        moe.num_experts,
        moe.top_k,
        router_type=moe.router,
        sequence_aux_loss_weight=moe.sequence_aux_loss_weight,
        bias_schedule=moe.bias_schedule,
    )
    experts = nn.ModuleList(
        build_mlp(config.dim, config.computed_expert_ffn_hidden_dim, config.activation)
        for _ in range(moe.num_experts)
    )
    return MyMoE(router, experts)

registry.register("moe", "my_moe", _build_my_moe)
```

```toml
plugins = ["my_project.moe_layers"]

[model.moe]
num_experts = 8
top_k       = 2
type        = "my_moe"
```

- **The layer is an `MoEMLP`.** Expert and tensor parallelism,
  activation checkpointing, weight init, the checkpoint's expert
  layout, and the model's MoE losses and expert counts find MoE layers
  by that class, so a builder that returns anything else raises
  `TypeError` when the block is built.
- **`build_router` builds the router.** It looks `moe.router` up in the
  `router` registry and gives `sigmoid_topk` its two extra settings, as
  core's layer does, so every registered router works with the new
  layer.
- **The name is checked when the config loads.** On an MoE model
  `JobConfig` refuses a `moe.type` or `moe.router` that nothing
  registers, with a `ValueError` that lists the registered names. A
  MoMa run builds its own expert-choice experts, so it refuses any
  `moe.type` but `standard`.

## Mark what Muon leaves to AdamW

With `optimizer.name = "muon"`, Muon orthogonalizes the weight of every
`nn.Linear` and, one expert at a time, the packed expert weights of every
`MoEMLP`, and leaves the other parameters to its AdamW fallback (see
[Optimizers § `muon`](../training/optimizers.md#muon)). A module keeps its
parameters on the fallback by setting `muon_exempt`: `OutputHead` sets
`"always"`, and the routers set `"router"`, which keeps a gate on AdamW
unless `optimizer.muon_router = true`. A model registered with
`registry.register_model` whose head or MoE block is built from its own
classes marks them the same way:

```python
import torch.nn as nn
from kempnerforge.model.router import SoftmaxTopKRouter

class MyModel(nn.Module):
    def __init__(self, dim: int, vocab_size: int, num_experts: int) -> None:
        super().__init__()
        self.router = SoftmaxTopKRouter(dim, num_experts, top_k=2)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.muon_exempt = "always"
```

The in-tree router needs nothing: its class sets `"router"`. A head
class of your own can set `muon_exempt = "always"` as a class attribute
instead. The marker covers the module's submodules, and an unmarked
`nn.Linear` head is orthogonalized like any hidden matrix.

## What's *not* registered

`TransformerBlock` itself is **hardcoded**, not registered. There's no
`"block"` category. If you want a new block variant (e.g., parallel
attention+MLP à la PaLM, or a different residual pattern), you fork
`kempnerforge/model/transformer.py` and edit `TransformerBlock`.

Similarly, attention is hardcoded — the QK-norm toggle is the only
attention variant reachable from config.

This is deliberate: block-level topology changes are rare and touch
the forward signature (e.g., what gets passed between attention and
MLP), so a config toggle would leak into every block. If you find
yourself wanting a new block registered, open an issue — it's a
design question, not a quick registry addition.

## Full model-construction path

```
load_config()  → JobConfig with a ModelConfig
    ↓
build_parallel_model(model_config, device, mesh, ...)
    ├─ registry.get_model(config.model_type)       → Transformer
    ├─ Transformer(config)
    │     └─ TransformerBlock(config, layer_idx)   × n_layers
    │           ├─ build_norm(norm_type, dim)      ← registry["norm"]
    │           ├─ Attention(..., qk_norm=...)     ← hardcoded class
    │           └─ MLP per block (choice by config.is_moe and moe.frequency):
    │                 build_mlp(activation, ...)   ← registry["mlp"]
    │              OR build_moe_layer(config)      ← registry["moe"] by moe.type;
    │                                                core's "standard" is build_moe:
    │                                                registry["router"] for the
    │                                                router + registry["mlp"] for
    │                                                each expert
    ├─ apply_float8(...)            [if compute_precision == "fp8"]
    ├─ apply_tensor_parallel(...)   [if tp > 1]
    ├─ apply_expert_parallel(...)   [if ep > 1]
    ├─ apply_ac(...)                [if activation_checkpointing]
    └─ fully_shard(...)             [FSDP2]
```

Every box that isn't "hardcoded class" goes through a registry lookup.
Pipeline parallelism (not shown) is applied outside this flow — it
splits the model into stages in `training/entry.py::build_model` *before*
`build_parallel_model` runs on each stage.

## See also

- [Registry](../configuration/registry.md) — the singleton itself,
  registration semantics, `get_model` / `get_optimizer` shortcuts.
- [Configuration § `[model]`](../configuration/config-sections.md) —
  every `ModelConfig` field with its default.
- [Architecture § Model](../architecture/model.md) — what the
  Transformer actually does at forward time.
- [Parallelism order](../architecture/parallelism-order.md) — what
  `build_parallel_model` does after it constructs the `Transformer`.
- [MoE § overview](../moe/index.md) — the full MoE wiring when
  `moe.num_experts > 0`.
