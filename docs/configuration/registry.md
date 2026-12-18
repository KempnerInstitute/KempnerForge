# Registry

The component registry is a two-level map
`category → name → builder`, lives in
[`kempnerforge/config/registry.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/registry.py),
and is the single indirection that lets configs pick components by
string. Seventeen categories ship populated: fifteen hold components
that a config field selects, and two hold declarations that adapters
register with. You can add your own builder under any component
category (or create a new category) without touching the core
training loop.

```python
from kempnerforge.config.registry import registry

registry.register("mlp", "my_mlp", builder_fn)
model = registry.get("mlp", "my_mlp")(dim=4096, hidden_dim=11008)
```

`register(category, name, obj)` fails fast on duplicate names, with a
`ValueError` naming the module that registered the name and the module
registering it again, each with the module that defines the registered
function or class when that is another one (a shared helper or an
`__init_subclass__` hook registers for every plugin that uses it);
`get` raises `KeyError` with an "Available: […]" hint when a name is
missing; `list(category)` returns registered names; `unregister(category, name)`
removes an entry and returns it, raising the same `KeyError` when the name
is missing (an adapter's `accepts` and `output_num_tokens` declarations go
with it).

## Categories

| Category | Registered keys | Selected by config field | Decorator |
|----------|-----------------|--------------------------|-----------|
| `model` | `transformer` | `model.model_type` | `register_model` |
| `optimizer` | `adamw`, `lion`, `muon`, `schedule_free_adamw` | `optimizer.name` | `register_optimizer` |
| `scheduler` | `cosine`, `linear`, `wsd`, `constant`, `rex`, `none` | `scheduler.name` | `register_scheduler` |
| `loss` | `cross_entropy`, `chunked_cross_entropy` | `train.loss_fn` | `register_loss` |
| `norm` | `rmsnorm`, `layernorm` | `model.norm_type`, `adapter.pre_norm` | none |
| `moe` | `standard`, `latent` | `model.moe.type` | none |
| `router` | `softmax_topk`, `sigmoid_topk` | `model.moe.router` | none |
| `mlp` | `swiglu`, `standard_gelu`, `standard_relu` | `model.activation` (mapped) | none |
| `adapter` | `mlp_2layer`, `linear`, `avgpool`, `concatpool`, `attentional_pool` | `adapter.type` | `register_adapter` |
| `vision_encoder` | `random`, `siglip2`, `clip` | `vision_encoder.type` | `register_vision_encoder` |
| `vlm_config` | `joint_decoder`, `cross_attention`, `mot`, `moma` | `vlm.arch` | `register_vlm_config` |
| `modality_strategy` | `joint_decoder`, `cross_attention`, `mot`, `moma` | `vlm.arch` | `register_modality_strategy` |
| `video_dataset` | `webvid` | `video.dataset_type` | `register_video_dataset` |
| `sampling_policy` | `uniform` | `video.sampling_policy` | `register_sampling_policy` |
| `dyn_ckpt_strategy` | `power2` | `checkpoint.dyn_ckpt_window.strategy` | `register_dyn_ckpt_strategy` |
| `adapter_accepts` | `avgpool`, `concatpool` | `adapter.type` | none: the `accepts` argument of `register_adapter` |
| `adapter_output_num_tokens` | `attentional_pool`, `avgpool`, `concatpool` | `adapter.type` | none: the `output_num_tokens` argument of `register_adapter` |

`vlm.arch` names an entry in two categories: the loader builds the
`[vlm]` section as the `vlm_config` class registered under that name,
and the VLM build prepares the model's inputs with the
`modality_strategy` registered under it. A new arch registers both.

A `vlm_config` class is checked twice: when it is built, and again by
`JobConfig.validate`, which runs the class's `check()` method when it
defines one and otherwise runs its `__post_init__` again (see
[Validation rules](validation-rules.md)). A class whose `__post_init__`
fills or converts a value, logs, appends to a list or takes an `InitVar`
therefore puts its checks, the inherited ones included, in a `check()`
that sets nothing, and calls it from `__post_init__`. Otherwise
`validate` does those things again, or raises a `TypeError` for the
`InitVar`.

The last two categories hold declarations, not components.
`register_adapter` files an adapter's `accepts` and `output_num_tokens`
arguments, when it passes them, under the adapter's name, and
`AdapterConfig` reads the entries for `adapter.type`; see
[Adapters declare the fields they use](#adapters-declare-the-fields-they-use)
and
[Adapters that pool declare their token count](#adapters-that-pool-declare-their-token-count).

The `mlp` case is the only one that isn't a direct string match:
`build_mlp` in
[`kempnerforge/model/mlp.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/mlp.py)
maps `activation="silu"` → `swiglu`, `"gelu"` → `standard_gelu`,
`"relu"` → `standard_relu` before calling `registry.get("mlp", …)`,
and looks any other `activation` up as an `mlp` key directly.

`scheduler.name`, `model.norm_type` and `model.activation` are typed as
enums (`SchedulerType`, `NormType`, `Activation`), and a built-in name
loads as the enum member. The loader also accepts any other name
registered in the field's category (`scheduler`, `norm`, `mlp`) and
keeps it as a plain string; a name that is neither raises a
`ValueError` listing the members and the registered names. The
registration has to run before `load_config`, which is what the
`plugins` key below is for.

`model.activation` has two limits. Core's own `mlp` keys (`swiglu`,
`standard_gelu`, `standard_relu`) are rejected, with a pointer to the
activation that selects each (`silu`, `gelu`, `relu`), whatever was
imported first. And a plugin's MLP is rejected when `moe.num_experts > 0`:
the MoE expert kernels (grouped GEMM, packed experts, and expert
parallelism, which uses both), MoT's included, compute core's SwiGLU or
standard MLP from the expert weights rather than calling the expert
module. MoMa's experts call each expert module, so a plugin's MLP runs
there as written.

`model.model_type` is a plain string, which `JobConfig` checks against
the `model` category when it is built: `transformer` (core's
`Transformer`) passes whatever was imported, and any other name must be
registered by then, as the modules in `plugins` are, or the config fails
to load with a `ValueError` listing the registered names. Only a text run
without pipeline parallelism builds the model it names
(`build_parallel_model`'s text branch). A VLM run builds core's
`Transformer` inside the VLM wrapper and a pipeline-parallel run builds
each stage from its blocks, so `JobConfig` refuses any other
`model_type` on those runs, and `validate` checks both again (see
[Validation rules](validation-rules.md#model-type)).

`model.moe.type` and `model.moe.router` are plain strings too, which
`JobConfig` checks the same way on an MoE model (`moe.num_experts > 0`),
against the `moe` and `router` categories: core's `standard` and `latent`
layers (see [LatentMoE](../moe/latent-moe.md)) and its `softmax_topk` and
`sigmoid_topk` routers pass whatever was imported.
A dense model checks neither, and a MoMa run, which builds its own
expert-choice experts, refuses any `moe.type` but `standard` (see
[Validation rules](validation-rules.md#moe-type-and-router)). See
[An MoE layer](#an-moe-layer) for what a `moe` builder takes and returns.

## Consumers

Where each category is looked up in the codebase:

| Category | Call site |
|----------|-----------|
| `model` | `registry.get_model(model_config.model_type)` in [`kempnerforge/distributed/parallel.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py) |
| `optimizer` | `registry.get_optimizer(config.name)` in [`kempnerforge/training/optimizer.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/optimizer.py) |
| `scheduler` | `registry.get_scheduler(name)` in [`kempnerforge/training/scheduler.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/scheduler.py) |
| `loss` | `registry.get_loss(config.loss_fn)` in [`kempnerforge/training/loss.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/loss.py) |
| `norm` | `registry.get("norm", norm_type)` in [`kempnerforge/model/norm.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/norm.py) |
| `moe` | `registry.get("moe", config.moe.type)` in `build_moe_layer`, [`kempnerforge/model/moe.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/moe.py) |
| `router` | `registry.get("router", router_type)` in `build_router`, [`kempnerforge/model/moe.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/moe.py) |
| `mlp` | `registry.get("mlp", key)` in [`kempnerforge/model/mlp.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/mlp.py) |
| `adapter` | `registry.get_adapter(adapter_config.type)` in [`kempnerforge/model/adapter.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/adapter.py) |
| `vision_encoder` | `registry.get_vision_encoder(vision_config.type)` in [`kempnerforge/distributed/parallel.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py) and [`kempnerforge/model/vlm.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/vlm.py) |
| `vlm_config` | `registry.get_vlm_config(arch)` in [`kempnerforge/config/loader.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/loader.py) and in `VLMConfig.for_arch`, [`kempnerforge/config/vlm.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/vlm.py) |
| `modality_strategy` | `registry.get_modality_strategy(vlm.arch)` in [`kempnerforge/model/vlm.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/vlm.py) |
| `video_dataset` | `registry.get_video_dataset(video_config.dataset_type)` in [`kempnerforge/data/video_dataset.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/data/video_dataset.py) |
| `sampling_policy` | `registry.get_sampling_policy(sampling_policy)` in [`kempnerforge/data/video_io.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/data/video_io.py) |
| `dyn_ckpt_strategy` | `registry.get_dyn_ckpt_strategy(self.strategy)` in [`kempnerforge/config/checkpoint.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/checkpoint.py) |
| `adapter_accepts` | `registry.get_adapter_accepts(self.type)` in [`kempnerforge/config/adapter.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/adapter.py) |
| `adapter_output_num_tokens` | `registry.get_adapter_output_num_tokens(self.type)` in [`kempnerforge/config/adapter.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/adapter.py) |

## Registering a new builder

Every component category but `norm`, `moe`, `router` and `mlp` has a decorator,
the `register_<category>` method in the Decorator column above. Those
four are registered with `register("category", "name", fn)` at
module-import time, and the two declaration categories through the
arguments of `register_adapter`. All routes land in the same `_stores`
dict.

### With a decorator

```python
from kempnerforge.config.registry import registry

@registry.register_optimizer("my_adam")
def build_my_adam(param_groups, config, model):
    return MyAdam(param_groups, lr=config.lr, betas=config.betas)
```

Configs then pick it up via `[optimizer] name = "my_adam"`. `build_optimizer`
passes every optimizer builder the decay/no-decay `param_groups`, the
`OptimizerConfig` and the model, so a builder can route parameters by the
module that owns them.

### With `register(...)`

```python
from kempnerforge.config.registry import registry
from kempnerforge.model.norm import RMSNorm

def _build_my_norm(dim, eps):
    return MyNorm(dim, eps=eps)

registry.register("norm", "my_norm", _build_my_norm)
```

Configs then pick it up via `[model] norm_type = "my_norm"`.

### An MoE layer

A `moe` builder takes the `ModelConfig` and returns the MoE layer of one
block, an `MoEMLP` or a subclass of it. `TransformerBlock`, and
`MoTBlock` once per modality, call `build_moe_layer(config)`, which looks
`model.moe.type` up and raises `TypeError` when the builder returns
anything else: expert and tensor parallelism, activation checkpointing,
weight init, the checkpoint's expert layout, and the model's MoE losses
and expert counts find MoE layers by that class. `build_router` builds
the router `model.moe.router` names, as core's `standard` layer does, so
every registered router works with the new layer.

```python
from kempnerforge.config.registry import registry
from kempnerforge.model.moe import MoEMLP, build_router

def _build_my_moe(config):
    moe = config.moe
    router = build_router(
        config.dim,
        moe.num_experts,
        moe.top_k,
        router_type=moe.router,
        sequence_aux_loss_weight=moe.sequence_aux_loss_weight,
        bias_schedule=moe.bias_schedule,
    )
    return MyMoE(router, build_my_experts(config))

registry.register("moe", "my_moe", _build_my_moe)
```

Configs then pick it up via `[model.moe] type = "my_moe"`.

### Adapters declare the fields they use

`build_adapter` passes an adapter builder every `AdapterConfig` field but
`type`, plus `norm_eps`. The builder names the fields it uses as parameters
and swallows the rest with `**_`, and that signature is its declaration:
`AdapterConfig` rejects any other field set away from its default, so a
config cannot ask for a setting the adapter would drop.

```python
from kempnerforge.config.registry import registry

@registry.register_adapter("my_pool")
def build_my_pool(in_dim, out_dim, pool_window=2, **_):
    return MyPool(in_dim, out_dim, pool_window)
```

`my_pool` uses `pool_window`, so `type = "my_pool"` with `pool_heads = 8`
fails to load. An adapter that pools, as this one does, also declares its
token count; see
[Adapters that pool declare their token count](#adapters-that-pool-declare-their-token-count). A parameter counts when it is named after an `AdapterConfig`
field and can be passed by keyword; a positional-only one never receives the
field. A builder with no `**` parameter at all is read the same way. The
builder's own signature counts: a wrapper made with `functools.wraps` is read
as the wrapper, not as the function it wraps, since the wrapper is what
receives the fields.

Pass `accepts` to `register_adapter` when the signature does not tell the
whole story. When the fields in use depend on other fields, `accepts` is a
callable that takes the `AdapterConfig` and returns them as a collection of
names, never a bare string (that fails when the config loads). The built-in
`avgpool` and `concatpool` work this way: they use `activation` and `pre_norm`
only once `hidden_dim > 0` builds their MLP head.

```python
def _my_head_accepts(config):
    if config.hidden_dim > 0:
        return ("hidden_dim", "activation")
    return ("hidden_dim",)

@registry.register_adapter("my_head", accepts=_my_head_accepts)
def build_my_head(in_dim, out_dim, hidden_dim=None, activation="gelu", **_):
    return MyHead(in_dim, out_dim, hidden_dim, activation)
```

`accepts` can also be a plain collection of field names, such as
`accepts=("pool_window",)`. A builder whose `**` parameter has any other name
(`**kwargs`) may read fields from it, so its signature says nothing: without
`accepts` that adapter accepts every field, and its builder receives them
all. A declaration that names a field `AdapterConfig` does not have fails
when the config loads.

### Adapters that pool declare their token count

When `vision_encoder.num_tokens` is set, the config checks, before any module
exists, that the image tokens plus `vlm.max_text_len` fit `model.max_seq_len`
(when `JobConfig` is built) and `train.seq_len` (in `JobConfig.validate`). It
counts an image's tokens with `AdapterConfig.output_num_tokens`, which
calls the `output_num_tokens` declaration the adapter registered with and
returns the count that declaration returns. The declaration is a callable that
takes the `AdapterConfig` and the encoder's tokens per image and returns the
tokens the adapter emits. An adapter that registers none keeps the count, as
the projection adapters do, so an adapter that pools declares its count. The
built-in `avgpool`, `concatpool` and `attentional_pool` declare theirs with
`pooled_token_count`, which a plugin that pools a square patch grid the same
way can use too:

```python
from kempnerforge.model.adapter import pooled_token_count

def _my_pool_tokens(config, num_input_tokens):
    return pooled_token_count(num_input_tokens, config.pool_window)

@registry.register_adapter("my_pool", output_num_tokens=_my_pool_tokens)
def build_my_pool(in_dim, out_dim, pool_window=2, **_):
    return MyPool(in_dim, out_dim, pool_window)
```

The declaration must agree with the built module's `output_num_tokens`, which
the model build uses to size the residual stream and to check
`model.max_seq_len` again. Without it, the config checks count `my_pool`'s
tokens unpooled and can reject a `model.max_seq_len` that the pooled tokens
fit. A declaration that is not callable fails at registration with
`TypeError`.

### Making sure the module runs

Registration happens at import. If nothing imports the module that
calls `registry.register`, the entry never lands. Typical approach:

- Put the new builder in a module under
  `kempnerforge/<subsystem>/`, and add an import in that package's
  `__init__.py` (or the existing module the training loop already
  pulls in). Existing example:
  [`kempnerforge/model/norm.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/norm.py)
  registers at module scope, and
  [`kempnerforge/model/__init__.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/__init__.py)
  imports it so the registration runs.
- Third-party code (not landed in `kempnerforge/`) can import its
  registration module explicitly before calling `load_config` or
  `build_parallel_model`, or declare it in the `plugins` config key
  below.

### The `plugins` config key

`plugins` is a top-level list of module paths that `load_config` imports
*before* the TOML is applied to the dataclasses:

```toml
plugins = ["my_project.components"]

[video]
dataset_type = "my_corpus"   # registered by the module above
```

That ordering is the point: the `__post_init__` validators that resolve
a name against the registry (`video.dataset_type`, `adapter.type`,
`vision_encoder.type`, `model.model_type`, `model.moe.type`,
`model.moe.router`, …) and the loader's check of
`scheduler.name`, `model.norm_type` and `model.activation` run during the
overlay, so a later import would be too late. It keeps experiments
standalone: a run registers its own components without any core module
importing them.

Modules have to be on `sys.path`. The launch directory is *not* — a
module that sits next to the run needs `PYTHONPATH=<its dir>`. A module
inside the repository resolves because a `uv sync` editable install puts
the repo root on `sys.path`; anything outside the repo must be installed
or on `PYTHONPATH`. A missing or failing module raises a
`ValueError` naming it, and `--plugins=["pkg.mod"]` overrides the TOML
list like any other field.

A plugin that registers a name another module already registered fails
the same way, and the error names both modules. Some categories are
filled only when core first imports the module that registers them, so
a plugin imported earlier takes the name, and the error is raised at
that later import instead, still naming the plugin as the owner.

Four rules for plugin authors, all from the distributed contract:

- **Register the same thing on every rank.** `load_config` runs on every
  rank before `init_distributed`, so all ranks import the same list in
  the same order. Never branch registration on rank, host, or cwd —
  ranks would build different modules and the DCP load would mismatch.
- **Do not consume global RNG at import time.** Seeding happens just
  after the config load, so today it is harmless, but it is not a
  guarantee to lean on.
- **No blocking I/O or collectives at import time.** The import runs
  before `init_distributed`, so a rank stalled reading a manifest never
  reaches the rendezvous — the other ranks then fail there, minutes
  later and far from the cause.
- **Keep `plugins` in the config you resume with.** Every checkpoint the
  training loop saves records the list in its `metadata.json`, and the
  training entry point refuses to resume or warm start, with the train
  state, from one saved with another list, before it reads any state: the
  same modules in the same order, each counted once, since a plugin can
  override the names another registers, and another list can build
  another component. If the plugins that differ build no part of the
  model, set `checkpoint.ignore_plugins_mismatch = true` to go on with a
  warning. When `metadata.json` holds no valid list, as in a
  checkpoint saved before the list was recorded, or cannot be read, the
  lists are not compared and rank 0 logs a warning. A weights-only warm
  start (`checkpoint.exclude_from_loading = ["optimizer", "train_state"]`)
  and scripts that load a checkpoint without the training entry point,
  such as `scripts/eval.py`, are not checked either.

## Adding a new category

There's nothing special about the built-in categories: `register(category, name,
obj)` creates the store on first use:

```python
registry.register("reward_model", "pair_rm", build_pair_rm)
builder = registry.get("reward_model", "pair_rm")
```

The convenience `register_*` / `get_*` methods on `Registry` are just
sugar over the generic `register` / `get`. Add your own if it reads
better.

## Signatures

The registry is untyped — `register(category, name, obj)` accepts any
callable. The de-facto contract is "the call site expects a specific
signature, and your builder has to match it." Existing examples:

| Category | Expected signature |
|----------|--------------------|
| `model` | `fn(config: ModelConfig) → nn.Module` |
| `optimizer` | `fn(param_groups, config: OptimizerConfig, model: nn.Module) → torch.optim.Optimizer` |
| `scheduler` | `fn(optimizer, config: SchedulerConfig, max_steps: int) → LRScheduler` |
| `loss` | `fn(logits, labels, …) → Tensor` (see existing `cross_entropy` for the exact kwargs) |
| `norm` | `fn(dim: int, eps: float) → nn.Module` |
| `router` | `fn(dim, num_experts, top_k, **kwargs) → nn.Module` |
| `mlp` | `fn(dim: int, hidden_dim: int) → nn.Module` |
| `adapter` | `fn(in_dim: int, out_dim: int, norm_eps: float, **fields) → VisionAdapter`, where `fields` is `AdapterConfig.extra_kwargs()`, every field but `type` |
| `vision_encoder` | `fn(path: str, num_tokens: int \| None, feature_dim: int \| None) → VisionEncoder`, where `num_tokens` and `feature_dim` are `None` when the config leaves them at 0 |
| `vlm_config` | a `VLMConfig` dataclass subclass whose `arch` defaults to the name it is registered under, built from the `[vlm]` table's fields |
| `modality_strategy` | a class built with no arguments that implements `ModalityStrategy` (`prepare` and `num_image_tokens`) |
| `video_dataset` | `fn(video_config: VideoConfig, tokenizer_path: str, max_text_len: int) → VideoDataset` |
| `sampling_policy` | `fn(duration_s: float, fps: float, min_frames: int, max_frames: int) → list[float]`, the sorted timestamps (seconds) to decode |
| `dyn_ckpt_strategy` | `fn(window: DynamicCheckpointWindow, step: int) → bool`, `True` when `step` is saved |
| `adapter_accepts` | a collection of `AdapterConfig` field names, or `fn(config: AdapterConfig) → Collection[str]` |
| `adapter_output_num_tokens` | `fn(config: AdapterConfig, num_input_tokens: int) → int` |

Check the closest existing builder (e.g.
[`_build_swiglu`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/mlp.py))
before writing a new one — matching its signature exactly is the
fastest path to correctness.

## See also

- [Config sections](config-sections.md) — which config fields resolve
  to which registry category.
- [Architecture § Model](../architecture/model.md#registry-keys) — the
  per-component registry lookup table from the model side.
