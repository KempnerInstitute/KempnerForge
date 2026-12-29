# Validation rules

Validation runs in two passes:

1. **Per-dataclass `__post_init__`** — fires the moment the dataclass is
   instantiated (i.e. as soon as the TOML and CLI overrides land).
   Checks fields that can be validated in isolation, and in `JobConfig`
   the cross-section rules listed under
   [`JobConfig.__post_init__`](#cross-section-rules-in-jobconfig__post_init__).
2. **`JobConfig.validate(world_size)`** — called explicitly by the
   launchers
   ([`training/runtime.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/runtime.py),
   [`scripts/eval.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/scripts/eval.py))
   once `world_size` is known, before the process group starts. Checks
   rules that cross section boundaries. It first runs each section's own
   checks again, with those of the dataclasses the section holds, then
   `JobConfig.check`, the cross-section rules `JobConfig.__post_init__`
   runs, so a value assigned after construction that these checks refuse
   gets the error it gets at construction. Four values that only
   construction fills or converts get an error of their own that says
   so: `model.n_kv_heads = None`, a table as `model.moe`, a schedule's
   name as `distributed.pp_schedule`, and `adapter = None` on a VLM run.
   The checks it runs again fill no default, convert no value and log no
   warning; `validate` still logs its own warnings for `torch.compile`
   with an MoE or a MoMa model on every call.

All invalid cases raise `ValueError` with a message naming the fields
involved, unless noted otherwise.

## Per-dataclass `__post_init__`

### `ModelConfig`

File:
[`kempnerforge/config/model.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/model.py).

- `n_kv_heads` defaults to `n_heads` if left `None` (MHA), whichever layer
  sets `n_heads`.
- `dim`, `n_layers`, `n_heads`, `vocab_size`, `n_kv_heads` must all be
  positive.
- `head_dim_override` must be non-negative and even; `0` infers the head
  dim as `dim // n_heads`.
- With `head_dim_override = 0`, `dim % n_heads == 0` (head dim is
  integral) and `dim // n_heads` must be even, since rotary embeddings
  rotate pairs of dimensions. An odd quotient fails when the config is
  built rather than at model build; set an even `head_dim_override` to
  keep that `dim` and `n_heads`.
- `n_heads % n_kv_heads == 0` (GQA replication factor is integral).
- `norm_type ∈ {"rmsnorm", "layernorm"}` or a name a plugin registered under `norm`; the
  TOML and CLI loader rejects any other value first.
- `activation ∈ {"silu", "gelu", "relu"}` or the name of an MLP a plugin registered under
  `mlp`; the TOML and CLI loader rejects any other value first.
- `activation` is not one of core's `mlp` keys (`swiglu`,
  `standard_gelu`, `standard_relu`); the error names the activation
  that selects it (`silu`, `gelu`, `relu`).
- With `moe.num_experts > 0`, `activation` is `silu`, `gelu` or `relu`: a
  plugin's registered MLP is rejected, since the MoE expert kernels
  (grouped GEMM, packed experts) compute core's SwiGLU or standard MLP
  from the expert weights.
- `sdpa_backend ∈ {"auto", "flash", "efficient", "cudnn", "math"}`.
- `attention_backend ∈ {"sdpa", "flex"}`.
- `flash_attention_impl ∈ {None, "FA3"}`; PyTorch's `"FA4"` is refused. A set
  value requires `attention_backend = "sdpa"` and `sdpa_backend = "flash"`: the
  implementation runs behind SDPA's flash backend, which only `"flash"` pins.
  Under `"auto"` PyTorch picks the kernel, and on GPUs of compute capability
  9.x or 10.x (Hopper, data-center Blackwell) with cuDNN newer than 9.15.0 it
  tries cuDNN attention first. Whether the process can run it is checked at
  setup (see
  [Flash-attention implementations at setup](#flash-attention-implementations-at-setup)).
- `attention_backend = "flex"` requires `dim // n_heads ≥ 16` (below that the
  Triton template fails to lower). There is no upper bound: head_dim
  256/320/384/512 are all verified working. Note the usable set is not an
  interval: head_dim 192 fails to compile on H200 / torch 2.11 while 128 and 256
  are fine. That surfaces as a loud compile-time error, not silent corruption,
  so it is documented rather than guarded.
- `attention_backend = "flex"` with an `sdpa_backend` other than `"auto"` logs a
  warning: only a forward given a `BlockMask` (document or attention-group ids,
  or a sliding window shorter than a sequence of at least 128 tokens, without a
  key padding mask) runs FlexAttention, which ignores `sdpa_backend`.
  Every other forward runs exactly as with `attention_backend = "sdpa"`, and
  `sdpa_backend` applies to it as it does there.
- `attention_backend = "flex"` requires `train.seq_len ≥ 128`, checked by
  `JobConfig` since it reads `[train]`. Below that an
  Inductor-compiled model silently leaks attention across document boundaries.
  Localized to Inductor codegen: the same model under `backend="eager"` or
  `backend="aot_eager"` is exact, as is the FlexAttention kernel on its own, and
  a single attention block compiled by Inductor is exact too — it takes a larger
  graph to trigger. Reproduced identically on torch 2.11/2.13/2.14 (cu128 and
  cu130), so it is not waiting on a release. The dense-mask `"sdpa"` path is
  unaffected at every length, so existing packed runs are not at risk. Not
  reduced further; the bound is empirical. It costs nothing, since a sequence
  below the mask block size has no block sparsity to exploit.
- `sliding_window` is `None` or a positive int; a bool is refused. With
  `attention_backend = "sdpa"` and a window shorter than `max_seq_len` it logs
  a warning: the window is a dense `seq_len x seq_len` mask in every forward
  longer than it, which costs O(seq_len²) memory and keeps SDPA off its
  FlashAttention kernel, while `"flex"` skips the blocks outside the window.
  A window of at least `max_seq_len` never binds and builds no mask, so it
  logs nothing. `JobConfig` refuses it with `[vlm]` (see
  [Sliding window](#sliding-window)).
- When `moe.num_experts > 0` (MoE), `MoEConfig.__post_init__` checks its
  `[model.moe]` table:
  - `moe.top_k > 0`
  - `moe.top_k ≤ moe.num_experts`
  - `moe.frequency > 0`
  - `moe.sequence_aux_loss_weight ≥ 0`
  - `moe.bias_schedule ∈ {"constant", "cosine_decay", "linear_warmup"}`
  - `moe.expert_ffn_multiplier > 0`
  - `moe.shared_experts ≥ 0`
  - `moe.router_z_loss_weight ≥ 0`
  - `moe.latent_dim` a positive multiple of 8 with `moe.type = "latent"`,
    since the routed experts' grouped GEMMs take rows of a multiple of 16
    bytes in bf16 and fp16, and `moe.latent_dim = 0` with any other
    `moe.type`: that error names `moe.type = "latent"`, the only type that
    reads the width (see [LatentMoE](../moe/latent-moe.md))
- With `moe.num_experts > 0`, `moe.latent_dim ≤ dim`: the latent MoE layer
  projects each routed token from `dim` down to `latent_dim`. `JobConfig`
  checks the `latent_dim` rules again with the MoE names (see
  [MoE type and router](#moe-type-and-router)).

### `TrainConfig`

File:
[`kempnerforge/config/training.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/training.py).

- `batch_size`, `seq_len`, `max_steps`, `grad_accum_steps`, `nan_max_consecutive` all positive.
- `global_batch_size`, when set, is positive and a multiple of `batch_size`: every
  data-parallel rank runs whole micro-batches of `batch_size` sequences, so a global batch
  that `batch_size` does not divide fits no data-parallel size. The error names both values
  and the nearest multiples. The division by the data-parallel size waits for the device
  mesh (see [Global batch size at setup](#global-batch-size-at-setup)).
- `grad_clip_norm > 0`.
- `nan_action ∈ {"warn", "skip", "raise"}`; the TOML and CLI loader rejects any other value
  first, through the field's `Literal`.
- `nan_max_rollbacks ≥ 0`, `nan_rollback_depth ≥ 1` and `0 < nan_rollback_lr_factor ≤ 1`.
  `nan_max_rollbacks > 0` is refused with `nan_action = "raise"`, which raises at the first
  NaN / Inf step, before any rollback could run.
- `compute_precision ∈ {"bf16", "fp32", "fp8"}`, with `"fp16"` rejected for its own reason
  (the `"fp16"` item below); the TOML and CLI loader rejects any value outside the
  field's `Literal` first. A value set after construction gets the same error from
  `JobConfig.validate`, which runs the check again, and from `TrainConfig.param_dtype`.
- `activation_checkpointing ∈ {"none", "full", "selective"}`, as an `ActivationCheckpointing`
  member or its string value; the TOML and CLI loader rejects any other value first,
  through the field's enum.
- `compute_precision = "fp16"` is rejected, since there is no loss scaling; use `"bf16"`,
  or `"fp32"` on GPUs without bf16. A TOML that sets it fails to load everywhere,
  including `scripts/eval.py`, `generate.py` and `convert_checkpoint.py`, unless an
  override replaces it. The check reads the TOML with the CLI overrides laid over it, so
  `--train.compute_precision=bf16` loads it on any command line that takes config
  overrides; `convert_checkpoint.py` takes none, so edit the TOML for it.
- `mixed_precision` is the deprecated old name of `compute_precision`. A TOML, the
  command line or a saved config table that uses it loads under the new name with one
  `FutureWarning`, and one that sets both names to different values is refused. Between
  the two layers the command line overrides the TOML under either name. Reading
  `TrainConfig.mixed_precision` in Python returns `compute_precision` with a
  `DeprecationWarning`; the constructor and assignments take `compute_precision` only.

### `OptimizerConfig`

File:
[`kempnerforge/config/optimizer.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/optimizer.py).

- `lr > 0`.
- `weight_decay ≥ 0`.
- `weight_decay_scope ∈ {"exclude_norms_and_biases", "all"}`.
- `betas[0], betas[1] ∈ [0, 1)`.
- `muon_momentum ∈ (0, 1)`.
- `muon_ns_steps > 0`.
- `muon_adjust_lr ∈ {"original", "match_rms_adamw", "spectral_unclamped"}`.
- `muon_orthogonalize ∈ {"local", "exact"}`.
- `muon_ns_dtype ∈ {"fp32", "bf16"}`.
- `schedule_free_warmup_steps ≥ 0`.
- `lr_multipliers` maps non-empty module names without `/` to finite numbers `> 0`. A non-empty one
  needs a `[vlm]` section whose `module_patterns` names every listed module; this is checked
  when `JobConfig` is built. When the optimizer is built, a listed module that matches no
  parameter raises `ValueError`, and so do two listed modules that match the same parameters
  or parameters that partly overlap; a module whose parameters another's strictly contain
  keeps them (see [Optimizers](../training/optimizers.md#per-module-learning-rates)). Which
  parameters the modules share depends on the model's parameter names, so only the build
  can tell.

### `SchedulerConfig`

File:
[`kempnerforge/config/scheduler.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/scheduler.py).

- `name ∈ {"cosine", "linear", "wsd", "constant", "rex", "none"}` or a name a plugin
  registered under `scheduler`; the TOML and CLI loader rejects any other value first.
- `warmup_steps ≥ 0`.
- `warmup_start_factor ∈ [0, 1]`.
- `min_lr_ratio ∈ [0, 1]`.
- `wsd_decay_type ∈ {"cosine", "linear", "sqrt"}`.
- `rex_alpha > 0`.

### `DataConfig` (and nested types)

File:
[`kempnerforge/config/data.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/data.py).

`DataConfig`:

- `num_workers ≥ 0`.
- `prefetch_factor ≥ 1`.
- `mix_temperature > 0`.
- `token_dtype ∈ {"", "uint16", "uint32"}`.
- Every `DatasetSource` in `datasets` has `path` or `hf_name` set.
- If `phases` is non-empty, `phases[*].start_step` is strictly
  monotonically increasing (and unique).
- `anneal_start_step ≥ 0`.
- `phases` and `anneal_start_step > 0` are mutually exclusive.
- `batch_record` and `hf_streaming` are mutually exclusive: a stream's
  position is each data-parallel rank's count of batches in its own part
  of the stream, which names no sample to record (see
  [The batch record without a stateful loader](#the-batch-record-without-a-stateful-loader)
  for the check the training loop adds).

`JobConfig.validate` refuses `datasets` and mixture weights on a VLM run
([A mixture on a VLM run](#a-mixture-on-a-vlm-run)), weights for a mixture
the run does not build
([Mixture weights without a mixture](#mixture-weights-without-a-mixture)),
sources that go by one name
([Mixture sources that share a name](#mixture-sources-that-share-a-name)),
a weight for a source the mixture does not have
([Mixture weights for unknown sources](#mixture-weights-for-unknown-sources)),
the fields a VLM run never reads
([`[data]` fields a VLM run never reads](#data-fields-a-vlm-run-never-reads)),
`mix_temperature` on a text run without a mixture
([Mixture temperature without a mixture](#mixture-temperature-without-a-mixture)),
`hf_streaming` on a text run that does not read `hf_dataset_name` alone
([`hf_streaming` on a text run that does not stream](#hf_streaming-on-a-text-run-that-does-not-stream)),
`file_pattern` and `token_dtype` on a text run that reads no token shards
([Token-shard fields without token shards](#token-shard-fields-without-token-shards)),
and one field of the annealing shortcut without the other
([One annealing shortcut field without the other](#one-annealing-shortcut-field-without-the-other)).

`DatasetSource`:

- `weight > 0`.
- `token_dtype ∈ {"", "uint16", "uint32"}`.

`TrainingPhase`:

- `start_step ≥ 0`.
- `lr_scale > 0`.
- Every weight in `dataset_weights ≥ 0`.

### `EvalConfig`

File:
[`kempnerforge/config/eval.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/eval.py).

- `interval > 0`.
- `steps > 0`.
- `token_dtype ∈ {"", "uint16", "uint32"}`.

(Data-source presence is enforced by `JobConfig.validate`, not here —
a disabled eval is still a valid `EvalConfig`.)

The `.bin` dtype itself is resolved, checked against `metadata.yaml`
and against each shard's size when the dataset is built, not at config
load; see [Memory-mapped dataset](../data/memory-mapped.md).

### `DistributedConfig`

File:
[`kempnerforge/config/distributed.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/distributed.py).

- `dp_shard ∈ {-1} ∪ {1, 2, …}` (negative values other than `-1`
  rejected; `-1` is the auto-resolve sentinel).
- `dp_replicate, tp, pp, cp, ep ≥ 1`.
- `cp == 1`. Context parallelism is not implemented and the mesh has no
  `cp` dimension, so `cp > 1` would build a mesh that leaves ranks out,
  or train as plain FSDP when `cp` equals the world size. Rejecting it
  here stops the run before `init_distributed`.
- `pp_schedule ∈ {"1f1b", "gpipe", "interleaved_1f1b"}`; the TOML and CLI loader rejects
  any other value first, through the field's enum. `DistributedConfig` turns a schedule's
  name into its `PipelineSchedule` member when it is built; a name assigned after
  construction stays a string, which `JobConfig.validate` refuses.

World-size validation happens in `validate_world_size` (called from
`JobConfig.validate`).

### `CheckpointConfig`

File:
[`kempnerforge/config/checkpoint.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/checkpoint.py).

- `interval > 0`.
- `async_mode ∈ {"disabled", "async", "async_with_pinned_mem"}`; the TOML and CLI loader
  rejects any other value first, through the field's enum.
- `export_dtype ∈ {"float32", "bfloat16"}`; the TOML and CLI loader rejects any other value
  first, through the field's `Literal`.
- If `wait_timeout_sec` is set:
  - it is a finite number of seconds `> 0`;
  - `async_mode` is `"async"` or `"async_with_pinned_mem"`, since with
    `"disabled"` every save is written synchronously and nothing would
    read it. `--checkpoint.wait_timeout_sec=None` unsets it on the
    command line.
- If `resume_path` is set:
  - `load_path` is unset, since the two start a new run from a
    checkpoint in two ways, an exact resume and a warm start;
  - `exclude_from_loading` is empty, since an exact resume loads all of
    the checkpoint.

  `scripts/eval.py` and `scripts/generate.py`, which name the checkpoint
  they load with `load_path` and start no training run, unset
  `resume_path` before the config is built, so a training config that
  sets it evaluates and generates unchanged. The checks of the path
  itself need the filesystem and run when training starts (see
  [`checkpoint.resume_path` at startup](#checkpointresume_path-at-startup)).
- If `allow_data_restart` is set, `ignore_rank_state_mismatch` is set
  too: only a resume that flag lets through reads it, to start the data
  at its first sample where the saved position does not carry over (see
  [Resharding § Scaling a run to a different world size](../checkpointing/resharding.md#scaling-a-run-to-a-different-world-size)).
  `--checkpoint.allow_data_restart=false` unsets it on the command line.
- If `dyn_ckpt_window` is set:
  - `dyn_ckpt_window.start >= 0`.
  - `dyn_ckpt_window.stop >= dyn_ckpt_window.start`.
  - `dyn_ckpt_window.strategy` must name a registered dyn_ckpt strategy
    (`"power2"` ships by default; see
    [`kempnerforge/config/registry.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/registry.py)).

### `MetricsConfig`

File:
[`kempnerforge/config/metrics.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/metrics.py).

- `log_interval > 0`.
- `mlflow_description`, when set, is a non-empty string.
- `mlflow_tags` maps non-empty string names to non-empty string values; the error names
  the offending key.
- With `enable_mlflow` and a Databricks tracking URI, `mlflow_experiment` (when set) is an
  absolute workspace path, starting with `/`. The URI is `mlflow_tracking_uri`, else
  `$MLFLOW_TRACKING_URI`, else `"databricks"`, read when the config loads.
- `mlflow_register_checkpoints` requires `enable_mlflow`.

### `ProfilingConfig`

File:
[`kempnerforge/config/profiling.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/profiling.py).

- `end_step > start_step`.

### `VLMConfig` freeze specs

File:
[`kempnerforge/config/vlm.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/vlm.py).

- `freeze_schedule` start steps are strictly increasing.
- Every `module` in `freeze` and in each `FreezeStage` is a module alias, a key of
  `module_patterns`, or a parameter pattern, which holds a dot or one of `*?[`; a key
  resolves as its alias first, dot or not. A bare word that is neither, such as a typo of
  an alias, fails when the config loads. The check reads the TOML with the CLI overrides
  laid over it, so the alias a spec names may be a `module_patterns` key set on the
  command line.
- The VLM build refuses a pattern in `freeze` or in a `FreezeStage` that matches no
  parameter of the built model, and names it.

### `AdapterConfig`

File:
[`kempnerforge/config/adapter.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/adapter.py).

- `type` must name a registered adapter; the error lists them.
- `hidden_dim >= 0`.
- `activation ∈ {"gelu", "silu", "relu"}`.
- `pre_norm` is `""` or a registered norm; the error lists them.
- `pool_window > 0` and `pool_heads > 0`.
- `out_init_std`, when set, is finite and `> 0`.
- Every other field must be one the selected adapter uses, or stay at its
  default. The fields an adapter uses come from its builder's parameters, or
  from the `accepts` it registers with (see
  [Registry](registry.md#adapters-declare-the-fields-they-use)), so the check
  needs no list of types; the error names each unused field, its value, the
  adapter type, and the fields that type uses:

  | `type` | Uses |
  |--------|------|
  | `mlp_2layer` | `hidden_dim`, `activation`, `pre_norm`, `out_init_std` |
  | `linear` | `out_init_std` |
  | `avgpool` | `pool_window`, `hidden_dim`, `out_init_std`; `activation` and `pre_norm` once `hidden_dim > 0` |
  | `concatpool` | `pool_window`, `hidden_dim`, `out_init_std`; `activation` and `pre_norm` once `hidden_dim > 0` |
  | `attentional_pool` | `pool_window`, `pool_heads`, `out_init_std` |

  A plugin adapter whose builder reads a `**kwargs` and registers no
  `accepts` accepts every field.
  The check reads the TOML with the CLI overrides laid over it, so a
  setting the adapter would drop stops the run before `init_distributed`,
  whichever layer sets it. An override never restores a default, so a type
  switched on the command line needs the fields it does not use reset there
  too (for example `--adapter.hidden_dim=0 --adapter.pre_norm=`); see
  [Config sections](config-sections.md#adapter-adapterconfig).

### `VisionEncoderConfig`

File:
[`kempnerforge/config/vision.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/vision.py).

- `type` must name a registered vision encoder; the error lists them.
- `path` stays empty with `type = "random"`, the default. The random test
  encoder never reads a path, so a config that names a pretrained encoder's
  path and no type would otherwise train on random features. The error offers
  both fixes: set `type` to the encoder the path names (it lists the others
  registered), or clear `path`. The check reads the TOML with the CLI
  overrides laid over it, so a command line that swaps in the random encoder
  over a config with a path clears the path too
  (`--vision_encoder.type=random --vision_encoder.path=`).
- `feature_dim >= 0` and `num_tokens >= 0`.
- `mixed_precision` is `"bf16"`, `"fp32"` or unset.
- `grad_reduce_dtype` is `"fp32"` or `"bf16"`.
- `drop_pooling_head = true` needs a `type` whose builder declares a
  `drop_pooling_head` parameter that can be passed by keyword (`"siglip2"`
  among the built-in ones); `**kwargs` alone does not count.

## Cross-section rules in `JobConfig.__post_init__`

File:
[`kempnerforge/config/job.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/job.py).

These run in `JobConfig.check`, which `JobConfig.__post_init__` runs when the config is
built, after the per-dataclass checks, and `JobConfig.validate` runs again:

- `plugins` must be a list of module path strings.
- `data.hf_max_images != 1` applies to VLM image runs only, not text runs
  or `[video]`, and needs `vlm.arch = "joint_decoder"`. It is refused
  with `train.compute_precision = "fp8"` and, under
  `attention_backend = "sdpa"`, with `model.sdpa_backend = "flash"`.
- `[video]` needs a `[vlm]` section, and `vlm.tile_grid` must stay 0
  with `[video]`.
- `[vlm]` needs a `[vision_encoder]` section; a missing `[adapter]`
  takes the defaults when the config is built, and an `adapter` set to
  `None` after construction is refused.
- With `vision_encoder.num_tokens > 0`, `model.max_seq_len` must hold
  the image tokens the residual stream carries plus `vlm.max_text_len`.
  The image tokens count every image a document may hold
  (`data.hf_max_images`, or one clip on a `[video]` run) and every view
  of each (each frame of a clip, or each view of a tiled image) after
  the adapter, and none under Cross-Attention, whose residual stream
  carries text only.
- On a VLM run, an HF-backed encoder (`siglip2`, `clip`) with
  `feature_dim` or `num_tokens` above 0 logs a warning once these rules
  pass, when the config is built: the values override the ones the
  encoder probes.
- `data.pack_sequences` on a VLM run needs `vlm.arch = "joint_decoder"`
  and takes neither `[video]` nor `train.compute_precision = "fp8"`.
- A nonempty `optimizer.lr_multipliers` needs a `[vlm]` section whose
  `module_patterns` names every listed module (see
  [`OptimizerConfig`](#optimizerconfig)).
- `attention_backend = "flex"` needs `train.seq_len ≥ 128` (see
  [`ModelConfig`](#modelconfig)).
- `train.global_batch_size` is refused with `distributed.pp > 1`: under pipeline
  parallelism `train.grad_accum_steps` is the schedule's microbatch count, so it is not
  derived from the global batch.
- `model.model_type` must name a registered model, and the built-in one
  on a VLM or pipeline-parallel run (see [Model type](#model-type)).
- On an MoE model, `model.moe.type` and `model.moe.router` must name a
  registered MoE layer and router, and a MoMa run takes no
  `model.moe.type` but the built-in one (see
  [MoE type and router](#moe-type-and-router)).
- `model.sliding_window` is refused with `[vlm]` (see
  [Sliding window](#sliding-window)).
- With `train.nan_max_rollbacks > 0`, `train.nan_rollback_depth` may not
  exceed a positive `checkpoint.keep_last_n`, which would remove the
  checkpoint the depth names, and a VLM run may have no
  `vlm.freeze_schedule`, since a rollback past a freeze stage would not
  undo it (see
  [NaN detection § Automatic rollback](../resilience/nan-detection.md#automatic-rollback)).
  `validate` checks both again, for a config changed after it was built.
  A `keep_last_n` equal to the depth passes, but retention also counts
  the emergency checkpoints a rollback skips, so keep it above the depth.

### Model type

```
model.model_type not registered under "model"                          →  ValueError
model.model_type != "transformer" && (vlm set || distributed.pp > 1)  →  ValueError
```

Both checks run when `JobConfig` is built, which `load_config` does after it
imports the modules in `plugins`, and `validate` runs them again for a
config changed after it was built. `"transformer"` is core's `Transformer`
and passes whatever was imported; any other name must be registered, and
the error lists the registered names. A text run would otherwise fail on
the name only when it builds the model, and the other runs not at all.

Only a text run without pipeline parallelism looks `model.model_type` up
in the `model` registry. A VLM run builds core's `Transformer` inside the
VLM wrapper, and a pipeline-parallel run builds each stage from the
`Transformer`'s blocks, so either would train another model than the one
named. The error names the setting, the run that ignores it and the run
that honors it: set `model.model_type = "transformer"`, or train the named
model on a text run with `distributed.pp = 1`. The builders those runs use
refuse such a `model_type` too, for a caller that builds a model from a
config changed in code: `build_parallel_model` with a VLM config,
`build_vlm_wrapper` and `PipelineStageModule` (`build_stage_module`) raise
a `ValueError` before they build anything.

### MoE type and router

```
model.moe.num_experts > 0 && model.moe.type not registered under "moe"         →  ValueError
model.moe.num_experts > 0 && model.moe.router not registered under "router"    →  ValueError
model.moe.num_experts > 0 && model.moe.latent_dim does not fit model.moe.type   →  ValueError
vlm.arch = "moma" && model.moe.type != "standard"                               →  ValueError
```

These checks run with the model-type checks: when `JobConfig` is built,
after `load_config` imports the modules in `plugins`, and again in
`validate`. Core's `"standard"` and `"latent"` layers and its
`"softmax_topk"` and `"sigmoid_topk"` routers pass whatever was imported;
any other name must be registered, and the error lists the registered names. A dense model
(`model.moe.num_experts = 0`) checks neither name, as `MoEConfig` checks
none of its fields then. A run would otherwise fail on the name only when
it builds the model, after the process group is up. The `latent_dim` rules
are `MoEConfig`'s and `ModelConfig`'s (see [`MoEConfig`](#modelconfig));
`validate` runs them again for a config changed after it was built.

MoMa builds its expert-choice experts from `vlm.moma_experts_per_modality`
and never looks `model.moe.type` up, so another type would name a layer
the run does not train. The error names the setting and the arch: set
`model.moe.type = "standard"`, or train the named layer under another
`vlm.arch` with `model.moe.num_experts > 0`.

### Sliding window

```
model.sliding_window set && vlm set  →  ValueError
```

Checked when `JobConfig` is built, and again by `validate` for a config
changed after it was built. The window is built and tested for text runs
only: under Joint-Decoder, MoT and MoMa the image tokens sit in the residual
stream before the text, so text more than `sliding_window` positions past
them would no longer see the image. Cross-Attention keeps the image tokens
out of the residual stream, so there the window would narrow only the text
self-attention, which is untested, and the error says so instead. Remove
`model.sliding_window` or train without `[vlm]`. A MoT model built in code
refuses the window too:
`Transformer` raises before it builds the MoT blocks, since MoT attends over
its modality streams with RoPE positions that restart at 0 in each.

## Cross-section rules — `JobConfig.validate(world_size)`

File:
[`kempnerforge/config/job.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/job.py).

### Parallelism arithmetic

`distributed.validate_world_size(world_size)` requires

```
dp_replicate × dp_shard × tp × pp × cp × ep == world_size
```

with `dp_shard=-1` resolving to `world_size / (dp_replicate·tp·pp·cp·ep)`
(must be an integer). Any mismatch raises `ValueError` naming all six
factors and the resolved `dp_shard`.

### Sequence length

```
train.seq_len ≤ model.max_seq_len
```

The RoPE frequency tables are sized by `model.max_seq_len`; exceeding
it would index past the end.

### Tie embeddings vs pipeline parallel

```
model.tie_embeddings && distributed.pp > 1  →  ValueError
```

The embedding and output-head weights must live on different pipeline
stages, so they can't be tied.

### Data source

```
vlm unset && data.datasets is empty && data.dataset_path && data.hf_dataset_name  →  ValueError
```

A text run without `[[data.datasets]]` reads `data.dataset_path` when it is
set, so `data.hf_dataset_name` would be dropped silently. The error gives
both values, says the run would train on `data.dataset_path`, and names the
flags that clear either one: `--data.dataset_path=` to train on
`data.hf_dataset_name`, or `--data.hf_dataset_name=` to train on
`data.dataset_path`. A mixture takes the place of both fields. A VLM run
never reads `data.dataset_path`, so it is refused for that field instead
(see
[`[data]` fields a VLM run never reads](#data-fields-a-vlm-run-never-reads)).

### Eval data source

```
eval.dataset_path && eval.hf_dataset_name                    →  ValueError
eval.enabled && !eval.dataset_path && !eval.hf_dataset_name  →  ValueError
```

Evaluation reads `eval.dataset_path` when both are set, so
`eval.hf_dataset_name` would be dropped silently. The first rule holds with
evaluation disabled too, since `scripts/eval.py` turns evaluation on and
reads the same `[eval]`. Its error gives both values and names the flags
that clear either one, `--eval.dataset_path=` or `--eval.hf_dataset_name=`.

### Eval steps under pipeline parallelism

```
eval.enabled && distributed.pp > 1 && eval.steps % train.grad_accum_steps != 0  →  ValueError
```

Eval runs its batches through the training schedule, `grad_accum_steps` at a
time, so each eval microbatch has the shape the stages were built for.
`validate(world_size, training=False)`, which `scripts/eval.py` calls,
skips the check: `scripts/eval.py` builds the whole model and runs no
pipeline schedule.

### A mixture on a VLM run

```
vlm set && (data.datasets is nonempty
            || some data.phases[i].dataset_weights is nonempty
            || data.anneal_start_step > 0 && data.anneal_weights is nonempty)  →  ValueError
```

A VLM run reads its data from `data.hf_dataset_name` and the other
`data.hf_*` fields, or from `[video]`, and never builds a `[[data.datasets]]`
mixture, so its sources and any weights for them would be dropped silently.
One error names each such field and where the run reads its data from, and
asks for their removal. A phase's `lr_scale` needs no mixture: it scales the
LR on a VLM run too.

### Mixture weights without a mixture

```
vlm unset && data.datasets is empty
&& (some data.phases[i].dataset_weights is nonempty
    || data.anneal_start_step > 0 && data.anneal_weights is nonempty)  →  ValueError
```

Only a text run with `[[data.datasets]]` builds a mixture; a run on
`data.dataset_path` or `data.hf_dataset_name` builds none, so weights for one
would be dropped silently. The error names each field and asks for the
sources as `[[data.datasets]]` tables or the weights' removal. A phase's
`lr_scale` needs no mixture: it scales the LR on any run.
`DataConfig.mixture_weight_fields` lists the fields.

### Mixture sources that share a name

```
two data.datasets sources have one DatasetSource.mixture_name  →  ValueError
```

The mixture names each source by its `name`, else its `path`, else its
`hf_name`, and keeps one declared weight per name. Once a data phase or the
annealing shortcut starts, the sources that share a name would take one
weight, the one a phase key with that name sets, else the last such source's
declared weight, and their `loss/{name}` and `data/{name}/tokens` metrics
would share one name. Two unnamed sources share a name when they list one
`path`, or one `hf_name` with different `hf_config` values. The error gives
each shared name with the sources that go by it, by their index in
`data.datasets`. `DataConfig.duplicate_mixture_names` finds them.

### Mixture weights for unknown sources

```
a key of some data.phases[i].dataset_weights, or of data.anneal_weights when
data.anneal_start_step > 0, is no source's DatasetSource.mixture_name  →  ValueError
```

The mixture names each source by its `name`, else its `path`, else its
`hf_name`, and a phase reweights a source only through a key equal to that
name, so a key that matches none would be ignored and the source would keep
its declared weight. The error names each field with its unknown keys and
lists the sources' names. `DataConfig.unknown_mixture_weight_keys` finds them.

### `[data]` fields a VLM run never reads

```
vlm set && (data.dataset_path, data.file_pattern, data.token_dtype or
            data.mix_temperature differs from its default
            || video unset && data.hf_streaming)  →  ValueError
```

An image VLM run loads the whole `data.hf_dataset_name` split into a
map-style dataset, and a `[video]` run reads its data from `[video]`. Neither
reads the token shards that `dataset_path`, `file_pattern` and `token_dtype`
describe or builds a mixture whose weights `mix_temperature` would scale, and
an image VLM run never streams, so these fields would be dropped silently.
One error lists each such field with its value, says where the run reads its
data, and gives the defaults to put back. The fields are compared with their
defaults, so `file_pattern = "*.npy"` or `mix_temperature = 1.0` passes.
Under `[video]`, `data.hf_streaming` is refused with the other Hugging Face
fields (see
[`[video]` and the `[data]` Hugging Face fields](#video-and-the-data-hugging-face-fields)).

### Mixture temperature without a mixture

```
vlm unset && data.datasets is empty && data.mix_temperature != 1.0  →  ValueError
```

`mix_temperature` scales the weights of a `[[data.datasets]]` mixture and
nothing else. A run on `data.dataset_path` or `data.hf_dataset_name` builds
none, so the temperature would be dropped silently. The error names what the
run reads instead, `data.dataset_path`, else `data.hf_dataset_name`, else
random tokens, and asks for the sources as `[[data.datasets]]` tables or the
temperature back at 1.0. A mixture does not stream, so with
`data.hf_streaming = true` it asks for the tables with `hf_streaming` back at
false; a run on `data.dataset_path`, which never streams, is refused for
`hf_streaming` first (see
[`hf_streaming` on a text run that does not stream](#hf_streaming-on-a-text-run-that-does-not-stream)).
A VLM run refuses it with the other fields it never reads.

### `hf_streaming` on a text run that does not stream

```
vlm unset && data.hf_streaming && (data.datasets is nonempty || data.dataset_path)  →  ValueError
```

Only a text run on `data.hf_dataset_name` alone streams. A `[[data.datasets]]`
mixture loads each `hf_name` source whole into a map-style dataset, and a run
on `data.dataset_path` reads its token shards, so the setting would be dropped
silently, and a mixture source meant to be streamed would be downloaded and
tokenized in full. The error names what the run reads instead. A run with no
data source, which trains on random tokens, is left alone. An image VLM run
refuses the field with the other fields it never reads, and `[video]` with the
other Hugging Face fields.

### Token-shard fields without token shards

```
vlm unset && (data.file_pattern or data.token_dtype differs from its default)
&& the run reads data.hf_dataset_name, or a mixture whose sources are all hf_name  →  ValueError
```

`file_pattern` and `token_dtype` describe the token shards of
`data.dataset_path` and of a `[[data.datasets]]` source with a `path`. A run on
`data.hf_dataset_name`, or a mixture of `hf_name` sources only, reads none, so
the fields would be dropped silently. The error lists each such field with its
value, says what the run reads, and gives the defaults to put back. A run with
no data source is left alone, so a config can clear its `data.dataset_path` on
the command line to train on random tokens and keep its shard settings. A VLM
run refuses them with the other fields it never reads.

### One annealing shortcut field without the other

```
data.anneal_weights is nonempty && data.phases is nonempty
|| data.anneal_weights is nonempty && data.anneal_start_step == 0
|| data.anneal_start_step > 0 && data.anneal_weights is empty  →  ValueError
```

The annealing shortcut makes its phase only from `anneal_start_step > 0`
together with `anneal_weights`, and `data.phases` run instead of it, so either
field alone, or the weights beside `data.phases`, would be dropped silently.
On a `[[data.datasets]]` mixture, the error names both fields and asks for the
missing one or the removal of the other; beside `data.phases`, it asks for the
weights in a phase's `dataset_weights`. A VLM run, or a text run without
`[[data.datasets]]`, builds no mixture for the shortcut to reweight, and
refuses the whole shortcut and a phase's `dataset_weights` as mixture weights
(see [Mixture weights without a mixture](#mixture-weights-without-a-mixture)
and [A mixture on a VLM run](#a-mixture-on-a-vlm-run)), so there the error
says that the shortcut reweights a `[[data.datasets]]` mixture, which the run
does not build, and asks for the field's removal. `data.phases` with
`anneal_start_step > 0` is refused when `DataConfig` is built (see
[`DataConfig`](#dataconfig-and-nested-types)).

These checks run here, on the config after the CLI overrides, so a TOML
can leave the sources to `--data.datasets`, the weights to
`--data.anneal_weights` or the step to `--data.anneal_start_step`, and the
command line can put a field back at its default, as
`--data.dataset_path=` does.

### VLM architectures under tensor parallelism

Checked first when `distributed.tp > 1`, ahead of head divisibility, so the
error names the arch rather than a head count:

```
vlm set && !vlm.supports_tensor_parallel && distributed.tp > 1   →  ValueError
vlm set && distributed.tp > 1 && sequence parallelism on         →  ValueError
```

Each `VLMConfig` class says whether its arch runs under tensor parallelism
with the `supports_tensor_parallel` property, which is `False` for a class
derived directly from `VLMConfig` until it overrides it, so an arch a plugin
registers that way is refused until its author has checked it under tensor
parallelism and turned the property on. `joint_decoder`, `cross_attention`
and `moma` turn it on, and `mot` keeps it off; a subclass of one of these
classes inherits its answer, and a bare `VLMConfig`, which builds the joint
decoder, answers as `JointDecoderConfig`. The checks act on the class of the `[vlm]`
config, and the errors name that class's arch, followed by the reason the
class gives in `tensor_parallel_refusal`, which by default names the
property to override.

The tensor-parallel plan
([`apply_tensor_parallel`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/tensor_parallel.py))
is written for `TransformerBlock`, `MoMaBlock` and `CrossAttentionBlock`.

- `mot`: `MoTBlock` renames the attention modules (`attn_norm`, `attn`) and
  holds `mlp_norm` and `mlp` as per-modality `ModuleDict`s, so the build
  fails with `KeyError: 'parameter name can't contain "."'` or no parameter
  is sharded.
- Every other arch, with sequence parallelism on: the plan shards the
  activations along the sequence for a dense model with untied embeddings
  (`ModelConfig.tp_sequence_parallel`, without pipeline parallelism). The
  first forward of `joint_decoder` and `moma` then fails on mixed
  `torch.Tensor` and `DTensor` operands where the image prefix joins the
  token embeddings, and the cross-attention blocks have no
  sequence-parallel plan, so `apply_tensor_parallel` refuses them.

With sequence parallelism off, which an MoE model or tied embeddings give
(for `moma` only tied embeddings, since MoMa keeps `model.moe.num_experts = 0`),
`joint_decoder`, `cross_attention` and `moma` train under tensor parallelism
and match an unsharded model with the same weights. The plan shards the
transformer blocks, the cross-attention blocks and every MoMa expert, while
MoE experts stay whole on every tensor-parallel rank. Each MoMa router stays
whole too, and in training adds the routing noise of the tensor-parallel
group's first rank, so every rank of the group picks the same tokens.
Otherwise set `distributed.tp = 1`.

A cross-attention block splits its heads and its MLP's hidden dim across the
tensor-parallel ranks too, so after the head-divisibility checks below, both
of its head counts, as `CrossAttentionConfig.resolved_heads` resolves them,
and the MLP's hidden dim must divide by `distributed.tp`:

```
cross_attention && (cross-attention n_heads or n_kv_heads) % distributed.tp != 0  →  ValueError
cross_attention && model.computed_ffn_hidden_dim % distributed.tp != 0           →  ValueError
```

`vlm.cross_attention_n_heads = 0` takes `model.n_heads`, and
`vlm.cross_attention_n_kv_heads = 0` takes the resolved heads (not
`model.n_kv_heads`), so the head check fires only for a count set explicitly.
The error names the field and its value, such as
`vlm.cross_attention_n_kv_heads (2) must be divisible by tp (4)`. The MLP is
`model.ffn_hidden_dim` wide, or a multiple of 256 derived from `model.dim`
when that is unset. Its row-parallel `down_proj` needs even shards, and with
MoE the cross-attention blocks hold the model's only dense MLPs, so without
the check a width such as 198 under `tp = 4` would fail in the first forward.

A MoMa block splits every expert's hidden dim across the tensor-parallel
ranks, so after the head-divisibility checks the expert width must divide by
`distributed.tp` too:

```
moma && model.computed_expert_ffn_hidden_dim % distributed.tp != 0  →  ValueError
```

The expert width is `model.ffn_hidden_dim`, or the width derived from
`model.dim` when that is unset, times `model.moe.expert_ffn_multiplier`,
rounded to a multiple of 16. A `tp` of 2, 4, 8 or 16 therefore always
divides it, and one such as 3 or 6 may not. The error names the width and
`tp`, such as `model.computed_expert_ffn_hidden_dim (256) must be divisible
by tp (3)`. Each expert's row-parallel `down_proj` needs even shards, so
without the check such a width would fail in the first forward.

### Tensor-parallel head divisibility

When `distributed.tp > 1`:

- `model.n_heads % distributed.tp == 0`
- `model.n_kv_heads % distributed.tp == 0`
- for `vlm.arch = "cross_attention"`, the resolved cross-attention head
  counts too (see
  [VLM architectures under tensor parallelism](#vlm-architectures-under-tensor-parallelism))

With sequence parallelism on (a dense model with untied embeddings, built
whole rather than as pipeline stages), `train.seq_len % distributed.tp == 0`
too: sequence parallelism gives every tp rank an equal slice of each
sequence between blocks. A training run builds the model whole only at
`distributed.pp = 1`. `scripts/eval.py` builds it whole at any
`distributed.pp` and validates with `validate(world_size, training=False)`,
which runs the check whatever `distributed.pp` is. Without the check, a
bf16 run fails on every rank in its first forward, and an FP8 run fails
only on the ranks whose slice is short while the others wait in a
collective.

### FP8 geometry

```
train.is_fp8 && model.dim % 16 != 0                                           →  ValueError
train.is_fp8 && vlm is None && (train.batch_size * train.seq_len) % 16 != 0   →  ValueError
```

`torch._scaled_mm` needs both dimensions of an FP8 weight to be
multiples of 16, and every attention and MLP projection and the output
head has `model.dim` on one side, so with any other `dim` no layer
could run in FP8. Other unaligned layers are not errors: `k_proj` and
`v_proj` with a small `n_kv_heads * head_dim`, an output head with a
`vocab_size` such as 50257, or an explicit `ffn_hidden_dim` that is not
a multiple of 16 stay in bf16, as does, under tensor parallelism, a
projection whose shard on each rank is not a multiple of 16, and
`apply_float8` names them in a startup warning (see
[FP8 § Exclusion rules](../distributed/fp8.md#exclusion-rules)).

The second rule covers the weight gradient. torchao computes it as
`grad_output.t() @ input`, which multiplies over the micro-batch's
`batch_size * seq_len` tokens, and `torch._scaled_mm` needs that
dimension to be a multiple of 16 as well. Without the check, such a run
passes the forward and fails in its first backward. Under pipeline
parallelism each micro-batch is also `batch_size` rows. VLM runs are
not checked, because their token counts depend on the data (image
tokens plus text) rather than on the config alone; a VLM micro-batch
whose token count is not a multiple of 16 fails in its first backward,
with an error such as `Expected trailing dimension of mat1 to be
divisible by 16 but got mat1 shape: (<out_features>x<tokens>)`. A
packed VLM run (`data.pack_sequences = true`) is refused with FP8 when
`JobConfig` is built (`__post_init__`), because its head runs over the
batch's text tokens, a count that changes from batch to batch. With
`data.hf_streaming`, the last batch of each pass over the stream can be
short, so keep `train.seq_len` itself a multiple of 16 there.

### FP8 pipeline stages

```
training && train.is_fp8 && distributed.pp > 1 && some stage converts no Linear  →  ValueError
```

`apply_float8` refuses a model none of whose `Linear`s converts, and under
pipeline parallelism it runs on each stage alone: a stage that holds only
blocks whose projections all stay in bf16 would raise at build, on its
own ranks, while the last stage, whose output head converts, builds.
`build_model` then stops the other ranks too, with an error that names
the ranks that failed but not the reason, which only those ranks log (see
[Pipeline parallelism § Application order with PP](../distributed/pipeline-parallelism.md#application-order-with-pp)).
So `validate` builds each stage on the meta device first, as
`build_model` builds it, and runs `apply_float8`'s filter on it with the
TP degree (`float8_linear_counts`), and every rank gets the reason before
any process group exists. A stage runs tensor parallelism without
sequence parallelism, so its attention and MLP projections split across
the TP ranks, and the output head stays whole on the last stage. For
example the debug model with `dim = 48`, 6 heads, 6 KV heads and
`ffn_hidden_dim = 40` at `tp = 2, pp = 2` is refused: every projection's
shard on a rank has a dimension of 20 or 24. At `pp = 1` the same model
trains, since its output head converts. The error names the first such
stage, its blocks and each `Linear` it would keep, with its shape on a
rank; the blocks of a model share one geometry, so that is stage 0.
`validate(training=False)` skips the check: `scripts/eval.py` builds the
whole model. Any other `train.compute_precision` skips it too.

### MoE + PP

```
model.is_moe && distributed.pp > 1  →  ValueError
```

Rationale: routing is data-dependent and resists pipeline-stage
splitting. Use FSDP, TP, or EP instead; for a VLM arch whose config class
turns on neither `supports_tensor_parallel` nor `supports_expert_parallel`,
such as `vlm.arch = "mot"`, the error offers FSDP alone, since the arch runs
neither TP nor EP.

### Expert parallel

When `distributed.ep > 1`:

- The `[vlm]` config class must turn on `supports_expert_parallel`, which
  is `False` for a class derived directly from `VLMConfig` until it
  overrides it, so an arch a plugin registers that way is refused until its
  author has checked it under expert parallelism. `joint_decoder` and
  `cross_attention` turn it on, and `mot` and `moma` keep it off; a subclass
  of one of these classes inherits its answer. Checked first, so these jobs get their own reason
  (the class's `expert_parallel_refusal`) whatever `model.moe.num_experts` is:
  - `mot`: the FSDP2 wrap for expert-parallel blocks expects
    `layer.attention` and `layer.mlp`, and `MoTBlock` names its attention
    `attn` and keeps its experts per modality, so the model build fails. MoT
    with MoE trains with `ep = 1`.
  - `moma`: `apply_expert_parallel` partitions `MoEMLP` experts only, and
    MoMa's per-modality expert groups need an EP-aware dispatch that is not
    wired yet. MoMa also requires `model.moe.num_experts = 0`, which the next
    check rejects, so this one has to come first to be seen at all.
- `model.is_moe` must be `True` (the error reads
  `"ep > 1 requires an MoE model (moe.num_experts > 0)"`).
- `model.moe.num_experts % distributed.ep == 0`.

### MoE width in bf16

```
model.moe.type == "standard" && model.builds_core_moe_layers
  && train.param_dtype == bfloat16 && model.dim % 8 != 0  →  ValueError
```

In bf16 and fp16 the routed experts of core's MoE layers multiply through
`torch._grouped_mm`, which needs every row of a bf16 or fp16 operand to
span a multiple of 16 bytes, so every width the experts multiply at must
be a multiple of 8 (`GROUPED_MM_DIM_MULTIPLE` in
`kempnerforge/config/model.py`). In a `"standard"` MoE layer tokens enter
and leave the experts `model.dim` wide, and their hidden width,
`computed_expert_ffn_hidden_dim`, is a multiple of 16, so `model.dim` is
the one width a config can get wrong. With any other `dim` the run would
fail at its first forward, with
`RuntimeError: strides should be multiple of 16 bytes` (under
`torch.compile`, a stride error while tracing), on any mesh: FSDP2,
tensor and expert parallelism alike.

The rule checks `model.moe.type = "standard"` alone. A `"latent"` layer's
routed experts multiply at `model.moe.latent_dim`, which must already be
a positive multiple of 8 (see
[LatentMoE § Config fields](../moe/latent-moe.md#config-fields)), while
its router, its `latent_down` and `latent_up` projections and its shared
experts are dense layers at `model.dim`, which take any width, so a
latent model passes at any `model.dim`. An MoE type a plugin registers
builds its own layer, whose widths core does not know, and is not
checked either.

`model.builds_core_moe_layers` holds when `model.model_type` is core's
Transformer (which every VLM run builds), `model.moe.type` is
`"standard"` and `model.moe.num_experts > 0` gives it at least one MoE
layer: every `model.moe.frequency`-th layer is one, so there is one when
`model.n_layers >= model.moe.frequency`. A model a plugin registers under
another `model_type` builds its own layers and is not checked, nor is a
dense model or one whose `moe.frequency` exceeds `n_layers`.
`train.param_dtype` is bf16 for
`compute_precision = "bf16"` and `"fp8"`, whose `model.dim` the
[FP8 geometry](#fp8-geometry) rule already holds to a multiple of 16;
with `"fp32"` the experts run one at a time and any `dim` passes. The
check runs last, so a config with another problem gets that reason, and
`validate(world_size, training=False)`, which `scripts/eval.py` calls,
runs it too, since evaluation builds the model in the same dtype.
`scripts/generate.py` does not call `validate`: it runs the same check
(`ModelConfig.check_grouped_mm_dims`) against its `--dtype` before it
loads the model.

### bf16 gradient reduce without a data-parallel mesh

```
(train.grad_reduce_dtype == "bf16" || vision_encoder.grad_reduce_dtype == "bf16")
  && max(dp_replicate, dp_shard, tp, ep) == 1  →  ValueError
```

FSDP2 wraps nothing without a data-parallel mesh, so a bf16 gradient
reduce would do nothing. That leaves one GPU and a pp-only mesh: with
`tp > 1` or `ep > 1` the mesh keeps a size-1 `dp_shard` dimension, so
FSDP2 wraps the model and the setting acts. The VLM field counts only
on a VLM run. `validate(world_size, training=False)`, which
`scripts/eval.py` calls, skips the check: evaluation reduces no
gradient. The build also refuses `vision_encoder.grad_reduce_dtype =
"bf16"` when no step of the run trains the encoder. See
[FSDP2 § Gradient reduce dtype](../distributed/fsdp2.md#gradient-reduce-dtype).

### Vision encoder weights

```
vlm set && vision_encoder.type in {"siglip2", "clip"} && vision_encoder.path == ""  →  ValueError
```

The Hugging Face encoders load a pretrained model from `vision_encoder.path`,
a Hub id or a local directory, and the error asks for it. The check runs here,
on the config after the CLI overrides, so a TOML can leave the path to
`--vision_encoder.path`. The model's own config is read only when the model is
built: with `vision_encoder.feature_dim = 0`, a model whose config has no
`hidden_size` fails there, with an error that names `vision_encoder.path` and
asks for `vision_encoder.feature_dim`, the width of the features its vision
tower returns. The reverse, a path with the random encoder, which never reads
one, is refused when the config loads (see
[`VisionEncoderConfig`](#visionencoderconfig)).

### `[video]` and the `[data]` Hugging Face fields

```
video set && a data.hf_* field differs from its default  →  ValueError
```

A video run builds its dataset from `[video]`. From `[data]` it reads
`tokenizer_path` and the loader settings (`num_workers`, `pin_memory`,
`prefetch_factor`), so a Hugging Face field set there would be dropped
silently. The error lists each such field, with the `[video]` field to set
instead where there is one, and the defaults to put back:

| `[data]` field | Set instead |
|----------------|-------------|
| `hf_dataset_name` | `video.data_root` and `video.dataset_name` |
| `hf_dataset_split` | `video.split` |
| `hf_dataset_prompt_field` | `video.prompt`, one instruction for every clip |
| `hf_image_size` | `video.frame_size` |
| `hf_dataset_config`, `hf_dataset_text_field`, `hf_dataset_image_field`, `hf_streaming` | no counterpart |

The fields are compared with their defaults, so `hf_dataset_split = "train"`
or `hf_image_size = 224` passes, and an empty `hf_dataset_name` or
`hf_dataset_config` counts as unset like their default `None`.
`data.hf_max_images` is refused with `[video]` when `JobConfig` is built.

### MoE + torch.compile — warning, not error

```
model.is_moe && train.compile_model  →  logger.warning(…)
```

Routing produces data-dependent shapes that break `torch.compile`'s
graph, so the loop logs a warning but still runs. Set
`train.compile_model=false` for MoE runs.

### Flash attention and masked runs

```
model.sdpa_backend == "flash" && (
    data.pack_sequences && model.attention_backend == "sdpa" && a data source
    || video && vlm.arch in {"joint_decoder", "mot", "moma"}
             && the vlm section's class is not MoT
    || model.sliding_window < model.max_seq_len && model.attention_backend == "sdpa"
)  →  ValueError
```

Checked by the training setup on CUDA, after the CLI overrides and
before the process group starts
(`JobConfig.check_flash_attention_masks`). Evaluation and generation
are not checked at setup; on CUDA, a forward there that passes a dense
mask to `Attention`, such as video evaluation's frame mask under
Joint-Decoder or MoMa, or a sliding window over fewer than 128 tokens
under `attention_backend = "flex"`, raises the `ValueError` from
`Attention.forward`. PyTorch's CUDA FlashAttention
kernel takes no attention mask, and these runs build one: packed rows
read from a dataset mask their documents from each other, a sliding window
shorter than `model.max_seq_len` under `attention_backend = "sdpa"` masks the
keys outside it (one at least that long never binds and builds no mask), and the padded
frames of a video run are masked in self-attention, under
`attention_backend = "flex"` too, which turns only document and group
masks and a sliding window over at least 128 tokens into a block mask. The modality strategy, which `vlm.arch` picks,
masks frames in self-attention under Joint-Decoder, MoT and MoMa, while
Cross-Attention masks them in its cross-attention layers only, and the
attention the model builds, which the section's class picks, runs under
the configured backend except under MoT, so a run counts only when both
apply (`JobConfig.masks_frames_in_backend_attention`), as after a
`--vlm.arch` override. Image runs whose documents can hold several
images (`data.hf_max_images != 1`) are refused under `"sdpa"` when the
config is built, and on CUDA a dataset with text-only rows on the
single-image route (`data.pack_sequences = false` and
`data.hf_max_images = 1`) is refused by the same test when the data
pipeline is built, since only the dataset knows it has such rows. A
forward that passes a dense mask to SDPA some other way on CUDA, such as
attention groups from a collator of your own, raises a `ValueError` that
names the setting instead of PyTorch's `No available kernel`.

### Flash-attention implementations at setup

```
model.flash_attention_impl is not None && (
    the process runs without a CUDA device
    || torch.nn.attention.list_flash_attention_impls() does not list it
    || the GPU's compute capability major is not 9, the one FA3's kernels accept
    || flash_attn_interface, the module PyTorch imports for FA3, is not installed
    || torch.nn.attention.activate_flash_attention_impl raises
)  →  RuntimeError
```

Checked by `kempnerforge.training.runtime.apply_flash_attention_impl`,
which the training setup and `scripts/eval.py` call after the config
checks and before the process group starts, and `scripts/generate.py`
calls before it builds the model. These are refusals of the process, not
of the config, so they raise `RuntimeError`. A missing module is named
with how to install it, since PyTorch does not ship it and KempnerForge
does not depend on it (see
[Model § Flash-attention implementations](../architecture/model.md#flash-attention-implementations)).
Otherwise the implementation is activated once per process; with
`None` nothing is checked or activated.

### Global batch size at setup

```
train.global_batch_size is not None && (
    train.global_batch_size / (data-parallel size × train.batch_size) is below 1
    || ... is not a whole number
    || train.grad_accum_steps ∉ {1, that quotient}
)  →  ValueError
```

Checked by `kempnerforge.training.runtime.resolve_global_batch`, which
`setup_distributed` calls once the process group and the device mesh
exist and before any build phase, since only the mesh gives the
data-parallel size: `get_dp_info` multiplies `dp_replicate` by
`dp_shard`, so ranks that differ only in `tp`, `ep` or `pp` count once,
and the world size is never used. Each error names
`train.global_batch_size`, the data-parallel size and `train.batch_size`,
and says what to change; every rank reads the same config and mesh, so
every rank raises it. Otherwise `train.grad_accum_steps` becomes the
quotient, which rank 0 logs as
`train.global_batch_size 256 = data-parallel size 4 x train.batch_size 4 x train.grad_accum_steps 16`.
A `grad_accum_steps` of 1, its default, counts as unset, since the
config cannot tell it from one never written; any other value must
equal the quotient, so the two settings never disagree silently. To use
`global_batch_size` with a TOML that sets `grad_accum_steps`, remove it
from the TOML or pass `--train.grad_accum_steps=1`.

A resume, but not a `checkpoint.load_path` warm start, refuses a
checkpoint saved with `global_batch_size` set when this run's global
batch in sequences differs, before any state is read, naming both (see
[Auto-resume](../checkpointing/auto-resume.md)). A run that leaves the
setting unset takes the recorded value on when its resume is accepted.

`run_training_loop` checks the same equation before its first step, and
raises `ValueError`, naming `resolve_global_batch`, when
`train.global_batch_size` is set and differs from the data-parallel size
× `train.batch_size` × `train.grad_accum_steps`: a run assembled without
`setup_distributed` would otherwise train on the configured
accumulation, and its checkpoints would record a global batch it never
trained on.

### `checkpoint.resume_path` at startup

```
checkpoint.resume_path is set && (
    it lies inside checkpoint.dir, or checkpoint.dir inside it
    || checkpoint.dir holds no checkpoint && it is no complete step directory
       with a train_state.pt (missing, a latest link, a run's directory, a cut
       save, an hf-to-dcp import)
    || checkpoint.dir holds no checkpoint && the step its metadata.json records
       >= train.max_steps
    || checkpoint.dir holds a checkpoint whose metadata.json does not record
       it as resumed_from
)  →  ValueError
```

Checked by `restore_checkpoint` before any state is read, since only the
filesystem tells: rank 0 checks the path, links followed, and broadcasts
what it found, so every rank raises the same error, which names
`checkpoint.resume_path`, the path and what to change. `run_training`
makes the first three checks earlier, before it claims `checkpoint.dir`
(`check_resume_path`), the second and third while `checkpoint.dir` holds
no `latest` link and no `step_N` directory, so a start they refuse
writes nothing, neither into the source's directory nor a
`checkpoint.dir` of its own. A start that a check after the claim
refuses, such as the last one, releases the claim, since it has saved
nothing. A complete step directory is one that
[`is_complete_checkpoint`](../checkpointing/index.md#a-complete-save)
accepts. A source at or past `train.max_steps` would train no step and
save no checkpoint, so the error names both and says to raise
`train.max_steps`; a later start of the run resumes its own checkpoints,
whatever their step. The last check runs in `CheckpointManager.load` on the
checkpoint it settles on, on every rank from rank 0's read of its
`metadata.json`: a run started from `resume_path` records the source in
each of its checkpoints, and a later start may resume only a checkpoint
of that lineage (see
[Auto-resume § Starting a new run from a named checkpoint](../checkpointing/auto-resume.md#starting-a-new-run-from-a-named-checkpoint)).

### The batch record without a stateful loader

```
data.batch_record && the run's training loader is not a StatefulDataLoader  →  ValueError
```

Checked by `run_training_loop` before the first step, and by
`kempnerforge.training.batch_record.open_batch_record`, since only the
built pipeline tells: a run with no data source trains on random tokens
and has no loader, and a custom data pipeline can build another kind of
loader. The record reads the position a `StatefulDataLoader` keeps in the
epoch's global sample order (see
[Stateful dataloader § Recording what each step trained on](../data/stateful-dataloader.md#recording-what-each-step-trained-on)).
Every rank builds the same kind of loader from the config, so every rank
raises together. Rank 0 then opens the record, and every rank agrees that
it did, so a `checkpoint.dir` rank 0 cannot write to fails the run on
every rank before the first step too.

### A rollback cut without scheduler base rates

```
train.nan_max_rollbacks > 0 && train.nan_rollback_lr_factor < 1
&& the built scheduler has no base_lrs  →  ValueError
```

Checked by `run_training_loop` before the first step, since only the
built scheduler tells: every built-in scheduler is a `LambdaLR`, which
has `base_lrs`, but one a plugin registers may have none, as a
`SequentialLR` does not. The cut multiplies the base rates, so without
this check the first rollback would fail after it had moved the newer
checkpoints aside (see
[NaN detection § How the cut composes with the schedule](../resilience/nan-detection.md#how-the-cut-composes-with-the-schedule)).

## Example: a failing config and its error

```toml
# configs/train/bad.toml
[model]
dim = 1088           # 17 heads of 64 dimensions each
n_heads = 17         # prime → TP divisibility will fail
max_seq_len = 1024

[train]
seq_len = 2048       # exceeds max_seq_len

[distributed]
tp = 4
```

The config loads because `dim` is divisible by `n_heads` and the
resulting head dimension, 64, is even. Calling `validate(world_size=4)`
then raises:

```
ValueError: train.seq_len (2048) exceeds model.max_seq_len (1024)
```

Set `seq_len = 1024` and run validation again to see the next error:

```
ValueError: n_heads (17) must be divisible by tp (4)
```

`validate` is ordered — each call surfaces the first failing invariant.

## See also

- [Config sections](config-sections.md) — every field that these rules
  reference.
- [Architecture § Parallelism order](../architecture/parallelism-order.md)
  — the 5-step order these cross-section rules exist to protect.
