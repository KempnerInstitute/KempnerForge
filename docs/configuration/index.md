# Configuration

Every run is driven by a typed `JobConfig` built from three layers:
dataclass defaults, a TOML preset, and `--section.key=value` CLI
overrides. All three flow through `load_config` in
[`kempnerforge/config/loader.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/loader.py).

```python
from kempnerforge.config import load_config

config = load_config("configs/train/debug.toml",
                     cli_args=["--model.dim=512", "--train.compile_model=false"])
config.validate(world_size=1)
```

`validate(world_size)` enforces cross-section rules that a single
dataclass can't check on its own (e.g. parallelism factors × world size,
`tie_embeddings` vs PP, FP8 vs TP with PP, MoE vs PP). `JobConfig.__post_init__`
checks others when the config loads (e.g. `[video]` needs `[vlm]`, and the
limits of VLM packing).

## Layering

1. **Defaults** — every dataclass in
   [`kempnerforge/config/`](https://github.com/KempnerInstitute/KempnerForge/tree/main/kempnerforge/config)
   declares field defaults that reproduce a 7B Llama-like run.
2. **TOML preset** — `configs/train/*.toml` overlays those defaults.
   Unknown keys raise `ValueError` (catches typos like `modell.dim`
   immediately, not at step 1000).
3. **CLI overrides** — each `--section.key=value` flag rewrites the
   layered dict. `ast.literal_eval` parses ints, floats, lists, tuples,
   and booleans; anything unparseable stays as a string.

The config is built once, from the dataclass defaults and the merged
layers, so every `__post_init__` check reads the TOML and the overrides
together. A default that `__post_init__` derives from other fields
follows them whichever layer sets them: an unset `model.n_kv_heads` takes
the merged `model.n_heads`, and a `[vlm]` run without `[adapter]` gets
the default adapter.

## Pages

```{toctree}
:maxdepth: 1

config-sections
cli-overrides
validation-rules
registry
```

- **[Config sections](config-sections.md)** — `JobConfig` and its
  sub-configs, the VLM and video sections included, field by field.
- **[CLI overrides](cli-overrides.md)** — dotted-path syntax, booleans,
  lists, nested dataclasses.
- **[Validation rules](validation-rules.md)** — per-dataclass
  `__post_init__` checks plus the cross-section rules of
  `JobConfig.__post_init__` and `JobConfig.validate(world_size)`.
- **[Registry](registry.md)**: the sixteen registry categories, fourteen
  of components (`model`, `optimizer`, `scheduler`, `loss`, `norm`,
  `router`, `mlp`, `adapter`, `vision_encoder`, `vlm_config`,
  `modality_strategy`, `video_dataset`, `sampling_policy`,
  `dyn_ckpt_strategy`) and two of adapter declarations
  (`adapter_accepts`, `adapter_output_num_tokens`), and how to plug a
  new builder in.

## See also

- [Architecture § Design principles](../architecture/index.md#design-principles)
- [Parallelism order](../architecture/parallelism-order.md) — the
  invariants the cross-section validator enforces.
