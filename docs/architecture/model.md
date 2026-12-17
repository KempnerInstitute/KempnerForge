# Model

The forward pass block by block, with pointers to the code that implements
each piece. KempnerForge's `Transformer` is a pre-norm Llama-style
decoder: token embedding → N transformer blocks → final RMSNorm →
output head. All components live under
[`kempnerforge/model/`](https://github.com/KempnerInstitute/KempnerForge/tree/main/kempnerforge/model).

## High-level flow

```
tokens (batch, seq_len)
   ↓ TokenEmbedding
hidden (batch, seq_len, dim)
   ↓ for each of n_layers TransformerBlocks:
   ↓   x = x + Attention(RMSNorm(x), cos, sin)
   ↓   x = x + MLP(RMSNorm(x))           (SwiGLUMLP or MoEMLP)
   ↓ final RMSNorm
   ↓ OutputHead (nn.Linear, bias=False)
logits (batch, seq_len, vocab_size)
```

Pre-norm means `LayerNorm` happens before attention and MLP, not after.
Implemented in
[`kempnerforge/model/transformer.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/transformer.py).

## Token embedding

`TokenEmbedding` wraps `nn.Embedding(vocab_size, dim)`. It is optional —
`None` on pipeline-parallel middle stages that only receive hidden states.
[`kempnerforge/model/embedding.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/embedding.py).

## RoPE (rotary position embedding)

Positions are injected inside each attention block, not added to the
embedding. `precompute_rope_frequencies(head_dim, max_seq_len, theta)`
returns two tables of shape `(max_seq_len, head_dim // 2)`:

- `cos` — cosines of `position * freq`
- `sin` — sines of the same

`apply_rope(x, cos, sin)` splits `x` along `head_dim` into two halves and
rotates them:

```
[x1, x2] → [x1·cos − x2·sin, x2·cos + x1·sin]
```

The rotation uses real-valued sin/cos (not complex arithmetic) so
`DTensor` metadata survives under `SequenceParallel` — a comment in
[`kempnerforge/model/position.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/position.py)
records that `.float()` stripped the `DTensor` wrapper in an earlier
version.

During generation, `Transformer.forward` slices `cos`/`sin` starting at
`kv_caches[0].seq_len` so incremental tokens get the correct absolute
positions. A caller may instead give the positions of the tokens being
appended (`position_ids`, by argument or on the `ModalityContext`) or the
rotation itself (`modality.rope_cos`/`rope_sin`, built from the same
tables), at prefill and at every decode step alike.

## Attention

`Attention` in
[`kempnerforge/model/attention.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/attention.py)
implements grouped-query attention (GQA).

### Projections

Four `nn.Linear(..., bias=False)` projections:

| Name | Shape |
|------|-------|
| `q_proj` | `dim → n_heads * head_dim` |
| `k_proj` | `dim → n_kv_heads * head_dim` |
| `v_proj` | `dim → n_kv_heads * head_dim` |
| `o_proj` | `n_heads * head_dim → dim` |

`head_dim` defaults to `dim // n_heads`; `model.head_dim_override` sets it
directly, so `n_heads * head_dim` need not equal `dim`.

GQA is configured by the ratio `n_heads / n_kv_heads`:

- `n_kv_heads == n_heads` → multi-head attention (MHA)
- `n_kv_heads == 1` → multi-query attention (MQA)
- anything in between → GQA (`configs/model/llama_7b.toml` uses
  `n_heads=32, n_kv_heads=8`)

After Q/K/V are computed, KV heads are expanded to `n_heads` via
`repeat_interleave(n_rep, dim=1)` so SDPA sees aligned shapes.

### QK-Norm

When `qk_norm=True`, per-head `RMSNorm(head_dim, eps=norm_eps)` is applied to Q and K
before RoPE. Stabilizes attention logits at scale (Gemma, DeepSeek-V3).

### Attention paths

1. **Masked** (packed `doc_ids`, visibility groups or a key padding mask passed
   to the model, or a `model.sliding_window` shorter than the sequence):
   `kempnerforge.model.masking.build_attention_mask` combines document
   isolation, bidirectional visibility groups, the sliding window and key
   validity into one mask, built once per forward at the Transformer or
   pipeline-stage boundary in the form the configured backend consumes (a
   dense boolean mask for SDPA; for flex a `BlockMask`, or the dense mask when
   a key padding mask applies or a sliding window alone narrows a forward of
   fewer than 128 tokens). Every block receives it as `attn_mask`.
2. **Standard causal** (training and prefill into an empty cache, no mask
   inputs and no sliding window shorter than the sequence): SDPA with
   `is_causal=True`.
3. **Single-token decode** (`seq_len == 1` with a KV cache, no sliding
   window shorter than the keys): no mask, so the query attends to all
   cached positions.
   `is_causal=True` here would incorrectly restrict attention to only the
   first key. A single token appended to a `SlidingWindowKVCache` without
   `valid_keys` gets back exactly the keys its window sees, at most `W`, so
   it takes this path at any length. A prefill into an
   empty cache accepts attention groups (as an argument or on the
   `ModalityContext`) and `valid_keys`, and builds its mask as path 1 does,
   except that a prefill given both `valid_keys` and a sliding window builds
   it as path 4 does, groups included, so its window counts valid keys too.
   `doc_ids` and a key padding mask are still refused with a KV cache.
4. **Several tokens appended to a filled cache** (`seq_len > 1` with cached
   keys): SDPA with `torch.nn.attention.bias.causal_lower_right`, so each new
   token attends to every cached key and to the new keys up to its own
   position. `is_causal=True` would align the triangle to the first key
   instead. With `valid_keys` or a sliding window shorter than the keys after
   the append, a forward on a filled cache, of one token or several, uses the
   dense mask from
   `kempnerforge.model.masking.build_cached_attention_mask` instead: the same
   end-aligned causal triangle, narrowed to each row's valid keys and then to
   the last `W` of those. With a `SlidingWindowKVCache` the cached keys are
   the ones it holds and returns, not every earlier position.

A further, slower path fires only when `capture_attention_weights=True`:
`_attention_with_weights` computes `softmax(Q·Kᵀ / √d)` manually so
attention weights can be extracted for interpretability. Don't enable it
for training runs. It needs the dense mask: a forward given a `BlockMask`
raises, since the flex kernel fuses the mask and never forms an
attention-weight matrix.

### Sliding window

`model.sliding_window = W` limits every layer to the last `W` positions, the
query's own included (`0 <= q - k < W`); the default `None` attends to every
earlier position. One window applies to every layer: alternating windowed
and full layers, as some architectures do, is not supported.

The window is one more term of the mask `build_attention_mask` builds, so it
reaches every path above, and each pipeline stage builds it as the full
model does:

- With packed `doc_ids`, each token sees the last `W` tokens of its own
  document.
- It narrows the causal term only: tokens that share an attention group
  still see each other at any distance.
- GQA works as before: the mask broadcasts over heads, and flex still passes
  `enable_gqa`.
- Under `attention_backend = "sdpa"` the window is a dense
  `seq_len x seq_len` mask, which costs O(seq_len²) memory and keeps SDPA off
  the FlashAttention kernel; `ModelConfig` logs a warning that says so,
  unless the window is at least `max_seq_len`. Under `"flex"` it is a
  `BlockMask`, unless a key padding mask applies, and
  the blocks outside the band are skipped: at `seq_len = 1024` and `W = 128`,
  each 128-query block reads at most 2 key blocks, where causal attention
  reads up to 8.
- Under `"flex"`, a window alone on a forward of fewer than 128 tokens, one
  flex block, takes the dense mask and SDPA instead. One block leaves nothing
  to skip, and Inductor compiles FlexAttention with fewer than 128 queries
  into its decode kernel, which fails on CUDA for such a window of 48 to 127
  tokens (torch 2.14.1). Training never takes this path, since flex needs
  `train.seq_len ≥ 128`; a short evaluation, scoring or generation forward
  does, so on CUDA it needs an `sdpa_backend` other than `"flash"`. Documents
  and attention groups keep the `BlockMask` at those lengths.
- Decoding against a KV cache attends to the last `W` keys through
  `build_cached_attention_mask`, so it matches the full forward. With
  `valid_keys` the window counts the keys `valid_keys` keeps, not positions
  or cache slots, from the prefill into empty caches on. So a row of a batch
  padded on the right decodes as it would alone, as one padded on the left
  does, and a prompt whose `valid_keys` skip keys inside it gives the same
  logits prefilled in one forward or in chunks. A `KVCache` still holds
  every position up to its `max_seq_len`; a `SlidingWindowKVCache` holds
  only the last `W` keys, `W` slots per layer, and gives the same logits to
  float tolerance (`generate(..., window_cache=True)`, `scripts/generate.py
  --window_cache`; see
  [Generation § Sliding-window KV cache](../training/generation.md#sliding-window-kv-cache)).
- A window that covers every key, at least `seq_len` in a forward or at
  least the cached and appended keys in a decoding step, narrows nothing and
  builds no mask, so attention takes path 2, 3 or 4 as it does without a
  window, FlashAttention kernel included. A window of at least `max_seq_len`
  never binds.
- MFU counts `min(seq_len, W)` positions in the attention term (see
  [MFU](../metrics-and-profiling/mfu.md)).
- `dcp-to-hf` writes the window into a Mixtral export and refuses a dense
  export, since Llama has no window (see
  [HF conversion](../checkpointing/hf-conversion.md#what-transformers-can-load)).

A VLM run (`[vlm]`) refuses the window, and so does a MoT model when it is
built, since MoT attends over its modality streams with RoPE positions that
restart at 0 in each. MoMa runs the shared `Attention` over one residual
stream, so a MoMa model built in code takes the window. Under
`model.sdpa_backend = "flash"` the training setup refuses a window shorter
than `max_seq_len` with `attention_backend = "sdpa"` (see
[Validation rules](../configuration/validation-rules.md#flash-attention-and-masked-runs)).

### KV cache placement

KV cache update happens **after** RoPE, **before** GQA expansion. That
ordering is intentional: cached keys already carry their rotary positions,
and the cache stores `n_kv_heads` tensors, not the expanded `n_heads`
copies.

### Compiled FlexAttention helpers

`kempnerforge/model/masking.py` compiles `flex_attention` and
`create_block_mask` into plain module globals. They are globals rather than a
cached factory on purpose: Dynamo warns that it ignores `functools.lru_cache`
wrappers and traces the wrapped body directly, which it flags as a
silent-incorrectness risk. Keep them module-level.

### SDPA backend

`sdpa_backend` (default `"auto"`) selects flash / mem-efficient / cudnn /
math via a context manager. `"auto"` lets PyTorch pick. Cached multi-token
appends without `valid_keys` or a sliding window shorter than their keys use
`causal_lower_right` without a dense mask or kernel fallback, so a pinned
flash backend stays enabled.
The CUDA flash kernel takes no dense mask, so under `"flash"` a forward
that passes one to SDPA on CUDA (packed documents, padded frames,
attention groups, a sliding window shorter than the keys) raises a
`ValueError`, and the training
setup refuses the configs that build one (see
[Validation rules](../configuration/validation-rules.md#flash-attention-and-masked-runs)).
Capturing attention weights computes attention without SDPA and is not
affected.

Under `attention_backend = "flex"`, only a forward given a `BlockMask` runs
FlexAttention, which `sdpa_backend` does not select. Every other forward runs
exactly as under `"sdpa"`, and `sdpa_backend` applies to it as it does there.

### Flash-attention implementations

`flash_attention_impl` (default `None`) runs a PyTorch prototype flash-attention
implementation behind SDPA's flash backend in place of its default
FlashAttention-2. Its one value is `"FA3"` (FlashAttention-3), a name
`torch.nn.attention.list_flash_attention_impls()` returns. PyTorch marks it a
prototype and does not use it unless asked. It does not ship its kernels either:
activating it imports a module built from
[flash-attention](https://github.com/Dao-AILab/flash-attention), which
KempnerForge does not depend on, so you install it yourself.

| Value | Module PyTorch imports | GPU | Install |
|-------|------------------------|-----|---------|
| `"FA3"` | `flash_attn_interface` | Hopper (compute capability 9.0, such as H100 and H200) | build the `hopper/` directory of flash-attention: `cd hopper && python setup.py install` |

PyTorch also lists `"FA4"`, which the field refuses. flash-attn-4 has only beta
releases (`pip install --pre flash-attn-4`), and PyTorch before 2.14 unpacks two
values from its forward, which returns five, so under KempnerForge's
`torch>=2.12` floor it would pass setup and fail at the first forward.

A set value needs `attention_backend = "sdpa"` and `sdpa_backend = "flash"`,
checked when the config is built. Only `"flash"` pins the backend the
implementation replaces: under `"auto"` PyTorch picks the kernel, and on GPUs
of compute capability 9.x or 10.x (Hopper, data-center Blackwell) with cuDNN
newer than 9.15.0 it tries cuDNN attention first. `"flash"` takes no attention
mask, so the runs that build one are
refused as before (see
[Validation rules](../configuration/validation-rules.md#flash-attention-and-masked-runs)).

The training setup, `scripts/eval.py` and `scripts/generate.py` activate it
once per process, before the first forward
(`kempnerforge.training.runtime.apply_flash_attention_impl`), and refuse a
process that cannot run it (see
[Validation rules](../configuration/validation-rules.md#flash-attention-implementations-at-setup)).
Code that builds the model from the config without these setups, such as a
direct `build_parallel_model` call, does not activate it and runs
FlashAttention-2 under `"flash"`. The kernels are registered process-wide, for
every SDPA call that runs the flash backend on CUDA. Attention that does not run
under `sdpa_backend`, such as MoT's, the cross-attention layers' or a vision
encoder's, runs them only where PyTorch picks the flash backend for it, which is
rare on the GPUs where `"auto"` tries cuDNN attention first.

- FP8: `train.compute_precision = "fp8"` converts linear layers only, so
  attention inputs stay bf16 and run the bf16 kernels. FlashAttention-3's FP8
  attention, forward-only in PyTorch's prototype, is not used.
- `torch.compile`: the kernels are registered with PyTorch's dispatcher, so a
  compiled model calls them too, and PyTorch's own tests cover compiled
  FlashAttention-3 forward and backward.
- Inputs: the kernels take bf16 or fp16 and no dropout; `Attention` passes no
  dropout.

`None` changes nothing: SDPA runs as it did before the field existed.

### Attention backend

`attention_backend` (default `"sdpa"`) chooses the form of path 1's mask.
Under `"sdpa"` it is a dense `(B, 1, S, S)` bool mask, which is not a
FlashAttention-2 shape, so SDPA runs the mem-efficient kernel. Under
`"flex"` it is a FlexAttention `BlockMask`, unless a key padding mask
applies or a sliding window alone narrows a forward of fewer than 128 tokens
(see [Sliding window](#sliding-window)): the mask predicate compiles into
the attention kernel, fully-masked blocks are skipped rather than computed,
and GQA goes through `enable_gqa`, so repeated K/V heads are never
materialized. The setting only matters for a masked forward; an unpacked
batch without a sliding window shorter than its sequence takes the
`is_causal` fast path either way.

Measured on one H200 with torch 2.14.1, 134M params (`dim=768`, 12 layers,
12 heads), forward+backward, 8 documents per sequence, median of 3 runs
([`benchmarks/micro/bench_forward.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/benchmarks/micro/bench_forward.py)):

| seq_len | `sdpa` packed | `flex` packed | speedup | peak memory |
|---|---|---|---|---|
| 512 | 281k tok/s | 299k tok/s | 1.06x | 4.97 → 4.87 GB |
| 2048 | 244k tok/s | 316k tok/s | **1.29x** | 10.16 → 9.36 GB |
| 8192 | 128k tok/s | 301k tok/s | **2.35x** | 12.66 → 9.38 GB |

Three things worth reading off that table:

- **The win shrinks toward short sequences, and on one GPU it does not
  reverse.** At 512 the two are near parity (1.06x): the mask block size is
  128, so a short sequence has little block sparsity to exploit and mask
  construction is a larger share of the step. On 4 GPUs it does reverse: flex
  runs at 0.88-0.95x of the dense mask from 512 to 2048 under FSDP, and at
  0.85x at 512 under PP
  ([`benchmarks/flex_packing_parallel/`](https://github.com/KempnerInstitute/KempnerForge/tree/main/benchmarks/flex_packing_parallel)).
  Separately, `seq_len < 128` is rejected outright, because an
  Inductor-compiled model leaks attention across document boundaries there.
  That is a correctness bound, not a performance one — the kernel is exact at
  those lengths in isolation, so the fault sits in Inductor codegen rather than
  in FlexAttention; the cause is unestablished and the bound is empirical.
- **The gap widens with sequence length**, because the dense path's cost is
  quadratic in `seq_len` while the block-diagonal one is closer to
  quadratic in *document* length. At 8192 the dense-mask path is slower
  than not packing at all (128k vs 237k tok/s unpacked). Flex at 8192 (301k)
  is *faster* than unpacked causal: causal SDPA skips the key blocks above
  the diagonal, and flex also skips the blocks between documents.
- **Memory falls by one mask-sized tensor per layer.** The dense mask is
  built once per forward, but the difference is 12 × B·S² × 2 bytes at every
  length, one bf16 `(B, 1, S, S)` tensor per layer: at `S=8192`, `B=2`,
  12 × 268 MB = 3.2 GB of the 3.3 GB. That fits each layer's SDPA call
  turning the shared bool mask into an additive bias in the compute dtype and
  keeping it for backward. Flex keeps none.

`create_block_mask` is itself compiled: 0.22 ms at `S=2048` and 0.30 ms at
`S=8192, B=8`, against a 52-54 ms step. It does not show up in the table.

More documents per sequence makes the mask sparser, so flex improves while
the dense path does not move at all (at `S=2048`: 302k / 319k / 319k tok/s
for 2 / 16 / 64 documents, against a flat 244k for `sdpa`). GQA widens the
gap further (1.36x at `S=2048`, `n_heads=12`, `n_kv_heads=4`), since flex
passes `enable_gqa` instead of materializing repeated K/V heads.

## MLP

Two dense variants, keyed by `activation`:

- **`SwiGLUMLP`** (`activation="silu"`, Llama-style) — three linears:
  `gate_proj + up_proj → SiLU(gate) * up → down_proj`.
- **`StandardMLP`** (`"gelu"` or `"relu"`) — two linears:
  `up_proj → activation → down_proj`.

[`kempnerforge/model/mlp.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/mlp.py).
The helper `build_mlp(dim, hidden_dim, activation)` looks the variant up
in the `"mlp"` registry.

### MoE variant

When `ModelConfig.is_moe` is True, layers where
`(layer_idx + 1) % moe.frequency == 0` swap `SwiGLUMLP` for `MoEMLP` (see
[`kempnerforge/model/moe.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/moe.py)).
`moe.frequency=1` makes every layer MoE; `moe.frequency=2` interleaves
dense and MoE layers, with layer 0 staying dense. The block builds the
layer with `build_moe_layer(config)`, which calls the builder registered
under `moe` for `moe.type` and refuses anything but an `MoEMLP` (a
subclass included) with a `TypeError`; core's `"standard"` is
`build_moe` with the `[model.moe]` settings. See
[`docs/moe/`](../moe/index.md) for the full MoE stack.

## RMSNorm

`RMSNorm(dim, eps=1e-5)` in
[`kempnerforge/model/norm.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/norm.py).
A single learned scale vector (`self.weight`, init 1s), no bias, no mean
subtraction:

```
x.float() * rsqrt(mean(x² , dim=-1, keepdim=True) + eps) * weight → cast back
```

The float32 cast-and-cast-back is deliberate — it prevents the variance
statistic from overflowing in bf16 for long sequences.

`LayerNorm` is also registered under the `"norm"` registry key
`"layernorm"` if you want it; everything else in the codebase assumes
`"rmsnorm"`.

## Output head

`OutputHead` is `nn.Linear(dim, vocab_size, bias=False)`. Optional, like
`TokenEmbedding` — `None` on pipeline-parallel non-final stages.

When `ModelConfig.tie_embeddings=True` (and both layers exist), the head
shares its weight with the embedding via `OutputHead.tie_weights(emb)`
(`self.proj.weight = emb.embedding.weight`). A meta-device build, which
tensor parallelism uses, loses the tie in `to_empty()`, which gives each
module a parameter of its own, unless FSDP2 wraps the model first, as on
a mesh with a data-parallel dimension: its DTensor parameters are swapped
in place. `init_weights_and_freqs()` ties the two again when needed,
before it initializes the shared weight once.

## TransformerBlock

One block's `forward` is five lines:

```python
x = x + self.attention(self.attention_norm(x), rope_cos, rope_sin,
                       kv_cache=kv_cache, attn_mask=attn_mask)
x = x + self.mlp(self.mlp_norm(x))
return x
```

Pre-norm + residual, both for attention and for MLP. No
`drop_path`/`stochastic_depth`; no learnable scale on the residual branch.

## Transformer assembly

`Transformer` owns:

- `token_embedding` (optional)
- `layers: nn.ModuleDict[str, TransformerBlock]` — keyed by `str(i)`
  instead of `nn.ModuleList` so checkpoint FQNs are stable under DCP
- `norm` — final `RMSNorm`
- `output_head` (optional)
- `_rope_cos`, `_rope_sin` — precomputed frequency tables stored as plain
  attributes (not buffers) so `model.to(bf16)` doesn't cast them to bf16

The embedding and the head are constructor knobs, not config fields:
`Transformer(config, include_token_embedding=False)` or
`include_output_head=False` builds the model without that module, so the
attribute is `None` and its state-dict keys never exist. Without the
embedding, pass pre-embedded inputs through
`ModalityContext(inputs_embeds=...)` (`tokens` raises); without the head,
`forward` returns the final hidden states. `tie_embeddings=True` with
either module omitted raises `ValueError`. So does `generate()`, and tensor
parallelism is not supported for such a model (`apply_tensor_parallel`
raises).

Extra helpers on `Transformer`:

- `init_weights_and_freqs()`: called after `model.to_empty(device=...)`
  to fill parameter values after meta-device materialization, first
  tying a tied output head to the embedding again
- `set_moe_step(step, max_steps)`: forwards the current step to every
  `SigmoidTopKRouter`, each MoT modality's included, for the adaptive
  bias schedule
- `get_moe_aux_loss()` and `get_moe_router_z_loss()`: sum the MoE aux
  loss and the router z-loss over every router, one per modality on a
  MoT layer; return 0 for dense models
- `get_expert_counts()`: returns `{layer_idx: counts}` for flat MoE
  layers; empty for dense, MoT and MoMa models
- `get_mot_expert_counts()`: returns `{layer_idx: {modality: counts}}`
  for MoT MoE layers, one router per modality; `get_moma_expert_counts()`
  is the MoMa counterpart

The whole class is registered under the `"model"` registry key
`"transformer"`, which is what the training loop asks for.

## Weight initialization

`init_weights(model, config)` in
[`kempnerforge/model/init.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/init.py)
applies the GPT-2 / Llama convention:

- 2-D parameters (`Linear` weights, `Embedding`) get
  `normal(0, config.init_std)` — default `0.02`.
- Parameters whose name ends in `o_proj.weight` or `down_proj.weight`, or
  in `latent_up.weight` (a latent MoE layer's projection back to `dim`),
  get scaled by `1 / sqrt(2 * n_layers)`. Without this, the residual
  stream's variance grows linearly with depth. A latent layer's
  `latent_down` keeps `init_std`, and its routed experts are drawn after
  both projections (see [LatentMoE](../moe/latent-moe.md)).
- Packed experts (`moe.packed_experts = true`) are drawn as the unpacked
  experts they stack: after the layer's router and shared expert, one
  expert at a time, each projection drawn in a linear layer's `(out, in)`
  layout and stored transposed, with `down_w` at the same
  `1 / sqrt(2 * n_layers)` scale as `down_proj`. From one seed, both
  layouts start with the same weights. The exception is a build under
  tensor parallelism: its device mesh always has a `dp_shard` dimension
  (of size 1 without data parallelism), so FSDP2 shards the meta-device
  model before init, and each packed weight is drawn whole, at the same
  scales but with other values.
- Under expert parallelism, each rank draws every routed expert of a
  layer, in order, and keeps its own; the others go to a spare tensor
  shaped like the rank's own. Without tensor parallelism the whole model
  is initialized before `apply_expert_parallel` slices the experts, so
  the ranks hold slices of one draw. Under tensor parallelism it is
  initialized after the slicing: the EP ranks start with different
  experts, and the routers, shared experts and every other weight start
  equal on every EP rank. Unpacked experts, and the weights drawn after
  them, get the values of the same build without EP. Packed weights
  there are DTensors, drawn whole once per EP rank, in rank order, each
  rank keeping the draw in its own place, and what they and the weights
  drawn after them get depends on the device:
  - On a GPU, each shard of a DTensor draw starts at its own place in
    the generator's stream, and the stream then moves on by the whole
    tensor, so the weights drawn after the packed experts get the values
    of the build without EP. The packed experts are that build's too
    only at a `dp_shard` of at least `num_experts`, where each rank
    draws at most one expert of a weight, at the same place in the
    stream and in the same size as without EP.
  - On a CPU mesh, a DTensor draw fills only the rank's own shard.
    FSDP2 gives each `dp_shard` rank `ceil(n / dp_shard)` of a packed
    weight's `n` experts (fewer, or none, on the last ranks), so under
    EP a rank draws its share of the `num_experts / ep` experts its
    weight holds `ep` times, and without EP its share of all
    `num_experts` once. At a `dp_shard` of 1 both come to
    `num_experts`, and the packed experts are the matching slice of the
    build without EP. At a larger `dp_shard` they hold other values, and
    the weights drawn after them get the values of the build without EP
    only when `ceil(num_experts / dp_shard)` equals
    `ep * ceil(num_experts / (ep * dp_shard))`, as when `dp_shard`
    divides `num_experts / ep`. They do not with 2 experts at
    `dp_shard` 2 x `ep` 2 x `tp` 1, where `dp_shard` rank 0 draws two
    experts and rank 1 none, against one each without EP, or with 4
    experts at `dp_shard` 4 x `ep` 2 x `tp` 2: there every weight drawn
    after the first MoE layer differs from the build without EP, though
    it is still equal on every EP rank.
- Biases and norm weights are left at their defaults (zeros and ones).
- Meta-device parameters are skipped — `init_weights_and_freqs()` runs
  after materialization.

## Registry keys

Swap pieces without touching the transformer code by registering a new
builder under the right category:

| Category | Existing keys | Selected by | Builder | Looked up in |
|----------|---------------|-------------|---------|--------------|
| `"model"` | `"transformer"` | `model.model_type` | `@registry.register_model(...)` | `build_parallel_model` |
| `"mlp"` | `"swiglu"`, `"standard_gelu"`, `"standard_relu"` | `model.activation` (mapped) | `registry.register("mlp", ...)` | `build_mlp` |
| `"norm"` | `"rmsnorm"`, `"layernorm"` | `model.norm_type`, `adapter.pre_norm` | `registry.register("norm", ...)` | `build_norm` |
| `"moe"` | `"standard"` | `model.moe.type` | `registry.register("moe", ...)` | `build_moe_layer` |
| `"router"` | `"softmax_topk"`, `"sigmoid_topk"` | `model.moe.router` | `registry.register("router", ...)` | `build_router` |
| `"optimizer"` | `"adamw"`, `"lion"`, `"muon"`, `"schedule_free_adamw"` | `optimizer.name` | `@registry.register_optimizer(...)` | `build_optimizer` |
| `"scheduler"` | `"cosine"`, `"linear"`, `"wsd"`, `"constant"`, `"rex"`, `"none"` | `scheduler.name` | `@registry.register_scheduler(...)` | `build_scheduler` |
| `"loss"` | `"cross_entropy"`, `"chunked_cross_entropy"` | `train.loss_fn` | `@registry.register_loss(...)` | `build_loss_fn` |
| `"adapter"` | `"mlp_2layer"`, `"linear"`, `"avgpool"`, `"concatpool"`, `"attentional_pool"` | `adapter.type` | `@registry.register_adapter(...)` | `build_adapter` |
| `"vision_encoder"` | `"random"`, `"siglip2"`, `"clip"` | `vision_encoder.type` | `@registry.register_vision_encoder(...)` | `build_vlm_wrapper`, and `_build_vlm` under `build_parallel_model` |
| `"vlm_config"` | `"joint_decoder"`, `"cross_attention"`, `"mot"`, `"moma"` | `vlm.arch` | `@registry.register_vlm_config(...)` | the config loader (the `[vlm]` table), `VLMConfig.for_arch` |
| `"modality_strategy"` | `"joint_decoder"`, `"cross_attention"`, `"mot"`, `"moma"` | `vlm.arch` | `@registry.register_modality_strategy(...)` | `build_modality_strategy` |
| `"video_dataset"` | `"webvid"` | `video.dataset_type` | `@registry.register_video_dataset(...)` | `build_video_dataset` |
| `"sampling_policy"` | `"uniform"` | `video.sampling_policy` | `@registry.register_sampling_policy(...)` | `decode_video_frames` |
| `"dyn_ckpt_strategy"` | `"power2"` | `checkpoint.dyn_ckpt_window.strategy` | `@registry.register_dyn_ckpt_strategy(...)` | `DynamicCheckpointWindow.is_milestone` |
| `"adapter_accepts"` | `"avgpool"`, `"concatpool"` | `adapter.type` | `@registry.register_adapter(..., accepts=...)` | `AdapterConfig._fields_in_use` |
| `"adapter_output_num_tokens"` | `"attentional_pool"`, `"avgpool"`, `"concatpool"` | `adapter.type` | `@registry.register_adapter(..., output_num_tokens=...)` | `AdapterConfig.output_num_tokens` |

The last two categories hold an adapter's declarations rather than a
component: `register_adapter` files its `accepts` and
`output_num_tokens` arguments, when given, under the adapter's name, and
`AdapterConfig` reads them for `adapter.type`.

See [Configuration](../configuration/index.md) for the step-by-step
pattern for registering new components.

## Where to read next

- [Parallelism order](parallelism-order.md): how FP8, TP, EP, AC, and
  FSDP2 are layered on top of this module tree.
- [Data flow](data-flow.md) — the training-loop path that feeds this
  forward pass.
