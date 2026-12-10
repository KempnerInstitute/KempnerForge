# Generation

Autoregressive decoding for research and debug, implemented in
[`kempnerforge/model/generate.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/generate.py).
Single-GPU only — not a production serving path.

## `sample`

```python
from kempnerforge.model.generate import sample

next_token = sample(logits, temperature=1.0, top_k=0, top_p=1.0)
# (batch, vocab_size) -> (batch,)
```

Applies, in order:

1. **`temperature == 0`** → `logits.argmax(dim=-1)` (greedy; short-circuit,
   none of the filters below run).
2. **Temperature scaling** → `logits / temperature`.
3. **Top-k filtering** → keep the `top_k` largest values per batch row,
   mask the rest with `-inf`. `top_k=0` disables.
4. **Top-p (nucleus) filtering** → sort descending, keep the smallest
   prefix whose probabilities sum to < `top_p`. `top_p=1.0` disables.
5. **Sample** → `torch.multinomial(probs, num_samples=1).squeeze(-1)`.

The order matters: top-k and top-p both operate on temperature-scaled
logits, not raw ones.

You can call `sample()` standalone for custom decode loops — it's the
one-shot primitive behind `generate()`.

## `generate`

```python
from kempnerforge.model.generate import generate

@torch.no_grad()
def generate(
    model: Transformer,
    prompt_tokens: torch.Tensor,        # (batch, prompt_len)
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    window_cache: bool = False,
) -> torch.Tensor:                      # (batch, total_len)
```

What it does:

1. Saves `was_training`, switches `model.eval()`.
2. Validates `prompt_len + max_new_tokens ≤ model.config.max_seq_len`
   — raises `ValueError` otherwise.
3. Allocates one `KVCache` per transformer layer, sized for the full
   sequence (`batch_size, total_len, n_kv_heads, head_dim`), matching
   the model's parameter dtype. With `window_cache=True` and a
   `model.sliding_window` shorter than `total_len`, it allocates one
   `SlidingWindowKVCache` of `sliding_window` slots per layer instead
   (see [Sliding-window KV cache](#sliding-window-kv-cache)).
4. **Prefill**: forwards the whole prompt through the model with the
   KV caches; grabs the last-position logits.
5. **Decode loop**: for `max_new_tokens` iterations:
   - `sample()` to pick the next token.
   - If `eos_token_id` is set, OR it into a per-row `done` mask; break
     early if `done.all()`.
   - Forward the single sampled token (`next_token.unsqueeze(1)`) with
     the same KV caches to get the next logits.
6. Restores `model.train()` if `was_training`.
7. Returns `torch.cat([prompt_tokens, generated], dim=1)`.

## KV cache

Imported from
[`kempnerforge.model.attention`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/attention.py).
`generate()` allocates one cache per layer and passes them through the
model via `model(..., kv_caches=kv_caches)`.

Size: `batch_size × total_len × n_kv_heads × head_dim × 2 (K+V) × dtype_bytes`
per layer, times `n_layers`. For a 7B Llama-3 at `batch=1, total_len=8192,
bf16` that's ~2 GB of KV cache — easily fits on a single H200 but
watch the budget for larger batches or longer contexts. A
`SlidingWindowKVCache` takes `sliding_window` in place of `total_len`.

Under `model.sliding_window`, each new token attends to the last
`sliding_window` keys only, its own included, so decoding matches the full
forward. A `KVCache` still holds all `total_len` positions; a
`SlidingWindowKVCache` holds only the last `sliding_window` keys (see
[Sliding-window KV cache](#sliding-window-kv-cache)). A decode loop of your
own that passes `valid_keys` to `Transformer.forward`, to skip the padding of
prompts of different lengths, gets a window that counts the keys `valid_keys`
keeps rather than positions or cache slots, from the prefill on. So a row
padded on the right decodes as it would alone, and a prompt whose `valid_keys`
skip keys inside it gives the same logits prefilled in one forward or in
chunks.

Against a `KVCache`, each decoding step whose keys, the cached ones and its
own, outnumber `sliding_window` passes the window to SDPA as a dense mask,
under either attention backend, so on CUDA, decoding past the first
`sliding_window` positions needs an `sdpa_backend` other than `"flash"`.
Under `attention_backend = "sdpa"` a prompt longer than the window needs it
from the prefill on. Under `"flex"` a prefill of at least 128 tokens takes a
block mask instead, while a shorter prompt longer than the window takes the
dense mask too, as one prefilled with `valid_keys` does. A window of at least
`model.max_seq_len`, which `total_len` never exceeds, builds no mask at any
step.

### Sliding-window KV cache

A model with `model.sliding_window = W` never attends to more than the last
`W` keys, so it can decode against a cache of `W` slots per layer, whatever
the sequence length:

```python
output = generate(model, prompt, max_new_tokens=4096, temperature=0, window_cache=True)
```

`window_cache=True` allocates one `SlidingWindowKVCache` of `W` slots per
layer when `W < prompt_len + max_new_tokens`, which cuts the cache from
`total_len` to `W` positions; otherwise the `KVCache` of `total_len`
positions is already the smaller one and is kept. The logits match the full
cache's to float tolerance. It is off by default, so a run that does not ask
for it decodes exactly as before, and a model without a window refuses it.
On the command line, pass `--window_cache` to `scripts/generate.py` (see
below).

In a decode loop of your own, pass a list of `SlidingWindowKVCache`, one per
layer, as `kv_caches`:

```python
from kempnerforge.model.attention import SlidingWindowKVCache

config = model.config
caches = [
    SlidingWindowKVCache(batch, config.sliding_window, config.n_kv_heads,
                         config.head_dim, dtype, device)
    for _ in range(config.n_layers)
]
logits = model(prompt, kv_caches=caches)
```

How it works and what it asks of the loop:

- Each slot holds a key and value after RoPE and before GQA expansion, as in
  `KVCache`: per row, the last `W` keys kept so far, oldest first, after empty
  slots until `W` are kept. `cache.positions` gives the index of each slot's
  key among the appended keys, `-1` for an empty one (not its RoPE position
  when `position_ids` are passed), and `cache.seq_len` counts every key
  appended, so the default RoPE positions and the shape of `valid_keys` are
  the same as with a `KVCache`.
- Each forward attends to the held keys its tokens can see and to its own
  keys, then keeps the last `W` of them, so each append copies the held keys
  it returns and then the `W` it keeps, up to `2W` keys and as many values.
  Measured on CPU (fp32, 4 threads, a 4-layer model of dim 1024, `W` of 1024
  and 4096, batch 1 and 8), that made a decoding step up to 1.5x slower than
  with a `KVCache` until the sequence was about `2W` long, and 1.8x to 5.3x
  faster at `4W`. The forward that appends a prompt longer than the window
  still holds all of the prompt's keys while it runs, as with a `KVCache`;
  prefill it in chunks to bound that.
- A single token appended without `valid_keys` sees exactly the keys the
  cache returns, at most `W`, so no decoding step builds a mask, and under
  `sdpa_backend = "flash"` on CUDA decoding continues past the window, where
  a `KVCache` needs a dense mask. Several tokens appended at once still build
  a mask once they and the held keys they see outnumber the window, as a
  prompt longer than the window does, and so does every forward given
  `valid_keys`.
- The cache keeps only the keys `valid_keys` marks valid when they are
  appended. So `valid_keys` must keep the same earlier keys at every forward:
  one that keeps another set among the last `W` it keeps of the earlier keys
  would need a key the cache dropped, and `Transformer.forward` refuses it
  before any cache changes. A forward without `valid_keys` keeps every earlier
  key, so after a forward that skipped keys, pass `valid_keys` from then on.
  Pass it from the prefill on whenever a row has padding.
- A query with no valid key at or before it, as in a row whose keys so far
  are all skipped, has its row unmasked, as every mask builder does, so it
  attends to whatever keys its cache returns. Its output, which a decode loop
  discards, can differ from a `KVCache`'s; every query that sees a key gets
  the full cache's logits.
- `keep_rows` drops finished rows, as it does for a `KVCache`.
- With `capture_attention_weights`, a layer's `last_attention_weights` covers
  the keys the cache returns, held and appended, oldest first, rather than
  every position.
- A layer called on its own with a `SlidingWindowKVCache` and no mask refuses
  an append whose keys outnumber the window, since only the mask from
  `Transformer.forward` keeps it to the window.

## Stop criteria

Two:

- **`max_new_tokens`** — hard limit, always enforced.
- **`eos_token_id`** — optional. When provided, generation stops early
  only when **every** row in the batch has emitted EOS. A partial-batch
  early-stop would require padding, which `generate()` doesn't
  implement. If that matters, decode batches of size 1 or post-process
  the output yourself.

## Standalone CLI: `scripts/generate.py`

```bash
uv run python scripts/generate.py configs/train/7b.toml \
    --checkpoint.load_path=/path/to/checkpoint \
    --prompt "The capital of France is" \
    --max_tokens 64 \
    --temperature 0.7 \
    --top_p 0.9
```

Interactive REPL:

```bash
uv run python scripts/generate.py configs/train/7b.toml \
    --checkpoint.load_path=/path/to/checkpoint \
    --interactive
```

The CLI loads the model via DCP (not through the full distributed
stack — no FSDP2, no `init_distributed`), tokenizes the prompt with
the HF tokenizer specified in `data.tokenizer_path`, calls
`generate()`, decodes with `skip_special_tokens=True`, and prints the
generated suffix.

Args (beyond config / overrides):

| Flag | Default | Meaning |
|------|---------|---------|
| `--prompt` | (required unless `--interactive`) | Prompt string |
| `--max_tokens` | `128` | Max new tokens |
| `--temperature` | `1.0` | Sampling temperature; `0` = greedy |
| `--top_k` | `0` | Top-k cutoff; `0` = disabled |
| `--top_p` | `1.0` | Nucleus threshold; `1.0` = disabled |
| `--interactive` | `False` | REPL mode |
| `--window_cache` | `False` | Decode against a `SlidingWindowKVCache` of `model.sliding_window` slots per layer; refused without a window |
| `--device` | auto | `cuda` / `cpu` |
| `--dtype` | `bfloat16` | `float32` / `bfloat16` / `float16` |

## Limitations

- **Single-GPU only** — no FSDP / TP / PP model support in
  `generate()`. For distributed inference, export to HF and use
  vLLM or similar.
- **No KV-cache reuse across calls** — each `generate()` call
  allocates fresh caches. Good for research, wasteful for serving.
- **One window for every layer**: a `SlidingWindowKVCache` holds the
  window of `model.sliding_window`, which applies to every layer;
  alternating windowed and full layers is not supported.
- **No speculative decoding, no beam search, no repetition penalty** —
  this is a minimal sampler for evaluating training progress, not a
  generation stack. If you need any of those, fork `generate.py`.

## See also

- [Training loop § Periodic work](training-loop.md#periodic-work) —
  training-time eval doesn't use `generate()`, only loss. Use
  `generate()` for qualitative spot-checks between runs.
- [Checkpointing](../checkpointing/index.md) — how `scripts/generate.py`
  loads the DCP checkpoint it decodes from.
- [Model § Attention paths](../architecture/model.md) — the KV-cache
  path vs the training path through attention.
