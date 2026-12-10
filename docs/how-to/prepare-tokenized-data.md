# Prepare tokenized data

KempnerForge reads two kinds of data: pre-tokenized binary shards on
disk, or text streamed from HuggingFace. Pick the first for production
runs (faster, deterministic, works offline); pick the second for
small experiments and prototyping.

## Path A: pre-tokenized shards

### On-disk format

[`MemoryMappedDataset`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/data/dataset.py)
reads a directory of shard files, each a flat 1-D array of token IDs:

| File extension | Encoding | Dtype rule |
|----------------|----------|------------|
| `*.npy` | NumPy mmap | dtype stored in header |
| `*.bin` | Raw packed integers | `data.token_dtype` or `tokenized_info.dtype` in `metadata.yaml`, which must agree when both are set; read as uint32 with a warning when neither declares it |

One file is one flat array. The dataset concatenates shards logically
and splits the concatenated stream into non-overlapping
`seq_len`-token samples. `uint16` works for vocab ≤ 65,535 (GPT-2 at
50,257 and Llama-2 / Mistral at 32,000 fit; Llama-3 at 128,256 and
Gemma at 256,000 need `uint32`).

### Tokenize with your tool of choice

KempnerForge does **not ship a tokenizer** and does **not depend on
`tatm`**. Any tokenizer that outputs `.bin` or `.npy` shards works.
The workflow `scripts/prepare_data.py` documents is the one used
internally at the Kempner Institute:

```bash
# Step 1 — tokenize (tatm is one of many tools that writes this format)
tatm tokenize --tokenizer meta-llama/Llama-3.2-1B \
              --output-dir /path/to/tokenized/dataset \
              <dataset-spec>

# Step 2 — validate
uv run python scripts/prepare_data.py /path/to/tokenized/dataset
```

Rolling your own: write flat arrays of uint16 / uint32 into `.bin` or
`.npy` files and point training at the directory. `.npy` files carry
their dtype. `.bin` files do not, so declare it: set `data.token_dtype`,
or drop a `metadata.yaml` (below) next to the shards. Undeclared `.bin`
shards are read as uint32, which misreads a uint16 corpus.

### Validate with `prepare_data.py`

```bash
uv run python scripts/prepare_data.py /path/to/tokenized/dataset
```

[`scripts/prepare_data.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/scripts/prepare_data.py)
walks the directory, reports the shard count, size in GB, total token
count, dtype, and (if `metadata.yaml` is present) the tokenizer name
and vocab size. For `.bin` shards it resolves the dtype as training
does, from `tokenized_info.dtype` in `metadata.yaml` or from
`--token-dtype uint16|uint32`, and exits with an error when a shard is
not a whole number of tokens of it. If no dtype is declared it says so
rather than assuming uint32. If the dtype is uint16 / uint32 the script
prints the exact train-time flags:

```
Compatible with KempnerForge MemoryMappedDataset.

Train with:
  --data.dataset_path=/path/to/tokenized/dataset
  --data.file_pattern='*.bin'
  --data.token_dtype=uint32
  --model.vocab_size=128256
```

Wire those into your TOML:

```toml
[data]
dataset_path = "/path/to/tokenized/dataset"
file_pattern = "*.bin"
token_dtype = "uint32"   # must agree with metadata.yaml when it records one

[model]
vocab_size = 128256   # must match what you tokenized with
```

### `metadata.yaml` (tatm format)

Training and the validator both read `tokenized_info.dtype` from the
`metadata.yaml` next to `.bin` shards. Schema used by `tatm`:

```yaml
tokenized_info:
  dtype: uint32                              # or uint16
  tokenizer: meta-llama/Llama-3.2-1B
  vocab_size: 128256
```

If you generate `.bin` shards yourself, drop this file next to them or
set `data.token_dtype`. Without either, training reads the shards as
uint32 with a warning and refuses any shard that is not a whole number
of uint32 tokens, since it could be uint16 or a truncated uint32 shard.
A `metadata.yaml` that cannot be parsed, or that records a dtype other
than uint16 or uint32, stops the run instead of being skipped. The file
also lets the validator print the right `vocab_size` flag.

## Path B: HuggingFace streaming

For experiments on standard benchmark datasets, skip the
pre-tokenize step and stream directly:

```toml
[data]
hf_dataset_name       = "wikitext"
hf_dataset_config     = "wikitext-103-raw-v1"
hf_dataset_split      = "train"
hf_dataset_text_field = "text"
hf_streaming          = true
tokenizer_path        = "gpt2"
```

With `hf_streaming = true`,
[`StreamingHuggingFaceDataset`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/data/dataset.py)
downloads and tokenizes on the fly during iteration. The stream is
split across data-parallel ranks with `split_dataset_by_node`: a rank
reads only its own shards when the shard count divides by the
data-parallel size, and otherwise keeps every `world_size`-th document.

The tokenizer path is loaded through
`transformers.AutoTokenizer.from_pretrained`, so it can be a
HuggingFace hub ID (`"gpt2"`, `"meta-llama/Llama-3.2-1B"`) or a
local directory.

### Cache the tokenizer first

Hugging Face cannot access the hub from compute nodes with no or limited internet connectivity. 
Since compute nodes also have much slower bandwidth (~1 Gbps vs. ~100 Gbps on login nodes), 
cache the tokenizer once on the login node:

```bash
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('gpt2')"
```

The tokenizer lands in `~/.cache/huggingface/` and the compute-node
run picks it up transparently. See
[`configs/train/hf_wikitext.toml`](https://github.com/KempnerInstitute/KempnerForge/blob/main/configs/train/hf_wikitext.toml)
for the full HF-streaming reference config.

To keep the cache somewhere else, for example when the home directory
is small, export `HF_HOME` pointing at a directory the compute nodes
can also read, both where you cache the tokenizer and in the run's
environment. The Hugging Face libraries read it in every process, and
datasets and vision encoders are cached there too.

### Non-streaming (eager) HF loading

`hf_streaming = false` switches to `HuggingFaceDataset`, which
downloads the full dataset and tokenizes in one pass before training
starts. Faster per-step once loaded, but costs memory and startup
time for large datasets. Use only for small benchmarks where the
whole dataset fits.

## Which path to pick

| Constraint | Path |
|------------|------|
| Deterministic, reproducible runs | Pre-tokenized (Path A) |
| Multi-TB datasets | Pre-tokenized (Path A) |
| Air-gapped compute nodes | Pre-tokenized (Path A) |
| Quick experiment on a benchmark dataset | HF streaming (Path B) |
| Dataset bigger than disk | HF streaming (Path B) |
| Same data across reruns, offline | Either — but pre-tokenize once |

Pre-tokenizing is strictly a one-time cost for strictly better
runtime behavior (zero-copy mmap, exact resumption, deterministic
sample order). HF streaming is optimized for exploration.

## Mixed datasets

Both paths support weighted mixing via `data.datasets`:

```toml
[[data.datasets]]
name   = "code"
path   = "/data/tokenized/code"
weight = 0.3

[[data.datasets]]
name      = "web"
hf_name   = "HuggingFaceFW/fineweb"
hf_config = "sample-10BT"
weight    = 0.7
```

See [Data § Mixing and annealing](../data/mixing-and-annealing.md)
for the mechanics and phase-transition recipes.

## Sequence packing

`pack_sequences = true` packs multiple shorter documents into one
`seq_len` window, with a `doc_ids` tensor that prevents cross-document
attention. Useful when document lengths are much smaller than
`seq_len`; otherwise the default (one document per sample, truncated
or padded) is fine.

**Pair it with `model.attention_backend = "flex"` at long sequence
lengths.** The default `"sdpa"` backend passes a dense `(B, 1, S, S)` mask
to every layer, which is not a FlashAttention-2 shape, so packing costs
throughput instead of saving it — at `seq_len = 8192` the dense path runs
at 128k tok/s against 237k unpacked, while flex reaches 301k. On one GPU
the two are near parity below about 1k; on 4 GPUs under FSDP, flex is
5-12% slower from 512 to 2048. Flex is rejected outright under 128.
See [Model § Attention backend](../architecture/model.md) for the full
table.

One caveat worth knowing before turning packing on: **eval has no
document mask.** Eval windows hold several concatenated documents too,
but `run_eval` never passes `doc_ids` to the model, so evaluation runs
plain causal attention across document boundaries even when training is
packed, whichever eval dataset is configured. Eval loss is
therefore computed under slightly different masking than training loss.
Pre-existing, and worth remembering when comparing the two curves.

## Resumption

Both paths work with
[checkpoint auto-resume](../checkpointing/auto-resume.md), but via
different mechanisms:

- **Pre-tokenized (Path A)**: wrapped in `StatefulDataLoader`, which
  saves the position in the epoch's sample order and restores it with
  `DistributedSampler.set_position()`. A job that preempts at step 3,500
  of its first epoch picks up at sample
  `3500 × grad_accum_steps × batch_size × data-parallel size` without
  replay. A resume on a different number of GPUs does too, with
  `checkpoint.ignore_rank_state_mismatch = true` (see
  [Resharding](../checkpointing/resharding.md#scaling-a-run-to-a-different-world-size)).
- **HF streaming (Path B)**: wrapped in `StreamingDataLoader`, which
  saves how many batches each rank took and on resume replays each
  rank's stream to that point, exact in every pass (see
  [Stateful dataloader § Streaming loader](../data/stateful-dataloader.md#streaming-loader)).
  The replay reads the consumed part of the stream again, and the
  data-parallel size, batch size and `num_workers` must stay the same.

## See also

- [Data § MemoryMappedDataset](../data/memory-mapped.md) — the full
  `MemoryMappedDataset` API and the packing implementation.
- [Data § StatefulDataLoader](../data/stateful-dataloader.md) —
  `StatefulDataLoader` and resumption.
- [Configuration § `[data]`](../configuration/config-sections.md) —
  every `DataConfig` field with its default.
- [End-to-end training run](end-to-end-training-run.md) — uses
  Path B (HF wikitext) as the runnable example.
- [`configs/train/hf_wikitext.toml`](https://github.com/KempnerInstitute/KempnerForge/blob/main/configs/train/hf_wikitext.toml)
  — reference HF-streaming config.
