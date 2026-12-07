# Mixing and annealing

Two orthogonal features that work together:

- **Mixing** — sample from several datasets in one epoch, each with
  its own weight. Built on `MixtureDataset` + `MixtureSampler`.
- **Annealing / phase scheduling** — at user-specified steps, switch
  the mixing weights and optionally scale the learning rate. Used
  for data curriculum (e.g. "70% web + 30% code until step 100k,
  then 20% web + 80% books").

Both are opt-in. Ignore this page unless you want multiple data
sources in the same run, or a phase that only scales the learning
rate, which works on any run (see
[Phases without a mixture](#phases-without-a-mixture)).

## Enabling mixing

Set one or more `[[data.datasets]]` tables in your TOML:

```toml
[data]
tokenizer_path  = "meta-llama/Llama-3-8B"
mix_temperature = 1.0          # 1.0 = use weights as-is, >1 = flatten

[[data.datasets]]
path   = "/data/web_tokens"    # MemoryMappedDataset
weight = 1.0
name   = "web"                 # shows up in per-dataset metrics

[[data.datasets]]
hf_name = "bigcode/the-stack-v2"
weight  = 0.3
name    = "code"

[[data.datasets]]
path   = "/data/books_tokens"
weight = 0.5
name   = "books"
```

Each source can be either a mmap directory (`path`) or a HuggingFace
dataset (`hf_name`). `DataConfig.__post_init__` rejects a
`DatasetSource` that has neither. A source goes by its `name`, else its
`path`, else its `hf_name`: its per-dataset metrics carry that name, and
phase weights name the source by it. No two sources may go by one name,
so `JobConfig.validate` refuses them, naming each shared name and its
sources (see
[Validation rules](../configuration/validation-rules.md#mixture-sources-that-share-a-name)).
Two sources of one `hf_name`, under different `hf_config` values, need a
`name` each.

Only a text run builds the mixture. A VLM run reads its data from
`data.hf_dataset_name` or `[video]`, so `JobConfig.validate` refuses
`[[data.datasets]]` there (see
[Validation rules](../configuration/validation-rules.md#a-mixture-on-a-vlm-run)).

A mixture loads each `hf_name` source whole into a map-style dataset, so
`JobConfig.validate` refuses `data.hf_streaming = true` with
`[[data.datasets]]`, and a mixture without a `path` source reads neither
`data.file_pattern` nor `data.token_dtype`, which it refuses away from their
defaults (see
[Validation rules](../configuration/validation-rules.md#token-shard-fields-without-token-shards)).

Every mmap source globs the same `data.file_pattern`, and each matched
file is read by its own suffix, so one pattern can cover a `.bin` source
and an `.npy` source. The `.bin` dtype is resolved per source: its own
`token_dtype`, else `data.token_dtype`. Whichever applies must agree with
the `metadata.yaml` in the source's directory, which decides when neither
is set (see [Memory-mapped dataset](memory-mapped.md)). Set it on the
source when sources differ, since `data.token_dtype` must agree with
every source's `metadata.yaml`:

```toml
[[data.datasets]]
path        = "/data/code_tokens"   # no metadata.yaml
token_dtype = "uint16"
weight      = 0.3
name        = "code"
```

When `data.datasets` is non-empty, it overrides `data.dataset_path`
and `data.hf_dataset_name` — the single-source paths are ignored.

## What happens at construction

In `training/data_pipeline.py`:

1. Each `DatasetSource` builds a sub-dataset — `MemoryMappedDataset`
   or `HuggingFaceDataset` — with the global `tokenizer_path` and
   `pack_sequences` setting, and its own `token_dtype` (or
   `data.token_dtype`).
2. `MixtureDataset(sub_datasets, names)` concatenates them:

   ```python
   # kempnerforge/data/dataset.py — MixtureDataset
   self._cumulative: list[int] = [0]
   for ds in datasets:
       self._cumulative.append(self._cumulative[-1] + len(ds))
   ```

   Global index `idx` maps to `(ds_idx, local_idx)` via
   `bisect.bisect_right(self._cumulative, idx) - 1`. Each sample gets
   a `dataset_idx` field added for per-source metric attribution.

3. `MixtureSampler(cumulative_sizes, weights, ...)` builds one global
   sample order per epoch, the same at any data-parallel size, and deals
   it to the ranks round-robin:
   - The epoch holds as many draws as the mixture holds samples.
   - A target draw count per dataset, proportional to the normalized
     weights, rounded to integers, then fixed to match that total.

## Weights, temperature, and oversampling

The sampler normalizes raw `weights` into probabilities in
`_mixture_probs` (`kempnerforge/data/sampler.py`). Temperature `> 1`
flattens the distribution:

```python
if temperature != 1.0:
    log_w = [math.log(max(w, 1e-12)) / temperature for w in weights]
    max_lw = max(log_w)
    scaled = [math.exp(lw - max_lw) for lw in log_w]
    total = sum(scaled)
    return [s / total for s in scaled]
total_w = sum(weights)
return [w / total_w for w in weights]
```

After normalization, each dataset contributes `round(p * total) `
samples per epoch. If a dataset has fewer samples than its target
(high weight on a tiny source), the sampler wraps around and
oversamples:

```python
if target <= len(pool):
    drawn = pool[:target]
else:
    reps = target // len(pool) + 1
    drawn = pool.repeat(reps)[:target]
```

This is standard practice for upsampling small curated sources
alongside a large crawl; just know that the same physical sample
will reappear within one epoch.

The temperature acts on a mixture's weights and nothing else, so
`JobConfig.validate` refuses a `mix_temperature` other than 1.0 on a run
without `[[data.datasets]]` (see
[Validation rules](../configuration/validation-rules.md#mixture-temperature-without-a-mixture)).

## Phase scheduling (annealing)

Two equivalent ways to express step-triggered weight changes:

### Multi-phase

```toml
[[data.phases]]
start_step       = 100_000
dataset_weights  = { web = 0.4, code = 0.3, books = 0.3 }
lr_scale         = 1.0

[[data.phases]]
start_step       = 180_000
dataset_weights  = { web = 0.1, code = 0.2, books = 0.7 }
lr_scale         = 0.3                 # anneal LR alongside the data shift
```

Constraints (enforced in `DataConfig.__post_init__`):

- `start_step` is strictly monotonically increasing across phases.
- `lr_scale` > 0.
- Any dataset named in a phase but *not* listed in the phase's
  `dataset_weights` falls back to its original weight from
  `[[data.datasets]]`.

`dataset_weights` and the annealing shortcut below need the
`[[data.datasets]]` mixture (see
[Phases without a mixture](#phases-without-a-mixture)), and each of
their keys must name one of its sources: `JobConfig.validate` refuses a
key that names none, listing the sources' names (see
[Validation rules](../configuration/validation-rules.md#mixture-weights-for-unknown-sources)).

### Annealing shortcut

For the common "run normally, then switch for the last N steps"
pattern:

```toml
[data]
anneal_start_step = 180_000
anneal_weights    = { books = 1.0 }    # everything else drops to its default
```

This is just syntactic sugar that the training loop compiles into a
single-phase list at startup. Using both `data.phases` and
`data.anneal_start_step` is rejected.

The phase needs both fields, so `JobConfig.validate` refuses
`anneal_weights` without `anneal_start_step > 0`, `anneal_start_step > 0`
without `anneal_weights`, and `anneal_weights` beside `data.phases`, which
run instead of the shortcut (see
[Validation rules](../configuration/validation-rules.md#one-annealing-shortcut-field-without-the-other)).

## How phases execute

Inside `training/loop.py`:

```python
# --- Phase activation in the training loop ---
while (current_phase_idx < len(active_phases)
       and step >= active_phases[current_phase_idx].start_step):
    phase = active_phases[current_phase_idx]
    phase_lr_scale = phase.lr_scale
    if sampler is not None:                   # a [[data.datasets]] mixture
        new_weights = [
            phase.dataset_weights.get(name, original_weights_dict[name])
            for name in dataset_names
        ]
        sampler.update_weights(new_weights, temperature=config.data.mix_temperature)
    current_phase_idx += 1
```

Two effects:

- **Sampler re-weighting**, with a mixture: `MixtureSampler.update_weights`
  recomputes probabilities and target counts, and the loop drops the batch
  iterator, so the next step draws with the new weights. Inside an epoch,
  that is the rest of the epoch, drawn from the samples the epoch has not
  drawn yet (see [Phase changes inside an epoch](#phase-changes-inside-an-epoch)).
- **LR scale**, on any run: `phase_lr_scale` is applied to every
  optimizer param group on each step: `pg["lr"] *= phase_lr_scale`. The
  base LR comes from the scheduler; the phase scale is an overlay.

### Phases without a mixture

A run on one source (`data.dataset_path` or `data.hf_dataset_name`) and
every VLM run build no mixture. Their phases scale the learning rate
from each `start_step`, at the same steps and across a resume as on a
mixture run, and leave the data iterator alone:

```toml
[[data.phases]]
start_step = 180_000
lr_scale   = 0.3                       # cool down for the last steps
```

With nothing to reweight, a phase's `dataset_weights` and the annealing
shortcut would be ignored, so `JobConfig.validate` refuses them on such
a run, before the process group starts, with an error that names each
field (see
[Validation rules](../configuration/validation-rules.md#mixture-weights-without-a-mixture)).
On a VLM run the same error also names any `[[data.datasets]]`.

### Resume into the right phase

At startup, `build_phase_state` replays the phase activations
against the step the run starts at, the resumed step or a fresh run's
step 0, so the LR scale, and the sampler of a mixture, are correct
before the training loop starts:

```python
# On load — re-derive phase state
for i, phase in enumerate(active_phases):
    if step >= phase.start_step:
        phase_lr_scale = phase.lr_scale
        if sampler is not None:
            sampler.update_weights([...], temperature=...)
        current_phase_idx = i + 1
```

`current_phase_idx` is also saved in the checkpoint's `extra` dict as
`phase_idx`, but nothing reads it on resume: the replay above re-derives
it from the step. See [Checkpointing § Train state](../checkpointing/train-state.md).

### Phase changes inside an epoch

A phase's `start_step` seldom falls on an epoch boundary. From that step
on, the rest of the epoch draws with the new weights: its remaining
positions are split across the datasets in proportion to the new weights,
and each dataset fills its part from the samples the epoch's global order
has not drawn, before it repeats any. A dataset that no weighting of the
epoch oversamples (asks for more samples than it holds)
takes at most the samples it has left, and the positions it cannot fill go
to the datasets with samples to spare, the most weighted first, so it
draws no sample twice in the epoch. A dataset that a weighting of the
epoch oversamples repeats samples once its undrawn ones run out, as that
weighting does on its own. The epoch keeps its length, and the next epoch
draws with the new weights from its start.

The sampler records the weights the epoch drew with, from its start and
from each global position where they changed, and its state dict carries
that record as `epoch_weights`. A resume at any step, before, at or after
a change, and on any data-parallel size, draws what the uninterrupted run
draws. Weights that differ at a
resume, say from an added or edited phase or `anneal_start_step`, or an
edited base weight or `mix_temperature`, take effect at the saved position
like any other change. A checkpoint saved without the record resumes the
epoch as if the current weights had held from its start, which can skip or
repeat samples for the rest of that epoch.

## Per-source metrics

Each `MixtureDataset` sample has a `dataset_idx` field. On each logged
step the training loop breaks the loss down per source so you can see
which dataset is contributing what; the overall loss stays `train/loss`:

```
loss/web          = 2.18
loss/code         = 3.02
loss/books        = 2.22
data/web/tokens   = 65536
data/code/tokens  = 40960
data/books/tokens = 24576
```

`loss/{name}` is the token-weighted cross-entropy of that source's
labeled tokens and `data/{name}/tokens` the positions drawn from it in
that step, both over every data-parallel rank (see
[Data mixing how-to § Per-dataset metrics](../how-to/data-mixing-annealing.md#per-dataset-metrics)).

Exposed names come from `DatasetSource.name` (auto-derived from
`path` / `hf_name` if left blank).

## Limitations

- A mixture checkpoint saved before mixtures used one global order cannot
  resume its data position: the loader raises `DataPositionError` on any
  data-parallel size. Finish such a run on the KempnerForge commit that
  saved it, or start a new run from its weights with an empty
  `checkpoint.dir`, `checkpoint.load_path` set to the checkpoint and
  `checkpoint.exclude_from_loading = ["optimizer", "train_state"]` (see
  [Stateful dataloader § Resuming on another data-parallel size](stateful-dataloader.md#resuming-on-another-data-parallel-size)).
- All sub-datasets share the same global `tokenizer_path` and
  `pack_sequences` setting. Multiple tokenizers in one run is not
  supported.
- A source with no samples (fewer tokens than one sequence) can only have
  weight 0. The run refuses a positive weight on it when it builds the
  mixture, naming it, unless a data phase at step 0 gives it weight 0
  (a `[[data.datasets]]` weight must be positive), and it refuses any
  later phase that gives it a positive weight, including a phase that
  leaves it out and so gives it back its base weight, before training
  starts (see [Sampler § `MixtureSampler`](sampler.md#mixturesampler)).
  A source with fewer samples than data-parallel ranks is drawn like any
  other.

## See also

- [Memory-mapped](memory-mapped.md) and [HuggingFace](huggingface.md) —
  the sub-dataset types you can mix.
- [Sampler](sampler.md): how `MixtureSampler` builds and deals its global order.
- [Checkpointing § Train state](../checkpointing/train-state.md) —
  `phase_idx` in the `extra` dict.
- [Training § Schedulers](../training/schedulers.md) — the base LR
  that `phase_lr_scale` multiplies.
