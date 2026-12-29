# Compare optimizers

KempnerForge ships four optimizers. Each is registered under a name
that goes in `optimizer.name`, and each reads a different subset of
`[optimizer]` fields. This page explains what those subsets are, what
the LR conventions imply, and how to run a fair head-to-head.

| `optimizer.name` | Class | Extra `[optimizer]` fields | Typical LR |
|------------------|-------|----------------------------|------------|
| `adamw` | `torch.optim.AdamW` (fused) | — | 1e-4 – 3e-4 |
| `lion` | [`Lion`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/optimizer.py) | — (uses `betas`) | ~3–10× smaller than AdamW |
| `muon` | [`Muon`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/optimizer.py) | `muon_momentum`, `muon_ns_steps`, `muon_adam_lr` | ~0.003 (see below) |
| `schedule_free_adamw` | [`ScheduleFreeAdamW`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/optimizer.py) | `schedule_free_warmup_steps` | ~0.025 (constant, see below) |

Each is a single-line swap:

```toml
[optimizer]
name = "muon"    # or "adamw", "lion", "schedule_free_adamw"
lr = 0.003
```

## What they share

All four go through
[`build_optimizer`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/optimizer.py),
which splits parameters into two groups before handing them to the
chosen builder.

Under the default `optimizer.weight_decay_scope`:

- **Decay group** — 2D+ parameters without `"bias"` in the name get
  `weight_decay = config.weight_decay`.
- **No-decay group** — 1D parameters (norm scales, biases) and any
  parameter whose name contains `"bias"` get `weight_decay = 0.0`.

With `weight_decay_scope = "all"` every parameter joins the decay group
and the no-decay group is empty.

So `weight_decay` and `lr` mean the same thing across optimizers;
`betas` is shared by AdamW, Lion (interpretation differs), Muon's
internal AdamW fallback, and Schedule-Free AdamW.

## AdamW

```toml
[optimizer]
name = "adamw"
lr = 3e-4
weight_decay = 0.1
betas = [0.9, 0.95]
eps = 1e-8
fused = true
```

Standard PyTorch fused AdamW. Two state tensors per parameter (first
and second moment). The default for KempnerForge —
[`configs/train/7b_16gpu_adamw.toml`](https://github.com/KempnerInstitute/KempnerForge/blob/main/configs/train/7b_16gpu_adamw.toml)
is the reference 7B recipe.

## Lion

```toml
[optimizer]
name = "lion"
lr = 3e-5      # ~10× smaller than the AdamW LR you'd use
weight_decay = 0.1
betas = [0.9, 0.99]
```

Sign-based momentum — the update direction is
`sign(beta1 * m + (1 - beta1) * grad)`. Only **one** state tensor per
parameter (vs two for AdamW), so optimizer memory is roughly halved.

The class docstring recommends an LR 3–10× smaller than AdamW's. If you
port a run from AdamW, scale `lr` down and leave `weight_decay`
alone — Lion's decoupled weight-decay term keeps the same meaning.

`eps` is unused by Lion; it's only in the shared config because other
optimizers read it.

## Muon

```toml
[optimizer]
name = "muon"
lr = 0.003            # for the matrices Muon orthogonalizes
weight_decay = 0.1
muon_momentum = 0.95
muon_ns_steps = 5
muon_adam_lr = 3e-4   # Optional: LR for the AdamW fallback group. Default = same as `lr`.
```

Muon orthogonalizes the 2D momentum update via a 5-step Newton-Schulz
iteration, then scales by `sqrt(max(1, m/n))`. This keeps the update
direction independent of parameter scale, so the effective LR is
much larger than an AdamW LR on the same model.
[`configs/train/7b_16gpu_muon.toml`](https://github.com/KempnerInstitute/KempnerForge/blob/main/configs/train/7b_16gpu_muon.toml)
uses `lr = 0.003` as a working reference.

**Split under the hood.** Muon's builder routes each parameter by the
module that owns it, with
[`_muon_matrices`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/optimizer.py):

- **Muon group**: the weight of every `nn.Linear`, whatever its shape,
  except in a module that sets `muon_exempt`: the output head, and the
  MoE router gates unless `muon_router = true`. That leaves the
  attention, MLP and unpacked expert projections. It also takes the
  packed expert weights, one expert at a time, unless
  `muon_packed_experts = false`.
- **AdamW fallback group**: the token embedding and output head, any
  other `nn.Embedding` or conv kernel, MoE router gates (unless
  `muon_router = true`), packed expert weights (with
  `muon_packed_experts = false`), and 1D params (biases, norm scales).

The builder logs the two counts. For `7b_16gpu_muon.toml`:

```
Muon: 6,979,321,856 params (NS-orthogonalized), 1,050,939,392 params (AdamW fallback)
```

Nearly all of the AdamW share is the embedding and the output head,
128256 × 4096 each: the head is untied by default (`tie_embeddings = false`),
so both are there.

**LR coupling.** Muon's scheduler sees only the Muon param groups.
In every Muon `step()`, before the internal AdamW steps, its LR is set
to its base LR times `muon_current_lr / muon_peak_lr` so both groups
follow the same warmup/decay curve. If you set `muon_adam_lr`, it's the
peak LR for the AdamW fallback group, times a module's multiplier under
`optimizer.lr_multipliers`, and `muon_peak_lr` is the peak the scheduler
runs Muon from, so a resume or warm start that continues a schedule
saved under another `optimizer.lr` keeps the fallback at `muon_adam_lr`
times the schedule's factor. Unset, the fallback runs at Muon's LR.

**FSDP2 interaction.** Under the default `muon_orthogonalize = "local"`,
Newton-Schulz runs on each rank's shard of a weight on its own, an
approximation whose measured gap the
[`Muon` docstring](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/optimizer.py)
states; `muon_orthogonalize = "exact"` orthogonalizes the full matrix
(see [Optimizers § muon](../training/optimizers.md#muon)).

## Schedule-Free AdamW

```toml
[optimizer]
name = "schedule_free_adamw"
lr = 0.025                      # constant — no scheduler decay
weight_decay = 0.1
betas = [0.9, 0.999]
schedule_free_warmup_steps = 200

[scheduler]
name = "none"                   # required — see below
```

Schedule-Free AdamW (Defazio & Mishchenko, 2024) maintains two iterates
per parameter — `z` (descent point) and `x` (Polyak average) — and
evaluates gradients at an interpolation `y`. The internal averaging
replaces an LR schedule, so **the training-loop scheduler must be
`none`** (the corresponding registered scheduler that leaves LR
constant):

```python
# kempnerforge/config/scheduler.py
none = "none"  # constant LR (for schedule-free optimizers)
```

Internal LR warmup is controlled by `schedule_free_warmup_steps`
(default 0 = no warmup). Use a few hundred to stabilize early training.

**Memory.** Three state tensors per parameter (`z`, `v` = second
moment, `x` = Polyak average) + the `weight_sum` and `step` scalars, a
larger footprint than AdamW's two.

**Eval point.** Best downstream numbers come from evaluating the
Polyak-averaged `x` rather than the training point `y` the gradients
are taken at, and that is what both eval paths see. The training loop
swaps `x` in around `run_eval` with `eval_params()` and back to `y`
with `train_params()`, bit for bit, and a checkpoint's model entry
holds `x`, so `scripts/eval.py` on a schedule-free checkpoint evaluates
`x` too. A checkpoint written before checkpoints held `x` has `y` in
its model entry.

## Running a fair comparison

No benchmark utility ships — you run the comparisons yourself. The
minimum protocol:

1. **Fix everything except the optimizer.** Copy
   [`configs/train/7b_16gpu_adamw.toml`](https://github.com/KempnerInstitute/KempnerForge/blob/main/configs/train/7b_16gpu_adamw.toml)
   twice and only change `[optimizer]` (and `[scheduler]` for
   schedule-free). Same seed, same data, same `max_steps`, same
   global batch: `batch_size × grad_accum_steps ×` the data-parallel
   size, or one `train.global_batch_size`, which derives
   `grad_accum_steps` for each run's GPU count.
2. **Use one LR per optimizer, not the same LR across optimizers.**
   The conventions are different: a 3e-4 LR for AdamW is roughly
   3e-5 for Lion and 3e-3 for Muon. Using AdamW's LR with Muon makes
   Muon look catastrophic; using Muon's LR with AdamW NaNs out.
3. **Turn on per-optimizer warmup.** AdamW / Lion / Muon use the
   training-loop scheduler's warmup; Schedule-Free has
   `schedule_free_warmup_steps` instead.
4. **Measure steady-state loss after warmup.** Plot loss vs steps from
   at least `max(warmup_steps × 3, 200)`. The first few hundred steps
   are dominated by warmup transients and aren't diagnostic.
5. **Log enough to diagnose.** `train/grad_norm` for instability,
   `gpu/peak_gb` for memory footprint (especially for Schedule-Free vs
   Lion), `tok/s` for throughput. See
   [Metrics § Metrics tracker](../metrics-and-profiling/metrics-tracker.md)
   for the fields.

A realistic short-horizon pilot is ~500–1,000 steps on the
[`configs/train/hf_wikitext.toml`](https://github.com/KempnerInstitute/KempnerForge/blob/main/configs/train/hf_wikitext.toml)
recipe — small model, no dataset setup. Rankings there don't
necessarily transfer to a 7B run, but large discrepancies in memory
or divergence behavior will.

## See also

- [Training § Optimizers](../training/optimizers.md) — class-level
  reference for each optimizer's update rule.
- [Configuration § `[optimizer]`](../configuration/config-sections.md) —
  every `OptimizerConfig` field and its validation rule.
- [Training § Schedulers](../training/schedulers.md) — the `"none"`
  scheduler and why Schedule-Free needs it.
- [Scaling guide](scaling-guide.md) — context for the reference
  configs this page points at.
- [`kempnerforge/training/optimizer.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/training/optimizer.py)
  — source for all four optimizers.
