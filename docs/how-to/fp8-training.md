# Turn on FP8 training

FP8 trades some loss-curve noise for a throughput win on Hopper-class
GPUs. On this codebase, enabling it is a one-line config change — the
interesting questions are whether you *should*, how to verify it
actually ran, and how to read the failure modes. The subsystem
reference at
[Distributed § FP8](../distributed/fp8.md) covers the internals; this
page is the researcher-facing decision and workflow.

## Decide whether FP8 is worth it

| If… | FP8 is likely to help |
|-----|:---------------------:|
| You're on H100 / H200 | yes |
| You're on A100 / V100 or older | no (`torch._scaled_mm` raises; FP8 does not run) |
| Model is dense (no MoE) or MoE with heavy attention | yes |
| Model is tiny (dim < ~1024) | marginal |
| You need TP (`distributed.tp > 1`) | yes, with or without PP; see [Compatibility matrix](#compatibility-matrix) |
| You need the absolute-best eval loss at small step counts | maybe not — see [Accuracy tradeoff](#accuracy-tradeoff) |

Where the gain comes from on Hopper: without TP, the FSDP2 all-gather
moves half the bytes (under TP it stays in bf16, and the
SequenceParallel all-gathers move float8 instead), and the converted
matmuls run as FP8 GEMMs, whose peak is twice the bf16 peak. How much
of that reaches end-to-end throughput depends on the model and batch
shape, so compare `tok/s` against a bf16 run of the same config; the
logged MFU uses the bf16 peak for both
([MFU § FP8 caveat](../metrics-and-profiling/mfu.md#fp8-caveat)). No FP8
throughput measurement has been published for this repo yet;
[Reference § Benchmarks](../reference/benchmarks.md) covers bf16 runs
only.

## Turn it on

One field in `[train]`:

```toml
[train]
compute_precision = "fp8"
```

That's the whole surface. `build_model` picks it up via
[`TrainConfig.is_fp8`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/training.py),
`build_parallel_model` calls `apply_float8(model)` first, before TP,
EP, AC and FSDP2 (passing the TP degree when TP is on), and the master
weights stay bf16, or fp32 with `fp32_master_weights = true` (FP8 is a
compute dtype only). No per-layer knobs.

### Reference config

[`configs/train/7b_16gpu_fp8.toml`](https://github.com/KempnerInstitute/KempnerForge/blob/main/configs/train/7b_16gpu_fp8.toml)
is the 7B Llama-3 FP8 recipe for 16 GPUs (4 nodes of 4):

```toml
[train]
compute_precision = "fp8"
batch_size = 8                      # larger M-dim → better TC saturation
grad_accum_steps = 2                # keep effective batch matched
activation_checkpointing = "full"   # full AC; selective OOMs at bs=8
compile_model = true                # torch.compile pairs well with FP8

[distributed]
dp_shard = -1                       # FSDP over all 16 ranks
# tp is absent → defaults to 1
```

The config header has the tuning rationale: doubling `batch_size` to
saturate the M-dimension of the Float8 GEMM is what actually extracts
the FP8 speedup, and full AC is needed at that batch size or MLP
activations OOM.

## Compatibility matrix

| Pairing | Works? | Notes |
|---------|:------:|-------|
| FP8 + FSDP2 | yes | Primary path. `enable_fsdp_float8_all_gather=True` is on by default without TP. |
| FP8 + TP | yes | Float8 runs before the TP plan, which gives converted projections torchao's float8 styles; the FSDP2 float8 all-gather stays off. See [FP8 § Under tensor parallelism](../distributed/fp8.md#under-tensor-parallelism). |
| FP8 + EP | yes | Experts and the router are excluded from FP8 conversion; attention and dense blocks still use FP8. |
| FP8 + `torch.compile` | yes | Recommended combination. |
| FP8 + PP | yes | PP stages compose with FP8 the same way as bf16. Each stage must convert some `Linear`, which config validation checks; see [Validation rules § FP8 pipeline stages](../configuration/validation-rules.md#fp8-pipeline-stages). |
| FP8 + TP + PP | yes | Each stage converts to float8 before its TP plan, as a whole model does. A stage runs TP without SequenceParallel, so its output head stays whole and converts if its dimensions are multiples of 16. See [FP8 § Under tensor parallelism](../distributed/fp8.md#under-tensor-parallelism). |

The presets with `tp = 4` and `pp > 1` (`13b_32gpu_tp4_pp2`,
`29b_32gpu_tp4_pp2` and `70b_32gpu_tp4_pp4`) take
`--train.compute_precision=fp8`, and every `Linear` of each of their stages
converts.

## Verify it's actually running

FP8 failures are silent by default — a misconfigured run still trains
in bf16 and produces sensible loss curves. Check the rank-0 log at
startup:

```
Applied Float8 training: recipe=TENSORWISE, fsdp_float8_all_gather=True, converted 225 of 225 Linear layers
Optimizer groups: ...
Model: ...
```

The `Applied Float8 training` line (from
[`apply_float8`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py))
is the confirmation, and its count says how many `Linear` layers run in
FP8 (225 of 225 for `7b_16gpu_fp8.toml`). If it's missing,
`compute_precision` didn't resolve to `"fp8"`. A layer with a dimension
that is not a multiple of 16 stays in bf16, and a warning right after
names it (under pipeline parallelism, the line and the warning cover
rank 0's stage only). For `configs/train/hf_wikitext.toml`, whose GPT-2
vocabulary has 50257 tokens:

```
Applied Float8 training: recipe=TENSORWISE, fsdp_float8_all_gather=True, converted 56 of 57 Linear layers
Float8 kept 1 Linear layer(s) in high precision because torch._scaled_mm needs both dimensions divisible by 16 on each rank: output_head.proj (50257x512) x1
```

With tensor parallelism the line names the degree, and the FSDP2 float8
all-gather is off. For `configs/train/7b_12gpu_tp4.toml` with
`--train.compute_precision=fp8`:

```
Applied Float8 training: recipe=TENSORWISE, fsdp_float8_all_gather=False, tp=4, converted 225 of 225 Linear layers
```

With pipeline parallelism as well, rank 0 reports its own stage. For
`configs/train/13b_32gpu_tp4_pp2.toml` with `--train.compute_precision=fp8`,
that stage holds 20 of the 40 blocks:

```
Applied Float8 training: recipe=TENSORWISE, fsdp_float8_all_gather=False, tp=4, converted 140 of 140 Linear layers
```

For a deeper check, profile one step:

```toml
[profiling]
enable     = true
start_step = 10
end_step   = 12
trace_dir  = "profiler_traces/fp8_check"
```

The summary table should list kernels whose names contain `scaled_mm`
(the FP8 GEMM) rather than only `gemm` / `cutlass_bf16`. See
[Debug § Shape 4](debug-training-regressions.md#shape-4-throughput-silently-halves)
for how to read the summary.

## What gets converted, what doesn't

Pulled from the filter in
[`apply_float8`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/parallel.py):

- **Converted**: attention (`q/k/v/o_proj`), dense MLP
  (`gate/up/down_proj`), final `output_head.proj`.
- **Excluded**: routed MoE experts (`experts.*`) because they use
  `torch._grouped_mm` and bypass `Float8Linear.forward`; the shared
  expert (`shared_expert.*`), a plain `Linear` call, by convention to
  match them; the MoE router because its output dim is small and not
  compute-bound; a latent MoE layer's `latent_down` and `latent_up`,
  which carry the routed experts' inputs and outputs; embeddings and
  norms because they aren't `nn.Linear`.
- **Kept in bf16**: a layer from the converted list whose
  `in_features` or `out_features` is not a multiple of 16, which
  `torch._scaled_mm` rejects, or, under tensor parallelism, whose shard
  on each rank is not. The startup warning names each one with its
  shape, and its shard's under TP.

For an MoE model this means attention, dense-block MLPs and the output
head are FP8, but the routed and shared experts run in bf16, so FP8
speeds up only the FLOPs outside the experts (see
[MoE FP8](../moe/moe-fp8.md)).

## Accuracy tradeoff

Tensorwise FP8 has a measurable early-step loss-curve divergence from
bf16 — usually within noise by step ~1000 but visible before. Three
operating patterns:

1. **All-FP8**. Cheapest. Accept the early-step noise. Fine for most
   long runs.
2. **bf16 warmup → FP8 body**. Start with `compute_precision = "bf16"`
   for the LR warmup phase, resume with `compute_precision = "fp8"` for
   the bulk of training. Not automated — you checkpoint and relaunch
   with the new flag.
3. **FP8 body → bf16 cooldown**. Only worth it when you need the last
   fraction of loss improvement for a final eval.

The codebase doesn't automate any of these — they're all
checkpoint-and-relaunch patterns.

## Troubleshooting

**"Applied Float8 training" missing from log, training still runs.**
`compute_precision` is wrong. Check
`config.train.compute_precision == "fp8"` (not `"FP8"` or `"float8"`).
The `Literal[...]` type in the dataclass lets only four values through.

**`Float8 kept N Linear layer(s) in high precision` warning.** The
named layers have a dimension that is not a multiple of 16, so they
train in bf16 while the rest of the model runs in FP8. To run them in
FP8 as well, make the dimension a multiple of 16: pad `vocab_size`
(50272 instead of GPT-2's 50257), raise `n_kv_heads` so that
`n_kv_heads * head_dim` is a multiple of 16, or pick an
`ffn_hidden_dim` that is. Under tensor parallelism the warning shows
each kept layer's shard on a rank, such as `(16x64, 8x64 per TP rank)`:
a dimension that TP splits must be a multiple of `16 * tp`, so a
smaller `tp` or a wider dimension converts it.

**`ValueError: train.compute_precision='fp8' needs model.dim divisible by 16`.**
Every projection and the output head has `model.dim` on one side, so
with this `dim` no layer could run in FP8. Use a `dim` that is a
multiple of 16, or train in bf16.

**`ValueError: train.compute_precision='fp8' needs train.batch_size * train.seq_len divisible by 16`.**
The FP8 weight gradient multiplies over the micro-batch's tokens, so
the first backward would fail. Pick a `batch_size` or `seq_len` that
makes the product a multiple of 16; a `seq_len` that is one works with
any `batch_size`. VLM runs skip this check because their token counts
depend on the data; there the symptom is an error in the first backward
such as `Expected trailing dimension of mat1 to be divisible by 16 but
got mat1 shape: (<out_features>x<tokens>)`. A packed VLM run
(`data.pack_sequences = true`) is refused with FP8 when `JobConfig` is
built.

**`ValueError: Float8 converted 0 of N Linear layers`.** Every `Linear`
is either excluded by name or has a dimension that is not a multiple of
16, so the run would train entirely in bf16. The message names the
layers the shape check kept; make those dimensions multiples of 16, or
train in bf16.

**`ValueError: train.compute_precision='fp8' with pipeline parallelism (...) needs every stage to run some Linear in FP8`.**
Under pipeline parallelism each stage must convert some `Linear`, and
only the last stage holds the output head, which at `pp = 1` can be the
one `Linear` that converts. Config validation builds each stage on the
meta device and names the first one whose projections would all stay
in bf16, with each one's shape on a rank. Make those dimensions
multiples of 16 (times `distributed.tp` for a dimension tensor
parallelism splits), or train in bf16.

**`RuntimeError: torch._scaled_mm is only supported on CUDA devices with compute capability >= 9.0 or 8.9` in the first step.**
The GPU is older than FP8 support (an A100 or older). FP8 does not fall
back to bf16 matmuls there; train with `compute_precision = "bf16"` on
this cluster.

**`ValueError: enable_fsdp_float8_all_gather=True is not supported with tensor parallelism`.**
`apply_float8` was called directly with the FSDP2 float8 all-gather on
and `tp > 1`. Leave `enable_fsdp_float8_all_gather` at its default,
`None`, which turns it off under TP, or pass `False`.

**Loss diverges in the first ~50 steps.** Expected early-step noise
is subtle; an actual divergence usually means the LR is set for
bf16-master-weight assumptions but FP8 is amplifying gradient noise.
Start with a smaller `lr` or a longer `scheduler.warmup_steps` and
check `train/grad_norm` — see
[Debug § Shape 1](debug-training-regressions.md#shape-1-loss-goes-nan).

**OOM on the first FP8 step but not on bf16.** FP8 all-gather saves
bandwidth but not memory; matmul temporaries for `_scaled_mm` are
slightly larger than bf16 matmul. Drop `batch_size` or switch to
`activation_checkpointing = "full"`.

## See also

- [Distributed § FP8](../distributed/fp8.md) — full reference on what
  `apply_float8` does, the E4M3/E5M2 math, and master weight handling.
- [Distributed § FSDP2 § Mixed precision policy](../distributed/fsdp2.md#mixed-precision-policy)
  — how FSDP2 sees FP8 (as bf16 with attached scale tensors).
- [Architecture § Parallelism order](../architecture/parallelism-order.md):
  why FP8 runs first, before TP.
- [Configuration § Validation rules](../configuration/validation-rules.md#fp8-geometry):
  the FP8 geometry checks.
- [Debug training regressions](debug-training-regressions.md) — the
  profiler workflow to verify FP8 kernels are firing.
- [`configs/train/7b_16gpu_fp8.toml`](https://github.com/KempnerInstitute/KempnerForge/blob/main/configs/train/7b_16gpu_fp8.toml)
  — the reference recipe this page points at.
