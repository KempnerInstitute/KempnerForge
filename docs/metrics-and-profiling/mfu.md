# MFU

Model FLOPs Utilization — achieved compute throughput divided by the
hardware peak. All the math lives in
[`kempnerforge/metrics/mfu.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/metrics/mfu.py).

```
MFU = (flops_per_token * tokens_per_sec) / (num_gpus * gpu_peak_tflops * 1e12)
```

## Formula

KempnerForge uses the PaLM paper approximation:

```
flops_per_token = 6 * active_params  +  12 * n_layers * dim * seq_len
```

`6*P` covers forward + backward matmuls (2 FLOPs per MAC, 3 passes — one
forward and two in backward for weight + activation gradients). `12*L*D*S`
covers the attention-score computation, which scales with sequence length.

With `model.sliding_window = W`, a query attends to at most `W` keys, so the
attention term counts `min(seq_len, W)` positions, for dense and MoE models
alike:

```
flops_per_token = 6 * active_params  +  12 * n_layers * dim * min(seq_len, W)
```

## Dense active params

```python
# kempnerforge/metrics/mfu.py — _dense_flops_per_token
attn_params = (
    dim * (n_heads * head_dim)         # Q
    + 2 * dim * (n_kv_heads * head_dim) # K + V
    + (n_heads * head_dim) * dim       # O
)
mlp_params = mlp_matrices * dim * computed_ffn_hidden_dim
per_layer = attn_params + mlp_params
output_params = vocab_size * dim
active_params = n_layers * per_layer + output_params
```

`mlp_matrices` is `ModelConfig.mlp_matrices`: 3 for `activation = "silu"`,
which builds SwiGLU (gate, up and down projections), and 2 for `"gelu"` and
`"relu"`, which build the standard MLP (up and down). An MLP a plugin
registers under another name is counted as gated, 3 matrices, whatever it
builds, so the estimate is exact for the built-in activations only.
`num_params_estimate` counts MLPs the same way.

Three things this does and doesn't count:

- **Counts output projection.** The LM head matmul is genuinely on the
  critical path.
- **Omits the input embedding table.** It's a gather, not a matmul —
  doesn't consume FLOPs.
- **Omits bias and norm params.** They're free compared to the matmuls.

## GQA is not discounted

```python
# 12 * n_layers * dim * seq_len — no n_kv_heads factor
```

The intuition would be "GQA reads fewer KV heads so attention is cheaper"
— but with FlashAttention (the default in this repo), GQA is expanded at
the kernel boundary: the same hardware multiplies `seq_len × seq_len ×
n_heads` scores. The wall-clock savings come from memory bandwidth, not
FLOPs. So `12*L*D*S` stays correct.

## MoE

```python
# kempnerforge/metrics/mfu.py — _moe_flops_per_token
mlp_params        = mlp_matrices * dim * computed_ffn_hidden_dim
expert_mlp_params = mlp_matrices * dim * computed_expert_ffn_hidden_dim
routed_dim        = moe.latent_dim or dim
routed_expert_params = mlp_matrices * routed_dim * computed_expert_ffn_hidden_dim
latent_projections   = 2 * dim * moe.latent_dim

n_moe_layers = sum(1 for i in range(n_layers) if (i + 1) % moe.frequency == 0)
n_dense_layers = n_layers - n_moe_layers

dense_active = n_dense_layers * (attn_params + mlp_params)
routed_mlp   = moe.top_k * routed_expert_params
shared_mlp   = moe.shared_experts * expert_mlp_params
moe_active   = n_moe_layers * (attn_params + routed_mlp + latent_projections + shared_mlp)

active_params = dense_active + moe_active + output_params
```

Key moves:

- **Active, not total, params.** Only `top_k` experts run per token, so
  the routed contribution is `top_k * routed_expert_params`, not
  `num_experts * routed_expert_params`.
- **Latent MoE layers.** With `moe.type = "latent"` the routed experts
  take and return `moe.latent_dim` wide rows, so they are counted at that
  width, and every token passes once through the layer's two
  `dim x latent_dim` projections (see [LatentMoE](../moe/latent-moe.md)).
  Every other type leaves `latent_dim` at 0, which counts the routed
  experts at `dim` and no projections.
- **Experts at their own width.** Routed and shared experts are built
  `computed_expert_ffn_hidden_dim` wide, which
  `moe.expert_ffn_multiplier` sets apart from the dense FFN, so they
  are counted with `expert_mlp_params`; dense layers keep `mlp_params`.
- **Shared experts are always on.** `shared_mlp` is added unconditionally,
  once per shared expert: the `moe.shared_experts` experts are one MLP
  that many times the expert width (see
  [Routers § Shared experts](../moe/routers.md#shared-experts)).
- **MoE frequency.** `(i + 1) % moe.frequency == 0` matches whichever
  layers the config promotes to MoE; the rest stay dense.
- **Router FLOPs ignored.** `dim × num_experts` is tiny compared to
  `expert_mlp_params`.

The attention term (`12 * n_layers * dim * seq_len`) uses the full
`n_layers` regardless of MoE vs dense — attention runs in every layer.
Under a sliding window it counts `min(seq_len, W)` positions, as for a
dense model.

## VLM runs: `train/mfu_vlm`

`train/mfu` counts the language model alone, also in a VLM run. A VLM step
body reports the images its vision encoder ran (every image, or every frame
of a video, padding frames and the blank image of a packed batch without
images included, since they run), and the loop adds their FLOPs to the
language model's as `train/mfu_vlm`:

```
vision_flops = images_in_step * flops_per_image
flops_per_image = f_enc * (2 * enc_params * enc_tokens + 4 * layers * enc_tokens**2 * hidden)
                + f_adapter * adapter.forward_flops(enc_tokens)
```

`f` is 3 for a module with a trainable parameter (forward and backward) and
1 for a frozen one, which runs forward only, as the step left them: a freeze
stage that fires after the step changes the next step's count. `enc_tokens`
is the encoder's `num_tokens`; the attention term needs the layers and width
of the encoder's `vision_tower` config, which the Hugging Face encoders
have, and is zero without them. `VisionAdapter.forward_flops` counts each
projection over the tokens it sees, `2 * params` per output token by
default (a pooling adapter projects after it pools), and the attentional
pool's key and value projections over every padded window input. The images are summed
over the data-parallel ranks, in the same reduction as the step's tokens
(`vision_flops_per_image` in `kempnerforge/metrics/mfu.py`).

## FP8 caveat

`gpu_peak_tflops` is auto-detected as **bf16** peak, not fp8. For H100:

- bf16 dense peak: 989 TFLOPS (reported in the table)
- fp8 dense peak: ~1979 TFLOPS (2× bf16)

If you train with [FP8](../distributed/fp8.md), the reported MFU is
understated by a factor of ~2. Override it explicitly if that matters:

```python
tracker = MetricsTracker(
    config, num_gpus=world_size,
    gpu_peak_tflops=1979.0,     # fp8 peak for H100
)
```

The opposite problem — reporting fp8 peak while the kernel actually runs
in bf16 — gives an overstated MFU. If you're mixing precision, match the
peak to the dominant matmul format.

## GPU telemetry fields

`scripts/slurm/_dcgm_monitor.sh` samples these DCGM fields per node, one
instance per node alongside training ([Running the monitor](#running-the-monitor)).
Note the mixed units: `GPUTL` is a percentage while the `PROF` fields are
fractions of 1.

| ID | Name | Column | Unit | Meaning |
|----|------|--------|------|---------|
| 203 | `DCGM_FI_DEV_GPU_UTIL` | `GPUTL` | % | GPU active, coarse |
| 1002 | `DCGM_FI_PROF_SM_ACTIVE` | `SMACT` | 0..1 | fraction of SMs active |
| 1003 | `DCGM_FI_PROF_SM_OCCUPANCY` | `SMOCC` | 0..1 | warp occupancy per SM |
| 1004 | `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` | `TENSO` | 0..1 | tensor pipe active, the MFU signal |
| 1005 | `DCGM_FI_PROF_DRAM_ACTIVE` | `DRAMA` | 0..1 | HBM bandwidth use |
| 252 | `DCGM_FI_DEV_FB_USED` | `FBUSD` | MiB | framebuffer used |
| 155 | `DCGM_FI_DEV_POWER_USAGE` | `POWER` | W | board power |
| 150 | `DCGM_FI_DEV_GPU_TEMP` | `TMPTR` | C | GPU temperature |

The ids are DCGM's own; `dcgmi dmon -l` lists them, as does
`/usr/include/dcgm_fields.h`.

### Running the monitor

Run the script as an extra job step, one task per node, beside the
training step. In a batch script, start it before the training `srun`:

```bash
srun --overlap --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
    bash scripts/slurm/_dcgm_monitor.sh &
DCGM_PID=$!
```

To watch a job that is already running, start the same step from a login
node with the job's id and node count:

```bash
JOBID=<jobid>
NODES=$(squeue -h -j "$JOBID" -o %D)
srun --jobid="$JOBID" --overlap --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 \
    bash scripts/slurm/_dcgm_monitor.sh &
DCGM_PID=$!
```

`--overlap` lets the step share the CPUs, memory and GPUs that training
holds; without it the step waits until training ends. Give `--nodes` and
`--ntasks` explicitly: inside a batch script, srun inherits `SLURM_NTASKS`,
the job's task count, and that count overrides `--ntasks-per-node`. srun
then warns that it is ignoring `--ntasks-per-node` and starts several
monitors per node or refuses the step.

Stop the monitor once training has finished:

```bash
kill "$DCGM_PID" 2>/dev/null || true; wait "$DCGM_PID" 2>/dev/null || true
```

srun answers the signal by ending the step, which kills `dcgmi` on every
node, and then exits with status 137. The step may also have ended on its
own, for example when `dcgmi` cannot reach the host engine or Slurm
refused the step, and then `kill` itself fails. The `|| true` guards keep
a script that runs under `set -e` going in both cases. Left running, the
step ends with the job, but a batch script that ends in a bare `wait`
waits for it until the time limit.

Each node writes `dcgm_job<JOBID>_<host>.log` to `$KEMPNERFORGE_LOG_DIR`,
by default `logs/distributed/` under `$SLURM_SUBMIT_DIR`, or under the
current directory when that is unset.

Slurm can still refuse the extra step inside a batch job. That happened
in the campaign behind
[`benchmarks/weak_scaling_160gpu/`](https://github.com/KempnerInstitute/KempnerForge/tree/main/benchmarks/weak_scaling_160gpu),
which samples only the batch node instead, from the batch script, with
KempnerPulse (its `pulse_capture.sh`).

## GPU detection

```python
# kempnerforge/metrics/mfu.py — get_gpu_peak_tflops
for gpu_name, tflops in _GPU_PEAK_TFLOPS.items():
    if gpu_name in torch.cuda.get_device_name(device):
        return tflops
# Fallback by compute capability
major, minor = torch.cuda.get_device_capability(device)
if major >= 9:  return 989.0    # Hopper (H100, H200)
elif major >= 8: return 312.0   # Ampere (A100)
else:           return 100.0
```

Known GPUs in the table:

| GPU | bf16 TFLOPS |
|-----|-------------|
| H100 / H100 SXM / H200 / H800 | 989 |
| H100 PCIe | 756 |
| A100 (any variant) | 312 |
| L40S | 362 |
| RTX 4090 | 330 |
| A10G | 125 |
| RTX 3090 | 142 |

Unknown GPUs get a compute-capability-based fallback with a warning log.
Add your GPU to `_GPU_PEAK_TFLOPS` for accurate MFU if the fallback is off.

## Checking whether MFU is reasonable

Rough bands on an H100 cluster (your mileage varies with batch size, seq
length, parallelism strategy):

- **< 25%** — something is wrong. Inspect the profiler for communication
  overhead or CPU stalls.
- **25–40%** — typical range for large models at modest batch sizes.
- **40–55%** — well-tuned. FlashAttention working, FSDP overlap, no
  pipeline bubbles.
- **> 55%** — check for double-counted FLOPs (e.g. top_k forgotten in the
  MoE denominator).

## See also

- [Metrics tracker](metrics-tracker.md) — where `compute_mfu` is called.
- [Configuration § `[model]`](../configuration/config-sections.md) —
  `n_layers`, `dim`, `n_heads`, `n_kv_heads`, `computed_ffn_hidden_dim`,
  `moe.frequency`, `moe.top_k`, `moe.shared_experts`,
  `moe.expert_ffn_multiplier` and `sliding_window` all feed the formula.
- [FP8](../distributed/fp8.md) — when to override `gpu_peak_tflops`.
