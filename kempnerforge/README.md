<p align="center">
  <img src="../docs/assets/logo.png" alt="KempnerForge" width="240"/>
</p>

<p align="center">
  <a href="https://github.com/KempnerInstitute/KempnerForge/actions/workflows/ci.yml"><img src="https://github.com/KempnerInstitute/KempnerForge/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/KempnerInstitute/KempnerForge/actions/workflows/docs.yml"><img src="https://github.com/KempnerInstitute/KempnerForge/actions/workflows/docs.yml/badge.svg" alt="Docs"/></a>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"/></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/pytorch-2.12+-ee4c2c.svg" alt="PyTorch 2.12+"/></a>
  <a href="../docs/claude-ready.md"><img src="https://img.shields.io/badge/agent--ready-v0.1-4c8eda.svg" alt="Agent-ready v0.1"/></a>
</p>

PyTorch-native framework for fault-tolerant distributed training of foundation models on AI clusters.

## AI / NeuroAI use cases

- **Scaling law experiments**: train the same architecture at different sizes by changing `dim`, `n_layers` and the head counts in a TOML config; the training presets in `configs/train/` range from a 20M-parameter debug model to 70B. FSDP, tensor, expert, and pipeline parallelism are set in the same config.
- **Mechanistic interpretability**: activation extraction hooks at any layer with CPU offload (under tensor parallelism, each capture is gathered to the full tensor, projections included; `q_norm` and `k_norm`, which see only a rank's heads, are refused); attention weight capture records each head's softmax(QK^T/√d) matrix.
- **Sparse architecture research**: switch between dense and MoE by setting `moe.num_experts` in `[model.moe]` (0 for dense, >0 for MoE). Softmax top-k or DeepSeek-V3 sigmoid routing, shared experts, configurable MoE frequency.
- **Optimizer and scheduler comparison**: 4 optimizers (AdamW, Muon, Lion, Schedule-Free AdamW) × 6 LR schedulers, composable via config. Data annealing phases for curriculum learning.
- **Long-running jobs on shared clusters**: SLURM preemption handling, a supervisor that resubmits a preempted job (on fewer nodes while the queue is full), async DCP checkpointing, auto-resume, NaN detection, opt-in NCCL liveness checks.
- **Representation analysis for NeuroAI**: batch activation extraction via `ActivationStore` and `extract_representations()`, saved to `.npz` for downstream comparison against neural recordings.

## Features

**Architecture**
- Decoder-only Transformer: RoPE, GQA, SwiGLU, RMSNorm, optional sliding-window attention, `torch.compile`
- Mixture-of-Experts: softmax top-k and DeepSeek-V3 sigmoid routers, shared experts, configurable frequency

**Parallelism**
- FSDP2, Tensor, Expert, and Pipeline Parallelism
- FP8 mixed precision (E4M3/E5M2 via torchao, FSDP2 float8 all-gather)

**Training**
- Optimizers: AdamW, Muon, Lion, Schedule-Free AdamW
- LR schedulers: cosine, linear, WSD, constant, REX, none
- Losses: cross-entropy, chunked CE, z-loss regularizer
- DCP async checkpointing with auto-resume
- Stateful data pipeline, multi-dataset mixing, data annealing, HuggingFace integration (eager + streaming)
- SLURM preemption, multi-node launch, `TrainingHook` extensibility
- NaN detection, opt-in NCCL liveness checks, an on-demand GPU health check, MFU tracking, WandB / TensorBoard backends

**Interpretability**
- Activation hooks with CPU offload for probing, CKA, SVCCA
- Attention weight capture via explicit QK^T path
- Batch extraction over entire datasets

## Architecture

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 10, 'rankSpacing': 20, 'padding': 2, 'subGraphTitleMargin': {'top': 0, 'bottom': 2}}}}%%
flowchart TB
    %% Layer 1: configuration inputs
    TOML[TOML preset] --> JC[JobConfig<br/>typed dataclasses]
    CLI[CLI overrides] --> JC

    %% Layer 2: training loop
    JC --> TL[training/loop.py<br/>training loop]

    %% Layer 3: subsystems (each a compact vertical stack)
    TL --> Model
    TL --> Parallelism
    TL --> Data
    TL --> Resilience
    TL --> Outputs

    subgraph Model
        direction TB
        M1[Token Embedding]
        M2[Transformer Blocks<br/>RoPE · GQA · SwiGLU/MoE]
        M3[Output Head]
        M1 --> M2 --> M3
    end

    subgraph Parallelism ["Parallelism (strict order)"]
        direction TB
        P1[1 · FP8] --> P2[2 · TP] --> P3[3 · EP] --> P4[4 · AC] --> P5[5 · FSDP2]
    end

    subgraph Data ["Data"]
        direction TB
        D1[MemoryMapped<br/>or HuggingFace] --> D2[MixtureSampler] --> D3[StatefulDataLoader]
    end

    subgraph Resilience
        direction TB
        R1[SIGTERM handler]
        R2[NaN detector]
        R3[NCCL health]
    end

    subgraph Outputs
        direction TB
        O1[DCP checkpoints]
        O2[MetricsTracker<br/>WandB · TB]
        O3[torch.profiler]
    end
```

Parallelism application order is enforced. Wrong order causes silent correctness bugs. See [`docs/architecture/parallelism-order.md`](../docs/architecture/parallelism-order.md) for the rationale.

## Measured performance

Llama-3 architecture on NVIDIA H200 (141 GB), bf16 + full activation checkpointing, fused AdamW, cosine LR. Peak MFU per GPU count:

| GPUs | Nodes | Model | Best Config | MFU | tok/s |
|-----:|------:|-------|-------------|----:|------:|
| 1 | 1 | 7B | single GPU | **57.8%** | 10,471 |
| 4 | 1 | 7B | FSDP=4 | **53.8%** | 38,983 |
| 8 | 2 | 13B | FSDP=8 | **44.4%** | 35,405 |
| 16 | 4 | 13B | TP=4 + FSDP=4 | 33.7% | 53,814 |
| 32 | 8 | 13B | TP=4 + FSDP=8 | 32.7% | 104,309 |
| 32 | 8 | 70B | TP=4 + FSDP=8 | 25.4% | 17,657 |

Full 14-configuration sweep: [`benchmarks/mfu_scaling/`](../benchmarks/mfu_scaling/). MoE expert parallelism results: [`benchmarks/moe_expert_parallel/`](../benchmarks/moe_expert_parallel/).

## Quick start

Prerequisites: Python ≥ 3.12 (auto-fetched by uv via `.python-version` if not present), PyTorch ≥ 2.12 (CUDA), [uv](https://docs.astral.sh/uv/).

```bash
# Install
uv sync

# Single-GPU debug run
uv run python scripts/train.py configs/train/debug.toml

# Multi-GPU (4 GPUs, FSDP)
uv run torchrun --nproc_per_node=4 scripts/train.py configs/train/debug.toml \
    --checkpoint.dir=checkpoints/debug_4gpu

# SLURM (single node, 4 GPUs): use your cluster's partition and account
mkdir -p logs
sbatch --partition=<partition> --account=<account> scripts/slurm/singlenode.sh \
    configs/train/debug.toml --checkpoint.dir=checkpoints/debug_slurm
```

`debug.toml` trains a 20M-parameter model on synthetic tokens, so these commands need no dataset. The debug run takes one CUDA GPU, or runs on CPU, slowly, on a machine without one; the other two need four GPUs, since several processes need a GPU each. A run resumes from the latest checkpoint in its `checkpoint.dir`, so each command writes to its own. Most other configs in `configs/train/` set `dataset_path = "/path/to/tokenized/dataset"`, a placeholder: pass `--data.dataset_path=<your shards>` or edit the config before running them (see [available configs](../docs/reference/available-configs.md)). The sbatch scripts in `scripts/slurm/` carry placeholder `--partition` and `--account` values in their `#SBATCH` headers; the `sbatch` flags above override them, or you can edit the headers. The scripts write their output to `logs/`; Slurm 23.02 and later create it, and older versions fail the job silently without it.

Further reading:
- [`docs/getting-started/quickstart.md`](../docs/getting-started/quickstart.md): 5-minute walkthrough (install → debug → multi-GPU → custom data → optimizer swap → MoE → hooks)
- [`docs/how-to/end-to-end-training-run.md`](../docs/how-to/end-to-end-training-run.md): tokenize → config → 1 GPU → 4 GPUs → resume → generate

## Agent-ready

This repo ships a plugin with a small set of scoped skills that let an AI coding assistant drive first-run setup, smoke tests, SLURM launches, and common extension tasks (adding optimizers, MoE routers, new configs). Every skill gates on a shared preflight (`scripts/check_env.py`) so agents bail out with actionable errors instead of producing silent garbage.

First-run flow, from a fresh clone (use the absolute path to your checkout, or a relative path that starts with `./`, such as `./` from the checkout root; a bare `.` does not work):

```
/plugin marketplace add /abs/path/to/KempnerForge
/plugin marketplace list
/plugin install kempnerforge@kempnerforge
/reload-plugins
/kempnerforge:cluster-config
```

The `marketplace list` step is a sanity check: `kempnerforge` should appear under "Configured marketplaces". If it doesn't, the add did not work; re-check the path.

v0.1 ships these skills: `install-and-verify`, `cluster-config`, `smoke-test`, `slurm-launch`, `explain-architecture`, `add-optimizer`, `component-gaps`. Full catalog, install details, and how skills stay in sync with the code: [`docs/claude-ready.md`](../docs/claude-ready.md).

## Documentation

The [documentation site](../docs/index.md) is the canonical reference. Key entry points:

- [Getting started](../docs/getting-started/index.md): install, quickstart, first run
- [Architecture](../docs/architecture/index.md): model forward pass, parallelism order, data flow
- [How-to guides](../docs/how-to/index.md): end-to-end workflows, scaling, debugging, FP8, MoE experiments, interpretability
- [Configuration](../docs/configuration/index.md): config sections, CLI overrides, validation rules, registry
- **Subsystems**: [training](../docs/training/index.md) · [distributed](../docs/distributed/index.md) · [MoE](../docs/moe/index.md) · [data](../docs/data/index.md) · [checkpointing](../docs/checkpointing/index.md) · [metrics & profiling](../docs/metrics-and-profiling/index.md) · [resilience](../docs/resilience/index.md)
- [Reference](../docs/reference/index.md): available configs, parallelism recipes, benchmarks, environment variables

## MoE engineering roadmap

Core MoE, Expert Parallelism, DeepSeekMoE, grouped GEMM, and FSDP2 compatibility are complete and validated at multi-node scale. FP8 training is complete for FSDP runs and tested on one node; it also runs with tensor parallelism, and in dense models with tensor and pipeline parallelism together, which so far is checked on CPU only. Remaining work toward DeepSeek-V3 production quality:

| Feature | Status | Impact |
|---------|:------:|--------|
| Router improvements (sequence aux loss, gradient scaling, adaptive bias) | **Done** | Training quality |
| FP8 mixed precision (FSDP and TP) | **Done** | FP8 GEMM peak is 2x bf16 on H100/H200; end-to-end speedup not yet measured |
| Pipeline parallelism for MoE (PP+EP+TP composition) | Blocked | Required for 100B+ |
| Communication-computation overlap (async EP dispatch) | Planned | 15-30% throughput |
| Node-limited expert routing (bounded cross-node traffic) | Planned | Scale to 64+ GPUs |
| Multi-token prediction (MTP) | Planned | 10-15% sample efficiency |
| Large-scale EP (hierarchical all-to-all, 256+ experts) | Planned | 1000+ GPU scale |

> Pipeline parallelism runs dense models with the 1F1B or GPipe schedule; 4-GPU end-to-end tests train and resume PP=4, PP=2 with FSDP=2, and PP=2 with TP=2; tied embeddings, VLMs and MoE are rejected with PP at config validation time. MoE data-dependent routing is incompatible with static pipeline stage splitting, so use FSDP, TP, or EP for MoE models (FSDP alone for MoT, which runs neither TP nor EP).

## Project structure

```
kempnerforge/
  config/      # typed dataclass configs, TOML loading, CLI overrides, registry
  model/       # Transformer, attention, MLP, MoE, routers, norms, RoPE, embeddings, activation hooks
  distributed/ # DeviceMesh, FSDP2, tensor/expert/pipeline parallelism, FP8
  data/        # MemoryMappedDataset, MixtureDataset, StatefulDataLoader, MixtureSampler
  training/    # optimizers, loss functions, LR schedulers, gradient utils, hooks
  checkpoint/  # DCP-based distributed checkpointing with sync/async save
  resilience/  # signal handling, NaN detection, GPU/NCCL health checks
  metrics/     # MetricsTracker, MFU computation, WandB/TensorBoard backends
  profiling/   # torch.profiler integration, CUDA timing
configs/       # TOML configs for training runs and model architecture presets
scripts/       # training entry point, data validation, checkpoint conversion and comparison, SLURM launch
benchmarks/    # performance benchmarks (forward pass, MoE, data pipeline, optimizer, MFU scaling)
tests/         # unit, integration, distributed, and end-to-end tests
```

## Design principles

- **PyTorch-native**: FSDP2, DTensor, DeviceMesh, DCP, SDPA, torch.compile
- **Distributed-first**: multi-GPU is the default, not an afterthought
- **Composition over inheritance**: components composed via config, not class hierarchies
- **Minimal abstraction**: readable code over framework magic
- **Stateful everything**: dataloader, sampler, and training state all support checkpoint/resume
- **Configuration-driven**: all behavior controlled by typed dataclass configs, validated at startup

## Contributing

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) for the editor loop, build commands, and style conventions.

## License

MIT. See [`LICENSE`](../LICENSE).
