# FlexAttention Packing Under Parallelism

**Date**: 2026-12-03
**Commit**: `feat/flex-attention-validation` with `main` 039fdc9 merged in
**Hardware**: 1 node, 4x NVIDIA H200 (141 GB), NVLink
**Software**: torch 2.14.1+cu130
**Dataset**: synthetic. Uniform random token ids; the packed arms split every sequence into 8 equal-length documents
**Steps**: 4 warmup + 8 timed per cell. Throughput is the mean over the 8 timed steps (CUDA events); peak memory is `torch.cuda.max_memory_allocated()` on rank 0 over the same steps

The single-GPU comparison in
[`docs/architecture/model.md`](../../docs/architecture/model.md#attention-backend)
(from `micro/bench_forward.py`) shows FlexAttention's `BlockMask` beating the
dense `(B, 1, S, S)` mask for packed sequences, by 1.06x at `seq_len` 512 up to
2.35x at 8192. This campaign asks whether that holds once the step also pays
for communication, one parallelism strategy at a time.

## Configuration

Same model as the single-GPU table: 134M parameters (`dim=768`, 12 layers,
12 heads, vocab 32000), bf16 compute, no activation checkpointing. The model is not
compiled; `flex_attention` and `create_block_mask` are compiled on their own,
as they are in every run.

Three arms per cell, at the same per-rank batch:

| Arm | Attention |
|-----|-----------|
| `unpacked` | No `doc_ids`, so SDPA takes its `is_causal` fast path. What packing has to beat. |
| `sdpa+pack` | `doc_ids` with one dense `(B, 1, S, S)` mask per forward, shared by every layer |
| `flex+pack` | `doc_ids` with one FlexAttention `BlockMask` per forward |

| Mode | Mesh | Sequences per step |
|------|------|-------------------:|
| `fsdp` | `dp_shard=4` | 8 |
| `tp` | `tp=4` | 2 |
| `tp_fsdp` | `dp_shard=2`, `tp=2` | 4 |
| `pp` | `pp=4`, GPipe, 4 microbatches | 8 |

The batch is 2 sequences per rank (per microbatch under PP) in every mode, so
`seq_len` is the only variable within a mode. Tokens/s counts each sequence
once: TP ranks all see the same batch, and counting it per rank would make TP
look free. Global batch differs between modes, so compare ratios within a
mode, not throughput across modes.

## Results

flex+pack throughput over sdpa+pack:

| seq_len | FSDP | TP | TP+FSDP | PP |
|--------:|-----:|---:|--------:|---:|
| 512 | 0.90x | 0.99x | 0.96x | 0.85x |
| 1024 | 0.88x | 0.98x | 0.98x | 1.08x |
| 2048 | 0.95x | 0.99x | 0.95x | 1.19x |
| 4096 | 1.22x | 0.98x | 0.98x | 1.48x |
| 8192 | 2.22x | 0.98x | 0.99x | 2.03x |
| 16384 | 3.69x | 1.21x | 1.97x | 3.16x |

Throughput in tok/s and rank-0 peak memory in GB, per mode:

| Mode | seq_len | unpacked | sdpa+pack | flex+pack | flex/sdpa | sdpa GB | flex GB |
|------|--------:|---------:|----------:|----------:|----------:|--------:|--------:|
| FSDP | 512 | 103,253 | 102,537 | 92,680 | 0.90x | 0.89 | 0.88 |
| FSDP | 1024 | 195,211 | 216,342 | 189,595 | 0.88x | 1.48 | 1.44 |
| FSDP | 2048 | 408,956 | 405,670 | 384,020 | 0.95x | 2.75 | 2.55 |
| FSDP | 4096 | 803,995 | 633,350 | 772,112 | 1.22x | 5.59 | 4.79 |
| FSDP | 8192 | 869,512 | 489,409 | 1,086,023 | 2.22x | 12.56 | 9.28 |
| FSDP | 16384 | 717,923 | 307,346 | 1,135,425 | 3.69x | 31.57 | 18.25 |
| TP | 512 | 7,767 | 7,757 | 7,653 | 0.99x | 0.61 | 0.60 |
| TP | 1024 | 15,610 | 15,528 | 15,270 | 0.98x | 1.03 | 0.99 |
| TP | 2048 | 31,212 | 30,782 | 30,579 | 0.99x | 1.91 | 1.70 |
| TP | 4096 | 62,053 | 61,678 | 60,703 | 0.98x | 3.98 | 3.14 |
| TP | 8192 | 123,367 | 122,488 | 120,478 | 0.98x | 9.32 | 5.97 |
| TP | 16384 | 245,423 | 199,469 | 241,107 | 1.21x | 25.11 | 11.69 |
| TP+FSDP | 512 | 14,395 | 14,084 | 13,565 | 0.96x | 0.74 | 0.72 |
| TP+FSDP | 1024 | 28,120 | 28,910 | 28,475 | 0.98x | 1.28 | 1.22 |
| TP+FSDP | 2048 | 59,668 | 56,425 | 53,603 | 0.95x | 2.42 | 2.19 |
| TP+FSDP | 4096 | 113,421 | 112,531 | 110,331 | 0.98x | 4.98 | 4.14 |
| TP+FSDP | 8192 | 224,376 | 225,800 | 222,609 | 0.99x | 11.40 | 8.04 |
| TP+FSDP | 16384 | 402,975 | 220,741 | 434,733 | 1.97x | 29.28 | 15.86 |
| PP | 512 | 198,503 | 200,973 | 170,513 | 0.85x | 0.71 | 0.70 |
| PP | 1024 | 328,260 | 302,416 | 326,166 | 1.08x | 1.25 | 1.20 |
| PP | 2048 | 406,483 | 354,216 | 420,269 | 1.19x | 2.40 | 2.20 |
| PP | 4096 | 436,878 | 322,715 | 476,721 | 1.48x | 5.04 | 4.23 |
| PP | 8192 | 415,676 | 245,350 | 498,054 | 2.03x | 11.58 | 8.29 |
| PP | 16384 | 360,792 | 158,613 | 500,848 | 3.16x | 29.72 | 16.42 |

## Analysis

**Where the step is GPU-bound, the single-GPU result holds and grows with
`seq_len`.** Under FSDP at 16384, flex is 3.69x faster than the dense mask and
1.58x faster than not packing at all (1.14M against 718k tok/s), and peak memory
falls from 31.6 to 18.3 GB. PP follows the same curve, to 3.16x at 16384. The
dense mask falls behind not packing from 2048 under FSDP and from 1024 under
PP, and at 16384 it reaches only 43-44% of unpacked throughput in both.

**Short sequences reverse.** From 512 to 2048, an FSDP step takes 38-44 ms in
every arm, whatever the length, so fixed per-step costs dominate. There flex is
5-12% slower than the dense mask (0.88-0.95x), which fits its fixed per-call
cost showing through. PP shows the same at 512 (0.85x). On one GPU the 512 row
is 1.06x, so this reversal is new to the multi-GPU runs.

**The TP modes don't measure attention.** A flex step takes 134-136 ms under TP
and 144-153 ms under TP+FSDP at every `seq_len`, even 16384. The sweep runs
uncompiled, so the floor is most likely eager DTensor dispatch; it was not
profiled. The TP ratios only show where sdpa+pack rises above that floor, at
16384.

## Reproduction

On one node with 4 GPUs, from the repo root:

```bash
OUT=flex_packing_parallel_results   # a fresh directory: the .txt files are appended to
mkdir -p "$OUT"
for MODE in fsdp tp tp_fsdp pp; do
  MODE=$MODE BENCH_OUT_DIR=$OUT uv run torchrun --nproc_per_node=4 \
    benchmarks/flex_packing_parallel/bench_flex_parallel.py
done
```

`BENCH_SEQ_LENS=512,2048` restricts the lengths. The four modes took about
6 minutes in all on 4x H200.

## Notes

- `results/` holds the script's own output from this run: `flex_parallel_<mode>.txt`
  is the table it prints, and `flex_parallel_<mode>.json` adds the mesh, GPU and
  torch version to every cell.
- A cell that fails on every rank at the same point, such as an OOM that each FSDP
  rank hits at the same allocation, is recorded as NaN and the sweep moves on. A
  failure on one rank inside a step, such as an OOM on one PP stage, leaves the
  other ranks in a collective until the NCCL timeout ends the job. No cell failed
  in this run.
