# Capacity and dispatch

After routing, each token has a `top_k` list of expert indices and
weights. The dispatch layer has to:

1. Optionally drop the tokens past each expert's capacity
   (`capacity_factor`) by zeroing their routing weights.
2. Actually run each expert on its assigned tokens — either in a
   Python loop (sequential) or via one batched `torch._grouped_mm`
   call (grouped GEMM).
3. Weight-combine the expert outputs back into one tensor per token.

Capacity and dispatch both live in
[`kempnerforge/model/moe.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/model/moe.py).

## Capacity factor

```toml
[model.moe]
capacity_factor = 0.0   # 0 = no cap, >0 = cap per expert
```

With `capacity_factor > 0`, each expert keeps a bounded number of
tokens per forward:

```python
# kempnerforge/model/moe.py — _apply_capacity
capacity = max(1, ceil(num_tokens * top_k / num_experts * capacity_factor))
```

At `capacity_factor = 1.0`, `capacity` is the average number of routes
per expert, and at `1.25` it is 25% above that average, rounded up and
at least 1 in both cases; an expert can get fewer. At `0.0` (default), there is no cap: every token goes to its
top-`k` choices regardless of load.

### Drop policy

Tokens routed to an expert past capacity are **dropped from that
expert** — their routing weight is set to 0:

```python
# kempnerforge/model/moe.py — _apply_capacity (trimmed)
for e in range(num_experts):
    tokens, slots = (indices == e).nonzero(as_tuple=True)
    if tokens.numel() > capacity:
        weights[tokens[capacity:], slots[capacity:]] = 0.0
```

"First `capacity` routes win": an expert keeps the first `capacity`
routes to it across all top-`k` slots, in token order, so an earlier
token's second choice is kept ahead of a later token's first choice.
Later routes get dropped. If every expert a token chose drops it,
its routed experts contribute nothing to the MoE output (shared
experts, when the layer has them, still run), and the residual
connection carries it through:

```python
# kempnerforge/model/transformer.py — TransformerBlock.forward
x = x + self.mlp(self.mlp_norm(x))   # MoE output + residual
```

So a dropped token is not an error: it passes through the layer
as if it skipped the routed experts.

### When to use capacity

A cap changes which expert outputs count, not how much work runs.
Dropped routes keep their expert indices, so the local path still
computes them and the EP all-to-all still sends and computes them,
and the zero weight discards their output. A cap saves no compute,
memory or communication.

**With EP**: no fixed-size buffer overflows without a cap.
`ep_dispatch_and_compute` exchanges the token counts first and sizes
each receive buffer to the count it gets, dropped routes included, so
a rank that many routes pick receives more rows.

Leave it at 0, with or without EP, unless you want the drops
themselves, e.g. to match a baseline trained with capacity.

**Caveats**: the inner loop is O(num_experts × top_k) Python and
non-vectorized. At `num_experts = 64 × top_k = 8 = 512` Python
iterations per forward, it starts to show on profile. Okay for the
scale MoE runs we've tested; watch for it at 128+ experts.

## Dispatch: two compute paths

The dispatch happens in `MoEMLP._local_forward`. There are two paths
guarded by a feature check:

```python
# kempnerforge/model/moe.py — module-level
_HAS_GROUPED_MM = hasattr(torch, "_grouped_mm")
_GROUPED_MM_DTYPES = {torch.bfloat16, torch.float16}
```

`torch._grouped_mm` exists in recent PyTorch (2.5+) but requires
bf16/fp16 inputs — the meta registration rejects fp32.

### Path A: grouped GEMM (bf16/fp16)

The fast path when available. Tokens are sorted by expert and the per-expert
counts become an `int32` prefix sum that tells the kernel where each group
starts, so no expert is padded to another's size:

```python
# kempnerforge/model/moe.py — grouped_expert_forward (trimmed)
offs = torch.cumsum(tokens_per_expert, 0, dtype=torch.int32)        # (E,)
if is_swiglu:
    hidden = F.silu(_grouped_mm(x_sorted, gate_w, offs)) * _grouped_mm(x_sorted, up_w, offs)
else:
    hidden = activation(_grouped_mm(x_sorted, up_w, offs))
out = _grouped_mm(hidden, down_w, offs)                               # (total_tokens, dim)
```

`_grouped_mm` is one ragged `torch._grouped_mm(x, w, offs=offs)` call on CUDA:
group `i` (rows `offs[i-1]:offs[i]`) is multiplied by `w[i]`, and empty groups
are fine. Three calls for SwiGLU (gate + up + down), two for a standard MLP.
Activation memory and compute scale with `total_tokens = num_tokens × top_k`,
whatever the routing looks like — a hot expert costs no more than a balanced
one. The counts stay on the device; the dispatch never syncs with the host.

The same call runs on CPU through torch's reference kernel, so the unit
tests exercise this exact dispatch.

The kernel needs every row of a bf16 or fp16 operand to span a multiple of
16 bytes, so each width the experts multiply at must be a multiple of 8.
Their hidden width is a multiple of 16 by construction, and
`JobConfig.validate` refuses a `model.dim` that is not a multiple of 8 for a
model with `type = "standard"` MoE layers that computes in bf16 (see
[Validation rules § MoE width in bf16](../configuration/validation-rules.md#moe-width-in-bf16)).
A `"latent"` layer's routed experts multiply at `latent_dim` instead, which
must already be a multiple of 8 (see
[LatentMoE § Config fields](latent-moe.md#config-fields)), so a latent
model's `model.dim` is not checked.

### Path B: sequential loop (fp32)

Fallback when grouped GEMM can't run:

```python
# kempnerforge/model/moe.py: MoEMLP._local_forward (trimmed)
idle = []
for i in range(self.num_experts):
    mask = (indices == i).any(dim=-1)
    if not mask.any():
        idle.extend(self.experts[i].parameters())
        continue
    expert_input   = x_flat[mask]
    expert_output  = self.experts[i](expert_input)
    weight_for_i   = (weights * (indices == i).float()).sum(dim=-1)
    output[mask]  += weight_for_i[mask].unsqueeze(-1) * expert_output
output = self._keep_in_graph(output, idle)   # output + sum(p.sum() for p in idle) * 0
```

An expert that gets no tokens still gets a gradient, zero, from that
last term. FSDP2 reduce-scatters only the parameters that have a
gradient, so an expert idle on one rank but used on another would
otherwise make the ranks' reduce-scatters differ in size: a hang over
NCCL, a size mismatch over gloo. Packed experts always get one, since
any expert that runs uses the packed tensors. A layer that gets no
tokens at all, on either path, returns an empty output that carries the
same term for every expert weight and for the routing weights, so the
router's weights get a gradient too. Expert parallelism keeps its own
version; see
[Unused-expert kludge](../distributed/expert-parallelism.md#unused-expert-kludge).

One kernel launch per expert (or more, per matmul). Fine for
`num_experts ≤ 8`, painful at 32+.

**Rule of thumb**: if you're in fp32, you're not doing real MoE
training. The fallback exists for unit-testing and debugging the
grouped path without a CUDA device. Production runs use bf16
(the default), which hits the grouped path.

## Packed experts

Opt-in via `moe.packed_experts = true`. Replaces the `nn.ModuleList`
of experts with three packed `nn.Parameter` tensors of shape
`(num_experts, dim, hidden)`:

```python
# kempnerforge/model/moe.py — MoEMLP.__init__ (trimmed)
self.up_w   = nn.Parameter(stack(e.up_proj.weight.t()   for e in experts))
self.down_w = nn.Parameter(stack(e.down_proj.weight.t() for e in experts))
self.gate_w = nn.Parameter(stack(e.gate_proj.weight.t() for e in experts))  # SwiGLU
```

Grouped GEMM consumes these directly via
`grouped_expert_forward_packed` — no per-step `torch.stack` over the
`ModuleList`, and FSDP2 wraps three tensors instead of `3 × E`.

`init_weights` then draws the packed tensors as it draws unpacked
experts: one expert at a time, with `down_w` at the residual scale
`init_std / sqrt(2 * n_layers)`, so from one seed a packed model starts
with the weights of the unpacked one (see
[Model § Weight initialization](../architecture/model.md#weight-initialization)
for the one build where it does not).

Measured impact (see
[Benchmark § MoE Expert Packing](https://github.com/KempnerInstitute/KempnerForge/tree/main/benchmarks/moe_packed)):

| Experts | Unpacked tok/s | Packed tok/s | Delta |
|:-------:|---------------:|-------------:|:-----:|
| 8  | 48,521 | 50,972 | +5.1% |
| 16 | 26,994 | 36,860 | +36.5% |
| 64 | 1,796  | 2,204  | +22.7% |

The speedup grows with `num_experts` — the per-step `torch.stack`
cost (in unpacked mode) scales with E, so eliminating it matters more
as E grows. Peak memory is approximately the same.

**Default is off** because EP integration (slicing packed weights
along the expert axis) is newer than the unpacked path. Flip it on for
MoE runs with ≥ 16 experts.

Under [Muon](../training/optimizers.md#packed-experts) the packed
weights get Muon one expert's slice at a time, as unpacked experts get
it, so turning packing on keeps the experts' optimizer.
`optimizer.muon_packed_experts = false` leaves them to Muon's AdamW
fallback instead.

A checkpoint keeps the layout it was saved with: packed experts are
saved as `up_w` and `down_w`, with `gate_w` for SwiGLU experts, and
unpacked ones as `experts.{i}.*`, so a checkpoint loads only with the
`moe.packed_experts` that saved it. A load of the other layout is
refused before any tensor is read, naming the setting the checkpoint
was saved with. To switch a run's layout, carry the weights over with
`dcp-to-hf` and `hf-to-dcp` (see
[Resharding § What it lets you change](../checkpointing/resharding.md#what-it-lets-you-change)).

## Output combine

Both paths end in a weighted scatter-add back to the token axis:

```python
# kempnerforge/model/moe.py — _local_forward (grouped path, trimmed)
expert_out = expert_out * sorted_weights.unsqueeze(-1)
output = torch.zeros(num_tokens, dim, dtype=x_flat.dtype, device=x_flat.device)
output.scatter_add_(0, sorted_token_ids.unsqueeze(-1).expand_as(expert_out), expert_out)
```

Dropped tokens (weight=0) contribute 0 here. Tokens with multiple
experts (top-k > 1) get a sum of weighted outputs — the same token
appears in `top_k` sorted-positions, and each contribution is added.

After `_local_forward` returns, the shared expert (if any) is added:

```python
# kempnerforge/model/moe.py — MoEMLP.forward
if self.shared_expert is not None:
    output = output + self.shared_expert(x_flat)
```

Shared expert runs on *every* token, dense-style. It's additive, not
part of the top-k selection.

## EP branching

When `ep_world_size > 1`, `MoEMLP.forward` bypasses `_local_forward`
and calls `ep_dispatch_and_compute` from
`kempnerforge/distributed/expert_parallel.py`:

```python
# kempnerforge/model/moe.py — MoEMLP.forward (trimmed)
if self.ep_world_size > 1:
    output = ep_dispatch_and_compute(
        x_flat, weights, indices, self,
        self.ep_group, self.local_expert_start,
        self.num_local_experts, self.ep_world_size,
        gradient_scale=self.gradient_scale,
    )
else:
    output = self._local_forward(x_flat, weights, indices)
```

The capacity factor still applies before this branch: the `weights`
tensor handed to `ep_dispatch_and_compute` has dropped-token weights
already zeroed, and those tokens are dispatched with the rest. See
[Expert parallelism § Dispatch / combine flow](../distributed/expert-parallelism.md#dispatch--combine-flow)
for the all-to-all mechanics.

## See also

- [Routers](routers.md) — where `(weights, indices)` come from.
- [Aux loss and balancing](aux-loss-and-balancing.md) — `moe.gradient_scale`
  lives on the dispatch path.
- [Expert parallelism](../distributed/expert-parallelism.md) — the EP
  branch of `MoEMLP.forward`.
- [Benchmarks § MoE Expert Parallelism](../reference/benchmarks.md#moe-expert-parallelism)
  — measured EP throughput with these dispatch paths.
- [MoE experiments § Capacity factor](../how-to/moe-experiments.md)
  — when to set `moe.capacity_factor > 0`.
