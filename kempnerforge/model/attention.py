"""Multi-head attention with Grouped-Query Attention (GQA) support.

GQA is the general case:
  - n_kv_heads == n_heads → standard Multi-Head Attention (MHA)
  - n_kv_heads == 1       → Multi-Query Attention (MQA)
  - 1 < n_kv_heads < n_heads → Grouped-Query Attention (GQA)
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Shard
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right
from torch.nn.attention.flex_attention import BlockMask

from kempnerforge.model.masking import flex_attention_fn
from kempnerforge.model.norm import RMSNorm
from kempnerforge.model.position import apply_rope

_SDPA_BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "math": SDPBackend.MATH,
}


def _sharded_over_tp(weight: DTensor) -> bool:
    """Whether ``weight`` is sharded over a mesh dimension named ``tp``."""
    names = weight.device_mesh.mesh_dim_names or ()
    return "tp" in names and weight.placements[names.index("tp")].is_shard()


class KVCache:
    """Pre-allocated KV cache for autoregressive generation.

    Stores key and value tensors for all previous positions, enabling
    incremental decoding without recomputing attention over the full sequence.
    Keys are stored after RoPE application but before GQA expansion. A model
    with ``model.sliding_window`` can decode with ``SlidingWindowKVCache``
    instead, which holds only the last ``sliding_window`` keys.
    """

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.k = torch.zeros(
            batch_size, n_kv_heads, max_seq_len, head_dim, dtype=dtype, device=device
        )
        self.v = torch.zeros(
            batch_size, n_kv_heads, max_seq_len, head_dim, dtype=dtype, device=device
        )
        self.seq_len = 0

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new key/value entries and return full cached tensors.

        Args:
            k_new: New keys, shape (batch, n_kv_heads, new_seq_len, head_dim).
            v_new: New values, shape (batch, n_kv_heads, new_seq_len, head_dim).

        Returns:
            Tuple of (all_keys, all_values), each
            (batch, n_kv_heads, total_seq_len, head_dim).
        """
        new_len = k_new.shape[2]
        end = self.seq_len + new_len
        self.k[:, :, self.seq_len : end] = k_new
        self.v[:, :, self.seq_len : end] = v_new
        self.seq_len = end
        return self.k[:, :, :end], self.v[:, :, :end]

    def keys_for(self, new_len: int) -> int:
        """Number of keys ``update`` returns when ``new_len`` keys are appended: all of them."""
        return self.seq_len + new_len

    def keep_rows(self, rows: torch.Tensor) -> None:
        """Keep only the batch rows ``rows``, in that order, e.g. to drop finished sequences."""
        self.k = self.k[rows]
        self.v = self.v[rows]


class SlidingWindowKVCache:
    """KV cache of ``sliding_window`` slots, for decoding a model with ``model.sliding_window``.

    Under a window of ``W`` keys an appended token sees at most the last ``W`` keys
    ``valid_keys`` keeps, its own included, so this cache holds only those: per row,
    the last ``W`` keys kept so far, oldest first, after empty slots until ``W`` are
    kept. Its memory is ``W`` slots per layer at any sequence length, where ``KVCache``
    holds every position up to its ``max_seq_len``.

    ``update`` returns the held keys the appended tokens can see, then the appended
    keys, and keeps the last ``W`` kept keys among them. So each append copies the held
    keys it returns and then the ``W`` it keeps, up to ``2W`` keys and as many values.
    ``Transformer.forward`` builds the mask over the keys ``update`` returns and tells
    each cache which appended keys ``valid_keys`` keeps (``plan_update``), so decoding
    gives a ``KVCache``'s logits to float tolerance. Keys are stored after RoPE and
    before GQA expansion, as in ``KVCache``.

    Attributes:
        k: Keys, shape ``(batch, n_kv_heads, sliding_window, head_dim)``.
        v: Values, same shape as ``k``.
        positions: Index of each slot's key among the keys appended so far, shape
            ``(batch, sliding_window)``; ``-1`` marks an empty slot. It is not the
            key's RoPE position when ``position_ids`` are passed.
        seq_len: Keys appended so far, as in ``KVCache``: the number of earlier keys
            ``valid_keys`` covers, and the next token's RoPE position when no
            ``position_ids`` are passed.
    """

    def __init__(
        self,
        batch_size: int,
        sliding_window: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if sliding_window < 1:
            raise ValueError(f"sliding_window must be a positive int, got {sliding_window}")
        self.sliding_window = sliding_window
        self.k = torch.zeros(
            batch_size, n_kv_heads, sliding_window, head_dim, dtype=dtype, device=device
        )
        self.v = torch.zeros(
            batch_size, n_kv_heads, sliding_window, head_dim, dtype=dtype, device=device
        )
        self.positions = torch.full(
            (batch_size, sliding_window), -1, dtype=torch.long, device=device
        )
        self.seq_len = 0
        self._kept_every_key = True
        self._keep: torch.Tensor | None = None

    def _held(self, keep_all: bool) -> int:
        """Number of held keys the next append can see, the newest ones.

        When every appended key is kept, an appended token sees at most ``W - 1`` earlier
        keys, so the oldest slot is left out and a single appended token sees exactly the
        keys it attends to. A token whose own key is skipped sees ``W`` earlier keys.
        """
        return min(self.seq_len, self.sliding_window - keep_all)

    def keys_for(self, new_len: int) -> int:
        """Number of keys ``update`` returns when ``new_len`` keys are appended."""
        return self._held(self._keep is None) + new_len

    def plan_update(self, keep: torch.Tensor | None) -> torch.Tensor | None:
        """Set which keys the next ``update`` appends are kept.

        Args:
            keep: Bool ``(batch, new_len)`` over the keys the next ``update``
                appends, ``True`` = keep, from ``valid_keys``; ``None`` keeps them all.

        Returns:
            Bool ``(batch, keys_for(new_len))`` over the keys the next ``update``
            returns, ``True`` = attend, or ``None`` when ``keep`` is ``None``, as
            every key it returns is then kept.
        """
        self._keep = keep
        if keep is None:
            return None
        held = self.positions[:, self.sliding_window - self._held(False) :]
        return torch.cat([held >= 0, keep], dim=1)

    def check_valid_keys(self, valid_keys: torch.Tensor | None) -> None:
        """Refuse ``valid_keys`` that keep other earlier keys than this cache holds.

        The cache holds the last ``W`` keys kept when they were appended. A forward
        whose ``valid_keys`` keeps another set among the last ``W`` it keeps of the
        earlier keys would need a key the cache dropped, so it is refused. A forward
        without ``valid_keys`` keeps every earlier key.

        Args:
            valid_keys: Bool ``(batch, seq_len + new_len)``, as ``Transformer.forward``
                takes it, or ``None``.

        Raises:
            ValueError: If the last ``W`` keys ``valid_keys`` keeps before this
                forward are not the keys the cache holds.
        """
        if self.seq_len == 0 or (valid_keys is None and self._kept_every_key):
            return
        batch, device = self.positions.shape[0], self.positions.device
        earlier = (
            torch.ones(batch, self.seq_len, dtype=torch.bool, device=device)
            if valid_keys is None
            else valid_keys[:, : self.seq_len]
        )
        order = earlier.cumsum(dim=1)
        expected = earlier & (order > order[:, -1:] - self.sliding_window)
        slots = torch.where(self.positions >= 0, self.positions, self.seq_len)
        held = torch.zeros(batch, self.seq_len + 1, dtype=torch.bool, device=device)
        held = held.scatter_(1, slots, True)[:, : self.seq_len]
        if not torch.equal(held, expected):
            raise ValueError(
                f"valid_keys keeps other keys of earlier forwards than this "
                f"SlidingWindowKVCache holds: it holds only the last {self.sliding_window} "
                "keys kept when they were appended, so valid_keys must keep the same earlier "
                "keys at every forward, and a forward without valid_keys keeps every key. Pass "
                "valid_keys from the prefill on, or decode with a KVCache."
            )

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new key/value entries; return the held ones they can see, then the new ones.

        Keeps the last ``sliding_window`` of the returned keys that are kept: every
        appended key, or those ``plan_update`` marked for this call.

        Args:
            k_new: New keys, shape (batch, n_kv_heads, new_len, head_dim).
            v_new: New values, shape (batch, n_kv_heads, new_len, head_dim).

        Returns:
            Tuple of (keys, values), each
            (batch, n_kv_heads, keys_for(new_len), head_dim), oldest first.
        """
        keep, self._keep = self._keep, None
        batch, _, new_len, _ = k_new.shape
        window, device = self.sliding_window, self.positions.device
        held = self._held(keep is None)
        start = window - held
        keys = torch.cat([self.k[:, :, start:], k_new.to(self.k.dtype)], dim=2)
        values = torch.cat([self.v[:, :, start:], v_new.to(self.v.dtype)], dim=2)
        appended = torch.arange(self.seq_len, self.seq_len + new_len, device=device)
        positions = torch.cat([self.positions[:, start:], appended.expand(batch, -1)], dim=1)
        kept = positions >= 0
        if keep is not None:
            kept[:, held:] = keep
            self._kept_every_key = False
        order = kept.cumsum(dim=1)
        rank = order[:, -1:] - window + 1 + torch.arange(window, device=device)
        source = torch.searchsorted(order, rank.clamp(min=1)).clamp(max=order.shape[1] - 1)
        index = source[:, None, :, None].expand(-1, self.k.shape[1], -1, self.k.shape[3])
        self.k = keys.gather(2, index)
        self.v = values.gather(2, index)
        self.positions = torch.where(rank >= 1, positions.gather(1, source), -1)
        self.seq_len += new_len
        return keys, values

    def keep_rows(self, rows: torch.Tensor) -> None:
        """Keep only the batch rows ``rows``, in that order, e.g. to drop finished sequences."""
        self.k = self.k[rows]
        self.v = self.v[rows]
        self.positions = self.positions[rows]


class Attention(nn.Module):
    """Grouped-Query Attention with RoPE and SDPA."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int | None = None,
        qk_norm: bool = False,
        sdpa_backend: str = "auto",
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim or (dim // n_heads)
        self.n_rep = n_heads // n_kv_heads
        self.sdpa_backend = sdpa_backend

        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None

        self.capture_attention_weights = False
        self.last_attention_weights: torch.Tensor | None = None

    def _sdpa_context(self):
        """Return a context manager that forces a specific SDPA backend.

        When sdpa_backend="auto", returns a no-op and lets PyTorch's
        heuristics select the backend.
        """
        if self.sdpa_backend == "auto":
            return contextlib.nullcontext()
        return sdpa_kernel(_SDPA_BACKENDS[self.sdpa_backend])

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        *,
        kv_cache: KVCache | SlidingWindowKVCache | None = None,
        attn_mask: torch.Tensor | BlockMask | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Attention consumes the visibility mask; it never derives one. Every
        visibility rule (document isolation, bidirectional groups, key
        validity, a sliding window, and their combination) is expressed by
        ``kempnerforge.model.masking``, which builds this one object once per
        forward and shares it across layers. Without a mask, attention is
        causal, aligned to the end of the key axis when tokens are appended to
        a filled ``kv_cache``.

        Args:
            x: Input tensor of shape (batch, seq_len, dim).
            rope_cos: RoPE cosine frequencies, shape (seq_len, head_dim // 2) shared
                across the batch or (batch, seq_len, head_dim // 2) per row.
            rope_sin: RoPE sine frequencies, same shape as ``rope_cos``.
            kv_cache: Optional KV cache for incremental generation. The tokens
                of this forward are appended to it, and without ``attn_mask``
                each attends to every key ``kv_cache.update`` returns before
                them and to the appended keys up to its own position. A
                ``SlidingWindowKVCache`` returns only the keys it holds, so an
                append whose keys outnumber its window needs ``attn_mask``.
            attn_mask: The mask from
                ``kempnerforge.model.masking.build_attention_mask``: a
                FlexAttention ``BlockMask``, a dense bool tensor broadcastable
                to (batch, n_heads, seq_len, seq_len) where ``True`` = attend,
                or ``None`` for plain causal attention. With ``kv_cache`` its
                key axis covers the keys ``kv_cache.update`` returns, the
                cached ones and the appended ones, so a ``BlockMask``, which is
                square, needs a cache that returns no cached key.

        Returns:
            Output tensor of shape (batch, seq_len, dim).

        Raises:
            ValueError: If ``attn_mask``'s key axis does not cover the keys
                ``kv_cache`` returns in this forward, a ``SlidingWindowKVCache``
                returns more keys than its window without ``attn_mask``, or a
                dense ``attn_mask`` comes with ``sdpa_backend="flash"`` on CUDA.
            NotImplementedError: If ``capture_attention_weights`` is set and
                ``attn_mask`` is a ``BlockMask``.
        """
        if kv_cache is not None and attn_mask is not None:
            keys = kv_cache.keys_for(x.shape[1])
            if isinstance(attn_mask, BlockMask):
                mask_keys = attn_mask.seq_lengths[1] if keys == x.shape[1] else -1
            else:
                mask_keys = attn_mask.shape[-1] if attn_mask.dim() == 4 else -1
            if mask_keys != keys:
                raise ValueError(
                    f"attn_mask cannot be combined with kv_cache unless it is a "
                    f"(batch, 1, seq_len, cached + seq_len) mask over the {keys} keys "
                    "the cache returns in this forward, or a BlockMask on a cache that "
                    "returns no cached key"
                )
        if (
            isinstance(kv_cache, SlidingWindowKVCache)
            and attn_mask is None
            and kv_cache.keys_for(x.shape[1]) > kv_cache.sliding_window
        ):
            raise ValueError(
                f"A SlidingWindowKVCache of {kv_cache.sliding_window} slots returns "
                f"{kv_cache.keys_for(x.shape[1])} keys in this forward, more than its window, "
                "so it needs the window's attn_mask, as Transformer.forward builds it with "
                "kempnerforge.model.masking.build_cached_attention_mask"
            )
        if (
            isinstance(attn_mask, torch.Tensor)
            and not self.capture_attention_weights
            and self.sdpa_backend == "flash"
            and x.is_cuda
        ):
            raise ValueError(
                "model.sdpa_backend='flash' cannot run a forward with an attention mask, "
                "as packed documents, padded frames, attention groups or a sliding window "
                "need: PyTorch's FlashAttention kernel takes no mask on CUDA. Use another "
                "sdpa_backend, such as 'auto'."
            )
        if isinstance(attn_mask, BlockMask) and self.capture_attention_weights:
            raise NotImplementedError(
                "capture_attention_weights requires attention_backend='sdpa'. "
                "FlexAttention fuses the mask into the kernel and never materializes "
                "the attention weight matrix."
            )

        batch, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch, seq_len, -1, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, -1, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, -1, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)  # type: ignore[reportOptionalCall]

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        if self.n_rep > 1 and not isinstance(attn_mask, BlockMask):
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if isinstance(attn_mask, BlockMask):
            out = flex_attention_fn(q.is_cuda)(
                q,
                k,
                v,
                block_mask=attn_mask,
                scale=self.head_dim**-0.5,
                enable_gqa=self.n_rep > 1,
            )
        elif self.capture_attention_weights:
            out, attn_weights = self._attention_with_weights(q, k, v, seq_len, attn_mask, kv_cache)
            self.last_attention_weights = self._every_head(attn_weights.detach()).cpu()
        elif attn_mask is not None:
            with self._sdpa_context():
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        elif seq_len > 1 and k.shape[2] > seq_len:
            with self._sdpa_context():
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=causal_lower_right(seq_len, k.shape[2])
                )
        else:
            is_causal = kv_cache is None or seq_len > 1
            with self._sdpa_context():
                out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)

        return self.o_proj(out)

    def _every_head(self, weights: torch.Tensor) -> torch.Tensor:
        """``weights``, shaped (batch, heads, seq_q, seq_k), extended to every head of the model.

        Under tensor parallelism ``q_proj`` holds a weight sharded over the ``tp``
        mesh dimension and this rank computes one contiguous block of heads. The
        blocks are gathered along the head dimension in rank order, a collective
        over the tensor-parallel group. Otherwise ``weights`` already holds every
        head and is returned as is.
        """
        weight = self.q_proj.weight
        if not isinstance(weight, DTensor) or not _sharded_over_tp(weight):
            return weights
        heads = DTensor.from_local(weights, weight.device_mesh["tp"], [Shard(1)], run_check=False)
        return heads.full_tensor()

    def _attention_with_weights(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_len: int,
        attn_mask: torch.Tensor | None,
        kv_cache: KVCache | SlidingWindowKVCache | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute attention output and weights manually (for analysis).

        SDPA does not return attention weights, so this path computes
        softmax(QK^T / sqrt(d)) explicitly. Only use for interpretability —
        it is slower and uses more memory than the fused SDPA path.

        Args:
            q: Queries, shape (batch, n_heads, seq_len, head_dim).
            k: Keys, shape (batch, n_heads, seq_k, head_dim).
            v: Values, shape (batch, n_heads, seq_k, head_dim).
            seq_len: Query length.
            attn_mask: Dense bool mask where ``True`` = attend, or ``None`` for
                plain causal attention.
            kv_cache: The cache in use. Without ``attn_mask`` every query
                attends to the cached keys the cache returns and to the new keys
                up to its own position, so a ``seq_len == 1`` decode step attends
                to every key returned.

        Returns:
            Tuple of (output, attention_weights).
            output: (batch, n_heads, seq_len, head_dim)
            attention_weights: (batch, n_heads, seq_q, seq_k)
        """
        scale = self.head_dim**-0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale

        if attn_mask is not None:
            attn = attn.masked_fill(~attn_mask, float("-inf"))
        elif kv_cache is None or seq_len > 1:
            causal = torch.ones(seq_len, k.shape[2], dtype=torch.bool, device=q.device).triu(
                diagonal=1 + k.shape[2] - seq_len
            )
            attn = attn.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn, dim=-1)
        out = torch.matmul(attn_weights, v)
        return out, attn_weights
