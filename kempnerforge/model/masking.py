"""Attention mask builders.

One predicate covers every visibility rule self-attention implements:

``visible(q, k) = same_document(q, k)
AND (causal(q, k) OR same_nonnegative_group(q, k)) AND valid_key(k)``

where ``causal(q, k)`` is ``k <= q``, narrowed to ``q - k < W`` by a sliding
window of ``W`` positions. The window narrows only the causal term, so tokens
that share a group still see each other at any distance. Tokens appended to a
filled KV cache, and a prefill into empty caches given per-row valid keys,
count their window in valid keys instead, so the keys a row skips use none of
it and a prompt sees the same keys in one forward or in chunks
(``build_cached_attention_mask``). A window at least as long as the keys
narrows nothing, so both builders drop it.

``build_attention_mask`` materializes it once per forward, in whichever form
the configured backend consumes: a FlexAttention ``BlockMask`` under
``attention_backend="flex"``, a dense ``(batch, 1, seq_len, seq_len)`` bool
tensor for ``F.scaled_dot_product_attention`` otherwise, or ``None`` when no
term applies and plain causal attention is already exact. ``Attention`` and
``MoTAttention`` take that one object and derive no mask of their own, so a
further visibility rule is a new argument here rather than a new parameter on
every attention signature.

FlexAttention replaces the dense mask rather than computing it: the predicate
is compiled into the attention kernel and fully-masked blocks are skipped
rather than computed. For document packing the mask is block-diagonal and
mostly zeros, and a sliding window keeps only a band of blocks along the
diagonal, so that is the difference between paying for the full S x S
attention and paying only for the blocks a token can see. Key validity is
deliberately not folded into the ``BlockMask``; those batches take the dense
form instead. So does a sliding window alone over fewer than
``FLEX_BLOCK_SIZE`` tokens: one block leaves nothing to skip, and Inductor
compiles FlexAttention below one block into its decode kernel, which fails for
such a window (see ``build_attention_mask``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from kempnerforge.config.model import FLEX_BLOCK_SIZE

_FLEX_STATIC = torch.compile(flex_attention, dynamic=False)
_CREATE_BLOCK_MASK_STATIC = torch.compile(create_block_mask, dynamic=False)
_FLEX_DYNAMIC = torch.compile(flex_attention)
_CREATE_BLOCK_MASK_DYNAMIC = torch.compile(create_block_mask)
_FLEX_COMPILED = _FLEX_STATIC
_CREATE_BLOCK_MASK_COMPILED = _CREATE_BLOCK_MASK_STATIC


def use_dynamic_flex_shapes(enabled: bool) -> None:
    """Select the flex helpers compiled for a varying batch size, or the pinned-shape pair."""
    global _FLEX_COMPILED, _CREATE_BLOCK_MASK_COMPILED
    _FLEX_COMPILED = _FLEX_DYNAMIC if enabled else _FLEX_STATIC
    _CREATE_BLOCK_MASK_COMPILED = (
        _CREATE_BLOCK_MASK_DYNAMIC if enabled else _CREATE_BLOCK_MASK_STATIC
    )


def flex_attention_fn(compiled: bool) -> Callable[..., Any]:
    """Return the ``flex_attention`` callable to use.

    Args:
        compiled: Whether to return the ``torch.compile``-wrapped kernel. True on
            CUDA; False on CPU, where the eager decomposition keeps unit tests off
            Inductor's C++ codegen path. Note torch 2.11 has no CPU backward for
            FlexAttention, so the CPU path is forward-only.
    """
    return _FLEX_COMPILED if compiled else flex_attention


def _validate_mask_inputs(
    *,
    batch: int,
    seq_len: int,
    doc_ids: torch.Tensor | None = None,
    group_ids: torch.Tensor | None = None,
    key_padding_mask: torch.Tensor | None = None,
) -> None:
    """Reject mask inputs that do not describe this forward's residual stream.

    Every input is indexed per (example, position), so one that merely
    broadcasts would silently apply a single example's documents, groups or key
    validity to the whole batch. Shapes must match exactly.

    Args:
        batch: Batch size of the residual stream.
        seq_len: Length of the residual stream.
        doc_ids: Optional per-token document ids.
        group_ids: Optional per-token visibility group ids.
        key_padding_mask: Optional per-key validity mask.

    Raises:
        ValueError: If any input's shape is not exactly ``(batch, seq_len)``.
    """
    expected = (batch, seq_len)
    for name, tensor in (
        ("doc_ids", doc_ids),
        ("group_ids", group_ids),
        ("key_padding_mask", key_padding_mask),
    ):
        if tensor is not None and tuple(tensor.shape) != expected:
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} does not match the residual "
                f"shape {expected}. Mask inputs are indexed per example and "
                "position, so a broadcastable shape would apply one example's "
                "mask to the whole batch."
            )


def _binding_window(sliding_window: int | None, keys: int) -> int | None:
    """``sliding_window`` if it narrows attention over ``keys`` keys, else ``None``.

    No query sees more than ``keys`` keys, so a window of at least that many narrows
    nothing: dropping it is exact and keeps plain causal attention on its fast path.

    Raises:
        ValueError: If ``sliding_window`` is given and below 1, which would hide a
            query's own key.
    """
    if sliding_window is None:
        return None
    if sliding_window < 1:
        raise ValueError(
            f"sliding_window must be a positive number of positions, got {sliding_window}"
        )
    return sliding_window if sliding_window < keys else None


def build_attention_mask(
    *,
    backend: str,
    batch: int,
    seq_len: int,
    device: torch.device,
    doc_ids: torch.Tensor | None = None,
    group_ids: torch.Tensor | None = None,
    key_padding_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor | BlockMask | None:
    """Build the one attention mask for a forward pass.

    The single entry point every caller uses, and the one place the ids are
    validated: it owns which backend form the semantics are expressed in, so
    callers pass ids and attention consumes one mask. ``backend="flex"`` returns
    a ``BlockMask`` whenever the predicate is expressible in it, which is every
    case except key validity and a sliding window alone over fewer than
    ``FLEX_BLOCK_SIZE`` tokens; everything else returns the dense form.

    A window alone below one block takes the dense form for two reasons. One
    block leaves flex nothing to skip, so the dense mask costs at most
    ``FLEX_BLOCK_SIZE**2`` bools and SDPA computes the same attention. And
    Inductor compiles FlexAttention with fewer than 128 queries into its decode
    kernel, which on CUDA fails to compile such a window over 48 to 127 tokens
    ("Invalid FlexAttention decode kernel options", torch 2.14.1); training
    never runs flex that short, but evaluation and generation can. Document and
    group ids keep the ``BlockMask`` at those lengths, as before the window.

    The returned mask is square over the residual stream, so it is valid only
    for a forward whose keys are exactly its queries, such as the first forward
    into an empty ``KVCache``. Appending to a filled cache takes
    ``build_cached_attention_mask`` instead, and so does a prefill into empty
    caches given per-row valid keys and a sliding window, which counts those
    keys.

    Args:
        backend: ``ModelConfig.attention_backend``, ``"sdpa"`` or ``"flex"``.
        batch: Batch size of the residual stream.
        seq_len: Query and key length, the residual stream's length.
        device: Device to materialize the mask on. Any ids passed must already
            be on it.
        doc_ids: Optional per-token document ids, shape ``(batch, seq_len)``.
            Tokens attend only within their own document.
        group_ids: Optional per-token bidirectional-visibility group ids,
            shape ``(batch, seq_len)``; negative means no group. Tokens sharing
            a nonnegative id see each other regardless of order. All-negative
            ids give plain causal visibility but still build a mask; ``None``
            keeps the unmasked path.
        key_padding_mask: Optional per-key validity mask, shape
            ``(batch, seq_len)``; ``True`` = attend, ``False`` = drop (e.g. the
            visual tokens of padded video frames).
        sliding_window: Optional number of positions each query sees: its own
            and the ``sliding_window - 1`` before it (``q - k < W``). Narrows
            the causal term only, so a group still reaches all of itself.
            ``None``, or a window of at least ``seq_len``, which narrows
            nothing, keeps every earlier position visible.

    Returns:
        A ``BlockMask``, a dense ``(batch, 1, seq_len, seq_len)`` bool tensor,
        or ``None`` when no term applies and attention is plain causal. A
        window shorter than ``seq_len`` always builds a mask; alone, it builds
        a ``BlockMask`` under flex over at least ``FLEX_BLOCK_SIZE`` tokens and
        a ``(1, 1, seq_len, seq_len)`` tensor otherwise, either broadcast over
        the batch.

    Raises:
        ValueError: If any input's shape is not exactly ``(batch, seq_len)``, or
            ``sliding_window`` is below 1.
    """
    _validate_mask_inputs(
        batch=batch,
        seq_len=seq_len,
        doc_ids=doc_ids,
        group_ids=group_ids,
        key_padding_mask=key_padding_mask,
    )
    window = _binding_window(sliding_window, seq_len)
    has_ids = doc_ids is not None or group_ids is not None
    blockwise = has_ids or (window is not None and seq_len >= FLEX_BLOCK_SIZE)
    if backend == "flex" and key_padding_mask is None and blockwise:
        return build_doc_causal_block_mask(
            doc_ids, device, group_ids, sliding_window=window, seq_len=seq_len
        )
    return build_dense_attention_mask(
        batch=batch,
        seq_len=seq_len,
        device=device,
        doc_ids=doc_ids,
        group_ids=group_ids,
        key_padding_mask=key_padding_mask,
        sliding_window=window,
    )


def build_cached_attention_mask(
    *,
    seq_len: int,
    valid_keys: torch.Tensor,
    sliding_window: int | None = None,
    group_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense mask for ``seq_len`` tokens appended to a ``KVCache``, filled or empty.

    Each appended token sees every cached key and the appended keys up to its
    own position, narrowed to the keys ``valid_keys`` marks, so a row of a
    batch can skip keys of its own, such as cached padding. ``sliding_window``
    then keeps only the last ``sliding_window`` of the keys left, the token's
    own included. The window counts valid keys, not positions, so the keys a
    row skips use none of it: a right-padded row decodes as it would alone, and
    a prompt appended in one forward or in several gets the same rows. A window
    of at least ``cached + seq_len`` narrows nothing and is dropped. A query
    left with no key is unmasked, as in ``build_dense_attention_mask``.

    Args:
        seq_len: Number of tokens appended by this forward.
        valid_keys: Bool ``(batch, cached + seq_len)`` over the keys after the
            append; ``True`` = attend.
        sliding_window: Optional number of valid keys each appended token sees,
            its own included.
        group_ids: Optional per-token bidirectional-visibility group ids of the
            appended tokens, shape ``(batch, seq_len)``; negative means no
            group. Tokens sharing a nonnegative id see each other regardless of
            order and of the window, as in ``build_attention_mask``. Only for an
            empty cache, where the appended tokens are all the keys.

    Returns:
        Bool tensor of shape ``(batch, 1, seq_len, cached + seq_len)``.

    Raises:
        ValueError: If ``valid_keys`` is not a 2-D bool tensor covering at least
            ``seq_len`` keys, ``sliding_window`` is below 1, or ``group_ids`` is
            not ``(batch, seq_len)`` over an empty cache.
    """
    if valid_keys.dtype != torch.bool or valid_keys.dim() != 2:
        raise ValueError(
            f"valid_keys must be a (batch, keys) bool tensor, got {valid_keys.dtype} "
            f"of shape {tuple(valid_keys.shape)}"
        )
    keys = valid_keys.shape[1]
    if keys < seq_len:
        raise ValueError(f"valid_keys covers {keys} keys, fewer than the {seq_len} appended")
    if group_ids is not None and (keys != seq_len or group_ids.shape != valid_keys.shape):
        raise ValueError(
            f"group_ids must be shaped (batch, seq_len) = {(valid_keys.shape[0], seq_len)} over "
            f"an empty cache; got {tuple(group_ids.shape)} with {keys - seq_len} cached keys"
        )
    window = _binding_window(sliding_window, keys)
    seen = _causal_term(seq_len, keys, valid_keys.device, None).unsqueeze(0).unsqueeze(0)
    if window is not None:
        ordinal = valid_keys.cumsum(dim=-1)
        cutoff = ordinal[:, keys - seq_len :] - window
        seen = seen & (ordinal.unsqueeze(1) > cutoff.unsqueeze(-1)).unsqueeze(1)
    if group_ids is not None:
        seen = seen | same_group_mask(group_ids)
    mask = seen & valid_keys.unsqueeze(1).unsqueeze(1)
    return mask | ~mask.any(dim=-1, keepdim=True)


def _causal_term(
    seq_len: int, keys: int, device: torch.device, sliding_window: int | None
) -> torch.Tensor:
    """Bool ``(seq_len, keys)``: the keys each of the last ``seq_len`` positions sees causally.

    Row ``i`` is the query at position ``keys - seq_len + i``. It sees every key
    at or before that position, or with ``sliding_window`` only the last
    ``sliding_window`` of them, its own included.
    """
    offset = keys - seq_len
    causal = torch.ones(seq_len, keys, dtype=torch.bool, device=device).tril(diagonal=offset)
    if sliding_window is not None:
        causal = causal.triu(diagonal=offset + 1 - sliding_window)
    return causal


def same_group_mask(group_ids: torch.Tensor) -> torch.Tensor:
    """Dense ``same_nonnegative_group`` term, for the dense mask path.

    The counterpart of the group term inside ``build_doc_causal_block_mask``.

    Args:
        group_ids: Per-token group ids, shape ``(batch, seq_len)``; negative
            means no group.

    Returns:
        Bool tensor of shape ``(batch, 1, seq_len, seq_len)``, ``True`` where
        query and key share a group id and that id is nonnegative.
    """
    same = group_ids.unsqueeze(2) == group_ids.unsqueeze(1)
    return (same & (group_ids >= 0).unsqueeze(2)).unsqueeze(1)


def build_dense_attention_mask(
    *,
    batch: int,
    seq_len: int,
    device: torch.device,
    doc_ids: torch.Tensor | None = None,
    group_ids: torch.Tensor | None = None,
    key_padding_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor | None:
    """Dense boolean mask for ``F.scaled_dot_product_attention``.

    ``True`` means the query may attend to the key. Starts causal, within the
    sliding window when one is given, widens by the group term, then narrows by
    document isolation and key validity, so a group never reaches across a
    document and never revives an invalid key.

    A query row left with no reachable key -- the leading positions of an
    all-padded clip, say -- would softmax over all ``-inf`` and yield NaN, so
    such rows are unmasked instead. Their outputs are discarded downstream, by
    ``output_slice`` or by the clip's labels being all ``-100``.

    An explicit mask is not a FlashAttention-2 shape, so SDPA falls back to the
    mem-efficient or math kernel whenever one is returned. ``None`` keeps the
    ``is_causal`` fast path, which is why it is returned rather than an
    all-causal tensor.

    Shapes are not checked here: ``build_attention_mask`` validates the ids
    before it hands them on.

    Args:
        batch: Batch size of the residual stream.
        seq_len: Query and key length.
        device: Device to materialize the causal term on. Any ids passed must
            already be on it.
        doc_ids: Optional per-token document ids, shape ``(batch, seq_len)``.
        group_ids: Optional per-token group ids, shape ``(batch, seq_len)``;
            negative means no group.
        key_padding_mask: Optional per-key validity mask, shape
            ``(batch, seq_len)``; ``True`` = attend.
        sliding_window: Optional number of positions each query sees causally,
            its own included.

    Returns:
        Bool tensor of shape ``(batch, 1, seq_len, seq_len)``, or
        ``(1, 1, seq_len, seq_len)`` when only the window applies, or ``None``
        when every optional term is ``None`` and the mask would be plain causal.
    """
    if (
        doc_ids is None
        and group_ids is None
        and key_padding_mask is None
        and sliding_window is None
    ):
        return None
    causal = _causal_term(seq_len, seq_len, device, sliding_window)
    mask = causal.unsqueeze(0).unsqueeze(0)
    if group_ids is not None:
        mask = mask | same_group_mask(group_ids)
    if doc_ids is not None:
        mask = mask & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)).unsqueeze(1)
    if key_padding_mask is not None:
        mask = mask & key_padding_mask.unsqueeze(1).unsqueeze(1)
    return mask | ~mask.any(dim=-1, keepdim=True)


def build_doc_causal_block_mask(
    doc_ids: torch.Tensor | None,
    device: torch.device,
    group_ids: torch.Tensor | None = None,
    *,
    sliding_window: int | None = None,
    seq_len: int | None = None,
) -> BlockMask:
    """Block-diagonal causal mask: q attends to k iff same document and k <= q.

    ``group_ids`` widens causality within caller-defined spans:
    ``visible(q, k) = same_document AND (k <= q OR same_nonnegative_group)``.
    Tokens with a negative group id stay purely causal, and document isolation
    always dominates, so a group id reused across documents never joins them.
    Without ``doc_ids`` the document term is dropped and each row is one
    document. ``sliding_window`` narrows ``k <= q`` to ``0 <= q - k < W``, and
    the blocks outside that band are skipped; without any ids the mask is the
    band alone, the same for every row, and broadcasts over the batch.

    Built once per forward and shared by every layer. ``H=None`` broadcasts the
    mask over heads, which is what lets grouped-query attention pass
    ``enable_gqa=True`` instead of materializing repeated K/V heads, and what
    keeps the mask correct under tensor parallelism, where each rank holds only
    a shard of the heads.

    ``seq_len`` must be at least ``FLEX_BLOCK_SIZE``: below it an Inductor-compiled
    model silently leaks attention across document boundaries, so
    ``JobConfig.validate`` rejects that configuration outright. This kernel is not
    the culprit -- it is exact at those lengths, as is the same model under
    ``backend="eager"`` or ``"aot_eager"``; only Inductor codegen diverges.

    Args:
        doc_ids: Optional per-token document ids, shape ``(batch, seq_len)``;
            ``None`` treats each row as one document.
        device: Device on which to materialize the ``BlockMask``.
        group_ids: Optional per-token bidirectional-visibility group ids,
            shape ``(batch, seq_len)``; negative means no group. ``None``
            keeps the mask exactly causal-within-document. Ids are compared
            at full int64 width, unlike ``doc_ids``, so any caller-defined id
            is usable.
        sliding_window: Optional number of positions each query sees causally,
            its own included.
        seq_len: Query and key length of a mask built from ``sliding_window``
            alone; with ids it is read from them.

    Returns:
        A ``BlockMask`` over ``(batch, seq_len, seq_len)``, head-broadcast, or
        over ``(1, seq_len, seq_len)`` for a window alone.

    Raises:
        ValueError: If neither ``doc_ids`` nor ``group_ids`` is given, unless
            ``sliding_window`` and ``seq_len`` both are.
    """
    return _build_doc_causal_block_mask(doc_ids, device, group_ids, sliding_window, seq_len)  # type: ignore[reportCallIssue]


@torch._dynamo.disable
def _build_doc_causal_block_mask(
    doc_ids: torch.Tensor | None,
    device: torch.device,
    group_ids: torch.Tensor | None = None,
    sliding_window: int | None = None,
    seq_len: int | None = None,
) -> BlockMask:
    """``build_doc_causal_block_mask`` body, hidden from Dynamo.

    ``create_block_mask`` is not meant to be traced by an enclosing
    ``torch.compile``. Disabling here costs one graph break at the top of the
    model forward -- not one per layer, and not one per attention call. The
    public wrapper above exists so callers (and pyright) see a real signature;
    ``torch._dynamo.disable`` erases the one it wraps.
    """
    ids = doc_ids if doc_ids is not None else group_ids
    if ids is not None:
        batch, seq_len = ids.shape
    elif sliding_window is not None and seq_len is not None:
        batch = None
    else:
        raise ValueError(
            "build_doc_causal_block_mask needs doc_ids or group_ids, or a sliding_window "
            "with its seq_len"
        )
    mask_mod = _visibility_mask_mod(
        None if doc_ids is None else doc_ids.to(device=device, dtype=torch.int32),
        None if group_ids is None else group_ids.to(device=device),
        sliding_window,
    )
    builder = _CREATE_BLOCK_MASK_COMPILED if device.type == "cuda" else create_block_mask
    return builder(mask_mod, B=batch, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)


def _visibility_mask_mod(
    docs: torch.Tensor | None, groups: torch.Tensor | None, window: int | None = None
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """The visibility predicate as a FlexAttention ``mask_mod``, with only the terms given.

    Args:
        docs: Per-token document ids on the mask's device, or ``None`` for one
            document per row.
        groups: Per-token group ids on the mask's device, or ``None`` for no
            groups.
        window: Sliding window that narrows the causal term to ``q - k <
            window``, or ``None`` for none. At least one of the three is given.

    Returns:
        ``mask_mod(b, h, q_idx, kv_idx)``, ``True`` where the query may attend
        to the key.
    """

    def visible(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        seen = kv_idx <= q_idx
        if window is not None:
            seen = seen & (q_idx - kv_idx < window)
        if groups is not None:
            g_q = groups[b, q_idx]
            seen = seen | ((g_q >= 0) & (g_q == groups[b, kv_idx]))
        if docs is not None:
            seen = seen & (docs[b, q_idx] == docs[b, kv_idx])
        return seen

    return visible
