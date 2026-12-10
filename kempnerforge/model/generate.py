"""Autoregressive text generation with KV-cache.

Supports greedy decoding, top-k, top-p (nucleus) sampling, and temperature
scaling. Designed for single-GPU research/debug use, not production serving.
"""

from __future__ import annotations

import torch

from kempnerforge.model.attention import KVCache, SlidingWindowKVCache
from kempnerforge.model.transformer import Transformer


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Sample next token from logits.

    Applies temperature scaling, top-k filtering, and nucleus (top-p) sampling
    in that order. Can be called independently for custom generation loops.

    Args:
        logits: (batch, vocab_size) unnormalized log-probabilities.
        temperature: Sampling temperature. 0 = greedy.
        top_k: Keep only top-k tokens. 0 = no filtering.
        top_p: Nucleus sampling threshold. 1.0 = no filtering.

    Returns:
        Token ids, shape (batch,).
    """
    if temperature == 0:
        return logits.argmax(dim=-1)

    logits = logits / temperature

    if top_k > 0:
        top_k = min(top_k, logits.shape[-1])
        threshold = logits.topk(top_k, dim=-1).values[:, -1:]
        logits = logits.where(logits >= threshold, torch.full_like(logits, float("-inf")))

    if top_p < 1.0:
        sorted_logits, sorted_indices = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(dim=-1)
        cumulative_probs = probs.cumsum(dim=-1)
        mask = (cumulative_probs - probs) >= top_p
        sorted_logits[mask] = float("-inf")
        logits = torch.zeros_like(logits).scatter_(1, sorted_indices, sorted_logits)

    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@torch.no_grad()
def generate(
    model: Transformer,
    prompt_tokens: torch.Tensor,
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    window_cache: bool = False,
) -> torch.Tensor:
    """Generate tokens autoregressively with KV-cache.

    Args:
        model: Transformer model with both its token embedding and output head
            (set to eval mode during generation).
        prompt_tokens: Input token ids, shape (batch, prompt_len).
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature. 0 = greedy decoding.
        top_k: Top-k filtering. 0 = disabled.
        top_p: Nucleus sampling threshold. 1.0 = disabled.
        eos_token_id: Stop when all sequences produce this token.
        window_cache: Decode a model with ``model.sliding_window`` against a
            ``SlidingWindowKVCache`` of ``sliding_window`` slots per layer
            instead of a ``KVCache`` of ``prompt_len + max_new_tokens``
            positions, whenever that is the smaller one. Gives the same logits
            to float tolerance. ``False`` (default) keeps the full cache.

    Returns:
        Full sequence (prompt + generated), shape (batch, total_len).

    Raises:
        ValueError: If the model lacks its token embedding or output head,
            ``window_cache`` is set without ``model.sliding_window``, or the
            prompt and ``max_new_tokens`` exceed ``model.max_seq_len``.
    """
    omitted = [
        name
        for name, module in (
            ("token_embedding", model.token_embedding),
            ("output_head", model.output_head),
        )
        if module is None
    ]
    if omitted:
        knobs = ", ".join(f"include_{name}=True" for name in omitted)
        raise ValueError(
            "generate() needs both the token embedding and the output head, but the model "
            f"was built without: {', '.join(omitted)}; rebuild it with {knobs}"
        )
    window = model.config.sliding_window
    if window_cache and window is None:
        raise ValueError(
            "window_cache=True keeps only the keys a sliding window sees, but "
            "model.sliding_window is not set; leave window_cache off for this model"
        )

    was_training = model.training
    model.eval()

    device = prompt_tokens.device
    batch_size, prompt_len = prompt_tokens.shape
    total_len = prompt_len + max_new_tokens
    config = model.config

    if total_len > config.max_seq_len:
        raise ValueError(
            f"prompt ({prompt_len}) + max_new_tokens ({max_new_tokens}) = {total_len} "
            f"exceeds model max_seq_len ({config.max_seq_len})"
        )

    dtype = next(model.parameters()).dtype
    n_kv_heads = config.n_kv_heads or config.n_heads

    kv_caches: list[KVCache] | list[SlidingWindowKVCache]
    if window_cache and window is not None and window < total_len:
        kv_caches = [
            SlidingWindowKVCache(batch_size, window, n_kv_heads, config.head_dim, dtype, device)
            for _ in range(config.n_layers)
        ]
    else:
        kv_caches = [
            KVCache(batch_size, total_len, n_kv_heads, config.head_dim, dtype, device)
            for _ in range(config.n_layers)
        ]

    logits = model(prompt_tokens, kv_caches=kv_caches)
    next_logits = logits[:, -1, :]

    generated = []
    done = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        next_token = sample(next_logits, temperature, top_k, top_p)
        generated.append(next_token)

        if eos_token_id is not None:
            done = done | (next_token == eos_token_id)
            if done.all():
                break

        next_logits = model(next_token.unsqueeze(1), kv_caches=kv_caches)[:, -1, :]

    if was_training:
        model.train()

    if generated:
        return torch.cat([prompt_tokens, torch.stack(generated, dim=1)], dim=1)
    return prompt_tokens
