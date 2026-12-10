"""A KV cache of ``W`` slots for decoding a model with ``model.sliding_window = W``.

``SlidingWindowKVCache`` holds only the last ``W`` keys an appended token can see, so
decoding against it must give the logits decoding against ``KVCache`` gives, at every
query that sees a key. FlexAttention has no CPU backward, so every flex check here is
forward-only.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from kempnerforge.config.schema import ModelConfig
from kempnerforge.model import attention as attention_module
from kempnerforge.model.attention import Attention, KVCache, SlidingWindowKVCache
from kempnerforge.model.masking import build_dense_attention_mask
from kempnerforge.model.position import precompute_rope_frequencies
from kempnerforge.model.transformer import Transformer

CPU = torch.device("cpu")
GAPS = ["01101110011101", "11110011111001"]


def _model(
    window: int | None, backend: str = "sdpa", max_seq_len: int = 32, n_layers: int = 2
) -> Transformer:
    """A small text model; every call with the same shapes draws the same weights."""
    torch.manual_seed(0)
    config = ModelConfig(
        dim=64,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=64,
        max_seq_len=max_seq_len,
        attention_backend=backend,
        sliding_window=window,
    )
    return Transformer(config).eval()


def _tokens(batch: int, seq_len: int, seed: int = 0) -> torch.Tensor:
    return torch.randint(0, 64, (batch, seq_len), generator=torch.Generator().manual_seed(seed))


def _full(model: Transformer, batch: int) -> list[KVCache]:
    config = model.config
    return [
        KVCache(batch, config.max_seq_len, 2, config.head_dim, torch.float32, CPU)
        for _ in model.layers
    ]


def _slots(model: Transformer, batch: int, window: int | None = None) -> list[SlidingWindowKVCache]:
    config = model.config
    slots = window or config.sliding_window
    assert slots is not None
    return [
        SlidingWindowKVCache(batch, slots, 2, config.head_dim, torch.float32, CPU)
        for _ in model.layers
    ]


def _bits(rows: list[str]) -> torch.Tensor:
    return torch.tensor([[bit == "1" for bit in row] for row in rows])


def _decode(
    model: Transformer,
    tokens: torch.Tensor,
    chunks: tuple[int, ...],
    caches: list[KVCache] | list[SlidingWindowKVCache],
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Logits of ``tokens`` appended in ``chunks``, each given ``valid_keys`` up to its end."""
    parts, end = [], 0
    with torch.no_grad():
        for length in chunks:
            keys = {} if valid is None else {"valid_keys": valid[:, : end + length]}
            parts.append(model(tokens[:, end : end + length], kv_caches=caches, **keys))
            end += length
    return torch.cat(parts, dim=1)


def _held(caches: list[SlidingWindowKVCache]) -> list[list[int]]:
    return caches[0].positions.tolist()


class TestDecodingMatchesTheFullCache:
    """Decoding against ``W`` slots gives the full cache's logits wherever a query sees a key."""

    @pytest.mark.parametrize("keys", ["every_key", "valid_keys", "gaps"])
    @pytest.mark.parametrize(
        "chunks",
        [(2,) + (1,) * 12, (9,) + (1,) * 5, (3, 2, 5, 4), (1,) * 14],
        ids=["short_prompt", "long_prompt", "chunks", "steps"],
    )
    @pytest.mark.parametrize("window", [1, 4])
    @pytest.mark.parametrize(
        ("backend", "capture"),
        [("sdpa", False), ("sdpa", True), ("flex", False)],
        ids=["sdpa", "sdpa_capture", "flex"],
    )
    def test_logits_match_the_full_cache(self, backend, capture, window, chunks, keys):
        """Prompts shorter and longer than the window, chunked or not, with gaps or not.

        A query with no valid key up to it has its row unmasked, as every mask builder
        unmasks such rows, so it attends to whatever keys its cache returns; its output
        is discarded and is not compared.
        """
        model = _model(window, backend)
        for layer in model.layers.values():
            layer.attention.capture_attention_weights = capture
        tokens = _tokens(2, 14)
        valid = {
            "every_key": None,
            "valid_keys": torch.ones(2, 14, dtype=torch.bool),
            "gaps": _bits(GAPS),
        }[keys]
        slots = _slots(model, 2)
        full = _decode(model, tokens, chunks, _full(model, 2), valid)
        windowed = _decode(model, tokens, chunks, slots, valid)
        seen = torch.ones(2, 14, dtype=torch.bool) if valid is None else valid.cumsum(1) > 0
        torch.testing.assert_close(windowed[seen], full[seen], rtol=1e-5, atol=1e-5)
        assert all(cache.k.shape == cache.v.shape == (2, 2, window, 16) for cache in slots)
        unwindowed = _decode(_model(None, backend), tokens, chunks, _full(model, 2), valid)
        assert not torch.allclose(full[seen], unwindowed[seen], rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    @pytest.mark.parametrize("window", [3, 6])
    @pytest.mark.parametrize("side", ["right", "left"])
    def test_padded_rows_of_different_lengths_and_a_dropped_row(self, side, window, backend):
        """Prompts of 10, 2 and 7 tokens padded to 10, then 6 decoding steps.

        ``valid_keys`` skips the padding and ``position_ids`` continue each row's own
        positions. After 3 steps the 2-token row is dropped from both caches
        (``keep_rows``), as a decode loop drops a finished row.
        """
        model = _model(window, backend)
        width, steps, lengths = 10, 6, [10, 2, 7]
        rows = [_tokens(1, n + steps, seed=10 + i)[0] for i, n in enumerate(lengths)]
        prompt = torch.zeros(3, width, dtype=torch.long)
        valid = torch.ones(3, width, dtype=torch.bool)
        positions = torch.arange(width).repeat(3, 1)
        for i, n in enumerate(lengths):
            pad = width - n
            if side == "right":
                prompt[i, :n] = rows[i][:n]
                valid[i, n:] = False
            else:
                prompt[i, pad:] = rows[i][:n]
                valid[i, :pad] = False
                positions[i] = (torch.arange(width) - pad).clamp(min=0)
        full, slots = _full(model, 3), _slots(model, 3)
        alive = torch.arange(3)
        with torch.no_grad():
            expected = model(prompt, kv_caches=full, valid_keys=valid, position_ids=positions)
            logits = model(prompt, kv_caches=slots, valid_keys=valid, position_ids=positions)
            torch.testing.assert_close(logits[valid], expected[valid], rtol=1e-5, atol=1e-5)
            for step in range(steps):
                if step == 3:
                    alive = torch.tensor([0, 2])
                    for cache in [*full, *slots]:
                        cache.keep_rows(torch.tensor([0, 2]))
                    valid = valid[[0, 2]]
                valid = torch.cat([valid, torch.ones(len(alive), 1, dtype=torch.bool)], dim=1)
                token = torch.stack([rows[i][lengths[i] + step] for i in alive.tolist()])
                position = torch.tensor([[lengths[i] + step] for i in alive.tolist()])
                keys = {"valid_keys": valid, "position_ids": position}
                expected = model(token.unsqueeze(1), kv_caches=full, **keys)
                logits = model(token.unsqueeze(1), kv_caches=slots, **keys)
                torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)
        assert all(cache.k.shape == (2, 2, window, 16) for cache in slots)

    def test_a_flex_prefill_of_a_full_block_runs_flex_attention_then_decodes(self, monkeypatch):
        """At W = 16 a 130-token prefill runs FlexAttention into empty slots, then decodes."""
        flex_calls: list[bool] = []
        real_flex = attention_module.flex_attention_fn

        def record_flex(compiled: bool):
            flex_calls.append(compiled)
            return real_flex(compiled)

        model = _model(16, "flex", max_seq_len=160)
        tokens = _tokens(2, 133, seed=6)
        chunks = (130, 1, 1, 1)
        full = _decode(model, tokens, chunks, _full(model, 2))
        monkeypatch.setattr(attention_module, "flex_attention_fn", record_flex)
        slots = _slots(model, 2)
        windowed = _decode(model, tokens, chunks, slots)
        assert flex_calls == [False, False]
        torch.testing.assert_close(windowed, full, rtol=1e-5, atol=1e-5)
        assert _held(slots) == [list(range(117, 133))] * 2

    def test_a_long_chunk_at_a_window_of_one_runs_flex_attention_on_a_filled_cache(
        self, monkeypatch
    ):
        """At W = 1 no earlier key is held, so a 130-token chunk on a filled cache runs flex."""
        flex_calls: list[bool] = []
        real_flex = attention_module.flex_attention_fn

        def record_flex(compiled: bool):
            flex_calls.append(compiled)
            return real_flex(compiled)

        model = _model(1, "flex", max_seq_len=300)
        tokens = _tokens(1, 261, seed=8)
        chunks = (130, 130, 1)
        full = _decode(model, tokens, chunks, _full(model, 1))
        monkeypatch.setattr(attention_module, "flex_attention_fn", record_flex)
        windowed = _decode(model, tokens, chunks, _slots(model, 1))
        assert flex_calls == [False] * 4
        torch.testing.assert_close(windowed, full, rtol=1e-5, atol=1e-5)


class TestSlots:
    """Each layer holds ``W`` slots: the last ``W`` keys kept, oldest first."""

    def test_the_cache_holds_the_last_w_keys_in_w_slots(self):
        """Through a 12-token decode at W = 4, the slots hold the full cache's last keys."""
        model = _model(4)
        tokens = _tokens(2, 12, seed=1)
        full, slots = _full(model, 2), _slots(model, 2)
        with torch.no_grad():
            for end in range(1, 13):
                for caches in (full, slots):
                    model(tokens[:, end - 1 : end], kv_caches=caches)
                held = list(range(max(0, end - 4), end))
                assert _held(slots) == [[-1] * (4 - len(held)) + held] * 2
                for layer, cache in zip(full, slots, strict=True):
                    assert cache.k.shape == cache.v.shape == (2, 2, 4, 16)
                    assert cache.seq_len == layer.seq_len == end
                    torch.testing.assert_close(cache.k[:, :, 4 - len(held) :], layer.k[:, :, held])
                    torch.testing.assert_close(cache.v[:, :, 4 - len(held) :], layer.v[:, :, held])

    def test_a_row_holds_the_last_w_keys_valid_keys_kept(self):
        model = _model(4)
        slots = _slots(model, 2)
        valid = _bits(GAPS)
        _decode(model, _tokens(2, 14, seed=2), (5, 1, 8), slots, valid)
        kept = [[k for k in range(14) if row[k] == "1"][-4:] for row in GAPS]
        assert _held(slots) == kept
        assert slots[0].seq_len == 14

    def test_a_prompt_shorter_than_the_window_leaves_empty_slots_first(self):
        model = _model(6)
        slots = _slots(model, 1)
        _decode(model, _tokens(1, 4, seed=3), (4,), slots)
        assert _held(slots) == [[-1, -1, 0, 1, 2, 3]]

    def test_a_forward_with_autograd_gives_the_full_caches_gradients(self):
        """Without ``torch.no_grad`` the slots stay in the graph, as a ``KVCache``'s keys do."""
        model = _model(4)
        tokens = _tokens(1, 9, seed=7)
        grads = []
        for caches in (_full(model, 1), _slots(model, 1)):
            model.zero_grad()
            logits = [model(tokens[:, a:b], kv_caches=caches) for a, b in ((0, 6), (6, 7), (7, 9))]
            torch.cat(logits, dim=1).sum().backward()
            grads.append([param.grad.clone() for param in model.parameters()])
        for windowed, full in zip(grads[1], grads[0], strict=True):
            torch.testing.assert_close(windowed, full, rtol=1e-5, atol=1e-5)

    def test_decoding_past_the_window_passes_sdpa_no_mask(self, monkeypatch):
        """One appended token sees exactly the keys the slots return, at most ``W``, so no step
        builds a mask, where every step of the full cache past the window does."""
        calls: list[tuple[bool, int]] = []
        real = F.scaled_dot_product_attention

        def record(q, k, v, **kwargs):
            calls.append((kwargs.get("attn_mask") is not None, k.shape[2]))
            return real(q, k, v, **kwargs)

        model = _model(4, n_layers=1)
        tokens = _tokens(1, 9, seed=4)
        monkeypatch.setattr(F, "scaled_dot_product_attention", record)
        seen = {}
        for name, caches in (("full", _full(model, 1)), ("slots", _slots(model, 1))):
            calls.clear()
            _decode(model, tokens, (2,) + (1,) * 7, caches)
            seen[name] = list(calls)
        assert seen["slots"] == [(False, 2), (False, 3), (False, 4)] + [(False, 4)] * 5
        assert seen["full"] == [(False, 2), (False, 3), (False, 4)] + [
            (True, keys) for keys in range(5, 10)
        ]


class TestRefusals:
    def test_a_model_without_a_window_refuses_window_caches(self):
        model = _model(None)
        with pytest.raises(ValueError, match="model.sliding_window is not set"):
            _decode(model, _tokens(1, 4), (4,), _slots(model, 1, window=4))

    @pytest.mark.parametrize("caches", ["other_window", "mixed"])
    def test_every_layer_needs_a_cache_of_the_models_window(self, caches):
        model = _model(4)
        given = (
            _slots(model, 1, window=3)
            if caches == "other_window"
            else [_slots(model, 1)[0], _full(model, 1)[0]]
        )
        with pytest.raises(ValueError, match="one SlidingWindowKVCache of model.sliding_window"):
            _decode(model, _tokens(1, 4), (4,), given)

    def test_every_layer_must_have_appended_the_same_keys(self):
        """A forward that raised partway can leave a layer a token ahead; the next is refused."""
        model = _model(4)
        slots = _slots(model, 1)
        tokens = _tokens(1, 9)
        with torch.no_grad():
            model(tokens[:, :8], kv_caches=slots)
            slots[0].update(torch.randn(1, 2, 1, 16), torch.randn(1, 2, 1, 16))
            held = [cache.positions.tolist() for cache in slots]
            with pytest.raises(ValueError, match=r"different fill levels \[8, 9\]"):
                model(tokens[:, 8:9], kv_caches=slots)
        assert [cache.seq_len for cache in slots] == [9, 8]
        assert [cache.positions.tolist() for cache in slots] == held

    @pytest.mark.parametrize(
        ("prefill", "later", "refused"),
        [
            (None, "111111110011", True),
            ("1111110011", None, True),
            ("1111111111", "111111101111", True),
            ("1111111111", "011111111111", False),
            ("1111110011", "111111001111", False),
        ],
        ids=[
            "padding_kept_then_skipped",
            "skipped_then_none",
            "a_held_key_skipped_later",
            "a_key_past_the_window_skipped_later",
            "the_same_keys",
        ],
    )
    def test_valid_keys_must_keep_the_earlier_keys_the_cache_holds(self, prefill, later, refused):
        """At W = 4, a 10-token prefill then two tokens: the slots hold the last 4 kept keys.

        A later forward whose ``valid_keys`` keeps another set of earlier keys among its
        last 4 would need a key the slots dropped, so it is refused before any cache
        changes; a forward without ``valid_keys`` keeps every earlier key. One that
        changes only keys older than that sees the same keys either way, so it runs and
        matches the full cache.
        """
        model = _model(4)
        tokens = _tokens(1, 12, seed=5)
        full, slots = _full(model, 1), _slots(model, 1)
        first = {} if prefill is None else {"valid_keys": _bits([prefill])}
        with torch.no_grad():
            for caches in (full, slots):
                model(tokens[:, :10], kv_caches=caches, **first)
        keys = {} if later is None else {"valid_keys": _bits([later])}
        held = _held(slots)
        with torch.no_grad():
            if refused:
                with pytest.raises(ValueError, match="valid_keys keeps other keys of earlier"):
                    model(tokens[:, 10:], kv_caches=slots, **keys)
                assert slots[0].seq_len == 10 and _held(slots) == held
            else:
                expected = model(tokens[:, 10:], kv_caches=full, **keys)
                torch.testing.assert_close(model(tokens[:, 10:], kv_caches=slots, **keys), expected)

    def test_a_layer_on_its_own_needs_the_window_mask_past_the_window(self):
        """Without a mask a layer cannot narrow attention to the window, so an append that
        returns more keys than the window is refused before the cache changes."""
        torch.manual_seed(0)
        attn = Attention(dim=64, n_heads=4, n_kv_heads=2)
        cos, sin = precompute_rope_frequencies(16, 16)
        cache = SlidingWindowKVCache(1, 2, 2, 16, torch.float32, CPU)
        x = torch.randn(1, 4, 64, generator=torch.Generator().manual_seed(0))
        band = build_dense_attention_mask(batch=1, seq_len=3, device=CPU, sliding_window=2)
        with torch.no_grad():
            expected = attn(x[:, :3], cos[:3], sin[:3], attn_mask=band)
            attn(x[:, :2], cos[:2], sin[:2], kv_cache=cache)
            with pytest.raises(ValueError, match="needs the window's attn_mask"):
                attn(x[:, 2:4], cos[2:4], sin[2:4], kv_cache=cache)
            assert cache.seq_len == 2
            step = attn(x[:, 2:3], cos[2:3], sin[2:3], kv_cache=cache)
        torch.testing.assert_close(step, expected[:, 2:], rtol=1e-5, atol=1e-5)
        assert cache.positions.tolist() == [[1, 2]]

    def test_a_window_below_one_slot_is_refused(self):
        with pytest.raises(ValueError, match="sliding_window must be a positive int"):
            SlidingWindowKVCache(1, 0, 2, 16, torch.float32, CPU)
