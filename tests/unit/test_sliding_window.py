"""Sliding-window attention: the config field, the masks, the model, the pipeline stage and MFU.

``model.sliding_window = W`` lets each token attend to the last ``W`` positions, its own
included. FlexAttention has no CPU backward, so every flex check here is forward-only.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_mask

from kempnerforge.config import JobConfig, ModelConfig, load_config
from kempnerforge.config.model import FLEX_BLOCK_SIZE, MoEConfig
from kempnerforge.config.schema import AdapterConfig, TrainConfig, VisionEncoderConfig, VLMConfig
from kempnerforge.config.vlm import MoMaConfig, MoTConfig
from kempnerforge.distributed import pipeline_parallel
from kempnerforge.distributed.pipeline_parallel import build_stage_module
from kempnerforge.metrics.mfu import estimate_model_flops_per_token
from kempnerforge.model import attention as attention_module
from kempnerforge.model import transformer as transformer_module
from kempnerforge.model.attention import KVCache
from kempnerforge.model.masking import (
    build_attention_mask,
    build_cached_attention_mask,
    build_dense_attention_mask,
)
from kempnerforge.model.modality import ModalityContext
from kempnerforge.model.transformer import Transformer

CPU = torch.device("cpu")


def window_oracle(
    seq_len: int,
    window: int,
    doc_ids: list[int] | None = None,
    group_ids: list[int] | None = None,
    key_padding: list[bool] | None = None,
) -> torch.Tensor:
    """The windowed predicate, pair by pair in plain Python.

    ``visible(q, k) = same_document AND ((k <= q AND q - k < W) OR same_nonnegative_group)
    AND valid_key(k)``, then a query row left with nothing visible is unmasked.
    """
    rows = []
    for q in range(seq_len):
        row = []
        for k in range(seq_len):
            same_doc = doc_ids is None or doc_ids[q] == doc_ids[k]
            causal = k <= q and q - k < window
            same_group = (
                group_ids is not None and group_ids[q] >= 0 and group_ids[q] == group_ids[k]
            )
            valid = key_padding is None or key_padding[k]
            row.append(same_doc and (causal or same_group) and valid)
        rows.append(row if any(row) else [True] * seq_len)
    return torch.tensor(rows, dtype=torch.bool)


def cached_window_oracle(
    window: int, valid: list[bool], appended: int, group_ids: list[int] | None = None
) -> torch.Tensor:
    """The rows of the last ``appended`` positions, each seeing the last ``W`` valid keys up to it.

    The window counts valid keys, not positions, so a skipped key uses none of it. With
    ``group_ids``, over an empty cache, a query also sees the valid keys of its nonnegative
    group at any distance. A query row left with nothing visible is unmasked.
    """
    keys = len(valid)
    rows = []
    for q in range(keys - appended, keys):
        seen = set([k for k in range(q + 1) if valid[k]][-window:])
        if group_ids is not None and group_ids[q] >= 0:
            seen |= {k for k in range(keys) if valid[k] and group_ids[k] == group_ids[q]}
        row = [k in seen for k in range(keys)]
        rows.append(row if any(row) else [True] * keys)
    return torch.tensor(rows, dtype=torch.bool)


def _from_visible(visible: list[set[int]]) -> torch.Tensor:
    return torch.tensor([[k in keys for k in range(len(visible))] for keys in visible])


def _long(values: list[int] | None) -> torch.Tensor | None:
    return None if values is None else torch.tensor([values], dtype=torch.long)


def _bool(values: list[bool] | None) -> torch.Tensor | None:
    return None if values is None else torch.tensor([values], dtype=torch.bool)


def _elementwise(mask: torch.Tensor | BlockMask, batch: int, seq_len: int) -> torch.Tensor:
    """Either backend's mask as a dense ``(batch, seq_len, seq_len)`` bool tensor."""
    if isinstance(mask, BlockMask):
        dense = create_mask(mask.mask_mod, B=batch, H=1, Q_LEN=seq_len, KV_LEN=seq_len, device=CPU)
        return dense[:, 0]
    return mask[:, 0].expand(batch, seq_len, seq_len)


def _model(
    window: int | None,
    backend: str = "sdpa",
    n_layers: int = 2,
    n_kv_heads: int | None = None,
    max_seq_len: int = 32,
) -> Transformer:
    """A small text model; every call with the same shapes draws the same weights."""
    torch.manual_seed(0)
    config = ModelConfig(
        dim=64,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        vocab_size=64,
        max_seq_len=max_seq_len,
        attention_backend=backend,
        sliding_window=window,
    )
    return Transformer(config).eval()


def _tokens(batch: int, seq_len: int, seed: int = 0) -> torch.Tensor:
    return torch.randint(0, 64, (batch, seq_len), generator=torch.Generator().manual_seed(seed))


def _capture(model: Transformer) -> None:
    for layer in model.layers.values():
        layer.attention.capture_attention_weights = True


def _weights(model: Transformer) -> list[torch.Tensor]:
    return [layer.attention.last_attention_weights for layer in model.layers.values()]


class TestConfig:
    """``model.sliding_window`` is an optional positive int, refused where it cannot apply."""

    def test_defaults_to_full_causal_attention(self):
        assert ModelConfig().sliding_window is None

    def test_accepts_a_positive_window(self):
        assert ModelConfig(sliding_window=4096).sliding_window == 4096

    @pytest.mark.parametrize("bad", [0, -8, True, 2.5, "8"])
    def test_refuses_anything_but_a_positive_int(self, bad):
        with pytest.raises(ValueError, match="sliding_window must be a positive int"):
            ModelConfig(sliding_window=bad)

    def test_loads_from_toml_and_a_cli_override(self, tmp_path: Path):
        path = tmp_path / "c.toml"
        path.write_text("[model]\nsliding_window = 256\n")
        assert load_config(str(path), cli_args=[]).model.sliding_window == 256
        overridden = load_config(str(path), cli_args=["--model.sliding_window=128"])
        assert overridden.model.sliding_window == 128

    def test_a_text_run_takes_a_window(self):
        job = JobConfig(
            model=ModelConfig(max_seq_len=1024, sliding_window=64),
            train=TrainConfig(seq_len=512),
        )
        job.validate(world_size=1)

    @staticmethod
    def _vlm_job(arch: str, **model) -> JobConfig:
        return JobConfig(
            model=ModelConfig(max_seq_len=1024, **model),
            train=TrainConfig(seq_len=512),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
            vlm=VLMConfig.for_arch(arch, max_text_len=64),
        )

    @pytest.mark.parametrize("arch", ["joint_decoder", "cross_attention", "mot", "moma"])
    def test_a_vlm_run_is_refused_and_told_why(self, arch):
        """Cross-Attention keeps the image out of the residual stream, so its reason differs."""
        with pytest.raises(ValueError) as caught:
            self._vlm_job(arch, sliding_window=64)
        message = str(caught.value)
        assert f"model.sliding_window = 64 is not supported with [vlm] (vlm.arch='{arch}')" in (
            message
        )
        in_residual = "text more than 64 positions past them would no longer see the image"
        out_of_residual = (
            "Cross-Attention keeps the image tokens out of the residual stream, so the window "
            "would narrow only its text self-attention, which is untested."
        )
        reasons = (in_residual in message, out_of_residual in message)
        assert reasons == ((False, True) if arch == "cross_attention" else (True, False))

    def test_validate_refuses_a_window_set_after_the_build(self):
        job = self._vlm_job("joint_decoder")
        job.model.sliding_window = 64
        with pytest.raises(ValueError, match=r"is not supported with \[vlm\]"):
            job.validate(world_size=1)

    @pytest.mark.parametrize(("attention_backend", "refused"), [("sdpa", True), ("flex", False)])
    def test_flash_attention_is_refused_where_the_window_is_a_dense_mask(
        self, attention_backend, refused
    ):
        """Under flex the window is a block mask, which the flash setting never sees."""

        def job(sdpa_backend: str, window: int | None = 64) -> JobConfig:
            return JobConfig(
                model=ModelConfig(
                    max_seq_len=1024,
                    sdpa_backend=sdpa_backend,
                    attention_backend=attention_backend,
                    sliding_window=window,
                ),
                train=TrainConfig(seq_len=512),
            )

        if refused:
            match = "sdpa_backend='flash' is not supported with model.sliding_window = 64"
            with pytest.raises(ValueError, match=match):
                job("flash").check_flash_attention_masks()
        else:
            job("flash").check_flash_attention_masks()
        job("auto").check_flash_attention_masks()
        job("flash", window=None).check_flash_attention_masks()

    @pytest.mark.parametrize(("window", "refused"), [(1023, True), (1024, False), (4096, False)])
    def test_flash_attention_is_kept_where_the_window_never_binds(self, window, refused):
        """A window of at least ``model.max_seq_len`` covers every key, so no mask is built."""
        job = JobConfig(
            model=ModelConfig(max_seq_len=1024, sdpa_backend="flash", sliding_window=window),
            train=TrainConfig(seq_len=512),
        )
        if refused:
            with pytest.raises(ValueError, match=f"model.sliding_window = {window} under"):
                job.check_flash_attention_masks()
        else:
            job.check_flash_attention_masks()

    def test_mot_refuses_a_window_when_it_is_built(self):
        config = ModelConfig(
            dim=64, n_layers=1, n_heads=4, vocab_size=64, max_seq_len=16, sliding_window=4
        )
        with pytest.raises(ValueError, match="model.sliding_window = 4 is not supported for MoT"):
            Transformer(config, vlm_config=MoTConfig(max_text_len=8), num_image_tokens=4)


class TestSdpaWarning:
    """Under sdpa the window is a dense mask, so the config says what that costs.

    ``kempnerforge.metrics.logger._configure_root`` stops the ``kempnerforge`` logger
    from propagating to the root, where caplog listens; each test turns propagation
    back on and restores it after.
    """

    def setup_method(self):
        self._kf_logger = logging.getLogger("kempnerforge")
        self._old_propagate = self._kf_logger.propagate
        self._kf_logger.propagate = True

    def teardown_method(self):
        self._kf_logger.propagate = self._old_propagate

    @staticmethod
    def _messages(caplog, **overrides) -> list[str]:
        with caplog.at_level(logging.WARNING, logger="kempnerforge.config.model"):
            ModelConfig(**overrides)
        return [r.getMessage() for r in caplog.records if r.name == "kempnerforge.config.model"]

    @pytest.mark.parametrize("window", [64, 2047])
    def test_sdpa_warns_once_that_the_mask_is_dense_and_points_to_flex(self, caplog, window):
        """The default ``max_seq_len`` is 2048, so both windows bind on a long enough forward."""
        messages = self._messages(caplog, sliding_window=window)
        assert len(messages) == 1
        assert f"model.sliding_window = {window} with attention_backend='sdpa'" in messages[0]
        assert "O(seq_len^2) memory" in messages[0]
        assert "FlashAttention kernel" in messages[0]
        assert "attention_backend='flex'" in messages[0]

    @pytest.mark.parametrize(
        "overrides",
        [
            {"sliding_window": 64, "attention_backend": "flex"},
            {},
            {"sliding_window": 2048},
            {"sliding_window": 512, "max_seq_len": 512},
            {"sliding_window": 8192},
        ],
        ids=["flex", "no_window", "max_seq_len", "small_model", "past_max_seq_len"],
    )
    def test_silent_without_a_dense_window(self, caplog, overrides):
        """A window of at least ``max_seq_len`` never binds, so it builds no mask."""
        assert self._messages(caplog, **overrides) == []


DOCS = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
GROUPS = [3, 3, 3, -1, 5, -1, 5, -1, -1, 3]
PADDING = [True, False, True, True, True, False, True, True, True, True]
RIGHT_PADDED = [True] * 6 + [False] * 3 + [True]


class TestWindowMask:
    """The window is ``q - k < W`` on the causal term, in both backend forms."""

    HAND_TABLES = {
        "window": ({}, 2, [{0}, {0, 1}, {1, 2}, {2, 3}, {3, 4}]),
        "documents": ({"doc_ids": [0, 0, 0, 1, 1]}, 2, [{0}, {0, 1}, {1, 2}, {3}, {3, 4}]),
        "groups beyond the window": (
            {"group_ids": [0, 0, 0, -1, -1]},
            1,
            [{0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {3}, {4}],
        ),
        "key padding": (
            {"key_padding": [True, False, True, True, True]},
            2,
            [{0}, {0}, {2}, {2, 3}, {3, 4}],
        ),
    }

    @pytest.mark.parametrize("name", sorted(HAND_TABLES))
    def test_the_oracle_matches_the_hand_table(self, name):
        ids, window, visible = self.HAND_TABLES[name]
        assert torch.equal(window_oracle(5, window, **ids), _from_visible(visible))

    def test_the_cached_oracle_matches_the_hand_table(self):
        """Three prompt keys, two skipped slots, then two appended tokens, at W = 3."""
        valid = [True, True, True, False, False, True, True]
        expected = torch.tensor([[k in keys for k in range(7)] for keys in ({1, 2, 5}, {2, 5, 6})])
        assert torch.equal(cached_window_oracle(3, valid, 2), expected)

    def test_the_cached_oracle_with_groups_matches_the_hand_table(self):
        """Five keys on an empty cache at W = 1, key 2 skipped, group 0 everywhere but key 3."""
        valid = [True, True, False, True, True]
        visible = [{0, 1, 4}, {0, 1, 4}, {0, 1, 4}, {3}, {0, 1, 4}]
        assert torch.equal(
            cached_window_oracle(1, valid, 5, [0, 0, 0, -1, 0]), _from_visible(visible)
        )

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    @pytest.mark.parametrize("key_padding", [None, PADDING], ids=["all_keys", "padding"])
    @pytest.mark.parametrize("group_ids", [None, GROUPS], ids=["no_groups", "groups"])
    @pytest.mark.parametrize("doc_ids", [None, DOCS], ids=["one_doc", "docs"])
    @pytest.mark.parametrize("window", [1, 2, 4, 10, 15])
    def test_every_combination_matches_the_oracle(
        self, window, doc_ids, group_ids, key_padding, backend
    ):
        """``None`` is plain causal attention, built only where no term narrows it."""
        mask = build_attention_mask(
            backend=backend,
            batch=1,
            seq_len=10,
            device=CPU,
            doc_ids=_long(doc_ids),
            group_ids=_long(group_ids),
            key_padding_mask=_bool(key_padding),
            sliding_window=window,
        )
        if mask is None:
            assert window >= 10 and doc_ids is None and group_ids is None and key_padding is None
            mask = torch.ones(1, 1, 10, 10, dtype=torch.bool).tril()
        expected = window_oracle(10, window, doc_ids, group_ids, key_padding)
        assert torch.equal(_elementwise(mask, 1, 10)[0], expected)

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    def test_rows_of_a_batch_keep_their_own_documents(self, backend):
        doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 2, 2]])
        mask = build_attention_mask(
            backend=backend, batch=2, seq_len=8, device=CPU, doc_ids=doc_ids, sliding_window=3
        )
        assert mask is not None
        dense = _elementwise(mask, 2, 8)
        for row in range(2):
            assert torch.equal(dense[row], window_oracle(8, 3, doc_ids[row].tolist()))

    @pytest.mark.parametrize("seq_len", [8, 48, 127, 128, 200])
    def test_a_window_alone_is_a_block_mask_under_flex_from_one_block_on(self, seq_len):
        """Below one 128-token block flex has nothing to skip, so it takes the dense mask.

        Under sdpa a window alone is always the ``(1, 1, S, S)`` tensor. Document ids keep
        the ``BlockMask`` below one block, as they did before the window.
        """
        dense = build_attention_mask(
            backend="sdpa", batch=2, seq_len=seq_len, device=CPU, sliding_window=4
        )
        flex = build_attention_mask(
            backend="flex", batch=2, seq_len=seq_len, device=CPU, sliding_window=4
        )
        assert isinstance(dense, torch.Tensor)
        assert dense.shape == (1, 1, seq_len, seq_len)
        if seq_len < FLEX_BLOCK_SIZE:
            assert isinstance(flex, torch.Tensor)
            assert torch.equal(flex, dense)
        else:
            assert isinstance(flex, BlockMask)
            assert flex.shape[0] == 1
        assert torch.equal(_elementwise(flex, 2, seq_len)[0], window_oracle(seq_len, 4))
        with_docs = build_attention_mask(
            backend="flex",
            batch=2,
            seq_len=seq_len,
            device=CPU,
            doc_ids=torch.zeros(2, seq_len, dtype=torch.long),
            sliding_window=4,
        )
        assert isinstance(with_docs, BlockMask)

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    @pytest.mark.parametrize("window", [8, 9, 100])
    def test_a_window_of_at_least_seq_len_builds_no_mask(self, backend, window):
        """It narrows nothing, so plain causal attention keeps ``is_causal``; ids still apply."""
        alone = build_attention_mask(
            backend=backend, batch=1, seq_len=8, device=CPU, sliding_window=window
        )
        assert alone is None
        doc_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])
        with_ids = build_attention_mask(
            backend=backend, batch=1, seq_len=8, device=CPU, doc_ids=doc_ids, sliding_window=window
        )
        assert with_ids is not None
        expected = window_oracle(8, 8, doc_ids[0].tolist())
        assert torch.equal(_elementwise(with_ids, 1, 8)[0], expected)

    def test_a_window_of_one_sees_only_the_query_itself(self):
        mask = build_dense_attention_mask(batch=1, seq_len=6, device=CPU, sliding_window=1)
        assert mask is not None
        assert torch.equal(mask[0, 0], torch.eye(6, dtype=torch.bool))

    def test_flex_skips_the_blocks_outside_the_window(self):
        """With 128-token blocks and W = 128, a query block reads at most two key blocks."""
        windowed = build_attention_mask(
            backend="flex", batch=2, seq_len=1024, device=CPU, sliding_window=128
        )
        causal = build_attention_mask(
            backend="flex",
            batch=2,
            seq_len=1024,
            device=CPU,
            doc_ids=torch.zeros(2, 1024, dtype=torch.long),
        )
        assert isinstance(windowed, BlockMask) and isinstance(causal, BlockMask)

        def blocks_read(mask: BlockMask) -> torch.Tensor:
            full = mask.full_kv_num_blocks
            return mask.kv_num_blocks + (0 if full is None else full)

        assert int(blocks_read(windowed).max()) == 2
        assert int(blocks_read(windowed).sum()) == 15
        assert int(blocks_read(causal).max()) == 8

    @pytest.mark.parametrize("appended", [1, 3, 10])
    @pytest.mark.parametrize(
        "key_padding", [None, PADDING, RIGHT_PADDED], ids=["all_keys", "padding", "right_padded"]
    )
    def test_the_cached_mask_keeps_the_last_window_of_valid_keys(self, appended, key_padding):
        """With every key valid, these are the last rows of the full mask.

        The window counts valid keys, not cache slots, so a skipped key uses none of it,
        and each row of the batch counts its own.
        """
        valid_rows = [key_padding or [True] * 10, [True] * 10]
        mask = build_cached_attention_mask(
            seq_len=appended, valid_keys=torch.tensor(valid_rows), sliding_window=4
        )
        assert mask.shape == (2, 1, appended, 10)
        for row, valid in enumerate(valid_rows):
            assert torch.equal(mask[row, 0], cached_window_oracle(4, valid, appended))
        assert torch.equal(mask[1, 0], window_oracle(10, 4)[10 - appended :])

    @pytest.mark.parametrize("key_padding", [None, PADDING], ids=["all_keys", "padding"])
    @pytest.mark.parametrize("window", [1, 2, 4, 10])
    def test_an_empty_cache_takes_groups_that_reach_past_the_window(self, window, key_padding):
        """A prefill's groups reach past its window of valid keys.

        With every key valid, the mask equals the uncached one.
        """
        valid = key_padding or [True] * 10
        mask = build_cached_attention_mask(
            seq_len=10, valid_keys=_bool(valid), sliding_window=window, group_ids=_long(GROUPS)
        )
        assert torch.equal(mask[0, 0], cached_window_oracle(window, valid, 10, GROUPS))
        if key_padding is None:
            uncached = build_attention_mask(
                backend="sdpa",
                batch=1,
                seq_len=10,
                device=CPU,
                group_ids=_long(GROUPS),
                sliding_window=window,
            )
            assert uncached is not None
            assert torch.equal(mask, uncached)

    def test_groups_need_an_empty_cache_and_their_own_shape(self):
        keys = torch.ones(1, 4, dtype=torch.bool)
        with pytest.raises(ValueError, match="over an empty cache; got \\(1, 2\\) with 2 cached"):
            build_cached_attention_mask(
                seq_len=2, valid_keys=keys, group_ids=torch.zeros(1, 2, dtype=torch.long)
            )
        with pytest.raises(ValueError, match="over an empty cache; got \\(2, 4\\) with 0 cached"):
            build_cached_attention_mask(
                seq_len=4, valid_keys=keys, group_ids=torch.zeros(2, 4, dtype=torch.long)
            )

    def test_a_window_below_one_is_refused(self):
        with pytest.raises(ValueError, match="sliding_window must be a positive number"):
            build_attention_mask(backend="sdpa", batch=1, seq_len=4, device=CPU, sliding_window=0)
        with pytest.raises(ValueError, match="sliding_window must be a positive number"):
            build_cached_attention_mask(
                seq_len=1, valid_keys=torch.ones(1, 4, dtype=torch.bool), sliding_window=0
            )


class TestWindowedAttention:
    """The model attends within the window, on both backends and with GQA."""

    @pytest.mark.parametrize("n_kv_heads", [None, 2], ids=["mha", "gqa"])
    def test_attention_weights_beyond_the_window_are_zero(self, n_kv_heads):
        model = _model(3, n_kv_heads=n_kv_heads)
        _capture(model)
        with torch.no_grad():
            model(_tokens(2, 12))
        inside = window_oracle(12, 3)
        for weights in _weights(model):
            assert weights.shape == (2, 4, 12, 12)
            assert torch.all(weights[..., ~inside] == 0)
            assert torch.all(weights[..., inside] > 0)

    def test_documents_and_the_window_combine(self):
        """Each token sees the last three tokens of its own document."""
        doc_ids = torch.tensor([[0] * 5 + [1] * 7, [0] * 8 + [1] * 4])
        model = _model(3)
        _capture(model)
        with torch.no_grad():
            model(_tokens(2, 12), doc_ids=doc_ids)
        for weights in _weights(model):
            for row in range(2):
                inside = window_oracle(12, 3, doc_ids[row].tolist())
                assert torch.all(weights[row][:, ~inside] == 0)
                assert torch.all(weights[row][:, inside] > 0)

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    def test_a_token_outside_the_window_leaves_later_outputs_unchanged(self, backend):
        model = _model(4, backend=backend, n_layers=1)
        tokens = _tokens(1, 12)
        moved = tokens.clone()
        moved[0, 2] = (moved[0, 2] + 1) % 64
        with torch.no_grad():
            base, out = model(tokens), model(moved)
        torch.testing.assert_close(out[:, 6:], base[:, 6:], rtol=0, atol=0)
        assert not torch.allclose(out[:, 5], base[:, 5])

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    @pytest.mark.parametrize("window", [12, 20])
    def test_a_window_of_at_least_seq_len_is_full_causal_attention(self, backend, window):
        """No mask is built, so the model runs exactly as one without a window."""
        tokens = _tokens(2, 12)
        with torch.no_grad():
            windowed = _model(window, backend)(tokens)
            full = _model(None, backend)
            is_causal = full(tokens)
            dense_causal = full(tokens, doc_ids=torch.zeros(2, 12, dtype=torch.long))
        torch.testing.assert_close(windowed, is_causal, rtol=0, atol=0)
        torch.testing.assert_close(windowed, dense_causal, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    def test_a_window_of_at_least_seq_len_keeps_the_is_causal_path(self, backend, monkeypatch):
        """With no mask to pass, every layer calls SDPA with ``is_causal=True``."""
        calls: list[dict[str, object]] = []
        real = F.scaled_dot_product_attention

        def record(*args, **kwargs):
            calls.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(F, "scaled_dot_product_attention", record)
        with torch.no_grad():
            _model(12, backend)(_tokens(2, 12))
        assert len(calls) == 2
        assert all(call.get("attn_mask") is None and call.get("is_causal") for call in calls)

    @pytest.mark.parametrize("n_kv_heads", [None, 2], ids=["mha", "gqa"])
    @pytest.mark.parametrize("packed", [False, True], ids=["one_doc", "docs"])
    def test_flex_matches_sdpa(self, packed, n_kv_heads):
        """512 tokens and W = 64 leave whole blocks outside the window for flex to skip."""
        tokens = _tokens(2, 512)
        ids = {"doc_ids": torch.tensor([[0] * 200 + [1] * 312] * 2)} if packed else {}
        with torch.no_grad():
            out = {
                backend: _model(64, backend, n_kv_heads=n_kv_heads, max_seq_len=512)(tokens, **ids)
                for backend in ("sdpa", "flex")
            }
            full = _model(None, n_kv_heads=n_kv_heads, max_seq_len=512)(tokens, **ids)
        torch.testing.assert_close(out["flex"], out["sdpa"], rtol=1e-5, atol=1e-5)
        assert not torch.allclose(out["sdpa"], full, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("seq_len", [8, 100, 128, 160])
    def test_under_flex_a_window_alone_runs_flex_attention_from_one_block_on(
        self, seq_len, monkeypatch
    ):
        """A shorter forward runs SDPA with the dense mask; either way it matches sdpa."""
        flex_calls: list[bool] = []
        sdpa_masks: list[torch.Tensor | None] = []
        real_sdpa, real_flex = F.scaled_dot_product_attention, attention_module.flex_attention_fn

        def record_sdpa(*args, **kwargs):
            sdpa_masks.append(kwargs.get("attn_mask"))
            return real_sdpa(*args, **kwargs)

        def record_flex(compiled: bool):
            flex_calls.append(compiled)
            return real_flex(compiled)

        tokens = _tokens(2, seq_len)
        with torch.no_grad():
            expected = _model(4, "sdpa", n_layers=1, max_seq_len=256)(tokens)
            monkeypatch.setattr(F, "scaled_dot_product_attention", record_sdpa)
            monkeypatch.setattr(attention_module, "flex_attention_fn", record_flex)
            out = _model(4, "flex", n_layers=1, max_seq_len=256)(tokens)
        shapes = [None if mask is None else tuple(mask.shape) for mask in sdpa_masks]
        if seq_len < FLEX_BLOCK_SIZE:
            assert flex_calls == []
            assert shapes == [(1, 1, seq_len, seq_len)]
        else:
            assert flex_calls == [False]
            assert shapes == []
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    def test_moma_attention_keeps_to_the_window(self):
        """MoMa runs the shared ``Attention`` over one residual, so the window applies as is."""
        torch.manual_seed(0)
        model = Transformer(
            ModelConfig(
                dim=64, n_layers=2, n_heads=4, vocab_size=64, max_seq_len=16, sliding_window=3
            ),
            vlm_config=MoMaConfig(
                moma_experts_per_modality={"image": 2, "text": 2}, moma_gumbel_noise=False
            ),
            num_image_tokens=0,
        ).eval()
        _capture(model)
        embeds = torch.randn(1, 12, 64, generator=torch.Generator().manual_seed(1))
        modality = ModalityContext(
            inputs_embeds=embeds, modality_ids=torch.zeros(1, 12, dtype=torch.long)
        )
        with torch.no_grad():
            model(modality=modality)
        inside = window_oracle(12, 3)
        for weights in _weights(model):
            assert torch.all(weights[..., ~inside] == 0)
            assert torch.all(weights[..., inside] > 0)


class TestKVCacheDecode:
    """Decoding against a cache attends to the last ``W`` keys, as the full forward does."""

    @staticmethod
    def _caches(model: Transformer, batch: int, slots: int = 32) -> list[KVCache]:
        config = model.config
        return [
            KVCache(batch, slots, config.n_kv_heads, config.head_dim, torch.float32, CPU)
            for _ in range(len(model.layers))
        ]

    @pytest.mark.parametrize("valid_keys", [False, True], ids=["no_valid_keys", "valid_keys"])
    @pytest.mark.parametrize(
        "chunks", [(4, 1, 1, 1, 1, 1, 1), (3, 2, 5), (1,) * 10], ids=["decode", "chunks", "steps"]
    )
    @pytest.mark.parametrize(
        ("backend", "capture"),
        [("sdpa", False), ("sdpa", True), ("flex", False)],
        ids=["sdpa", "sdpa_capture", "flex"],
    )
    def test_cached_decoding_matches_the_full_forward(self, backend, capture, chunks, valid_keys):
        model = _model(3, backend, n_kv_heads=2)
        if capture:
            _capture(model)
        tokens = _tokens(2, sum(chunks), seed=2)
        caches = self._caches(model, batch=2)
        with torch.no_grad():
            full = model(tokens)
            parts, start = [], 0
            for length in chunks:
                keys = (
                    {"valid_keys": torch.ones(2, start + length, dtype=torch.bool)}
                    if valid_keys
                    else {}
                )
                parts.append(model(tokens[:, start : start + length], kv_caches=caches, **keys))
                start += length
            unwindowed = _model(None, backend, n_kv_heads=2)(tokens)
        torch.testing.assert_close(torch.cat(parts, dim=1), full, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(full[:, 6:], unwindowed[:, 6:], rtol=1e-3, atol=1e-3)

    def test_a_flex_prefill_of_a_full_block_runs_flex_attention_then_decodes(self, monkeypatch):
        """At W = 16 a 130-token prefill runs FlexAttention, and decoding after it matches."""
        flex_calls: list[bool] = []
        real_flex = attention_module.flex_attention_fn

        def record_flex(compiled: bool):
            flex_calls.append(compiled)
            return real_flex(compiled)

        model = _model(16, "flex", n_kv_heads=2, max_seq_len=160)
        tokens = _tokens(2, 133, seed=6)
        caches = self._caches(model, batch=2, slots=160)
        with torch.no_grad():
            full = model(tokens)
            monkeypatch.setattr(attention_module, "flex_attention_fn", record_flex)
            parts = [model(tokens[:, :130], kv_caches=caches)]
            for step in range(130, 133):
                parts.append(model(tokens[:, step : step + 1], kv_caches=caches))
        assert flex_calls == [False, False]
        torch.testing.assert_close(torch.cat(parts, dim=1), full, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    def test_a_step_builds_a_mask_only_once_its_keys_outnumber_the_window(
        self, backend, monkeypatch
    ):
        """At W = 6, a 4-token prefill and the steps up to 6 keys pass SDPA no mask."""
        masks: list[object] = []
        real = F.scaled_dot_product_attention

        def record(*args, **kwargs):
            masks.append(kwargs.get("attn_mask"))
            return real(*args, **kwargs)

        model = _model(6, backend, n_layers=1)
        caches = self._caches(model, batch=1)
        tokens = _tokens(1, 9)
        monkeypatch.setattr(F, "scaled_dot_product_attention", record)
        with torch.no_grad():
            model(tokens[:, :4], kv_caches=caches)
            for step in range(4, 9):
                model(tokens[:, step : step + 1], kv_caches=caches)
        assert [mask is None for mask in masks] == [True, True, True, False, False, False]

    @pytest.mark.parametrize("window", [3, 6])
    @pytest.mark.parametrize("prompt_len", [2, 5, 7])
    @pytest.mark.parametrize("side", ["right", "left"])
    def test_a_padded_row_decodes_as_it_does_alone(self, side, prompt_len, window):
        """A prompt padded to the batch's width of 10 matches the same row run alone.

        ``valid_keys`` drops the padding and ``position_ids`` continue each row's own
        positions. The window counts valid keys, so right padding uses none of it; left
        padding sits before the prompt, outside every window.
        """
        model = _model(window, n_kv_heads=2)
        width, steps = 10, 4
        rows = [_tokens(1, width + steps, seed=3)[0], _tokens(1, prompt_len + steps, seed=4)[0]]
        lengths = torch.tensor([width, prompt_len])
        pad = width - prompt_len
        prompt = torch.zeros(2, width, dtype=torch.long)
        prompt[0] = rows[0][:width]
        valid = torch.ones(2, width, dtype=torch.bool)
        positions = torch.arange(width).repeat(2, 1)
        if side == "right":
            prompt[1, :prompt_len] = rows[1][:prompt_len]
            valid[1, prompt_len:] = False
            short = slice(0, prompt_len)
        else:
            prompt[1, pad:] = rows[1][:prompt_len]
            valid[1, :pad] = False
            positions[1] = (torch.arange(width) - pad).clamp(min=0)
            short = slice(pad, width)
        caches = self._caches(model, batch=2)
        with torch.no_grad():
            alone = [model(row.unsqueeze(0))[0] for row in rows]
            logits = model(prompt, kv_caches=caches, valid_keys=valid, position_ids=positions)
            torch.testing.assert_close(logits[0], alone[0][:width])
            torch.testing.assert_close(logits[1, short], alone[1][:prompt_len])
            for step in range(steps):
                valid = torch.cat([valid, torch.ones(2, 1, dtype=torch.bool)], dim=1)
                token = torch.stack(
                    [row[n + step] for row, n in zip(rows, lengths.tolist(), strict=True)]
                )
                logits = model(
                    token.unsqueeze(1),
                    kv_caches=caches,
                    valid_keys=valid,
                    position_ids=(lengths + step).unsqueeze(1),
                )
                for index, n in enumerate(lengths.tolist()):
                    torch.testing.assert_close(logits[index, 0], alone[index][n + step])

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    @pytest.mark.parametrize(
        ("window", "valid", "groups", "chunks"),
        [
            (2, "1011", None, (2, 2)),
            (3, "1100101111", None, (4, 6)),
            (3, "1100101111", None, (1,) * 10),
            (4, "011000110111", None, (5, 3, 4)),
            (2, "1101101111", [0, 0, 0, 0] + [-1] * 6, (4, 6)),
        ],
        ids=["w2_2+2", "w3_4+6", "w3_steps", "w4_leading_gap", "w2_groups"],
    )
    def test_a_prompt_that_skips_keys_gives_the_same_logits_in_one_forward_or_in_chunks(
        self, backend, window, valid, groups, chunks
    ):
        """The prefill counts the window in the keys ``valid_keys`` keeps, as later chunks do.

        Both match the prompt with the skipped keys taken out and every other token at its
        own position, which is what counting the window in valid keys means. At W = 2 and
        keys 1011 split 2 + 2, position 2 sees key 0 and itself either way. Groups come
        with the first chunk, the only one that may carry them, and reach past the window.
        """
        model = _model(window, backend, n_kv_heads=2)
        keys = torch.tensor([[bit == "1" for bit in valid]])
        kept = keys[0].nonzero().squeeze(1)
        tokens = _tokens(1, keys.shape[1], seed=5)
        ids = None if groups is None else torch.tensor([groups])
        compact_ids = None if ids is None else ids[:, kept]
        with torch.no_grad():
            compact = model(
                tokens[:, kept], position_ids=kept.unsqueeze(0), attention_group_ids=compact_ids
            )
            whole = model(
                tokens, kv_caches=self._caches(model, 1), valid_keys=keys, attention_group_ids=ids
            )
            caches, parts, end = self._caches(model, 1), [], 0
            for length in chunks:
                chunk_ids = None if ids is None or end else ids[:, :length]
                parts.append(
                    model(
                        tokens[:, end : end + length],
                        kv_caches=caches,
                        valid_keys=keys[:, : end + length],
                        attention_group_ids=chunk_ids,
                    )
                )
                end += length
            unwindowed = _model(None, backend, n_kv_heads=2)(
                tokens[:, kept], position_ids=kept.unsqueeze(0), attention_group_ids=compact_ids
            )
        torch.testing.assert_close(whole[0, kept], compact[0])
        torch.testing.assert_close(torch.cat(parts, dim=1)[0, kept], compact[0])
        assert not torch.allclose(compact, unwindowed, rtol=1e-3, atol=1e-3)


class TestPipelineStage:
    """A pipeline stage builds its mask from the window as the full model does."""

    @staticmethod
    def _stages(config: ModelConfig, weights: dict[str, torch.Tensor]) -> list:
        stages = []
        for pp_rank in range(2):
            stage = build_stage_module(config, pp_rank=pp_rank, pp_size=2)
            stage.load_state_dict({k: v for k, v in weights.items() if k in stage.state_dict()})
            stages.append(stage.eval())
        return stages

    @staticmethod
    def _config(backend: str, window: int | None) -> ModelConfig:
        return ModelConfig(
            dim=64,
            n_layers=4,
            n_heads=4,
            vocab_size=64,
            max_seq_len=32,
            attention_backend=backend,
            sliding_window=window,
        )

    @pytest.mark.parametrize("packed", [False, True], ids=["one_doc", "docs"])
    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    def test_two_stages_match_the_full_model(self, backend, packed):
        torch.manual_seed(0)
        reference = Transformer(self._config(backend, 3)).eval()
        stages = self._stages(self._config(backend, 3), reference.state_dict())
        unwindowed = self._stages(self._config(backend, None), reference.state_dict())
        tokens = _tokens(2, 16, seed=7)
        ids = {"doc_ids": torch.tensor([[0] * 6 + [1] * 10] * 2)} if packed else {}
        with torch.no_grad():
            piped = stages[1](stages[0](tokens, **ids), **ids)
            expected = reference(tokens, **ids)
            full = unwindowed[1](unwindowed[0](tokens, **ids), **ids)
        torch.testing.assert_close(piped, expected)
        assert not torch.allclose(piped, full, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("backend", ["sdpa", "flex"])
    def test_the_stage_builds_the_full_models_mask(self, backend, monkeypatch):
        built: dict[str, list[object]] = {"stage": [], "model": []}
        real = pipeline_parallel.build_attention_mask

        def spy(name: str):
            def record(**kwargs):
                mask = real(**kwargs)
                built[name].append(mask)
                return mask

            return record

        monkeypatch.setattr(pipeline_parallel, "build_attention_mask", spy("stage"))
        monkeypatch.setattr(transformer_module, "build_attention_mask", spy("model"))
        config = self._config(backend, 3)
        tokens = _tokens(2, 16, seed=7)
        with torch.no_grad():
            build_stage_module(config, pp_rank=0, pp_size=2)(tokens)
            Transformer(config)(tokens)
        stage_mask, model_mask = built["stage"][0], built["model"][0]
        assert stage_mask is not None and model_mask is not None
        assert type(stage_mask) is type(model_mask)
        assert torch.equal(_elementwise(stage_mask, 2, 16), _elementwise(model_mask, 2, 16))
        assert torch.equal(_elementwise(model_mask, 2, 16)[0], window_oracle(16, 3))


class TestMFU:
    """The attention term counts ``min(S, W)`` positions, dense and MoE alike."""

    BASE = {"dim": 256, "n_layers": 4, "n_heads": 8, "vocab_size": 1000, "max_seq_len": 4096}
    MOE = {"moe": MoEConfig(num_experts=4, top_k=2, shared_experts=1)}

    @pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
    def test_the_attention_term_uses_min_of_seq_len_and_window(self, moe):
        extra = self.MOE if moe else {}
        windowed = ModelConfig(**self.BASE, **extra, sliding_window=512, attention_backend="flex")
        full = ModelConfig(**self.BASE, **extra, attention_backend="flex")
        attn_dim = full.n_heads * full.head_dim
        saved = 12 * full.n_layers * attn_dim * (2048 - 512)
        assert estimate_model_flops_per_token(windowed, seq_len=2048) == (
            estimate_model_flops_per_token(full, seq_len=2048) - saved
        )
        assert estimate_model_flops_per_token(windowed, seq_len=2048) == (
            estimate_model_flops_per_token(full, seq_len=512)
        )
        assert estimate_model_flops_per_token(windowed) == estimate_model_flops_per_token(
            full, seq_len=512
        )

    @pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
    @pytest.mark.parametrize("seq_len", [256, 512])
    def test_a_window_of_at_least_seq_len_changes_nothing(self, moe, seq_len):
        extra = self.MOE if moe else {}
        windowed = ModelConfig(**self.BASE, **extra, sliding_window=512, attention_backend="flex")
        full = ModelConfig(**self.BASE, **extra, attention_backend="flex")
        assert estimate_model_flops_per_token(windowed, seq_len) == (
            estimate_model_flops_per_token(full, seq_len)
        )
