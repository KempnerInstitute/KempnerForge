"""Unit tests for vision encoder registry and stubs.

HF-backed encoders (SigLIP2, CLIP) require network access and the
``transformers`` package; tests for them are gated by the
``RUN_HF_TESTS`` env var. Default CI exercises only the random stub.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator

import pytest
import torch

import kempnerforge.model.vision  # noqa: F401
from kempnerforge.config.registry import registry
from kempnerforge.model.vision import RandomVisionEncoder, VisionEncoder

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextlib.contextmanager
def _cpu_threads(count: int) -> Iterator[None]:
    """Run the block with ``count`` intra-op CPU threads, then restore the previous count."""
    before = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(before)


class TestRandomVisionEncoder:
    def test_output_shape(self):
        enc = RandomVisionEncoder(num_tokens=16, feature_dim=384).to(DEVICE)
        pixels = torch.randn(2, 3, 224, 224, device=DEVICE)
        out = enc(pixels)
        assert out.shape == (2, 16, 384)

    def test_output_on_input_device(self):
        enc = RandomVisionEncoder(num_tokens=8, feature_dim=64).to(DEVICE)
        pixels = torch.randn(1, 3, 32, 32, device=DEVICE)
        out = enc(pixels)
        assert out.device == pixels.device

    def test_deterministic_for_same_input(self):
        enc = RandomVisionEncoder(num_tokens=4, feature_dim=32, seed=123)
        pixels = torch.randn(1, 3, 16, 16)
        a = enc(pixels)
        b = enc(pixels)
        assert torch.equal(a, b)

    def test_different_inputs_yield_different_outputs(self):
        enc = RandomVisionEncoder(num_tokens=4, feature_dim=32, seed=123)
        a = enc(torch.ones(1, 3, 16, 16))
        b = enc(torch.ones(1, 3, 16, 16) * 2)
        assert not torch.equal(a, b)

    def test_dtype_follows_buffer(self):
        enc = RandomVisionEncoder(num_tokens=4, feature_dim=32).to(torch.bfloat16)
        out = enc(torch.randn(1, 3, 16, 16))
        assert out.dtype == torch.bfloat16

    def test_subclasses_visionencoder(self):
        assert issubclass(RandomVisionEncoder, VisionEncoder)


class TestRandomVisionEncoderBatchInvariance:
    """An image's tokens depend on that image alone, never on the batch it arrives in."""

    @pytest.mark.parametrize("threads", [1, 4])
    @pytest.mark.parametrize("batch", [2, 3, 4])
    @pytest.mark.parametrize("size", [224, 16, 15, 112])
    def test_an_image_gets_the_same_tokens_alone_and_anywhere_in_a_batch(
        self, size: int, batch: int, threads: int
    ):
        enc = RandomVisionEncoder(num_tokens=4, feature_dim=8)
        gen = torch.Generator().manual_seed(size)
        image = torch.randn(1, 3, size, size, generator=gen)
        others = torch.randn(batch - 1, 3, size, size, generator=gen)
        with _cpu_threads(threads):
            alone = enc(image)[0]
            for position in range(batch):
                rows = torch.cat([others[:position], image, others[position:]])
                assert torch.equal(enc(rows)[position], alone), f"position {position}"

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    def test_a_half_precision_image_gets_the_tokens_of_its_float32_values(self, dtype: torch.dtype):
        enc = RandomVisionEncoder(num_tokens=4, feature_dim=8)
        images = torch.randn(3, 3, 16, 16, generator=torch.Generator().manual_seed(0)).to(dtype)
        expected = enc(images.float())
        assert torch.equal(enc(images), expected)
        for i in range(images.shape[0]):
            assert torch.equal(enc(images[i : i + 1])[0], expected[i]), f"image {i}"

    def test_tokens_do_not_depend_on_the_cpu_thread_count(self):
        enc = RandomVisionEncoder(num_tokens=4, feature_dim=8)
        images = torch.randn(3, 3, 224, 224, generator=torch.Generator().manual_seed(0))
        with _cpu_threads(1):
            one = [enc(image[None]) for image in images]
        with _cpu_threads(4):
            four = [enc(image[None]) for image in images]
        assert all(torch.equal(a, b) for a, b in zip(one, four, strict=True))

    def test_the_seed_offsets_the_tokens_of_every_image(self):
        images = torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(0))
        first = RandomVisionEncoder(num_tokens=4, feature_dim=8, seed=0)(images)
        second = RandomVisionEncoder(num_tokens=4, feature_dim=8, seed=1)(images)
        assert not torch.equal(first[0], second[0])
        assert not torch.equal(first[1], second[1])
        assert torch.equal(first, RandomVisionEncoder(num_tokens=4, feature_dim=8, seed=0)(images))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_cuda_images_get_the_cpu_tokens_at_every_batch_size(self):
        images = torch.randn(4, 3, 224, 224, generator=torch.Generator().manual_seed(0))
        on_cpu = RandomVisionEncoder(num_tokens=4, feature_dim=8)
        expected = torch.cat([on_cpu(image[None]) for image in images])
        on_cuda = RandomVisionEncoder(num_tokens=4, feature_dim=8).cuda()
        for batch in (1, 2, 3, 4):
            assert torch.equal(on_cuda(images[:batch].cuda()).cpu(), expected[:batch])


class TestVisionEncoderRegistry:
    def test_random_is_registered(self):
        builder = registry.get_vision_encoder("random")
        enc = builder("", num_tokens=8, feature_dim=128)
        assert isinstance(enc, VisionEncoder)
        assert enc.num_tokens == 8
        assert enc.feature_dim == 128

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError, match="vision_encoder"):
            registry.get_vision_encoder("not_a_real_encoder")

    def test_siglip2_and_clip_are_registered(self):
        """Both HF builders are registered at import time, even if the
        underlying transformers dependency would fail at build time
        without a real HF model on disk."""
        assert "siglip2" in registry.list("vision_encoder")
        assert "clip" in registry.list("vision_encoder")


@pytest.mark.skipif(
    not os.environ.get("RUN_HF_TESTS"),
    reason="HF vision encoder tests require RUN_HF_TESTS=1 and network access",
)
class TestHFEncoders:
    def test_siglip2_load(self):
        builder = registry.get_vision_encoder("siglip2")
        enc = builder("google/siglip2-base-patch16-224")
        assert enc.num_tokens > 0
        assert enc.feature_dim > 0


class _FakeOutput:
    def __init__(self, hidden: torch.Tensor) -> None:
        self.last_hidden_state = hidden


class _FakeVisionTower(torch.nn.Module):
    """Stands in for an HF vision tower. Honors a SimpleNamespace ``config``
    so ``_HFVisionEncoder.__init__`` can read ``image_size`` / ``patch_size`` /
    ``hidden_size`` off of it.

    The ``has_cls_token`` flag controls the forward output shape so a test
    can mirror either a CLIP-style tower (prepends a CLS token at position 0,
    output length = n_patches + 1) or a SigLIP-style tower (no CLS, output
    length = n_patches). Tests must pair this flag with the right encoder
    builder so claim and actual shape agree.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        hidden_size: int = 64,
        has_cls_token: bool = True,
    ) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.config = SimpleNamespace(
            image_size=image_size, patch_size=patch_size, hidden_size=hidden_size
        )
        self._hidden_size = hidden_size
        self._has_cls_token = has_cls_token

    def forward(self, pixel_values: torch.Tensor) -> _FakeOutput:  # type: ignore[override]
        B = pixel_values.shape[0]
        n_patches = (self.config.image_size // self.config.patch_size) ** 2
        n_out = n_patches + 1 if self._has_cls_token else n_patches
        return _FakeOutput(torch.zeros(B, n_out, self._hidden_size))


class _FakeAutoModel:
    """CLIP-style ``transformers.AutoModel`` substitute. Wraps a CLIP-shaped
    ``_FakeVisionTower`` (forward output prepends a CLS token at position 0)."""

    @staticmethod
    def from_pretrained(path: str) -> torch.nn.Module:  # noqa: ARG004
        wrapper = torch.nn.Module()
        wrapper.vision_model = _FakeVisionTower(has_cls_token=True)  # type: ignore[attr-defined]
        return wrapper


class _FakeAutoModelSigLIP:
    """SigLIP-style ``transformers.AutoModel`` substitute. Wraps a
    SigLIP-shaped ``_FakeVisionTower`` (forward output is patch tokens only,
    no CLS token at position 0)."""

    @staticmethod
    def from_pretrained(path: str) -> torch.nn.Module:  # noqa: ARG004
        wrapper = torch.nn.Module()
        wrapper.vision_model = _FakeVisionTower(has_cls_token=False)  # type: ignore[attr-defined]
        return wrapper


def _tiny_siglip(monkeypatch) -> torch.nn.Module:
    """Make ``AutoModel.from_pretrained`` return copies of a tiny SigLIP, and return its tower."""
    import copy
    import sys

    from transformers import SiglipConfig, SiglipModel

    torch.manual_seed(0)
    vision = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "image_size": 32,
        "patch_size": 8,
    }
    text = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
    }
    model = SiglipModel(SiglipConfig(vision_config=vision, text_config=text)).eval()

    class _Auto:
        @staticmethod
        def from_pretrained(path: str) -> torch.nn.Module:  # noqa: ARG004
            return copy.deepcopy(model)

    fake_mod = type(sys)("transformers")
    fake_mod.AutoModel = _Auto  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_mod)
    return copy.deepcopy(model.vision_model)


def _head_params(module: torch.nn.Module) -> list[str]:
    return [name for name, _ in module.named_parameters() if ".head." in f".{name}"]


class TestSigLIPPoolingHead:
    def test_the_head_is_kept_unless_dropped(self, monkeypatch):
        reference = _tiny_siglip(monkeypatch)
        builder = registry.get_vision_encoder("siglip2")
        kept = builder("tiny").eval()
        dropped = builder("tiny", drop_pooling_head=True).eval()
        assert _head_params(reference) and _head_params(kept)
        assert not _head_params(dropped)
        pixels = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            expected = reference(pixel_values=pixels).last_hidden_state
            for enc in (kept, dropped):
                torch.testing.assert_close(enc(pixels), expected, rtol=0, atol=0)
        assert dropped(pixels).shape == (2, dropped.num_tokens, dropped.feature_dim)

    def test_a_tower_without_a_head_is_refused(self, monkeypatch):
        import sys

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = _FakeAutoModelSigLIP  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)
        with pytest.raises(ValueError, match="no pooling head"):
            registry.get_vision_encoder("siglip2")("fake", drop_pooling_head=True)

    def test_the_config_option_reaches_the_built_model(self, monkeypatch):
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.config.model import ModelConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import JointDecoderConfig
        from kempnerforge.model.vlm import build_vlm_wrapper

        _tiny_siglip(monkeypatch)
        model = ModelConfig(dim=32, n_layers=1, n_heads=2, vocab_size=64, max_seq_len=128)

        def build(drop: bool) -> torch.nn.Module:
            vision = VisionEncoderConfig(type="siglip2", path="tiny", drop_pooling_head=drop)
            vlm = JointDecoderConfig(max_text_len=32)
            return build_vlm_wrapper(model, vision, AdapterConfig(), vlm)

        assert _head_params(build(False)) and not _head_params(build(True))

    def test_the_training_build_drops_the_head(self, monkeypatch):
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.config.model import ModelConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import JointDecoderConfig
        from kempnerforge.distributed.parallel import build_parallel_model

        _tiny_siglip(monkeypatch)
        model = ModelConfig(dim=32, n_layers=1, n_heads=2, vocab_size=64, max_seq_len=128)

        def build(drop: bool) -> torch.nn.Module:
            return build_parallel_model(
                model,
                torch.device("cpu"),
                None,
                vision_config=VisionEncoderConfig(
                    type="siglip2", path="tiny", drop_pooling_head=drop
                ),
                adapter_config=AdapterConfig(),
                vlm_config=JointDecoderConfig(max_text_len=32),
                param_dtype=torch.float32,
            )

        assert _head_params(build(False)) and not _head_params(build(True))

    @pytest.mark.parametrize(("encoder", "path"), [("random", ""), ("clip", "x")])
    def test_encoders_without_the_option_are_refused_at_config_time(self, encoder, path):
        from kempnerforge.config.vision import VisionEncoderConfig

        with pytest.raises(ValueError, match="cannot drop a pooling head"):
            VisionEncoderConfig(type=encoder, path=path, drop_pooling_head=True)

    def test_a_registered_builder_takes_the_option_only_by_declaring_it(self):
        from typing import Any

        from kempnerforge.config.vision import VisionEncoderConfig

        def declares(path: str, drop_pooling_head: bool = False, **_: Any) -> VisionEncoder:
            raise AssertionError

        def forwards(path: str, **kwargs: Any) -> VisionEncoder:
            raise AssertionError

        for name, builder in (("_test_declares", declares), ("_test_forwards", forwards)):
            registry.register_vision_encoder(name)(builder)
        try:
            VisionEncoderConfig(type="_test_declares", drop_pooling_head=True)
            VisionEncoderConfig(type="_test_forwards")
            with pytest.raises(ValueError, match="cannot drop a pooling head"):
                VisionEncoderConfig(type="_test_forwards", drop_pooling_head=True)
        finally:
            for name in ("_test_declares", "_test_forwards"):
                registry.unregister("vision_encoder", name)

    def test_a_bare_dcp_load_fills_the_headless_encoder(self, monkeypatch, tmp_path):
        """``dcp.load``, which reads only the tensors it is given, fills an encoder built
        without the head from a checkpoint saved with it. ``CheckpointManager.load`` refuses
        a VLM checkpoint saved with the head unless ``checkpoint.ignore_extra_model_tensors``
        is set."""
        import torch.distributed.checkpoint as dcp

        _tiny_siglip(monkeypatch)
        builder = registry.get_vision_encoder("siglip2")
        saved = builder("tiny")
        with torch.no_grad():
            for parameter in saved.parameters():
                parameter.add_(1.0)
        dcp.save(saved.state_dict(), checkpoint_id=tmp_path)
        loaded = builder("tiny", drop_pooling_head=True)
        state = loaded.state_dict()
        dcp.load(state, checkpoint_id=tmp_path)
        loaded.load_state_dict(state)
        expected = saved.state_dict()
        assert set(state) < set(expected)
        for key, value in loaded.state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)

    def test_a_checkpoint_with_the_head_is_refused_unless_extra_tensors_are_ignored(
        self, monkeypatch, tmp_path, caplog
    ):
        """A VLM built without the head refuses a checkpoint saved with it, naming
        ``checkpoint.ignore_extra_model_tensors``. With that flag set, it loads the model and
        optimizer state it has and warns that the head's tensors are left unread."""
        import logging

        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.config.checkpoint import CheckpointConfig
        from kempnerforge.config.model import ModelConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import JointDecoderConfig
        from kempnerforge.model.vlm import build_vlm_wrapper

        _tiny_siglip(monkeypatch)
        model = ModelConfig(dim=32, n_layers=1, n_heads=2, vocab_size=64, max_seq_len=128)

        def run(drop: bool, **checkpoint):
            vision = VisionEncoderConfig(type="siglip2", path="tiny", drop_pooling_head=drop)
            vlm = JointDecoderConfig(max_text_len=32)
            wrapper = build_vlm_wrapper(model, vision, AdapterConfig(), vlm)
            optimizer = torch.optim.AdamW(wrapper.parameters(), lr=0.1)
            manager = CheckpointManager(CheckpointConfig(**checkpoint), wrapper, optimizer)
            return wrapper, optimizer, manager

        saved, optimizer, manager = run(False, dir=str(tmp_path / "with_head"))
        for parameter in saved.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        manager.save(step=1)
        moments = {name: optimizer.state[p]["exp_avg"] for name, p in saved.named_parameters()}
        expected = saved.state_dict()
        load_path = str(tmp_path / "with_head" / "step_1")
        heads = len(_head_params(saved))

        _, _, refused = run(True, dir=str(tmp_path / "refused"), load_path=load_path)
        with pytest.raises(
            ValueError,
            match=rf"holds {heads} model tensors this run's model does not have, such as "
            r"\['model\.vision_encoder\.vision_tower\.head\..*"
            r"checkpoint\.ignore_extra_model_tensors = true",
        ):
            refused.load()

        loaded, optimizer, manager = run(
            True,
            dir=str(tmp_path / "loaded"),
            load_path=load_path,
            ignore_extra_model_tensors=True,
        )
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with caplog.at_level(logging.WARNING, logger="kempnerforge"):
            assert manager.load()[0] == 1
        messages = [record.getMessage() for record in caplog.records]
        assert any("vision_tower.head." in m and "left unread" in m for m in messages), messages
        for key, value in loaded.state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
        for name, parameter in loaded.named_parameters():
            torch.testing.assert_close(
                optimizer.state[parameter]["exp_avg"], moments[name], rtol=0, atol=0
            )


class TestHFVisionEncoderMocked:
    """Exercise the HF-encoder build/forward paths without network access by
    swapping ``transformers.AutoModel`` for an in-process fake."""

    def test_siglip2_no_cls_no_off_by_one(self, monkeypatch):
        """SigLIP2 has no CLS token. The builder must set num_tokens to
        n_patches (not n_patches + 1) and the forward output must agree.
        Regression test for the pre-fix off-by-one where the encoder
        unconditionally added +1 whenever ``hidden_size`` was truthy.
        """
        import sys

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = _FakeAutoModelSigLIP  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)

        builder = registry.get_vision_encoder("siglip2")
        enc = builder("dummy/path")
        assert enc.feature_dim == 64
        assert enc.num_tokens == 196
        out = enc(torch.zeros(2, 3, 224, 224))
        assert out.shape == (2, 196, 64)

    def test_clip_no_strip_keeps_cls(self, monkeypatch):
        """When has_cls_token=True and strip_cls=False, num_tokens includes
        the CLS position (n_patches + 1). Not used by either registered
        builder today, but the branch is part of the contract.
        """
        import sys

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)

        from kempnerforge.model.vision import _HFVisionEncoder

        enc = _HFVisionEncoder("dummy/path", strip_cls=False, has_cls_token=True)
        assert enc.num_tokens == 196 + 1
        out = enc(torch.zeros(1, 3, 224, 224))
        assert out.shape == (1, 197, 64)

    def test_strip_cls_with_no_cls_token_raises(self):
        """``strip_cls=True`` paired with ``has_cls_token=False`` is
        meaningless (nothing to strip) and must raise at construction
        rather than silently underreporting ``num_tokens``.
        """
        from kempnerforge.model.vision import _HFVisionEncoder

        with pytest.raises(ValueError, match="strip_cls=True is meaningless"):
            _HFVisionEncoder("dummy/path", strip_cls=True, has_cls_token=False)

    @pytest.mark.parametrize(
        "builder_name,fake_auto,expected_tokens",
        [
            ("siglip2", _FakeAutoModelSigLIP, 196),
            ("clip", _FakeAutoModel, 196),
        ],
    )
    def test_dryrun_shape_matches_num_tokens(
        self, monkeypatch, builder_name, fake_auto, expected_tokens
    ):
        """``enc(pixels).shape[1] == enc.num_tokens`` for every registered
        HF-backed encoder. End-to-end regression guard: if a builder ever
        claims a token count that disagrees with its forward output, this
        test fires regardless of the underlying cause.
        """
        import sys

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = fake_auto  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)

        builder = registry.get_vision_encoder(builder_name)
        enc = builder("dummy/path")
        assert enc.num_tokens == expected_tokens
        out = enc(torch.zeros(1, 3, 224, 224))
        assert out.shape[1] == enc.num_tokens, (
            f"{builder_name}: encoder claims num_tokens={enc.num_tokens} "
            f"but forward output has shape[1]={out.shape[1]}"
        )

    def test_clip_builder_strips_cls(self, monkeypatch):
        import sys

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)

        builder = registry.get_vision_encoder("clip")
        enc = builder("dummy/path")
        assert enc.feature_dim == 64
        assert enc.num_tokens == 196
        out = enc(torch.zeros(1, 3, 224, 224))
        assert out.shape == (1, 196, 64)

    def test_builder_overrides_apply(self, monkeypatch):
        """num_tokens / feature_dim kwargs override the probed values."""
        import sys

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)

        builder = registry.get_vision_encoder("siglip2")
        enc = builder("dummy/path", num_tokens=42, feature_dim=128)
        assert enc.num_tokens == 42
        assert enc.feature_dim == 128

        builder = registry.get_vision_encoder("clip")
        enc = builder("dummy/path", num_tokens=33, feature_dim=99)
        assert enc.num_tokens == 33
        assert enc.feature_dim == 99

    def test_empty_path_raises(self, monkeypatch):
        import sys

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)

        builder = registry.get_vision_encoder("siglip2")
        with pytest.raises(ValueError, match=r"vision_encoder\.path must be set"):
            builder("")

    def test_falls_back_to_top_level_model_when_no_vision_model(self, monkeypatch):
        """When the loaded HF model lacks a ``.vision_model`` attribute, the
        encoder treats the whole model as the vision tower.
        Uses the SigLIP2 builder paired with a SigLIP-shape fake tower so
        the encoder's ``has_cls_token=False`` matches what the tower
        actually outputs.
        """
        import sys

        class _BareAuto:
            @staticmethod
            def from_pretrained(path: str) -> torch.nn.Module:  # noqa: ARG004
                return _FakeVisionTower(
                    image_size=64, patch_size=16, hidden_size=32, has_cls_token=False
                )

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = _BareAuto  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)

        builder = registry.get_vision_encoder("siglip2")
        enc = builder("dummy/path")
        assert enc.feature_dim == 32
        assert enc.num_tokens == 16

    @staticmethod
    def _install_tower_without_hidden_size(monkeypatch, has_cls_token: bool) -> None:
        """Swap in an ``AutoModel`` whose vision tower's config has no ``hidden_size``."""
        import sys

        class _NoHiddenSizeAuto:
            @staticmethod
            def from_pretrained(path: str) -> torch.nn.Module:  # noqa: ARG004
                tower = _FakeVisionTower(has_cls_token=has_cls_token)
                del tower.config.hidden_size
                wrapper = torch.nn.Module()
                wrapper.vision_model = tower  # type: ignore[attr-defined]
                return wrapper

        fake_mod = type(sys)("transformers")
        fake_mod.AutoModel = _NoHiddenSizeAuto  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)

    @pytest.mark.parametrize(
        ("builder_name", "has_cls_token"), [("siglip2", False), ("clip", True)]
    )
    def test_a_tower_without_hidden_size_asks_for_feature_dim(
        self, monkeypatch, builder_name, has_cls_token
    ):
        """The width of the features is unknown, so the build names the encoder
        path and the key that sets the width rather than passing -1 on."""
        self._install_tower_without_hidden_size(monkeypatch, has_cls_token)
        builder = registry.get_vision_encoder(builder_name)
        with pytest.raises(
            ValueError,
            match=r"vision_encoder\.path = 'org/tower' has no hidden_size in its config, so the "
            r"width of its features is unknown; set vision_encoder\.feature_dim to that width",
        ):
            builder("org/tower")

    @pytest.mark.parametrize(
        ("builder_name", "has_cls_token"), [("siglip2", False), ("clip", True)]
    )
    def test_feature_dim_stands_in_for_a_missing_hidden_size(
        self, monkeypatch, builder_name, has_cls_token
    ):
        self._install_tower_without_hidden_size(monkeypatch, has_cls_token)
        enc = registry.get_vision_encoder(builder_name)("org/tower", feature_dim=64)
        assert enc.feature_dim == 64
        assert enc(torch.zeros(1, 3, 224, 224)).shape == (1, 196, 64)

    def test_a_vlm_build_reports_the_encoder_not_the_adapter(self, monkeypatch):
        """The -1 width used to reach the adapter, which raised
        'MLP2LayerAdapter in_dim and out_dim must be positive'."""
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.config.model import ModelConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import VLMConfig
        from kempnerforge.model.vlm import build_vlm_wrapper

        self._install_tower_without_hidden_size(monkeypatch, has_cls_token=False)
        with pytest.raises(ValueError, match=r"set vision_encoder\.feature_dim"):
            build_vlm_wrapper(
                ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=512),
                VisionEncoderConfig(type="siglip2", path="org/tower"),
                AdapterConfig(),
                VLMConfig(max_text_len=32),
            )
