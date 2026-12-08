"""Vision encoders for VLM training.

A vision encoder turns ``(B, 3, H, W)`` pixel values into a bag of
``(B, num_tokens, feature_dim)`` patch tokens that the VLM adapter maps
into the language-model embedding space.

Encoders register themselves via ``registry.register_vision_encoder``.
Currently shipped:

- ``random`` — small deterministic stub for tests and smoke configs. No
  network access required. Produces reproducible noise for a given seed.
- ``siglip2`` / ``clip`` — thin wrappers around HuggingFace
  ``AutoModel.from_pretrained``. The HF imports are deferred so the
  module is importable on machines without the ``transformers`` package,
  and failures are surfaced with a clear message.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch
import torch.nn as nn

from kempnerforge.config.registry import registry


class VisionEncoder(nn.Module):
    """Base class for vision encoders.

    Subclasses must set ``feature_dim`` and ``num_tokens`` before returning
    from ``__init__`` and implement ``forward(pixel_values)`` to produce a
    ``(B, num_tokens, feature_dim)`` tensor.
    """

    feature_dim: int
    num_tokens: int

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


def _image_hash(image: torch.Tensor) -> int:
    """Return a 64-bit hash of the bytes of one contiguous CPU float32 image."""
    digest = hashlib.blake2b(image.numpy().tobytes(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


class RandomVisionEncoder(VisionEncoder):
    """Deterministic random-token stub.

    Each image's tokens come from a generator seeded with ``seed`` plus a
    hash of that image's float32 values, so the same image produces the same
    tokens at any batch size, batch position or CPU thread count, and on any
    device; independent of model weights so it works under FSDP2 without
    sharding a real encoder.

    Used in tests and in VLM smoke configs.
    """

    def __init__(self, num_tokens: int = 16, feature_dim: int = 768, seed: int = 0) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.feature_dim = feature_dim
        self._seed = seed
        self.register_buffer("_anchor", torch.zeros(1, dtype=torch.float32), persistent=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B = pixel_values.shape[0]
        images = pixel_values.detach().to(device="cpu", dtype=torch.float32).contiguous()
        anchor = self.get_buffer("_anchor")
        out = torch.empty(
            B,
            self.num_tokens,
            self.feature_dim,
            device=pixel_values.device,
            dtype=anchor.dtype,
        )
        for i in range(B):
            gen = torch.Generator(device="cpu")
            gen.manual_seed((int(self._seed) + _image_hash(images[i])) % 2**64)
            out[i] = torch.randn(
                self.num_tokens,
                self.feature_dim,
                generator=gen,
            ).to(device=pixel_values.device, dtype=anchor.dtype)
        return out


@registry.register_vision_encoder("random")
def _build_random(
    path: str = "",
    num_tokens: int | None = None,
    feature_dim: int | None = None,
    **_: Any,
) -> VisionEncoder:
    """Builder for the test stub.

    ``path`` is ignored. When ``num_tokens`` / ``feature_dim`` are None the
    defaults are used.
    """
    return RandomVisionEncoder(
        num_tokens=num_tokens if num_tokens is not None else 16,
        feature_dim=feature_dim if feature_dim is not None else 768,
    )


class _HFVisionEncoder(VisionEncoder):
    """Shared wrapper for HuggingFace vision encoders (SigLIP2, CLIP, ...).

    ``feature_dim`` is the width of the features the tower returns. Left
    ``None``, it is read from the tower config's ``hidden_size``, and a config
    without one raises ``ValueError`` asking for ``vision_encoder.feature_dim``.

    The HF model's vision tower produces patch tokens. CLIP-family towers
    prepend a CLS token at position 0; SigLIP/SigLIP2 towers do not. The
    ``has_cls_token`` flag tells the encoder which architecture it wraps so
    ``num_tokens`` reflects the actual forward output shape, and the
    ``strip_cls`` flag controls whether to drop position 0 before returning.
    ``drop_pooling_head`` removes the tower's attention-pooling head (SigLIP's
    ``head``), which HF runs for a pooled output this encoder discards.
    """

    def __init__(
        self,
        path: str,
        strip_cls: bool = False,
        has_cls_token: bool = True,
        drop_pooling_head: bool = False,
        feature_dim: int | None = None,
    ) -> None:
        super().__init__()
        if strip_cls and not has_cls_token:
            raise ValueError(
                "_HFVisionEncoder: strip_cls=True is meaningless when has_cls_token=False "
                "(nothing to strip). Pass strip_cls=False for SigLIP-style encoders."
            )
        try:
            from transformers import AutoModel
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "Loading HuggingFace vision encoders requires `transformers`. "
                "Install it or use the 'random' encoder for tests."
            ) from e
        if not path:
            raise ValueError(
                "vision_encoder.path must be set for HF-backed vision encoders: set it to the "
                "Hugging Face Hub id or the local directory of the pretrained model"
            )
        model = AutoModel.from_pretrained(path)
        vision_tower = getattr(model, "vision_model", model)
        if drop_pooling_head:
            if not getattr(vision_tower, "use_head", False):
                raise ValueError(f"{path} has no pooling head to drop")
            vision_tower.use_head = False
            del vision_tower.head
        self.vision_tower = vision_tower
        self._strip_cls = strip_cls
        self._has_cls_token = has_cls_token

        cfg = getattr(vision_tower, "config", None)
        image_size = getattr(cfg, "image_size", 224) if cfg is not None else 224
        patch_size = getattr(cfg, "patch_size", 16) if cfg is not None else 16
        hidden = getattr(cfg, "hidden_size", None) if cfg is not None else None
        n_patches = (image_size // patch_size) ** 2
        if feature_dim is None:
            if not hidden:
                raise ValueError(
                    f"The vision tower loaded from vision_encoder.path = {path!r} has no "
                    "hidden_size in its config, so the width of its features is unknown; set "
                    "vision_encoder.feature_dim to that width"
                )
            feature_dim = int(hidden)
        self.feature_dim = feature_dim
        if has_cls_token and not strip_cls:
            self.num_tokens = n_patches + 1
        else:
            self.num_tokens = n_patches

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vision_tower(pixel_values=pixel_values)
        hidden = getattr(out, "last_hidden_state", out)
        if self._strip_cls:
            hidden = hidden[:, 1:, :]
        return hidden


@registry.register_vision_encoder("siglip2")
def _build_siglip2(
    path: str,
    num_tokens: int | None = None,
    feature_dim: int | None = None,
    drop_pooling_head: bool = False,
    **_: Any,
) -> VisionEncoder:
    """Builder for a SigLIP2 vision tower. SigLIP2 has no CLS token."""
    enc = _HFVisionEncoder(
        path,
        strip_cls=False,
        has_cls_token=False,
        feature_dim=feature_dim,
        drop_pooling_head=drop_pooling_head,
    )
    if num_tokens is not None:
        enc.num_tokens = num_tokens
    return enc


@registry.register_vision_encoder("clip")
def _build_clip(
    path: str,
    num_tokens: int | None = None,
    feature_dim: int | None = None,
    **_: Any,
) -> VisionEncoder:
    """Builder for a CLIP ViT vision tower. CLIP output includes a CLS
    token; we strip it so ``num_tokens`` matches the number of image
    patches.
    """
    enc = _HFVisionEncoder(path, strip_cls=True, has_cls_token=True, feature_dim=feature_dim)
    if num_tokens is not None:
        enc.num_tokens = num_tokens
    return enc
