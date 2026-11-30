"""Vision-encoder configuration.

``VisionEncoderConfig`` selects and parameterizes the vision encoder
that the ``VLMWrapper`` composes alongside the text backbone and
adapter. It is a top-level section in TOML (``[vision_encoder]``),
sibling to ``[model]``, ``[adapter]``, and ``[vlm]``.

Field summary:

- ``type`` selects the encoder by registry key
  (see ``registry.register_vision_encoder``). Defaults to ``"random"``
  for tests; production configs set ``"siglip2"`` / ``"clip"`` etc.
- ``path`` is the HF Hub id or local path passed to the encoder
  builder. The ``"random"`` stub never reads it, so a non-empty path with
  that type, the default, is refused here: it would otherwise train on random
  features in place of the encoder the path names. ``JobConfig.validate``
  refuses an empty path for the HF-backed ``"siglip2"`` and ``"clip"``.
- ``feature_dim`` is the output feature dim of the encoder. ``0`` means
  "infer from the encoder at build time"; an HF-backed encoder reads its
  model config's ``hidden_size``, and its build raises when that is
  missing, asking for ``feature_dim``.
- ``num_tokens`` is the number of image tokens the encoder produces per
  image. ``0`` means "infer at build time". When ``> 0`` it is cross-
  checked against ``model.max_seq_len`` at config time inside
  ``JobConfig.__post_init__``.
- ``mixed_precision`` is the dtype the encoder computes in (``"bf16"`` or
  ``"fp32"``), independent of ``train.mixed_precision``, for image and video
  runs alike, also under the ``torch.autocast`` that
  ``train.fp32_master_weights`` runs without an FSDP2 wrap. Its parameters,
  gradients and optimizer state keep the dtype the encoder was loaded in, on
  any number of GPUs. Its floating-point buffers are cast to the set dtype,
  so a checkpoint holds them in it. Unset, the encoder keeps the default:
  an FSDP2-wrapped encoder computes in the language model's dtype, and an
  unwrapped one in its loaded dtype, with that autocast reaching its
  matmuls where it runs. It applies to the training build
  (``build_parallel_model``); ``build_vlm_wrapper`` leaves every dtype to
  its caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from kempnerforge.config.registry import registry

if TYPE_CHECKING:
    import torch


@dataclass
class VisionEncoderConfig:
    """Configuration for the vision encoder component of a VLM."""

    type: str = "random"
    path: str = ""
    feature_dim: int = 0
    num_tokens: int = 0
    mixed_precision: Literal["bf16", "fp32"] | None = None

    def __post_init__(self) -> None:
        import kempnerforge.model.vision  # noqa: F401, PLC0415

        registered = tuple(registry.list_vision_encoders())
        if self.type not in registered:
            raise ValueError(
                f"Unknown vision_encoder.type: {self.type!r}. Registered: {sorted(registered)}."
            )
        if self.type == "random" and self.path:
            others = sorted(name for name in registered if name != "random")
            raise ValueError(
                f"vision_encoder.path = {self.path!r} is set, but vision_encoder.type is "
                "'random' (the default when type is not set), the test encoder, which never "
                "reads a path. Set vision_encoder.type to the encoder the path names (one of "
                f"{others}), or clear vision_encoder.path to use the random encoder."
            )
        if self.feature_dim < 0:
            raise ValueError(
                f"vision_encoder.feature_dim must be non-negative (got {self.feature_dim})"
            )
        if self.num_tokens < 0:
            raise ValueError(
                f"vision_encoder.num_tokens must be non-negative (got {self.num_tokens})"
            )
        if self.mixed_precision not in (None, "bf16", "fp32"):
            raise ValueError(
                "vision_encoder.mixed_precision must be one of ['bf16', 'fp32'] "
                f"or unset (got {self.mixed_precision!r})"
            )

    @property
    def compute_dtype(self) -> torch.dtype | None:
        """The dtype the encoder computes in, or ``None`` when ``mixed_precision`` is unset."""
        if self.mixed_precision is None:
            return None
        import torch

        return {"bf16": torch.bfloat16, "fp32": torch.float32}[self.mixed_precision]
