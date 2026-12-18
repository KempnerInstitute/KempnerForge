"""VLM (vision-language model) configuration.

``VLMConfig`` carries the arch-level knobs of the vision-language
model: which architecture to wire (``arch``), the fixed text padding
length, and the freeze policy. The vision encoder and adapter are
described by sibling top-level sections (``VisionEncoderConfig`` in
``config/vision.py``, ``AdapterConfig`` in ``config/adapter.py``).

In TOML, ``[vlm]`` is a top-level section, parallel to ``[model]``,
``[vision_encoder]``, and ``[adapter]``. When ``[vlm]`` is absent the
job is a pure text run.

Architecture is a discriminated union on the ``arch`` field:

- ``"joint_decoder"`` image tokens prepended to the text sequence.
- ``"cross_attention"`` image K/V flows in via separate
  cross-attention blocks at a configurable cadence.
- ``"mot"`` Mixture-of-Transformers: per-modality Q/K/V/O + per-
  modality FFN at every layer, single global self-attention.
- ``"moma"`` Mixture of Modality-Aware Experts: shared Q/K/V/O +
  per-modality MoE FFN groups at every layer. Tokens are routed
  deterministically by modality (level 1) then by a learned
  expert-choice + Sigmoid router within their modality group
  (level 2). Lin et al. 2024 (arXiv:2407.21770).

Each arch gets its own ``VLMConfig`` subclass, registered via
``registry.register_vlm_config``. The TOML loader dispatches on
``arch`` to instantiate the right subclass; programmatic callers use
``VLMConfig.for_arch(arch_name, **fields)``. A config class declares the
parallelism its arch runs under with ``supports_tensor_parallel`` and
``supports_expert_parallel``, which ``JobConfig.validate`` reads. They stay
off for a class derived directly from ``VLMConfig`` until it turns them on,
and a subclass of an in-tree config class inherits that class's answers.

``FreezeSpec`` / ``FreezeStage`` are consumed by
``kempnerforge/training/freeze.py``.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from kempnerforge.config.registry import registry

DEFAULT_MODULE_PATTERNS: dict[str, list[str]] = {
    "transformer": ["transformer", "transformer.*"],
    "vision_encoder": ["vision_encoder", "vision_encoder.*"],
    "adapter": ["adapter", "adapter.*"],
}


def is_parameter_pattern(module: str) -> bool:
    """Whether a ``FreezeSpec.module`` is spelled as a parameter pattern.

    A pattern spells a parameter path or a glob, so it holds a dot or one of ``*?[``; a
    bare word reads as a module alias. This looks at the spelling only: a name that is a
    key of the module pattern map resolves as that alias first, dot or not.

    Args:
        module: The ``FreezeSpec.module`` to classify.

    Returns:
        True when ``module`` holds a dot or one of ``*?[``.
    """
    return any(char in module for char in ".*?[")


@dataclass(frozen=True)
class FreezeSpec:
    """A single freeze directive.

    ``module`` is an alias (key in a pattern map such as
    ``DEFAULT_MODULE_PATTERNS``) or a raw fnmatch pattern matching
    fully-qualified parameter names, which holds a dot or one of ``*?[``
    (see ``is_parameter_pattern``). ``VLMConfig`` refuses a bare word that
    is not one of its aliases.
    """

    module: str
    frozen: bool = True


@dataclass(frozen=True)
class FreezeStage:
    """A freeze directive that applies from ``start_step`` onward.

    Used for staged training recipes where the trainable subset
    changes across training phases. The list of stages on
    ``VLMConfig`` is expected to be in strictly monotonic
    ``start_step`` order. A stage can unfreeze a module that
    ``VLMConfig.freeze`` froze at build; the module then trains from that
    stage on, also after a resume.
    """

    start_step: int
    specs: tuple[FreezeSpec, ...]


@dataclass
class VLMConfig:
    """Base VLM configuration.

    Subclasses register themselves via ``@registry.register_vlm_config``
    and override the ``arch`` field's default. Use
    ``VLMConfig.for_arch(arch_name, **fields)`` to construct
    programmatically; the TOML loader dispatches on ``arch``
    automatically.

    ``JobConfig.validate`` checks the config again before the process group
    starts: it runs the class's ``check()`` method when the class defines one,
    and otherwise runs its ``__post_init__`` again. A subclass whose
    ``__post_init__`` fills or converts a value, logs, appends to a list or
    takes an ``InitVar`` therefore puts its checks, the inherited ones
    included, in a ``check()`` that sets nothing, and calls it from
    ``__post_init__``.

    Field summary (full per-field docs are picked up from autodoc):

    - ``arch`` VLM architecture discriminator. Subclasses set this via
      field default; construction raises when it names an arch that is
      not registered, or one other than the class's own default.
    - ``max_text_len`` fixed text padding length used by ``VLMCollator``.
      Enforces rank-consistent batches under FSDP2.
    - ``tile_grid`` how the image path cuts each image into views: ``0``
      encodes the image as one view; ``n >= 2`` encodes an ``n × n`` grid
      of crops in raster order, preceded by the whole image when
      ``tile_global``. The views travel like a clip's frames.
    - ``tile_global`` whether a tiled image's views start with the whole
      image; ignored when ``tile_grid`` is ``0``.
    - ``freeze`` static freeze specs applied once at build time.
    - ``freeze_schedule`` step-boundary freeze transitions; a stage may
      unfreeze a module the build froze (see ``FreezeStage``).
    - ``module_patterns`` map of module alias (``"transformer"``,
      ``"vision_encoder"``, ``"adapter"``, plus arch-specific additions)
      to fnmatch pattern list.
    """

    arch: str = "joint_decoder"
    max_text_len: int = 512
    tile_grid: int = 0
    tile_global: bool = True
    freeze: list[FreezeSpec] = field(default_factory=lambda: [FreezeSpec("vision_encoder", True)])
    freeze_schedule: list[FreezeStage] = field(default_factory=list)
    module_patterns: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_MODULE_PATTERNS.items()}
    )

    def __post_init__(self) -> None:
        registered = tuple(registry.list_vlm_configs())
        if self.arch not in registered:
            raise ValueError(f"Unknown vlm.arch: {self.arch!r}. Registered: {sorted(registered)}.")
        declared = type(self).declared_arch()
        if self.arch != declared:
            raise ValueError(
                f"vlm.arch={self.arch!r} does not match {type(self).__name__}.arch "
                f"({declared!r}). Each arch has its own config class, so build it "
                "with VLMConfig.for_arch(arch, ...); a registered subclass must default "
                "arch to the name it is registered under."
            )
        if self.max_text_len < 2:
            raise ValueError("vlm.max_text_len must be >= 2 (a caption token plus its target)")
        if self.tile_grid < 0 or self.tile_grid == 1:
            raise ValueError(
                "vlm.tile_grid must be 0 (one view per image) or >= 2 (an n × n grid of "
                f"crops), got {self.tile_grid}"
            )
        if self.freeze_schedule:
            steps = [s.start_step for s in self.freeze_schedule]
            if steps != sorted(steps) or len(steps) != len(set(steps)):
                raise ValueError("vlm.freeze_schedule start_steps must be strictly monotonic")
        specs = [*self.freeze, *(spec for stage in self.freeze_schedule for spec in stage.specs)]
        unknown = sorted(
            {
                spec.module
                for spec in specs
                if spec.module not in self.module_patterns and not is_parameter_pattern(spec.module)
            }
        )
        if unknown:
            raise ValueError(
                f"vlm.freeze and vlm.freeze_schedule name {unknown}, which are neither module "
                f"aliases ({sorted(self.module_patterns)}) nor parameter patterns, which hold a "
                "dot or one of *?["
            )

    def residual_stream_image_tokens(self, num_tokens: int) -> int:
        """Number of image tokens this arch places in the residual stream.

        Used by ``JobConfig`` to validate that ``model.max_seq_len`` and
        ``train.seq_len`` are large enough to fit
        ``residual_stream_image_tokens + max_text_len`` along the
        attention sequence dimension.

        - Joint-Decoder / MoT: ``num_tokens`` (image tokens prepended to
          text).
        - Cross-Attention: ``0`` (residual stream is text-only; image
          features flow side-channel into CA blocks).

        Args:
            num_tokens: The vision encoder's resolved ``num_tokens``.
                Pass ``0`` when it is not known yet (the "infer at build
                time" sentinel); cross-checks that depend on a concrete
                value will skip and re-run at build time.
        """
        return num_tokens

    @property
    def views_per_image(self) -> int:
        """Views the encoder sees per image: one, or the grid's crops plus the whole image."""
        if self.tile_grid == 0:
            return 1
        return self.tile_grid * self.tile_grid + int(self.tile_global)

    @property
    def is_generative(self) -> bool:
        """Whether this arch can autoregressively generate token-by-token.

        Generation-only consumers, such as evaluation harnesses, query
        this to fail fast on arches that cannot decode autoregressively.
        Defaults to ``True`` (the common case); a non-causal arch
        overrides it to ``False`` (see ``MoMaConfig``).
        """
        return True

    @property
    def supports_tensor_parallel(self) -> bool:
        """Whether this arch runs under tensor parallelism (``distributed.tp > 1``).

        ``False`` for a class derived directly from ``VLMConfig``, so ``JobConfig.validate``
        refuses tensor parallelism for its arch until the class overrides this to return
        ``True``, once the arch has been checked under it. A subclass of an in-tree config
        class inherits that class's answer, and ``VLMConfig`` itself builds the joint decoder
        and answers as ``JointDecoderConfig`` does. An arch that opts in still runs without
        sequence parallelism, which ``JobConfig.validate`` refuses for every VLM.
        """
        return type(self) is VLMConfig

    @property
    def supports_expert_parallel(self) -> bool:
        """Whether this arch runs under expert parallelism (``distributed.ep > 1``).

        ``False`` for a class derived directly from ``VLMConfig``, so ``JobConfig.validate``
        refuses expert parallelism for its arch until the class overrides this to return
        ``True``, once the arch has been checked under it. A subclass of an in-tree config
        class inherits that class's answer, and ``VLMConfig`` itself builds the joint decoder
        and answers as ``JointDecoderConfig`` does.
        """
        return type(self) is VLMConfig

    @property
    def tensor_parallel_refusal(self) -> str:
        """Why this arch does not run tensor parallelism, for ``JobConfig.validate``'s error.

        Read only when ``supports_tensor_parallel`` is ``False``. The default names that
        property; an arch known not to run under tensor parallelism says why instead.
        """
        return (
            f"{type(self).__name__}.supports_tensor_parallel is False, the default for an arch "
            "that has not been checked under tensor parallelism; once it has, override the "
            "property to return True."
        )

    @property
    def expert_parallel_refusal(self) -> str:
        """Why this arch does not run expert parallelism, for ``JobConfig.validate``'s error.

        Read only when ``supports_expert_parallel`` is ``False``. The default names that
        property; an arch known not to run under expert parallelism says why instead.
        """
        return (
            f"{type(self).__name__}.supports_expert_parallel is False, the default for an arch "
            "that has not been checked under expert parallelism; once it has, override the "
            "property to return True."
        )

    @classmethod
    def declared_arch(cls) -> str:
        """The ``arch`` default this class declares, which its configs must carry.

        Read from the dataclass field, not the class attribute: that is a slot
        descriptor on a ``slots=True`` subclass, and the base's default when a
        subclass sets ``arch`` with a ``default_factory``.

        Raises:
            TypeError: the class declares ``arch`` without a default.
        """
        arch = next(f for f in fields(cls) if f.name == "arch")
        if arch.default_factory is not MISSING:
            return arch.default_factory()
        if arch.default is MISSING:
            raise TypeError(
                f"{cls.__name__} declares arch without a default; default it to the name "
                "the class is registered under"
            )
        return arch.default

    @classmethod
    def for_arch(cls, arch: str, **kwargs: Any) -> VLMConfig:
        """Resolve ``arch`` to a registered subclass and instantiate.

        Raises:
            ValueError: ``arch`` is not registered.

        Example:
            >>> cfg = VLMConfig.for_arch(
            ...     "cross_attention",
            ...     max_text_len=2048,
            ...     cross_attention_every_n_layers=4,
            ... )
        """
        try:
            sub = registry.get_vlm_config(arch)
        except KeyError as e:
            raise ValueError(
                f"Unknown vlm.arch: {arch!r}. Registered: {sorted(registry.list_vlm_configs())}."
            ) from e
        return sub(**kwargs)


@registry.register_vlm_config("joint_decoder")
@dataclass
class JointDecoderConfig(VLMConfig):
    """Joint-Decoder: image tokens prepended to the text sequence.

    No additional fields beyond ``VLMConfig``. The arch is wired
    through ``VLMWrapper`` + ``ModalityContext.prefix_embeds`` +
    ``output_slice``.
    """

    arch: str = "joint_decoder"

    @property
    def supports_tensor_parallel(self) -> bool:
        """The tensor-parallel plan shards the transformer blocks."""
        return True

    @property
    def supports_expert_parallel(self) -> bool:
        """Expert parallelism partitions the experts of the transformer blocks' MoE layers."""
        return True


@registry.register_vlm_config("cross_attention")
@dataclass
class CrossAttentionConfig(VLMConfig):
    """Cross-Attention: image K/V flows into separate cross-attention
    blocks inserted at a configurable cadence.

    The CA-specific module alias ``"cross_attention"`` is added to
    ``module_patterns`` so freeze targeting works out of the box.
    """

    arch: str = "cross_attention"
    cross_attention_every_n_layers: int = 4
    cross_attention_n_heads: int = 0
    cross_attention_n_kv_heads: int = 0
    module_patterns: dict[str, list[str]] = field(
        default_factory=lambda: {
            **{k: list(v) for k, v in DEFAULT_MODULE_PATTERNS.items()},
            "cross_attention": [
                "transformer.cross_attention_layers",
                "transformer.cross_attention_layers.*",
            ],
        }
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.cross_attention_every_n_layers <= 0:
            raise ValueError(
                "vlm.cross_attention_every_n_layers must be positive "
                f"(got {self.cross_attention_every_n_layers})"
            )
        if self.cross_attention_n_heads < 0 or self.cross_attention_n_kv_heads < 0:
            raise ValueError(
                "vlm.cross_attention_n_heads and cross_attention_n_kv_heads must be non-negative"
            )

    @property
    def supports_tensor_parallel(self) -> bool:
        """The tensor-parallel plan shards the transformer and the cross-attention blocks.

        ``JobConfig.validate`` also asks the resolved cross-attention head counts to divide
        by ``distributed.tp``.
        """
        return True

    @property
    def supports_expert_parallel(self) -> bool:
        """Expert parallelism partitions the transformer blocks' experts; the
        cross-attention blocks stay dense."""
        return True

    def residual_stream_image_tokens(self, num_tokens: int) -> int:  # noqa: ARG002
        """Cross-Attention does not extend the residual stream.

        Image features flow as K/V into separate CrossAttentionBlocks;
        the residual itself carries text only. So the seq_len cross-check
        skips ``num_tokens`` and just enforces ``seq_len >= max_text_len``.
        The ``num_tokens`` argument is accepted for signature parity with
        the base method but ignored.
        """
        return 0

    def resolved_heads(self, model_n_heads: int) -> tuple[int, int]:
        """Resolve zero-defaults against the text backbone's head count.

        Returns ``(n_heads, n_kv_heads)`` such that the
        ``CrossAttentionBlock`` constructor never observes 0.

        Resolution rule:

        - ``n_heads = self.cross_attention_n_heads or model_n_heads``
        - ``n_kv_heads = self.cross_attention_n_kv_heads or n_heads``
        """
        if model_n_heads <= 0:
            raise ValueError(f"model_n_heads must be positive (got {model_n_heads})")
        n_heads = self.cross_attention_n_heads or model_n_heads
        n_kv_heads = self.cross_attention_n_kv_heads or n_heads
        return n_heads, n_kv_heads


@registry.register_vlm_config("mot")
@dataclass
class MoTConfig(VLMConfig):
    """Mixture-of-Transformers: per-modality Q/K/V/O projections + per-
    modality FFN at every layer; single global self-attention mixes all
    modality streams (Liang et al. 2024, Algorithm 1).

    Image tokens are prepended to the text sequence in the residual
    stream (image-then-text concat order). ``modality_ids`` tags every
    position with its source modality; the operator routes per-token
    through the per-modality projection / FFN copy for that position.

    The MoT-specific module alias ``"mot"`` is added to
    ``module_patterns`` so freeze targeting works out of the box:
    ``FreezeSpec("mot", True)`` freezes the per-modality main stack
    (``transformer.layers.*``) without touching the embedding /
    output head / final norms.
    """

    arch: str = "mot"
    mot_modalities: tuple[str, ...] = ("image", "text")
    mot_image_n_heads: int = 0
    mot_image_n_kv_heads: int = 0
    mot_warm_start_from_text: bool = False
    mot_warm_start_path: str = ""
    module_patterns: dict[str, list[str]] = field(
        default_factory=lambda: {
            **{k: list(v) for k, v in DEFAULT_MODULE_PATTERNS.items()},
            "mot": [
                "transformer.layers",
                "transformer.layers.*",
            ],
        }
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.mot_modalities) < 2:
            raise ValueError(
                f"vlm.mot_modalities must have at least 2 entries (got {self.mot_modalities!r})"
            )
        if "text" not in self.mot_modalities:
            raise ValueError(
                f"vlm.mot_modalities must include 'text' (got {self.mot_modalities!r})"
            )
        if "image" not in self.mot_modalities:
            raise ValueError(
                f"vlm.mot_modalities must include 'image' (got {self.mot_modalities!r})"
            )
        if len(set(self.mot_modalities)) != len(self.mot_modalities):
            raise ValueError(
                f"vlm.mot_modalities must not contain duplicates (got {self.mot_modalities!r})"
            )
        if self.mot_image_n_heads < 0 or self.mot_image_n_kv_heads < 0:
            raise ValueError("vlm.mot_image_n_heads and mot_image_n_kv_heads must be non-negative")
        if self.mot_warm_start_from_text and not self.mot_warm_start_path:
            raise ValueError(
                "vlm.mot_warm_start_from_text=True requires vlm.mot_warm_start_path to be a "
                "non-empty filesystem path to a torch-saved JD or text-only state dict"
            )

    @property
    def tensor_parallel_refusal(self) -> str:
        """MoT keeps ``supports_tensor_parallel`` off: the plan does not cover ``MoTBlock``."""
        return (
            "the tensor-parallel plan is keyed on TransformerBlock's module names, and MoTBlock "
            "renames the attention modules (attn_norm, attn) and holds mlp_norm and mlp as "
            "per-modality ModuleDicts, so the build fails or no parameter is sharded."
        )

    @property
    def expert_parallel_refusal(self) -> str:
        """MoT keeps ``supports_expert_parallel`` off: the expert-parallel FSDP2 wrap does not
        cover ``MoTBlock``."""
        return (
            "the FSDP2 wrap for expert-parallel blocks expects layer.attention and layer.mlp, "
            "and MoTBlock names its attention attn and keeps its FFNs per modality, so a MoT "
            "model with experts fails to build."
        )

    def residual_stream_image_tokens(self, num_tokens: int) -> int:
        """MoT prepends ``num_tokens`` image tokens to the text sequence
        (same residual-stream layout as Joint-Decoder).
        """
        return num_tokens

    def resolved_image_heads(
        self, model_n_heads: int, model_n_kv_heads: int = 0
    ) -> tuple[int, int]:
        """Resolve zero-defaults against the text backbone's head counts.

        Returns ``(n_heads, n_kv_heads)`` such that the operator's
        per-modality projection sizes are never built from 0.

        Resolution rule:

        - ``n_heads = self.mot_image_n_heads or model_n_heads``
        - ``n_kv_heads = self.mot_image_n_kv_heads or model_n_kv_heads or n_heads``

        v1 note: the global-SDPA design requires equal head counts
        across modalities; ``Transformer.__init__`` asserts the
        resolved tuple matches the text backbone (raise on per-modality
        override). Field is present so a future per-modality relaxation
        can land without a config-shape change.
        """
        if model_n_heads <= 0:
            raise ValueError(f"model_n_heads must be positive (got {model_n_heads})")
        n_heads = self.mot_image_n_heads or model_n_heads
        n_kv_heads = self.mot_image_n_kv_heads or model_n_kv_heads or n_heads
        return n_heads, n_kv_heads


@registry.register_vlm_config("moma")
@dataclass
class MoMaConfig(VLMConfig):
    """Mixture of Modality-Aware Experts (MoMa): shared self-attention +
    per-modality MoE FFN groups (Lin et al. 2024, arXiv:2407.21770).

    Each transformer layer is a pre-norm block with:

    - Standard ``Attention`` (one set of Q/K/V/O across modalities) running a
      single global SDPA over the concatenated image+text sequence.
    - A ``MoMaFFN`` that routes tokens in two stages:

      1. Deterministic by modality (level 1): token's ``modality_ids`` value
         selects which modality expert group processes it.
      2. Learned expert-choice + Sigmoid (level 2): within the modality
         group, each expert independently picks its top-k tokens by sigmoid
         score (with optional Gumbel-Sigmoid noise during training; paper
         Eq. 5). Token output is the sum of selected experts' outputs
         weighted by their sigmoid scores.

    Image tokens are prepended to the text sequence (same residual layout as
    Joint-Decoder and MoT). ``modality_ids`` tags every position; the FFN
    uses these tags for scatter/gather dispatch (works for arbitrary
    interleaved layouts, not just image-prefix).

    Differs from ``"mot"``: MoT has per-modality Q/K/V/O *and* per-modality
    FFN. MoMa has shared Q/K/V/O and per-modality MoE FFN groups (multiple
    experts per modality, learned routing within each group).

    Inference note: expert-choice routing is non-causal (each expert's
    top-k depends on all tokens in the batch). v1 supports training only;
    autoregressive generation requires auxiliary routers (paper §2.4),
    deferred to a follow-up.

    The MoMa-specific module alias ``"moma"`` is added to
    ``module_patterns`` so freeze targeting works out of the box:
    ``FreezeSpec("moma", True)`` freezes the per-modality MoE stack
    (``transformer.layers.*``) without touching the embedding, output head,
    or final norm.
    """

    arch: str = "moma"
    moma_modalities: tuple[str, ...] = ("image", "text")
    moma_experts_per_modality: dict[str, int] = field(
        default_factory=lambda: {"image": 4, "text": 4}
    )
    moma_capacity_factor: float = 0.0
    moma_gumbel_noise: bool = True
    module_patterns: dict[str, list[str]] = field(
        default_factory=lambda: {
            **{k: list(v) for k, v in DEFAULT_MODULE_PATTERNS.items()},
            "moma": [
                "transformer.layers",
                "transformer.layers.*",
            ],
        }
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.moma_modalities) < 2:
            raise ValueError(
                f"vlm.moma_modalities must have at least 2 entries (got {self.moma_modalities!r})"
            )
        if "text" not in self.moma_modalities:
            raise ValueError(
                f"vlm.moma_modalities must include 'text' (got {self.moma_modalities!r})"
            )
        if "image" not in self.moma_modalities:
            raise ValueError(
                f"vlm.moma_modalities must include 'image' (got {self.moma_modalities!r})"
            )
        if len(set(self.moma_modalities)) != len(self.moma_modalities):
            raise ValueError(
                f"vlm.moma_modalities must not contain duplicates (got {self.moma_modalities!r})"
            )
        missing = set(self.moma_modalities) - set(self.moma_experts_per_modality.keys())
        if missing:
            raise ValueError(
                f"vlm.moma_experts_per_modality missing entries for {sorted(missing)} "
                f"(got {self.moma_experts_per_modality!r}, need keys for all "
                f"moma_modalities {self.moma_modalities!r})"
            )
        extra = set(self.moma_experts_per_modality.keys()) - set(self.moma_modalities)
        if extra:
            raise ValueError(
                f"vlm.moma_experts_per_modality has unknown modality keys {sorted(extra)} "
                f"(allowed: {sorted(self.moma_modalities)})"
            )
        for m, n in self.moma_experts_per_modality.items():
            if n <= 0:
                raise ValueError(
                    f"vlm.moma_experts_per_modality[{m!r}] must be positive "
                    f"(got {n}). For dense per-modality FFN use arch='mot' instead."
                )
        if self.moma_capacity_factor < 0:
            raise ValueError(
                f"vlm.moma_capacity_factor must be >= 0 (got {self.moma_capacity_factor})"
            )

    def residual_stream_image_tokens(self, num_tokens: int) -> int:
        """MoMa prepends ``num_tokens`` image tokens to the text sequence
        (same residual-stream layout as Joint-Decoder).
        """
        return num_tokens

    @property
    def is_generative(self) -> bool:
        return False

    @property
    def supports_tensor_parallel(self) -> bool:
        """The tensor-parallel plan shards the shared attention and splits every expert's
        hidden dim, which must divide by ``distributed.tp``. The routers stay whole, and in
        training every tensor-parallel rank adds the routing noise of the group's first rank,
        so all of them pick the same tokens."""
        return True

    @property
    def expert_parallel_refusal(self) -> str:
        """MoMa keeps ``supports_expert_parallel`` off: its expert groups are not ``MoEMLP``
        modules."""
        return (
            "apply_expert_parallel partitions MoEMLP experts only, and MoMa's per-modality "
            "expert groups need an EP-aware dispatch that is not wired yet, so every rank would "
            "keep every expert."
        )

    def effective_capacity_factor(self, modality: str) -> float:
        """Resolve the per-expert capacity factor for ``modality``.

        Paper default (``moma_capacity_factor == 0``): return
        ``1 / |E^M|`` so each expert sees the average load per modality
        (perfect balance under expert-choice routing). Explicit positive
        values pass through unchanged.
        """
        if self.moma_capacity_factor > 0:
            return self.moma_capacity_factor
        return 1.0 / self.moma_experts_per_modality[modality]
