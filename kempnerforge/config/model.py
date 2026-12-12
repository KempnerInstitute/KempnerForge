"""Model architecture configuration."""

from __future__ import annotations

import copy
import functools
import logging
import math
import warnings
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from kempnerforge.config.registry import registry


class NormType(StrEnum):
    rmsnorm = "rmsnorm"
    layernorm = "layernorm"


class Activation(StrEnum):
    silu = "silu"
    gelu = "gelu"
    relu = "relu"


CORE_MLP_KEY_ACTIVATIONS: dict[str, Activation] = {
    "swiglu": Activation.silu,
    "standard_gelu": Activation.gelu,
    "standard_relu": Activation.relu,
}

CORE_MODEL_TYPE = "transformer"

CORE_MOE_TYPE = "standard"

LATENT_MOE_TYPE = "latent"

CORE_MOE_TYPES = (CORE_MOE_TYPE, LATENT_MOE_TYPE)

LATENT_DIM_MULTIPLE = 8

CORE_ROUTERS = ("softmax_topk", "sigmoid_topk")

FLEX_BLOCK_SIZE = 128

FLEX_MIN_HEAD_DIM = 16

FLASH_ATTENTION_IMPLS = ("FA3",)

GROUPED_MM_DIM_MULTIPLE = 8
"""``torch._grouped_mm`` needs each row of a bf16 or fp16 operand to span a multiple of 16
bytes, so every width the MoE experts multiply at must be a multiple of this."""


@dataclass
class MoEConfig:
    """Mixture-of-Experts settings: ``ModelConfig.moe``, the ``[model.moe]`` TOML table.

    ``num_experts > 0`` makes every ``frequency``-th block an MoE layer whose router sends
    each token to ``top_k`` of ``num_experts`` experts. The default, 0, builds a dense
    model, and ``__post_init__`` then checks none of the fields.

    ``type`` names the MoE layer, a builder registered under ``moe``: one of core's
    ``CORE_MOE_TYPES`` or a plugin's. ``router`` names a router registered under ``router``:
    one of core's ``CORE_ROUTERS`` or a plugin's. ``JobConfig`` refuses either name when
    nothing registers it on an MoE model, and any ``type`` but ``CORE_MOE_TYPE`` on a MoMa
    run, whose experts the registry does not build.

    ``latent_dim`` is the width the routed experts of a ``LATENT_MOE_TYPE`` layer run at:
    each routed token is projected from ``ModelConfig.dim`` down to it before dispatch, and
    the weighted sum of its experts' outputs back up. That type needs a positive multiple of
    ``LATENT_DIM_MULTIPLE``, at most ``ModelConfig.dim``, and every other type leaves it at
    0 (see ``validate_latent_dim``).
    """

    num_experts: int = 0
    top_k: int = 2
    frequency: int = 1
    router: str = "softmax_topk"
    shared_experts: int = 0
    aux_loss_weight: float = 0.01
    capacity_factor: float = 0.0
    sequence_aux_loss_weight: float = 0.0
    gradient_scale: bool = False
    bias_schedule: str = "constant"
    packed_experts: bool = False
    expert_ffn_multiplier: float = 1.0
    router_z_loss_weight: float = 0.0
    type: str = CORE_MOE_TYPE
    latent_dim: int = 0

    def __post_init__(self) -> None:
        if self.num_experts <= 0:
            return
        if self.top_k <= 0:
            raise ValueError("moe.top_k must be positive when moe.num_experts > 0")
        if self.top_k > self.num_experts:
            raise ValueError(
                f"moe.top_k ({self.top_k}) must be <= moe.num_experts ({self.num_experts})"
            )
        if self.frequency <= 0:
            raise ValueError("moe.frequency must be positive")
        if self.sequence_aux_loss_weight < 0:
            raise ValueError("moe.sequence_aux_loss_weight must be non-negative")
        if self.bias_schedule not in ("constant", "cosine_decay", "linear_warmup"):
            raise ValueError(
                f"Unknown moe.bias_schedule: '{self.bias_schedule}'. "
                "Options: 'constant', 'cosine_decay', 'linear_warmup'"
            )
        if self.expert_ffn_multiplier <= 0:
            raise ValueError("moe.expert_ffn_multiplier must be positive")
        if self.shared_experts < 0:
            raise ValueError(
                f"moe.shared_experts must be >= 0, got {self.shared_experts}. Set it to the "
                "number of shared experts every token goes through, or 0 for none."
            )
        if self.router_z_loss_weight < 0:
            raise ValueError("moe.router_z_loss_weight must be non-negative")
        self.validate_latent_dim()

    def validate_latent_dim(self, dim: int | None = None) -> None:
        """Refuse a ``latent_dim`` that ``type`` cannot run with.

        ``LATENT_MOE_TYPE`` needs a positive multiple of ``LATENT_DIM_MULTIPLE``, since its
        routed experts run through grouped GEMMs whose bf16 and fp16 rows must span a
        multiple of 16 bytes, and at most ``dim``, the model width, when it is given. Every
        other type leaves ``latent_dim`` at 0. A dense config (``num_experts = 0``) checks
        nothing. ``__post_init__`` runs this without ``dim``, ``ModelConfig`` with it, and
        ``JobConfig.validate`` again for a config changed after it was built.

        Raises:
            ValueError: ``latent_dim`` does not fit ``type``, or exceeds ``dim``.
        """
        if self.num_experts <= 0:
            return
        if self.type != LATENT_MOE_TYPE:
            if self.latent_dim != 0:
                raise ValueError(
                    f"moe.latent_dim = {self.latent_dim} is read only with moe.type = "
                    f"{LATENT_MOE_TYPE!r}, and moe.type = {self.type!r}. Set moe.type = "
                    f"{LATENT_MOE_TYPE!r} to run the routed experts at that width, or leave "
                    "moe.latent_dim at 0."
                )
            return
        if self.latent_dim < 1 or self.latent_dim % LATENT_DIM_MULTIPLE:
            raise ValueError(
                f"moe.latent_dim must be a positive multiple of {LATENT_DIM_MULTIPLE} with "
                f"moe.type = {LATENT_MOE_TYPE!r}, got {self.latent_dim}: it is the width the "
                "routed experts run at, at most model.dim, and their grouped GEMMs take rows "
                "of a multiple of 16 bytes in bf16 and fp16."
            )
        if dim is not None and self.latent_dim > dim:
            raise ValueError(
                f"moe.latent_dim ({self.latent_dim}) must be <= dim ({dim}): the "
                f"{LATENT_MOE_TYPE!r} MoE layer projects each routed token from dim down to "
                "latent_dim"
            )


FLAT_MOE_KEYS: dict[str, str] = {
    "num_experts": "num_experts",
    "moe_top_k": "top_k",
    "moe_frequency": "frequency",
    "moe_router": "router",
    "moe_shared_experts": "shared_experts",
    "moe_aux_loss_weight": "aux_loss_weight",
    "moe_capacity_factor": "capacity_factor",
    "moe_sequence_aux_loss_weight": "sequence_aux_loss_weight",
    "moe_gradient_scale": "gradient_scale",
    "moe_bias_schedule": "bias_schedule",
    "moe_packed_experts": "packed_experts",
    "moe_expert_ffn_multiplier": "expert_ffn_multiplier",
    "moe_router_z_loss_weight": "router_z_loss_weight",
}


def nest_flat_moe_keys(table: dict[str, Any], prefix: str = "") -> tuple[dict[str, Any], list[str]]:
    """Move the flat MoE keys of ``table``, a ``ModelConfig``'s settings, into its ``moe``.

    The flat keys, ``FLAT_MOE_KEYS``, are the deprecated names ``ModelConfig`` gave the
    ``MoEConfig`` fields before they moved into ``ModelConfig.moe``. ``moe`` may be absent,
    a table of ``MoEConfig`` settings or a ``MoEConfig``, which the result keeps; otherwise
    the result's ``moe`` is a table with the flat keys' values added. ``table`` is left as
    it is. ``prefix``, such as ``"model."``, starts each name an error gives.

    Returns:
        The settings with the flat keys moved, and the flat keys ``table`` held.

    Raises:
        ValueError: A flat key and ``moe`` set the same field to different values, or
            ``moe`` is neither a table nor a ``MoEConfig``.
    """
    flat = [key for key in FLAT_MOE_KEYS if key in table]
    if not flat:
        return table, []
    moe = table.get("moe")
    if "moe" in table and not isinstance(moe, (dict, MoEConfig)):
        raise ValueError(f"{prefix}moe must be a MoEConfig or a table of its settings, got {moe!r}")
    merged = copy.copy(moe) if isinstance(moe, dict) else {}
    for key in flat:
        name, value = FLAT_MOE_KEYS[key], table[key]
        if isinstance(moe, MoEConfig) or name in merged:
            given = getattr(moe, name) if isinstance(moe, MoEConfig) else merged[name]
            if given != value:
                raise ValueError(
                    f"{prefix}{key} = {value!r} and {prefix}moe.{name} = {given!r} set the "
                    f"same field: {prefix}{key} is the deprecated name of {prefix}moe.{name}, "
                    f"so set {prefix}moe.{name} alone"
                )
        merged[name] = value
    nested = {key: value for key, value in table.items() if key not in FLAT_MOE_KEYS}
    nested["moe"] = moe if isinstance(moe, MoEConfig) else merged
    return nested, flat


def flat_moe_keys_renamed(keys: list[str], prefix: str = "") -> str:
    """Each of the flat MoE ``keys`` with the name that replaces it, as ``a -> moe.b``."""
    return ", ".join(f"{prefix}{key} -> {prefix}moe.{FLAT_MOE_KEYS[key]}" for key in keys)


def _flat_moe_alias(key: str) -> property:
    """A read-only ``ModelConfig`` property for the flat MoE name ``key``, which warns."""
    name = FLAT_MOE_KEYS[key]

    def read(self: ModelConfig) -> Any:
        warnings.warn(
            f"ModelConfig.{key} is deprecated and will be removed; read "
            f"ModelConfig.moe.{name} instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(self.moe, name)

    def write(self: ModelConfig, value: Any) -> None:
        raise AttributeError(
            f"ModelConfig.{key} is a read-only deprecated name: set ModelConfig.moe.{name}"
        )

    return property(read, write, doc=f"Deprecated: reads ``moe.{name}`` with a warning.")


@dataclass
class ModelConfig:
    """Architecture hyperparameters for a transformer model.

    ``activation`` is an ``Activation`` member, or the name of an MLP a plugin registered
    under ``mlp``. Core's own ``mlp`` keys (``CORE_MLP_KEY_ACTIVATIONS``) are rejected in
    favor of the activation that selects each, and a plugin's MLP is rejected with
    ``moe.num_experts > 0``: the MoE expert kernels compute core's SwiGLU or standard MLP.
    ``norm_type`` is a ``NormType`` member, or the name of a norm a plugin registered under
    ``norm``.

    ``flash_attention_impl`` names a PyTorch prototype flash-attention implementation
    (``FLASH_ATTENTION_IMPLS``: ``"FA3"``, FlashAttention-3) to run behind SDPA's flash
    backend in place of its default FlashAttention-2, so it needs ``attention_backend="sdpa"``
    and ``sdpa_backend="flash"``. ``None`` leaves PyTorch's default. The setup of a run
    activates it once per process (``kempnerforge.training.runtime.apply_flash_attention_impl``).

    ``model_type`` names a builder registered under ``model``: core's ``Transformer``
    (``CORE_MODEL_TYPE``) or a plugin's model. Only a text run without pipeline
    parallelism looks it up; a VLM run and a pipeline-parallel run build core's
    ``Transformer``. ``JobConfig`` refuses a name nothing registers, and any name but
    ``CORE_MODEL_TYPE`` on those two runs.

    ``sliding_window`` limits every layer's causal attention to the last
    ``sliding_window`` positions, the query's own included; ``None`` attends to every
    earlier position. A window that covers all of a forward's keys builds no mask there,
    so one of at least ``max_seq_len`` never binds. ``JobConfig`` refuses it on a VLM
    run, and the MoT model refuses it when it is built.

    ``moe`` holds the Mixture-of-Experts settings (``MoEConfig``); a dict given for it is
    built into one, so ``ModelConfig(**dataclasses.asdict(config))`` rebuilds ``config``,
    and any other value is refused. On an MoE model, ``moe.latent_dim`` may be at most
    ``dim``.
    The flat names these settings had before, ``num_experts`` and ``moe_*``
    (``FLAT_MOE_KEYS``), are deprecated: as keywords they move into ``moe`` with a
    ``DeprecationWarning`` (see ``nest_flat_moe_keys``), and as attributes they are
    read-only properties that read ``moe`` with one.

    The standard MoE layer (``moe.type = CORE_MOE_TYPE``) needs a ``dim`` that is a multiple
    of ``GROUPED_MM_DIM_MULTIPLE`` when its experts compute in bf16 or fp16 (see
    ``check_grouped_mm_dims``); ``JobConfig.validate`` checks it against the run's compute
    dtype. A ``LATENT_MOE_TYPE`` layer's routed experts multiply at ``moe.latent_dim``
    instead, which ``MoEConfig.validate_latent_dim`` holds to a multiple of
    ``LATENT_DIM_MULTIPLE``.
    """

    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int | None = None
    head_dim_override: int = 0
    vocab_size: int = 32000
    ffn_dim_multiplier: float = 1.0
    ffn_hidden_dim: int | None = None
    norm_type: NormType = NormType.rmsnorm
    norm_eps: float = 1e-5
    activation: Activation = Activation.silu
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    tie_embeddings: bool = False
    qk_norm: bool = False
    init_std: float = 0.02
    model_type: str = CORE_MODEL_TYPE
    sdpa_backend: str = "auto"
    flash_attention_impl: str | None = None
    attention_backend: str = "sdpa"
    sliding_window: int | None = None

    moe: MoEConfig = field(default_factory=MoEConfig)

    num_experts = _flat_moe_alias("num_experts")
    moe_top_k = _flat_moe_alias("moe_top_k")
    moe_frequency = _flat_moe_alias("moe_frequency")
    moe_router = _flat_moe_alias("moe_router")
    moe_shared_experts = _flat_moe_alias("moe_shared_experts")
    moe_aux_loss_weight = _flat_moe_alias("moe_aux_loss_weight")
    moe_capacity_factor = _flat_moe_alias("moe_capacity_factor")
    moe_sequence_aux_loss_weight = _flat_moe_alias("moe_sequence_aux_loss_weight")
    moe_gradient_scale = _flat_moe_alias("moe_gradient_scale")
    moe_bias_schedule = _flat_moe_alias("moe_bias_schedule")
    moe_packed_experts = _flat_moe_alias("moe_packed_experts")
    moe_expert_ffn_multiplier = _flat_moe_alias("moe_expert_ffn_multiplier")
    moe_router_z_loss_weight = _flat_moe_alias("moe_router_z_loss_weight")

    def __post_init__(self) -> None:
        if isinstance(self.moe, dict):
            self.moe = MoEConfig(**self.moe)
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        self.check()
        if self.attention_backend == "flex" and self.sdpa_backend != "auto":
            logging.getLogger(__name__).warning(
                "With attention_backend='flex', only a forward given a BlockMask "
                "(document or attention-group ids, or a sliding window shorter than a "
                "sequence of at least %d tokens, without a key padding mask) runs "
                "FlexAttention, which ignores sdpa_backend=%r. Every other forward runs "
                "exactly as with attention_backend='sdpa', and sdpa_backend applies to it "
                "as it does there.",
                FLEX_BLOCK_SIZE,
                self.sdpa_backend,
            )
        window = self.sliding_window
        if window is not None and self.attention_backend == "sdpa" and window < self.max_seq_len:
            logging.getLogger(__name__).warning(
                "model.sliding_window = %d with attention_backend='sdpa' builds a dense "
                "seq_len x seq_len mask for every forward longer than the window, which "
                "costs O(seq_len^2) memory and keeps SDPA off its FlashAttention kernel. "
                "attention_backend='flex' applies the window inside the kernel and skips "
                "the blocks outside it.",
                window,
            )

    def check(self) -> None:
        """Refuse a setting the model cannot be built with; set nothing.

        ``__post_init__`` runs it once ``n_kv_heads`` is filled and a ``moe`` table is built,
        and ``JobConfig.validate`` runs it again for a value assigned after construction.

        Raises:
            ValueError: A setting is out of range, or selects nothing this model can build.
        """
        if isinstance(self.moe, dict):
            raise ValueError(
                f"model.moe must be a MoEConfig (got the table {self.moe!r}): a table becomes a "
                "MoEConfig only when ModelConfig is built, so assign MoEConfig(...) with those "
                "settings"
            )
        if not isinstance(self.moe, MoEConfig):
            raise ValueError(
                f"moe must be a MoEConfig or a table of its settings, got {self.moe!r}"
            )
        if self.dim <= 0 or self.n_layers <= 0 or self.n_heads <= 0:
            raise ValueError("dim, n_layers, and n_heads must be positive")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.n_kv_heads is None:
            raise ValueError(
                "model.n_kv_heads must be a positive number (got None): None is filled from "
                "n_heads only when ModelConfig is built, so assign a number"
            )
        if self.n_kv_heads <= 0:
            raise ValueError("n_kv_heads must be positive")
        if self.head_dim_override < 0:
            raise ValueError(
                f"head_dim_override must be non-negative (got {self.head_dim_override}); "
                "0 infers dim // n_heads"
            )
        if self.head_dim_override % 2:
            raise ValueError(
                "head_dim_override must be even for rotary embeddings "
                f"(got {self.head_dim_override})"
            )

        if self.head_dim_override == 0 and self.dim % self.n_heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads}) "
                "unless head_dim_override is set"
            )
        if self.head_dim_override == 0 and (self.dim // self.n_heads) % 2:
            raise ValueError(
                f"dim ({self.dim}) // n_heads ({self.n_heads}) gives an odd head_dim "
                f"({self.dim // self.n_heads}), and rotary embeddings need an even one; "
                "change dim or n_heads, or set an even head_dim_override"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.norm_type not in NormType and self.norm_type not in registry.list("norm"):
            raise ValueError(
                f"model.norm_type must be one of {[norm.value for norm in NormType]} or a name "
                f"registered under 'norm' (got {self.norm_type!r})"
            )
        known_activations = [*Activation, *CORE_MLP_KEY_ACTIVATIONS, *registry.list("mlp")]
        if not isinstance(self.activation, str) or self.activation not in known_activations:
            raise ValueError(
                f"model.activation must be one of {[act.value for act in Activation]} or the "
                f"name of an MLP registered under 'mlp' (got {self.activation!r})"
            )
        if self.activation in CORE_MLP_KEY_ACTIVATIONS:
            selects = CORE_MLP_KEY_ACTIVATIONS[self.activation].value
            raise ValueError(
                f"activation={self.activation!r} is the mlp registry key that "
                f"activation={selects!r} selects; set activation={selects!r} instead"
            )
        if self.is_moe and self.activation not in Activation:
            raise ValueError(
                f"activation={self.activation!r} selects a plugin-registered MLP, which MoE "
                f"experts do not support (moe.num_experts={self.moe.num_experts}): the expert "
                "kernels compute core's SwiGLU or standard MLP from the expert weights. Use "
                "'silu', 'gelu' or 'relu' with MoE, or set moe.num_experts = 0"
            )
        self.moe.validate_latent_dim(self.dim)

        if self.sdpa_backend not in ("auto", "flash", "efficient", "cudnn", "math"):
            raise ValueError(
                f"Unknown sdpa_backend: '{self.sdpa_backend}'. "
                "Options: 'auto', 'flash', 'efficient', 'cudnn', 'math'"
            )

        if self.attention_backend not in ("sdpa", "flex"):
            raise ValueError(
                f"Unknown attention_backend: '{self.attention_backend}'. Options: 'sdpa', 'flex'"
            )
        impl = self.flash_attention_impl
        if impl is not None:
            if impl not in FLASH_ATTENTION_IMPLS:
                options = ", ".join(repr(name) for name in FLASH_ATTENTION_IMPLS)
                raise ValueError(
                    f"Unknown flash_attention_impl: {impl!r}. Options: {options}, or None for "
                    "PyTorch's default FlashAttention-2"
                )
            if self.attention_backend != "sdpa":
                raise ValueError(
                    f"flash_attention_impl={impl!r} needs attention_backend='sdpa', got "
                    f"{self.attention_backend!r}: it runs behind SDPA's flash backend, and "
                    "FlexAttention runs the forwards given a BlockMask"
                )
            if self.sdpa_backend != "flash":
                raise ValueError(
                    f"flash_attention_impl={impl!r} needs sdpa_backend='flash', got "
                    f"{self.sdpa_backend!r}: it runs behind SDPA's flash backend, which only "
                    "'flash' pins. Under 'auto' PyTorch picks the kernel, and on GPUs of "
                    "compute capability 9.x or 10.x (Hopper, data-center Blackwell) with cuDNN "
                    "newer than 9.15.0 it tries cuDNN attention first"
                )
        if self.attention_backend == "flex" and self.head_dim < FLEX_MIN_HEAD_DIM:
            raise ValueError(
                f"attention_backend='flex' requires head_dim >= {FLEX_MIN_HEAD_DIM}, got "
                f"{self.head_dim} (dim={self.dim} // n_heads={self.n_heads}). "
                "FlexAttention's Triton template does not lower below that "
                "(head_dim 8 fails with 'NYI: embedding dimension')."
            )
        if self.sliding_window is not None and (
            isinstance(self.sliding_window, bool)
            or not isinstance(self.sliding_window, int)
            or self.sliding_window <= 0
        ):
            raise ValueError(
                "sliding_window must be a positive int, the number of positions each token "
                "attends to (its own included), or None to attend to every earlier position "
                f"(got {self.sliding_window!r})"
            )

    @property
    def is_moe(self) -> bool:
        """Whether this config uses Mixture-of-Experts (``moe.num_experts > 0``)."""
        return self.moe.num_experts > 0

    @property
    def tp_sequence_parallel(self) -> bool:
        """Whether tensor parallelism runs this model with ``SequenceParallel``.

        ``apply_tensor_parallel`` shards activations along the sequence between blocks
        unless the embeddings are tied, since sharding the output head's columns would also
        shard the shared embedding weight, or the model is MoE, since boolean indexing in
        expert dispatch breaks sequence-sharded DTensors. Pipeline stages also run without
        it; that depends on the stage, not on this config.
        """
        return not self.tie_embeddings and not self.is_moe

    @property
    def head_dim(self) -> int:
        """Per-head attention width.

        Derived rather than stored so a later ``dim`` / ``n_heads`` change (a
        TOML or CLI overlay onto a default config) cannot leave a stale value
        behind. ``head_dim_override`` decouples it from ``dim``.
        """
        return self.head_dim_override or self.dim // self.n_heads

    @property
    def computed_ffn_hidden_dim(self) -> int:
        """FFN hidden dimension, rounded to nearest multiple of 256 for hardware efficiency."""
        if self.ffn_hidden_dim is not None:
            return self.ffn_hidden_dim
        raw = int(4 * self.dim * (2 / 3) * self.ffn_dim_multiplier)
        return 256 * math.ceil(raw / 256)

    @property
    def computed_expert_ffn_hidden_dim(self) -> int:
        """Per-expert FFN hidden dim = ``computed_ffn_hidden_dim`` * ``moe.expert_ffn_multiplier``.

        Rounded to a multiple of 16 for tensor-core alignment. With the default
        multiplier 1.0 this equals ``computed_ffn_hidden_dim`` (zero behavior
        change); set 0.5 for fine-grained experts so top-2 routing matches the
        dense FFN's activated FLOPs (2 * F/2 = F). Routed experts are this wide
        (build_moe, the latent MoE layer and MoMa's ExpertChoiceMoE); the shared experts
        of core's MoE layers are one MLP ``moe.shared_experts`` times this wide.
        """
        raw = int(self.computed_ffn_hidden_dim * self.moe.expert_ffn_multiplier)
        return max(16, 16 * round(raw / 16))

    @property
    def mlp_matrices(self) -> int:
        """Weight matrices in each MLP the model builds, dense layers and experts alike.

        Three for ``silu``, which builds SwiGLU (gate, up and down projections), and two
        for ``gelu`` and ``relu``, which build the standard MLP (up and down). An MLP a
        plugin registers under another name is counted as gated, three matrices, whatever
        it builds, so the estimates that use this are exact for the built-in activations
        only.
        """
        return 2 if self.activation in (Activation.gelu, Activation.relu) else 3

    @property
    def num_params_estimate(self) -> int:
        """Rough total parameter count estimate (excluding embedding if tied).

        For MoE models, counts all expert parameters (total, not active). Each MLP
        counts ``mlp_matrices`` weight matrices. With ``moe.latent_dim`` set, the routed
        experts take and return ``latent_dim`` wide rows, and each MoE layer adds its two
        ``dim x latent_dim`` projections.
        """
        d = self.dim
        h = self.computed_ffn_hidden_dim
        n_kv = self.n_kv_heads
        head_d = self.head_dim
        attn = d * (self.n_heads * head_d) + 2 * d * (n_kv * head_d) + (self.n_heads * head_d) * d  # type: ignore[reportOptionalOperand]
        mlp = self.mlp_matrices * d * h
        norm = 2 * d

        if self.is_moe:
            he = self.computed_expert_ffn_hidden_dim
            expert_mlp = self.mlp_matrices * d * he
            routed_mlp = self.mlp_matrices * (self.moe.latent_dim or d) * he
            latent_projections = 2 * d * self.moe.latent_dim
            n_moe = sum(1 for i in range(self.n_layers) if (i + 1) % self.moe.frequency == 0)
            n_dense = self.n_layers - n_moe
            router = d * self.moe.num_experts
            shared_mlp = self.moe.shared_experts * expert_mlp
            moe_per_layer = (
                attn
                + self.moe.num_experts * routed_mlp
                + latent_projections
                + router
                + shared_mlp
                + norm
            )
            dense_per_layer = attn + mlp + norm
            layer_params = n_moe * moe_per_layer + n_dense * dense_per_layer
        else:
            layer_params = self.n_layers * (attn + mlp + norm)

        embedding = self.vocab_size * d
        output = 0 if self.tie_embeddings else self.vocab_size * d
        final_norm = d
        return layer_params + embedding + output + final_norm

    @property
    def builds_core_moe_layers(self) -> bool:
        """Whether core's model, built from this config, has at least one standard MoE layer.

        Core's ``Transformer`` blocks and the MoT blocks make every ``moe.frequency``-th
        layer an MoE layer when ``moe.num_experts > 0``, so there is one when ``n_layers``
        is at least ``moe.frequency``, and ``moe.type = CORE_MOE_TYPE`` makes it the standard
        layer, whose routed experts multiply at ``dim``. A ``LATENT_MOE_TYPE`` layer's
        routed experts multiply at ``moe.latent_dim`` instead, and an MoE type a plugin
        registers, like a model a plugin registers under another ``model_type``, builds its
        own layers, so neither is counted.
        """
        return (
            self.model_type == CORE_MODEL_TYPE
            and self.is_moe
            and self.moe.type == CORE_MOE_TYPE
            and self.n_layers >= self.moe.frequency
        )

    def check_grouped_mm_dims(self, dtype: torch.dtype, setting: str) -> None:
        """Refuse a ``dim`` standard MoE layers' routed experts cannot multiply at in ``dtype``.

        In bf16 and fp16 those experts run ``torch._grouped_mm``, which needs every width
        they multiply at to be a multiple of ``GROUPED_MM_DIM_MULTIPLE``. Their hidden width,
        ``computed_expert_ffn_hidden_dim``, is a multiple of 16, so ``dim`` is the one a
        config can get wrong. A config that builds no such layer (``builds_core_moe_layers``)
        passes at any ``dim``, as does fp32, where the experts run one at a time. A
        ``LATENT_MOE_TYPE`` layer is not one: its routed experts multiply at
        ``moe.latent_dim``, which ``MoEConfig.validate_latent_dim`` holds to a multiple of
        ``LATENT_DIM_MULTIPLE``. Nor is the layer of an MoE type a plugin registers, which
        picks its own widths.

        Args:
            dtype: The dtype the experts compute in.
            setting: The setting that chose ``dtype``, as the error names it.

        Raises:
            ValueError: The config builds standard MoE layers, ``dtype`` is bf16 or fp16, and
                ``dim`` is not a multiple of ``GROUPED_MM_DIM_MULTIPLE``.
        """
        import torch

        grouped = dtype in (torch.bfloat16, torch.float16)
        if self.builds_core_moe_layers and grouped and self.dim % GROUPED_MM_DIM_MULTIPLE:
            raise ValueError(
                f"model.dim ({self.dim}) must be a multiple of {GROUPED_MM_DIM_MULTIPLE} when an "
                f"MoE model's experts compute in bf16 or fp16 ({setting}): they multiply "
                "through torch._grouped_mm, which needs every row of a bf16 or fp16 operand to "
                "span a multiple of 16 bytes, so the first forward would fail. Use a model.dim "
                f"that is a multiple of {GROUPED_MM_DIM_MULTIPLE}, or compute in fp32, where the "
                "experts run one at a time."
            )


_dataclass_init = ModelConfig.__init__


@functools.wraps(_dataclass_init)
def _init_with_flat_moe_keywords(self: ModelConfig, *args: Any, **kwargs: Any) -> None:
    """The dataclass ``__init__``, once the flat MoE keywords move into ``moe`` with a warning."""
    kwargs, flat = nest_flat_moe_keys(kwargs)
    if flat:
        warnings.warn(
            "ModelConfig's flat MoE keywords are deprecated and will be removed: "
            f"{flat_moe_keys_renamed(flat)}. Pass moe=MoEConfig(...) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    _dataclass_init(self, *args, **kwargs)


ModelConfig.__init__ = _init_with_flat_moe_keywords
