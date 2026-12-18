"""Adapter (connector) configuration.

``AdapterConfig`` selects which adapter the VLM wrapper instantiates and
parameterizes the chosen adapter. Dispatched via the ``adapter`` registry
at build time (see ``kempnerforge/model/adapter.py``).

In TOML, ``[adapter]`` is a top-level section parallel to ``[model]``,
``[vision_encoder]``, and ``[vlm]``. When ``[vlm]`` is set without an
``[adapter]`` section, ``JobConfig`` materializes the default ``AdapterConfig``.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

from kempnerforge.config.registry import registry

_KEYWORD_PARAMETER_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


@dataclass
class AdapterConfig:
    """Selects the adapter type and parameterizes it.

    Fields:
        type: Registry key for the adapter builder. Projection adapters
            ``"mlp_2layer"`` (default) / ``"linear"`` keep the token count;
            pooling adapters ``"avgpool"`` / ``"concatpool"`` /
            ``"attentional_pool"`` reduce it.
        hidden_dim: Hidden width of a 2-layer MLP. For ``mlp_2layer``, ``0``
            means "match ``out_dim``". For ``avgpool`` and ``concatpool``, a
            positive value replaces the single ``Linear`` after the pool with a
            2-layer MLP head (``[pre_norm ->] Linear(head_in, hidden_dim) ->
            activation -> Linear(hidden_dim, out_dim)``, where ``head_in`` is
            ``in_dim`` for ``avgpool`` and ``pool_window**2 * in_dim`` for
            ``concatpool``), and ``0`` keeps the ``Linear``.
        activation: Activation between the two MLP projections. One of
            ``"gelu"`` (default), ``"silu"``, ``"relu"``. Used by
            ``mlp_2layer``, and by ``avgpool`` / ``concatpool`` when
            ``hidden_dim > 0``.
        pre_norm: Norm-registry key (``"rmsnorm"`` / ``"layernorm"``) for a norm
            ahead of the MLP's first projection (exposed as ``ln_q``); ``""``
            (default) builds none. Used by ``mlp_2layer`` over the vision
            features, and by ``avgpool`` / ``concatpool`` over the pooled or
            concatenated features when ``hidden_dim > 0``.
        pool_window: Pooling kernel side for the pooling adapters (e.g. ``2``
            for image 2×2, ``3`` for video 3×3). ``concatpool`` concatenates
            each window instead of pooling it, so its head width scales with
            ``pool_window**2``.
        pool_heads: Number of attention heads for ``attentional_pool``; must
            divide the vision feature dim.
        out_init_std: Init std of the adapter's final output projection, used
            by every built-in adapter: ``proj2`` of ``mlp_2layer`` and of the
            ``avgpool`` / ``concatpool`` MLP head, their single ``Linear``
            head otherwise, ``linear``'s ``proj`` and ``attentional_pool``'s
            ``out_proj``. A value draws that weight from N(0, ``out_init_std``)
            and zeros its bias, at build time and again in
            ``reset_parameters``. The draw uses its own generator seeded from
            ``torch.initial_seed()``, so the seed fixes it and every other
            parameter of the model inits as in a default build. ``None``
            (default) keeps PyTorch's ``nn.Linear`` init. When set, must be
            finite and positive: a zero projection feeds the decoder all-zero
            image tokens, whose RMSNorm gradients blow up.

    A field the selected adapter does not use must keep its default, or
    construction raises ``ValueError`` naming the field and the adapter type.
    The fields an adapter uses are the ones its builder takes as parameters
    that can be passed by keyword, when the builder's ``**`` parameter is
    named ``_`` or it has none. ``accepts`` in ``registry.register_adapter``
    overrides that, and an adapter whose builder reads any other ``**``
    parameter and declares nothing accepts every field.
    """

    type: str = "mlp_2layer"
    hidden_dim: int = 0
    activation: str = "gelu"
    pre_norm: str = ""
    pool_window: int = 2
    pool_heads: int = 16
    out_init_std: float | None = None

    def __post_init__(self) -> None:
        import kempnerforge.model.adapter  # noqa: F401, PLC0415

        registered = tuple(registry.list_adapters())
        if self.type not in registered:
            raise ValueError(
                f"Unknown adapter.type: {self.type!r}. Registered: {sorted(registered)}."
            )
        if self.hidden_dim < 0:
            raise ValueError(f"adapter.hidden_dim must be non-negative (got {self.hidden_dim})")
        if self.activation not in ("gelu", "silu", "relu"):
            raise ValueError(
                f"Unknown adapter.activation: {self.activation!r}. Options: 'gelu', 'silu', 'relu'."
            )
        if self.pre_norm:
            import kempnerforge.model.norm  # noqa: F401, PLC0415

            norms = tuple(registry.list("norm"))
            if self.pre_norm not in norms:
                raise ValueError(
                    f"Unknown adapter.pre_norm: {self.pre_norm!r}. Registered norms: "
                    f"{sorted(norms)}; '' builds none."
                )
        if self.pool_window <= 0:
            raise ValueError(f"adapter.pool_window must be positive (got {self.pool_window})")
        if self.pool_heads <= 0:
            raise ValueError(f"adapter.pool_heads must be positive (got {self.pool_heads})")
        if self.out_init_std is not None and not (
            math.isfinite(self.out_init_std) and self.out_init_std > 0
        ):
            raise ValueError(
                "adapter.out_init_std must be a finite positive number "
                f"(got {self.out_init_std}): a zero projection feeds the decoder all-zero "
                "image tokens, whose RMSNorm gradients blow up. Leave it unset to keep "
                "PyTorch's default init"
            )
        self._reject_unused_fields()

    def _fields_in_use(self) -> frozenset[str] | None:
        known = frozenset(f.name for f in fields(self))
        declared = registry.get_adapter_accepts(self.type)
        if declared is None:
            return _keyword_fields(registry.get_adapter(self.type), known - {"type"})
        named = declared(self) if callable(declared) else declared
        if isinstance(named, str):
            raise TypeError(
                f"accepts for adapter {self.type!r} must return a collection of field names, "
                f"not the string {named!r}"
            )
        used = frozenset(named)
        unknown = sorted(used - known)
        if unknown:
            raise ValueError(
                f"adapter.type = {self.type!r} declares fields AdapterConfig does not have: "
                f"{unknown}. AdapterConfig fields: {sorted(known)}."
            )
        return used

    def _reject_unused_fields(self) -> None:
        used = self._fields_in_use()
        if used is None:
            return
        unused = [
            f
            for f in fields(self)
            if f.name != "type" and f.name not in used and getattr(self, f.name) != f.default
        ]
        if unused:
            settings = ", ".join(f"adapter.{f.name} = {getattr(self, f.name)!r}" for f in unused)
            defaults = ", ".join(f"{f.name} = {f.default!r}" for f in unused)
            uses = ", ".join(sorted(used)) or "no adapter fields"
            raise ValueError(
                f"adapter.type = {self.type!r} does not use {settings}; with these settings "
                f"it uses {uses}. Leave unused fields at their defaults ({defaults})."
            )

    def extra_kwargs(self) -> dict[str, Any]:
        """Builder kwargs beyond ``in_dim`` / ``out_dim``.

        ``hidden_dim=0`` maps to ``None``, which each adapter reads as its own
        default (``out_dim`` wide for ``MLP2LayerAdapter``, no MLP head for
        ``AvgPoolAdapter`` and ``ConcatPoolAdapter``). Every field is passed;
        a builder takes the ones it uses and swallows the rest via ``**_``,
        which construction has checked are at their defaults unless the
        adapter accepts every field (see the class docstring).
        """
        return {
            "hidden_dim": self.hidden_dim or None,
            "activation": self.activation,
            "pre_norm": self.pre_norm or None,
            "pool_window": self.pool_window,
            "pool_heads": self.pool_heads,
            "out_init_std": self.out_init_std,
        }

    def output_num_tokens(self, num_input_tokens: int) -> int:
        """Predict the post-adapter token count for ``num_input_tokens`` in.

        Mirrors the built module's ``output_num_tokens`` so config-time
        sequence-length checks match the build-time/runtime token budget.
        The count is the one the ``output_num_tokens`` declaration the
        adapter type registered with returns (see
        ``registry.register_adapter``), which the pooling adapters make; an
        adapter that declares none keeps the count, as the projection
        adapters do. Non-positive inputs (e.g. the ``num_tokens=0`` "infer
        at build time" sentinel) pass through.
        """
        import kempnerforge.model.adapter  # noqa: F401, PLC0415

        declared = registry.get_adapter_output_num_tokens(self.type)
        if num_input_tokens <= 0 or declared is None:
            return num_input_tokens
        return declared(self, num_input_tokens)


def _keyword_fields(
    builder: Callable[..., Any], field_names: frozenset[str]
) -> frozenset[str] | None:
    """The ``field_names`` that ``builder`` takes as parameters passable by keyword.

    ``None`` when the builder's ``**`` parameter has a name other than ``_``,
    since the builder may then read any field from it. The builder's own
    signature counts, not one ``functools.wraps`` copied onto it from a
    function it wraps: the wrapper is what receives the fields.
    """
    parameters = inspect.signature(builder, follow_wrapped=False).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD and p.name != "_" for p in parameters):
        return None
    return frozenset(
        p.name for p in parameters if p.kind in _KEYWORD_PARAMETER_KINDS and p.name in field_names
    )
