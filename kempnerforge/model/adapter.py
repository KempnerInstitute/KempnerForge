"""Vision-to-LLM adapter modules (the "connector").

The adapter projects vision features (shape ``(B, num_tokens, feature_dim)``)
into the LLM embedding space (shape ``(B, out_tokens, model.dim)``). It sits
between the vision encoder and the transformer in ``VLMWrapper``.

Two families:

- **Projection adapters** keep the token count (``out_tokens == num_tokens``):
  ``mlp_2layer`` (default, the canonical LLaVA-family 2-layer MLP) and
  ``linear`` (single ``nn.Linear``, an ablation baseline).
- **Pooling adapters** reduce the token count by pooling the square patch grid
  before projecting: ``avgpool`` (window-average, the cheapest reducer, then a
  single ``Linear`` or a 2-layer MLP head with an optional norm),
  ``concatpool`` (space-to-depth: each window's patches concatenated into one
  ``window*window*in_dim`` vector, then the same head choices as ``avgpool``)
  and ``attentional_pool`` (Molmo2-style per-window multi-head attention with
  the window mean as query). Pooling is what makes many-frame video fit the
  sequence budget: a 27×27 SigLIP grid (729 tokens) pools to 81 tokens at a
  3×3 window.

Every adapter is a ``VisionAdapter`` exposing ``output_num_tokens(n_in)`` so the
build path can size the residual stream (and MoT's positional split) without a
dry-run forward. Adapters register themselves under the ``adapter`` registry
category. The ``AdapterConfig`` fields a builder names as parameters are the
ones it uses (``avgpool`` and ``concatpool``, whose sets depend on
``hidden_dim``, declare them with ``accepts``), so a setting the selected
adapter would ignore fails at config time. The pooling adapters also register
their ``output_num_tokens``, which ``AdapterConfig.output_num_tokens`` returns
for the config-time sequence-length checks.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, distribute_tensor

from kempnerforge.config.registry import registry
from kempnerforge.model.norm import build_norm

if TYPE_CHECKING:
    from kempnerforge.config.adapter import AdapterConfig

_ADAPTER_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
}


def pooled_token_count(num_input_tokens: int, window: int) -> int:
    """Token count out of a ``window×window`` pool over a square patch grid.

    A vision encoder emits ``num_input_tokens`` patch tokens laid out on a
    square ``grid × grid`` map (``grid = sqrt(num_input_tokens)``). Pooling with
    a ``window × window`` kernel and ceil edges yields ``ceil(grid/window) ** 2``
    tokens; edge windows that do not fill the kernel pool only the patches they
    cover (Molmo2 §A: "the bottom and far-right image patches are pooled with a
    reduced number of patches").

    This is the single source of truth for the post-pool count: it must equal
    the pooling adapters' actual ``forward`` output length, because the build
    path uses it to size MoT's positional split.
    """
    if window <= 0:
        raise ValueError(f"pool window must be positive (got {window})")
    if num_input_tokens <= 0:
        raise ValueError(f"num_input_tokens must be positive (got {num_input_tokens})")
    grid = _grid_side(num_input_tokens)
    per_side = math.ceil(grid / window)
    return per_side * per_side


def _grid_side(num_tokens: int) -> int:
    """Side length of the square patch grid, or raise if not a perfect square."""
    grid = math.isqrt(num_tokens)
    if grid * grid != num_tokens:
        raise ValueError(
            f"pooling requires a square patch grid, but num_tokens={num_tokens} is "
            "not a perfect square. Use a vision encoder that strips any CLS token so "
            "the patch tokens form a square grid."
        )
    return grid


def _pad_grid_to_windows(
    x: torch.Tensor, window: int
) -> tuple[torch.Tensor, int, torch.Tensor | None]:
    """Reshape patch tokens to a square grid, padded to tile into windows.

    ``x`` is ``(B, grid**2, C)``. Returns ``(x, per, valid)``: ``x`` reshaped to
    ``(B, padded, padded, C)`` with ``padded = ceil(grid/window) * window``
    (bottom/right zero-padded so it tiles into ``per × per`` windows of
    ``window × window``), and ``valid`` a ``(B, padded, padded, 1)`` bool mask of
    the real (non-padded) patches -- or ``None`` when the grid is already
    divisible (no padding, so callers skip masking). Shared by the pooling
    adapters so their ragged edge handling stays in lock-step.
    """
    b, n, c = x.shape
    grid = _grid_side(n)
    per = math.ceil(grid / window)
    padded = per * window
    x = x.view(b, grid, grid, c)
    if padded == grid:
        return x, per, None
    pad = padded - grid
    valid = torch.ones(b, grid, grid, 1, dtype=torch.bool, device=x.device)
    x = F.pad(x, (0, 0, 0, pad, 0, pad))
    valid = F.pad(valid, (0, 0, 0, pad, 0, pad))
    return x, per, valid


_OUT_INIT_SEED_SALT = 0x9E3779B97F4A7C15


def _init_out_proj(layer: nn.Linear, std: float | None) -> None:
    """Zero ``layer``'s bias and draw its weight from N(0, ``std``) on a generator of its own."""
    if std is None:
        return
    if not (math.isfinite(std) and std > 0):
        raise ValueError(f"out_init_std must be a finite positive number (got {std})")
    nn.init.zeros_(layer.bias)
    if layer.weight.is_meta:
        return
    generator = torch.Generator().manual_seed(torch.initial_seed() ^ _OUT_INIT_SEED_SALT)
    weight = torch.randn(layer.weight.shape, generator=generator) * std
    target = layer.weight
    if isinstance(target, DTensor):
        weight = distribute_tensor(weight, target.device_mesh, target.placements)
    with torch.no_grad():
        target.copy_(weight)


def _build_pool_head(
    owner: str,
    head_in: int,
    out_dim: int,
    hidden_dim: int | None,
    activation: str,
    pre_norm: str | None,
    norm_eps: float,
    out_init_std: float | None,
) -> MLP2LayerAdapter | nn.Linear:
    """A pooling adapter's head: a ``Linear``, or an MLP when ``hidden_dim > 0``."""
    head_settings = []
    if activation != "gelu":
        head_settings.append(f"activation={activation!r}")
    if pre_norm:
        head_settings.append(f"pre_norm={pre_norm!r}")
    if head_settings and (hidden_dim is None or hidden_dim <= 0):
        raise ValueError(
            f"{owner} got {', '.join(head_settings)} with hidden_dim={hidden_dim}: "
            "activation and pre_norm configure the MLP head, which needs a positive hidden_dim"
        )
    if hidden_dim:
        return MLP2LayerAdapter(
            head_in,
            out_dim,
            hidden_dim=hidden_dim,
            activation=activation,
            pre_norm=pre_norm,
            norm_eps=norm_eps,
            out_init_std=out_init_std,
        )
    head = nn.Linear(head_in, out_dim, bias=True)
    _init_out_proj(head, out_init_std)
    return head


def _reset_pool_head(head: MLP2LayerAdapter | nn.Linear, out_init_std: float | None) -> None:
    """Re-init a head from ``_build_pool_head`` as its construction did."""
    head.reset_parameters()
    if isinstance(head, nn.Linear):
        _init_out_proj(head, out_init_std)


class VisionAdapter(nn.Module):
    """Base class for vision→LLM adapters (the connector).

    Contract: ``forward`` maps ``(B, N, in_dim) -> (B, M, out_dim)`` where
    ``M == output_num_tokens(N)``. Projection adapters keep ``M == N``; pooling
    adapters reduce it. ``output_num_tokens`` lets the build path size the
    residual stream and MoT's positional split without a dry-run forward, and
    must agree exactly with the forward output length.
    """

    def output_num_tokens(self, num_input_tokens: int) -> int:
        """Tokens emitted per image given ``num_input_tokens`` patch tokens in.

        Identity by default (projection adapters); pooling adapters override.
        """
        return num_input_tokens

    def forward_flops(self, num_input_tokens: int) -> float:
        """Matmul FLOPs of one image's forward: ``2 * params`` per output token by default.

        A projection adapter applies every parameter to each of its tokens, and one that pools
        first applies them to the tokens it puts out; an adapter that projects before it pools
        overrides this.
        """
        params = sum(p.numel() for p in self.parameters())
        return 2.0 * params * self.output_num_tokens(num_input_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


class MLP2LayerAdapter(VisionAdapter):
    """2-layer MLP from image-feature dim to LLM embedding dim.

    Architecture: ``[pre_norm ->] Linear(in_dim, hidden) -> activation ->
    Linear(hidden, out_dim)``. ``hidden_dim`` ``None`` or ``0`` defaults to
    ``out_dim``, and a negative one raises ``ValueError``; ``pre_norm`` (a
    norm-registry key) adds ``ln_q`` (built with ``norm_eps``) over the vision
    features and ``None`` builds none. An ``out_init_std`` draws
    ``proj2``'s weight from N(0, ``out_init_std``) and zeros its bias, in
    ``__init__`` and ``reset_parameters`` alike; ``None`` keeps PyTorch's default.
    Keeps the token count.

    ``reset_parameters`` is provided so callers that materialize adapters
    from meta can re-initialize weights with the standard defaults.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int | None = None,
        activation: str = "gelu",
        pre_norm: str | None = None,
        norm_eps: float = 1e-5,
        out_init_std: float | None = None,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("MLP2LayerAdapter in_dim and out_dim must be positive")
        if activation not in _ADAPTER_ACTIVATIONS:
            raise ValueError(
                f"Unknown adapter activation: {activation!r}. Options: {list(_ADAPTER_ACTIVATIONS)}"
            )
        if hidden_dim is not None and hidden_dim < 0:
            raise ValueError(f"MLP2LayerAdapter hidden_dim must be non-negative (got {hidden_dim})")
        hidden = hidden_dim or out_dim
        self.ln_q = build_norm(pre_norm, in_dim, eps=norm_eps) if pre_norm else None
        self.proj1 = nn.Linear(in_dim, hidden, bias=True)
        self.act = _ADAPTER_ACTIVATIONS[activation]()
        self.proj2 = nn.Linear(hidden, out_dim, bias=True)
        self.out_init_std = out_init_std
        _init_out_proj(self.proj2, out_init_std)

    def reset_parameters(self) -> None:
        """Re-init the projections and the pre-norm, if any.

        Used after ``to_empty(device=...)`` on a meta-device build.
        """
        if self.ln_q is not None:
            self.ln_q.reset_parameters()  # type: ignore[reportCallIssue]
        self.proj1.reset_parameters()
        self.proj2.reset_parameters()
        _init_out_proj(self.proj2, self.out_init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ln_q is not None:
            x = self.ln_q(x)
        return self.proj2(self.act(self.proj1(x)))


class LinearAdapter(VisionAdapter):
    """Single ``nn.Linear`` from image-feature dim to LLM embedding dim.

    No activation, no hidden layer. Keeps the token count. Useful as an
    ablation baseline against ``MLP2LayerAdapter``. An ``out_init_std``
    draws the weight from N(0, ``out_init_std``) and zeros the bias;
    ``None`` keeps PyTorch's default.
    """

    def __init__(self, in_dim: int, out_dim: int, out_init_std: float | None = None) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("LinearAdapter in_dim and out_dim must be positive")
        self.proj = nn.Linear(in_dim, out_dim, bias=True)
        self.out_init_std = out_init_std
        _init_out_proj(self.proj, out_init_std)

    def reset_parameters(self) -> None:
        self.proj.reset_parameters()
        _init_out_proj(self.proj, self.out_init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class AvgPoolAdapter(VisionAdapter):
    """Average-pool a square patch grid by a window, then project.

    ``(B, N, in_dim)`` patch tokens (``N == grid**2``) are averaged over
    ``window × window`` spatial windows (ceil edges; partial edge windows
    average only the real patches they cover), giving ``(B, M, in_dim)`` with
    ``M == ceil(grid/window)**2``, then the head ``proj`` maps
    ``in_dim -> out_dim``.

    The head is a single ``Linear`` unless ``hidden_dim`` is positive, which
    makes it an ``MLP2LayerAdapter`` over the pooled features:
    ``[pre_norm ->] Linear(in_dim, hidden_dim) -> activation ->
    Linear(hidden_dim, out_dim)``, normed first when ``pre_norm`` names a
    norm (built with ``norm_eps``). ``activation``, ``pre_norm`` and
    ``norm_eps`` configure only that MLP head, so ``activation`` or
    ``pre_norm`` set away from its default without a positive ``hidden_dim``
    raises ``ValueError``, as does a negative ``hidden_dim``. An
    ``out_init_std`` draws the head's last ``Linear`` weight from
    N(0, ``out_init_std``) and zeros its bias; ``None`` keeps PyTorch's default.

    The cheapest token-count reducer (LLaVA-NeXT / sibling-repo style). ``window``
    is overridable per ``forward`` call so one connector can pool images (e.g.
    2×2) and video frames (3×3) with the same projection weights.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        pool_window: int = 2,
        hidden_dim: int | None = None,
        activation: str = "gelu",
        pre_norm: str | None = None,
        norm_eps: float = 1e-5,
        out_init_std: float | None = None,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("AvgPoolAdapter in_dim and out_dim must be positive")
        if pool_window <= 0:
            raise ValueError(f"AvgPoolAdapter pool_window must be positive (got {pool_window})")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.pool_window = pool_window
        self.out_init_std = out_init_std
        self.proj = _build_pool_head(
            "AvgPoolAdapter",
            in_dim,
            out_dim,
            hidden_dim,
            activation,
            pre_norm,
            norm_eps,
            out_init_std,
        )

    def reset_parameters(self) -> None:
        _reset_pool_head(self.proj, self.out_init_std)

    def output_num_tokens(self, num_input_tokens: int) -> int:
        return pooled_token_count(num_input_tokens, self.pool_window)

    def forward(self, x: torch.Tensor, pool_window: int | None = None) -> torch.Tensor:
        w = pool_window if pool_window is not None else self.pool_window
        if w <= 0:
            raise ValueError(f"pool_window must be positive (got {w})")
        x, per, valid = _pad_grid_to_windows(x, w)
        b, _, _, c = x.shape
        if valid is None:
            sums = x.view(b, per, w, per, w, c).sum(dim=(2, 4))
            pooled = (sums / (w * w)).reshape(b, per * per, c)
        else:
            sums = (x * valid).view(b, per, w, per, w, c).sum(dim=(2, 4))
            counts = valid.view(b, per, w, per, w, 1).to(sums.dtype).sum(dim=(2, 4)).clamp_(min=1)
            pooled = (sums / counts).reshape(b, per * per, c)
        return self.proj(pooled)


class ConcatPoolAdapter(VisionAdapter):
    """Concatenate each window of a square patch grid (space-to-depth), then project.

    ``(B, N, in_dim)`` patch tokens (``N == grid**2``) are grouped into
    ``window × window`` spatial windows (ceil edges) and each window's patches
    are concatenated into one vector, giving ``(B, M, window*window*in_dim)``
    with ``M == ceil(grid/window)**2``. Windows are ordered row-major over the
    grid; within a window the patches follow row-major ``(dy, dx)`` order with
    each patch's ``in_dim`` channels contiguous, so feature
    ``(dy*window + dx)*in_dim + ch`` of a window is channel ``ch`` of the
    patch at ``(dy, dx)`` inside it. When ``window`` does not divide the grid,
    the bottom/right edge windows are padded and their missing patches are
    zeros in the concatenation.

    The head ``proj`` maps ``window*window*in_dim -> out_dim`` with the same
    choices as ``AvgPoolAdapter``: a single ``Linear`` unless ``hidden_dim`` is
    positive, which makes it an ``MLP2LayerAdapter`` over the concatenated
    features (``pre_norm``, built with ``norm_eps``, normalizes all
    ``window*window*in_dim`` of them). ``activation`` or ``pre_norm`` set away
    from its default without a positive ``hidden_dim`` raises ``ValueError``,
    as does a negative ``hidden_dim``, and ``out_init_std`` inits the head's
    last ``Linear`` as it does for ``AvgPoolAdapter``.

    The head's input width depends on ``window``, so unlike ``avgpool`` the
    window is fixed at construction: ``forward`` accepts ``pool_window`` only
    as ``None`` or the construction value.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        pool_window: int = 2,
        hidden_dim: int | None = None,
        activation: str = "gelu",
        pre_norm: str | None = None,
        norm_eps: float = 1e-5,
        out_init_std: float | None = None,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("ConcatPoolAdapter in_dim and out_dim must be positive")
        if pool_window <= 0:
            raise ValueError(f"ConcatPoolAdapter pool_window must be positive (got {pool_window})")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.pool_window = pool_window
        self.out_init_std = out_init_std
        self.proj = _build_pool_head(
            "ConcatPoolAdapter",
            pool_window * pool_window * in_dim,
            out_dim,
            hidden_dim,
            activation,
            pre_norm,
            norm_eps,
            out_init_std,
        )

    def reset_parameters(self) -> None:
        _reset_pool_head(self.proj, self.out_init_std)

    def output_num_tokens(self, num_input_tokens: int) -> int:
        return pooled_token_count(num_input_tokens, self.pool_window)

    def forward(self, x: torch.Tensor, pool_window: int | None = None) -> torch.Tensor:
        if pool_window is not None and pool_window != self.pool_window:
            raise ValueError(
                f"ConcatPoolAdapter was built for pool_window={self.pool_window} and its head "
                f"takes window*window*in_dim features, so pool_window={pool_window} cannot "
                "override it"
            )
        w = self.pool_window
        x, per, _ = _pad_grid_to_windows(x, w)
        b, _, _, c = x.shape
        windows = (
            x.view(b, per, w, per, w, c).permute(0, 1, 3, 2, 4, 5).reshape(b, per * per, w * w * c)
        )
        return self.proj(windows)


class AttentionalPoolAdapter(VisionAdapter):
    """Attentional pooling connector (Molmo2 §3.1).

    For each ``window × window`` patch window, a multi-head attention layer
    pools the window's patches into one vector, using the **mean of the window's
    patches as the query** and the patches themselves as keys/values; the result
    is projected ``in_dim -> out_dim``. Output length is ``ceil(grid/window)**2``.

    ``window`` is overridable per ``forward`` call (shared params across image
    2×2 and video 3×3 pooling, per the paper). Ragged grids are supported: a
    partial edge window pools only its real patches (the padded patches are
    masked out of the window's K/V), matching ``avgpool`` and Molmo2 §A. An
    ``out_init_std`` draws ``out_proj``'s weight from
    N(0, ``out_init_std``) and zeros its bias; ``None`` keeps PyTorch's default.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        pool_window: int = 2,
        pool_heads: int = 16,
        out_init_std: float | None = None,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("AttentionalPoolAdapter in_dim and out_dim must be positive")
        if pool_window <= 0:
            raise ValueError(
                f"AttentionalPoolAdapter pool_window must be positive (got {pool_window})"
            )
        if pool_heads <= 0:
            raise ValueError(
                f"AttentionalPoolAdapter pool_heads must be positive (got {pool_heads})"
            )
        if in_dim % pool_heads != 0:
            raise ValueError(
                f"AttentionalPoolAdapter in_dim ({in_dim}) must be divisible by "
                f"pool_heads ({pool_heads})"
            )
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.pool_window = pool_window
        self.pool_heads = pool_heads
        self.head_dim = in_dim // pool_heads
        self.q_proj = nn.Linear(in_dim, in_dim, bias=True)
        self.k_proj = nn.Linear(in_dim, in_dim, bias=True)
        self.v_proj = nn.Linear(in_dim, in_dim, bias=True)
        self.o_proj = nn.Linear(in_dim, in_dim, bias=True)
        self.out_proj = nn.Linear(in_dim, out_dim, bias=True)
        self.out_init_std = out_init_std
        _init_out_proj(self.out_proj, out_init_std)

    def reset_parameters(self) -> None:
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.out_proj):
            layer.reset_parameters()
        _init_out_proj(self.out_proj, self.out_init_std)

    def output_num_tokens(self, num_input_tokens: int) -> int:
        return pooled_token_count(num_input_tokens, self.pool_window)

    def forward_flops(self, num_input_tokens: int) -> float:
        """Matmul FLOPs of one image's forward: the key and value projections over every
        padded window input, the query, output and final projections once per window."""
        windows = self.output_num_tokens(num_input_tokens)
        inputs = windows * self.pool_window**2
        per_input = sum(
            p.numel() for layer in (self.k_proj, self.v_proj) for p in layer.parameters()
        )
        per_window = sum(
            p.numel()
            for layer in (self.q_proj, self.o_proj, self.out_proj)
            for p in layer.parameters()
        )
        return 2.0 * (per_input * inputs + per_window * windows)

    def forward(self, x: torch.Tensor, pool_window: int | None = None) -> torch.Tensor:
        w = pool_window if pool_window is not None else self.pool_window
        if w <= 0:
            raise ValueError(f"pool_window must be positive (got {w})")
        x, per, valid = _pad_grid_to_windows(x, w)
        b, _, _, c = x.shape
        k_win = w * w
        win_mask: torch.Tensor | None
        if valid is None:
            win_mask = None
        else:
            win_mask = (
                valid.view(b, per, w, per, w, 1)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(b * per * per, k_win)
            )
        windows = (
            x.view(b, per, w, per, w, c).permute(0, 1, 3, 2, 4, 5).reshape(b * per * per, k_win, c)
        )
        m = windows.shape[0]
        if win_mask is None:
            query = windows.mean(dim=1, keepdim=True)
        else:
            wf = win_mask.unsqueeze(-1).to(windows.dtype)
            query = (windows * wf).sum(dim=1, keepdim=True) / wf.sum(dim=1, keepdim=True).clamp_(
                min=1
            )
        q = self.q_proj(query).view(m, 1, self.pool_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(windows).view(m, k_win, self.pool_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(windows).view(m, k_win, self.pool_heads, self.head_dim).transpose(1, 2)
        attn_mask = None if win_mask is None else win_mask.view(m, 1, 1, k_win)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).reshape(m, c)
        pooled = self.o_proj(attn).view(b, per * per, c)
        return self.out_proj(pooled)


@registry.register_adapter("mlp_2layer")
def _build_mlp_2layer(
    in_dim: int,
    out_dim: int,
    hidden_dim: int | None = None,
    activation: str = "gelu",
    pre_norm: str | None = None,
    norm_eps: float = 1e-5,
    out_init_std: float | None = None,
    **_: Any,
) -> VisionAdapter:
    return MLP2LayerAdapter(
        in_dim=in_dim,
        out_dim=out_dim,
        hidden_dim=hidden_dim,
        activation=activation,
        pre_norm=pre_norm,
        norm_eps=norm_eps,
        out_init_std=out_init_std,
    )


@registry.register_adapter("linear")
def _build_linear(
    in_dim: int,
    out_dim: int,
    out_init_std: float | None = None,
    **_: Any,
) -> VisionAdapter:
    return LinearAdapter(in_dim=in_dim, out_dim=out_dim, out_init_std=out_init_std)


def _pool_head_accepts(config: AdapterConfig) -> tuple[str, ...]:
    """The fields ``avgpool`` and ``concatpool`` use, the MLP head's once ``hidden_dim > 0``."""
    if config.hidden_dim > 0:
        return ("pool_window", "hidden_dim", "activation", "pre_norm", "out_init_std")
    return ("pool_window", "hidden_dim", "out_init_std")


def _pooled_output_num_tokens(config: AdapterConfig, num_input_tokens: int) -> int:
    """The pooling adapters' ``output_num_tokens``, from the config's ``pool_window``."""
    return pooled_token_count(num_input_tokens, config.pool_window)


@registry.register_adapter(
    "avgpool", accepts=_pool_head_accepts, output_num_tokens=_pooled_output_num_tokens
)
def _build_avgpool(
    in_dim: int,
    out_dim: int,
    pool_window: int = 2,
    hidden_dim: int | None = None,
    activation: str = "gelu",
    pre_norm: str | None = None,
    norm_eps: float = 1e-5,
    out_init_std: float | None = None,
    **_: Any,
) -> VisionAdapter:
    return AvgPoolAdapter(
        in_dim=in_dim,
        out_dim=out_dim,
        pool_window=pool_window,
        hidden_dim=hidden_dim,
        activation=activation,
        pre_norm=pre_norm,
        norm_eps=norm_eps,
        out_init_std=out_init_std,
    )


@registry.register_adapter(
    "concatpool", accepts=_pool_head_accepts, output_num_tokens=_pooled_output_num_tokens
)
def _build_concatpool(
    in_dim: int,
    out_dim: int,
    pool_window: int = 2,
    hidden_dim: int | None = None,
    activation: str = "gelu",
    pre_norm: str | None = None,
    norm_eps: float = 1e-5,
    out_init_std: float | None = None,
    **_: Any,
) -> VisionAdapter:
    return ConcatPoolAdapter(
        in_dim=in_dim,
        out_dim=out_dim,
        pool_window=pool_window,
        hidden_dim=hidden_dim,
        activation=activation,
        pre_norm=pre_norm,
        norm_eps=norm_eps,
        out_init_std=out_init_std,
    )


@registry.register_adapter("attentional_pool", output_num_tokens=_pooled_output_num_tokens)
def _build_attentional_pool(
    in_dim: int,
    out_dim: int,
    pool_window: int = 2,
    pool_heads: int = 16,
    out_init_std: float | None = None,
    **_: Any,
) -> VisionAdapter:
    return AttentionalPoolAdapter(
        in_dim=in_dim,
        out_dim=out_dim,
        pool_window=pool_window,
        pool_heads=pool_heads,
        out_init_std=out_init_std,
    )


def build_adapter(
    adapter_config, in_dim: int, out_dim: int, norm_eps: float = 1e-5
) -> VisionAdapter:
    """Dispatch to the registered adapter builder.

    Args:
        adapter_config: ``AdapterConfig`` (or compatible object exposing
            ``type`` and ``extra_kwargs()``).
        in_dim: Source feature dim (the vision encoder's ``feature_dim``).
        out_dim: Target embedding dim (the transformer's ``dim``).
        norm_eps: Epsilon for any norm the adapter builds (pass ``model.norm_eps``);
            builders without norms swallow it via ``**_``.

    Returns:
        A ``VisionAdapter`` with signature ``(B, N, in_dim) -> (B, M, out_dim)``,
        where ``M == adapter.output_num_tokens(N)``.
    """
    builder = registry.get_adapter(adapter_config.type)
    return builder(
        in_dim=in_dim, out_dim=out_dim, norm_eps=norm_eps, **adapter_config.extra_kwargs()
    )
