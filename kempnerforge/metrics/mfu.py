"""Model FLOPs Utilization (MFU) computation.

Implements the PaLM paper formula for estimating achieved FLOPS relative
to hardware peak, with auto-detection of GPU capabilities.

MFU = achieved_tflops / peak_tflops

Where:
  model_flops_per_token = 6*P + 12*L*D*S  (forward + backward)
  achieved_tflops = model_flops_per_token * tokens_per_sec / 1e12

Under ``model.sliding_window = W`` the attention term uses ``min(S, W)`` for ``S``.
"""

from __future__ import annotations

import logging

import torch

from kempnerforge.config.schema import ModelConfig

logger = logging.getLogger(__name__)

_GPU_PEAK_TFLOPS: dict[str, float] = {
    "H200": 989.0,
    "H100": 989.0,
    "H100 SXM": 989.0,
    "H100 PCIe": 756.0,
    "H800": 989.0,
    "A100": 312.0,
    "A100 SXM": 312.0,
    "A100 PCIe": 312.0,
    "A100-SXM4-80GB": 312.0,
    "A100-SXM4-40GB": 312.0,
    "A100-PCIE-80GB": 312.0,
    "A100-PCIE-40GB": 312.0,
    "A10G": 125.0,
    "L40S": 362.0,
    "RTX 4090": 330.0,
    "RTX 3090": 142.0,
}


def get_gpu_peak_tflops(device: int = 0) -> float:
    """Auto-detect GPU peak bf16 TFLOPS.

    Tries to match the GPU name against known models. Falls back to a
    conservative estimate based on compute capability.

    Args:
        device: CUDA device index.

    Returns:
        Peak bf16 TFLOPS for this GPU.
    """
    if not torch.cuda.is_available():
        return 1.0

    name = torch.cuda.get_device_name(device)

    for gpu_name, tflops in _GPU_PEAK_TFLOPS.items():
        if gpu_name in name:
            logger.info(f"Detected GPU: {name} → {tflops} bf16 TFLOPS")
            return tflops

    major, minor = torch.cuda.get_device_capability(device)
    if major >= 9:
        tflops = 989.0
    elif major >= 8:
        tflops = 312.0
    else:
        tflops = 100.0

    logger.warning(
        f"Unknown GPU: {name} (cc {major}.{minor}). "
        f"Using estimated {tflops} bf16 TFLOPS. "
        f"Add this GPU to _GPU_PEAK_TFLOPS for accuracy."
    )
    return tflops


def estimate_model_flops_per_token(config: ModelConfig, seq_len: int | None = None) -> int:
    """Estimate FLOPS per token for forward + backward pass.

    Uses the PaLM paper approximation: ``6*P + 12*L*D*S``

    For MoE: uses active params, ``moe.top_k`` routed plus ``moe.shared_experts``
    shared experts per MoE layer (not all experts), each at the expert FFN width
    ``computed_expert_ffn_hidden_dim``; dense layers keep the dense FFN width.
    With ``moe.latent_dim`` set, the routed experts take and return ``latent_dim``
    wide rows, and each MoE layer adds its two ``dim x latent_dim`` projections,
    which every token passes through once.
    Excludes embedding (table lookup, not matmul). Includes output projection.
    The 12*L*D*S attention term does not discount GQA — FlashAttention expands
    GQA internally, so the hardware performs full attention compute. Under
    ``config.sliding_window`` it counts ``min(S, sliding_window)`` positions for
    ``S``, the most keys a query attends to.
    Router FLOPS (dim × moe.num_experts) are intentionally omitted — negligible.
    Each MLP, dense or expert, counts ``config.mlp_matrices`` weight matrices.

    Args:
        config: Model configuration.
        seq_len: Actual training sequence length. Falls back to
            config.max_seq_len if not provided.

    Returns:
        Estimated FLOPS per token.
    """
    s = seq_len if seq_len is not None else config.max_seq_len
    if config.is_moe:
        return _moe_flops_per_token(config, s)
    return _dense_flops_per_token(config, s)


def _attended_positions(config: ModelConfig, seq_len: int) -> int:
    """Positions the attention term counts: ``seq_len``, capped at ``config.sliding_window``."""
    window = config.sliding_window
    return seq_len if window is None else min(seq_len, window)


def _dense_flops_per_token(config: ModelConfig, seq_len: int) -> int:
    head_dim = config.head_dim
    attn_dim = config.n_heads * head_dim
    attn_params = (
        config.dim * attn_dim
        + 2 * config.dim * (config.n_kv_heads * head_dim)  # type: ignore[reportOptionalOperand]
        + attn_dim * config.dim
    )
    mlp_params = config.mlp_matrices * config.dim * config.computed_ffn_hidden_dim
    per_layer = attn_params + mlp_params
    output_params = config.vocab_size * config.dim
    active_params = config.n_layers * per_layer + output_params
    attended = _attended_positions(config, seq_len)
    return 6 * active_params + 12 * config.n_layers * attn_dim * attended


def _moe_flops_per_token(config: ModelConfig, seq_len: int) -> int:
    head_dim = config.head_dim
    attn_dim = config.n_heads * head_dim
    attn_params = (
        config.dim * attn_dim
        + 2 * config.dim * (config.n_kv_heads * head_dim)  # type: ignore[reportOptionalOperand]
        + attn_dim * config.dim
    )
    mlp_params = config.mlp_matrices * config.dim * config.computed_ffn_hidden_dim
    expert_mlp_params = config.mlp_matrices * config.dim * config.computed_expert_ffn_hidden_dim
    routed_dim = config.moe.latent_dim or config.dim
    routed_expert_params = config.mlp_matrices * routed_dim * config.computed_expert_ffn_hidden_dim
    latent_projections = 2 * config.dim * config.moe.latent_dim

    n_moe_layers = sum(1 for i in range(config.n_layers) if (i + 1) % config.moe.frequency == 0)
    n_dense_layers = config.n_layers - n_moe_layers

    dense_active = n_dense_layers * (attn_params + mlp_params)
    routed_mlp = config.moe.top_k * routed_expert_params
    shared_mlp = config.moe.shared_experts * expert_mlp_params
    moe_active = n_moe_layers * (attn_params + routed_mlp + latent_projections + shared_mlp)

    output_params = config.vocab_size * config.dim
    active_params = dense_active + moe_active + output_params
    attended = _attended_positions(config, seq_len)
    return 6 * active_params + 12 * config.n_layers * attn_dim * attended


def vision_flops_per_image(model: torch.nn.Module) -> float:
    """FLOPs one image costs a VLM's vision encoder and adapter in a training step.

    The encoder runs ``2 * N`` FLOPs per token forward for its ``N`` parameters over the
    ``num_tokens`` it processes, plus ``4 * layers * tokens**2 * hidden`` for attention when
    its tower's config gives the layers and width. The adapter runs its ``forward_flops``,
    which counts each projection over the tokens it sees, or ``2 * N`` per encoder token
    without one. A module with a trainable parameter also runs the backward, twice the
    forward. Zero for a model without a vision encoder.
    """
    inner = getattr(model, "_orig_mod", model)
    encoder = getattr(inner, "vision_encoder", None)
    if encoder is None:
        return 0.0
    tokens = int(getattr(encoder, "num_tokens", 0))
    config = getattr(getattr(encoder, "vision_tower", None), "config", None)
    attention = 4.0 * getattr(config, "num_hidden_layers", 0) * tokens**2
    attention *= getattr(config, "hidden_size", 0)
    params = list(encoder.parameters())
    forward = 2.0 * sum(p.numel() for p in params) * tokens + attention
    total = forward * (3 if any(p.requires_grad for p in params) else 1)
    adapter = getattr(inner, "adapter", None)
    if adapter is not None:
        params = list(adapter.parameters())
        forward_flops = getattr(adapter, "forward_flops", None)
        forward = (
            forward_flops(tokens)
            if forward_flops is not None
            else 2.0 * sum(p.numel() for p in params) * tokens
        )
        total += forward * (3 if any(p.requires_grad for p in params) else 1)
    return total


def compute_mfu(
    config: ModelConfig,
    tokens_per_sec: float,
    num_gpus: int = 1,
    gpu_peak_tflops: float | None = None,
    seq_len: int | None = None,
) -> float:
    """Compute Model FLOPs Utilization.

    Args:
        config: Model configuration.
        tokens_per_sec: Global throughput (tokens/sec across all GPUs).
        num_gpus: Number of GPUs.
        gpu_peak_tflops: Peak bf16 TFLOPS per GPU. Auto-detected if None.
        seq_len: Actual training sequence length for attention FLOPS.
            Falls back to config.max_seq_len if not provided.

    Returns:
        MFU as a fraction (0.0 to 1.0).
    """
    if gpu_peak_tflops is None:
        gpu_peak_tflops = get_gpu_peak_tflops()

    flops_per_token = estimate_model_flops_per_token(config, seq_len=seq_len)
    achieved_tflops = flops_per_token * tokens_per_sec / 1e12
    peak_tflops = gpu_peak_tflops * num_gpus

    if peak_tflops == 0:
        return 0.0

    return achieved_tflops / peak_tflops
