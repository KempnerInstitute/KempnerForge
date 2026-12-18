"""The stage presets load with the precision and optimizer settings of the reference run."""

from __future__ import annotations

from pathlib import Path

import pytest

from kempnerforge.config.loader import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
STAGE1 = CONFIGS / "qwen3_0.6b_siglip2_p16_512_stage1.toml"
STAGE2 = CONFIGS / "qwen3_0.6b_siglip2_p16_512_tile3x3_stage2.toml"


@pytest.mark.parametrize("path", [STAGE1, STAGE2], ids=["stage1", "stage2"])
def test_both_stages_compute_in_bf16_over_fp32_master_weights(path: Path) -> None:
    """Both stages: bf16 compute and gradient reduction, fp32 master weights and loss, TF32."""
    config = load_config(str(path), cli_args=[])
    config.validate(16)
    assert config.train.compute_precision == "bf16"
    assert config.train.fp32_master_weights is True
    assert config.train.tf32 is True
    assert config.train.fp32_cross_entropy is True
    assert config.train.grad_reduce_dtype == "bf16"
    assert config.optimizer.fused is False


def test_stage1_keeps_the_encoder_in_fp32() -> None:
    """Stage 1 trains the encoder with AdamW in fp32 and reduces its gradients in fp32."""
    config = load_config(str(STAGE1), cli_args=[])
    assert config.optimizer.name == "adamw"
    assert config.vision_encoder is not None
    assert config.vision_encoder.mixed_precision == "fp32"
    assert config.vision_encoder.grad_reduce_dtype == "fp32"


def test_stage2_runs_the_encoder_and_newton_schulz_in_bf16() -> None:
    """Stage 2 computes and reduces the encoder in bf16 and orthogonalizes in bf16."""
    config = load_config(str(STAGE2), cli_args=[])
    assert config.optimizer.name == "muon"
    assert config.optimizer.muon_ns_dtype == "bf16"
    assert config.vision_encoder is not None
    assert config.vision_encoder.mixed_precision == "bf16"
    assert config.vision_encoder.grad_reduce_dtype == "bf16"


@pytest.mark.parametrize(
    ("path", "interval", "keep_last_n"), [(STAGE1, 10000, 0), (STAGE2, 1000, 3)], ids=["1", "2"]
)
def test_the_presets_keep_their_checkpoint_cadence(
    path: Path, interval: int, keep_last_n: int
) -> None:
    """The precision settings leave the save interval and retention as they were."""
    config = load_config(str(path), cli_args=[])
    assert (config.checkpoint.interval, config.checkpoint.keep_last_n) == (interval, keep_last_n)
