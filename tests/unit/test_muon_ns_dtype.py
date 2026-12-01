"""``optimizer.muon_ns_dtype``: the dtype Muon's Newton-Schulz step iterates in."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import kempnerforge.training.optimizer as optimizer_module
from kempnerforge.config.optimizer import OptimizerConfig
from kempnerforge.training.optimizer import Muon, _newton_schulz, _orthogonalize_matrix


def _step(ns_dtype: str | None, grads: list[torch.Tensor]) -> tuple[torch.Tensor, Muon]:
    torch.manual_seed(0)
    param = nn.Parameter(torch.randn(24, 16))
    if ns_dtype is None:
        opt = Muon([{"params": [param]}], [{"params": []}], lr=0.1)
    else:
        opt = Muon([{"params": [param]}], [{"params": []}], lr=0.1, ns_dtype=ns_dtype)
    for grad in grads:
        param.grad = grad.clone()
        opt.step()
    return param.detach().clone(), opt


def _grads() -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    return [torch.randn(24, 16, generator=gen) for _ in range(3)]


def test_config_defaults_to_fp32_and_refuses_other_values() -> None:
    assert OptimizerConfig().muon_ns_dtype == "fp32"
    assert OptimizerConfig(muon_ns_dtype="bf16").muon_ns_dtype == "bf16"
    with pytest.raises(ValueError, match="muon_ns_dtype"):
        OptimizerConfig(muon_ns_dtype="fp16")


def test_muon_refuses_other_values() -> None:
    with pytest.raises(ValueError, match="ns_dtype"):
        Muon([{"params": [nn.Parameter(torch.zeros(2, 2))]}], [{"params": []}], ns_dtype="half")


def test_builder_passes_the_dtype() -> None:
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    config = OptimizerConfig(name="muon", lr=0.02, muon_ns_dtype="bf16")
    opt = optimizer_module.build_optimizer(model, config)
    assert isinstance(opt, Muon)
    assert {group["ns_dtype"] for group in opt.param_groups} == {"bf16"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_orthogonalize_matrix_iterates_in_its_dtype(dtype: torch.dtype, monkeypatch) -> None:
    seen: list[torch.dtype] = []

    def spy(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
        seen.append(G.dtype)
        return _newton_schulz(G, steps)

    monkeypatch.setattr(optimizer_module, "_newton_schulz", spy)
    matrix = torch.randn(12, 8)
    out = _orthogonalize_matrix(matrix, 5, dtype)
    assert seen == [dtype]
    assert out.dtype == torch.float32


BF16_UNIT_ROUNDOFF = 2.0**-8


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bf16_newton_schulz_stays_within_bf16_rounding_of_fp32(seed: int) -> None:
    """bf16 Newton-Schulz differs from fp32 by accumulated bf16 rounding, and orthogonalizes alike.

    The input is cast to bf16 (relative error about ``u = 2**-8``) and each of the 5 steps
    rounds three matmul results; the quintic stretches small singular values by up to
    ``a = 3.4445`` per step, so the error grows by a few ``u`` per step. Measured on
    64x32 Gaussian matrices: about ``1u`` after one step and ``8u`` to ``10u`` after five.
    The bound is ``3u`` per step over the 5 steps, ``15u`` (about 0.059). Both outputs'
    singular values sit in the band the quintic converges to (about 0.68 to 1.13), and
    differ by at most a few percent.
    """
    matrix = torch.randn(64, 32, generator=torch.Generator().manual_seed(seed))
    exact = _orthogonalize_matrix(matrix, 5, torch.float32)
    rounded = _orthogonalize_matrix(matrix, 5, torch.bfloat16)
    assert not torch.equal(exact, rounded)
    relative = ((rounded - exact).norm() / exact.norm()).item()
    assert relative < 5 * 3 * BF16_UNIT_ROUNDOFF
    exact_sv = torch.linalg.svdvals(exact)
    rounded_sv = torch.linalg.svdvals(rounded)
    for values in (exact_sv, rounded_sv):
        assert values.min() > 0.6 and values.max() < 1.25
    assert (exact_sv - rounded_sv).abs().max() < 0.05


def test_bf16_path_casts_before_normalizing_and_back_at_the_end(monkeypatch) -> None:
    """The matrix reaches Newton-Schulz already in bf16, and the result comes back in fp32."""
    norms: list[torch.dtype] = []
    original_norm = torch.Tensor.norm

    def spy_norm(self: torch.Tensor, *args, **kwargs):
        norms.append(self.dtype)
        return original_norm(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "norm", spy_norm)
    out = _orthogonalize_matrix(torch.randn(12, 8), 3, torch.bfloat16)
    assert norms == [torch.bfloat16]
    assert out.dtype == torch.float32


def test_default_step_is_bitwise_the_fp32_formula() -> None:
    """The default keeps the step it took before the option: fp32 Newton-Schulz on fp32 momentum."""
    grads = _grads()
    stepped, _ = _step(None, grads)
    torch.manual_seed(0)
    expected = torch.randn(24, 16)
    buf = torch.zeros_like(expected)
    for grad in grads:
        buf.mul_(0.95).add_(grad)
        update = _newton_schulz(buf.float(), steps=5).to(buf.dtype)
        update.mul_(max(1, 24 / 16) ** 0.5)
        expected.add_(update, alpha=-0.1)
    assert torch.equal(stepped, expected)
    assert torch.equal(stepped, _step("fp32", grads)[0])


def test_bf16_step_keeps_fp32_state_and_tracks_the_fp32_step(monkeypatch) -> None:
    seen: list[torch.dtype] = []
    original = optimizer_module._newton_schulz

    def spy(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
        seen.append(G.dtype)
        return original(G, steps)

    monkeypatch.setattr(optimizer_module, "_newton_schulz", spy)
    grads = _grads()
    fp32, _ = _step("fp32", grads)
    seen.clear()
    bf16, opt = _step("bf16", grads)
    assert seen == [torch.bfloat16] * len(grads)
    assert bf16.dtype == torch.float32
    buf = next(iter(opt.state.values()))["momentum_buffer"]
    assert buf.dtype == torch.float32
    assert not torch.equal(bf16, fp32)
    torch.testing.assert_close(bf16, fp32, atol=0.02, rtol=0)


def test_resume_keeps_the_saved_dtype_and_legacy_states_resume_fp32() -> None:
    grads = _grads()
    _, saved = _step("bf16", grads[:1])
    state = saved.state_dict()
    _, fresh = _step(None, grads[:1])
    fresh.load_state_dict(state)
    assert fresh.param_groups[0]["ns_dtype"] == "bf16"

    legacy = saved.state_dict()
    for group in legacy["param_groups"]:
        del group["ns_dtype"]
    _, other = _step("bf16", grads[:1])
    other.load_state_dict(legacy)
    assert other.param_groups[0]["ns_dtype"] == "fp32"
    assert Muon.LEGACY_GROUP_DEFAULTS["ns_dtype"] == "fp32"
