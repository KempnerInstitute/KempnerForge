"""Exercise the smoke log checks without launching a distributed job."""

import pytest

from tests.smoke.test_smoke import _assert_resume_markers


def _output(position: int, world_size: int = 2, grad_accum: int = 1) -> str:
    return (
        "Auto-resume: found latest checkpoint\n"
        "Restored RNG states\n"
        "Resumed from step 20, 40,960 tokens seen\n"
        f"Resumed DataLoader: epoch=0, position={position}\n"
        "Applied stashed dataloader state\n"
        "Starting training: step=20, max_steps=30, batch_size=4, "
        f"grad_accum={grad_accum}, world_size={world_size}\n"
    )


@pytest.mark.parametrize(("ranks", "accum", "position"), [(1, 1, 80), (2, 1, 160), (4, 2, 640)])
def test_resume_uses_global_sample_count(ranks, accum, position):
    _assert_resume_markers(_output(position, ranks, accum), expected_resume_step=20)


@pytest.mark.parametrize("position", [0, 20, 80, 1600])
def test_wrong_resume_position(position):
    with pytest.raises(AssertionError, match="position"):
        _assert_resume_markers(_output(position), expected_resume_step=20)


def test_wrong_resume_epoch():
    with pytest.raises(AssertionError, match="epoch"):
        _assert_resume_markers(_output(160).replace("epoch=0", "epoch=1"), expected_resume_step=20)
