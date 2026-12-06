"""A ``train_state.pt`` written under NumPy 2 loads at the numpy floor.

``uv.lock`` installs NumPy 2, which pickles arrays through ``numpy._core``. numpy 1.26.0 has
no such module, so it cannot resume from such a checkpoint; 1.26.1 added stubs that read it.
``data/train_state_numpy2.pt`` is what ``CheckpointManager`` writes: ``torch.save`` of
``build_train_state(step=7, tokens_seen=896)``, run with numpy 2.4.4 and torch 2.14.1 right
after ``np.random.seed(746)``, ``random.seed(746)`` and ``torch.manual_seed(746)``.
"""

from __future__ import annotations

import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch

from kempnerforge.checkpoint.manager import _load_train_state
from kempnerforge.checkpoint.state import get_rng_state, set_rng_state

FIXTURE = Path(__file__).parent / "data" / "train_state_numpy2.pt"
SEED = 746


class TestTrainStateFromNumpy2:
    def test_the_fixture_pickles_its_arrays_through_numpy_core(self):
        """A fixture regenerated under NumPy 1 would stop testing the NumPy 2 format."""
        with zipfile.ZipFile(FIXTURE) as archive:
            (name,) = [name for name in archive.namelist() if name.endswith("data.pkl")]
            data = archive.read(name)
        assert b"numpy._core.multiarray" in data
        assert b"numpy.core.multiarray" not in data

    def test_it_loads_and_restores_every_rng_stream(self, tmp_path):
        path = tmp_path / "train_state.pt"
        shutil.copyfile(FIXTURE, path)
        path.chmod(0o600)
        before = get_rng_state()
        try:
            state = _load_train_state(path)
            set_rng_state(state["rng"])
            drawn = (random.random(), np.random.randint(0, 2**31, size=4).tolist(), torch.rand(4))
        finally:
            set_rng_state(before)
        assert (state["step"], state["tokens_seen"]) == (7, 896)
        assert drawn[0] == random.Random(SEED).random()
        assert drawn[1] == np.random.RandomState(SEED).randint(0, 2**31, size=4).tolist()
        assert torch.equal(drawn[2], torch.rand(4, generator=torch.Generator().manual_seed(SEED)))
