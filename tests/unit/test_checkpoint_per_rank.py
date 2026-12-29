"""Unit tests for per-rank dataloader/RNG checkpoint state (schema v1 envelope).

Four simulated ranks with distinct loader cursors, prefetch depths, and RNG
streams prove that each rank saves and restores its own payload. Legacy
checkpoints, topology mismatches, and mid-save interruption cover the
compatibility and durability surface. An RNG capture that its rank's restore
would refuse, on any rank, is refused on every rank as malformed state, as are
CUDA RNG captures that are empty on every rank, which agree in size, on the
topology that saved them and on another world size with
``checkpoint.ignore_rank_state_mismatch``, and a CUDA capture that one rank's CUDA
generator refuses, which the ranks share in the gather of their layouts. Where
CUDA is available, a CUDA capture of the right form and size that the CUDA
generator refuses is refused with the flag or without, and captures that
``torch.cuda.get_rng_state`` took restore. On a CPU runner, a stand-in CUDA
generator runs that check: it takes captures of its size in rank order and names
the first it refuses, a generator that cannot be made is a verdict rather than an
error, and each rank shares its own verdict in the gather, so every rank refuses
alike or restores its own streams. Uses the mocked-DCP manager patterns
from test_checkpoint.py.

The layout fixtures ``DP4``, ``DP2_TP2`` and ``PP2_DP2`` are hand-enumerated
global rank -> ``(dp_rank, dp_size)`` maps for a 4-rank job under
``dp_shard=4``, under ``dp_shard=2`` with ``tp=2``, and under ``pp=2`` with
``dp_shard=2``; the device mesh is row-major over
``(pp, dp_replicate, dp_shard, ep, tp)``.
"""

from __future__ import annotations

import pickle
import random
import re
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import kempnerforge.checkpoint.manager as mgr_mod
from kempnerforge.checkpoint.layout import DCP_INDEX_FILE
from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.checkpoint.state import (
    PER_RANK_KEY,
    PER_RANK_VERSION,
    RankStateMismatchError,
    build_per_rank_envelope,
    build_train_state,
    capture_rank_state,
    cuda_rng_problem,
    get_rng_state,
    restore_train_state,
    saved_data_position,
    select_rank_state,
    set_rng_state,
)
from kempnerforge.config.schema import AsyncCheckpointMode, CheckpointConfig

WORLD = 4


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _draw() -> tuple[float, float, float]:
    """One draw from each generator; identifies the stream position exactly."""
    return (random.random(), float(np.random.random()), float(torch.rand(())))


def _mk_payloads(
    seed_base: int, cursor_base: int
) -> tuple[dict[int, dict], dict[int, tuple[float, float, float]]]:
    """Distinct, verifiable payloads for ranks 0..WORLD-1.

    Each payload holds that rank's RNG capture and a loader cursor with a
    rank-specific prefetch depth; ``expected[r]`` is the next draw rank r's
    streams must reproduce after restore.
    """
    payloads: dict[int, dict] = {}
    expected: dict[int, tuple[float, float, float]] = {}
    for r in range(WORLD):
        _seed_all(seed_base + r)
        payloads[r] = {
            "rng": get_rng_state(),
            "dataloader": {"cursor": cursor_base + r, "prefetch_depth": 1 + r},
        }
        expected[r] = _draw()
    return payloads, expected


class _FakeScheduler:
    """The scheduler surface the manager uses: ``state_dict`` / ``load_state_dict``."""

    def __init__(self, last_lr: float) -> None:
        self.last_lr = last_lr
        self.restored: dict | None = None

    def state_dict(self) -> dict:
        return {"last_lr": self.last_lr}

    def load_state_dict(self, state: dict) -> None:
        self.restored = dict(state)
        self.last_lr = state["last_lr"]


def _mock_dcp_reads(monkeypatch) -> None:
    """Mock out ``dcp.load`` and the reads of the DCP index before it, which a mocked save
    never wrote: the index of the ``torch.nn.Linear`` the mocked managers hold, with optimizer
    state."""
    reader = MagicMock()
    reader.read_metadata.return_value.state_dict_metadata = {
        "optimizer": None,
        "model.weight": None,
        "model.bias": None,
    }
    monkeypatch.setattr(
        "kempnerforge.checkpoint.manager.dcp.FileSystemReader", MagicMock(return_value=reader)
    )
    monkeypatch.setattr("kempnerforge.checkpoint.manager.dcp.load", MagicMock())


def _mock_mgr(tmp_path, monkeypatch, dp_info=None, **cfg_kwargs) -> CheckpointManager:
    """CheckpointManager with DCP calls mocked out (same seam as test_checkpoint)."""
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    config = CheckpointConfig(dir=str(tmp_path), keep_last_n=5, **cfg_kwargs)
    mgr = CheckpointManager(config, model, opt, dp_info=dp_info)
    monkeypatch.setattr(mgr._async_ckpt, "save", MagicMock())
    _mock_dcp_reads(monkeypatch)
    return mgr


def _install_fake_world(
    monkeypatch, payloads: dict[int, dict], events: list, layout: dict | None = None
) -> None:
    """Simulate a WORLD-rank job around rank 0's manager.

    ``all_gather_object`` fills the output list with every rank's
    ``(global_rank, dp_coordinates, serialized payload)``, exactly as the real
    collective would (coordinates from ``layout``, or None); events record the
    agreement before the write, the gather and the closing status agreement with
    the group they ran on, and each agreement reports no failure on any rank.
    """
    monkeypatch.setattr(mgr_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mgr_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(mgr_mod.dist, "get_world_size", lambda group=None: WORLD)
    monkeypatch.setattr(mgr_mod.dist, "new_group", lambda backend=None: "GLOO_PG")
    monkeypatch.setattr(
        mgr_mod.dist, "all_reduce", lambda flags, group=None: events.append(("agree", group))
    )

    def fake_all_gather(obj_list, obj, group=None):
        events.append(("gather", group))
        for r in range(WORLD):
            dp = layout[r] if layout is not None else None
            obj_list[r] = (r, dp, pickle.dumps(payloads[r]))

    monkeypatch.setattr(mgr_mod.dist, "all_gather_object", fake_all_gather)


def _save_four_rank_ckpt(
    tmp_path, monkeypatch, payloads, step: int, layout=None, scheduler=None, extra=None
) -> list:
    """Write a real ``step_N`` checkpoint whose envelope holds the payloads.

    The saving process is rank 0: its live RNG streams and loader are rank 0's,
    so the single-copy ``rng``/``dataloader`` keys hold ``payloads[0]``.
    """
    events: list = []

    class Rank0Loader:
        def state_dict(self):
            return dict(payloads[0]["dataloader"])

    with monkeypatch.context() as m:
        _install_fake_world(m, payloads, events, layout=layout)
        mgr = _mock_mgr(tmp_path, m, dp_info=layout[0] if layout is not None else None)
        set_rng_state(payloads[0]["rng"])
        loader = Rank0Loader() if "dataloader" in payloads[0] else None
        mgr.save(
            step=step,
            tokens_seen=step * 64,
            scheduler=scheduler,
            dataloader=loader,
            extra=extra,
        )
    return events


def _model_check_gather(world: int):
    """A ``gather_object`` that hands rank 0 the calling rank's object as every rank's."""

    def gather(obj, object_gather_list=None, dst=0, group=None):
        if object_gather_list is not None:
            object_gather_list[:] = [obj] * world

    return gather


def _install_fake_load_world(
    m,
    rank: int,
    layout: dict | None,
    ckpt_dir: Path,
    gathers: list,
    world: int = WORLD,
    cuda_problems: dict[int, str] | None = None,
):
    """Simulate global rank ``rank`` of a ``world``-rank job during ``load()``.

    Broadcasts deliver rank 0's values (the checkpoint it picks, the file-existence
    flag, then the train state rank 0 reads). The gather delivers every rank's current
    ``(global_rank, dp_coordinates, cuda_problem)``, the coordinates from ``layout`` and
    the refusal ``cuda_problems`` gives the rank's CUDA generator, None by default, and
    records what this rank contributed and on which group. The load's agreements report no
    failure on any other rank, and its all-reduce of whether any rank passed a loader finds
    none but this rank's. The model check hands rank 0 this rank's model as every rank's, and
    its verdict delivers nothing to refuse.
    """
    m.setattr(mgr_mod.dist, "is_initialized", lambda: True)
    m.setattr(mgr_mod.dist, "get_rank", lambda group=None: rank)
    m.setattr(mgr_mod.dist, "get_world_size", lambda group=None: world)
    m.setattr(mgr_mod.dist, "new_group", lambda backend=None: "GLOO_PG")
    m.setattr(mgr_mod.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    ts_path = ckpt_dir / "train_state.pt"

    def fake_broadcast(obj_list, src=0, group=None):
        if isinstance(obj_list[0], dict) and obj_list[0].keys() == {"dir", "layout", "error"}:
            obj_list[0] = {"dir": str(ckpt_dir), "layout": None, "error": None}
            return
        if obj_list[0] is False:
            obj_list[0] = ts_path.exists()
        elif obj_list[0] == (None, None):
            obj_list[0] = (torch.load(ts_path, weights_only=False), None)

    def fake_all_gather(obj_list, obj, group=None):
        gathers.append((obj, group))
        for r in range(world):
            dp = layout[r] if layout is not None else None
            obj_list[r] = (r, dp, (cuda_problems or {}).get(r))

    m.setattr(mgr_mod.dist, "broadcast_object_list", fake_broadcast)
    m.setattr(mgr_mod.dist, "all_gather_object", fake_all_gather)
    m.setattr(mgr_mod.dist, "gather_object", _model_check_gather(world))


def _load_in_layout(
    tmp_path, monkeypatch, rank: int, step: int, layout: dict | None, scheduler=None, **cfg
):
    """Resume as global rank ``rank`` of a WORLD-rank job with the given current
    data-parallel layout. Seeds every generator with 555 right before the load,
    so a discarded state leaves seed 555's streams in place."""
    gathers: list = []
    ckpt_dir = Path(tmp_path) / f"step_{step}"
    with monkeypatch.context() as m:
        _install_fake_load_world(m, rank, layout, ckpt_dir, gathers)
        mgr = _mock_mgr(tmp_path, m, dp_info=layout[rank] if layout is not None else None, **cfg)
        _seed_all(555)
        result = mgr.load(path=str(ckpt_dir), scheduler=scheduler, exact_resume=True)
    return mgr, result, gathers


def _load_as_rank(tmp_path, monkeypatch, rank: int, step: int, world_size: int = WORLD, **cfg):
    """Resume from a checkpoint as a simulated rank of a ``world_size`` job."""
    mgr = _mock_mgr(tmp_path, monkeypatch, **cfg)
    mgr._rank = rank
    mgr._world_size = world_size
    result = mgr.load(path=str(Path(tmp_path) / f"step_{step}"), exact_resume=True)
    return mgr, result


class TestPerRankEnvelopeSchema:
    def test_schema_v1_shape(self):
        """Schema v1: {'version': 1, 'world_size': W, 'data_parallel': layout | None,
        'ranks': {rank: payload}}."""
        entries = {0: {"rng": {}}, 1: {"rng": {}}}
        env = build_per_rank_envelope(entries, world_size=2)
        assert set(env) == {"version", "world_size", "data_parallel", "ranks"}
        assert env["version"] == PER_RANK_VERSION == 1
        assert env["world_size"] == 2
        assert env["data_parallel"] is None
        assert env["ranks"] is entries

    def test_schema_v1_records_a_layout(self):
        layout = {0: (0, 1), 1: (0, 1)}
        env = build_per_rank_envelope({0: {"rng": {}}, 1: {"rng": {}}}, 2, data_parallel=layout)
        assert env["data_parallel"] == {0: (0, 1), 1: (0, 1)}

    @pytest.mark.parametrize(
        "layout",
        [
            {0: (0, 2)},
            {0: (0, 2), 1: (2, 2)},
            {0: (0, 2), 1: ("1", 2)},
        ],
        ids=["rank_missing", "dp_rank_out_of_range", "dp_rank_not_an_int"],
    )
    def test_build_refuses_malformed_layout(self, layout):
        with pytest.raises(ValueError, match="data-parallel layout"):
            build_per_rank_envelope({0: {"rng": {}}, 1: {"rng": {}}}, 2, data_parallel=layout)

    def test_build_refuses_missing_rank(self):
        with pytest.raises(ValueError, match=r"rank 0\.\.2"):
            build_per_rank_envelope({0: {}, 2: {}}, world_size=3)

    def test_build_refuses_extra_rank(self):
        with pytest.raises(ValueError, match="per-rank envelope"):
            build_per_rank_envelope({0: {}, 1: {}}, world_size=1)

    def test_capture_without_loader_has_rng_only(self):
        payload = capture_rank_state(None)
        assert set(payload) == {"rng"}
        assert "torch_cpu" in payload["rng"]

    def test_capture_with_stateful_loader(self):
        class Loader:
            def state_dict(self):
                return {"cursor": 11}

        payload = capture_rank_state(Loader())
        assert payload["dataloader"] == {"cursor": 11}

    def test_capture_ignores_stateless_loader(self):
        class Plain:
            pass

        assert "dataloader" not in capture_rank_state(Plain())

    def test_select_returns_each_ranks_own_entry(self):
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        env = build_per_rank_envelope(payloads, world_size=WORLD)
        for r in range(WORLD):
            entry = select_rank_state(env, rank=r, world_size=WORLD)
            assert entry["dataloader"] == {"cursor": 100 + r, "prefetch_depth": 1 + r}

    def test_select_refuses_world_size_change(self):
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        env = build_per_rank_envelope(payloads, world_size=WORLD)
        with pytest.raises(RankStateMismatchError, match="world_size=4.*world_size=2") as exc:
            select_rank_state(env, rank=0, world_size=2)
        assert "ignore_rank_state_mismatch" in str(exc.value)

    def test_saved_data_position_is_rank_zeros_loader_state(self):
        """The position a resume onto another topology keeps, read on any rank."""
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        env = build_per_rank_envelope(payloads, world_size=WORLD, data_parallel=DP4)
        assert saved_data_position(env) == {"cursor": 100, "prefetch_depth": 1}
        for p in payloads.values():
            del p["dataloader"]
        assert saved_data_position(build_per_rank_envelope(payloads, world_size=WORLD)) is None

    def test_saved_data_position_gives_a_stream_its_own_data_parallel_ranks_position(self):
        """A stream's parts differ in length, so a rank on the saved data-parallel size
        resumes from the position its own data-parallel rank saved.

        Saved as dp 2 x tp 2: global ranks 0 and 1 hold data-parallel rank 0's count,
        2 and 3 rank 1's. On another data-parallel size, or with no coordinates, every
        rank gets rank 0's, which the streaming loader then refuses or replays as
        before. A map-style position is rank 0's for every rank.
        """
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        for r, p in payloads.items():
            p["dataloader"] = {
                "epoch": 1,
                "batches_yielded": 19 if r < 2 else 5,
                "stream": {"data_parallel_size": 2},
                "data_parallel_rank": r // 2,
            }
        env = build_per_rank_envelope(payloads, world_size=WORLD, data_parallel=DP2_TP2)
        assert saved_data_position(env, (0, 2))["batches_yielded"] == 19
        assert saved_data_position(env, (1, 2))["batches_yielded"] == 5
        for other in [(1, 4), (0, 1), None]:
            assert saved_data_position(env, other)["batches_yielded"] == 19, other
        mapped, _ = _mk_payloads(seed_base=10, cursor_base=100)
        env = build_per_rank_envelope(mapped, world_size=WORLD, data_parallel=DP2_TP2)
        assert saved_data_position(env, (1, 2)) == {"cursor": 100, "prefetch_depth": 1}

    @pytest.mark.parametrize(
        ("defect", "reason"),
        [
            ("missing_entry", r"no payload for ranks \[2\] of world_size=4"),
            ("no_rng", r"entry for rank 0 lacks a complete 'rng' capture"),
            ("dataloader_on_some_ranks", r"no 'dataloader' state for ranks \[1\] while"),
        ],
        ids=["missing_entry", "no_rng", "dataloader_on_some_ranks"],
    )
    def test_saved_data_position_refuses_an_unsound_envelope(self, defect, reason):
        """The envelope is checked on the topology that saved it, so no rank keeps a guess."""
        with pytest.raises(ValueError, match=reason) as exc:
            saved_data_position(_defective_envelope(defect))
        assert not isinstance(exc.value, RankStateMismatchError)

    def test_select_refuses_newer_version(self):
        env = {"version": PER_RANK_VERSION + 1, "world_size": 1, "ranks": {0: {}}}
        with pytest.raises(ValueError, match="newer"):
            select_rank_state(env, rank=0, world_size=1)

    @pytest.mark.parametrize(
        "envelope",
        [
            "not-a-dict",
            {"version": 1, "world_size": 1},
            {"version": 1, "world_size": 1, "ranks": [("0", {})]},
            {"version": "1", "world_size": 1, "ranks": {0: {}}},
            {"version": 0, "world_size": 1, "ranks": {0: {}}},
            {"version": 1, "world_size": "4", "ranks": {0: {}}},
        ],
        ids=[
            "not_a_dict",
            "no_ranks",
            "ranks_not_a_dict",
            "version_not_int",
            "version_below_one",
            "world_size_not_int",
        ],
    )
    def test_select_refuses_malformed(self, envelope):
        with pytest.raises(ValueError):
            select_rank_state(envelope, rank=0, world_size=1)

    def test_select_refuses_missing_own_rank(self):
        env = {"version": 1, "world_size": 2, "data_parallel": None, "ranks": {0: {"rng": {}}}}
        with pytest.raises(ValueError, match=r"no payload for ranks \[1\]"):
            select_rank_state(env, rank=1, world_size=2)

    def test_restore_keeps_envelope_out_of_extra(self):
        env = build_per_rank_envelope({0: {"rng": get_rng_state()}}, world_size=1)
        state = build_train_state(step=3, tokens_seen=96, extra={"phase_idx": 2}, per_rank=env)
        step, tokens, extra = restore_train_state(state)
        assert (step, tokens) == (3, 96)
        assert extra == {"phase_idx": 2}


def _defective_envelope(defect: str) -> dict:
    """A WORLD-rank envelope carrying exactly one described defect."""
    payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
    ranks: dict = dict(payloads)
    if defect == "empty_entry":
        ranks[1] = {}
    elif defect == "missing_entry":
        del ranks[2]
    elif defect == "extra_entry":
        ranks[WORLD] = dict(payloads[0])
    elif defect == "entry_not_dict":
        ranks[3] = None
    elif defect == "no_rng":
        del ranks[0]["rng"]
    elif defect == "rng_not_dict":
        ranks[2]["rng"] = "state"
    elif defect == "rng_empty":
        ranks[2]["rng"] = {}
    elif defect == "rng_without_torch_cpu":
        del ranks[1]["rng"]["torch_cpu"]
    elif defect == "dataloader_on_some_ranks":
        del ranks[1]["dataloader"]
    elif defect == "dataloader_not_dict":
        ranks[3]["dataloader"] = None
    elif defect == "str_rank_keys":
        ranks = {str(r): p for r, p in payloads.items()}
    elif defect == "rng_python_none":
        ranks[1]["rng"]["python"] = None
    elif defect == "rng_numpy_not_a_state":
        ranks[2]["rng"]["numpy"] = "state"
    elif defect == "rng_torch_cpu_wrong_size":
        ranks[3]["rng"]["torch_cpu"] = torch.zeros(5, dtype=torch.uint8)
    elif defect == "rng_torch_cuda_empty_on_every_rank":
        for entry in ranks.values():
            entry["rng"]["torch_cuda"] = torch.zeros(0, dtype=torch.uint8)
    else:
        raise AssertionError(defect)
    return {"version": PER_RANK_VERSION, "world_size": WORLD, "data_parallel": None, "ranks": ranks}


_ENVELOPE_DEFECTS = [
    "empty_entry",
    "missing_entry",
    "extra_entry",
    "entry_not_dict",
    "no_rng",
    "rng_not_dict",
    "rng_empty",
    "rng_without_torch_cpu",
    "dataloader_on_some_ranks",
    "dataloader_not_dict",
    "str_rank_keys",
    "rng_python_none",
    "rng_numpy_not_a_state",
    "rng_torch_cpu_wrong_size",
    "rng_torch_cuda_empty_on_every_rank",
]


def _corrupt_saved_entry(tmp_path, step: int, defect: str) -> None:
    """Rewrite a saved checkpoint's envelope: rank 2's entry missing or empty, its Python RNG
    state None, every rank's CUDA RNG capture an empty tensor of bytes (``empty_cuda``), which
    is alike on every rank and so passes a comparison of sizes, every rank's a 16-byte one
    (``cuda``), or the envelope's version one newer than this code reads."""
    path = Path(tmp_path) / f"step_{step}" / "train_state.pt"
    raw = torch.load(path, weights_only=False)
    if defect == "missing_entry":
        del raw[PER_RANK_KEY]["ranks"][2]
    elif defect == "empty_entry":
        raw[PER_RANK_KEY]["ranks"][2] = {}
    elif defect == "bad_rng":
        raw[PER_RANK_KEY]["ranks"][2]["rng"]["python"] = None
    elif defect in ("empty_cuda", "cuda"):
        size = 0 if defect == "empty_cuda" else 16
        for entry in raw[PER_RANK_KEY]["ranks"].values():
            entry["rng"]["torch_cuda"] = torch.zeros(size, dtype=torch.uint8)
    elif defect == "newer_version":
        raw[PER_RANK_KEY]["version"] = PER_RANK_VERSION + 1
    else:
        raise AssertionError(defect)
    torch.save(raw, path)


EMPTY_CUDA = (
    r"entry for rank 0 has an RNG capture that cannot be restored: its 'torch_cuda' stream, an "
    r"empty tensor, which holds no CUDA generator state"
)

_UNSOUND = [
    ("missing_entry", r"no payload for ranks \[2\] of world_size=4"),
    ("empty_entry", r"entry for rank 2 lacks a complete 'rng' capture"),
    ("bad_rng", r"entry for rank 2 has an RNG capture that cannot be restored: its 'python'"),
    ("empty_cuda", EMPTY_CUDA),
    ("newer_version", r"version 2 is newer than this code reads"),
]


class TestEnvelopeValidatedBeforeSelection:
    """A defect anywhere in the envelope is every rank's decision, not one rank's."""

    @pytest.mark.parametrize("defect", _ENVELOPE_DEFECTS)
    def test_every_rank_refuses_with_the_same_reason(self, defect):
        env = _defective_envelope(defect)
        reasons = []
        for r in range(WORLD):
            with pytest.raises(ValueError) as exc:
                select_rank_state(env, rank=r, world_size=WORLD)
            reasons.append(str(exc.value))
        assert len(set(reasons)) == 1, f"ranks disagree on {defect}: {reasons}"

    def test_an_envelope_of_a_vast_world_is_refused_without_counting_its_ranks(self):
        """It names the first eight ranks it lacks and stops looking there, so a world size far
        above the ranks present, as a damaged envelope can hold, is refused at once."""
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        world = 10**12
        env = {"version": 1, "world_size": world, "data_parallel": None, "ranks": {0: payloads[0]}}
        reason = f"no payload for ranks [1, 2, 3, 4, 5, 6, 7, 8, ...] of world_size={world}"
        with pytest.raises(ValueError, match=re.escape(reason)):
            select_rank_state(env, rank=0, world_size=WORLD)

    def test_rng_only_entries_are_complete(self):
        """A loader without state_dict leaves every entry rng-only; that is valid."""
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        for p in payloads.values():
            del p["dataloader"]
        env = {"version": 1, "world_size": WORLD, "data_parallel": None, "ranks": payloads}
        for r in range(WORLD):
            assert set(select_rank_state(env, rank=r, world_size=WORLD)) == {"rng"}

    @staticmethod
    def _cuda_envelope(without_cuda: list[int]) -> dict:
        """Every entry carries a 'torch_cuda' capture except ranks ``without_cuda``."""
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        for r, p in payloads.items():
            p["rng"].pop("torch_cuda", None)
            if r not in without_cuda:
                p["rng"]["torch_cuda"] = torch.zeros(16, dtype=torch.uint8)
        return {"version": 1, "world_size": WORLD, "data_parallel": None, "ranks": payloads}

    @pytest.mark.parametrize("without_cuda", [[], list(range(WORLD))], ids=["all", "none"])
    def test_torch_cuda_on_all_or_no_ranks_is_complete(self, without_cuda):
        env = self._cuda_envelope(without_cuda)
        for r in range(WORLD):
            assert select_rank_state(env, rank=r, world_size=WORLD) is env["ranks"][r]

    def test_torch_cuda_on_some_ranks_refused_on_every_rank(self):
        """A rank without the CUDA capture would resume with fresh CUDA streams."""
        env = self._cuda_envelope(without_cuda=[1])
        reasons = []
        for r in range(WORLD):
            with pytest.raises(ValueError, match=r"'torch_cuda' missing on ranks \[1\]") as exc:
                select_rank_state(env, rank=r, world_size=WORLD)
            reasons.append(str(exc.value))
        assert len(set(reasons)) == 1, f"ranks disagree: {reasons}"

    @pytest.mark.parametrize(
        ("rank", "capture", "reason"),
        [
            (
                1,
                torch.zeros(16, dtype=torch.float32),
                r"entry for rank 1 has an RNG capture that cannot be restored: its 'torch_cuda' "
                r"stream, a torch.float32 tensor on cpu, where torch.cuda.get_rng_state\(\) "
                r"captures a contiguous CPU tensor of bytes",
            ),
            (
                1,
                [0] * 16,
                r"entry for rank 1 has an RNG capture that cannot be restored: its 'torch_cuda' "
                r"stream, a list, where",
            ),
            (
                2,
                torch.zeros(15, dtype=torch.uint8),
                r"'torch_cuda' captures differ in size across ranks: those of ranks \[2\] do not "
                r"hold rank 0's 16 bytes",
            ),
        ],
        ids=["not_bytes", "not_a_tensor", "another_size"],
    )
    def test_a_torch_cuda_capture_its_restore_would_refuse_is_refused_on_every_rank(
        self, rank, capture, reason
    ):
        """A CUDA capture restores only where CUDA is available, so it is checked by its form:
        a CPU tensor of bytes, of the size every other rank's holds. Every rank refuses the
        envelope, without CUDA too, with one reason."""
        env = self._cuda_envelope(without_cuda=[])
        env["ranks"][rank]["rng"]["torch_cuda"] = capture
        reasons = []
        for r in range(WORLD):
            with pytest.raises(ValueError, match=reason) as exc:
                select_rank_state(env, rank=r, world_size=WORLD)
            reasons.append(str(exc.value))
        assert len(set(reasons)) == 1, f"ranks disagree: {reasons}"

    def test_the_check_of_every_ranks_rng_capture_changes_no_live_stream(self):
        """Each capture is set on throwaway generators, so checking an envelope, whose last
        rank's capture its restore would refuse, leaves this process's streams as they were."""
        env = _defective_envelope("rng_torch_cpu_wrong_size")
        _seed_all(555)
        untouched = _draw()
        _seed_all(555)
        with pytest.raises(ValueError, match=r"entry for rank 3 has an RNG capture"):
            select_rank_state(env, rank=0, world_size=WORLD)
        assert _draw() == untouched

    @pytest.mark.parametrize(
        ("defect", "reason"),
        [
            ("missing_entry", r"no payload for ranks \[2\]"),
            ("empty_entry", r"entry for rank 2 lacks a complete 'rng' capture"),
            ("empty_cuda", EMPTY_CUDA),
        ],
    )
    def test_load_refuses_on_every_rank(self, tmp_path, monkeypatch, defect, reason):
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        _corrupt_saved_entry(tmp_path, step=7, defect=defect)
        for r in range(WORLD):
            with pytest.raises(ValueError, match=reason):
                _load_as_rank(tmp_path, monkeypatch, rank=r, step=7)

    @pytest.mark.parametrize(("defect", "reason"), _UNSOUND, ids=[d for d, _ in _UNSOUND])
    def test_the_flag_does_not_cover_an_unsound_envelope(
        self, tmp_path, monkeypatch, defect, reason
    ):
        """``ignore_rank_state_mismatch`` covers a changed topology alone.

        On the topology that saved it, an envelope that is incomplete, malformed or of a
        newer schema version is refused on every rank with the flag set, as without it,
        with one message that names the checkpoint, the defect and the warm start that goes
        on without the per-rank state, with checkpoint.resume_path unset, which the config
        refuses beside load_path. No rank keeps a data position or restores RNG state.
        """
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        _corrupt_saved_entry(tmp_path, step=7, defect=defect)
        ckpt_dir = Path(tmp_path) / "step_7"
        messages = []
        for r in range(WORLD):
            mgr = _mock_mgr(tmp_path, monkeypatch, ignore_rank_state_mismatch=True)
            mgr._rank = r
            mgr._world_size = WORLD
            _seed_all(555)
            untouched = _draw()
            _seed_all(555)
            with pytest.raises(ValueError, match=reason) as exc:
                mgr.load(path=str(ckpt_dir), exact_resume=True)
            assert not isinstance(exc.value, RankStateMismatchError)
            assert mgr._pending_dataloader_state is None, f"rank {r} kept a loader cursor"
            assert _draw() == untouched, f"rank {r} restored RNG from a defective envelope"
            messages.append(str(exc.value))
        assert len(set(messages)) == 1, f"ranks disagree: {messages}"
        assert messages[0].startswith(f"Cannot resume {ckpt_dir}: its per-rank")
        assert "with the flag or without" in messages[0]
        assert (
            f"checkpoint.load_path={str(ckpt_dir)!r}, with checkpoint.resume_path unset, and a "
            "checkpoint.dir that holds no checkpoint" in messages[0]
        ), messages[0]

    @pytest.mark.parametrize(
        ("world", "lenient"),
        [(WORLD, False), (2, True)],
        ids=["saved_topology", "another_world_size_with_the_flag"],
    )
    def test_a_capture_one_ranks_cuda_generator_refuses_is_refused_on_every_rank(
        self, tmp_path, monkeypatch, world, lenient
    ):
        """Every rank holds a 16-byte CUDA capture of one form and size, and rank 1's CUDA
        generator refuses rank 3's, which the ranks learn in the gather of their layouts. Every
        rank refuses the envelope with rank 1's reason, also a rank whose own check found
        nothing, as one without CUDA does, on the topology that saved it and on another world
        size with the flag, before any rank keeps a data position or restores a random
        stream."""
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        _corrupt_saved_entry(tmp_path, step=7, defect="cuda")
        ckpt_dir = Path(tmp_path) / "step_7"
        refusal = (
            "per-rank state envelope entry for rank 3 has an RNG capture that cannot be "
            "restored: its 'torch_cuda' stream, which a CUDA generator on rank 1 of this run "
            "refuses (RuntimeError: RNG state is wrong size)"
        )
        messages = []
        for r in range(world):
            with monkeypatch.context() as m:
                problems = {1: refusal}
                _install_fake_load_world(m, r, None, ckpt_dir, [], world, cuda_problems=problems)
                mgr = _mock_mgr(tmp_path, m, ignore_rank_state_mismatch=lenient)
                _seed_all(555)
                untouched = _draw()
                _seed_all(555)
                with pytest.raises(ValueError, match=re.escape(refusal)) as exc:
                    mgr.load(path=str(ckpt_dir), exact_resume=True)
            assert not isinstance(exc.value, RankStateMismatchError)
            assert mgr._pending_dataloader_state is None, f"rank {r} kept a data position"
            assert _draw() == untouched, f"rank {r} restored RNG past a refused capture"
            messages.append(str(exc.value))
        assert len(set(messages)) == 1, f"ranks disagree: {messages}"
        assert messages[0].startswith(f"Cannot resume {ckpt_dir}: its per-rank"), messages[0]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestCudaCapturesWhereCudaIsAvailable:
    """Where CUDA is available, a rank sets every saved CUDA RNG capture on a throwaway CUDA
    generator, so a capture of the right form and size that the restoring torch refuses is
    refused before the topology is compared, and a sound one still restores."""

    @pytest.mark.parametrize(
        ("world", "lenient"),
        [(WORLD, False), (WORLD, True), (2, True)],
        ids=["saved_topology", "saved_topology_with_the_flag", "another_world_size_with_the_flag"],
    )
    def test_a_capture_the_cuda_generator_refuses_is_refused_with_the_flag_or_without(
        self, tmp_path, monkeypatch, world, lenient
    ):
        """Every rank's CUDA capture is 3 bytes, a contiguous CPU tensor of bytes of one size
        that is not empty, which the checks of form and size pass and a CUDA generator refuses.
        Each rank refuses it as malformed state naming its CUDA generator's reason, with the
        flag or without, and no CPU or CUDA stream and no data position is restored."""
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        path = Path(tmp_path) / "step_7" / "train_state.pt"
        raw = torch.load(path, weights_only=False)
        for entry in raw[PER_RANK_KEY]["ranks"].values():
            entry["rng"]["torch_cuda"] = torch.zeros(3, dtype=torch.uint8)
        torch.save(raw, path)
        for r in range(world):
            mgr = _mock_mgr(tmp_path, monkeypatch, ignore_rank_state_mismatch=lenient)
            mgr._rank = r
            mgr._world_size = world
            _seed_all(555)
            untouched = (_draw(), torch.cuda.get_rng_state())
            _seed_all(555)
            reason = (
                r"Cannot resume .*: its per-rank .*entry for rank 0 has an RNG capture that cannot "
                rf"be restored: its 'torch_cuda' stream, which a CUDA generator on rank {r} of "
                r"this run refuses \(RuntimeError: "
            )
            with pytest.raises(ValueError, match=reason) as exc:
                mgr.load(path=str(path.parent), exact_resume=True)
            assert not isinstance(exc.value, RankStateMismatchError)
            assert mgr._pending_dataloader_state is None, f"rank {r} kept a data position"
            after = (_draw(), torch.cuda.get_rng_state())
            assert after[0] == untouched[0], f"rank {r} restored a CPU stream"
            assert torch.equal(after[1], untouched[1]), f"rank {r} changed its CUDA stream"

    def test_each_rank_restores_its_own_cuda_capture(self, tmp_path, monkeypatch):
        """Captures that torch.cuda.get_rng_state took pass the check, and each rank of the
        topology that saved them resumes its own CUDA stream."""
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        assert all("torch_cuda" in p["rng"] for p in payloads.values())
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        for r in range(WORLD):
            torch.cuda.manual_seed(555)
            _load_as_rank(tmp_path, monkeypatch, rank=r, step=7)
            assert torch.equal(torch.cuda.get_rng_state(), payloads[r]["rng"]["torch_cuda"])


class _StandInCudaGenerator:
    """A throwaway CUDA generator on a CPU runner: it takes a capture of ``size`` bytes and
    refuses one of another size, as a CUDA generator does, and keeps what it took."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.taken: list[torch.Tensor] = []

    def set_state(self, state: torch.Tensor) -> None:
        if state.numel() != self.size:
            raise RuntimeError("RNG state is wrong size")
        self.taken.append(state)


class _StandInCuda:
    """CUDA made available to this CPU process through the monkeypatch context ``m``.

    ``torch.Generator`` on a CUDA device makes a ``_StandInCudaGenerator`` of ``size`` bytes,
    kept in ``made``, or raises ``device_error``; on the CPU it makes a real generator.
    ``torch.cuda.set_rng_state`` keeps each capture a restore sets in ``restored``.
    """

    def __init__(self, m, size: int = 16, device_error: Exception | None = None) -> None:
        self.made: list[_StandInCudaGenerator] = []
        self.restored: list[torch.Tensor] = []
        cpu_generator = torch.Generator

        def generator(device=None):
            if device is None or torch.device(device).type != "cuda":
                return cpu_generator() if device is None else cpu_generator(device=device)
            if device_error is not None:
                raise device_error
            self.made.append(_StandInCudaGenerator(size))
            return self.made[-1]

        def set_rng_state(state, device="cuda"):
            self.restored.append(state)

        m.setattr(torch.cuda, "is_available", lambda: True)
        m.setattr(torch.cuda, "current_device", lambda: 0)
        m.setattr(torch.cuda, "set_rng_state", set_rng_state)
        m.setattr(torch, "Generator", generator)


def _cuda_capture_envelope(sizes: list[int]) -> dict:
    """A WORLD-rank envelope whose rank ``r`` holds a CUDA capture of ``sizes[r]`` bytes, each
    byte ``r``, so a capture names its rank."""
    payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
    for r, p in payloads.items():
        p["rng"]["torch_cuda"] = torch.full((sizes[r],), r, dtype=torch.uint8)
    return {"version": 1, "world_size": WORLD, "data_parallel": None, "ranks": payloads}


def _refused_by(saved_rank: int, rank: int) -> str:
    """The verdict of rank ``rank``'s CUDA generator on the capture of ``saved_rank``."""
    return (
        f"per-rank state envelope entry for rank {saved_rank} has an RNG capture that cannot be "
        f"restored: its 'torch_cuda' stream, which a CUDA generator on rank {rank} of this run "
        "refuses (RuntimeError: RNG state is wrong size)"
    )


class TestTheCudaCheckWithAStandInGenerator:
    """``cuda_rng_problem`` where CUDA is available, run on a CPU runner: CUDA is made available
    and a CUDA generator is a stand-in that takes captures of one size, as the CUDA RNG state of
    one torch build has, and refuses any other."""

    def test_captures_the_generator_takes_pass_each_set_once_in_rank_order(self, monkeypatch):
        env = _cuda_capture_envelope([16] * WORLD)
        with monkeypatch.context() as m:
            cuda = _StandInCuda(m, size=16)
            assert cuda_rng_problem(env, rank=2) is None
        assert len(cuda.made) == 1
        assert [int(capture[0]) for capture in cuda.made[0].taken] == list(range(WORLD))
        assert cuda.restored == [], "the check set a capture on the live CUDA stream"

    def test_the_first_capture_the_generator_refuses_is_named_with_this_runs_rank(
        self, monkeypatch
    ):
        """Ranks 2 and 3 saved 8 bytes where the generator takes 16: the verdict names rank 2's
        capture and the generator of rank 1 of this run, which took ranks 0 and 1 first. A
        process without CUDA never restores a CUDA stream, so it finds nothing."""
        env = _cuda_capture_envelope([16, 16, 8, 8])
        with monkeypatch.context() as m:
            cuda = _StandInCuda(m, size=16)
            assert cuda_rng_problem(env, rank=1) == _refused_by(saved_rank=2, rank=1)
            m.setattr(torch.cuda, "is_available", lambda: False)
            assert cuda_rng_problem(env, rank=1) is None
        assert [int(capture[0]) for capture in cuda.made[0].taken] == [0, 1]

    def test_a_generator_that_cannot_be_made_is_a_verdict_not_an_error(self, monkeypatch):
        """The check never raises, so a rank whose device fails still shares a verdict."""
        env = _cuda_capture_envelope([16] * WORLD)
        with monkeypatch.context() as m:
            _StandInCuda(m, device_error=RuntimeError("CUDA error: out of memory"))
            problem = cuda_rng_problem(env, rank=3)
        assert problem == (
            "per-rank state envelope 'torch_cuda' captures could not be checked on a CUDA "
            "generator on rank 3 of this run (RuntimeError: CUDA error: out of memory)"
        )

    @pytest.mark.parametrize(
        "envelope",
        [
            None,
            [],
            {"ranks": None},
            {"ranks": {0: None}},
            {"ranks": {0: {"rng": "state"}}},
            {"ranks": {0: {"rng": {}}}},
            {"ranks": {0: {"rng": {"torch_cuda": torch.zeros(16)}}}},
            {"ranks": {0: {"rng": {"torch_cuda": torch.zeros(0, dtype=torch.uint8)}}}},
            {"ranks": {"0": {"rng": {"torch_cuda": torch.zeros(16, dtype=torch.uint8)}}}},
        ],
        ids=[
            "none",
            "a_list",
            "ranks_none",
            "entry_none",
            "rng_not_a_dict",
            "no_cuda_capture",
            "not_bytes",
            "empty",
            "str_rank_key",
        ],
    )
    def test_an_envelope_with_no_capture_to_set_makes_no_generator(self, monkeypatch, envelope):
        """It reads an envelope of any shape without raising, and leaves what it skips to the
        envelope's checks of form and size, which every rank makes alike."""
        with monkeypatch.context() as m:
            cuda = _StandInCuda(m, size=16)
            assert cuda_rng_problem(envelope, rank=0) is None
        assert cuda.made == []

    def test_each_rank_gathers_its_own_generators_verdict_and_every_rank_refuses_it(
        self, tmp_path, monkeypatch
    ):
        """Every rank saved 16 bytes, and rank 1's generator takes 8, as on another GPU model.
        In the gather of the layouts each rank hands over what its own generator found, rank 1
        its refusal and the others None, and every rank refuses with rank 1's verdict, before
        any rank keeps a data position or restores a stream."""
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        _corrupt_saved_entry(tmp_path, step=7, defect="cuda")
        ckpt_dir = Path(tmp_path) / "step_7"
        refusal = _refused_by(saved_rank=0, rank=1)
        verdicts = {r: refusal if r == 1 else None for r in range(WORLD)}
        messages = []
        for r in range(WORLD):
            gathers: list = []
            with monkeypatch.context() as m:
                _install_fake_load_world(m, r, None, ckpt_dir, gathers, cuda_problems=verdicts)
                mgr = _mock_mgr(tmp_path, m)
                cuda = _StandInCuda(m, size=8 if r == 1 else 16)
                _seed_all(555)
                untouched = _draw()
                _seed_all(555)
                with pytest.raises(ValueError, match=re.escape(refusal)) as exc:
                    mgr.load(path=str(ckpt_dir), exact_resume=True)
            assert gathers == [((r, None, verdicts[r]), "GLOO_PG")]
            assert mgr._pending_dataloader_state is None, f"rank {r} kept a data position"
            assert _draw() == untouched, f"rank {r} restored its CPU streams"
            assert cuda.restored == [], f"rank {r} restored its CUDA stream"
            messages.append(str(exc.value))
        assert len(set(messages)) == 1, f"ranks disagree: {messages}"

    def test_captures_every_ranks_generator_takes_restore_each_ranks_own(
        self, tmp_path, monkeypatch
    ):
        """Each rank's generator takes the 16-byte captures, its verdict in the gather is None,
        and it resumes its own CPU and CUDA streams."""
        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        for r, p in payloads.items():
            p["rng"]["torch_cuda"] = torch.full((16,), r, dtype=torch.uint8)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        ckpt_dir = Path(tmp_path) / "step_7"
        for r in range(WORLD):
            gathers: list = []
            with monkeypatch.context() as m:
                _install_fake_load_world(m, r, None, ckpt_dir, gathers)
                mgr = _mock_mgr(tmp_path, m)
                cuda = _StandInCuda(m, size=16)
                _seed_all(555)
                mgr.load(path=str(ckpt_dir), exact_resume=True)
                assert _draw() == expected[r], f"rank {r} did not resume its own CPU streams"
            assert gathers == [((r, None, None), "GLOO_PG")]
            assert len(cuda.restored) == 1
            assert torch.equal(cuda.restored[0], payloads[r]["rng"]["torch_cuda"])


class TestGatherMustCoverTheWorld:
    """A save whose gather does not cover the world says so, in those words.

    A manager driven as a rank its world does not cover, the shape a unit test
    takes when it sets ``_rank`` and fakes nothing else, would otherwise build
    an envelope the load side could never restore completely. The error names
    the world size expected, the ranks the gather returned, and the two ways
    out, so the next caller fixes the fake instead of reading the envelope code.
    """

    def test_save_as_a_rank_the_world_does_not_cover_is_named(self, tmp_path, monkeypatch):
        mgr = _mock_mgr(tmp_path, monkeypatch)
        mgr._rank = 1

        with pytest.raises(ValueError) as exc:
            mgr.save(step=1)

        message = str(exc.value)
        assert "world_size=1" in message, message
        assert "got ranks [1]" in message, message
        assert "gather" in message, message
        assert not (tmp_path / "step_1" / "train_state.pt").exists()

    def test_a_complete_world_saves_as_a_non_zero_rank(self, tmp_path, monkeypatch):
        """The other way out: a world size and a gather that cover every rank."""
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        events: list = []
        with monkeypatch.context() as m:
            _install_fake_world(m, payloads, events)
            mgr = _mock_mgr(tmp_path, m)
            mgr._rank = 1
            mgr.save(step=1)

        assert ("gather", "GLOO_PG") in events
        assert not (tmp_path / "step_1" / "train_state.pt").exists(), "only rank 0 writes the file"


class _BrokenLoader:
    """A stateful loader whose ``state_dict()`` raises, as a corrupt cursor would."""

    def state_dict(self) -> dict:
        raise OSError("cursor unavailable")


class _Unserializable:
    """A loader-state value that pickle refuses."""

    def __reduce__(self):
        raise TypeError("cannot serialize this cursor")


def _install_capture_world(m, me: int, failing: set[int], events: list) -> list:
    """Simulate global rank ``me`` of a WORLD-rank save in which the ``failing`` ranks
    could not capture their own loader/RNG payload.

    The gather hands back what this rank contributed in its own slot, a serialized
    payload for every other rank, and no payload for each rank in ``failing``, the way
    a rank whose capture failed enters the real collective. The closing agreement, the
    all-reduce right after the gather, marks the ``failing`` ranks as failed; the one
    before the write reports no failure. Returns the list of objects this rank contributed.
    """
    contributed: list = []
    m.setattr(mgr_mod.dist, "is_initialized", lambda: True)
    m.setattr(mgr_mod.dist, "get_rank", lambda group=None: me)
    m.setattr(mgr_mod.dist, "get_world_size", lambda group=None: WORLD)
    m.setattr(mgr_mod.dist, "new_group", lambda backend=None: "GLOO_PG")

    def fake_all_reduce(flags, group=None):
        closing = bool(events) and events[-1][0] == "gather"
        events.append(("agree", group))
        for r in failing if closing else ():
            flags[r] = 1

    def fake_all_gather(obj_list, obj, group=None):
        events.append(("gather", group))
        contributed.append(obj)
        peers, _ = _mk_payloads(seed_base=10, cursor_base=100)
        for r in range(WORLD):
            if r == me:
                obj_list[r] = obj
            else:
                obj_list[r] = (r, None, None if r in failing else pickle.dumps(peers[r]))

    m.setattr(mgr_mod.dist, "all_reduce", fake_all_reduce)
    m.setattr(mgr_mod.dist, "all_gather_object", fake_all_gather)
    return contributed


class TestAFailedCaptureFailsEveryRank:
    """A rank that cannot capture its payload fails the save on every rank, and no rank waits.

    The capture runs on every rank before the gather, so a rank whose loader raises in
    ``state_dict()``, or whose payload cannot be serialized, still enters the gather, with no
    payload, and then the closing agreement. Every rank that gets its peers' payloads sees the
    gap, so rank 0 writes no ``train_state.pt`` and moves no ``latest``, and every rank raises.
    """

    @pytest.mark.parametrize("me", [0, 2])
    def test_a_rank_whose_loader_raises_still_joins_the_gather(self, tmp_path, monkeypatch, me):
        events: list = []
        with monkeypatch.context() as m:
            contributed = _install_capture_world(m, me, failing=set(), events=events)
            mgr = _mock_mgr(tmp_path, m)
            with pytest.raises(OSError, match="cursor unavailable"):
                mgr.save(step=1, dataloader=_BrokenLoader())

        assert events == [("agree", "GLOO_PG"), ("gather", "GLOO_PG"), ("agree", "GLOO_PG")]
        assert contributed == [(me, None, None)]
        assert not (tmp_path / "step_1" / "train_state.pt").exists()
        assert not (tmp_path / "latest").exists()

    def test_a_payload_that_cannot_be_serialized_fails_like_a_capture(self, tmp_path, monkeypatch):
        class Loader:
            def state_dict(self):
                return {"cursor": _Unserializable()}

        events: list = []
        with monkeypatch.context() as m:
            contributed = _install_capture_world(m, 0, failing=set(), events=events)
            mgr = _mock_mgr(tmp_path, m)
            with pytest.raises(TypeError, match="cannot serialize this cursor"):
                mgr.save(step=1, dataloader=Loader())

        assert events == [("agree", "GLOO_PG"), ("gather", "GLOO_PG"), ("agree", "GLOO_PG")]
        assert contributed == [(0, None, None)]
        assert not (tmp_path / "step_1" / "train_state.pt").exists()

    @pytest.mark.parametrize(
        "mode", [AsyncCheckpointMode.disabled, AsyncCheckpointMode.async_pinned]
    )
    def test_a_peer_that_failed_stops_the_write_and_the_commit(self, tmp_path, monkeypatch, mode):
        """Rank 0 sees rank 3's missing payload, writes nothing, commits nothing, and raises."""
        events: list = []
        failing: set[int] = set()
        with monkeypatch.context() as m:
            _install_capture_world(m, 0, failing=failing, events=events)
            mgr = _mock_mgr(tmp_path, m, async_mode=mode)
            mgr.save(step=1)
            failing.add(3)
            with pytest.raises(RuntimeError, match=r"ranks \[3\]"):
                mgr.save(step=2)
            failing.clear()
            mgr.wait()

        assert (tmp_path / "step_1" / "train_state.pt").exists()
        assert not (tmp_path / "step_2" / "train_state.pt").exists()
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
        assert mgr._pending_finalize is None

    def test_an_envelope_that_cannot_be_built_reaches_the_agreement(self, tmp_path, monkeypatch):
        """Every rank builds the envelope from the same gathered payloads, so a gather that
        does not cover the world fails every rank alike, through the closing agreement."""
        mgr = _mock_mgr(tmp_path, monkeypatch)
        mgr._rank = 1
        agreed: list = []
        agree = mgr.agree
        monkeypatch.setattr(mgr, "agree", lambda error: (agreed.append(error), agree(error)))

        with pytest.raises(ValueError, match=r"got ranks \[1\]"):
            mgr.save(step=1)

        assert len(agreed) == 1 and isinstance(agreed[0], ValueError)
        assert not (tmp_path / "step_1" / "train_state.pt").exists()
        assert not (tmp_path / "latest").exists()

    @staticmethod
    def _gather_fails(m) -> RuntimeError:
        """Make the gather raise the returned error, as on a rank that waited in it past the
        group's timeout."""
        failure = RuntimeError("Timed out waiting 5000ms for recv operation to complete")

        def fake_all_gather(obj_list, obj, group=None):
            raise failure

        m.setattr(mgr_mod.dist, "all_gather_object", fake_all_gather)
        return failure

    @pytest.mark.parametrize(
        ("failed", "own"),
        [("its_capture", "cursor unavailable"), ("its_write", "No space left on device")],
    )
    def test_a_rank_whose_part_failed_keeps_its_error_when_the_gather_fails(
        self, tmp_path, monkeypatch, failed, own
    ):
        """The gather itself raises. A rank whose loader raised, or whose write of the shards
        did before the gather, still raises that error, with the gather's failure in a note,
        and no ``train_state.pt`` is written."""
        with monkeypatch.context() as m:
            _install_capture_world(m, 0, failing=set(), events=[])
            failure = self._gather_fails(m)
            mgr = _mock_mgr(tmp_path, m)
            if failed == "its_write":
                mgr._async_ckpt.save.side_effect = OSError(28, own)
            loader = _BrokenLoader() if failed == "its_capture" else None
            with pytest.raises(OSError, match=own) as raised:
                mgr.save(step=1, dataloader=loader)

        assert raised.value.__notes__ == [
            f"Checkpoint save could not be agreed across ranks: RuntimeError: {failure}"
        ]
        assert not (tmp_path / "step_1" / "train_state.pt").exists()

    def test_a_rank_whose_part_succeeded_names_the_save_when_the_gather_fails(
        self, tmp_path, monkeypatch
    ):
        """The gather itself raises on a rank whose part of the save succeeded: it raises that
        failure, with a note naming the save."""
        with monkeypatch.context() as m:
            _install_capture_world(m, 0, failing=set(), events=[])
            failure = self._gather_fails(m)
            mgr = _mock_mgr(tmp_path, m)
            with pytest.raises(RuntimeError) as raised:
                mgr.save(step=1)

        assert raised.value is failure
        assert failure.__notes__ == [
            "Checkpoint save succeeded on this rank but could not be agreed across ranks"
        ]


class TestFourRankSaveLoad:
    def test_each_rank_restores_its_own_loader_and_rng(self, tmp_path, monkeypatch):
        """Each rank gets back its own cursor and RNG streams.

        Every rank is re-seeded to the same scrambled state before its load, so
        only a genuinely per-rank restore can reproduce the distinct streams.
        """
        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)

        for r in range(WORLD):
            _seed_all(555)
            mgr, (step, tokens, _) = _load_as_rank(tmp_path, monkeypatch, rank=r, step=7)
            assert (step, tokens) == (7, 448)
            assert mgr._pending_dataloader_state == {"cursor": 100 + r, "prefetch_depth": 1 + r}
            assert _draw() == expected[r], f"rank {r} did not restore its own RNG streams"
            assert not mgr.rng_state_dropped

    def test_rng_only_entries_restore_rng_and_no_loader_state(self, tmp_path, monkeypatch):
        """Without a stateful loader every entry is rng-only: each rank restores its
        own RNG streams and no loader state is pending."""
        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        for p in payloads.values():
            del p["dataloader"]
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)

        for r in range(WORLD):
            _seed_all(555)
            mgr, (step, _, _) = _load_as_rank(tmp_path, monkeypatch, rank=r, step=7)
            assert step == 7
            assert mgr._pending_dataloader_state is None
            assert _draw() == expected[r], f"rank {r} did not restore its own RNG streams"

    def test_saved_entries_are_distinct_across_ranks(self, tmp_path, monkeypatch):
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        raw = torch.load(tmp_path / "step_7" / "train_state.pt", weights_only=False)
        env = raw[PER_RANK_KEY]
        assert env["version"] == 1 and env["world_size"] == WORLD
        cursors = {env["ranks"][r]["dataloader"]["cursor"] for r in range(WORLD)}
        assert len(cursors) == WORLD
        cpu_states = [bytes(env["ranks"][r]["rng"]["torch_cpu"].numpy()) for r in range(WORLD)]
        assert len(set(cpu_states)) == WORLD, "rank RNG captures are not distinct"

    def test_two_consecutive_resumes(self, tmp_path, monkeypatch):
        """The resumed run saves a fresh envelope that wholly replaces the first."""
        first, exp_first = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, first, step=7)
        for r in (2, 3):
            _seed_all(555)
            mgr, (step, _, _) = _load_as_rank(tmp_path, monkeypatch, rank=r, step=7)
            assert step == 7
            assert mgr._pending_dataloader_state == {"cursor": 100 + r, "prefetch_depth": 1 + r}
            assert _draw() == exp_first[r]

        second, exp_second = _mk_payloads(seed_base=2000, cursor_base=200)
        _save_four_rank_ckpt(tmp_path, monkeypatch, second, step=8)
        for r in range(WORLD):
            _seed_all(555)
            mgr, (step, _, _) = _load_as_rank(tmp_path, monkeypatch, rank=r, step=8)
            assert step == 8
            assert mgr._pending_dataloader_state == {"cursor": 200 + r, "prefetch_depth": 1 + r}
            assert _draw() == exp_second[r]

    def test_save_contributes_own_payload_to_gather(self, tmp_path, monkeypatch):
        """The object each rank hands the collective is (global_rank, dp_info, payload),
        with the payload serialized before the gather."""
        contributed: list = []

        class Loader:
            def state_dict(self):
                return {"cursor": 41}

        with monkeypatch.context() as m:
            events: list = []
            _install_fake_world(m, dict(_mk_payloads(1, 1)[0]), events)

            def capturing_gather(obj_list, obj, group=None):
                contributed.append((obj, group))
                for r in range(WORLD):
                    obj_list[r] = (r, (r, WORLD), pickle.dumps(_mk_payloads(1, 1)[0][r]))

            m.setattr(mgr_mod.dist, "all_gather_object", capturing_gather)
            mgr = _mock_mgr(tmp_path, m, dp_info=(0, WORLD))
            mgr.save(step=1, dataloader=Loader())

        (obj, group) = contributed[0]
        assert group == "GLOO_PG", "gather must run on the dedicated gloo group"
        rank, dp_coords, serialized = obj
        payload = pickle.loads(serialized)
        assert rank == 0
        assert dp_coords == (0, WORLD)
        assert payload["dataloader"] == {"cursor": 41}
        assert "torch_cpu" in payload["rng"]

    def test_collective_and_durability_ordering(self, tmp_path, monkeypatch):
        """agreement before the write -> gather -> train_state write -> latest commit ->
        closing agreement.

        The write counts once ``train_state.pt`` is renamed into place, synced: it is written
        to a temp file beside it first.
        """
        payloads, _ = _mk_payloads(seed_base=1, cursor_base=1)
        events: list = []
        with monkeypatch.context() as m:
            _install_fake_world(m, payloads, events)
            mgr = _mock_mgr(tmp_path, m)

            orig_replace = mgr_mod.os.replace

            def recording_replace(src, dst):
                orig_replace(src, dst)
                if Path(dst).name == "train_state.pt":
                    events.append(("write", Path(dst).name))

            m.setattr(mgr_mod.os, "replace", recording_replace)
            orig_commit = mgr._commit_latest
            m.setattr(
                mgr,
                "_commit_latest",
                lambda step, d: (events.append(("commit", step)), orig_commit(step, d)),
            )
            mgr.save(step=4)

        names = [e[0] for e in events]
        assert names == ["agree", "gather", "write", "commit", "agree"]
        assert events[0][1] == "GLOO_PG" and events[1][1] == "GLOO_PG"
        assert events[-1][1] == "GLOO_PG"
        assert events[2][1] == "train_state.pt"


class TestLegacyAndTopology:
    def _write_legacy_ckpt(self, tmp_path, step: int):
        """A checkpoint exactly as the pre-envelope manager wrote it."""
        d = Path(tmp_path) / f"step_{step}"
        d.mkdir(parents=True)
        _seed_all(777)
        state = {
            "step": step,
            "tokens_seen": 99,
            "rng": get_rng_state(),
            "dataloader": {"epoch": 2, "batches_yielded": 50},
        }
        expected = _draw()
        torch.save(state, d / "train_state.pt")
        return expected

    def test_legacy_checkpoint_restores_single_copy_on_every_rank(self, tmp_path, monkeypatch):
        expected = self._write_legacy_ckpt(tmp_path, step=3)
        for r in (0, 3):
            _seed_all(555)
            mgr, (step, tokens, _) = _load_as_rank(tmp_path, monkeypatch, rank=r, step=3)
            assert (step, tokens) == (3, 99)
            assert mgr._pending_dataloader_state == {"epoch": 2, "batches_yielded": 50}
            assert _draw() == expected

    def test_legacy_checkpoint_under_the_flag_keeps_the_position_and_drops_rng(
        self, tmp_path, monkeypatch, caplog
    ):
        """Without per-rank state a changed topology cannot be seen, so the flag assumes one.

        The warning says why, what was kept and what was dropped. The manager is built
        before the reference draw because module init itself consumes torch RNG. The
        ``kempnerforge`` logger stops propagation once configured, so the test lets
        records reach ``caplog``.
        """
        import logging

        self._write_legacy_ckpt(tmp_path, step=3)
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        for r in (0, 1):
            mgr = _mock_mgr(tmp_path, monkeypatch, ignore_rank_state_mismatch=True)
            mgr._rank = r
            mgr._world_size = 2
            _seed_all(555)
            fresh = _draw()
            _seed_all(555)
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
                step, tokens, _ = mgr.load(path=str(Path(tmp_path) / "step_3"), exact_resume=True)
            assert (step, tokens) == (3, 99)
            assert mgr._pending_dataloader_state == {"epoch": 2, "batches_yielded": 50}
            assert mgr._pending_dataloader_carried
            assert _draw() == fresh, f"rank {r} restored rank 0's RNG under the flag"
            assert mgr.rng_state_dropped
            assert "The checkpoint holds no per-rank state" in caplog.text
            assert "resumes it as if they did" in caplog.text
            assert "Kept: rank 0's data position" in caplog.text
            assert "Dropped: rank 0's saved RNG state" in caplog.text

    @staticmethod
    def _write_legacy_position(tmp_path) -> None:
        """A pre-envelope checkpoint whose position was saved on 4 ranks before the loader
        recorded its batch size, so it carries over to no other data-parallel size."""
        d = Path(tmp_path) / "step_3"
        d.mkdir(parents=True)
        legacy_loader = {
            "epoch": 0,
            "batches_yielded": 5,
            "sampler": {"epoch": 0, "seed": 1, "num_replicas": 4, "rank": 0},
        }
        torch.save(
            {"step": 3, "tokens_seen": 99, "rng": get_rng_state(), "dataloader": legacy_loader},
            d / "train_state.pt",
        )

    @staticmethod
    def _rank_one_of_two():
        """Rank 1's loader of a 2-rank run over 64 samples."""
        from kempnerforge.config.schema import DataConfig
        from kempnerforge.data.dataloader import StatefulDataLoader
        from kempnerforge.data.sampler import DistributedSampler

        dataset = list(range(64))
        sampler = DistributedSampler(dataset, num_replicas=2, rank=1, seed=1)
        config = DataConfig(num_workers=0, pin_memory=False)
        return StatefulDataLoader(dataset, batch_size=2, sampler=sampler, config=config)

    @pytest.mark.parametrize(
        "settings",
        [{}, {"ignore_rank_state_mismatch": True}],
        ids=["no_flag", "flag"],
    )
    def test_legacy_position_that_cannot_carry_over_is_refused(
        self, tmp_path, monkeypatch, settings
    ):
        """A pre-envelope position saved on 4 ranks, resumed on 2, stops the resume.

        Without the flag the loader's ``DataPositionError`` stops it, as for any resume of
        the run's own checkpoint. The flag resumes the checkpoint as if the topology
        changed, but it does not start the data again at its first sample on its own: the
        error names why the position does not carry over and
        ``checkpoint.allow_data_restart``, and the loader keeps its own position.
        """
        from kempnerforge.data.dataloader import DataPositionError

        self._write_legacy_position(tmp_path)
        resumed = self._rank_one_of_two()
        mgr, _ = _load_as_rank(tmp_path, monkeypatch, rank=1, step=3, world_size=2, **settings)
        with pytest.raises(DataPositionError, match="predates the saved batch size") as exc:
            mgr.apply_dataloader_state(resumed)
        assert ("checkpoint.allow_data_restart = true" in str(exc.value)) == bool(settings)
        assert resumed.state_dict()["global_position"] == 0

    def test_legacy_position_that_cannot_carry_over_restarts_with_allow_data_restart(
        self, tmp_path, monkeypatch, caplog
    ):
        """The same resume with ``checkpoint.allow_data_restart`` starts the data over.

        The loader starts at its first sample, with a warning that names the reason. The
        ``kempnerforge`` logger stops propagation once configured, so the test lets records
        reach ``caplog``.
        """
        import logging

        self._write_legacy_position(tmp_path)
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        mgr, _ = _load_as_rank(
            tmp_path,
            monkeypatch,
            rank=1,
            step=3,
            world_size=2,
            ignore_rank_state_mismatch=True,
            allow_data_restart=True,
        )
        resumed = self._rank_one_of_two()
        with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
            mgr.apply_dataloader_state(resumed)
        assert "does not carry over to the changed topology" in caplog.text
        assert "checkpoint.allow_data_restart=true" in caplog.text
        assert "predates the saved batch size" in caplog.text
        fresh = self._rank_one_of_two()
        assert next(iter(resumed)).tolist() == next(iter(fresh)).tolist()

    def test_new_checkpoint_keeps_legacy_single_copy_keys(self, tmp_path, monkeypatch):
        """Old readers keep working: the single-copy keys sit beside the envelope.

        A pre-envelope reader restores the flat keys and never looks at
        ``per_rank``, which ``legacy_view`` emulates.
        """
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        raw = torch.load(tmp_path / "step_7" / "train_state.pt", weights_only=False)
        assert "rng" in raw and raw[PER_RANK_KEY]["version"] == 1
        legacy_view = {k: v for k, v in raw.items() if k != PER_RANK_KEY}
        step, tokens, extra = restore_train_state(legacy_view)
        assert (step, tokens) == (7, 448)
        assert extra == {}

    def test_world_size_mismatch_refused_with_actionable_error(self, tmp_path, monkeypatch):
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        with pytest.raises(RankStateMismatchError, match="world_size=4.*world_size=2") as exc:
            _load_as_rank(tmp_path, monkeypatch, rank=1, step=7, world_size=2)
        assert "ignore_rank_state_mismatch" in str(exc.value)

    def test_world_size_mismatch_ignored_keeps_the_position_and_discards_rng(
        self, tmp_path, monkeypatch
    ):
        """The override keeps the saved rank 0's data position and leaves RNG untouched.

        The manager is built before the reference draw because module init
        itself consumes torch RNG.
        """
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)

        mgr = _mock_mgr(tmp_path, monkeypatch, ignore_rank_state_mismatch=True)
        mgr._rank = 1
        mgr._world_size = 2
        _seed_all(555)
        untouched = _draw()
        _seed_all(555)
        step, tokens, _ = mgr.load(path=str(Path(tmp_path) / "step_7"), exact_resume=True)
        assert (step, tokens) == (7, 448)
        assert mgr._pending_dataloader_state == {"cursor": 100, "prefetch_depth": 1}
        assert mgr._pending_dataloader_carried
        assert _draw() == untouched, "RNG must stay untouched on a changed topology"
        assert mgr.rng_state_dropped

    def test_a_later_load_that_restores_the_rng_state_says_it_dropped_none(
        self, tmp_path, monkeypatch
    ):
        """Each load starts the report again: after a load on a changed topology dropped the
        saved RNG state, a load on the saved topology restores this rank's streams and
        reports none dropped, so restore_checkpoint does not seed them again."""
        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        mgr = _mock_mgr(tmp_path, monkeypatch, ignore_rank_state_mismatch=True)
        assert not mgr.rng_state_dropped
        mgr._rank = 1
        mgr._world_size = 2
        mgr.load(path=str(Path(tmp_path) / "step_7"), exact_resume=True)
        assert mgr.rng_state_dropped
        mgr._world_size = WORLD
        _seed_all(555)
        mgr.load(path=str(Path(tmp_path) / "step_7"), exact_resume=True)
        assert not mgr.rng_state_dropped
        assert _draw() == expected[1]

    def test_the_kept_position_warning_does_not_ask_for_the_flag(
        self, tmp_path, monkeypatch, caplog
    ):
        """The warning names the mismatch, what was kept and dropped, not the way out.

        The ``kempnerforge`` logger stops propagation once configured, so the test lets
        records reach ``caplog``.
        """
        import logging

        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
            _load_as_rank(
                tmp_path, monkeypatch, rank=1, step=7, world_size=2, ignore_rank_state_mismatch=True
            )
        assert "world_size=4 but this run has world_size=2. Kept: the saved data position" in (
            caplog.text
        )
        assert "to resume anyway" not in caplog.text

    def test_world_size_mismatch_ignored_without_a_saved_position_keeps_none(
        self, tmp_path, monkeypatch, caplog
    ):
        """A checkpoint whose loaders kept no state has no data position to carry over.

        The resume goes on with the flag, as on the topology that saved it: no position is
        pending or carried, the RNG stays untouched, and the warning says what was dropped.
        The ``kempnerforge`` logger stops propagation once configured, so the test lets
        records reach ``caplog``.
        """
        import logging

        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        for p in payloads.values():
            del p["dataloader"]
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        mgr = _mock_mgr(tmp_path, monkeypatch, ignore_rank_state_mismatch=True)
        mgr._rank = 1
        mgr._world_size = 2
        _seed_all(555)
        untouched = _draw()
        _seed_all(555)
        with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
            step, _, _ = mgr.load(path=str(Path(tmp_path) / "step_7"), exact_resume=True)
        assert step == 7
        assert mgr._pending_dataloader_state is None
        assert not mgr._pending_dataloader_carried
        assert _draw() == untouched, "RNG must stay untouched on a changed topology"
        assert mgr.rng_state_dropped
        assert "world_size=2. The checkpoint holds no data position. Dropped:" in caplog.text

    @pytest.mark.parametrize(("defect", "reason"), _UNSOUND, ids=[d for d, _ in _UNSOUND])
    @pytest.mark.parametrize("lenient", [True, False], ids=["flag", "no_flag"])
    def test_an_unsound_envelope_on_another_world_size_is_refused_as_unsound(
        self, tmp_path, monkeypatch, defect, reason, lenient
    ):
        """Saved on 4 ranks, resumed on 2: the defect is named, not the changed world size.

        The envelope is checked on the topology that saved it before it is compared with
        this run's, so every rank refuses it as unsound, with the flag or without, instead
        of asking for the flag, which would not help. No rank keeps a data position or
        restores RNG state.
        """
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7)
        _corrupt_saved_entry(tmp_path, step=7, defect=defect)
        messages = []
        for r in range(2):
            mgr = _mock_mgr(tmp_path, monkeypatch, ignore_rank_state_mismatch=lenient)
            mgr._rank = r
            mgr._world_size = 2
            _seed_all(555)
            untouched = _draw()
            _seed_all(555)
            with pytest.raises(ValueError, match=reason) as exc:
                mgr.load(path=str(Path(tmp_path) / "step_7"), exact_resume=True)
            assert not isinstance(exc.value, RankStateMismatchError)
            assert mgr._pending_dataloader_state is None, f"rank {r} kept a data position"
            assert _draw() == untouched, f"rank {r} restored RNG from an unsound envelope"
            messages.append(str(exc.value))
        assert len(set(messages)) == 1, f"ranks disagree: {messages}"
        assert "set checkpoint.ignore_rank_state_mismatch=true" not in messages[0]

    def test_single_process_round_trip(self, tmp_path, monkeypatch):
        """The default non-distributed path uses the envelope end to end."""

        class Loader:
            def state_dict(self):
                return {"cursor": 9}

        mgr = _mock_mgr(tmp_path, monkeypatch)
        _seed_all(31)
        mgr.save(step=2, tokens_seen=128, dataloader=Loader())
        expected = _draw()

        _seed_all(555)
        mgr2, (step, tokens, _) = _load_as_rank(tmp_path, monkeypatch, rank=0, step=2, world_size=1)
        assert (step, tokens) == (2, 128)
        assert mgr2._pending_dataloader_state == {"cursor": 9}
        assert _draw() == expected

    def test_world_one_checkpoint_refused_on_four_ranks(self, tmp_path, monkeypatch):
        class Loader:
            def state_dict(self):
                return {"cursor": 9}

        mgr = _mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=2, dataloader=Loader())
        with pytest.raises(RankStateMismatchError, match="world_size=1"):
            _load_as_rank(tmp_path, monkeypatch, rank=3, step=2, world_size=WORLD)


DP4 = {0: (0, 4), 1: (1, 4), 2: (2, 4), 3: (3, 4)}
DP2_TP2 = {0: (0, 2), 1: (0, 2), 2: (1, 2), 3: (1, 2)}
PP2_DP2 = {0: (0, 2), 1: (1, 2), 2: (0, 2), 3: (1, 2)}


class TestDataParallelLayout:
    def test_envelope_records_every_ranks_coordinates(self, tmp_path, monkeypatch):
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=DP2_TP2)
        raw = torch.load(tmp_path / "step_7" / "train_state.pt", weights_only=False)
        assert raw[PER_RANK_KEY]["data_parallel"] == {0: (0, 2), 1: (0, 2), 2: (1, 2), 3: (1, 2)}

    def test_same_layout_restores_each_rank(self, tmp_path, monkeypatch):
        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=DP2_TP2)
        for r in range(WORLD):
            mgr, (step, tokens, _), gathers = _load_in_layout(
                tmp_path, monkeypatch, rank=r, step=7, layout=DP2_TP2
            )
            assert (step, tokens) == (7, 448)
            assert mgr._pending_dataloader_state == {"cursor": 100 + r, "prefetch_depth": 1 + r}
            assert _draw() == expected[r]
            assert gathers == [((r, DP2_TP2[r], None), "GLOO_PG")]

    @pytest.mark.parametrize(
        ("saved", "current"),
        [
            (DP4, DP2_TP2),
            (DP2_TP2, PP2_DP2),
        ],
        ids=["dp4_to_dp2tp2", "dp2tp2_to_pp2dp2"],
    )
    def test_layout_change_refused_on_every_rank(self, tmp_path, monkeypatch, saved, current):
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=saved)
        reasons = []
        for r in range(WORLD):
            with pytest.raises(RankStateMismatchError, match="data-parallel layout") as exc:
                _load_in_layout(tmp_path, monkeypatch, rank=r, step=7, layout=current)
            reasons.append(str(exc.value))
        assert len(set(reasons)) == 1, f"ranks disagree: {reasons}"
        assert "ignore_rank_state_mismatch" in reasons[0]

    def test_layout_change_override_keeps_rank_zeros_position_on_every_rank(
        self, tmp_path, monkeypatch
    ):
        """Every rank takes the saved rank 0's data position and no rank's RNG state."""
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=DP4)
        _seed_all(555)
        fresh = _draw()
        for r in range(WORLD):
            mgr, (step, tokens, _), _ = _load_in_layout(
                tmp_path,
                monkeypatch,
                rank=r,
                step=7,
                layout=DP2_TP2,
                ignore_rank_state_mismatch=True,
            )
            assert (step, tokens) == (7, 448)
            assert mgr._pending_dataloader_state == {"cursor": 100, "prefetch_depth": 1}
            assert _draw() == fresh, f"rank {r} restored RNG across a layout change"

    def test_only_a_position_checking_loader_takes_a_carried_position(
        self, tmp_path, monkeypatch, caplog
    ):
        """Another loader's saved state may be rank 0's own, so the flag alone refuses it.

        The refusal names why and ``checkpoint.allow_data_restart``, with which the state
        is dropped with a warning and the data starts at its first sample. A
        ``StatefulDataLoader`` checks the position and takes it. The ``kempnerforge``
        logger stops propagation once configured, so the test lets records reach
        ``caplog``.
        """
        import logging

        from kempnerforge.config.schema import DataConfig
        from kempnerforge.data.dataloader import DataPositionError, StatefulDataLoader
        from kempnerforge.data.sampler import DistributedSampler

        class CursorLoader:
            def __init__(self) -> None:
                self.restored: dict | None = None

            def load_state_dict(self, state: dict) -> None:
                self.restored = state

        dataset = list(range(64))
        saved = StatefulDataLoader(
            dataset,
            batch_size=2,
            sampler=DistributedSampler(dataset, num_replicas=4, rank=0, seed=1),
            config=DataConfig(num_workers=0, pin_memory=False),
        )
        iterator = iter(saved)
        for _ in range(3):
            next(iterator)
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        for p in payloads.values():
            p["dataloader"] = saved.state_dict()
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=DP4)
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)

        mgr, _, _ = _load_in_layout(
            tmp_path, monkeypatch, rank=1, step=7, layout=DP2_TP2, ignore_rank_state_mismatch=True
        )
        cursor = CursorLoader()
        with pytest.raises(DataPositionError, match="a CursorLoader does not check") as exc:
            mgr.apply_dataloader_state(cursor)
        assert "checkpoint.allow_data_restart = true" in str(exc.value)
        assert cursor.restored is None

        mgr, _, _ = _load_in_layout(
            tmp_path,
            monkeypatch,
            rank=1,
            step=7,
            layout=DP2_TP2,
            ignore_rank_state_mismatch=True,
            allow_data_restart=True,
        )
        cursor = CursorLoader()
        with caplog.at_level(logging.WARNING, logger="kempnerforge.checkpoint.manager"):
            mgr.apply_dataloader_state(cursor)
        assert cursor.restored is None
        assert "Dropping the saved data position" in caplog.text
        assert "checkpoint.allow_data_restart=true" in caplog.text

        mgr, _, _ = _load_in_layout(
            tmp_path, monkeypatch, rank=1, step=7, layout=DP2_TP2, ignore_rank_state_mismatch=True
        )
        resumed = StatefulDataLoader(
            dataset,
            batch_size=2,
            sampler=DistributedSampler(dataset, num_replicas=2, rank=0, seed=1),
            config=DataConfig(num_workers=0, pin_memory=False),
        )
        mgr.apply_dataloader_state(resumed)
        assert resumed.state_dict()["global_position"] == 4 * 2 * 3

    def test_override_on_the_saved_layout_still_raises_a_position_that_does_not_fit(
        self, tmp_path, monkeypatch
    ):
        """On the layout that saved it each rank resumes its own position, flag or not.

        On a sound envelope the flag lets only a changed topology through, so a position
        the loader cannot place, here a stream's in a map-style run, still raises. Each
        rank saved its own count, so the pending state shows whose position it holds.
        """
        from kempnerforge.config.schema import DataConfig
        from kempnerforge.data.dataloader import DataPositionError, StatefulDataLoader
        from kempnerforge.data.sampler import DistributedSampler

        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        for r, p in payloads.items():
            p["dataloader"] = {"stream": {}, "epoch": 0, "batches_yielded": 3 + r}
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=DP4)
        dataset = list(range(64))
        for r in range(WORLD):
            mgr, (step, _, _), _ = _load_in_layout(
                tmp_path, monkeypatch, rank=r, step=7, layout=DP4, ignore_rank_state_mismatch=True
            )
            assert step == 7
            assert not mgr._pending_dataloader_carried
            assert mgr._pending_dataloader_state == {
                "stream": {},
                "epoch": 0,
                "batches_yielded": 3 + r,
            }, f"rank {r} did not get its own position"
            loader = StatefulDataLoader(
                dataset,
                batch_size=2,
                sampler=DistributedSampler(dataset, num_replicas=4, rank=r, seed=1),
                config=DataConfig(num_workers=0, pin_memory=False),
            )
            with pytest.raises(DataPositionError, match="streaming data position"):
                mgr.apply_dataloader_state(loader)

    def test_override_keeps_step_scheduler_and_extras(self, tmp_path, monkeypatch):
        """Resuming past the per-rank state drops only the RNG keys and the own loader state.

        Step, tokens, scheduler state and the extras must still restore, with
        the saved rank 0's data position, which is what makes the override a
        usable way to move a run to a new topology rather than a restart.
        """
        payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(
            tmp_path,
            monkeypatch,
            payloads,
            step=7,
            layout=DP4,
            scheduler=_FakeScheduler(0.5),
            extra={"phase_idx": 2},
        )
        for r in range(WORLD):
            scheduler = _FakeScheduler(0.0)
            mgr, (step, tokens, extra), _ = _load_in_layout(
                tmp_path,
                monkeypatch,
                rank=r,
                step=7,
                layout=DP2_TP2,
                scheduler=scheduler,
                ignore_rank_state_mismatch=True,
            )
            assert (step, tokens) == (7, 448)
            assert mgr._pending_dataloader_state == {"cursor": 100, "prefetch_depth": 1}
            assert scheduler.restored == {"last_lr": 0.5}, f"rank {r} lost the scheduler"
            assert extra == {"phase_idx": 2}, f"rank {r} lost the extras"

    def test_unrecorded_saved_layout_checks_world_size_only(self, tmp_path, monkeypatch):
        """A manager built without coordinates records none; the load cannot
        compare layouts and validates only the world size."""
        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=None)
        for r in range(WORLD):
            mgr, (step, _, _), _ = _load_in_layout(
                tmp_path, monkeypatch, rank=r, step=7, layout=DP2_TP2
            )
            assert step == 7
            assert mgr._pending_dataloader_state == {"cursor": 100 + r, "prefetch_depth": 1 + r}
            assert _draw() == expected[r]

    def test_unknown_current_layout_checks_world_size_only(self, tmp_path, monkeypatch):
        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=DP4)
        for r in range(WORLD):
            mgr, (step, _, _), gathers = _load_in_layout(
                tmp_path, monkeypatch, rank=r, step=7, layout=None
            )
            assert step == 7
            assert mgr._pending_dataloader_state == {"cursor": 100 + r, "prefetch_depth": 1 + r}
            assert _draw() == expected[r]
            assert gathers == [((r, None, None), "GLOO_PG")]

    @pytest.mark.parametrize(
        "saved_layout",
        [
            "absent",
            [(0, 4), (1, 4), (2, 4), (3, 4)],
            {0: (0, 4), 1: (1, 4), 2: (2, 4)},
            {0: (0, 4), 1: (1, 4), 2: (2, 4), 3: (4, 4)},
            {0: (0, 4), 1: (1, 4), 2: (2, 4), 3: (3, 0)},
            {0: (0, 4), 1: (1, 4), 2: (2, 4), 3: ("3", 4)},
            {0: (0, 4), 1: (1, 4), 2: (2, 4), 3: (3, 4, 1)},
            {0: (0, 4), 1: (1, 4), 2: (2, 4), 3: (3, 4), 4: (0, 4), "x": (0, 4)},
        ],
        ids=["absent", "list", "incomplete", "rank_range", "size", "str", "triple", "extra"],
    )
    @pytest.mark.parametrize("current", [DP4, None], ids=["current_dp4", "current_unknown"])
    def test_malformed_saved_layout_refused_on_every_rank(self, saved_layout, current):
        payloads, _ = _mk_payloads(seed_base=10, cursor_base=100)
        env = {"version": 1, "world_size": WORLD, "ranks": payloads}
        if saved_layout != "absent":
            env["data_parallel"] = saved_layout
        reasons = []
        for r in range(WORLD):
            with pytest.raises(ValueError, match="data-parallel layout") as exc:
                select_rank_state(env, rank=r, world_size=WORLD, data_parallel=current)
            reasons.append(str(exc.value))
        assert len(set(reasons)) == 1

    @pytest.mark.parametrize(
        "dp_info",
        [(4, 4), (-1, 2), (0, 0), ("0", 2), (0,), (0, 2, 1), (True, 2), 3],
        ids=["rank_eq_size", "negative", "size0", "str", "short", "long", "bool", "scalar"],
    )
    def test_constructor_rejects_invalid_coordinates(self, tmp_path, dp_info):
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        with pytest.raises(ValueError, match="dp_info"):
            CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt, dp_info=dp_info)

    def test_constructor_accepts_a_list_pair(self, tmp_path):
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt, dp_info=[1, 2])
        assert mgr._dp_info == (1, 2)


class TestLoadsThatAreNotAResume:
    """Only an exact resume restores per-rank state. Any other load restores
    the single-copy keys (rank 0's) on every rank, with no topology check and
    no extra collective, exactly as before the envelope existed."""

    @pytest.mark.parametrize(
        "world", [2, WORLD], ids=["world_size_change", "same_size_layout_change"]
    )
    def test_eval_style_load(self, tmp_path, monkeypatch, world):
        """A load that skips the optimizer, by a manager built without dp_info and
        called without a resume context, as scripts/eval.py does. It cannot see the
        new run's layout, so a same-size layout change is just the same size."""
        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=DP4)
        ckpt_dir = tmp_path / "step_7"
        gathers: list = []
        for r in range(world):
            with monkeypatch.context() as m:
                _install_fake_load_world(m, r, None, ckpt_dir, gathers, world=world)
                mgr = _mock_mgr(tmp_path, m)
                _seed_all(555)
                step, tokens, _ = mgr.load(path=str(ckpt_dir), exclude_keys=["optimizer"])
            assert (step, tokens) == (7, 448)
            assert mgr._pending_dataloader_state == {"cursor": 100, "prefetch_depth": 1}
            assert _draw() == expected[0], f"rank {r} did not restore rank 0's copy"
        assert gathers == []

    @pytest.mark.parametrize(
        ("world", "layout"),
        [(2, {0: (0, 2), 1: (1, 2)}), (WORLD, DP2_TP2)],
        ids=["world_size_change", "same_size_layout_change"],
    )
    def test_load_path_warm_start(self, tmp_path, monkeypatch, world, layout):
        """A warm start with a fresh optimizer through the training entry, by a
        manager that records its layout as build_checkpoint_manager does."""
        from kempnerforge.config.job import JobConfig
        from kempnerforge.training.entry import restore_checkpoint

        payloads, expected = _mk_payloads(seed_base=1000, cursor_base=100)
        _save_four_rank_ckpt(tmp_path, monkeypatch, payloads, step=7, layout=DP4)
        ckpt_dir = tmp_path / "step_7"
        gathers: list = []
        for r in range(world):
            config = JobConfig(
                checkpoint=CheckpointConfig(
                    dir=str(tmp_path / "new_run"),
                    load_path=str(ckpt_dir),
                    exclude_from_loading=["optimizer"],
                )
            )
            with monkeypatch.context() as m:
                _install_fake_load_world(m, r, layout, ckpt_dir, gathers, world=world)
                _mock_dcp_reads(m)
                model = torch.nn.Linear(4, 4)
                opt = torch.optim.SGD(model.parameters(), lr=0.1)
                mgr = CheckpointManager(config.checkpoint, model, opt, dp_info=layout[r])
                _seed_all(555)
                assert restore_checkpoint(config, model, None, mgr) == (7, 448)
            assert mgr._pending_dataloader_state == {"cursor": 100, "prefetch_depth": 1}
            assert _draw() == expected[0], f"rank {r} did not restore rank 0's copy"
        assert gathers == []


WEIGHTS_ONLY = ["optimizer", "train_state"]
TOPOLOGIES = pytest.mark.parametrize(
    ("world", "layout"),
    [(WORLD, DP4), (2, {0: (0, 2), 1: (1, 2)}), (WORLD, DP2_TP2)],
    ids=["saved_topology", "world_size_change", "same_size_layout_change"],
)


def _install_recording_world(
    m, rank: int, world: int, calls: list, resolved: Path | None = None
) -> None:
    """Simulate global rank ``rank`` of a ``world``-rank job whose collectives only record.

    Every broadcast, gather and all-reduce appends ``(rank, collective, the object it
    carries)`` to ``calls`` and changes nothing, except that rank 0's broadcast of the
    checkpoint it resolved delivers ``resolved`` to the other ranks. The model check's
    gather records the index the rank reads and hands rank 0 this rank's model as every
    rank's.
    """
    model_check = _model_check_gather(world)

    def gather_object(obj, object_gather_list=None, dst=0, group=None):
        calls.append((rank, "gather_object", obj[0]))
        model_check(obj, object_gather_list, dst, group)

    def broadcast(obj_list, src=0, group=None):
        calls.append((rank, "broadcast", obj_list[0]))
        if (
            rank != 0
            and isinstance(obj_list[0], dict)
            and obj_list[0].keys() == {"dir", "layout", "error"}
        ):
            obj_list[0] = {"dir": str(resolved), "layout": None, "error": None}

    m.setattr(mgr_mod.dist, "is_initialized", lambda: True)
    m.setattr(mgr_mod.dist, "get_rank", lambda group=None: rank)
    m.setattr(mgr_mod.dist, "get_world_size", lambda group=None: world)
    m.setattr(mgr_mod.dist, "new_group", lambda backend=None: "GLOO_PG")
    m.setattr(mgr_mod.dist, "broadcast_object_list", broadcast)
    m.setattr(mgr_mod.dist, "gather_object", gather_object)
    m.setattr(
        mgr_mod.dist,
        "all_gather_object",
        lambda obj_list, obj, group=None: calls.append((rank, "gather", obj)),
    )
    m.setattr(
        mgr_mod.dist,
        "all_reduce",
        lambda tensor, group=None: calls.append((rank, "all_reduce", None)),
    )


def _model_check_calls(rank: int, ckpt_dir: Path) -> list[tuple]:
    """The model check's collectives on ``rank``: the index it reads, gathered on rank 0,
    and rank 0's verdict, which refuses nothing."""
    return [(rank, "gather_object", str(ckpt_dir)), (rank, "broadcast", None)]


def _read_agreement(rank: int) -> tuple:
    """The all-reduce on ``rank`` that agrees on the outcome of DCP's read."""
    return (rank, "all_reduce", None)


def _per_rank_checkpoint(tmp_path, monkeypatch) -> Path:
    """A 4-rank ``step_7`` whose ``train_state.pt`` holds the per-rank envelope."""
    payloads, _ = _mk_payloads(seed_base=1000, cursor_base=100)
    _save_four_rank_ckpt(
        tmp_path, monkeypatch, payloads, step=7, layout=DP4, scheduler=_FakeScheduler(0.5)
    )
    ckpt_dir = tmp_path / "step_7"
    assert PER_RANK_KEY in torch.load(ckpt_dir / "train_state.pt", weights_only=False)
    return ckpt_dir


def _fresh_draw(rank: int) -> tuple[float, float, float]:
    """Seed rank ``rank``'s generators as its run would at startup; return their next draw."""
    _seed_all(555 + rank)
    draw = _draw()
    _seed_all(555 + rank)
    return draw


class TestWeightsOnlyWarmStart:
    """A warm start that skips ``train_state.pt`` skips the per-rank envelope inside it.

    No rank restores loader or RNG state, its own entry or rank 0's copy, and no rank
    enters a collective of the train-state path (the existence and train-state broadcasts,
    the data-parallel layout gather), so the ranks cannot disagree on one; the only
    collectives are rank 0's broadcast of the checkpoint it resolved, the model check,
    which gathers each rank's model on rank 0 and broadcasts its verdict, and the agreement
    on the outcome of DCP's read. Nothing is checked against the saved topology: the warm
    start begins a new run on any world size or layout without
    ``checkpoint.ignore_rank_state_mismatch``.
    """

    @TOPOLOGIES
    def test_no_rank_restores_state_or_enters_a_train_state_collective(
        self, tmp_path, monkeypatch, world, layout
    ):
        ckpt_dir = _per_rank_checkpoint(tmp_path, monkeypatch)
        calls: list = []
        for r in range(world):
            scheduler = _FakeScheduler(0.1)
            loader = MagicMock(spec=["load_state_dict"])
            with monkeypatch.context() as m:
                _install_recording_world(m, r, world, calls, resolved=ckpt_dir)
                mgr = _mock_mgr(tmp_path, m, dp_info=layout[r])
                dcp_load = mgr_mod.dcp.load
                fresh = _fresh_draw(r)
                result = mgr.load(
                    path=str(ckpt_dir),
                    scheduler=scheduler,
                    dataloader=loader,
                    exclude_keys=WEIGHTS_ONLY,
                )
            assert result == (0, 0, {})
            assert _draw() == fresh, f"rank {r} restored saved RNG state"
            assert scheduler.restored is None
            loader.load_state_dict.assert_not_called()
            assert mgr._pending_dataloader_state is None
            dcp_load.assert_called_once()
            assert set(dcp_load.call_args.args[0]) == {"model"}
        chosen = [
            {"dir": str(ckpt_dir) if r == 0 else None, "layout": None, "error": None}
            for r in range(world)
        ]
        assert calls == [
            call
            for r in range(world)
            for call in [
                (r, "broadcast", chosen[r]),
                *_model_check_calls(r, ckpt_dir),
                _read_agreement(r),
            ]
        ]

    @TOPOLOGIES
    def test_training_entry_warm_start(self, tmp_path, monkeypatch, world, layout):
        """Through ``restore_checkpoint``, every rank's only collectives are the broadcast
        of the resume path, which finds nothing to resume in the new run's directory, the
        load's broadcast of the checkpoint rank 0 resolved, the model check, and the
        agreement on the outcome of DCP's read."""
        from kempnerforge.config.job import JobConfig
        from kempnerforge.training.entry import restore_checkpoint

        ckpt_dir = _per_rank_checkpoint(tmp_path, monkeypatch)
        calls: list = []
        for r in range(world):
            config = JobConfig(
                checkpoint=CheckpointConfig(
                    dir=str(tmp_path / "new_run"),
                    load_path=str(ckpt_dir),
                    exclude_from_loading=list(WEIGHTS_ONLY),
                )
            )
            scheduler = _FakeScheduler(0.1)
            with monkeypatch.context() as m:
                _install_recording_world(m, r, world, calls, resolved=ckpt_dir)
                _mock_dcp_reads(m)
                model = torch.nn.Linear(4, 4)
                opt = torch.optim.SGD(model.parameters(), lr=0.1)
                mgr = CheckpointManager(config.checkpoint, model, opt, dp_info=layout[r])
                fresh = _fresh_draw(r)
                assert restore_checkpoint(config, model, scheduler, mgr) == (0, 0)
            assert _draw() == fresh, f"rank {r} restored saved RNG state"
            assert scheduler.restored is None
            assert mgr._pending_dataloader_state is None
        nothing = {"path": None, "error": None}
        chosen = [
            {"dir": str(ckpt_dir) if r == 0 else None, "layout": None, "error": None}
            for r in range(world)
        ]
        expected = [
            [
                (r, "broadcast", nothing),
                (r, "broadcast", chosen[r]),
                *_model_check_calls(r, ckpt_dir),
                _read_agreement(r),
            ]
            for r in range(world)
        ]
        assert calls == [call for calls_of_rank in expected for call in calls_of_rank]

    def test_an_exact_resume_that_skips_it_is_refused_before_any_collective(
        self, tmp_path, monkeypatch
    ):
        ckpt_dir = _per_rank_checkpoint(tmp_path, monkeypatch)
        calls: list = []
        for r in range(WORLD):
            with monkeypatch.context() as m:
                _install_recording_world(m, r, WORLD, calls)
                mgr = _mock_mgr(tmp_path, m, dp_info=DP4[r])
                dcp_load = mgr_mod.dcp.load
                with pytest.raises(ValueError, match="exact_resume restores"):
                    mgr.load(path=str(ckpt_dir), exclude_keys=WEIGHTS_ONLY, exact_resume=True)
            dcp_load.assert_not_called()
        assert calls == []


class TestMidSaveInterruption:
    @staticmethod
    def _install_async_mock(mgr, monkeypatch):
        """AsyncCheckpointer contract: save(new) first makes the PREVIOUS flush
        durable, then dispatches the new one; wait() drains the last one."""
        st = {"prev": None}

        def _save(state_dict, checkpoint_id, process_group=None):
            if st["prev"] is not None:
                (Path(st["prev"]) / DCP_INDEX_FILE).write_text("ok")
            st["prev"] = checkpoint_id

        def _wait():
            if st["prev"] is not None:
                (Path(st["prev"]) / DCP_INDEX_FILE).write_text("ok")

        monkeypatch.setattr(mgr._async_ckpt, "save", _save)
        monkeypatch.setattr(mgr._async_ckpt, "wait", _wait)
        monkeypatch.setattr("kempnerforge.checkpoint.manager.dcp.load", MagicMock())
        return st

    def test_interrupted_flush_resumes_from_last_durable_envelope(self, tmp_path, monkeypatch):
        """Crash mid-flush: train_state.pt (with envelope) of the torn step is
        already on disk, but `latest` and auto-resume stay on the last step
        whose DCP shards are durable, and that step's per-rank state restores.

        The second save makes step_10 durable and committed while step_20's
        flush is still in flight, and the process then "crashes" with no
        ``wait()``. Resuming in a fresh manager must land on step_10.
        """

        class Loader:
            def __init__(self):
                self.cursor = 0

            def state_dict(self):
                return {"cursor": self.cursor}

        loader = Loader()
        model = torch.nn.Linear(4, 4)
        mgr = CheckpointManager(
            CheckpointConfig(
                dir=str(tmp_path), keep_last_n=3, async_mode=AsyncCheckpointMode.async_pinned
            ),
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
        )
        self._install_async_mock(mgr, monkeypatch)

        loader.cursor = 10
        _seed_all(31)
        mgr.save(step=10, tokens_seen=640, dataloader=loader)
        expected = _draw()

        loader.cursor = 20
        mgr.save(step=20, tokens_seen=1280, dataloader=loader)

        assert (tmp_path / "step_20" / "train_state.pt").exists()
        assert not (tmp_path / "step_20" / DCP_INDEX_FILE).exists()
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_10").resolve()

        mgr2 = _mock_mgr(tmp_path, monkeypatch)
        _seed_all(555)
        step, tokens, _ = mgr2.load(exact_resume=True)
        assert (step, tokens) == (10, 640)
        assert mgr2._pending_dataloader_state == {"cursor": 10}
        assert _draw() == expected
