"""How a checkpoint lays out its DCP shards, flat or one index per pipeline stage, and whether a
step directory holds a complete save."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from kempnerforge.checkpoint.layout import (
    SavedLayout,
    is_complete_checkpoint,
    saved_layout,
    stage_dir,
    stage_dirs,
)
from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.resilience.elastic import resolve_resume_path


def _index(directory) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".metadata").write_text("")


def _record(ckpt, **fields) -> None:
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "metadata.json").write_text(json.dumps({"step": 1, "tokens_seen": 0, **fields}))


@pytest.fixture
def warnings_seen(caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    with caplog.at_level(logging.WARNING, logger="kempnerforge"):
        yield caplog


class TestSavedLayout:
    def test_an_index_at_the_top_is_the_flat_layout(self, tmp_path):
        _index(tmp_path)
        _record(tmp_path)
        assert saved_layout(tmp_path) == SavedLayout(0)
        assert saved_layout(tmp_path).flat

    def test_a_recorded_degree_gives_the_stage_layout(self, tmp_path):
        _record(tmp_path, pp=3)
        layout = saved_layout(tmp_path)
        assert layout == SavedLayout(3, recorded=True)
        assert not layout.flat
        assert stage_dirs(tmp_path, layout) == [tmp_path / f"pp{k}" for k in range(3)]

    def test_the_record_wins_over_an_index_left_at_the_top(self, tmp_path):
        """A save under pipeline parallelism into a step that a flat save wrote before."""
        _index(tmp_path)
        _record(tmp_path, pp=2)
        assert saved_layout(tmp_path) == SavedLayout(2, recorded=True)

    def test_without_a_record_the_stage_directories_give_the_degree(self, tmp_path):
        for name in ("pp10", "pp0", "pp1"):
            _index(tmp_path / name)
        (tmp_path / "pp_old").mkdir()
        (tmp_path / "ppx").mkdir()
        (tmp_path / "pp3").write_text("not a directory")
        _record(tmp_path)
        layout = saved_layout(tmp_path)
        assert layout == SavedLayout(3)
        assert stage_dirs(tmp_path, layout) == [tmp_path / name for name in ("pp0", "pp1", "pp10")]

    def test_a_stage_directory_without_its_index_still_counts(self, tmp_path):
        _index(tmp_path / "pp0")
        (tmp_path / "pp1").mkdir()
        assert saved_layout(tmp_path) == SavedLayout(2)

    @pytest.mark.parametrize("make", ["empty", "missing", "file"])
    def test_a_checkpoint_without_an_index_has_no_layout(self, tmp_path, make):
        ckpt = tmp_path / "step_1"
        if make == "empty":
            ckpt.mkdir()
        elif make == "file":
            ckpt.write_text("not a directory")
        assert saved_layout(ckpt) is None

    @pytest.mark.parametrize("value", ["two", 0, -1, 1.5, True, [2]])
    def test_a_record_that_is_not_a_degree_counts_as_none(self, tmp_path, value, warnings_seen):
        _index(tmp_path)
        _record(tmp_path, pp=value)
        assert saved_layout(tmp_path) == SavedLayout(0)
        assert "which is not a pipeline degree" in warnings_seen.text

    @pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
    def test_an_unreadable_record_falls_back_to_the_directories(self, tmp_path, text):
        for k in range(2):
            _index(tmp_path / f"pp{k}")
        (tmp_path / "metadata.json").write_text(text)
        assert saved_layout(tmp_path) == SavedLayout(2)

    def test_an_unreadable_record_is_logged(self, tmp_path, warnings_seen):
        (tmp_path / "metadata.json").write_text("{not json")
        assert saved_layout(tmp_path) is None
        assert "Could not read the pipeline degree" in warnings_seen.text

    def test_a_read_that_fails_another_way_counts_as_no_record(
        self, tmp_path, monkeypatch, warnings_seen
    ):
        _index(tmp_path)
        _record(tmp_path, pp=2)

        def fail(text, *args, **kwargs):
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(json, "loads", fail)
        assert saved_layout(tmp_path) == SavedLayout(0)
        assert "Could not read the pipeline degree" in warnings_seen.text
        assert "maximum recursion depth exceeded" in warnings_seen.text

    def test_a_record_the_caller_read_is_taken_as_given(self, tmp_path, monkeypatch):
        """The file is not read again, so a load decides its layout from its one read."""
        _index(tmp_path)
        _record(tmp_path, pp=2)

        def unread(*args, **kwargs):
            raise AssertionError("metadata.json was read again")

        monkeypatch.setattr(json, "loads", unread)
        assert saved_layout(tmp_path, {}) == SavedLayout(0)
        assert saved_layout(tmp_path, {"pp": 3}) == SavedLayout(3, recorded=True)


class TestDescribe:
    def test_each_layout_names_itself(self):
        assert "without pipeline parallelism" in SavedLayout(0).describe()
        assert "pp=4" in SavedLayout(4, recorded=True).describe()
        assert "pp0/ to pp3/" in SavedLayout(4, recorded=True).describe()
        assert "(pp0/)" in SavedLayout(1).describe()
        unrecorded = SavedLayout(2).describe()
        assert "before the degree was recorded" in unrecorded
        assert "2 stage directories (pp0/ to pp1/)" in unrecorded

    def test_stage_dir_names_the_stage(self, tmp_path):
        assert stage_dir(tmp_path, 7) == tmp_path / "pp7"


def _step(
    root: Path,
    step: int,
    *,
    stages: int = 0,
    degree: int | None = None,
    optimizer: bool = True,
    train_state: bool = True,
    record: bool = True,
    lose: tuple[str, ...] = (),
) -> Path:
    """A ``step_N`` as a save leaves it, then without the files in ``lose``.

    It holds DCP shards at its top, or in ``pp0/`` to ``pp{stages - 1}/``, with optimizer state
    unless ``optimizer`` is False, ``train_state.pt`` and ``metadata.json``, which records
    ``degree`` as ``pp`` when it is given.
    """
    ckpt = root / f"step_{step}"
    state: dict = {"model": {"w": torch.zeros(2)}}
    if optimizer:
        state["optimizer"] = {"state": {"w": {"exp_avg": torch.zeros(2)}}}
    for directory in [stage_dir(ckpt, k) for k in range(stages)] or [ckpt]:
        dcp.save(state, checkpoint_id=str(directory))
    if train_state:
        torch.save({"step": step, "tokens_seen": 0}, ckpt / "train_state.pt")
    if record:
        _record(ckpt, **({"pp": degree} if degree else {}))
    for name in lose:
        lost = ckpt / name
        if lost.is_dir():
            shutil.rmtree(lost)
        else:
            lost.unlink()
    return ckpt


class TestIsCompleteCheckpoint:
    def test_a_whole_save_is_complete(self, tmp_path):
        ckpt = _step(tmp_path, 1)
        assert is_complete_checkpoint(ckpt)
        assert is_complete_checkpoint(str(ckpt), require_train_state=False)

    def test_the_package_exports_it(self):
        from kempnerforge.checkpoint import is_complete_checkpoint as exported

        assert exported is is_complete_checkpoint

    def test_a_link_to_a_step_is_followed(self, tmp_path):
        _step(tmp_path, 1)
        (tmp_path / "latest").symlink_to("step_1")
        assert is_complete_checkpoint(tmp_path / "latest")

    @pytest.mark.parametrize("make", ["missing", "empty", "file", "no_index"])
    def test_a_path_without_a_dcp_index_is_not_complete(self, tmp_path, make):
        ckpt = tmp_path / "step_1"
        if make == "empty":
            ckpt.mkdir()
        elif make == "file":
            ckpt.write_text("not a directory")
        elif make == "no_index":
            ckpt = _step(tmp_path, 1, lose=(".metadata",))
        assert not is_complete_checkpoint(ckpt)
        assert not is_complete_checkpoint(ckpt, require_train_state=False)

    @pytest.mark.parametrize(
        "lose",
        [("train_state.pt",), ("metadata.json",), ("train_state.pt", "metadata.json")],
        ids=["train_state", "record", "both"],
    )
    def test_a_resume_needs_both_files_of_a_save_with_optimizer_state(self, tmp_path, lose):
        """A save writes ``train_state.pt`` and then ``metadata.json`` beside its shards."""
        ckpt = _step(tmp_path, 1, lose=lose)
        assert not is_complete_checkpoint(ckpt)
        assert is_complete_checkpoint(ckpt, require_train_state=False)

    def test_an_import_without_optimizer_state_needs_neither_file(self, tmp_path):
        """An ``hf-to-dcp`` import writes the model's shards alone."""
        ckpt = _step(tmp_path, 1, optimizer=False, train_state=False, record=False)
        assert is_complete_checkpoint(ckpt)

    def test_a_train_state_without_its_record_is_a_save_cut_short(self, tmp_path):
        """Saved before the optimizer stepped, it holds no optimizer state, but its save
        stopped between ``train_state.pt`` and ``metadata.json``."""
        ckpt = _step(tmp_path, 1, optimizer=False, record=False)
        assert not is_complete_checkpoint(ckpt)
        assert is_complete_checkpoint(ckpt, require_train_state=False)

    def test_a_stage_save_is_complete_with_every_recorded_stage(self, tmp_path):
        ckpt = _step(tmp_path, 1, stages=2, degree=2)
        assert is_complete_checkpoint(ckpt)
        assert is_complete_checkpoint(ckpt, 2)

    @pytest.mark.parametrize("lose", ["pp1/.metadata", "pp1"], ids=["index", "directory"])
    def test_a_recorded_stage_that_did_not_save_is_noticed(self, tmp_path, lose):
        """A recorded degree shows a missing stage without the run's degree."""
        ckpt = _step(tmp_path, 1, stages=2, degree=2, lose=(lose,))
        assert not is_complete_checkpoint(ckpt)
        assert not is_complete_checkpoint(ckpt, 1, require_train_state=False)

    def test_a_recorded_checkpoint_is_complete_at_its_own_degree(self, tmp_path):
        """One saved at another degree counts as complete, for the load to refuse it."""
        ckpt = _step(tmp_path, 1, stages=2, degree=2)
        (ckpt / "pp2").mkdir()
        assert is_complete_checkpoint(ckpt, 4)

    def test_an_unrecorded_stage_that_never_saved_is_noticed_with_the_degree(self, tmp_path):
        """Saved before the degree was recorded, a stage that never began leaves no directory."""
        ckpt = _step(tmp_path, 1, stages=1)
        assert is_complete_checkpoint(ckpt)
        assert is_complete_checkpoint(ckpt, 1)
        assert not is_complete_checkpoint(ckpt, 2)
        assert not is_complete_checkpoint(ckpt, 2, require_train_state=False)

    def test_a_missing_interior_stage_is_caught(self, tmp_path):
        ckpt = _step(tmp_path, 1, stages=4, lose=("pp1",))
        assert is_complete_checkpoint(ckpt)
        assert not is_complete_checkpoint(ckpt, 4)

    def test_an_extra_stage_without_its_index_is_not_complete(self, tmp_path):
        ckpt = _step(tmp_path, 1, stages=2)
        (ckpt / "pp2").mkdir()
        assert not is_complete_checkpoint(ckpt, 2)

    def test_a_flat_checkpoint_is_complete_at_any_degree(self, tmp_path):
        """A pipeline-parallel run loads its stage's layers from it."""
        ckpt = _step(tmp_path, 1)
        assert is_complete_checkpoint(ckpt, 2)

    def test_a_directory_that_names_no_stage_is_not_one(self, tmp_path):
        """Stage directories are ``pp`` and a number, as ``saved_layout`` counts them."""
        ckpt = _step(tmp_path, 1, stages=2)
        (ckpt / "pp_old").mkdir()
        assert saved_layout(ckpt) == SavedLayout(2)
        assert is_complete_checkpoint(ckpt)

    def test_a_stage_save_without_its_train_state_is_not_complete(self, tmp_path):
        ckpt = _step(tmp_path, 1, stages=2, degree=2, train_state=False)
        assert not is_complete_checkpoint(ckpt)
        assert is_complete_checkpoint(ckpt, require_train_state=False)

    def test_an_unreadable_index_is_left_for_the_load(self, tmp_path, warnings_seen):
        """Without ``train_state.pt`` the index is read, and one that cannot be is logged."""
        _index(tmp_path / "step_1")
        assert is_complete_checkpoint(tmp_path / "step_1")
        assert "to tell whether it holds optimizer state" in warnings_seen.text

    def test_the_index_is_read_only_without_train_state(self, tmp_path, monkeypatch):
        ckpt = _step(tmp_path, 1)

        def unread(*args, **kwargs):
            raise AssertionError("the DCP index was read")

        monkeypatch.setattr(dcp, "FileSystemReader", unread)
        assert is_complete_checkpoint(ckpt)
        assert is_complete_checkpoint(ckpt, require_train_state=False)


KINDS = {
    "whole": ({}, True),
    "import": ({"optimizer": False, "train_state": False, "record": False}, True),
    "no_index": ({"lose": (".metadata",)}, False),
    "no_train_state": ({"lose": ("train_state.pt",)}, False),
    "no_record": ({"lose": ("metadata.json",)}, False),
    "cut_before_both": ({"lose": ("train_state.pt", "metadata.json")}, False),
    "stages": ({"stages": 2, "degree": 2}, True),
    "torn_stage": ({"stages": 2, "degree": 2, "lose": ("pp1/.metadata",)}, False),
}


class TestCoreAgrees:
    """Auto-resume and the fallback of an exact resume take a step when the check accepts it."""

    @staticmethod
    def _same(found: Path | None, expected: Path) -> bool:
        return found is not None and found.resolve() == expected.resolve()

    @pytest.mark.parametrize("kind", list(KINDS))
    def test_auto_resume_and_the_fallback_resume_what_it_accepts(self, tmp_path, kind):
        fields, complete = KINDS[kind]
        older = _step(tmp_path, 5)
        newest = _step(tmp_path, 10, **fields)
        assert is_complete_checkpoint(newest) is complete
        expected = newest if complete else older

        assert self._same(resolve_resume_path(str(tmp_path)), expected), "the step_N scan"
        (tmp_path / "latest").symlink_to(newest.name)
        assert self._same(resolve_resume_path(str(tmp_path)), expected), "latest"
        assert self._same(CheckpointManager._newest_saved_beside(newest), expected), "fallback"

    @pytest.mark.parametrize("kind", list(KINDS))
    def test_a_reader_of_the_weights_alone_agrees_too(self, tmp_path, kind):
        fields, _ = KINDS[kind]
        older = _step(tmp_path, 5)
        newest = _step(tmp_path, 10, **fields)
        (tmp_path / "latest").symlink_to(newest.name)
        weights = is_complete_checkpoint(newest, require_train_state=False)
        found = resolve_resume_path(str(tmp_path), require_train_state=False)
        assert self._same(found, newest if weights else older)

    def test_an_unrecorded_step_short_of_a_stage_agrees_with_the_degree(self, tmp_path):
        older = _step(tmp_path, 5, stages=2)
        newest = _step(tmp_path, 10, stages=1)
        assert not is_complete_checkpoint(newest, 2)
        assert self._same(resolve_resume_path(str(tmp_path), 2), older)
        assert self._same(CheckpointManager._newest_saved_beside(newest, 2), older)
