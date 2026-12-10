"""``train.compute_precision`` and its deprecated old name ``train.mixed_precision`` (#501).

The field sets the precision training runs in, not a mixed-precision mode, so it was renamed.
The old name stays readable for at least one release: a TOML, the command line and a saved
config table still take it with one ``FutureWarning``, a table that sets both names to
different values is refused, and reading ``TrainConfig.mixed_precision`` returns the new field
with a ``DeprecationWarning``. Every shipped TOML and documented command line uses the new name.
"""

from __future__ import annotations

import dataclasses
import json
import re
import tomllib
import warnings
from pathlib import Path

import pytest
import torch

from kempnerforge.config import loader
from kempnerforge.config.job import JobConfig
from kempnerforge.config.loader import load_config
from kempnerforge.config.training import TrainConfig

ROOT = Path(__file__).resolve().parents[2]

DEPRECATED = (
    r"train\.mixed_precision is deprecated and will be removed in a future release; "
    r"use train\.compute_precision, which takes the same values"
)

CONFLICT = (
    "train.mixed_precision is the deprecated name of train.compute_precision; set only "
    "train.compute_precision (got mixed_precision='fp8' and compute_precision='bf16' together)"
)

OLD_FLAG = re.compile(r"--train\.mixed_precision\b")


def _toml(tmp_path: Path, body: str) -> Path:
    """A TOML file in ``tmp_path`` holding ``body``."""
    path = tmp_path / "run.toml"
    path.write_text(body)
    return path


def _renames(record: pytest.WarningsRecorder) -> list[warnings.WarningMessage]:
    """The warnings in ``record`` that a use of ``train.mixed_precision`` raised."""
    return [
        w
        for w in record
        if issubclass(w.category, FutureWarning) and "train.mixed_precision" in str(w.message)
    ]


def _shipped_tomls() -> list[Path]:
    """The TOML files under ``configs/`` and ``examples/``."""
    return sorted([*ROOT.glob("configs/**/*.toml"), *ROOT.glob("examples/**/*.toml")])


def _documentation() -> list[Path]:
    """The Markdown pages, scripts and modules that show command lines or TOML blocks.

    ``CHANGELOG.md`` records history and ``tests/`` holds the alias tests, which use the old
    name on purpose, so neither is read. Every ``.md``, ``.py`` and ``.sh`` file under
    ``docs/``, ``examples/`` and ``plugins/`` is, the example tests included, which is what
    starts CI's ``unit-tests (doc pages)`` leg.
    """
    pages = [page for page in ROOT.glob("*.md") if page.name != "CHANGELOG.md"]
    for directory in ("docs", "kempnerforge", "scripts", "configs", "examples", "plugins"):
        pages += [
            path for path in (ROOT / directory).rglob("*") if path.suffix in {".md", ".py", ".sh"}
        ]
    return sorted(pages)


def _old_name_in_toml_blocks(text: str) -> list[str]:
    """The lines of ``text``'s fenced TOML blocks that set ``mixed_precision`` in ``[train]``."""
    found: list[str] = []
    section, in_toml = None, False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_toml = not in_toml and stripped == "```toml"
            section = None
        elif in_toml and (header := re.fullmatch(r"\[\[?\s*([\w.-]+)\s*\]\]?\s*(#.*)?", stripped)):
            section = header.group(1)
        elif in_toml and section == "train" and re.match(r"mixed_precision\s*=", stripped):
            found.append(stripped)
    return found


class TestComputePrecision:
    def test_defaults_to_bf16(self):
        assert TrainConfig().compute_precision == "bf16"
        assert TrainConfig().param_dtype == torch.bfloat16

    @pytest.mark.parametrize(
        ("precision", "dtype"),
        [("bf16", torch.bfloat16), ("fp32", torch.float32), ("fp8", torch.bfloat16)],
    )
    def test_sets_the_compute_dtype(self, precision, dtype):
        train = TrainConfig(compute_precision=precision)
        assert train.param_dtype == dtype
        assert train.is_fp8 is (precision == "fp8")

    def test_loads_from_a_toml_and_the_command_line_without_a_warning(self, tmp_path):
        path = _toml(tmp_path, '[train]\ncompute_precision = "fp8"\n')
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            from_toml = load_config(path, cli_args=[])
            from_cli = load_config(cli_args=["--train.compute_precision=fp32"])
        assert from_toml.train.compute_precision == "fp8"
        assert from_cli.train.compute_precision == "fp32"


class TestTheOldNameInAConfig:
    @pytest.mark.parametrize("other", ["", "batch_size = 4\n"], ids=["alone", "with-other-keys"])
    def test_a_toml_loads_with_one_warning(self, tmp_path, other):
        path = _toml(tmp_path, f'[train]\n{other}mixed_precision = "fp8"\n')
        with pytest.warns(FutureWarning, match=DEPRECATED) as record:
            config = load_config(path, cli_args=[])
        assert config.train.compute_precision == "fp8"
        assert len(_renames(record)) == 1

    @pytest.mark.parametrize("toml", [None, "[train]\nbatch_size = 4\n"], ids=["no-toml", "toml"])
    def test_the_command_line_loads_with_one_warning(self, tmp_path, toml):
        path = None if toml is None else _toml(tmp_path, toml)
        with pytest.warns(FutureWarning, match=DEPRECATED) as record:
            config = load_config(path, cli_args=["--train.mixed_precision=fp32"])
        assert config.train.compute_precision == "fp32"
        assert config.train.param_dtype == torch.float32
        assert len(_renames(record)) == 1

    def test_the_warning_points_at_the_caller(self):
        with pytest.warns(FutureWarning, match=DEPRECATED) as record:
            load_config(cli_args=["--train.mixed_precision=fp32"])
        assert [w.filename for w in _renames(record)] == [__file__]

    def test_the_old_name_in_both_layers_warns_once(self, tmp_path):
        path = _toml(tmp_path, '[train]\nmixed_precision = "fp8"\n')
        with pytest.warns(FutureWarning, match=DEPRECATED) as record:
            config = load_config(path, cli_args=["--train.mixed_precision=fp32"])
        assert config.train.compute_precision == "fp32"
        assert len(_renames(record)) == 1

    @pytest.mark.parametrize(
        ("toml", "cli"),
        [
            ('mixed_precision = "fp8"', "--train.compute_precision=fp32"),
            ('compute_precision = "fp8"', "--train.mixed_precision=fp32"),
        ],
        ids=["old-toml-new-cli", "new-toml-old-cli"],
    )
    def test_the_command_line_overrides_the_toml_under_either_name(self, tmp_path, toml, cli):
        """The two names are one field, so the layers merge as for any other key."""
        path = _toml(tmp_path, f"[train]\n{toml}\n")
        with pytest.warns(FutureWarning, match=DEPRECATED) as record:
            config = load_config(path, cli_args=[cli])
        assert config.train.compute_precision == "fp32"
        assert len(_renames(record)) == 1

    def test_both_names_with_one_value_load_with_one_warning(self, tmp_path):
        path = _toml(tmp_path, '[train]\nmixed_precision = "fp8"\ncompute_precision = "fp8"\n')
        with pytest.warns(FutureWarning, match=DEPRECATED) as record:
            config = load_config(path, cli_args=[])
        assert config.train.compute_precision == "fp8"
        assert len(_renames(record)) == 1

    def test_a_toml_that_sets_both_names_to_different_values_is_refused(self, tmp_path):
        path = _toml(tmp_path, '[train]\nmixed_precision = "fp8"\ncompute_precision = "bf16"\n')
        with pytest.raises(ValueError) as excinfo:
            load_config(path, cli_args=[])
        assert str(excinfo.value) == CONFLICT

    @pytest.mark.parametrize("toml", [None, "[train]\nbatch_size = 4\n"], ids=["no-toml", "toml"])
    def test_a_command_line_that_sets_both_names_to_different_values_is_refused(
        self, tmp_path, toml
    ):
        path = None if toml is None else _toml(tmp_path, toml)
        args = ["--train.mixed_precision=fp8", "--train.compute_precision=bf16"]
        with pytest.raises(ValueError) as excinfo:
            load_config(path, cli_args=args)
        assert str(excinfo.value) == CONFLICT

    def test_an_old_saved_config_loads(self):
        """A config an older release saved, as the MLflow ``config.json`` artifact holds it."""
        saved = json.loads(
            json.dumps(dataclasses.asdict(JobConfig(train=TrainConfig(compute_precision="fp8"))))
        )
        saved["train"]["mixed_precision"] = saved["train"].pop("compute_precision")
        with pytest.warns(FutureWarning, match=DEPRECATED) as record:
            config = loader._instantiate_from_dict(JobConfig, saved)
        assert config.train == TrainConfig(compute_precision="fp8")
        assert len(_renames(record)) == 1

    def test_a_saved_table_is_left_as_it_was(self):
        """Building from a saved table reads the old key without renaming it in that table."""
        saved = {"train": {"mixed_precision": "fp8", "batch_size": 4}}
        with pytest.warns(FutureWarning, match=DEPRECATED):
            config = loader._instantiate_from_dict(JobConfig, saved)
        assert (config.train.compute_precision, config.train.batch_size) == ("fp8", 4)
        assert saved == {"train": {"mixed_precision": "fp8", "batch_size": 4}}


class TestTheOldNameInPython:
    def test_reading_it_returns_compute_precision_with_a_deprecation_warning(self):
        train = TrainConfig(compute_precision="fp8")
        match = "TrainConfig.mixed_precision is deprecated; use compute_precision"
        with pytest.warns(DeprecationWarning, match=match):
            assert train.mixed_precision == "fp8"

    def test_it_is_read_only(self):
        train = TrainConfig()
        with pytest.raises(AttributeError):
            train.mixed_precision = "fp32"  # type: ignore[misc]
        assert train.compute_precision == "bf16"

    def test_the_constructor_takes_only_the_new_name(self):
        with pytest.raises(TypeError, match="mixed_precision"):
            TrainConfig(mixed_precision="fp32")  # type: ignore[call-arg]

    def test_it_is_not_a_field(self):
        """``asdict``, and the MLflow params and ``config.json`` built from it, hold the new key."""
        train = dataclasses.asdict(TrainConfig())
        assert train["compute_precision"] == "bf16"
        assert "mixed_precision" not in train


class TestShippedFilesUseTheNewName:
    def test_no_shipped_toml_sets_the_old_name(self):
        tomls = _shipped_tomls()
        assert any(path.name == "7b_16gpu_fp8.toml" for path in tomls)
        old = [
            str(path.relative_to(ROOT))
            for path in tomls
            if "mixed_precision" in tomllib.loads(path.read_text()).get("train", {})
        ]
        assert old == []

    def test_no_documented_command_line_or_toml_block_uses_the_old_name(self):
        pages = _documentation()
        assert any(page.name == "fp8-training.md" for page in pages)
        old: list[str] = []
        for page in pages:
            text = page.read_text()
            where = str(page.relative_to(ROOT))
            old += [f"{where}: {match.group(0)}" for match in OLD_FLAG.finditer(text)]
            if page.suffix == ".md":
                old += [f"{where}: {line}" for line in _old_name_in_toml_blocks(text)]
        assert old == []
