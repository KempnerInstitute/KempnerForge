"""``scripts/check_dependency_floors.py``: the floor leg's check that each bound installs."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_dependency_floors.py"


def _load_script():
    """The script as a module, registered in ``sys.modules`` as an import would be."""
    spec = importlib.util.spec_from_file_location("check_dependency_floors", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


floors_script = _load_script()

PYPROJECT = {
    "project": {
        "dependencies": ["torch>=2.12"],
        "optional-dependencies": {"Extra_One": ["rich>=14"]},
    },
    "dependency-groups": {
        "video": ["av>=17.1.0"],
        "dev": ["pytest", {"include-group": "Video"}],
    },
}

SELF_REFERENCING = {
    "project": {
        "name": "Example",
        "dependencies": ["torch>=2.12"],
        "optional-dependencies": {
            "video": ["av>=17.1.0"],
            "all": ["example[video]", "rich>=14"],
            "loop": ["example[all,loop]"],
            "plots": ["matplotlib>=3.8"],
        },
    },
    "dependency-groups": {
        "video": ["example[video]"],
        "both": ["example[video,plots]"],
        "plain": ["example"],
        "elsewhere": ['example[video]; python_version < "3.0"'],
        "broken": ["example[nope]"],
    },
}


def _texts(requirements: list[Requirement]) -> list[str]:
    return [str(requirement) for requirement in requirements]


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "pyproject.toml"
    path.write_text(text)
    return path


class TestDeclaredRequirements:
    def test_only_the_runtime_dependencies_without_a_group_or_extra(self):
        assert _texts(floors_script.declared_requirements(PYPROJECT)) == ["torch>=2.12"]

    def test_a_named_extra_and_group_add_their_requirements(self):
        requirements = floors_script.declared_requirements(
            PYPROJECT, groups=["video"], extras=["extra-one"]
        )
        assert _texts(requirements) == ["torch>=2.12", "rich>=14", "av>=17.1.0"]

    def test_a_group_includes_another_by_its_normalized_name(self):
        requirements = floors_script.declared_requirements(PYPROJECT, groups=["dev"])
        assert _texts(requirements) == ["torch>=2.12", "pytest", "av>=17.1.0"]

    @pytest.mark.parametrize(
        ("groups", "extras", "match"),
        [(["docs"], [], "no dependency group 'docs'"), ([], ["video"], "no extra 'video'")],
    )
    def test_a_group_or_extra_it_does_not_declare_is_refused(self, groups, extras, match):
        with pytest.raises(floors_script.UsageError, match=match):
            floors_script.declared_requirements(PYPROJECT, groups=groups, extras=extras)

    def test_a_group_that_includes_itself_is_refused(self):
        groups = {"a": [{"include-group": "b"}], "b": [{"include-group": "a"}]}
        with pytest.raises(floors_script.UsageError, match="'a' includes itself"):
            floors_script.declared_requirements({"dependency-groups": groups}, groups=["a"])

    def test_a_requirement_on_the_project_stands_for_the_extras_it_names(self):
        """The ``video`` group lists ``kempnerforge[video]``, so it checks the extra's bounds."""
        by_group = floors_script.declared_requirements(SELF_REFERENCING, groups=["video"])
        by_extra = floors_script.declared_requirements(SELF_REFERENCING, extras=["video"])
        assert _texts(by_group) == _texts(by_extra) == ["torch>=2.12", "av>=17.1.0"]

    def test_extras_that_name_each_other_are_each_read_once(self):
        requirements = floors_script.declared_requirements(SELF_REFERENCING, extras=["loop"])
        assert _texts(requirements) == ["torch>=2.12", "av>=17.1.0", "rich>=14"]

    @pytest.mark.parametrize("group", ["plain", "elsewhere"])
    def test_a_self_reference_without_an_extra_or_whose_marker_fails_adds_nothing(self, group):
        requirements = floors_script.declared_requirements(SELF_REFERENCING, groups=[group])
        assert _texts(requirements) == ["torch>=2.12"]

    def test_a_self_reference_to_an_extra_it_does_not_declare_is_refused(self):
        with pytest.raises(floors_script.UsageError, match="no extra 'nope'"):
            floors_script.declared_requirements(SELF_REFERENCING, groups=["broken"])

    def test_a_self_reference_reads_each_extra_it_names(self):
        requirements = floors_script.declared_requirements(SELF_REFERENCING, groups=["both"])
        assert _texts(requirements) == ["torch>=2.12", "matplotlib>=3.8", "av>=17.1.0"]


class TestLowerBound:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("torch>=2.12", "2.12"),
            ("pkg~=1.4.2", "1.4.2"),
            ("pkg==3.0", "3.0"),
            ("pkg==3.1.*", "3.1"),
            ("torch==2.12.0+cu130", "2.12.0"),
            ("pkg>=1.0,>=1.5,<2", "1.5"),
            ("pkg", None),
            ("pkg<2", None),
            ("pkg>1.0", None),
        ],
    )
    def test_the_highest_inclusive_lower_bound(self, text, expected):
        bound = floors_script.lower_bound(Requirement(text))
        assert bound == (None if expected is None else Version(expected))


class TestFloors:
    def test_a_requirement_whose_marker_does_not_hold_here_is_left_out(self):
        requirements = [
            Requirement('old>=1.0; python_version < "3.0"'),
            Requirement('new>=2.0; python_version >= "3.0"'),
        ]
        assert floors_script.floors(requirements) == {"new": Version("2.0")}

    def test_a_requirement_with_extras_is_keyed_by_its_distribution_name(self):
        requirements = [Requirement("Pyright[nodejs]>=1.1.408")]
        assert floors_script.floors(requirements) == {"pyright": Version("1.1.408")}

    def test_a_dependency_declared_twice_takes_its_highest_bound(self):
        requirements = [
            Requirement("pandas"),
            Requirement("pandas>=2.1.1"),
            Requirement("pandas>=2"),
        ]
        assert floors_script.floors(requirements) == {"pandas": Version("2.1.1")}

    def test_a_dependency_none_of_whose_requirements_bounds_it_maps_to_none(self):
        requirements = [Requirement("pytest"), Requirement("pytest<10")]
        assert floors_script.floors(requirements) == {"pytest": None}


class TestCheck:
    @pytest.mark.parametrize("text", ["torch>=2.12", "torch==2.12.0+cu130"])
    def test_a_dependency_at_its_bound_passes_whatever_its_local_label(self, text):
        """torch installed from the CUDA index as ``2.12.0+cu130`` is at either bound."""
        bounds = floors_script.floors([Requirement(text)])
        results = floors_script.check(bounds, {"torch": "2.12.0+cu130"}.get)
        assert results == [
            floors_script.Result("torch", "torch: installed 2.12.0+cu130, at its lower bound", True)
        ]

    def test_a_bound_below_the_installed_version_is_named(self):
        """``tokenizers>=0.20.0`` installs 0.22.1 beside transformers 5.4.0, never its bound."""
        bounds = {"tokenizers": Version("0.20.0"), "torch": Version("2.12")}
        installed = {"tokenizers": "0.22.1", "torch": "2.12.0"}
        results = floors_script.check(bounds, installed.get)
        assert [(result.name, result.ok) for result in results] == [
            ("tokenizers", False),
            ("torch", True),
        ]
        assert results[0].message == "tokenizers: installed 0.22.1, lower bound 0.20.0"

    def test_a_missing_dependency_and_one_without_an_inclusive_bound_are_named(self):
        """``numpy>1.0`` excludes its own bound, so no install can be at it."""
        requirements = [Requirement("av>=17.1.0"), Requirement("numpy>1.0"), Requirement("pytest")]
        bounds = floors_script.floors(requirements)
        results = floors_script.check(bounds, {"numpy": "2.4.4", "pytest": "9.0.2"}.get)
        assert [(result.message, result.ok) for result in results] == [
            ("av: not installed, lower bound 17.1.0", False),
            ("numpy: declares no inclusive lower bound (>=, ~= or ==)", False),
            ("pytest: declares no inclusive lower bound (>=, ~= or ==)", False),
        ]


class TestMain:
    PYPROJECT_TEXT = """
[project]
name = "example"
dependencies = ["torch>=2.12", "tokenizers>={tokenizers}"]

[dependency-groups]
video = ["av>=17.1.0"]
"""
    INSTALLED = {"torch": "2.12.0+cu130", "tokenizers": "0.22.1", "av": "17.1.0"}

    def test_names_each_dependency_not_at_its_bound(self, tmp_path, monkeypatch, capsys):
        path = _write(tmp_path, self.PYPROJECT_TEXT.format(tokenizers="0.20.0"))
        monkeypatch.setattr(floors_script, "installed_version", self.INSTALLED.get)
        assert floors_script.main(["--pyproject", str(path), "--group", "video"]) == 1
        out = capsys.readouterr().out.splitlines()
        assert "tokenizers: installed 0.22.1, lower bound 0.20.0" in out
        assert out[-2:] == ["Not installed at the declared lower bound (1 of 3):", "tokenizers"]

    def test_passes_when_every_dependency_is_at_its_bound(self, tmp_path, monkeypatch, capsys):
        path = _write(tmp_path, self.PYPROJECT_TEXT.format(tokenizers="0.22.1"))
        monkeypatch.setattr(floors_script, "installed_version", self.INSTALLED.get)
        assert floors_script.main(["--pyproject", str(path), "--group", "video"]) == 0
        out = capsys.readouterr().out.splitlines()
        assert out == [
            "av: installed 17.1.0, at its lower bound",
            "tokenizers: installed 0.22.1, at its lower bound",
            "torch: installed 2.12.0+cu130, at its lower bound",
            "All 3 declared dependencies are installed at their lower bounds.",
        ]

    @pytest.mark.parametrize("args", [["--extra", "video"], ["--group", "video"]])
    def test_a_group_that_names_the_extra_checks_what_the_extra_does(
        self, tmp_path, monkeypatch, capsys, args
    ):
        """CI checks ``--extra video``; the ``video`` group lists that extra and checks the same."""
        text = (
            '[project]\nname = "example"\ndependencies = ["torch>=2.12"]\n\n'
            '[project.optional-dependencies]\nvideo = ["av>=17.1.0"]\n\n'
            '[dependency-groups]\nvideo = ["example[video]"]\n'
        )
        path = _write(tmp_path, text)
        monkeypatch.setattr(floors_script, "installed_version", self.INSTALLED.get)
        assert floors_script.main(["--pyproject", str(path), *args]) == 0
        assert capsys.readouterr().out.splitlines() == [
            "av: installed 17.1.0, at its lower bound",
            "torch: installed 2.12.0+cu130, at its lower bound",
            "All 2 declared dependencies are installed at their lower bounds.",
        ]

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            (["--group", "docs"], "no dependency group 'docs'"),
            (["--pyproject", "missing.toml"], "missing.toml"),
        ],
    )
    def test_a_usage_error_exits_2(self, tmp_path, monkeypatch, capsys, args, message):
        monkeypatch.chdir(tmp_path)
        path = _write(tmp_path, self.PYPROJECT_TEXT.format(tokenizers="0.22.1"))
        assert floors_script.main(["--pyproject", str(path), *args]) == 2
        assert message in capsys.readouterr().err

    def test_reads_the_installed_versions_as_ci_runs_it(self, tmp_path):
        """Run as a command, it passes pytest's own version as a bound and names a lower one."""
        version = metadata.version("pytest")
        command = [sys.executable, str(SCRIPT), "--pyproject", str(tmp_path / "pyproject.toml")]
        _write(tmp_path, f'[project]\nname = "example"\ndependencies = ["pytest>={version}"]\n')
        passed = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
        assert passed.returncode == 0, passed.stdout + passed.stderr
        _write(tmp_path, '[project]\nname = "example"\ndependencies = ["pytest>=1.0"]\n')
        failed = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
        assert failed.returncode == 1, failed.stdout + failed.stderr
        assert f"pytest: installed {version}, lower bound 1.0" in failed.stdout.splitlines()


class TestThisRepo:
    """The bounds the floor leg checks: the runtime dependencies and the ``video`` extra."""

    DISTRIBUTIONS = {
        "PIL": "pillow",
        "av": "av",
        "databricks": "databricks-sdk",
        "datasets": "datasets",
        "mlflow": "mlflow-skinny",
        "numpy": "numpy",
        "pandas": "pandas",
        "pyarrow": "pyarrow",
        "torch": "torch",
        "torchao": "torchao",
        "transformers": "transformers",
        "wandb": "wandb",
        "yaml": "pyyaml",
    }

    @staticmethod
    def _bounds(
        groups: tuple[str, ...] = (), extras: tuple[str, ...] = ("video",)
    ) -> dict[str, Version | None]:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        return floors_script.floors(floors_script.declared_requirements(pyproject, groups, extras))

    @staticmethod
    def _imported() -> set[str]:
        """The top-level modules ``kempnerforge`` imports, past the standard library and itself."""
        names: set[str] = set()
        for path in (ROOT / "kempnerforge").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if isinstance(node, ast.Import):
                    names.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names.add(node.module.split(".")[0])
        return names - set(sys.stdlib_module_names) - {"__future__", "kempnerforge"}

    def test_every_dependency_declares_a_lower_bound(self):
        assert [name for name, bound in self._bounds().items() if bound is None] == []

    def test_the_video_group_checks_what_the_video_extra_does(self):
        """``--group video`` still installs the extra, so the check reads it the same way."""
        assert "av" in self._bounds()
        assert self._bounds(groups=("video",), extras=()) == self._bounds()

    def test_every_library_kempnerforge_imports_is_declared(self):
        """numpy, pyarrow and pandas were imported but came in only as dependencies of datasets."""
        imported = self._imported()
        assert sorted(imported - self.DISTRIBUTIONS.keys()) == [], (
            "map each new import to its distribution here and declare it with a lower bound"
        )
        bounds = self._bounds()
        undeclared = [
            self.DISTRIBUTIONS[name]
            for name in sorted(imported)
            if canonicalize_name(self.DISTRIBUTIONS[name]) not in bounds
        ]
        assert undeclared == []
