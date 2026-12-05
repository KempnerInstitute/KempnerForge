"""Write, or check, the constraints that pin every package the dependency-floors CI job installs.

The ``unit-tests (dependency floors)`` job installs with ``uv pip install
--resolution lowest-direct``, which holds each declared dependency at its lower
bound but takes every other package at its newest release, so a release of any
of them could change the job. The job therefore passes
``.github/dependency-floors-constraints.txt``, which pins every package it
installs, as ``--constraint``.

Run without arguments, this script resolves the job's requirements as its
install does, with ``uv pip compile`` for Python 3.12 on x86_64 Linux, and
rewrites that file with a hash of the inputs it read from ``pyproject.toml``.
A package the file already pins keeps that version while the requirements allow
it, and a package it does not pin yet takes its ``uv.lock`` version when they
allow that. The declared dependencies get no such preference, so each resolves
to its lower bound. To re-derive every pin from ``uv.lock`` where the floors
allow it and ``uv.lock`` has a version for Linux, delete the file and run the
script.

``--check`` only compares the recorded hash with ``pyproject.toml``, with no
uv or network. The job runs it before its install, which would otherwise fail
on a stale pin with a resolver error.

Exit codes:
    0: the file was written, or is current.
    1: ``--check`` found the file missing or resolved for other inputs.
    2: pyproject.toml cannot be read or names no such group, or a uv command failed.

Usage:
    uv run python scripts/pin_dependency_floors.py
    uv run --no-sync python scripts/pin_dependency_floors.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
CONSTRAINTS = ROOT / ".github" / "dependency-floors-constraints.txt"
GROUPS = ("video",)
JOB_REQUIREMENTS = ("pytest>=9.0.2", "pytest-timeout>=2.4.0")
PYTHON_VERSION = "3.12"
PYTHON_PLATFORM = "x86_64-manylinux_2_28"
COMMAND = "uv run python scripts/pin_dependency_floors.py"
HASH_PREFIX = "# pyproject.toml inputs sha256: "
NAME = re.compile(r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")


class UsageError(Exception):
    """pyproject.toml names no such group, a group includes itself, or a uv command failed."""


def canonical_name(name: str) -> str:
    """The normalized form of a distribution or dependency group name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(line: str) -> str | None:
    """The normalized name a requirement or pin starts with; None for a comment or an option."""
    match = NAME.match(line)
    return canonical_name(match.group(1)) if match else None


def group_requirements(
    groups: Mapping[str, Any], name: str, seen: tuple[str, ...] = ()
) -> list[str]:
    """One dependency group's requirement strings, with its ``include-group`` entries expanded."""
    by_name = {canonical_name(key): key for key in groups}
    key = by_name.get(canonical_name(name))
    if key is None:
        raise UsageError(f"pyproject.toml has no dependency group {name!r}")
    if key in seen:
        raise UsageError(f"dependency group {key!r} includes itself")
    found: list[str] = []
    for entry in groups[key]:
        if isinstance(entry, str):
            found.append(entry)
        else:
            found.extend(group_requirements(groups, entry["include-group"], (*seen, key)))
    return found


def declared(pyproject: Mapping[str, Any]) -> list[str]:
    """What the job asks for: the runtime dependencies, those of its groups, and its own."""
    found = list(pyproject.get("project", {}).get("dependencies", []))
    for group in GROUPS:
        found.extend(group_requirements(pyproject.get("dependency-groups", {}), group))
    return [*found, *JOB_REQUIREMENTS]


def input_hash(pyproject: Mapping[str, Any]) -> str:
    """A sha256 of what the pins are resolved from, independent of the order of dependencies.

    It covers ``requires-python``, ``[project].dependencies``, the job's dependency
    groups, ``[tool.uv]`` (which holds torch's index) apart from ``default-groups``,
    which only chooses the groups of project commands such as ``uv sync``, and this
    script's own requirements and target. ``[build-system]`` is left out: the pins
    cover what the job installs, not the isolated build of the project.
    """
    project = pyproject.get("project", {})
    groups = pyproject.get("dependency-groups", {})
    uv = pyproject.get("tool", {}).get("uv", {})
    inputs = {
        "requires-python": project.get("requires-python"),
        "dependencies": sorted(project.get("dependencies", [])),
        "groups": {group: sorted(group_requirements(groups, group)) for group in GROUPS},
        "tool.uv": {key: value for key, value in uv.items() if key != "default-groups"},
        "job": [*JOB_REQUIREMENTS, PYTHON_VERSION, PYTHON_PLATFORM],
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()


def pins(text: str) -> dict[str, str]:
    """Each ``name==version`` line of a requirements file, marker included, by normalized name."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        name = requirement_name(line)
        if name is not None and "==" in line:
            found[name] = line.strip()
    return found


def preferences(current: str, locked: str, direct: Iterable[str]) -> str:
    """The pins for uv to prefer: the file's own, then ``uv.lock``'s, none for ``direct`` names."""
    skip = set(direct)
    chosen = {**pins(locked), **pins(current)}
    return "".join(f"{line}\n" for name, line in sorted(chosen.items()) if name not in skip)


def with_hash(resolved: str, digest: str) -> str:
    """``uv pip compile`` output with the hash line after its header comments."""
    lines = resolved.splitlines(keepends=True)
    header = 0
    while header < len(lines) and lines[header].startswith("#"):
        header += 1
    return "".join([*lines[:header], f"{HASH_PREFIX}{digest}\n", *lines[header:]])


def run_uv(args: Sequence[str], cwd: Path) -> str:
    """Run uv in ``cwd`` and return what it prints; UsageError when it is missing or fails."""
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        raise UsageError("uv is not on PATH (https://docs.astral.sh/uv/)")
    result = subprocess.run([uv, *args], cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise UsageError(f"`uv {' '.join(args)}` failed:\n{result.stderr}")
    return result.stdout


def resolve(project: Path, preferred: str) -> str:
    """``uv pip compile`` of the job's requirements in ``project``, preferring ``preferred``."""
    groups = [arg for group in GROUPS for arg in ("--group", group)]
    with tempfile.TemporaryDirectory() as tmp:
        requirements = Path(tmp, "requirements.in")
        output = Path(tmp, "constraints.txt")
        requirements.write_text("".join(f"{line}\n" for line in JOB_REQUIREMENTS))
        output.write_text(preferred)
        command = ["pip", "compile", "pyproject.toml", str(requirements), *groups]
        command += ["--resolution", "lowest-direct", "--python-version", PYTHON_VERSION]
        command += ["--python-platform", PYTHON_PLATFORM, "--no-annotate"]
        command += ["--custom-compile-command", COMMAND, "--output-file", str(output)]
        run_uv(command, project)
        return output.read_text()


def read_pyproject(path: Path) -> dict[str, Any]:
    """The parsed ``pyproject.toml`` at ``path``."""
    with path.open("rb") as handle:
        return tomllib.load(handle)


def write(pyproject_path: Path, constraints_path: Path) -> None:
    """Resolve the job's pins in ``pyproject_path``'s project and write them with the hash."""
    pyproject = read_pyproject(pyproject_path)
    project = pyproject_path.parent
    direct = {name for name in map(requirement_name, declared(pyproject)) if name}
    current = constraints_path.read_text() if constraints_path.exists() else ""
    export = ["export", "--frozen", "--format", "requirements.txt", "--no-hashes"]
    export += ["--no-header", "--no-annotate", "--no-emit-project", "--all-groups"]
    locked = run_uv(export, project)
    resolved = resolve(project, preferences(current, locked, direct))
    constraints_path.write_text(with_hash(resolved, input_hash(pyproject)))


def check(pyproject_path: Path, constraints_path: Path) -> str | None:
    """None when the file records the hash of ``pyproject_path``'s inputs, else what is wrong."""
    if not constraints_path.exists():
        return f"{_shown(constraints_path)} does not exist"
    recorded = [
        line.removeprefix(HASH_PREFIX).strip()
        for line in constraints_path.read_text().splitlines()
        if line.startswith(HASH_PREFIX)
    ]
    if recorded != [input_hash(read_pyproject(pyproject_path))]:
        shown = _shown(constraints_path)
        return f"{shown} is out of date: {_shown(pyproject_path)} changed since it was resolved"
    return None


def _shown(path: Path) -> str:
    """``path`` relative to the repository root when it lies inside it."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the pins, or with ``--check`` check them, and return the exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="only check that the pins were resolved from the current pyproject.toml",
    )
    args = parser.parse_args(argv)
    try:
        if args.check:
            problem = check(PYPROJECT, CONSTRAINTS)
            if problem is not None:
                print(f"error: {problem}. Regenerate it with `{COMMAND}`.", file=sys.stderr)
                return 1
            print(f"{_shown(CONSTRAINTS)} is current with {_shown(PYPROJECT)}.")
            return 0
        write(PYPROJECT, CONSTRAINTS)
    except (OSError, tomllib.TOMLDecodeError, UsageError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"Wrote {_shown(CONSTRAINTS)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
