"""Check that every declared dependency is installed at exactly its lower bound.

The ``unit-tests (dependency floors)`` CI leg installs with ``uv pip install
--resolution lowest-direct``, which picks the lowest version the other
requirements allow, not the bound ``pyproject.toml`` declares. A bound set
below what they allow therefore installs a newer release, and the leg passes
without ever testing the bound. Run after that install, this script compares
each declared dependency's installed version with its lower bound and names
every one that differs.

It checks ``[project].dependencies``, plus the optional dependencies of each
``--extra`` and the dependency group of each ``--group`` (following
``include-group`` entries). A requirement on the project itself, such as
``kempnerforge[video]`` in a dependency group, stands for the requirements of
the extras it names. A requirement whose environment marker does not hold
here is skipped, one with extras is looked up by its distribution name, and a
local version label such as ``+cu130`` is ignored on either side. A
dependency declared more than once takes the highest of its lower bounds.
Only ``>=``, ``~=`` and ``==`` give a lower bound: an exclusive ``>`` bound,
or ``===``, names no version the install could match exactly.

Exit codes:
    0: every dependency is installed at its lower bound.
    1: a dependency is installed at another version, is not installed, or declares no
       inclusive lower bound.
    2: pyproject.toml cannot be read, holds an invalid requirement, names no such group
       or extra, or has a group that includes itself.

Usage:
    uv run --no-sync python scripts/check_dependency_floors.py --extra video
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, NamedTuple

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
LOWER_BOUND_OPERATORS = frozenset({">=", "~=", "=="})


class UsageError(Exception):
    """pyproject.toml names no such group or extra, or a group includes itself."""


class Result(NamedTuple):
    """One dependency's check: its name, what was found, and whether it is at its lower bound."""

    name: str
    message: str
    ok: bool


def _group(groups: Mapping[str, Any], name: str, seen: tuple[str, ...] = ()) -> list[str]:
    """One dependency group's requirement strings, with its ``include-group`` entries expanded."""
    by_name = {canonicalize_name(key): key for key in groups}
    key = by_name.get(canonicalize_name(name))
    if key is None:
        raise UsageError(f"pyproject.toml has no dependency group {name!r}")
    if key in seen:
        raise UsageError(f"dependency group {key!r} includes itself")
    found: list[str] = []
    for entry in groups[key]:
        if isinstance(entry, str):
            found.append(entry)
        else:
            found.extend(_group(groups, entry["include-group"], (*seen, key)))
    return found


def _extra(project: Mapping[str, Any], name: str) -> list[str]:
    """One extra's requirement strings, found by its normalized name."""
    optional = project.get("optional-dependencies", {})
    key = {canonicalize_name(extra): extra for extra in optional}.get(canonicalize_name(name))
    if key is None:
        raise UsageError(f"pyproject.toml has no extra {name!r}")
    return list(optional[key])


def _expand_self_references(
    project: Mapping[str, Any], requirements: Iterable[Requirement], expanded: set[str]
) -> list[Requirement]:
    """The requirements, each one on the project itself replaced by those of its extras.

    A self-reference whose environment marker does not hold here adds nothing, and an
    extra already in ``expanded`` is not read again, so extras that name each other end.
    """
    own = canonicalize_name(project.get("name", ""))
    found: list[Requirement] = []
    for requirement in requirements:
        if not own or canonicalize_name(requirement.name) != own:
            found.append(requirement)
            continue
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        for extra in sorted(map(canonicalize_name, requirement.extras)):
            if extra not in expanded:
                expanded.add(extra)
                nested = [Requirement(text) for text in _extra(project, extra)]
                found.extend(_expand_self_references(project, nested, expanded))
    return found


def declared_requirements(
    pyproject: Mapping[str, Any], groups: Sequence[str] = (), extras: Sequence[str] = ()
) -> list[Requirement]:
    """The runtime dependencies, then those of each named extra and dependency group.

    A requirement on the project itself, such as a group's ``kempnerforge[video]``, is
    replaced by the requirements of the extras it names: it declares no bound of its own.
    """
    project = pyproject.get("project", {})
    found = list(project.get("dependencies", []))
    for extra in extras:
        found.extend(_extra(project, extra))
    for group in groups:
        found.extend(_group(pyproject.get("dependency-groups", {}), group))
    return _expand_self_references(project, [Requirement(text) for text in found], set())


def lower_bound(requirement: Requirement) -> Version | None:
    """The highest inclusive lower bound among the requirement's specifiers, or None.

    The bound drops any local version label, as the installed version does in ``check``.
    """
    bounds = [
        Version(Version(spec.version.removesuffix(".*")).public)
        for spec in requirement.specifier
        if spec.operator in LOWER_BOUND_OPERATORS
    ]
    return max(bounds, default=None)


def floors(requirements: Iterable[Requirement]) -> dict[str, Version | None]:
    """Each dependency's lower bound, keyed by its normalized name.

    Requirements whose environment marker does not hold here are left out. A
    dependency declared more than once takes the highest of its bounds, and one
    that none of its requirements bounds from below maps to None.
    """
    found: dict[str, Version | None] = {}
    for requirement in requirements:
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        name = canonicalize_name(requirement.name)
        bounds = [b for b in (found.get(name), lower_bound(requirement)) if b is not None]
        found[name] = max(bounds, default=None)
    return found


def installed_version(name: str) -> str | None:
    """The installed version of distribution ``name``, or None when it is not installed."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check(
    bounds: Mapping[str, Version | None], installed: Callable[[str], str | None]
) -> list[Result]:
    """Compare each dependency's installed version, without its local label, with its bound."""
    results = []
    for name, bound in sorted(bounds.items()):
        version = installed(name)
        if bound is None:
            message = f"{name}: declares no inclusive lower bound (>=, ~= or ==)"
            results.append(Result(name, message, False))
        elif version is None:
            results.append(Result(name, f"{name}: not installed, lower bound {bound}", False))
        elif Version(Version(version).public) != bound:
            message = f"{name}: installed {version}, lower bound {bound}"
            results.append(Result(name, message, False))
        else:
            results.append(Result(name, f"{name}: installed {version}, at its lower bound", True))
    return results


def main(argv: Sequence[str] | None = None) -> int:
    """Check the declared dependencies, print one line for each, and return the exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "--pyproject", type=Path, default=PYPROJECT, help="the file to read (default: this repo's)"
    )
    parser.add_argument(
        "--group", action="append", default=[], help="also check this dependency group (repeatable)"
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="also check this extra's dependencies (repeatable)",
    )
    args = parser.parse_args(argv)
    try:
        with args.pyproject.open("rb") as handle:
            pyproject = tomllib.load(handle)
        found = floors(declared_requirements(pyproject, args.group, args.extra))
    except (OSError, tomllib.TOMLDecodeError, InvalidRequirement, UsageError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    results = check(found, installed_version)
    for result in results:
        print(result.message)
    failed = [result.name for result in results if not result.ok]
    if failed:
        print(f"Not installed at the declared lower bound ({len(failed)} of {len(results)}):")
        print(", ".join(failed))
        return 1
    print(f"All {len(results)} declared dependencies are installed at their lower bounds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
