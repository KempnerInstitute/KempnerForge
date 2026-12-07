"""Evaluation tasks read from a TOML file.

Each ``[[tasks]]`` table is one task: its name, the reader of its split with
that reader's arguments, the scorer of its answers and the cap on a decoded
answer::

    [[tasks]]
    name = "docvqa"
    reader = "docvqa"
    scorer = "anls"
    max_new_tokens = 50

    [tasks.reader_args]
    annotation_file = "path-to-docvqa-annotations"
    image_root = "path-to-docvqa-images"

When the file loads, and before a reader opens anything, each task's
``reader_args`` is checked against the signature of the reader's factory: every
name must be a parameter that can be given by keyword, every required parameter
must be present, a required parameter that can only be given by position makes
the task unloadable, and a value must be of the TOML type of a parameter
annotated ``str``, ``Path``, ``bool``, ``int`` or ``float`` (alone or with
``None``). Nothing else is judged there: a parameter with another or an
unresolvable annotation, a nested value, and every limit on a value are left to
the reader, which checks them itself when ``build_reader`` constructs it. A
relative path given to a parameter annotated ``Path`` is taken from the
directory of the task file, so a task file reads the same data from any working
directory.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import re
import tomllib
import types
from collections.abc import Callable, Collection, Mapping
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from types import MappingProxyType, UnionType
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin, get_type_hints

from image_text.testbed import aokvqa, chartqa, coco_captions, docvqa, textvqa, vqav2

from .readers import gsm8k, mathvista, mmlu, pixmo_count_eval, pixmo_points_eval
from .realworldqa import realworldqa
from .scorers import SCORERS

if TYPE_CHECKING:
    from image_text.render import DocumentSource

READERS: dict[str, Callable[..., DocumentSource]] = {
    "aokvqa": aokvqa,
    "chartqa": chartqa,
    "coco_captions": coco_captions,
    "docvqa": docvqa,
    "gsm8k": gsm8k,
    "mathvista": mathvista,
    "mmlu": mmlu,
    "pixmo_count_eval": pixmo_count_eval,
    "pixmo_points_eval": pixmo_points_eval,
    "textvqa": textvqa,
    "vqav2": vqav2,
    "realworldqa": realworldqa,
}

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_TOML_VALUES: dict[Any, tuple[str, tuple[type, ...]]] = {
    str: ("a string", (str,)),
    Path: ("a string", (str,)),
    bool: ("a boolean", (bool,)),
    int: ("an integer", (int,)),
    float: ("a number", (int, float)),
}


def _members(hint: Any) -> tuple[Any, ...]:
    """The types a union ``hint`` joins, or ``hint`` alone."""
    return get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)


def _judged(hint: Any) -> list[Any] | None:
    """The types of ``hint`` a TOML value can be checked against, or ``None`` when one cannot be."""
    judged = [member for member in _members(hint) if member is not type(None)]
    return judged if judged and all(member in _TOML_VALUES for member in judged) else None


def _check_choice(task: str, key: str, value: Any, options: Collection[str]) -> None:
    if not isinstance(value, str) or value not in options:
        raise ValueError(
            f"task {task!r}: unknown {key} {value!r}; expected one of {sorted(options)}"
        )


def _annotation(factory: Any, parameter: inspect.Parameter) -> Any:
    """The annotation of ``parameter`` with a string resolved, or ``None`` when it cannot be."""
    annotation = parameter.annotation
    if annotation is parameter.empty:
        return None
    target = factory
    while isinstance(target, functools.partial):
        target = target.func
    if inspect.isclass(target):
        target = target.__init__
    elif not inspect.isroutine(target):
        target = type(target).__call__
    try:
        holder = types.SimpleNamespace(__annotations__={parameter.name: annotation})
        namespace = getattr(inspect.unwrap(target), "__globals__", {})
        return get_type_hints(holder, globalns=namespace)[parameter.name]
    except Exception:
        return None


def _check_reader_args(task: str, reader: str, args: Mapping[str, Any]) -> None:
    """Refuses ``args`` the factory of ``reader`` does not take, lacks or cannot use."""
    factory = READERS[reader]
    every = inspect.signature(factory).parameters
    unreachable = [
        name
        for name, parameter in every.items()
        if parameter.kind is parameter.POSITIONAL_ONLY and parameter.default is parameter.empty
    ]
    if unreachable:
        raise ValueError(
            f"task {task!r}: reader {reader!r} has required parameters {unreachable} "
            "that cannot be given by keyword"
        )
    parameters = {
        name: parameter
        for name, parameter in every.items()
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }
    unknown = sorted(set(args) - set(parameters))
    if unknown:
        raise ValueError(
            f"task {task!r}: reader {reader!r} takes no {unknown}; "
            f"expected some of {sorted(parameters)}"
        )
    missing = [
        name
        for name, parameter in parameters.items()
        if parameter.default is parameter.empty and name not in args
    ]
    if missing:
        raise ValueError(
            f"task {task!r}: reader {reader!r} needs {missing} in reader_args; "
            f"it takes {sorted(parameters)}"
        )
    for key, value in args.items():
        judged = _judged(_annotation(factory, parameters[key]))
        if judged is not None and not any(type(value) in _TOML_VALUES[m][1] for m in judged):
            expected = " or ".join(dict.fromkeys(_TOML_VALUES[m][0] for m in judged))
            raise ValueError(f"task {task!r}: reader_args.{key} must be {expected}, got {value!r}")


@dataclass(frozen=True)
class EvalTask:
    """One evaluation task.

    ``reader`` names a factory of ``READERS`` and ``reader_args`` holds its keyword
    arguments; ``scorer`` names an entry of ``SCORERS``; ``max_new_tokens`` caps a
    decoded answer. A task is refused with ``ValueError`` when its name is not
    letters, digits, ``.``, ``_`` and ``-`` after a leading letter or digit, when
    it names an unknown reader or scorer, when the cap is not an integer of at
    least 1, or when ``reader_args`` holds an argument the reader does not take,
    lacks a required one, gives a ``str``, ``Path``, ``bool``, ``int`` or ``float``
    parameter a value of another TOML type, or the reader has a required parameter
    that cannot be given by keyword. Values of any other annotation and every limit
    on a value (a count of at least 1, say) are not judged here: the reader checks
    them when ``build_reader`` constructs it. ``reader_args`` is held as a
    read-only copy.
    """

    name: str
    reader: str
    scorer: str
    max_new_tokens: int
    reader_args: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or _NAME.fullmatch(self.name) is None:
            raise ValueError(
                "a task name starts with a letter or digit and continues with letters, "
                f"digits, '.', '_' or '-'; got {self.name!r}"
            )
        _check_choice(self.name, "reader", self.reader, READERS)
        _check_choice(self.name, "scorer", self.scorer, SCORERS)
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError(
                f"task {self.name!r}: max_new_tokens must be an integer of at least 1, "
                f"got {self.max_new_tokens!r}"
            )
        if not isinstance(self.reader_args, Mapping):
            raise ValueError(
                f"task {self.name!r}: reader_args must be a table of the reader's arguments, "
                f"got {self.reader_args!r}"
            )
        _check_reader_args(self.name, self.reader, self.reader_args)
        object.__setattr__(self, "reader_args", MappingProxyType(dict(self.reader_args)))


_TASK_KEYS = tuple(f.name for f in fields(EvalTask))
_REQUIRED_TASK_KEYS = tuple(
    f.name for f in fields(EvalTask) if f.default is MISSING and f.default_factory is MISSING
)


def _check_keys(
    where: str, table: Mapping[str, Any], allowed: Collection[str], required: Collection[str]
) -> None:
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; expected some of {sorted(allowed)}")
    missing = sorted(set(required) - set(table))
    if missing:
        raise ValueError(f"{where}: missing keys {missing}; expected {sorted(allowed)}")


def _tasks(document: Mapping[str, Any]) -> tuple[EvalTask, ...]:
    _check_keys("the task file", document, ("tasks",), ("tasks",))
    tables = document["tasks"]
    if (
        not isinstance(tables, list)
        or not tables
        or not all(isinstance(table, dict) for table in tables)
    ):
        raise ValueError("tasks must be one or more [[tasks]] tables")
    tasks = []
    for index, table in enumerate(tables):
        _check_keys(f"tasks[{index}]", table, _TASK_KEYS, _REQUIRED_TASK_KEYS)
        tasks.append(EvalTask(**table))
    names = [task.name for task in tasks]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"task names must be unique; repeated: {repeated}")
    return tuple(tasks)


def _anchored(task: EvalTask, base: Path) -> EvalTask:
    """``task`` with each relative path its reader takes as a ``Path`` joined to ``base``."""
    factory = READERS[task.reader]
    parameters = inspect.signature(factory).parameters

    def anchored(key: str, value: Any) -> Any:
        takes_path = Path in _members(_annotation(factory, parameters[key]))
        if takes_path and isinstance(value, str) and not Path(value).is_absolute():
            return str(base / value)
        return value

    args = {key: anchored(key, value) for key, value in task.reader_args.items()}
    return dataclasses.replace(task, reader_args=args)


def load_tasks(path: str | Path) -> tuple[EvalTask, ...]:
    """The tasks of the TOML file at ``path``, in file order.

    The file holds only ``[[tasks]]`` tables, each with the keys ``name``,
    ``reader``, ``scorer`` and ``max_new_tokens`` and, for the reader's arguments,
    ``reader_args``. A relative path given to a reader parameter annotated
    ``Path`` (alone or in a union, as the ``annotation_file`` and ``image_root`` of
    the testbed readers are) is joined to the directory of the file, its symbolic
    links resolved, and held as an absolute path string; an absolute path and
    every other value are kept as written. Invalid TOML, an unknown or missing
    key, a task ``EvalTask`` refuses or a name used twice raises ``ValueError``
    that names the file and what is accepted.
    """
    try:
        with open(path, "rb") as f:
            document = tomllib.load(f)
        base = Path(path).resolve().parent
        return tuple(_anchored(task, base) for task in _tasks(document))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def build_reader(task: EvalTask) -> DocumentSource:
    """The reader of ``task``'s split, built by its factory from ``reader_args``."""
    return READERS[task.reader](**task.reader_args)
