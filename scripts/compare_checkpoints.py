#!/usr/bin/env python3
"""Compare two KempnerForge checkpoints entry by entry, however they were sharded.

A thin CLI over ``kempnerforge.checkpoint.compare``. It reads two checkpoint step directories
in one CPU process, without a distributed launch, one tensor at a time, and compares every
model tensor and optimizer entry by name, shape, dtype and value (bitwise unless ``--atol`` or
``--rtol`` is given), the train state (step, tokens seen, scheduler state, data position and
the run's other records) and ``metadata.json``. A checkpoint saved on 2 ranks compares with one
saved on 4. It prints each difference with its key, and the largest absolute difference of a
tensor, then a summary.

Usage:
    uv run python scripts/compare_checkpoints.py A B [--atol X] [--rtol Y] [--json]
    uv run python scripts/compare_checkpoints.py --digest A > a_digest.json
    uv run python scripts/compare_checkpoints.py a_digest.json B

A and B are checkpoint step directories (``step_N``, or a link to one such as ``latest``), or
a digest that ``--digest`` wrote, which records a checkpoint once to compare it later. Exits 0
when they match, 1 when anything differs, and 2 when it cannot compare them: on a usage error,
such as a path that is not a checkpoint, and on an error reading a checkpoint, such as a lost
shard file, which it prints. Reading a checkpoint unpickles parts of it, as a load does:
compare only checkpoints you trust.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import torch.distributed.checkpoint as dcp

from kempnerforge.checkpoint.compare import (
    CheckpointCompareError,
    compare_checkpoints,
    digest_checkpoint,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compare_checkpoints.py",
        description=(
            "Compare two checkpoint step directories, or a digest and a checkpoint, entry by "
            "entry. Exits 0 when they match, 1 when anything differs, 2 on a usage error or "
            "an error reading a checkpoint."
        ),
    )
    parser.add_argument("a", help="a checkpoint step directory, or a digest --digest wrote")
    parser.add_argument(
        "b", nargs="?", help="the checkpoint, or digest, to compare with A; omitted with --digest"
    )
    parser.add_argument(
        "--atol",
        type=float,
        help="absolute tolerance for tensor values; without a tolerance, they compare bitwise",
    )
    parser.add_argument("--rtol", type=float, help="relative tolerance for tensor values")
    parser.add_argument("--json", action="store_true", help="print the comparison as JSON")
    parser.add_argument(
        "--digest",
        action="store_true",
        help="print a JSON digest of checkpoint A, to compare later in place of A",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the comparison or the digest; return the exit code.

    An error that stops the comparison, such as a shard file that cannot be read, returns 2
    with the error on stderr: exit 1 is the verdict that the checkpoints differ. DCP raises
    its read errors as ``CheckpointException``, which derives from ``BaseException``.
    """
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = _parser()
    args = parser.parse_args(argv)
    if args.digest and (args.b is not None or args.atol is not None or args.rtol is not None):
        parser.error("--digest takes one checkpoint and no tolerance")
    if not args.digest and args.b is None:
        parser.error("give two checkpoints to compare, or one with --digest")
    try:
        if args.digest:
            print(json.dumps(digest_checkpoint(args.a), indent=1, sort_keys=True))
            return 0
        result = compare_checkpoints(args.a, args.b, atol=args.atol, rtol=args.rtol)
    except CheckpointCompareError as error:
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        return 2
    except (Exception, dcp.CheckpointException) as error:
        print(f"{parser.prog}: error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_json(), indent=1) if args.json else result.report())
    return 0 if result.match else 1


if __name__ == "__main__":
    sys.exit(main())
