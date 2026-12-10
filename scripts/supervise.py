#!/usr/bin/env python3
"""Keep a training run going on a preemptible SLURM partition.

A thin CLI over ``kempnerforge.resilience.supervisor.Supervisor``. Run it on a long-lived CPU
allocation, not a login node. It submits the training job, reads its state with ``sacct``
every ``--poll-interval-sec`` (600 by default, at least 60), and submits it again after a
preemption, a node failure or a stop at its time limit, on fewer nodes while a size waits in
the queue past ``--pending-limit-sec``. Each job resumes from the newest checkpoint through
auto-resume.

Usage:
    uv run python scripts/supervise.py --nodes=8,4,2 \
        scripts/slurm/multinode.sh configs/train/7b.toml \
        --data.dataset_path=<your shards> --train.max_steps=50000 \
        --checkpoint.ignore_rank_state_mismatch=true

Arguments after the config that the supervisor does not take are config overrides, passed to
every job. Exits 0 when the newest checkpoint reaches train.max_steps, 1 when the supervisor
stops otherwise, and 2 on a bad argument.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from types import FrameType

from kempnerforge.resilience.supervisor import DEFAULT_POLL_INTERVAL_SEC, Supervisor

logger = logging.getLogger("kempnerforge.supervise")


def _node_counts(text: str) -> list[int]:
    """``8,4,2`` as ``[8, 4, 2]``."""
    try:
        return [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected node counts such as 8,4,2, got {text!r}"
        ) from None


def _exit_on_signal(signum: int, frame: FrameType | None) -> None:
    """Turn the first SIGTERM into ``SystemExit`` and ignore the rest.

    In a batch job SLURM signals ``uv run`` as well as the supervisor, and ``uv run`` passes its
    copy on; a second ``SystemExit`` would cut short the message naming the job left behind.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def build_parser() -> argparse.ArgumentParser:
    """The command line of the supervisor."""
    parser = argparse.ArgumentParser(
        description="Submit a training job and submit it again after a preemption, a node "
        "failure or a stop at its time limit, on fewer nodes while the queue is full.",
        epilog="Arguments after CONFIG that the supervisor does not take are config overrides, "
        "passed to every job.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "script", help="batch script that takes a config and overrides, like multinode.sh"
    )
    parser.add_argument("config", help="training config (TOML)")
    parser.add_argument(
        "--nodes",
        type=_node_counts,
        required=True,
        help="node counts to ask for, largest first, such as 8,4,2",
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=10,
        help="resubmissions after a preemption, a node failure or a stop at the time limit "
        "(default 10)",
    )
    parser.add_argument(
        "--pending-limit-sec",
        type=float,
        default=3600.0,
        help="seconds a job may wait in the queue before the next smaller size (default 3600)",
    )
    parser.add_argument(
        "--poll-interval-sec",
        type=float,
        default=DEFAULT_POLL_INTERVAL_SEC,
        help=f"seconds between reads of the job's state, at least 60 "
        f"(default {DEFAULT_POLL_INTERVAL_SEC:g})",
    )
    parser.add_argument(
        "--sbatch-arg",
        action="append",
        default=[],
        dest="sbatch_args",
        metavar="ARG",
        help="an sbatch option for every job, such as --sbatch-arg=--partition=<name>; repeat it",
    )
    parser.add_argument("--job-id", help="a running job to watch first instead of submitting one")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, overrides = parser.parse_known_args(argv)
    try:
        supervisor = Supervisor(
            args.script,
            args.config,
            overrides,
            args.nodes,
            max_restarts=args.max_restarts,
            pending_limit_sec=args.pending_limit_sec,
            poll_interval_sec=args.poll_interval_sec,
            sbatch_args=args.sbatch_args,
            job_id=args.job_id,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    previous = signal.signal(signal.SIGTERM, _exit_on_signal)
    try:
        result = supervisor.run()
    except (KeyboardInterrupt, SystemExit):
        if supervisor.job_id is not None:
            logger.warning(
                f"Supervisor stopped; job {supervisor.job_id} is left as it is. To watch it "
                f"again, start the supervisor with --job-id={supervisor.job_id}"
            )
        raise
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    return 0 if result.finished else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(main())
