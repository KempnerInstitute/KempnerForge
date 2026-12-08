"""Spawn CPU ranks that join one gloo group, for tests that run real collectives.

The test process holds the rendezvous store open on a port the kernel picked, from before the
spawn until the ranks are joined, so no other process can take that port while the ranks start.
A rank leaves the group only once every rank has finished its part: gloo's connection setup is
asymmetric, so a rank that left early could close a connection another rank has not yet picked
up (pytorch/pytorch#199026). The ranks wait for each other on the store, not with a collective,
so the wait never pairs with a collective another of the rank's threads runs on the group, such
as an async checkpoint save's; leaving still tears the group down, so a block must finish such
collectives before it returns. The wait gives up after a bounded time, naming the ranks still in
their block, and a failure that reaches the test notes them as well. ``run_to_outcomes`` times
one part of the ranks' work from the moment every rank has entered it, so start-up and exit
never count against that part. A rank whose work returns ends with ``exit_rank``, without the
interpreter's shutdown, where gloo's worker threads can abort it; a rank that raises still
reports its error to the test.
"""

from __future__ import annotations

import contextlib
import itertools
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, NoReturn

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

HOST = "127.0.0.1"
STORE_TIMEOUT = timedelta(seconds=300)
LEAVE_TIMEOUT = timedelta(seconds=45)

_joins = itertools.count()
_named_joins: defaultdict[str, itertools.count] = defaultdict(itertools.count)


@contextlib.contextmanager
def held_store(world: int | None = None) -> Iterator[int]:
    """Hold a rendezvous store on a port the kernel picks, for the block; yield the port.

    With ``world``, an error that leaves the block gets a note naming the ranks that joined a
    ``gloo_group`` through this store and had not finished its block.
    """
    store = dist.TCPStore(HOST, 0, is_master=True, wait_for_workers=False, timeout=STORE_TIMEOUT)
    try:
        yield store.port
    except BaseException as error:
        if world is not None:
            _note_unfinished(error, store, world)
        raise
    finally:
        del store


def _unfinished(store: dist.Store, world: int) -> list[int]:
    """The ranks that joined a ``gloo_group`` through ``store`` and have not finished its block."""
    inside = []
    for rank in range(world):
        if store.check([f"joined/{rank}"]):
            join = store.get(f"joined/{rank}").decode()
            if not store.check([f"{join}/finished/{rank}"]):
                inside.append(rank)
    return inside


def _note_unfinished(error: BaseException, store: dist.Store, world: int) -> None:
    """Note on ``error`` the ranks still inside their ``gloo_group`` block, if there are any."""
    with contextlib.suppress(Exception):
        inside = _unfinished(store, world)
        if inside:
            error.add_note(f"ranks {inside} had not finished their gloo_group block")


def _stop(processes: Sequence[BaseProcess], grace_s: float = 5.0) -> None:
    """Terminate the ranks still running, and kill any still alive ``grace_s`` later.

    The kill runs even when the wait for the grace period is itself interrupted.
    """
    try:
        for process in processes:
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic() + grace_s
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
        for process in processes:
            process.join()


def _started(context: mp.ProcessContext | None, before: set[BaseProcess]) -> list[BaseProcess]:
    """The ranks a failed start or wait leaves to stop.

    That is every rank of ``context``, or, when the start was cut short before ``mp.spawn``
    returned one, the child processes started since ``before`` was taken.
    """
    if context is not None:
        return list(context.processes)
    return [p for p in multiprocessing.active_children() if p not in before]


def exit_rank() -> NoReturn:
    """End this spawned rank as finished: exit code 0, without the interpreter's shutdown.

    Gloo's worker threads outlive ``destroy_process_group``, and on Python 3.12 one that releases
    a finished collective while the interpreter shuts down aborts the process with SIGABRT
    (pytorch/pytorch#179238). This saves what a running ``coverage`` measured in the process,
    flushes ``sys.stdout`` and ``sys.stderr``, and leaves with ``os._exit(0)``, so exit handlers
    and finalizers never run, and no thread or child process is joined. Call it only once the
    rank's function has returned without raising, its process groups are destroyed and every
    output the test reads is written and closed. A rank that raises must instead let its error
    reach ``mp.spawn``, which reports it to the test.
    """
    coverage = sys.modules.get("coverage")
    measuring = coverage.Coverage.current() if coverage is not None else None
    if measuring is not None:
        measuring.stop()
        measuring.save()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _run_then_exit(rank: int, fn: Callable[..., Any], *args: Any) -> NoReturn:
    """Run ``fn(rank, *args)`` on a spawned rank, then end it with ``exit_rank``."""
    fn(rank, *args)
    exit_rank()


def spawn(fn: Callable[..., Any], world: int, *args: Any) -> None:
    """Run ``fn(rank, world, port, *args)`` on ``world`` spawned ranks; raise what a rank raised.

    A rank whose ``fn`` returns ends with ``exit_rank``, so ``fn`` must write and close what the
    test reads before it returns. When the start or the wait is interrupted, for example by a
    test timeout, the ranks already started are stopped first. A failure notes the ranks that had
    not finished their ``gloo_group`` block.
    """
    with held_store(world) as port:
        before = set(multiprocessing.active_children())
        context = None
        try:
            context = mp.spawn(
                _run_then_exit, args=(fn, world, port, *args), nprocs=world, join=False
            )
            while not context.join():
                pass
        except BaseException:
            _stop(_started(context, before))
            raise


@contextlib.contextmanager
def gloo_group(
    rank: int, world: int, port: int, timeout: timedelta | None = None, *, name: str | None = None
) -> Iterator[None]:
    """Be ``rank`` of the ``world``-rank gloo group at ``port`` for the block.

    After a block that returns, the rank waits until every rank has finished its block, then
    leaves the group. A block that raises leaves at once. The wait runs no collective, but
    leaving tears the group down, so a block must finish its background collectives, such as
    an async save's, before it returns. ``timeout`` bounds each collective, as in
    ``init_process_group``, and the wait, which otherwise gives up after ``LEAVE_TIMEOUT``; a
    wait that gives up raises naming the ranks still in their block. Each join in a process
    uses keys of its own, so a rank function may join, leave and join again. The keys follow
    the count of the process's joins, so every rank must join the same groups in the same
    order, unless each join gives a ``name``. A named join's keys follow the name and the
    count of the process's joins under that name instead, and leave the other count as it
    was: ranks that sit out a named group still meet the others in the next one, as two ranks
    that save in a group of their own and then resume with two more do, and the ranks that
    joined a name may join it again.
    """
    client = dist.TCPStore(HOST, port, is_master=False, timeout=STORE_TIMEOUT)
    join = f"join{next(_joins)}" if name is None else f"{name}.{next(_named_joins[name])}"
    client.set(f"joined/{rank}", join)
    store = dist.PrefixStore(join, client)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world, timeout=timeout)
    try:
        yield
        store.set(f"finished/{rank}", "")
        _wait_to_leave(store, rank, world, LEAVE_TIMEOUT if timeout is None else timeout)
    finally:
        dist.destroy_process_group()


def _wait_to_leave(store: dist.Store, rank: int, world: int, limit: timedelta) -> None:
    """Wait for every rank to finish its block; past ``limit``, raise naming those that have not."""
    try:
        store.wait([f"finished/{r}" for r in range(world)], limit)
    except dist.DistStoreError:
        inside = [r for r in range(world) if not store.check([f"finished/{r}"])]
        raise TimeoutError(
            f"rank {rank} waited {limit.total_seconds():g}s to leave the group, but ranks "
            f"{inside} had not finished their block"
        ) from None


def mark(out_dir: str | Path, rank: int) -> None:
    """Record that ``rank`` has entered the part of its work that ``run_to_outcomes`` times."""
    Path(out_dir, "reached", f"rank{rank}").touch()


def write_outcome(out_dir: str | Path, rank: int, outcome: str) -> None:
    """Record how the timed part ended on ``rank``."""
    Path(out_dir, "outcome", f"rank{rank}").write_text(outcome)


def wait_for_outcome(out_dir: str | Path, rank: int) -> None:
    """Return once ``rank`` has written its outcome, so this rank acts only after that rank has
    left the timed part."""
    while not Path(out_dir, "outcome", f"rank{rank}").exists():
        time.sleep(0.1)


def _ranks(directory: Path) -> set[int]:
    """The ranks that left a ``rank{N}`` file in ``directory``."""
    return {int(p.name[4:]) for p in directory.iterdir() if p.name.startswith("rank")}


def run_to_outcomes(
    fn: Callable[..., Any],
    world: int,
    args: tuple,
    out_dir: Path,
    *,
    part: str,
    part_s: float,
    start_s: float = 240.0,
    exit_s: float = 60.0,
) -> dict[int, str]:
    """Run ``fn(rank, world, port, *args, out_dir)`` on ``world`` ranks; return each outcome.

    Each rank calls ``mark`` when it enters the timed part and ``write_outcome`` when it leaves
    it, and ends with ``exit_rank`` once ``fn`` returns, as under ``spawn``. ``part_s`` starts
    once every rank has entered, so start-up never counts against it, and a rank still inside
    then fails the test as still in ``part``. The ranks get ``start_s`` from the spawn to enter,
    and ``exit_s`` to exit once every outcome is written, each failing with its own message. The
    ranks are stopped before the test fails, and when the start or the wait is interrupted.
    Under pytest-timeout, give the test a timeout above the three limits and the stop's grace
    period combined, or the test timeout fires before a phase limit can.
    """
    for sub in ("reached", "outcome"):
        (out_dir / sub).mkdir(parents=True)
    everyone = set(range(world))
    with held_store(world) as port:
        before = set(multiprocessing.active_children())
        context = None
        try:
            context = mp.spawn(
                _run_then_exit,
                args=(fn, world, port, *args, str(out_dir)),
                nprocs=world,
                join=False,
            )
            phase, deadline = "start", time.monotonic() + start_s
            while not context.join(timeout=0.5):
                reached, done = _ranks(out_dir / "reached"), _ranks(out_dir / "outcome")
                if phase == "start" and reached == everyone:
                    phase, deadline = "part", time.monotonic() + part_s
                if phase == "part" and done == everyone:
                    phase, deadline = "exit", time.monotonic() + exit_s
                if time.monotonic() < deadline:
                    continue
                if phase == "start":
                    late = sorted(everyone - reached)
                    pytest.fail(
                        f"ranks {late} did not reach {part} within {start_s:.0f}s of the spawn"
                    )
                if phase == "part":
                    inside = sorted(everyone - done)
                    pytest.fail(
                        f"ranks {inside} still in {part} {part_s:.0f}s after every rank entered it"
                    )
                alive = [rank for rank, p in enumerate(context.processes) if p.is_alive()]
                pytest.fail(
                    f"ranks {alive} wrote their outcome but did not exit within {exit_s:.0f}s"
                )
        except BaseException:
            _stop(_started(context, before))
            raise
    done = _ranks(out_dir / "outcome")
    assert done == everyone, f"ranks {sorted(everyone - done)} exited without an outcome"
    return {rank: Path(out_dir, "outcome", f"rank{rank}").read_text() for rank in range(world)}
