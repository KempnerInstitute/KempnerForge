#!/usr/bin/env python3
"""A text-model training run assembled from the pieces ``run_training`` builds.

``scripts/train.py`` hands a job to ``run_training`` (``kempnerforge/training/entry.py``),
which builds each phase of the run in a fixed order. This script builds the same run
itself, phase by phase and in that order, as a starting point for an experiment that has
to own one of the phases. The order is not evident from the pieces, and most mistakes in
it do not crash, so each phase's docstring says what has to come before it and why, and
names the function it mirrors. The README lists the constraints.

It trains a text model on the ``[data]`` source of the config, saves checkpoints and
resumes from the newest one in ``checkpoint.dir``, runs the evaluation and the profiler
the config turns on, and on ``SIGTERM`` or ``SIGUSR1`` saves an emergency checkpoint and
stops cleanly. A VLM config is refused: it needs steps that ``run_training`` adds for it
and this script leaves out.

Usage:
    # One CPU process, on a shard of random tokens (see the README)
    uv run python examples/assembled_run/train.py \
        examples/assembled_run/configs/tiny_cpu.toml --data.dataset_path=<token dir>

    # Multi-GPU (single node, via torchrun)
    uv run torchrun --nproc_per_node=4 examples/assembled_run/train.py <config.toml>
"""

from __future__ import annotations

import sys
from typing import Any

import torch

from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.config.job import JobConfig
from kempnerforge.config.loader import load_config
from kempnerforge.distributed.parallel import autocast_dtype
from kempnerforge.distributed.setup import destroy_distributed
from kempnerforge.metrics.tracker import MetricsTracker
from kempnerforge.profiling.profiler import build_profiler
from kempnerforge.resilience.health import NaNDetector
from kempnerforge.resilience.signal_handler import ShutdownHandler, resolve_shutdown_timeouts
from kempnerforge.training.data_pipeline import (
    DataPipeline,
    PhaseState,
    build_data_pipeline,
    build_eval_dataloader,
    build_phase_state,
    check_phase_weights,
)
from kempnerforge.training.entry import (
    build_checkpoint_manager,
    build_model,
    check_resume_path,
    restore_checkpoint,
)
from kempnerforge.training.hooks import HookRunner
from kempnerforge.training.loop import LossFn, TrainingSession, run_training_loop, select_step_fn
from kempnerforge.training.loss import build_loss_fn
from kempnerforge.training.optimizer import build_optimizer
from kempnerforge.training.runtime import PipelineBundle, RuntimeContext, setup_distributed
from kempnerforge.training.scheduler import build_scheduler


def start_runtime(config: JobConfig) -> RuntimeContext:
    """Validate the config for the world size, start the process group and seed the RNGs.

    Calls ``setup_distributed``, the first thing ``run_training`` builds: the config is
    checked for this world size before any rank joins the process group, so a config error
    stops every rank alike, and every later phase builds on the device and mesh this returns,
    the model's initial weights drawn from the RNGs seeded with ``train.seed``. With
    ``train.global_batch_size`` set, ``train.grad_accum_steps`` is derived from the mesh's
    data-parallel size here, before any phase reads it, and ``run_training_loop`` refuses a
    run in which it was not. One process runs on CPU on a machine without a GPU; several
    processes need a GPU each.
    """
    return setup_distributed(config)


def build_model_and_loss(
    config: JobConfig, runtime: RuntimeContext
) -> tuple[LossFn, torch.nn.Module, PipelineBundle | None, torch.dtype | None]:
    """The loss, the model with its parallelism applied, its pipeline and its autocast dtype.

    Mirrors ``run_training``:

    - ``build_loss_fn`` before ``build_model``: with ``distributed.pp > 1``, ``build_model``
      builds this rank's pipeline stage with its schedule, and the schedule computes the
      loss itself.
    - ``autocast_dtype`` after ``build_model``: with ``train.fp32_master_weights``, an
      FSDP2 wrap casts the fp32 master weights to the compute dtype, and where there is no
      wrap (one process, a pp-only mesh) forward passes run under ``torch.autocast``
      instead. Only the built model shows which.
    """
    loss_fn = build_loss_fn(config.train)
    model, pipeline = build_model(config, runtime, loss_fn)
    amp_dtype = autocast_dtype(model, config.train.master_dtype, config.train.param_dtype)
    return loss_fn, model, pipeline, amp_dtype


def build_optimizer_and_scheduler(
    config: JobConfig, model: torch.nn.Module
) -> tuple[torch.optim.Optimizer, Any]:
    """The optimizer over the built model's parameters, and the LR scheduler over it.

    Mirrors ``run_training``:

    - ``build_optimizer`` after ``build_model``: the optimizer holds the parameters the
      parallel wrap leaves on the model, and FSDP2 replaces each parameter with a sharded
      ``DTensor``, so an optimizer built before the wrap would step tensors the model no
      longer uses.
    - ``build_scheduler`` after ``build_optimizer``: it wraps the optimizer and sets the
      learning rate of each of its param groups.
    """
    optimizer = build_optimizer(model, config.optimizer)
    scheduler = build_scheduler(optimizer, config.scheduler, max_steps=config.train.max_steps)
    return optimizer, scheduler


def resume(
    config: JobConfig,
    runtime: RuntimeContext,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    pipeline: PipelineBundle | None,
) -> tuple[CheckpointManager, int, int]:
    """The checkpoint manager, and the ``(step, tokens_seen)`` the run starts from.

    Mirrors ``run_training``'s ``build_checkpoint_manager``, ``check_resume_path``,
    ``claim_dir`` and ``restore_checkpoint``:

    - The manager after the model and the optimizer: it holds both, and saves and loads
      their state. Every rank builds it, since it creates a gloo group over every rank.
    - ``check_resume_path`` before ``claim_dir``: a ``checkpoint.resume_path`` that cannot
      start the run is refused on every rank, as far as the paths tell without a load, before
      the claim creates and writes to ``checkpoint.dir``, so a refused start writes nothing.
      Every rank calls it.
    - ``claim_dir`` before the restore and before any save: it makes this run the owner of
      ``checkpoint.dir``, so two live runs never overwrite, prune or resume each other's
      checkpoints. Every rank calls it. A claim that raises after rank 0 holds it, as when
      the sweep of killed saves' temp files or the ranks' agreement fails, releases it, as
      a restore that raises does.
    - ``restore_checkpoint`` after the scheduler, whose state it restores along with the
      model's, the optimizer's and the RNGs', and after the model is built in full: the load
      compares the checkpoint's tensors with the model's and refuses one that does not fit,
      before it reads any of them. It returns the step the loop starts from (0 when there is
      nothing to resume), and an auto-resume writes the tracking run ids the checkpoint
      saved into ``config.metrics``. A restore that raises, as on a refusal only the load can
      make, such as another global batch, releases the claim, since the run has saved
      nothing.
    - The loader does not exist yet, so the load cannot hand the saved data position to it.
      The manager keeps the position until ``apply_dataloader_state``, which ``build_data``
      calls once the loader is built.
    """
    ckpt_mgr = build_checkpoint_manager(config, runtime, model, optimizer, pipeline)
    check_resume_path(config)
    try:
        ckpt_mgr.claim_dir()
        step, tokens_seen = restore_checkpoint(config, model, scheduler, ckpt_mgr)
    except BaseException:
        ckpt_mgr.release_dir()
        raise
    return ckpt_mgr, step, tokens_seen


def start_tracking(config: JobConfig, tracker: MetricsTracker, ckpt_mgr: CheckpointManager) -> None:
    """Start the tracker's logging backends and hand the tracker to the checkpoint manager.

    Mirrors ``run_training``, which starts them right after ``restore_checkpoint``:

    - After the restore: an auto-resume writes the WandB and MLflow run ids the checkpoint
      saved into ``config.metrics``, and the backends started here continue those runs.
    - Before the first save: each checkpoint's ``metadata.json`` records the runs
      ``tracking_entries`` reports, and the tracker registers each committed checkpoint
      with its backends.
    """
    tracker.init_backends(config)
    ckpt_mgr.set_tracking_source(tracker.tracking_entries)
    ckpt_mgr.set_checkpoint_registrar(tracker)


def build_data(
    config: JobConfig, runtime: RuntimeContext, ckpt_mgr: CheckpointManager, step: int
) -> tuple[DataPipeline, Any | None, PhaseState]:
    """The training data at the restored position, the eval loader, and the active phases.

    Mirrors ``run_training``, which builds the data after the model, so that a VLM run can
    read its ``tokens_per_image`` off the built model, and after the restore:

    - ``CheckpointManager.agree`` on the build before ``apply_dataloader_state``: every rank
      reports whether ``build_data_pipeline`` built its data, with a sampler that takes every
      data phase's weights (``check_phase_weights``), before any rank goes on. A rank whose
      build failed raises its own error, and every other rank a ``RuntimeError`` naming it.
      Leave it out and a build that fails on one rank stops that rank alone: the others go
      on into collectives it never joins, such as the training loop's first, which holds
      them until the process-group timeout, ``distributed.nccl_timeout_sec`` (1800 s by
      default), or the launcher's kill. On a resume, ``apply_dataloader_state``'s check of
      the position can fail on them first, with a lost-connection error that does not say
      what failed.
    - ``apply_dataloader_state`` after the restore and the agreement on the build, before
      the loop draws a batch from the loader. The restore ran before the loader existed, so
      the load kept the saved data position rather than applying it, and this call applies
      it; called before the restore, it would find nothing to apply, and the loop would
      raise as if it were left out. Left out, the model, optimizer and scheduler would
      resume while the loader started again at its first sample, so the run would train
      on batches it has already seen: ``run_training_loop`` raises a ``RuntimeError``
      that names this call before its first step instead. Every rank calls it, since the
      ranks check the position together before any of them applies it.
    - ``build_phase_state`` after the restore and the data: it applies each data phase whose
      ``start_step`` is at or before the restored ``step``, so the run starts in the phase
      it stopped in, at that phase's ``lr_scale`` and, on a mixture, with that phase's
      weights on the pipeline's sampler.

    ``build_data_pipeline`` shards the data by ``get_dp_info(runtime.device_mesh)``. A
    builder of your own in its place must return that ``dp_rank`` and ``dp_size``, which
    ``run_training`` checks of a ``data_fn``: the loop scales its token counts by them.
    """
    data: DataPipeline | None = None
    error: Exception | None = None
    try:
        data = build_data_pipeline(config, runtime)
        check_phase_weights(config, data)
    except Exception as exc:
        error = exc
    ckpt_mgr.agree(error, "Data pipeline build")
    assert data is not None
    ckpt_mgr.apply_dataloader_state(data.dataloader)
    eval_dataloader = build_eval_dataloader(config, runtime)
    phases = build_phase_state(config, data, step)
    return data, eval_dataloader, phases


def train(config: JobConfig, hooks: HookRunner | None = None) -> tuple[int, int]:
    """Build the run phase by phase, train it, and tear it down, as ``run_training`` does.

    Returns the ``(step, tokens_seen)`` the training loop ended at. ``hooks`` are the
    training hooks the loop runs, as ``run_training`` takes them.

    Mirrors ``run_training``, in its order:

    - The forced-exit timeouts are resolved before the process group starts, so a
      malformed ``KEMPNERFORGE_SHUTDOWN_LEAD_SEC`` stops the run before any rank joins it.
    - The shutdown handler is registered before the first build phase, so a ``SIGTERM`` or
      ``SIGUSR1`` that arrives while the model builds or a checkpoint loads does not kill
      the process: the loop saves the emergency checkpoint at its first step boundary. The
      handler stays registered, its forced-exit timer armed, until the process group is
      destroyed, so a second signal cannot cut the emergency checkpoint's flush or the
      teardown short.
    - The metrics tracker is made after the restore (see ``start_tracking``). The NaN
      detector takes the count of NaN steps in a row from the restored checkpoint, so a
      resumed run stops at the step an uninterrupted run stops at, and the session takes
      the count of documents seen from it, so a step body that reports documents counts on
      from where the saved run stopped.
    - Every rank runs the loop: it agrees over its control group whether any rank was
      signaled, so the ranks stop at the same step. The loop never retires the shutdown
      handler; its owner does, last.

    Teardown runs in ``finally``. The tracker closes on every path, since its backends are
    rank-local. The rest runs only once the loop has returned, in this order:
    ``release_dir`` marks the claim on ``checkpoint.dir`` released, ``destroy_distributed``
    destroys the process group, and ``finish`` retires the shutdown handler. Destroying the
    process group is a cooperative teardown that waits on pending work, so while an
    exception unwinds it would meet ranks still inside a collective. A run that raised in its
    loop leaves its claim, which the next run takes over once this process has ended, and
    leaves its handler armed, so the forced-exit timer still bounds its exit. One that raised
    before its loop began has saved nothing, so its claim is released, in ``resume`` when the
    claim or the restore raised, and otherwise first in ``finally``, before the tracker
    closes.
    """
    if config.is_vlm:
        raise ValueError(
            "This example assembles a text-model run. A VLM run needs steps that "
            "run_training adds for it, such as building the optimizer under the freeze "
            "schedule and the data for the model's tokens per image: train it with "
            "run_training."
        )
    timeout_sec, sigterm_timeout_sec = resolve_shutdown_timeouts(config.train.shutdown_timeout_sec)
    runtime = start_runtime(config)
    tracker: MetricsTracker | None = None
    ckpt_mgr: CheckpointManager | None = None
    shutdown_handler = ShutdownHandler(
        timeout_sec=timeout_sec, sigterm_timeout_sec=sigterm_timeout_sec
    )
    finished = False
    looping = False
    try:
        shutdown_handler.register()
        nan_detector = NaNDetector(
            action=config.train.nan_action, max_consecutive=config.train.nan_max_consecutive
        )

        loss_fn, model, pipeline, amp_dtype = build_model_and_loss(config, runtime)
        optimizer, scheduler = build_optimizer_and_scheduler(config, model)
        ckpt_mgr, step, tokens_seen = resume(config, runtime, model, optimizer, scheduler, pipeline)

        tracker = MetricsTracker(config, num_gpus=runtime.world_size)
        start_tracking(config, tracker, ckpt_mgr)
        profiler = build_profiler(config.profiling, rank=runtime.rank)

        data, eval_dataloader, phases = build_data(config, runtime, ckpt_mgr, step)
        nan_detector.state.consecutive_nans = ckpt_mgr.restored_extra.get("consecutive_nans", 0)

        session = TrainingSession(
            config=config,
            runtime=runtime,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            step_fn=select_step_fn(config),
            data=data,
            phases=phases,
            checkpointer=ckpt_mgr,
            tracker=tracker,
            hooks=hooks or HookRunner(),
            nan_detector=nan_detector,
            shutdown_handler=shutdown_handler,
            pipeline=pipeline,
            eval_dataloader=eval_dataloader,
            profiler=profiler,
            autocast_dtype=amp_dtype,
            documents_seen=ckpt_mgr.restored_extra.get("documents_seen"),
        )
        looping = True
        ended = run_training_loop(session, step=step, tokens_seen=tokens_seen)
        finished = True
        return ended
    finally:
        if not finished and not looping and ckpt_mgr is not None:
            ckpt_mgr.release_dir()
        if tracker is not None:
            tracker.close()
        if finished:
            try:
                if ckpt_mgr is not None:
                    ckpt_mgr.release_dir()
            finally:
                destroy_distributed()
                shutdown_handler.finish()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: train.py <config.toml> [--section.key=value ...]")
        sys.exit(1)

    config = load_config(sys.argv[1], cli_args=sys.argv[2:])
    train(config)


if __name__ == "__main__":
    main()
