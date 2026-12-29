"""Library entry point for a KempnerForge training job.

``scripts/train.py`` is a thin CLI wrapper over :func:`run_training`: it
parses argv, loads the config, and calls in. Each phase below is a
separate function so an experiment can reuse the scaffold — or swap one
phase — without editing the shared script.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

import torch
import torch.distributed as dist

from kempnerforge.checkpoint.layout import TRAIN_STATE_FILE, _incomplete_reason
from kempnerforge.checkpoint.manager import CheckpointManager, _metadata_outcome, _recorded_step
from kempnerforge.config.checkpoint import is_weights_only
from kempnerforge.config.job import JobConfig
from kempnerforge.config.vlm import MoTConfig, VLMConfig
from kempnerforge.distributed.parallel import (
    apply_ac,
    apply_float8,
    apply_fsdp2,
    autocast_dtype,
    build_parallel_model,
    default_mp_policy,
)
from kempnerforge.distributed.setup import destroy_distributed, reseed_for_resumed_step
from kempnerforge.distributed.tensor_parallel import apply_tensor_parallel
from kempnerforge.distributed.utils import agree_across_ranks, get_dp_info
from kempnerforge.metrics.logger import get_logger
from kempnerforge.metrics.tracker import MetricsTracker
from kempnerforge.model.masking import use_dynamic_flex_shapes
from kempnerforge.model.mot import mot_warm_start_from_text_stack
from kempnerforge.model.transformer import Transformer
from kempnerforge.model.vlm import inner_transformer, packed_tokens_per_image
from kempnerforge.profiling.profiler import build_profiler
from kempnerforge.resilience.elastic import resolve_resume_path
from kempnerforge.resilience.health import NaNDetector
from kempnerforge.resilience.signal_handler import ShutdownHandler, resolve_shutdown_timeouts
from kempnerforge.training.data_pipeline import (
    DataFn,
    DataPipeline,
    build_data_pipeline,
    build_eval_dataloader,
    build_phase_state,
    check_phase_weights,
)
from kempnerforge.training.freeze import (
    apply_freeze_specs,
    effective_freeze,
    freeze_meta_at_step,
    trainable_for_the_run,
)
from kempnerforge.training.hooks import HookRunner
from kempnerforge.training.loop import (
    LossFn,
    StepFn,
    TrainingSession,
    run_training_loop,
    select_step_fn,
)
from kempnerforge.training.loss import build_loss_fn
from kempnerforge.training.optimizer import build_optimizer
from kempnerforge.training.runtime import PipelineBundle, RuntimeContext, setup_distributed
from kempnerforge.training.scheduler import build_scheduler

logger = get_logger(__name__)


def build_model(
    config: JobConfig, runtime: RuntimeContext, loss_fn: LossFn
) -> tuple[torch.nn.Module, PipelineBundle | None]:
    """Build the model with the full parallelism stack applied.

    With ``distributed.pp > 1`` this builds this rank's pipeline stage plus
    its schedule (which is why ``loss_fn`` is needed here); otherwise it
    delegates to ``build_parallel_model`` and returns no pipeline. A stage
    is wrapped with FSDP2's ``reshard_after_forward=False``: the schedule
    sends every microbatch of a step through it, and its parameters stay
    gathered after each forward, so the next forward or backward through it
    does not all-gather them again. With ``train.compile_model`` the stage is
    compiled in place (``Module.compile``) rather than wrapped, so the schedule
    still holds the FSDP2 module and runs it as it does an eager stage: it
    reshards the stage once per step, after the last microbatch's backward, and
    reduce-scatters its gradients then, or after every microbatch's backward
    with ``train.grad_reduce_dtype = "bf16"``.

    Every rank agrees on its stage's build before any goes on (``agree_across_ranks``):
    one all-reduce over the default process group, of a flag per rank on ``runtime.device``,
    in every pipeline build, with or without FP8. A build without pipeline stages runs no
    such collective. A stage whose build raises, such as one ``apply_float8`` refuses
    because it would convert no Linear, raises its error on its own ranks and a
    ``RuntimeError`` naming them on every other rank, which would otherwise wait for it in
    the schedule; a rank whose build raised also logs its error before the agreement.
    ``JobConfig.validate`` refuses that FP8 geometry before any process group exists. Under
    tensor parallelism the stage is built on the meta device and then given storage on the
    device, and none of those steps communicates; its weights are initialized only after the
    agreement, since on a CUDA mesh DTensor's first random op broadcasts rank 0's RNG state
    over the default process group, which a rank whose build had raised would not join.
    """
    tc = config.train
    device = runtime.device
    device_mesh = runtime.device_mesh
    mp_policy = default_mp_policy(tc.param_dtype, tc.reduce_dtype)

    if config.distributed.pp <= 1:
        vision = config.vision_encoder
        encoder_mp_policy = (
            default_mp_policy(vision.compute_dtype or tc.param_dtype, vision.reduce_dtype)
            if config.is_vlm and vision is not None
            else None
        )
        model = build_parallel_model(
            config.model,
            device,
            device_mesh,
            vision_config=config.vision_encoder,
            adapter_config=config.adapter,
            vlm_config=config.vlm,
            frames_per_clip=config.views_per_sample,
            ac_mode=tc.activation_checkpointing,
            mp_policy=mp_policy,
            encoder_mp_policy=encoder_mp_policy,
            param_dtype=tc.master_dtype,
            compile_model=tc.compile_model,
            fp8=tc.is_fp8,
        )
        return model, None

    from kempnerforge.distributed.pipeline_parallel import (
        build_pipeline_schedule,
        build_pipeline_stage,
        build_stage_module,
        get_pp_rank,
        get_pp_size,
    )

    if device_mesh is None:
        raise RuntimeError("pipeline parallelism requires a device mesh")
    pp_rank = get_pp_rank(device_mesh)
    pp_size = get_pp_size(device_mesh)

    tp_enabled_pp = "tp" in device_mesh.mesh_dim_names  # type: ignore[reportOperatorIssue]
    stage_mod: Transformer | None = None
    error: Exception | None = None
    try:
        if tp_enabled_pp:
            with torch.device("meta"):
                stage_mod = cast("Transformer", build_stage_module(config.model, pp_rank, pp_size))
            if tc.is_fp8:
                apply_float8(stage_mod, tp=device_mesh["tp"].size())
            apply_tensor_parallel(stage_mod, device_mesh)
            apply_ac(stage_mod, tc.activation_checkpointing)
            apply_fsdp2(stage_mod, device_mesh, mp_policy=mp_policy, reshard_after_forward=False)
            stage_mod.to_empty(device=device)
        else:
            stage_mod = cast(
                "Transformer",
                build_stage_module(config.model, pp_rank, pp_size).to(
                    device=device, dtype=tc.master_dtype
                ),
            )
            if tc.is_fp8:
                apply_float8(stage_mod)
            apply_ac(stage_mod, tc.activation_checkpointing)
            apply_fsdp2(stage_mod, device_mesh, mp_policy=mp_policy, reshard_after_forward=False)
    except Exception as exc:
        error = exc
        logger.error(f"Pipeline stage {pp_rank} build failed on this rank: {exc!r}")
    agree_across_ranks(error, "Pipeline stage build", device=device)
    assert stage_mod is not None
    if tp_enabled_pp:
        stage_mod.init_weights_and_freqs()
        stage_mod.to(dtype=tc.master_dtype)

    model: torch.nn.Module = stage_mod
    if tc.compile_model:
        logger.info("Compiling model with torch.compile...")
        model.compile()

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model (PP stage {pp_rank}/{pp_size}): {n_params:,} parameters")

    amp_dtype = autocast_dtype(stage_mod, tc.master_dtype, tc.param_dtype)
    shape_inference_ctx = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    with shape_inference_ctx:
        pp_stage = build_pipeline_stage(
            model,  # type: ignore[arg-type]
            device_mesh,
            device,
            batch_size=tc.batch_size,
            seq_len=tc.seq_len,
            param_dtype=tc.param_dtype if amp_dtype is None else tc.master_dtype,
            reduce_every_microbatch=tc.reduces_every_micro_step,
        )
    pp_schedule = build_pipeline_schedule(
        stage=pp_stage,
        n_microbatches=tc.grad_accum_steps,
        loss_fn=loss_fn,
        schedule=config.distributed.pp_schedule.value,
    )
    return model, PipelineBundle(rank=pp_rank, size=pp_size, schedule=pp_schedule)


def build_checkpoint_manager(
    config: JobConfig,
    runtime: RuntimeContext,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    pipeline: PipelineBundle | None,
) -> CheckpointManager:
    """Create the checkpoint manager, scoping DCP to the PP stage when needed.

    With PP, each stage has different parameters — DCP needs a group scoped
    to ranks within the same PP stage (all non-PP mesh dimensions), and each
    stage saves DCP shards to its own subdirectory to avoid file collisions.
    The manager records the pipeline degree with every save and compares it on
    load. It records each rank's data-parallel coordinates, the partition
    ``build_data_pipeline`` reads, with the per-rank loader/RNG state.
    """
    ckpt_pg = None
    ckpt_pp_rank = None
    ckpt_pp_size = None
    device_mesh = runtime.device_mesh
    if pipeline is not None and device_mesh is not None:
        from kempnerforge.distributed.pipeline_parallel import build_stage_group

        ckpt_pp_rank = pipeline.rank
        ckpt_pp_size = pipeline.size
        ckpt_pg = build_stage_group(device_mesh, config.distributed.nccl_timeout_sec)
    return CheckpointManager(
        config.checkpoint,
        model,
        optimizer,
        process_group=ckpt_pg,
        pp_rank=ckpt_pp_rank,
        pp_size=ckpt_pp_size,
        dp_info=get_dp_info(device_mesh),
        weight_decay_scope=config.optimizer.weight_decay_scope,
        lr_multipliers=config.optimizer.lr_multipliers,
        module_patterns=config.vlm.module_patterns if config.vlm is not None else None,
        group_timeout_sec=config.distributed.nccl_timeout_sec,
    )


def _trainable_for_the_run(
    model: torch.nn.Module, config: JobConfig
) -> contextlib.AbstractContextManager[list[str]]:
    """``trainable_for_the_run`` for a VLM with a freeze schedule; otherwise a context that
    changes nothing and yields no names."""
    if config.vlm is None or not config.vlm.freeze_schedule:
        return contextlib.nullcontext([])
    return trainable_for_the_run(model, config.vlm)


def _mot_text_warm_start(
    vlm_cfg: VLMConfig | None,
    model: torch.nn.Module,
    agree: Callable[[BaseException | None, str], None],
) -> None:
    """Copy the dense block weights of ``mot_warm_start_path`` into a MoT model.

    ``agree`` is the checkpoint manager's rank agreement: every rank reports
    whether it read the source before any rank enters the copy's DTensor
    collectives, so a rank that cannot read the file fails the run on every rank
    instead of leaving the others waiting until the process-group timeout.
    """
    if not isinstance(vlm_cfg, MoTConfig) or not vlm_cfg.mot_warm_start_from_text:
        return
    source = {}
    error = None
    try:
        source = torch.load(vlm_cfg.mot_warm_start_path, map_location="cpu", weights_only=True)
        if isinstance(source, dict) and "model" in source:
            source = source["model"]
    except Exception as exc:
        error = exc
    agree(error, f"MoT warm-start: reading {vlm_cfg.mot_warm_start_path}")
    mot_warm_start_from_text_stack(inner_transformer(model), source)
    logger.info(f"MoT warm-start: copied dense block weights from {vlm_cfg.mot_warm_start_path}")


def _agreed_data_pipeline(
    config: JobConfig,
    runtime: RuntimeContext,
    data_fn: DataFn,
    tokens_per_image: int | None,
    agree: Callable[[BaseException | None, str], None],
) -> DataPipeline:
    """This rank's training data pipeline from ``data_fn``, once every rank has built its own.

    ``agree`` is the checkpoint manager's rank agreement. Every rank reports whether its build
    succeeded with the data-parallel partition ``get_dp_info(runtime.device_mesh)`` gives it
    and a mixture sampler that takes every data phase's weights (``check_phase_weights``)
    before any rank goes on, so no rank is left waiting in the training loop's first
    collective, until the process-group timeout, for a rank whose build failed.

    Raises:
        Exception: On a rank whose ``data_fn`` raised, that error; ``ValueError`` on one whose
            pipeline records another partition or whose sampler refuses a phase's weights.
        RuntimeError: On every other rank, naming the ranks that failed.
    """
    data: DataPipeline | None = None
    error: Exception | None = None
    try:
        data = data_fn(config, runtime, tokens_per_image=tokens_per_image)
        expected = get_dp_info(runtime.device_mesh)
        if (data.dp_rank, data.dp_size) != expected:
            raise ValueError(
                f"data_fn returned dp_rank={data.dp_rank}, dp_size={data.dp_size}, but this "
                f"rank's data-parallel partition is dp_rank={expected[0]}, "
                f"dp_size={expected[1]} (get_dp_info(runtime.device_mesh))"
            )
        check_phase_weights(config, data)
    except Exception as exc:
        error = exc
    agree(error, "Data pipeline build")
    assert data is not None
    return data


def _resume_path_on_rank_zero(checkpoint_dir: str, num_stages: int | None) -> Path | None:
    """``resolve_resume_path`` on rank 0, broadcast to every rank with any error it raised.

    Only rank 0 looks at the checkpoint tree, so every rank resumes the same checkpoint, and a
    rank 0 that cannot read the tree leaves no rank waiting in the broadcast.

    Raises:
        Exception: On rank 0, what resolving the checkpoint raised.
        RuntimeError: On every other rank, naming rank 0's error.
    """
    outcome: list[dict[str, str | None]] = [{"path": None, "error": None}]
    error: Exception | None = None
    if dist.get_rank() == 0:
        try:
            found = resolve_resume_path(checkpoint_dir, num_stages)
            outcome = [{"path": str(found) if found else None, "error": None}]
        except Exception as e:
            error = e
            outcome = [{"path": None, "error": f"{type(e).__name__}: {e}"}]
    dist.broadcast_object_list(outcome, src=0)
    if error is not None:
        raise error
    if outcome[0]["error"] is not None:
        raise RuntimeError(f"Rank 0 could not find the checkpoint to resume: {outcome[0]['error']}")
    return Path(outcome[0]["path"]) if outcome[0]["path"] else None


_STEP_DIR = re.compile(r"step_[0-9]+")


def _step_dir_in(run_dir: Path) -> Path | None:
    """The step directory ``latest`` in ``run_dir`` names, else its newest ``step_N``.

    None when ``run_dir`` holds neither, so it is no run's checkpoint directory.
    """
    latest = run_dir / "latest"
    if latest.exists():
        return latest.resolve()
    steps = [d for d in run_dir.iterdir() if _STEP_DIR.fullmatch(d.name) and d.is_dir()]
    return max(steps, key=lambda d: int(d.name.removeprefix("step_")), default=None)


def _holds_a_checkpoint(run_dir: Path) -> bool:
    """Whether ``run_dir`` is a directory with a ``latest`` link or a ``step_N`` directory, as a
    run's checkpoint directory is once it has saved, whether or not the save completed."""
    return run_dir.is_dir() and _step_dir_in(run_dir) is not None


def _resume_source_refusal(
    config: JobConfig,
    source: Path,
    own_checkpoint: Path | None,
    num_stages: int | None,
    before_claim: bool = False,
) -> str | None:
    """Why ``checkpoint.resume_path``, ``source`` with links followed, cannot start this run.

    None when it can. Run on rank 0 alone, before any state is read. The source and
    ``checkpoint.dir`` must not lie inside one another: retention and the ``latest`` link of
    this run act on ``checkpoint.dir`` alone, which then holds nothing of the source, and a
    checkpoint already in ``checkpoint.dir`` is this run's own, which auto-resume loads. When
    ``checkpoint.dir`` holds a checkpoint (``own_checkpoint``) the run resumes that one, and the
    load checks that it records ``source`` (see ``CheckpointManager.load``'s
    ``resumed_from``). Otherwise ``source`` must be a complete save, by the rule of
    ``is_complete_checkpoint``, with the ``train_state.pt`` an exact resume restores, named by
    its own step directory: not by a run's ``latest`` link, which moves to each new checkpoint
    of that run, nor by the run's directory. Its step, as its ``metadata.json`` records it, must
    be below ``train.max_steps``: a run that starts at or past it trains no step and saves no
    checkpoint. A step the file does not record is not compared.

    ``before_claim`` is for ``check_resume_path``, before the run claims ``checkpoint.dir`` and
    looks up the checkpoint it resumes. It makes the checks past the nesting only while
    ``checkpoint.dir`` holds no ``latest`` link and no ``step_N`` directory
    (``_holds_a_checkpoint``), as on the run's first start; once it holds one, which of them
    the run resumes, if any, is for that lookup to tell, and ``restore_checkpoint`` checks the
    source after the claim.
    """
    ckpt = config.checkpoint
    named = str(ckpt.resume_path)
    setting = f"checkpoint.resume_path = {named!r}"
    run_dir = Path(ckpt.dir).resolve()
    if source == run_dir or run_dir in source.parents:
        return (
            f"{setting} is inside this run's checkpoint.dir = {ckpt.dir!r}, which the run "
            "resumes its own newest checkpoint from and whose older checkpoints its retention "
            "removes. Unset checkpoint.resume_path to resume this run, or set checkpoint.dir "
            f"to a new, empty directory outside it to start a new run from {source}."
        )
    if source in run_dir.parents:
        return (
            f"checkpoint.dir = {ckpt.dir!r} is inside {setting}, so this run would write its "
            f"checkpoints into the one it starts from. Set checkpoint.dir to a new, empty "
            f"directory outside {source}."
        )
    if own_checkpoint is not None or (before_claim and _holds_a_checkpoint(run_dir)):
        return None
    if not source.exists():
        return (
            f"{setting} does not exist. Set it to a complete checkpoint step directory, "
            "such as /runs/<run>/step_<N>."
        )
    if Path(named).name == "latest" and Path(named).is_symlink():
        return (
            f"{setting} is a run's latest link, which moves to each checkpoint that run saves, "
            "so a later start of this run could find another checkpoint there. Name the step "
            f"directory it points to: checkpoint.resume_path = {str(source)!r}."
        )
    inner = _step_dir_in(source) if source.is_dir() else None
    if inner is not None:
        return (
            f"{setting} is a run's checkpoint directory, not a checkpoint. Name one of its "
            f"step directories, such as checkpoint.resume_path = {str(inner)!r}."
        )
    reason = _incomplete_reason(source, num_stages)
    if reason is not None:
        return (
            f"{setting} is not a complete checkpoint: {reason}. Name a step directory whose "
            "save completed, such as an earlier step of the same run."
        )
    if not (source / TRAIN_STATE_FILE).exists():
        return (
            f"{setting} holds no {TRAIN_STATE_FILE}, as an hf-to-dcp import does, so it has "
            "no step, LR schedule, data position or RNG state to continue. To start a run "
            "from its weights, set checkpoint.load_path to it in place of resume_path."
        )
    meta, _ = _metadata_outcome(source)
    saved_step = None if meta is None else _recorded_step(meta)
    max_steps = config.train.max_steps
    if saved_step is not None and saved_step >= max_steps:
        return (
            f"{setting} holds step {saved_step}, and train.max_steps = {max_steps}, so the new "
            "run would train no step and save no checkpoint. Raise train.max_steps above "
            f"{saved_step}, to the step the new run should end at."
        )
    return None


def _resume_source(
    config: JobConfig,
    own_checkpoint: Path | None,
    num_stages: int | None,
    before_claim: bool = False,
) -> str | None:
    """The checkpoint ``checkpoint.resume_path`` names, links followed, as rank 0 checked it.

    None when the setting is unset. Only rank 0 looks at the filesystem (see
    ``_resume_source_refusal``, which ``before_claim`` is passed to) and broadcasts what it
    found, so every rank goes on with the same path or raises the same error, before any state
    is read.

    Raises:
        ValueError: On every rank, the refusal of a path that cannot start this run, naming
            the setting, the path and what to change.
        Exception: On rank 0, what checking the path raised, such as an ``OSError``.
        RuntimeError: On every other rank, naming rank 0's error.
    """
    if not config.checkpoint.resume_path:
        return None
    outcome: list[dict[str, str | None]] = [{"source": None, "refusal": None, "error": None}]
    error: Exception | None = None
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            source = Path(str(config.checkpoint.resume_path)).resolve()
            refusal = _resume_source_refusal(
                config, source, own_checkpoint, num_stages, before_claim
            )
            outcome = [{"source": str(source), "refusal": refusal, "error": None}]
        except Exception as e:
            error = e
            outcome = [{"source": None, "refusal": None, "error": f"{type(e).__name__}: {e}"}]
    if dist.is_initialized():
        dist.broadcast_object_list(outcome, src=0)
    if error is not None:
        raise error
    if outcome[0]["error"] is not None:
        raise RuntimeError(f"Rank 0 could not check checkpoint.resume_path: {outcome[0]['error']}")
    if outcome[0]["refusal"] is not None:
        raise ValueError(outcome[0]["refusal"])
    return outcome[0]["source"]


def check_resume_path(config: JobConfig) -> None:
    """Refuse, on every rank, a ``checkpoint.resume_path`` that cannot start this run, as far
    as the paths tell before the run claims ``checkpoint.dir``.

    Call it before ``CheckpointManager.claim_dir``, which creates ``checkpoint.dir``, writes its
    owner record and removes the temp files of killed saves there, so a start this refuses
    writes nothing: not into the run it would start from, and not a ``checkpoint.dir`` of its
    own. A source and a ``checkpoint.dir`` that lie inside one another are refused on every
    start. While ``checkpoint.dir`` holds no ``latest`` link and no ``step_N`` directory, as on
    the run's first start, so are a source that does not exist, a run's ``latest`` link or its
    directory, an incomplete save, one without ``train_state.pt``, and one at or past
    ``train.max_steps`` (see ``_resume_source_refusal``). ``restore_checkpoint`` makes every
    check again after the claim, with the ones only the load can make. Rank 0 looks at the
    paths, links followed, and broadcasts what it found (see ``_resume_source``), so every rank
    raises the same error. Does nothing when ``checkpoint.resume_path`` is unset.

    Raises:
        ValueError: On every rank, the refusal of a path that cannot start this run, naming the
            setting, the path and what to change.
        Exception: On rank 0, what checking the paths raised; every other rank raises
            ``RuntimeError`` naming it.
    """
    num_stages = config.distributed.pp if config.distributed.pp > 1 else None
    _resume_source(config, None, num_stages, before_claim=True)


def _unused_load_path_message(config: JobConfig, resume_path: Path) -> str:
    """The warning that a resume from ``checkpoint.dir`` wins over ``checkpoint.load_path``."""
    ckpt = config.checkpoint
    message = (
        f"checkpoint.load_path={ckpt.load_path} is not used: checkpoint.dir={ckpt.dir} already "
        f"has a checkpoint, and resuming {resume_path} takes precedence so that a requeued run "
        f"continues where it stopped."
    )
    if ckpt.exclude_from_loading:
        message += (
            f" checkpoint.exclude_from_loading={ckpt.exclude_from_loading} is not applied "
            f"either: a resume restores full state."
        )
    return message + (
        " To start from load_path instead, for example to roll back to an earlier step, "
        "set checkpoint.dir to a new, empty directory."
    )


def _load_path_is_the_resume(config: JobConfig, resume_path: Path) -> bool:
    """Whether ``checkpoint.load_path`` names the resumed checkpoint and excludes nothing.

    The resume then loads what ``load_path`` asks for, so nothing in it goes unused. Both paths
    go through ``os.path.realpath``, so a relative path or one through ``latest`` compares by
    its target, and through ``str`` first: the config loader keeps a bare-number ``load_path``
    such as ``--checkpoint.load_path=5000`` as an int. Unlike ``Path.resolve``,
    ``os.path.realpath`` does not raise on a symlink loop: only rank 0 runs this, and a raise
    here would leave the other ranks waiting in the load's broadcast.
    """
    ckpt = config.checkpoint
    if not ckpt.load_path or ckpt.exclude_from_loading:
        return False
    return os.path.realpath(str(ckpt.load_path)) == os.path.realpath(str(resume_path))


WARM_START_CHECKPOINT_TAG = "kempnerforge.warm_start.checkpoint"
WARM_START_SOURCE_RUN_TAG = "kempnerforge.warm_start.source_run_id"
RESUMED_FROM_CHECKPOINT_TAG = "kempnerforge.resumed_from.checkpoint"
RESUMED_FROM_SOURCE_RUN_TAG = "kempnerforge.resumed_from.source_run_id"

_NEW_RUN_STARTS: dict[str, tuple[str, str, str]] = {
    "load_path": ("Warm start", WARM_START_CHECKPOINT_TAG, WARM_START_SOURCE_RUN_TAG),
    "resume_path": ("Exact resume", RESUMED_FROM_CHECKPOINT_TAG, RESUMED_FROM_SOURCE_RUN_TAG),
}
"""For each setting that starts a new run from a checkpoint, the start's name in the log line
and its MLflow tags of the checkpoint and of the run that saved it."""


def _source_mlflow_run_id(source: Path, extra: dict) -> str | None:
    """The MLflow run that saved ``source``: its ``metadata.json`` record, else the train state's.

    The sidecar comes first because a load that skips ``train_state.pt`` still has it. A sidecar
    that is missing, unreadable or of another shape falls back to the ``mlflow_run_id`` in
    ``extra``. Nothing here raises: only rank 0 runs it, and a raise would leave the other ranks
    waiting in the next collective.
    """
    with contextlib.suppress(OSError, ValueError, AttributeError, TypeError, RecursionError):
        meta = json.loads((source / "metadata.json").read_text())
        for record in meta.get("tracking") or []:
            run_id = record.get("run_id") if record.get("backend") == "mlflow" else None
            if isinstance(run_id, str) and run_id.strip():
                return run_id
    run_id = extra.get("mlflow_run_id")
    return run_id if isinstance(run_id, str) and run_id.strip() else None


def _tag_new_run(config: JobConfig, extra: dict, source: Path, setting: str) -> None:
    """Point the new MLflow run of a run started from the checkpoint ``source`` at it.

    ``setting`` says how the run started: ``"load_path"`` for a ``checkpoint.load_path`` warm
    start, ``"resume_path"`` for an exact resume of ``checkpoint.resume_path``. Either is a new
    run, so the run ids its checkpoint carries are not restored and each enabled tracking
    backend opens a run of its own, unless the config names one. Rank 0 says which saved runs
    it does not continue and, with MLflow on, adds to ``metrics.mlflow_tags`` the checkpoint's
    real path, as ``kempnerforge.warm_start.checkpoint`` or
    ``kempnerforge.resumed_from.checkpoint``, and, when the run that saved it is known, that
    run, as ``kempnerforge.warm_start.source_run_id`` or
    ``kempnerforge.resumed_from.source_run_id``; a tag of the same name already there wins.
    """
    start, checkpoint_tag, source_run_tag = _NEW_RUN_STARTS[setting]
    metrics = config.metrics
    mlflow_source = _source_mlflow_run_id(source, extra) if metrics.enable_mlflow else None
    unused = [
        f"{key}={run_id}"
        for key, run_id, enabled, named in (
            ("mlflow_run_id", mlflow_source, metrics.enable_mlflow, metrics.mlflow_run_id),
            ("wandb_run_id", extra.get("wandb_run_id"), metrics.enable_wandb, metrics.wandb_run_id),
        )
        if enabled and not named and run_id
    ]
    if unused:
        logger.info(
            f"{start} from {source}: not continuing the tracking runs that saved it "
            f"({', '.join(unused)}); set metrics.mlflow_run_id or metrics.wandb_run_id to "
            f"continue one"
        )
    if not metrics.enable_mlflow:
        return
    tags = {checkpoint_tag: str(source)}
    if mlflow_source is not None:
        tags[source_run_tag] = mlflow_source
    metrics.mlflow_tags = {**tags, **metrics.mlflow_tags}


def _apply_effective_freeze(model: torch.nn.Module, vlm_cfg: VLMConfig | None, step: int) -> None:
    """Under a freeze schedule, apply ``vlm.freeze`` and every ``FreezeStage`` up to ``step``."""
    if vlm_cfg is None or not vlm_cfg.freeze_schedule:
        return
    valid_modules = set(vlm_cfg.module_patterns.keys())
    specs = effective_freeze(step, vlm_cfg.freeze, vlm_cfg.freeze_schedule, valid_modules)
    apply_freeze_specs(model, specs, vlm_cfg.module_patterns)
    logger.info(f"Starting at step={step}; applied effective freeze ({len(specs)} specs)")


def restore_checkpoint(
    config: JobConfig,
    model: torch.nn.Module,
    scheduler: object,
    ckpt_mgr: CheckpointManager,
) -> tuple[int, int]:
    """Start the run from its own checkpoint, ``checkpoint.resume_path``, ``load_path`` or scratch.

    The first that applies of:

    1. A checkpoint in ``checkpoint.dir`` (``resolve_resume_path``): auto-resume, an exact
       resume of the run's own newest checkpoint.
    2. ``checkpoint.resume_path``: an exact resume of the checkpoint it names, which starts a
       new run in ``checkpoint.dir``.
    3. ``checkpoint.load_path``: a warm start from it.
    4. Nothing: a fresh start.

    Returns ``(step, tokens_seen)`` — ``(0, 0)`` when there is nothing to
    resume from. Also restores the metrics run ids, runs the MoT text warm
    start when no checkpoint supplied the model weights and the run starts at
    step 0, and applies the effective freeze at the step it returns, a fresh
    run's step 0 and the ``FreezeStage`` there included. A module
    that a freeze stage unfreezes gets its saved optimizer state back, or
    empty state when the saved optimizer had none for it.

    A checkpoint in ``checkpoint.dir`` takes precedence over ``checkpoint.load_path``, so a
    requeued warm start resumes rather than starting over; rank 0 then warns that
    ``load_path`` is not used, naming both paths, unless ``load_path`` names the resumed
    checkpoint and excludes nothing. It takes precedence over ``checkpoint.resume_path`` too,
    which the config never sets with ``load_path``: a run started from a named checkpoint
    resumes its own checkpoints once it has saved one.

    An exact resume of ``checkpoint.resume_path`` makes the same load, with the same checks, as
    an auto-resume of that checkpoint: each rank's own RNG streams and data position, the
    topology the per-rank state was saved on (unless ``checkpoint.ignore_rank_state_mismatch``),
    the global batch, and the model, optimizer, scheduler and train state. Rank 0 first checks
    the path (see ``_resume_source_refusal``), and every rank refuses one that cannot start the
    run before any state is read; ``run_training`` makes the checks that need no load earlier,
    before it claims ``checkpoint.dir`` (``check_resume_path``), and releases the claim when a
    check here or in the load refuses the start. The new run's checkpoints record the source
    and its step as ``resumed_from`` (``CheckpointManager.resumed_from``), and while
    ``resume_path`` stays set, each later start refuses a checkpoint in ``checkpoint.dir`` that
    records another source or none (see ``CheckpointManager.load``'s ``resumed_from``).
    Nothing writes to the source.

    Only an auto-resume restores the metrics run ids. A ``resume_path`` start and a
    ``load_path`` warm start are new runs: each enabled tracking backend opens a run of its own
    unless ``metrics.mlflow_run_id`` or ``metrics.wandb_run_id`` names one, and their
    checkpoints record those runs. With MLflow on, rank 0 tags either new run with the
    checkpoint it started from and the MLflow run that saved it (``_tag_new_run``).

    A checkpoint saved with another ``plugins`` list is refused before any state is read
    (see ``CheckpointManager.load``'s ``plugins_expected``). A VLM run, unless it warm starts
    from the weights alone, compares the freeze the checkpoint records with its own at the step
    the checkpoint records, for the checkpoint ``load`` settles on (see its
    ``vlm_freeze_expected``).

    An exact resume that restores no saved RNG state, as one that
    ``checkpoint.ignore_rank_state_mismatch`` lets onto another topology does
    (``CheckpointManager.rng_state_dropped``), ends by seeding the generators anew from
    ``train.seed`` and the resumed step, with the pipeline stage added as at the run's start
    (``reseed_for_resumed_step``), so the resumed run does not repeat the random draws the
    run started with.

    A resume keeps the global batch of a checkpoint saved with ``train.global_batch_size``:
    one whose recorded global batch differs from this run's, in sequences, is refused
    before any state is read, whether this run sets ``global_batch_size`` or not (see
    ``CheckpointManager.load``'s ``global_batch_expected``). A resume that leaves the setting
    unset and matches the record takes the recorded value as its ``global_batch_size``
    (``CheckpointManager.accepted_global_batch``), so its own checkpoints record it too and
    a later resume of them is compared as well. A ``load_path`` warm start is a new run and
    is not compared.
    """
    num_stages = config.distributed.pp if config.distributed.pp > 1 else None
    if dist.is_initialized():
        own_checkpoint = _resume_path_on_rank_zero(config.checkpoint.dir, num_stages)
    else:
        own_checkpoint = resolve_resume_path(config.checkpoint.dir, num_stages)
    source = _resume_source(config, own_checkpoint, num_stages)
    resume = own_checkpoint
    if resume is None and source is not None:
        resume = Path(source)
    vlm_cfg = config.vlm
    if resume is None and not config.checkpoint.load_path:
        _mot_text_warm_start(vlm_cfg, model, ckpt_mgr.agree)
        _apply_effective_freeze(model, vlm_cfg, 0)
        return 0, 0
    rank_zero = not dist.is_initialized() or dist.get_rank() == 0
    if (
        own_checkpoint
        and config.checkpoint.load_path
        and rank_zero
        and not _load_path_is_the_resume(config, own_checkpoint)
    ):
        logger.warning(_unused_load_path_message(config, own_checkpoint))

    warm_start_exclude = (
        (config.checkpoint.exclude_from_loading or None) if resume is None else None
    )
    weights_only = is_weights_only(warm_start_exclude)
    vlm_freeze_expected = None
    if config.is_vlm and not weights_only:
        assert vlm_cfg is not None
        vlm_freeze_expected = partial(freeze_meta_at_step, config=vlm_cfg)
    train = config.train
    global_batch_expected = (
        {
            "global_batch_size": train.global_batch_size,
            "batch_size": train.batch_size,
            "grad_accum_steps": train.grad_accum_steps,
        }
        if resume is not None
        else None
    )

    with _trainable_for_the_run(model, config) as unfrozen_later:
        step, tokens_seen, ckpt_extra_loaded = ckpt_mgr.load(
            path=str(resume) if resume is not None else None,
            scheduler=scheduler,
            warm_start=resume is None,
            exclude_keys=warm_start_exclude,
            vlm_freeze_expected=vlm_freeze_expected,
            fresh_if_unheld=unfrozen_later,
            exact_resume=resume is not None,
            plugins_expected=list(config.plugins),
            global_batch_expected=global_batch_expected,
            resumed_from=source,
        )
    if own_checkpoint is not None:
        if ckpt_extra_loaded.get("wandb_run_id"):
            config.metrics.wandb_run_id = ckpt_extra_loaded["wandb_run_id"]
        if ckpt_extra_loaded.get("mlflow_run_id"):
            config.metrics.mlflow_run_id = ckpt_extra_loaded["mlflow_run_id"]
    elif source is not None and rank_zero:
        logger.info(
            f"Started a new run from {source} (checkpoint.resume_path) at step {step}: its "
            f"checkpoints go to checkpoint.dir = {config.checkpoint.dir} and record the "
            "source as resumed_from"
        )
        _tag_new_run(config, ckpt_extra_loaded, Path(source), "resume_path")
    elif rank_zero:
        load_path = Path(os.path.realpath(str(config.checkpoint.load_path)))
        _tag_new_run(config, ckpt_extra_loaded, load_path, "load_path")
    if resume is not None:
        accepted = ckpt_mgr.accepted_global_batch
        if accepted is not None and train.global_batch_size is None:
            train.global_batch_size = accepted
            if rank_zero:
                logger.info(
                    f"train.global_batch_size = {accepted}, from {resume}: this run "
                    "trains on the global batch the checkpoint records, and its own "
                    "checkpoints record it"
                )

    if warm_start_exclude is not None and "model" in warm_start_exclude:
        _mot_text_warm_start(vlm_cfg, model, ckpt_mgr.agree)

    _apply_effective_freeze(model, vlm_cfg, step)
    if ckpt_mgr.rng_state_dropped:
        reseed_for_resumed_step(config.train.seed, step, ckpt_mgr.pp_rank or 0)
        if rank_zero:
            logger.info(
                f"The resume restored no saved RNG state, so the random streams are seeded "
                f"anew from train.seed = {config.train.seed} and step {step}"
            )
    return step, tokens_seen


def run_training(
    config: JobConfig,
    *,
    step_fn: StepFn | None = None,
    hooks: HookRunner | None = None,
    data_fn: DataFn | None = None,
) -> None:
    """Run a full training job: build every phase, run the loop, tear down.

    ``step_fn`` and ``hooks`` let an experiment own the step body or register
    hooks, and ``data_fn`` its data pipeline, without copying the build phases.
    All default to what ``scripts/train.py`` uses; ``data_fn`` is called as
    ``build_data_pipeline`` is, after the model is built, so it receives the
    model's ``tokens_per_image`` on a packed or multi-image VLM run, and must
    follow the ``DataFn`` contract. Every rank reports whether its data pipeline
    built, with a sampler that takes every data phase's weights, before any rank
    applies a saved data position, so a build that fails on one rank fails the
    run on every rank, the others with an error naming it. A custom
    ``step_fn`` must run its forward and loss under ``session.autocast()``, which
    casts fp32 master weights to the compute dtype when no FSDP2 wrap does (one
    GPU, a pp-only mesh). A ``checkpoint.resume_path`` that cannot start the run
    is refused on every rank before the run claims ``checkpoint.dir``, as far as
    the paths tell without a load (``check_resume_path``), so such a start writes
    nothing.

    The run owns ``checkpoint.dir`` from the claim on and releases it when it
    ends cleanly (``CheckpointManager.release_dir``). A start that raises before
    the training loop begins, as on a refusal only the restore can make, such as
    another global batch, releases it as well, since it has saved nothing; a run
    that raises once its loop has begun keeps it, and the next run takes it over
    once this one has ended.

    The shutdown handler stays registered, and its forced-exit timer armed,
    until the process group is destroyed, so a second signal cannot cut the
    emergency checkpoint's flush or the teardown short. On the exception path
    nothing retires it, so the timer still bounds the exit. The timer's timeouts
    come from ``resolve_shutdown_timeouts``, which fits a ``SIGTERM``'s to the
    launch script's signal lead unless ``train.shutdown_timeout_sec`` is set;
    they are resolved before the process group starts, so a malformed lead
    fails first.
    """
    timeout_sec, sigterm_timeout_sec = resolve_shutdown_timeouts(config.train.shutdown_timeout_sec)
    runtime = setup_distributed(config)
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

        loss_fn = build_loss_fn(config.train)
        use_dynamic_flex_shapes(config.is_vlm and config.data.pack_sequences)
        model, pipeline = build_model(config, runtime, loss_fn)
        amp_dtype = autocast_dtype(model, config.train.master_dtype, config.train.param_dtype)
        if amp_dtype is not None:
            logger.info(
                f"No FSDP2 wrap casts the {config.train.master_dtype} master weights: "
                f"forward passes run under torch.autocast({amp_dtype})"
            )

        with _trainable_for_the_run(model, config):
            optimizer = build_optimizer(
                model,
                config.optimizer,
                module_patterns=config.vlm.module_patterns if config.vlm is not None else None,
            )
        scheduler = build_scheduler(optimizer, config.scheduler, max_steps=config.train.max_steps)

        ckpt_mgr = build_checkpoint_manager(config, runtime, model, optimizer, pipeline)
        check_resume_path(config)
        ckpt_mgr.claim_dir()
        step, tokens_seen = restore_checkpoint(config, model, scheduler, ckpt_mgr)

        tracker = MetricsTracker(config, num_gpus=runtime.world_size)
        tracker.init_backends(config)
        ckpt_mgr.set_tracking_source(tracker.tracking_entries)
        ckpt_mgr.set_checkpoint_registrar(tracker)

        prof = build_profiler(config.profiling, rank=runtime.rank)

        laid_out = config.data.pack_sequences or config.data.hf_max_images != 1
        tokens_per_image = packed_tokens_per_image(model) if config.is_vlm and laid_out else None
        data = _agreed_data_pipeline(
            config, runtime, data_fn or build_data_pipeline, tokens_per_image, ckpt_mgr.agree
        )
        ckpt_mgr.apply_dataloader_state(data.dataloader)

        eval_dataloader = build_eval_dataloader(config, runtime)
        phases = build_phase_state(config, data, step)
        nan_detector.state.consecutive_nans = ckpt_mgr.restored_extra.get("consecutive_nans", 0)

        session = TrainingSession(
            config=config,
            runtime=runtime,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            step_fn=step_fn or select_step_fn(config),
            data=data,
            phases=phases,
            checkpointer=ckpt_mgr,
            tracker=tracker,
            hooks=hooks or HookRunner(),
            nan_detector=nan_detector,
            shutdown_handler=shutdown_handler,
            pipeline=pipeline,
            eval_dataloader=eval_dataloader,
            profiler=prof,
            autocast_dtype=amp_dtype,
            documents_seen=ckpt_mgr.restored_extra.get("documents_seen"),
            nan_rollbacks=ckpt_mgr.restored_extra.get("nan_rollbacks", 0),
        )

        looping = True
        run_training_loop(session, step=step, tokens_seen=tokens_seen)
        finished = True
    finally:
        use_dynamic_flex_shapes(False)
        if tracker is not None:
            tracker.close()
        if finished:
            try:
                if ckpt_mgr is not None:
                    ckpt_mgr.release_dir()
            finally:
                destroy_distributed()
                shutdown_handler.finish()
        elif ckpt_mgr is not None and not looping:
            ckpt_mgr.release_dir()
