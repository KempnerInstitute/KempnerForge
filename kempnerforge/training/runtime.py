"""Process-level context for a training job: ranks, device, mesh, pipeline."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh

from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.distributed.setup import get_world_info, init_distributed
from kempnerforge.distributed.utils import get_dp_info
from kempnerforge.metrics.logger import get_logger
from kempnerforge.resilience.elastic import log_job_info

logger = get_logger(__name__)


@dataclass(frozen=True)
class RuntimeContext:
    """Where this process sits: ranks, device, and the mesh built for them."""

    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    device_mesh: DeviceMesh | None


@dataclass(frozen=True)
class PipelineBundle:
    """Pipeline-parallel state. Built only when ``distributed.pp > 1``.

    The PP process group is not held here: it is derived from the mesh at the
    call sites that need it, so a job that never runs a step never slices it.
    """

    rank: int
    size: int
    schedule: Any


def pp_group(runtime: RuntimeContext) -> Any:
    """The PP process group for this rank, derived on demand."""
    mesh = runtime.device_mesh
    if mesh is None:
        raise RuntimeError("pipeline parallelism requires a device mesh")
    return mesh["pp"].get_group()


def apply_matmul_precision(train: TrainConfig) -> None:
    """Run fp32 matmuls on TF32 tensor cores when ``train.tf32`` is set; otherwise do nothing."""
    if train.tf32:
        torch.set_float32_matmul_precision("high")
        logger.info("train.tf32: fp32 matmuls run on TF32 tensor cores")


@dataclass(frozen=True)
class FlashAttentionImplNeeds:
    """What one of PyTorch's flash-attention implementations needs to run.

    ``module`` is the module PyTorch imports to activate it, which PyTorch does not ship;
    ``majors`` are the CUDA compute capability majors its kernels accept.
    """

    module: str
    majors: tuple[int, ...]
    gpus: str
    install: str


FLASH_ATTENTION_IMPL_NEEDS: dict[str, FlashAttentionImplNeeds] = {
    "FA3": FlashAttentionImplNeeds(
        module="flash_attn_interface",
        majors=(9,),
        gpus="a Hopper GPU (compute capability 9.0, such as H100 or H200)",
        install=(
            "build it from the hopper/ directory of https://github.com/Dao-AILab/flash-attention "
            "(cd hopper && python setup.py install)"
        ),
    ),
}


def _module_installed(name: str) -> bool:
    """Whether the module ``name`` can be found without running it.

    A dotted name imports its parent packages, as ``importlib.util.find_spec`` does.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def apply_flash_attention_impl(model: ModelConfig, device: torch.device) -> None:
    """Activate ``model.flash_attention_impl`` in this process; with ``None``, do nothing.

    PyTorch's ``torch.nn.attention.activate_flash_attention_impl`` imports the
    implementation's module and registers its kernels in place of FlashAttention-2 behind
    SDPA's flash backend on CUDA. The registration is process-wide: every SDPA call in the
    process that runs the flash backend runs them. Call this once the device is known and
    before the first forward; an implementation already active is left as it is.

    Raises:
        RuntimeError: ``device`` is not a CUDA device, PyTorch does not list the
            implementation, the GPU is one its kernels do not support, its module is not
            installed, or PyTorch failed to activate it.
    """
    impl = model.flash_attention_impl
    if impl is None:
        return
    setting = f"model.flash_attention_impl={impl!r}"
    needs = FLASH_ATTENTION_IMPL_NEEDS[impl]
    if device.type != "cuda":
        raise RuntimeError(
            f"{setting} needs a CUDA GPU, and this process runs on {device.type}. Unset it "
            "(--model.flash_attention_impl=None) to run without it"
        )
    listed = torch.nn.attention.list_flash_attention_impls()
    if impl not in listed:
        raise RuntimeError(
            f"{setting}: PyTorch {torch.__version__} does not list {impl!r} among its "
            f"flash-attention implementations {listed}"
        )
    major, minor = torch.cuda.get_device_capability(device)
    if major not in needs.majors:
        raise RuntimeError(
            f"{setting} needs {needs.gpus}, and {torch.cuda.get_device_name(device)} has "
            f"compute capability {major}.{minor}"
        )
    if torch.nn.attention.current_flash_attention_impl() == impl:
        return
    if not _module_installed(needs.module):
        raise RuntimeError(
            f"{setting} needs the {needs.module!r} module, which PyTorch does not ship and "
            f"this environment does not have: {needs.install}"
        )
    try:
        torch.nn.attention.activate_flash_attention_impl(impl)
    except (ImportError, RuntimeError) as e:
        raise RuntimeError(f"{setting}: PyTorch could not activate it: {e}") from e
    logger.info(f"{setting}: SDPA's flash backend runs {impl}, a PyTorch prototype")


def resolve_grad_accum_steps(global_batch_size: int, dp_size: int, batch_size: int) -> int:
    """The micro-steps per optimizer step that make ``global_batch_size`` sequences a step.

    Each of ``dp_size`` data-parallel ranks runs micro-batches of ``batch_size`` sequences, so
    the result is ``global_batch_size / (dp_size * batch_size)``.

    Raises:
        ValueError: An operand is not positive, or the division is below one or not a whole
            number. The message names every operand and what to change.
    """
    if global_batch_size <= 0 or dp_size <= 0 or batch_size <= 0:
        raise ValueError(
            f"The global batch needs positive operands, and got train.global_batch_size "
            f"{global_batch_size}, data-parallel size {dp_size} and train.batch_size "
            f"{batch_size}. Set train.global_batch_size and train.batch_size to positive "
            "numbers of sequences."
        )
    per_micro_step = dp_size * batch_size
    micro_step = (
        f"data-parallel size {dp_size} x train.batch_size {batch_size} = {per_micro_step} sequences"
    )
    accum, rest = divmod(global_batch_size, per_micro_step)
    if accum < 1:
        raise ValueError(
            f"train.global_batch_size {global_batch_size} is less than one micro-step of "
            f"{micro_step}, so train.grad_accum_steps would be "
            f"{global_batch_size}/{per_micro_step}, below 1. Raise train.global_batch_size to "
            f"a multiple of {per_micro_step}, lower train.batch_size, or run on fewer "
            "data-parallel ranks."
        )
    if rest:
        raise ValueError(
            f"train.global_batch_size {global_batch_size} is not a multiple of {micro_step}, "
            f"so train.grad_accum_steps = {global_batch_size}/{per_micro_step} "
            "would not be a whole number. Set train.global_batch_size to a multiple of "
            f"{per_micro_step}, such as {accum * per_micro_step} or "
            f"{(accum + 1) * per_micro_step}, or change train.batch_size or the number of "
            f"data-parallel ranks so that their product divides {global_batch_size}."
        )
    return accum


def global_batch_record(train: TrainConfig) -> dict[str, int] | None:
    """What a checkpoint records of the global batch; None with ``global_batch_size`` unset.

    The requested ``global_batch_size`` and the ``grad_accum_steps`` that
    ``resolve_global_batch`` derived from it, with ``batch_size`` and the data-parallel size
    whose product with them is the global batch. A resume compares the record with its own
    global batch (see ``CheckpointManager.load``'s ``global_batch_expected``).
    """
    if train.global_batch_size is None:
        return None
    return {
        "global_batch_size": train.global_batch_size,
        "dp_size": train.global_batch_size // (train.batch_size * train.grad_accum_steps),
        "batch_size": train.batch_size,
        "grad_accum_steps": train.grad_accum_steps,
    }


def resolve_global_batch(config: JobConfig, device_mesh: DeviceMesh | None) -> int | None:
    """Set ``train.grad_accum_steps`` from ``train.global_batch_size`` for this run's mesh.

    With ``global_batch_size`` unset this changes nothing and returns None. Otherwise the
    data-parallel size comes from ``get_dp_info(device_mesh)``, never from the world size, so
    ranks that differ only in ``tp``, ``ep`` or ``pp`` count once, and the accumulation is
    ``resolve_grad_accum_steps``'s. Every rank reads the same config and mesh, so every rank
    sets the same value, or raises the same error. Rank 0 logs it.

    Returns:
        The ``grad_accum_steps`` set, or None when ``global_batch_size`` is unset.

    Raises:
        ValueError: The division is refused (see ``resolve_grad_accum_steps``), or
            ``grad_accum_steps`` is set to another value than the derived one; 1, its
            default, takes the derived value.
    """
    train = config.train
    if train.global_batch_size is None:
        return None
    _, dp_size = get_dp_info(device_mesh)
    accum = resolve_grad_accum_steps(train.global_batch_size, dp_size, train.batch_size)
    if train.grad_accum_steps not in (1, accum):
        raise ValueError(
            f"train.grad_accum_steps = {train.grad_accum_steps} conflicts with "
            f"train.global_batch_size = {train.global_batch_size}, which gives "
            f"grad_accum_steps = {accum} for data-parallel size {dp_size} x "
            f"train.batch_size {train.batch_size}. Leave train.grad_accum_steps out of the "
            "config, or at 1, its default, to derive it from the global batch, or unset "
            "train.global_batch_size to keep the accumulation as set."
        )
    train.grad_accum_steps = accum
    logger.info(
        f"train.global_batch_size {train.global_batch_size} = data-parallel size {dp_size} x "
        f"train.batch_size {train.batch_size} x train.grad_accum_steps {accum}"
    )
    return accum


def setup_distributed(config: JobConfig) -> RuntimeContext:
    """Validate the config for the world size, then initialize the process group + device mesh.

    On CUDA the config is also checked for masks the flash SDPA backend cannot take (see
    ``JobConfig.check_flash_attention_masks``), and before the process group starts,
    ``model.flash_attention_impl`` is activated or refused (see
    ``apply_flash_attention_impl``). One process runs on CPU when CUDA is not available,
    with no process group or mesh; several processes need a CUDA GPU each (see
    ``init_distributed``). Once the mesh exists, and before any build phase reads it,
    ``train.grad_accum_steps`` is derived from ``train.global_batch_size`` when that is set
    (see ``resolve_global_batch``).
    """
    rank, local_rank, world_size = get_world_info()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    config.validate(world_size)
    if device.type == "cuda":
        config.check_flash_attention_masks()
    apply_flash_attention_impl(config.model, device)
    device_mesh = init_distributed(config.distributed, seed=config.train.seed)
    apply_matmul_precision(config.train)
    resolve_global_batch(config, device_mesh)

    log_job_info()
    logger.info(f"Training config: {config}")

    return RuntimeContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        device_mesh=device_mesh,
    )
