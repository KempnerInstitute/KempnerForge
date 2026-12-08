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
    "FA4": FlashAttentionImplNeeds(
        module="flash_attn.cute.interface",
        majors=(9, 10),
        gpus="a Hopper or Blackwell GPU (compute capability 9.x or 10.x)",
        install="pip install flash-attn-4",
    ),
}


def _module_installed(name: str) -> bool:
    """Whether the module ``name`` can be found, without importing it."""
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


def setup_distributed(config: JobConfig) -> RuntimeContext:
    """Validate the config for the world size, then initialize the process group + device mesh.

    On CUDA the config is also checked for masks the flash SDPA backend cannot take (see
    ``JobConfig.check_flash_attention_masks``), and before the process group starts,
    ``model.flash_attention_impl`` is activated or refused (see
    ``apply_flash_attention_impl``). One process runs on CPU when CUDA is not available,
    with no process group or mesh; several processes need a CUDA GPU each (see
    ``init_distributed``).
    """
    rank, local_rank, world_size = get_world_info()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    config.validate(world_size)
    if device.type == "cuda":
        config.check_flash_attention_masks()
    apply_flash_attention_impl(config.model, device)
    device_mesh = init_distributed(config.distributed, seed=config.train.seed)
    apply_matmul_precision(config.train)

    log_job_info()
    logger.info(f"Training config: {config}")

    return RuntimeContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        device_mesh=device_mesh,
    )
