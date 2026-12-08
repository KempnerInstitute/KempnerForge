"""Process-level context for a training job: ranks, device, mesh, pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh

from kempnerforge.config.job import JobConfig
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


def setup_distributed(config: JobConfig) -> RuntimeContext:
    """Validate the config for the world size, then initialize the process group + device mesh.

    On CUDA the config is also checked for masks the flash SDPA backend cannot take (see
    ``JobConfig.check_flash_attention_masks``). One process runs on CPU when CUDA is not
    available, with no process group or mesh; several processes need a CUDA GPU each (see
    ``init_distributed``).
    """
    rank, local_rank, world_size = get_world_info()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    config.validate(world_size)
    if device.type == "cuda":
        config.check_flash_attention_masks()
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
