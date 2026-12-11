"""A saved checkpoint as the evaluator loads it: its step directory and its model."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp

from kempnerforge.checkpoint.manager import derive_buffers, drop_derived_model_keys
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig
from kempnerforge.model.vlm import VLMWrapper, build_vlm_wrapper
from kempnerforge.resilience.elastic import resolve_resume_path

SUPPORTED_ARCHES = ("joint_decoder",)

_DCP_METADATA_FILE = ".metadata"
_SIDECAR_FILE = "metadata.json"
_TRAIN_STATE_FILE = "train_state.pt"


def check_supported(config: JobConfig) -> None:
    """Refuses a config whose checkpoints the evaluator cannot decode, before anything is built.

    The decode handles an arch of ``SUPPORTED_ARCHES``, and it relies on a row's
    output not depending on the rows it is batched with.

    Raises:
        ValueError: the config has no ``[vlm]`` section, names another arch, has
            a ``[video]`` section, caps MoE expert capacity or
            trains with pipeline parallelism.
    """
    vlm = config.vlm
    if vlm is None:
        raise ValueError("the config has no [vlm] section; the evaluator decodes a VLM checkpoint")
    if vlm.arch not in SUPPORTED_ARCHES:
        raise ValueError(
            f"vlm.arch={vlm.arch!r} is not supported: the evaluator decodes "
            f"{list(SUPPORTED_ARCHES)} checkpoints"
        )
    if config.video is not None:
        raise ValueError(
            "a [video] config is not supported: the evaluator renders one image per document"
        )
    if config.model.is_moe and config.model.moe.capacity_factor > 0:
        raise ValueError(
            f"model.moe.capacity_factor={config.model.moe.capacity_factor} is not supported: a "
            "capped expert drops tokens by what else is in the batch, so an answer would depend "
            "on its batch; evaluate with --model.moe.capacity_factor=0"
        )
    if config.distributed.pp > 1:
        raise ValueError(
            f"distributed.pp={config.distributed.pp} is not supported: the evaluator loads the "
            "whole model in each process from one set of DCP shards, while a pipeline-parallel "
            "save holds one set per stage"
        )


def resolve_checkpoint(checkpoint: str | Path) -> Path:
    """The step directory ``checkpoint`` names, with symlinks followed.

    A run directory resolves to its latest complete checkpoint and a step
    directory to itself. Only the weights are loaded, so a step that lacks
    ``train_state.pt`` counts.

    Raises:
        FileNotFoundError: ``checkpoint`` is not a directory, or the directory it
            resolves to holds no saved weights.
    """
    path = Path(checkpoint)
    if not path.is_dir():
        raise FileNotFoundError(f"checkpoint {str(checkpoint)!r} is not a directory")
    step_dir = (resolve_resume_path(str(path), require_train_state=False) or path).resolve()
    if not (step_dir / _DCP_METADATA_FILE).is_file():
        raise FileNotFoundError(
            f"{step_dir} holds no saved weights (no {_DCP_METADATA_FILE} file); pass a run "
            "directory or one of its step directories"
        )
    return step_dir


def read_step(step_dir: Path) -> int | None:
    """The training step the checkpoint's ``metadata.json`` records, or ``None`` without one."""
    try:
        step = json.loads((step_dir / _SIDECAR_FILE).read_text()).get("step")
    except (OSError, ValueError, AttributeError):
        return None
    return step if type(step) is int else None


def step_dir_complete(step_dir: Path) -> bool:
    """Whether the checkpoint in ``step_dir`` is complete and its evaluation can start.

    The DCP ``.metadata`` is written once every shard is durable, after which the
    checkpoint is readable whether or not the manager has pointed ``latest`` at it yet;
    ``train_state.pt`` and ``metadata.json`` are rank 0's other files of a save.
    Three ``stat`` calls, cheap enough to poll.
    """
    return all(
        (step_dir / name).exists()
        for name in (_DCP_METADATA_FILE, _TRAIN_STATE_FILE, _SIDECAR_FILE)
    )


def decode_model_config(model: ModelConfig, device: torch.device) -> ModelConfig:
    """``model`` with the attention a decode runs: SDPA, on one kernel.

    SDPA's masks need no compile for each row length the decode meets. On a GPU
    the memory-efficient kernel is pinned, which takes the view-group mask, so a
    near-tie breaks the same way on any run instead of with whichever kernel SDPA
    picks; ``sdpa_backend = "flash"``, which takes no mask, is replaced too, and
    ``flash_attention_impl``, which runs behind it, is dropped.
    """
    backend = "efficient" if device.type == "cuda" else "auto"
    return dataclasses.replace(
        model, attention_backend="sdpa", sdpa_backend=backend, flash_attention_impl=None
    )


def load_model(config: JobConfig, step_dir: Path, device: torch.device) -> VLMWrapper:
    """The model ``config`` describes with the weights saved in ``step_dir``, in eval mode.

    The language model and the adapter compute in the dtype of
    ``train.compute_precision``. The image encoder computes in
    ``vision_encoder.mixed_precision`` when that is set and otherwise in the
    dtype it loads in, which is how a training build on one device leaves it.
    The calling process loads the whole model, whatever saved it. A checkpoint that
    predates a derived buffer, such as the sigmoid router's FP32 masters, loads with
    the buffer derived from the loaded state (see ``drop_derived_model_keys``).
    Attention runs as ``decode_model_config`` sets it.
    """
    vision, adapter, vlm = config.vision_encoder, config.adapter, config.vlm
    assert vision is not None and adapter is not None and vlm is not None
    model = build_vlm_wrapper(
        decode_model_config(config.model, device),
        vision,
        adapter,
        vlm,
        frames_per_clip=config.views_per_sample,
    )
    model.transformer.to(device=device, dtype=config.train.param_dtype)
    model.adapter.to(device=device, dtype=config.train.param_dtype)
    model.vision_encoder.to(device=device)
    if vision.compute_dtype is not None:
        model.vision_encoder.to(dtype=vision.compute_dtype)
    state = {"model": model.state_dict()}
    saved = dcp.FileSystemReader(str(step_dir)).read_metadata().state_dict_metadata
    derived = drop_derived_model_keys(state["model"], model, saved)
    try:
        dcp.load(state, checkpoint_id=str(step_dir), no_dist=True)
    except dcp.CheckpointException as exc:
        causes = "; ".join(f"{type(e).__name__}: {e}" for e, _ in exc.failures.values())
        raise RuntimeError(
            f"{step_dir} does not load into the model this config builds: {causes}"
        ) from exc
    derive_buffers(model, derived)
    return model.eval()
