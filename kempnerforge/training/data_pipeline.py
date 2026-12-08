"""Training/eval data pipeline construction and phase (annealing) scheduling.

The builders here own every ``[data]`` / ``[eval]`` branch that used to sit
inline in the training entry point: pre-tokenized mmap, HuggingFace (eager or
streaming), multi-dataset mixtures, and the VLM image/video paths.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader as TorchDataLoader

from kempnerforge.config.data import TrainingPhase
from kempnerforge.config.job import JobConfig
from kempnerforge.data.dataloader import StatefulDataLoader, StreamingDataLoader
from kempnerforge.data.dataset import (
    HuggingFaceDataset,
    MemoryMappedDataset,
    MixtureDataset,
    StreamingHuggingFaceDataset,
)
from kempnerforge.data.sampler import DistributedSampler, MixtureSampler
from kempnerforge.distributed.utils import get_dp_info
from kempnerforge.metrics.logger import get_logger
from kempnerforge.training.eval import should_build_eval_dataloader
from kempnerforge.training.runtime import RuntimeContext

logger = get_logger(__name__)


@dataclass
class DataPipeline:
    """The training dataset/loader plus the mixture state phases need.

    ``dataloader is None`` means no data source was configured; the text and
    PP step bodies then fall back to random tokens. ``dp_rank`` / ``dp_size``
    record the data-parallel partition the samplers were built for.
    """

    dataloader: Any | None = None
    dp_rank: int = 0
    dp_size: int = 1
    mixture_dataset: MixtureDataset | None = None
    mixture_sampler: MixtureSampler | None = None
    mixture_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.mixture_dataset is None) != (self.mixture_sampler is None):
            raise ValueError("mixture_dataset and mixture_sampler must be set together")
        if self.mixture_dataset is not None and set(self.mixture_weights) != set(
            self.mixture_dataset.dataset_names
        ):
            raise ValueError(
                f"mixture_weights keys {sorted(self.mixture_weights)} must cover every "
                f"mixture dataset name {sorted(set(self.mixture_dataset.dataset_names))}"
            )


@dataclass
class PhaseState:
    """Data-annealing phases and the currently active scaling."""

    phases: list[TrainingPhase] = field(default_factory=list)
    original_weights: dict[str, float] = field(default_factory=dict)
    temperature: float = 1.0
    next_idx: int = 0
    lr_scale: float = 1.0


def _resolve_eos_token_id(config: JobConfig) -> int | None:
    """EOS id for sequence packing in ``MemoryMappedDataset`` (None when unused)."""
    if not config.data.pack_sequences:
        return None
    has_mmap = bool(config.data.dataset_path) or any(s.path for s in config.data.datasets)
    if not has_mmap:
        return None
    if not config.data.tokenizer_path:
        raise ValueError("data.tokenizer_path is required when pack_sequences=True")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.data.tokenizer_path).eos_token_id


def _resolve_pad_id(tokenizer_path: str) -> int:
    """Pad id for the VLM collators — the same resolution the datasets use."""
    from kempnerforge.data.vlm_dataset import build_tokenizer, resolve_pad_id

    return int(resolve_pad_id(build_tokenizer(tokenizer_path)))


def _row_tokens_per_image(tokens_per_image: int | None, setting: str) -> int:
    """The built model's tokens per image, which laying out image slots in rows needs."""
    if not tokens_per_image:
        raise ValueError(
            f"{setting} on a VLM run needs the built model's tokens per image; pass the "
            "wrapper's packed_tokens_per_image(model) as tokens_per_image"
        )
    return tokens_per_image


def _build_vlm_pipeline(
    config: JobConfig,
    dp_rank: int,
    dp_size: int,
    tokens_per_image: int | None,
    on_cuda: bool = False,
) -> DataPipeline:
    """Image (Joint-Decoder) or video VLM loader, selected by ``config.is_video``.

    On CUDA, a dataset with text-only rows on the single-image route, unpacked with
    ``data.hf_max_images = 1``, is refused under ``sdpa_backend="flash"`` where its frame
    mask reaches attention under that backend (see
    ``JobConfig.masks_frames_in_backend_attention``).
    """
    tc = config.train
    vlm_cfg = config.vlm
    assert vlm_cfg is not None

    if config.is_video:
        assert config.video is not None
        if not config.data.tokenizer_path:
            raise ValueError("Video training requires data.tokenizer_path")

        from kempnerforge.data.video_dataset import VideoCollator, build_video_dataset

        vcfg = config.video
        dataset: Any = build_video_dataset(vcfg, config.data.tokenizer_path, vlm_cfg.max_text_len)
        pad_id = _resolve_pad_id(config.data.tokenizer_path)
        collator: Any = VideoCollator(pad_id=pad_id, max_text_len=vlm_cfg.max_text_len)
        logger.info(f"Video dataset: {len(dataset):,} clips from {vcfg.data_root}")
    else:
        if not config.data.hf_dataset_name or not config.data.tokenizer_path:
            raise ValueError("VLM training requires data.hf_dataset_name and data.tokenizer_path")

        from kempnerforge.data.vlm_dataset import (
            HuggingFaceVLMDataset,
            PackedVLMCollator,
            VLMCollator,
        )

        laid_out = config.data.pack_sequences or config.data.hf_max_images != 1
        row_tokens = 0
        if laid_out:
            setting = "data.pack_sequences" if config.data.pack_sequences else "data.hf_max_images"
            row_tokens = _row_tokens_per_image(tokens_per_image, setting)
            visual_tokens = config.data.hf_max_images * config.views_per_sample * row_tokens
            footprint = visual_tokens + vlm_cfg.max_text_len
            if footprint > tc.seq_len:
                raise ValueError(
                    f"train.seq_len ({tc.seq_len}) cannot hold one document: {visual_tokens} "
                    f"image tokens (data.hf_max_images={config.data.hf_max_images} x "
                    f"{config.views_per_sample} views x {row_tokens}) + vlm.max_text_len "
                    f"({vlm_cfg.max_text_len})"
                )
        dataset = HuggingFaceVLMDataset(
            dataset_name=config.data.hf_dataset_name,
            split=config.data.hf_dataset_split,
            image_field=config.data.hf_dataset_image_field,
            text_field=config.data.hf_dataset_text_field,
            tokenizer_path=config.data.tokenizer_path,
            max_text_len=vlm_cfg.max_text_len,
            prompt_field=config.data.hf_dataset_prompt_field or None,
            image_size=config.data.hf_image_size,
            dataset_config=config.data.hf_dataset_config,
            max_images=config.data.hf_max_images,
            tile_grid=vlm_cfg.tile_grid,
            tile_global=vlm_cfg.tile_global,
        )
        pad_id = _resolve_pad_id(config.data.tokenizer_path)
        if laid_out:
            collator = PackedVLMCollator(
                pad_id=pad_id,
                seq_len=tc.seq_len,
                tokens_per_image=row_tokens,
                max_docs_per_row=0 if config.data.pack_sequences else 1,
            )
            layout = "packed" if config.data.pack_sequences else "one per row"
            logger.info(
                f"VLM dataset: {len(dataset):,} samples from {config.data.hf_dataset_name}, "
                f"up to {config.data.hf_max_images} images x {row_tokens} tokens + text "
                f"per document, {layout} in rows of {tc.seq_len}"
            )
        else:
            flash = (
                on_cuda
                and config.model.sdpa_backend == "flash"
                and config.masks_frames_in_backend_attention()
            )
            if dataset.has_text_only_rows and flash:
                raise ValueError(
                    "A dataset with text-only rows is not supported with model.sdpa_backend='flash'"
                )
            collator = VLMCollator(
                pad_id=pad_id,
                max_text_len=vlm_cfg.max_text_len,
                frame_mask=dataset.has_text_only_rows,
            )
            rows = "with" if dataset.has_text_only_rows else "without"
            logger.info(
                f"VLM dataset: {len(dataset):,} samples from {config.data.hf_dataset_name}, "
                f"{rows} text-only rows"
            )

    sampler = DistributedSampler(
        dataset,
        num_replicas=dp_size,
        rank=dp_rank,
        shuffle=True,
        seed=tc.effective_data_seed,
    )
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=tc.batch_size,
        sampler=sampler,
        config=config.data,
        collate_fn=collator,
    )
    return DataPipeline(dataloader=dataloader, dp_rank=dp_rank, dp_size=dp_size)


def _configured_phases(config: JobConfig) -> list[TrainingPhase]:
    """The run's data phases in start order: ``data.phases``, or the one ``anneal_*`` sets."""
    if config.data.phases:
        return sorted(config.data.phases, key=lambda p: p.start_step)
    if config.data.anneal_start_step > 0 and config.data.anneal_weights:
        return [
            TrainingPhase(
                start_step=config.data.anneal_start_step,
                dataset_weights=dict(config.data.anneal_weights),
            )
        ]
    return []


def _phase_weights(phase: TrainingPhase, base: dict[str, float], names: list[str]) -> list[float]:
    """The weights ``phase`` gives the sources ``names``: its own, else their ``base`` weight."""
    return [phase.dataset_weights.get(name, base[name]) for name in names]


def _phase_refusal(phase: TrainingPhase, error: ValueError) -> ValueError:
    """The mixture sampler's refusal ``error`` of ``phase``'s weights, naming the phase."""
    return ValueError(f"Data phase at step {phase.start_step}: {error}")


def _build_mixture_pipeline(
    config: JobConfig, dp_rank: int, dp_size: int, eos_token_id: int | None
) -> DataPipeline:
    """Weighted mixture over ``[[data.datasets]]`` sources.

    The sampler is built with the weights a data phase at step 0 sets, if one
    does, so such a phase can turn off a source the sampler would refuse to
    weight; ``build_phase_state`` checks every phase's weights before training.

    Raises:
        ValueError: The sampler refuses the weights it is built with; the message
            names the data phase at step 0 when that phase set them.
    """
    tc = config.train

    sub_datasets = []
    names = []
    weights = []
    for src in config.data.datasets:
        if src.path:
            ds = MemoryMappedDataset(
                data_dir=src.path,
                seq_len=tc.seq_len + 1,
                file_pattern=config.data.file_pattern,
                pack_sequences=config.data.pack_sequences,
                eos_token_id=eos_token_id,
                token_dtype=src.token_dtype or config.data.token_dtype,
            )
        elif src.hf_name:
            if not config.data.tokenizer_path:
                raise ValueError(f"data.tokenizer_path required for HF dataset '{src.hf_name}'")
            ds = HuggingFaceDataset(
                dataset_name=src.hf_name,
                split=config.data.hf_dataset_split,
                text_field=config.data.hf_dataset_text_field,
                seq_len=tc.seq_len,
                tokenizer_path=config.data.tokenizer_path,
                dataset_config=src.hf_config or None,
                pack_sequences=config.data.pack_sequences,
            )
        else:
            continue
        sub_datasets.append(ds)
        names.append(src.mixture_name)
        weights.append(src.weight)

    mixture_dataset = MixtureDataset(sub_datasets, names)
    base: dict[str, float] = dict(zip(names, weights, strict=True))
    first = next((phase for phase in _configured_phases(config) if phase.start_step == 0), None)
    try:
        sampler = MixtureSampler(
            cumulative_sizes=mixture_dataset.cumulative_sizes,
            weights=weights if first is None else _phase_weights(first, base, names),
            num_replicas=dp_size,
            rank=dp_rank,
            shuffle=True,
            seed=tc.effective_data_seed,
            temperature=config.data.mix_temperature,
            names=names,
        )
    except ValueError as error:
        if first is None:
            raise
        raise _phase_refusal(first, error) from error
    dataloader = StatefulDataLoader(
        mixture_dataset,
        batch_size=tc.batch_size,
        sampler=sampler,
        config=config.data,
    )
    logger.info(
        f"Dataset: mixture of {len(sub_datasets)} sources, {len(mixture_dataset):,} total samples"
    )
    return DataPipeline(
        dataloader=dataloader,
        dp_rank=dp_rank,
        dp_size=dp_size,
        mixture_dataset=mixture_dataset,
        mixture_sampler=sampler,
        mixture_weights=dict(zip(names, weights, strict=True)),
    )


def _build_mmap_pipeline(
    config: JobConfig, dp_rank: int, dp_size: int, eos_token_id: int | None
) -> DataPipeline:
    """Pre-tokenized data on disk (fastest path)."""
    tc = config.train
    dataset = MemoryMappedDataset(
        data_dir=config.data.dataset_path,
        seq_len=tc.seq_len + 1,
        file_pattern=config.data.file_pattern,
        pack_sequences=config.data.pack_sequences,
        eos_token_id=eos_token_id,
        token_dtype=config.data.token_dtype,
    )
    sampler = DistributedSampler(
        dataset,
        num_replicas=dp_size,
        rank=dp_rank,
        shuffle=True,
        seed=tc.effective_data_seed,
    )
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=tc.batch_size,
        sampler=sampler,
        config=config.data,
    )
    logger.info(f"Dataset: {len(dataset):,} samples from {config.data.dataset_path}")
    return DataPipeline(dataloader=dataloader, dp_rank=dp_rank, dp_size=dp_size)


def _build_hf_pipeline(config: JobConfig, dp_rank: int, dp_size: int) -> DataPipeline:
    """HuggingFace text dataset, streamed or tokenized eagerly into memory."""
    tc = config.train
    if not config.data.tokenizer_path:
        raise ValueError("data.tokenizer_path is required for HuggingFace datasets")
    hf_dataset_name = config.data.hf_dataset_name
    if not hf_dataset_name:
        raise ValueError("data.hf_dataset_name is required for HuggingFace datasets")

    if config.data.hf_streaming:
        dataset = StreamingHuggingFaceDataset(
            dataset_name=hf_dataset_name,
            split=config.data.hf_dataset_split,
            text_field=config.data.hf_dataset_text_field,
            seq_len=tc.seq_len,
            tokenizer_path=config.data.tokenizer_path,
            dataset_config=config.data.hf_dataset_config,
            rank=dp_rank,
            world_size=dp_size,
            seed=tc.effective_data_seed,
            pack_sequences=config.data.pack_sequences,
        )
        dataloader: Any = StreamingDataLoader(dataset, batch_size=tc.batch_size, config=config.data)
        logger.info(
            f"Dataset: streaming from {config.data.hf_dataset_name} "
            f"({config.data.hf_dataset_split}), rank={dp_rank}/{dp_size}"
        )
    else:
        dataset = HuggingFaceDataset(
            dataset_name=hf_dataset_name,
            split=config.data.hf_dataset_split,
            text_field=config.data.hf_dataset_text_field,
            seq_len=tc.seq_len,
            tokenizer_path=config.data.tokenizer_path,
            dataset_config=config.data.hf_dataset_config,
            pack_sequences=config.data.pack_sequences,
        )
        sampler = DistributedSampler(
            dataset,
            num_replicas=dp_size,
            rank=dp_rank,
            shuffle=True,
            seed=tc.effective_data_seed,
        )
        dataloader = StatefulDataLoader(
            dataset,
            batch_size=tc.batch_size,
            sampler=sampler,
            config=config.data,
        )
        logger.info(
            f"Dataset: {len(dataset):,} packed sequences from "
            f"{config.data.hf_dataset_name} ({config.data.hf_dataset_split})"
        )
    return DataPipeline(dataloader=dataloader, dp_rank=dp_rank, dp_size=dp_size)


class DataFn(Protocol):
    """Builds the training data pipeline; ``build_data_pipeline`` is the default."""

    def __call__(
        self,
        config: JobConfig,
        runtime: RuntimeContext,
        /,
        *,
        tokens_per_image: int | None = None,
    ) -> DataPipeline:
        """The pipeline this rank trains on.

        The builder shards its own loader over the data-parallel ranks and
        returns the ``dp_rank`` and ``dp_size`` it used, which must be
        ``get_dp_info(runtime.device_mesh)``: the loop scales token counts by
        ``dp_size``, and ``run_training`` refuses any other pair. Annealing
        phases need ``mixture_dataset``, ``mixture_sampler`` and
        ``mixture_weights``. Build the sampler with the weights a data phase at
        step 0 sets, if one does: ``MixtureSampler`` refuses a positive weight on
        a sub-dataset that gives no rank a sample, and ``check_phase_weights``
        checks every phase's weights against it before training. An error the
        builder raises, or either refusal, on any rank fails ``run_training``
        on every rank before training, unless the builder runs a collective of
        its own that a failing rank never enters: the other ranks then wait in
        it until its timeout. A resume restores the loader's position only if
        it has ``state_dict`` and ``load_state_dict``.
        """
        ...


def build_data_pipeline(
    config: JobConfig, runtime: RuntimeContext, *, tokens_per_image: int | None = None
) -> DataPipeline:
    """Build the training data pipeline for whichever ``[data]`` source is set.

    Returns an empty pipeline when no source is configured — the text and PP
    step bodies then run on random tokens. ``tokens_per_image`` is the slots one
    image takes in a laid-out VLM row, packed or one document per row, read off
    the built wrapper (``packed_tokens_per_image``).
    """
    eos_token_id = _resolve_eos_token_id(config)
    dp_rank, dp_size = get_dp_info(runtime.device_mesh)

    if config.is_vlm:
        on_cuda = runtime.device.type == "cuda"
        return _build_vlm_pipeline(config, dp_rank, dp_size, tokens_per_image, on_cuda)
    if config.data.datasets:
        return _build_mixture_pipeline(config, dp_rank, dp_size, eos_token_id)
    if config.data.dataset_path:
        return _build_mmap_pipeline(config, dp_rank, dp_size, eos_token_id)
    if config.data.hf_dataset_name:
        return _build_hf_pipeline(config, dp_rank, dp_size)
    return DataPipeline(dp_rank=dp_rank, dp_size=dp_size)


def _error_summary(error: BaseException) -> str:
    """``error``'s type and message as a traceback ends with them, or its type's name when
    they cannot be formatted; never raises."""
    try:
        return "".join(traceback.format_exception_only(error)).strip()
    except Exception:
        return f"<unprintable {type(error).__name__}>"


def broadcast_hf_eval_set(
    config: JobConfig, dataset_name: str, device: torch.device
) -> torch.Tensor:
    """Return the Hugging Face eval set ``dataset_name`` as rank 0 packs it, on every rank.

    Rank 0 alone builds the rows and broadcasts them over the default process group, or in
    their place why it could not, so every rank evaluates the same rows or every rank raises at
    once, instead of the others waiting in the broadcast for a rank that has raised. Every rank
    calls this or none does. Rank 0's outcome goes first, over torch's object-collective
    device: the CPU under the default ``cpu:gloo,cuda:nccl`` backend and under ``gloo``, the
    current GPU under ``nccl`` alone. The rows then go over ``device``.

    Args:
        config: The job config. ``eval.hf_dataset_split``, ``eval.hf_dataset_config``,
            ``data.hf_dataset_text_field`` and ``data.tokenizer_path`` say what to build, and
            ``train.seq_len`` sets the width of the rows.
        dataset_name: The Hugging Face dataset the set is built from.
        device: A device the default group's backend broadcasts on, such as this rank's GPU
            under NCCL.

    Returns:
        The packed rows, ``train.seq_len + 1`` tokens each, on the CPU.

    Raises:
        Exception: On rank 0, or without a process group, what building the set raised. When
            rank 0 could not send it to the other ranks, a note on it says why.
        RuntimeError: On every other rank, naming rank 0's error.
        BaseException: On a rank without a build error, what the broadcast of rank 0's
            outcome raised when it failed, as on a rank that waited in it past the group's
            timeout, with a note naming the eval set.
    """
    eval_config = config.eval
    eval_set = f"the eval set from {dataset_name} ({eval_config.hf_dataset_split})"
    width = config.train.seq_len + 1
    rows = torch.empty(0, width, dtype=torch.long)
    error: Exception | None = None
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            eval_ds = HuggingFaceDataset(
                dataset_name=dataset_name,
                split=eval_config.hf_dataset_split,
                text_field=config.data.hf_dataset_text_field,
                seq_len=config.train.seq_len,
                tokenizer_path=config.data.tokenizer_path,
                dataset_config=eval_config.hf_dataset_config,
            )
            rows = torch.from_numpy(np.stack(eval_ds._packed_sequences))
        except Exception as e:
            error = e
    if not dist.is_initialized():
        if error is not None:
            raise error
        return rows
    outcome: list[tuple[int, str | None]] = [
        (rows.shape[0], None if error is None else _error_summary(error))
    ]
    try:
        dist.broadcast_object_list(outcome, src=0)
    except BaseException as send_error:
        if error is None:
            send_error.add_note(f"Rank 0's outcome for {eval_set} could not be broadcast")
            raise
        error.add_note(
            f"Rank 0 could not send this error to the other ranks: {_error_summary(send_error)}"
        )
    if error is not None:
        raise error
    n_rows, reason = outcome[0]
    if reason is not None:
        raise RuntimeError(f"Rank 0 could not build {eval_set}: {reason}")
    if dist.get_rank() != 0:
        rows = torch.empty(n_rows, width, dtype=torch.long)
    on_device = rows.to(device)
    dist.broadcast(on_device, src=0)
    return on_device.cpu()


def build_eval_dataloader(config: JobConfig, runtime: RuntimeContext) -> Any | None:
    """Build the eval dataloader, or None when eval is off or unsupported.

    VLM + eval is out of scope on this branch: ``run_eval`` calls
    ``model(input_ids)``, which does not match ``VLMWrapper.forward``.

    Raises:
        ValueError: Under pipeline parallelism, the eval set gives a data-parallel
            rank less than one full batch.
        Exception: On rank 0, what building a Hugging Face eval set raised; every
            other rank then raises a ``RuntimeError`` naming it (see
            ``broadcast_hf_eval_set``).
    """
    tc = config.train
    eval_config = config.eval
    device = runtime.device
    dp_rank, dp_size = get_dp_info(runtime.device_mesh)

    build_eval, warn_vlm_eval = should_build_eval_dataloader(eval_config.enabled, config.is_vlm)
    if warn_vlm_eval:
        logger.warning(
            "eval.enabled=true is ignored for VLM configs on this branch. "
            "run_eval does not support VLMWrapper.forward yet; disabling "
            "eval for the duration of this run."
        )
    if not build_eval:
        return None

    if eval_config.dataset_path:
        eval_dataset: Any = MemoryMappedDataset(
            data_dir=eval_config.dataset_path,
            seq_len=tc.seq_len + 1,
            file_pattern=eval_config.file_pattern,
            token_dtype=eval_config.token_dtype,
        )
        logger.info(f"Eval dataset: {len(eval_dataset):,} samples from {eval_config.dataset_path}")
    elif eval_config.hf_dataset_name:
        packed = broadcast_hf_eval_set(config, eval_config.hf_dataset_name, device)
        eval_dataset = _EvalTensorDataset(packed)
        logger.info(
            f"Eval dataset: {len(eval_dataset):,} packed sequences from "
            f"{eval_config.hf_dataset_name} ({eval_config.hf_dataset_split})"
        )
    else:
        return None

    eval_sampler = DistributedSampler(
        eval_dataset,
        num_replicas=dp_size,
        rank=dp_rank,
        shuffle=False,
        seed=tc.seed,
    )
    loader = TorchDataLoader(
        eval_dataset,
        batch_size=tc.batch_size,
        sampler=eval_sampler,
        drop_last=config.distributed.pp > 1,
    )
    if config.distributed.pp > 1 and len(loader) == 0:
        raise ValueError(
            f"The eval set gives each data-parallel rank {len(eval_sampler)} samples, fewer "
            f"than train.batch_size ({tc.batch_size}); pipeline-parallel eval drops a partial "
            f"batch, so each rank needs at least one full batch."
        )
    return loader


class _EvalTensorDataset(torch.utils.data.Dataset):
    """Map-style view over broadcast eval tokens."""

    def __init__(self, data: torch.Tensor) -> None:
        self._data = data

    def __len__(self) -> int:
        return self._data.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tokens = self._data[idx]
        return {"input_ids": tokens[:-1], "labels": tokens[1:]}


def build_phase_state(config: JobConfig, data: DataPipeline, step: int) -> PhaseState:
    """Resolve data-annealing phases and apply each one active at ``step``, the run's first.

    On a mixture, every phase's weights are first checked against the sampler, whichever
    builder made it (``check_phase_weights``), so weights it would refuse stop the run before
    training, also for a phase that starts after ``max_steps``. Every phase with
    ``start_step <= step`` is then applied in order, so a phase at step 0 sets the
    ``lr_scale``, and on a mixture the sampler weights, the first step of a fresh run uses,
    and a resume re-derives the phase it stopped in. The ``lr_scale`` applies with or without
    a mixture.

    Raises:
        ValueError: The sampler refuses a phase's weights; the message names its
            ``start_step``.
    """
    phases = _configured_phases(config)

    state = PhaseState(
        phases=phases,
        original_weights=dict(data.mixture_weights),
        temperature=config.data.mix_temperature,
    )
    check_phase_weights(config, data)

    for i, phase in enumerate(phases):
        if step >= phase.start_step:
            _apply_phase(phase, state, data)
            state.next_idx = i + 1
    if state.next_idx > 0:
        logger.info(
            f"Starting step {step} in phase {state.next_idx - 1}, lr_scale={state.lr_scale}"
        )

    return state


def check_phase_weights(config: JobConfig, data: DataPipeline) -> None:
    """Refuse a data phase whose weights ``data``'s mixture sampler refuses; change nothing.

    Every phase ``config`` sets is checked with ``MixtureSampler.check_weights``, also one
    that starts after ``max_steps``, whichever builder made the sampler. A pipeline without
    a mixture is not checked.

    Raises:
        ValueError: The sampler refuses a phase's weights; the message names its
            ``start_step``.
    """
    mixture, sampler = data.mixture_dataset, data.mixture_sampler
    if mixture is None or sampler is None:
        return
    for phase in _configured_phases(config):
        weights = _phase_weights(phase, data.mixture_weights, mixture.dataset_names)
        try:
            sampler.check_weights(weights)
        except ValueError as error:
            raise _phase_refusal(phase, error) from error


def _apply_phase(phase: TrainingPhase, state: PhaseState, data: DataPipeline) -> bool:
    """Make ``phase`` the active one: its ``lr_scale``, and its weights on ``data``'s mixture.

    Returns whether it reweighted a mixture.
    """
    state.lr_scale = phase.lr_scale
    mixture, sampler = data.mixture_dataset, data.mixture_sampler
    if mixture is None or sampler is None:
        return False
    new_weights = _phase_weights(phase, state.original_weights, mixture.dataset_names)
    sampler.update_weights(new_weights, temperature=state.temperature)
    return True


def advance_phases(state: PhaseState, data: DataPipeline, step: int) -> bool:
    """Activate every phase whose ``start_step`` has been reached.

    Each one sets the active ``lr_scale``, with or without a mixture, and the sampler
    weights of ``data``'s mixture. Returns True when a phase reweighted the mixture, so the
    caller can drop the materialized data iterator and pick up the new weights; a run
    without a mixture keeps its iterator.
    """
    reweighted = False
    while state.next_idx < len(state.phases) and step >= state.phases[state.next_idx].start_step:
        phase = state.phases[state.next_idx]
        reweighted |= _apply_phase(phase, state, data)
        logger.info(
            f"Phase transition at step {step}: phase={state.next_idx}, lr_scale={state.lr_scale}"
        )
        state.next_idx += 1
    return reweighted
