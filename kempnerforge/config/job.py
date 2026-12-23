"""Top-level job configuration aggregating all sub-configs."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

from kempnerforge.config.adapter import AdapterConfig
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.data import DataConfig
from kempnerforge.config.distributed import DistributedConfig
from kempnerforge.config.eval import EvalConfig
from kempnerforge.config.metrics import MetricsConfig
from kempnerforge.config.model import (
    CORE_MODEL_TYPE,
    CORE_MOE_TYPE,
    CORE_MOE_TYPES,
    CORE_ROUTERS,
    FLEX_BLOCK_SIZE,
    ModelConfig,
)
from kempnerforge.config.optimizer import OptimizerConfig
from kempnerforge.config.profiling import ProfilingConfig
from kempnerforge.config.registry import registry
from kempnerforge.config.scheduler import SchedulerConfig
from kempnerforge.config.training import FP8_DIM_MULTIPLE, TrainConfig
from kempnerforge.config.video import VideoConfig
from kempnerforge.config.vision import VisionEncoderConfig
from kempnerforge.config.vlm import CrossAttentionConfig, MoMaConfig, VLMConfig

_HF_VISION_ENCODER_TYPES = frozenset({"siglip2", "clip"})

_VIDEO_INSTEAD_OF_DATA_HF_FIELDS = {
    "hf_dataset_name": "set video.data_root and video.dataset_name instead",
    "hf_dataset_config": "no [video] counterpart",
    "hf_dataset_split": "set video.split instead",
    "hf_dataset_text_field": "no [video] counterpart",
    "hf_dataset_image_field": "no [video] counterpart",
    "hf_dataset_prompt_field": "set video.prompt instead, one instruction for every clip",
    "hf_image_size": "set video.frame_size instead",
    "hf_streaming": "no [video] counterpart",
}

_TOKEN_SHARD_FIELDS = frozenset({"file_pattern", "token_dtype"})

_VLM_UNREAD_DATA_FIELDS = _TOKEN_SHARD_FIELDS | {"dataset_path", "mix_temperature"}


def _set_away_from_default(value: object, default: object) -> bool:
    """Whether ``value`` departs from ``default``; ``""`` is unset where the default is ``None``."""
    return bool(value) if default is None else value != default


def _unread_data_settings(data: DataConfig, names: frozenset[str]) -> tuple[str, str]:
    """The fields of ``data`` named in ``names`` that depart from their defaults, for an error.

    Returns them as ``"data.<name> = <value>"`` and their defaults as ``"<name> = <default>"``,
    each joined with ``", "`` in the order ``DataConfig`` declares them; two empty strings when
    every such field keeps its default.
    """
    changed = [
        spec
        for spec in fields(DataConfig)
        if spec.name in names and _set_away_from_default(getattr(data, spec.name), spec.default)
    ]
    settings = ", ".join(f"data.{spec.name} = {getattr(data, spec.name)!r}" for spec in changed)
    defaults = ", ".join(f"{spec.name} = {spec.default!r}" for spec in changed)
    return settings, defaults


def _arch_of(vlm: VLMConfig) -> str:
    """The arch of ``vlm``'s class, which is what the parallelism checks act on.

    The instance's ``arch`` field can name another arch after an assignment to
    it, which ``__post_init__`` does not see; the loader rejects a ``--vlm.arch``
    override that would need another class.
    """
    return type(vlm).declared_arch()


def _refuse_unregistered(
    setting: str, name: str, category: str, core: Collection[str], what: str
) -> None:
    """Refuse ``name``, the value of ``setting``, unless ``category`` registers it.

    ``core`` holds the names core's own modules register under ``category``, which pass
    whatever was imported. Any other name must be registered by the time the config is
    built, as a plugin's is once ``load_config`` imports the modules listed in ``plugins``.
    ``what`` names the component in the error, such as ``"model"``.

    Raises:
        ValueError: ``name`` is not registered; the message lists the names that are.
    """
    registered = sorted({*core, *registry.list(category)})
    if name not in registered:
        raise ValueError(
            f"{setting} = {name!r} is not registered under {category!r}. Registered "
            f"{category!r} names: {registered}. A plugin's {what} is registered once the "
            "module that registers it is imported, as load_config does for the modules "
            "listed in 'plugins'."
        )


def _held_dataclasses(config: Any) -> list[Any]:
    """The dataclass instances the fields of ``config`` hold, alone or in a list or tuple."""
    held: list[Any] = []
    for spec in fields(config):
        value = getattr(config, spec.name)
        for item in value if isinstance(value, list | tuple) else (value,):
            if is_dataclass(item) and not isinstance(item, type):
                held.append(item)
    return held


def _check_again(section: Any) -> None:
    """Run again the checks ``section`` and the dataclasses it holds ran when they were built.

    The dataclasses it holds go first, as they were built first. A class whose
    ``__post_init__`` also fills a default, converts a value or logs a warning keeps its
    checks in a ``check`` method, which runs in its place; any other ``__post_init__``
    only checks, so it runs again.
    """
    for held in _held_dataclasses(section):
        _check_again(held)
    check = getattr(section, "check", None) or getattr(section, "__post_init__", None)
    if check is not None:
        check()


@dataclass
class JobConfig:
    """Top-level configuration aggregating all sub-configs.

    The VLM stack lives as three sibling top-level sections,
    ``[vision_encoder]`` / ``[adapter]`` / ``[vlm]``. A pure text run
    leaves all three at ``None`` and writes only ``[model]`` (plus the
    other operational sections). A VLM run sets ``[vlm]`` and is
    required to provide ``[vision_encoder]``; ``[adapter]`` defaults to
    the registered 2-layer MLP and may be omitted.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    vision_encoder: VisionEncoderConfig | None = None
    adapter: AdapterConfig | None = None
    vlm: VLMConfig | None = None
    video: VideoConfig | None = None
    plugins: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Give a VLM run without ``[adapter]`` the default one, then run ``check``.

        A Hugging Face vision encoder with ``feature_dim`` or ``num_tokens`` set then logs a
        warning, since either overrides the dims the encoder probes.
        """
        if self.vlm is not None and self.adapter is None:
            self.adapter = AdapterConfig()
        self.check()
        encoder = self.vision_encoder
        if (
            self.vlm is not None
            and encoder is not None
            and encoder.type in _HF_VISION_ENCODER_TYPES
            and (encoder.feature_dim > 0 or encoder.num_tokens > 0)
        ):
            import logging

            overrides = []
            if encoder.feature_dim > 0:
                overrides.append(f"feature_dim={encoder.feature_dim}")
            if encoder.num_tokens > 0:
                overrides.append(f"num_tokens={encoder.num_tokens}")
            logging.getLogger(__name__).warning(
                "vision_encoder.type=%r is HF-backed and probes its own dims; "
                "setting %s overrides the probe and may desync from the loaded "
                "model. Leave both at 0 to use the probed values; feature_dim is "
                "needed only for a model whose config has no hidden_size.",
                encoder.type,
                " and ".join(overrides),
            )

    def check(self) -> None:
        """Cross-section invariants that fire at construction time.

        ``validate(world_size)`` covers checks that depend on the
        distributed world size; everything that is decidable from the
        config alone runs here so loader-time mistakes surface before
        any distributed init. ``load_config`` builds the config once, from
        the TOML with the command-line overrides laid over it, so these
        checks read both layers together. ``__post_init__`` runs them once a
        VLM run has its default adapter, and ``validate`` runs them again for a
        value assigned after construction; they set nothing.
        """
        if not isinstance(self.plugins, list) or not all(isinstance(p, str) for p in self.plugins):
            raise ValueError(f"plugins must be a list of module paths (got {self.plugins!r})")

        if self.data.hf_max_images != 1:
            if self.vlm is None or self.video is not None:
                raise ValueError(
                    "data.hf_max_images applies to VLM image runs, not text runs or [video]"
                )
            if self.vlm.arch != "joint_decoder":
                raise ValueError(
                    "data.hf_max_images != 1 requires vlm.arch='joint_decoder' (got "
                    f"{self.vlm.arch!r}); only its inline route places several images per document"
                )
            if self.train.is_fp8:
                raise ValueError(
                    "data.hf_max_images != 1 is not supported with train.compute_precision='fp8'"
                )
            if self.model.sdpa_backend == "flash" and self.model.attention_backend == "sdpa":
                raise ValueError(
                    "data.hf_max_images != 1 is not supported with model.sdpa_backend='flash'"
                )

        if self.video is not None:
            if self.vlm is None:
                raise ValueError(
                    "[video] is set but [vlm] is missing; video training runs through "
                    "the VLM wrapper, so a [vlm] section (and [vision_encoder]) is required."
                )
            if self.vlm.tile_grid:
                raise ValueError(
                    "vlm.tile_grid tiles the image path, but [video] is set; a video run "
                    "samples frames instead, so leave vlm.tile_grid at 0"
                )

        if self.vlm is not None:
            if self.vision_encoder is None:
                raise ValueError(
                    "[vlm] is set but [vision_encoder] is missing; a VLM run requires a "
                    "vision encoder section."
                )
            if self.adapter is None:
                raise ValueError(
                    "[vlm] is set but adapter is None; a VLM run requires an adapter, which "
                    "is AdapterConfig() when the config is built without [adapter]."
                )
            if self.vision_encoder.num_tokens > 0:
                per_frame = self.adapter.output_num_tokens(self.vision_encoder.num_tokens)
                visual_tokens = self.views_per_sample * self.images_per_document * per_frame
                residual_image_tokens = self.vlm.residual_stream_image_tokens(visual_tokens)
                required = residual_image_tokens + self.vlm.max_text_len
                if self.model.max_seq_len < required:
                    raise ValueError(
                        f"model.max_seq_len ({self.model.max_seq_len}) insufficient for VLM: "
                        f"residual_image_tokens ({residual_image_tokens}) + "
                        f"vlm.max_text_len ({self.vlm.max_text_len}) = {required}"
                    )

        if self.data.pack_sequences and self.vlm is not None:
            if self.video is not None:
                raise ValueError("data.pack_sequences is not supported with [video]")
            if self.vlm.arch != "joint_decoder":
                raise ValueError(
                    "data.pack_sequences on a VLM run requires vlm.arch='joint_decoder' "
                    f"(got {self.vlm.arch!r}); the other arches place image tokens as a "
                    "prefix only"
                )
            if self.train.is_fp8:
                raise ValueError(
                    "data.pack_sequences on a VLM run does not support "
                    "train.compute_precision='fp8': the packed head runs over the batch's text "
                    "tokens, whose count is the inner dimension of the head's FP8 "
                    f"weight-gradient GEMM and must be a multiple of {FP8_DIM_MULTIPLE}"
                )

        if self.optimizer.lr_multipliers:
            if self.vlm is None:
                raise ValueError(
                    "optimizer.lr_multipliers names modules of vlm.module_patterns, so it needs "
                    "a [vlm] section"
                )
            unknown = sorted(set(self.optimizer.lr_multipliers) - set(self.vlm.module_patterns))
            if unknown:
                raise ValueError(
                    f"optimizer.lr_multipliers names unknown modules {unknown}; the modules of "
                    f"vlm.module_patterns are {sorted(self.vlm.module_patterns)}"
                )

        if self.model.attention_backend == "flex" and self.train.seq_len < FLEX_BLOCK_SIZE:
            raise ValueError(
                f"attention_backend='flex' requires train.seq_len >= {FLEX_BLOCK_SIZE}, "
                f"got {self.train.seq_len}. Use attention_backend='sdpa' for shorter sequences."
            )

        if self.train.global_batch_size is not None and self.distributed.pp > 1:
            raise ValueError(
                f"train.global_batch_size = {self.train.global_batch_size} is not supported "
                f"with pipeline parallelism (distributed.pp = {self.distributed.pp}): there "
                "train.grad_accum_steps is the pipeline schedule's microbatch count, so it is "
                "not derived from the global batch. Unset train.global_batch_size and set "
                "train.grad_accum_steps, or set distributed.pp = 1."
            )

        self._check_nan_rollbacks()
        self._check_model_type()
        self._check_moe_names()
        self._check_sliding_window()

    def _check_nan_rollbacks(self) -> None:
        """Refuse automatic NaN rollbacks that retention or a freeze schedule would break.

        With ``train.nan_max_rollbacks`` set, ``train.nan_rollback_depth`` may not exceed a
        positive ``checkpoint.keep_last_n``, which would prune the checkpoint it names, and a VLM
        run may have no ``vlm.freeze_schedule``, whose stages a rollback does not undo.
        ``__post_init__`` runs this, and ``validate`` again for a config changed after it was
        built. A ``keep_last_n`` equal to the depth passes, but retention also counts the
        emergency checkpoints a rollback skips, so after a shutdown inside a run of NaN steps the
        rollback can find fewer checkpoints than the depth and go back to a newer one, with a
        WARNING (see ``CheckpointManager.rewind``); one above the depth leaves room for them.
        """
        tc = self.train
        if not tc.nan_max_rollbacks:
            return
        keep = self.checkpoint.keep_last_n
        if 0 < keep < tc.nan_rollback_depth:
            raise ValueError(
                f"train.nan_rollback_depth = {tc.nan_rollback_depth} rolls back to the "
                f"checkpoint {tc.nan_rollback_depth - 1} before the newest, but "
                f"checkpoint.keep_last_n = {keep} keeps only the newest {keep}. Raise "
                f"keep_last_n above {tc.nan_rollback_depth}, since retention also counts the "
                "emergency checkpoints a rollback skips, or set it to 0 to keep every checkpoint."
            )
        if self.vlm is not None and self.vlm.freeze_schedule:
            raise ValueError(
                "train.nan_max_rollbacks is not supported with vlm.freeze_schedule: a rollback "
                "to a checkpoint saved before a freeze stage would not undo the stage. Set "
                "nan_max_rollbacks to 0."
            )

    def _check_sliding_window(self) -> None:
        """Refuse ``model.sliding_window`` on a VLM run.

        The window is built and tested for text runs only. Under Joint-Decoder, MoT and
        MoMa the image tokens sit in the residual stream before the text, so text more
        than ``sliding_window`` positions past them would no longer see the image.
        Cross-Attention keeps the image tokens out of the residual stream, so the window
        would narrow only its text self-attention, which is untested. ``__post_init__``
        runs this, and ``validate`` again for a config changed after it was built.

        Raises:
            ValueError: ``model.sliding_window`` is set and ``[vlm]`` is present.
        """
        window = self.model.sliding_window
        if window is None or self.vlm is None:
            return
        if self.vlm.arch == "cross_attention":
            reason = (
                "Cross-Attention keeps the image tokens out of the residual stream, so the "
                "window would narrow only its text self-attention, which is untested."
            )
        else:
            reason = (
                "Under Joint-Decoder, MoT and MoMa the image tokens sit in the residual stream "
                f"before the text, so text more than {window} positions past them would no "
                "longer see the image."
            )
        raise ValueError(
            f"model.sliding_window = {window} is not supported with [vlm] "
            f"(vlm.arch={self.vlm.arch!r}): the window is built and tested for text runs "
            f"only. {reason} Remove model.sliding_window or train without [vlm]."
        )

    def _check_model_type(self) -> None:
        """Refuse a ``model.model_type`` the run could not build.

        The name must be registered under ``model``: core's ``CORE_MODEL_TYPE`` passes
        whatever was imported, and a plugin's model once the module that registers it is
        imported, as ``load_config`` does for ``plugins`` before it builds the config. Only
        a text run without pipeline parallelism looks the name up; a VLM run and a
        pipeline-parallel run build core's ``Transformer``, so any other name is refused
        there. ``__post_init__`` runs this, and ``validate`` again for a config changed
        after it was built.

        Raises:
            ValueError: The name is not registered (the message lists those that are), or
                it is not ``CORE_MODEL_TYPE`` on a VLM or pipeline-parallel run (the message
                names the setting, that run and the run that honors it).
        """
        _refuse_unregistered(
            "model.model_type", self.model.model_type, "model", (CORE_MODEL_TYPE,), "model"
        )
        if self.model.model_type != CORE_MODEL_TYPE and (self.is_vlm or self.distributed.pp > 1):
            if self.is_vlm:
                run = "[vlm]: a VLM run builds the built-in Transformer inside the VLM wrapper"
                instead = "without [vlm]"
            else:
                run = (
                    f"pipeline parallelism (distributed.pp = {self.distributed.pp}): a "
                    "pipeline-parallel run builds each stage from the built-in Transformer's blocks"
                )
                instead = "with distributed.pp = 1"
            raise ValueError(
                f"model.model_type = {self.model.model_type!r} is not supported with {run} and "
                "never looks model.model_type up, so it would train another model than the one "
                "named. Only a text run without pipeline parallelism builds the model that "
                f"model.model_type names. Set model.model_type = {CORE_MODEL_TYPE!r}, or train "
                f"the named model {instead}."
            )

    def _check_fp8_pipeline_stages(self) -> None:
        """Refuse an FP8 pipeline in which a stage would convert none of its Linears.

        Each stage is built on the meta device as ``build_model`` builds it, and
        ``float8_linear_counts`` runs the build's float8 filter on it with the TP degree: a
        stage runs tensor parallelism without sequence parallelism, so its attention and MLP
        projections split across the TP ranks and the last stage's output head stays whole.
        ``apply_float8`` refuses a stage that would convert no Linear, but only at build, once
        the process groups exist, and only that stage's ranks would get its reason:
        ``build_model`` fails the other ranks with an error that names those ranks alone.
        Here every rank gets the reason first. Building the stages logs nothing.

        Raises:
            ValueError: A stage would keep every Linear in high precision; the message names
                the stage, its blocks and the dimensions that keep them there.
        """
        import logging

        import torch

        from kempnerforge.distributed.parallel import float8_linear_counts
        from kempnerforge.distributed.pipeline_parallel import (
            build_stage_module,
            compute_layer_assignment,
        )

        pp, tp = self.distributed.pp, self.distributed.tp
        stage_logger = logging.getLogger("kempnerforge.distributed.pipeline_parallel")
        level = stage_logger.level
        stage_logger.setLevel(logging.WARNING)
        try:
            ranges = compute_layer_assignment(self.model.n_layers, pp)
            for stage_id, (start, end) in enumerate(ranges):
                with torch.device("meta"):
                    stage = build_stage_module(self.model, stage_id, pp)
                converted, total, kept = float8_linear_counts(stage, tp=tp)
                if not total or converted:
                    continue
                blocks = f"block {start}" if end - start == 1 else f"blocks {start} to {end - 1}"
                head = " and the output head" if stage_id == pp - 1 else ""
                degrees = f"distributed.pp={pp}" + (f", distributed.tp={tp}" if tp > 1 else "")
                raise ValueError(
                    f"train.compute_precision='fp8' with pipeline parallelism ({degrees}) needs "
                    f"every stage to run some Linear in FP8, but stage {stage_id} ({blocks}{head}) "
                    f"would keep all {total} of its Linear layers in high precision: "
                    "torch._scaled_mm needs both dimensions of a Linear's weight on each rank "
                    f"divisible by {FP8_DIM_MULTIPLE}, and these are not: {kept}. The build "
                    "would refuse that stage on its ranks and stop the run. Make those "
                    f"dimensions multiples of {FP8_DIM_MULTIPLE} (times distributed.tp for a "
                    "dimension tensor parallelism splits), or train in bf16."
                )
        finally:
            stage_logger.setLevel(level)

    def _check_moe_names(self) -> None:
        """Refuse a ``model.moe.type`` or ``model.moe.router`` the run could not build.

        On an MoE model each name must be registered, ``type`` under ``moe`` and ``router``
        under ``router``, as ``_check_model_type`` requires of ``model.model_type``: core's
        ``CORE_MOE_TYPES`` and ``CORE_ROUTERS`` pass whatever was imported. ``latent_dim``
        must fit ``type`` and ``model.dim`` (``MoEConfig.validate_latent_dim``). A dense model
        (``model.moe.num_experts = 0``) checks none of these. A MoMa run builds its experts
        without the ``moe`` registry, so it refuses any ``type`` but ``CORE_MOE_TYPE``.
        ``__post_init__`` runs this, and ``validate`` again for a config changed after it was
        built.

        Raises:
            ValueError: A name is not registered (the message lists those that are), a
                MoMa run names another MoE type, or ``model.moe.latent_dim`` does not fit.
        """
        moe = self.model.moe
        if isinstance(self.vlm, MoMaConfig) and moe.type != CORE_MOE_TYPE:
            raise ValueError(
                f"model.moe.type = {moe.type!r} is not supported with "
                f"vlm.arch={_arch_of(self.vlm)!r}: MoMa builds its expert groups from "
                "vlm.moma_experts_per_modality and never looks model.moe.type up, so it would "
                "train other experts than the ones named. Set model.moe.type = "
                f"{CORE_MOE_TYPE!r}, or train the named MoE layer under another vlm.arch with "
                "model.moe.num_experts > 0."
            )
        if not self.model.is_moe:
            return
        _refuse_unregistered("model.moe.type", moe.type, "moe", CORE_MOE_TYPES, "MoE layer")
        _refuse_unregistered("model.moe.router", moe.router, "router", CORE_ROUTERS, "router")
        moe.validate_latent_dim(self.model.dim)

    @property
    def images_per_document(self) -> int:
        """Images one document may hold: the image cap, or one clip on a video run."""
        if self.video is not None:
            return 1
        return self.data.hf_max_images

    @property
    def is_vlm(self) -> bool:
        """Whether this job builds a ``VLMWrapper`` around the text backbone."""
        return self.vlm is not None

    @property
    def is_video(self) -> bool:
        """Whether this job trains on a video dataset (a VLM sub-mode)."""
        return self.video is not None

    @property
    def views_per_sample(self) -> int:
        """Images the encoder sees per sample: a clip's frames, a tiled image's views, or one."""
        if self.video is not None:
            return self.video.max_frames
        if self.vlm is not None:
            return self.vlm.views_per_image
        return 1

    def masks_frames_in_backend_attention(self) -> bool:
        """Whether a frame mask reaches self-attention that runs under ``model.sdpa_backend``.

        The modality strategy, which the vlm section's ``arch`` picks, masks padded frames in
        self-attention under Joint-Decoder, MoT and MoMa; Cross-Attention masks them in its
        cross-attention layers only. The model's attention, which the section's class picks,
        runs SDPA under the configured backend except under MoT. A section whose ``arch`` an
        override changed is judged by both.
        """
        if self.vlm is None:
            return False
        masks = self.vlm.arch in ("joint_decoder", "mot", "moma")
        return masks and _arch_of(self.vlm) != "mot"

    def check_flash_attention_masks(self) -> None:
        """Refuse ``sdpa_backend="flash"`` for a training run whose batches carry a mask.

        PyTorch's CUDA FlashAttention kernel takes no attention mask. Under
        ``attention_backend="sdpa"``, packed rows mask their documents from each other
        where a run reads them from a dataset, and ``model.sliding_window`` masks the keys
        outside the window, unless it is at least ``model.max_seq_len`` and so never binds;
        flex turns both into a block mask, since it trains on at least ``FLEX_BLOCK_SIZE``
        tokens. The padded frames of a video run are masked
        under either backend where ``masks_frames_in_backend_attention`` says so:
        Joint-Decoder and MoMa. The training
        setup calls this on CUDA, after the CLI overrides and before the process group
        starts. Evaluation and generation are not checked at setup: on CUDA, a forward
        there that passes a dense mask to ``Attention``, such as video evaluation's frame
        mask under Joint-Decoder or MoMa, or a sliding window over fewer than
        ``FLEX_BLOCK_SIZE`` tokens under flex, raises the ``ValueError`` from
        ``Attention.forward``.

        Raises:
            ValueError: The run would train with ``sdpa_backend="flash"`` and a mask.
        """
        if self.model.sdpa_backend != "flash":
            return
        data = self.data
        masked = None
        if (
            data.pack_sequences
            and self.model.attention_backend == "sdpa"
            and (self.is_vlm or data.datasets or data.dataset_path or data.hf_dataset_name)
        ):
            masked = "data.pack_sequences, which masks the documents of a row from each other"
        elif self.video is not None and self.masks_frames_in_backend_attention():
            assert self.vlm is not None
            masked = f"[video] on vlm.arch={self.vlm.arch!r}, which masks padded frames"
        elif (
            self.model.sliding_window is not None
            and self.model.sliding_window < self.model.max_seq_len
            and self.model.attention_backend == "sdpa"
        ):
            masked = (
                f"model.sliding_window = {self.model.sliding_window} under "
                "attention_backend='sdpa', which masks the keys outside the window"
            )
        if masked is not None:
            raise ValueError(
                f"model.sdpa_backend='flash' is not supported with {masked}: PyTorch's "
                "FlashAttention kernel takes no attention mask on CUDA. Use another "
                "sdpa_backend, such as 'auto'."
            )

    def validate(self, world_size: int = 1, *, training: bool = True) -> None:
        """Run cross-config validations that depend on the world size.

        ``training=False`` is for a job that computes no gradient and builds the whole model
        on every rank, with no pipeline stages (``scripts/eval.py``). It skips the checks that
        concern only a training run, such as a bf16 gradient reduce without a data-parallel
        mesh, or an FP8 pipeline stage that would convert no Linear
        (``_check_fp8_pipeline_stages``), and checks that tp divides ``train.seq_len`` under
        sequence parallelism whatever ``distributed.pp`` is; a training run checks that only at
        ``distributed.pp = 1``, since its pipeline stages run without sequence parallelism.

        Each section's own checks, with those of the dataclasses it holds, run first, then
        ``check``, as when the config was built, so a value assigned after construction is
        refused before the process group starts. They set, convert and log nothing.
        """
        for section in _held_dataclasses(self):
            _check_again(section)
        self.check()
        self.distributed.validate_world_size(world_size)

        if self.train.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"train.seq_len ({self.train.seq_len}) exceeds "
                f"model.max_seq_len ({self.model.max_seq_len})"
            )

        if self.model.tie_embeddings and self.distributed.pp > 1:
            raise ValueError(
                "Tied embeddings are not supported with pipeline parallelism "
                "(embedding and output head must be on different stages)"
            )

        if (
            not self.is_vlm
            and not self.data.datasets
            and self.data.dataset_path
            and self.data.hf_dataset_name
        ):
            raise ValueError(
                f"Set only one of data.dataset_path = {self.data.dataset_path!r} and "
                f"data.hf_dataset_name = {self.data.hf_dataset_name!r}: this run would train on "
                "data.dataset_path and ignore data.hf_dataset_name. Clear one on the command "
                "line: --data.dataset_path= to train on data.hf_dataset_name, or "
                "--data.hf_dataset_name= to train on data.dataset_path."
            )

        if self.eval.dataset_path and self.eval.hf_dataset_name:
            raise ValueError(
                f"Set only one of eval.dataset_path = {self.eval.dataset_path!r} and "
                f"eval.hf_dataset_name = {self.eval.hf_dataset_name!r}: evaluation, in the "
                "training loop or in scripts/eval.py, would read eval.dataset_path and ignore "
                "eval.hf_dataset_name. Clear one on the command line: --eval.dataset_path= to "
                "evaluate on eval.hf_dataset_name, or --eval.hf_dataset_name= to evaluate on "
                "eval.dataset_path."
            )

        if self.eval.enabled and not self.eval.dataset_path and not self.eval.hf_dataset_name:
            raise ValueError(
                "eval.enabled is True but no eval data source is configured. "
                "Set eval.dataset_path or eval.hf_dataset_name."
            )

        if (
            training
            and self.eval.enabled
            and self.distributed.pp > 1
            and self.eval.steps % self.train.grad_accum_steps
        ):
            raise ValueError(
                f"eval.steps ({self.eval.steps}) must be a multiple of train.grad_accum_steps "
                f"({self.train.grad_accum_steps}) under pipeline parallelism: eval runs its "
                f"batches through the training schedule, grad_accum_steps at a time."
            )

        weighted = self.data.mixture_weight_fields()
        if self.is_vlm:
            unread = (["data.datasets"] if self.data.datasets else []) + weighted
            if unread:
                source = (
                    "[video]"
                    if self.is_video
                    else "data.hf_dataset_name and the other data.hf_* fields"
                )
                lr_scale = "; a data phase's lr_scale applies without a mixture" if weighted else ""
                raise ValueError(
                    "A VLM run never builds a [[data.datasets]] mixture (it reads its data from "
                    f"{source}), so these [data] fields would be ignored: {', '.join(unread)}. "
                    f"Remove them{lr_scale}."
                )
        elif weighted and not self.data.datasets:
            raise ValueError(
                f"{', '.join(weighted)} would reweight a [[data.datasets]] mixture, but this run "
                "has none (data.datasets is empty), so the weights would be ignored. List the "
                "sources as [[data.datasets]] tables or remove the weights; a data phase's "
                "lr_scale applies without a mixture."
            )
        shared = [
            " and ".join(f"data.datasets[{i}]" for i in indices) + f" share the name {name!r}"
            for name, indices in self.data.duplicate_mixture_names().items()
        ]
        if shared:
            raise ValueError(
                f"{', '.join(shared)}; the mixture knows each [[data.datasets]] source by its "
                "name (a source without a name goes by its path or hf_name), so these sources "
                "would take one weight once a data phase starts, and their per-source metrics "
                "would share one name. Give each source its own name."
            )
        unknown = self.data.unknown_mixture_weight_keys()
        if unknown:
            named = ", ".join(
                f"{field} names unknown sources {keys}" for field, keys in unknown.items()
            )
            sources = [source.mixture_name for source in self.data.datasets]
            raise ValueError(
                f"{named}; the [[data.datasets]] sources are {sources} (a source without a name "
                "goes by its path or hf_name), and a weight for an unknown source would be "
                "ignored."
            )
        if self.is_vlm:
            unread = (
                _VLM_UNREAD_DATA_FIELDS
                if self.is_video
                else _VLM_UNREAD_DATA_FIELDS | {"hf_streaming"}
            )
            settings, reset = _unread_data_settings(self.data, unread)
            if settings:
                reads = (
                    "A [video] run reads its data from [video]"
                    if self.is_video
                    else "An image VLM run loads the whole data.hf_dataset_name split into a "
                    "map-style dataset"
                )
                raise ValueError(
                    f"{reads} and builds no [[data.datasets]] mixture, so these [data] fields "
                    f"would be ignored: {settings}. Leave them at their defaults ({reset})."
                )
        else:
            if self.data.hf_streaming and (self.data.datasets or self.data.dataset_path):
                reads = (
                    "builds a [[data.datasets]] mixture, which loads each hf_name source whole"
                    if self.data.datasets
                    else "reads data.dataset_path"
                )
                raise ValueError(
                    "data.hf_streaming = True streams only a run on data.hf_dataset_name alone, "
                    f"but this run {reads}, so it would be ignored. Leave data.hf_streaming at "
                    "False."
                )
            if not self.data.datasets and self.data.mix_temperature != 1.0:
                if self.data.dataset_path:
                    reads = "reads data.dataset_path"
                elif self.data.hf_dataset_name:
                    reads = "reads data.hf_dataset_name"
                else:
                    reads = "trains on random tokens, with no data source,"
                streaming = (
                    " with data.hf_streaming at False, since a mixture does not stream,"
                    if self.data.hf_streaming
                    else ""
                )
                raise ValueError(
                    f"data.mix_temperature = {self.data.mix_temperature!r} would scale the "
                    f"weights of a [[data.datasets]] mixture, but this run {reads} and builds "
                    "none, so it would be ignored. List the sources as [[data.datasets]] tables"
                    f"{streaming} or leave data.mix_temperature at 1.0."
                )
            shards = any(source.path for source in self.data.datasets) or (
                not self.data.datasets and bool(self.data.dataset_path)
            )
            settings, reset = _unread_data_settings(self.data, _TOKEN_SHARD_FIELDS)
            if settings and not shards and (self.data.datasets or self.data.hf_dataset_name):
                reads = (
                    "builds a [[data.datasets]] mixture of hf_name sources only"
                    if self.data.datasets
                    else "reads data.hf_dataset_name"
                )
                raise ValueError(
                    f"These [data] fields describe token shards, but this run {reads}, so they "
                    f"would be ignored: {settings}. Leave them at their defaults ({reset})."
                )
        if self.is_vlm or not self.data.datasets:
            if self.data.anneal_weights:
                raise ValueError(
                    "data.anneal_weights would be ignored: the annealing shortcut reweights a "
                    "[[data.datasets]] mixture, which this run does not build. Remove "
                    "data.anneal_weights."
                )
            if self.data.anneal_start_step > 0:
                raise ValueError(
                    f"data.anneal_start_step = {self.data.anneal_start_step} would be ignored: "
                    "the annealing shortcut reweights a [[data.datasets]] mixture, which this run "
                    "does not build. Remove data.anneal_start_step."
                )
        if self.data.anneal_weights and self.data.phases:
            raise ValueError(
                "data.anneal_weights would be ignored: data.phases take the place of the "
                "annealing shortcut. Give the weights to a phase's dataset_weights, or remove "
                "data.anneal_weights."
            )
        if self.data.anneal_weights and self.data.anneal_start_step == 0:
            raise ValueError(
                "data.anneal_weights would be ignored: data.anneal_start_step is 0, and the "
                "annealing shortcut makes its phase only from both fields. Set "
                "data.anneal_start_step to the step the weights apply from, or remove "
                "data.anneal_weights."
            )
        if self.data.anneal_start_step > 0 and not self.data.anneal_weights:
            raise ValueError(
                f"data.anneal_start_step = {self.data.anneal_start_step} would be ignored: "
                "data.anneal_weights is empty, and the annealing shortcut makes its phase only "
                "from both fields. Set data.anneal_weights to the weights that apply from that "
                "step, or leave data.anneal_start_step at 0."
            )

        if self.train.fp32_master_weights and self.model.is_moe:
            resolved = self.distributed.resolve(world_size)
            if max(resolved.dp_replicate, resolved.dp_shard, resolved.tp, resolved.ep) == 1:
                raise ValueError(
                    "train.fp32_master_weights with an MoE model needs a mesh FSDP2 wraps "
                    "(more than one GPU): without one the forward runs under torch.autocast, "
                    "the expert inputs stay fp32 and the experts lose grouped GEMM. Turn "
                    "fp32_master_weights off or train on more than one GPU."
                )

        unwrapped = [
            f"{field} = 'bf16'"
            for field, dtype in (
                ("train.grad_reduce_dtype", self.train.grad_reduce_dtype),
                (
                    "vision_encoder.grad_reduce_dtype",
                    self.vision_encoder.grad_reduce_dtype
                    if self.is_vlm and self.vision_encoder is not None
                    else "fp32",
                ),
            )
            if dtype != "fp32"
        ]
        if training and unwrapped:
            resolved = self.distributed.resolve(world_size)
            if max(resolved.dp_replicate, resolved.dp_shard, resolved.tp, resolved.ep) == 1:
                raise ValueError(
                    f"{' and '.join(unwrapped)} has no effect: FSDP2 does not wrap the model "
                    "without a data-parallel mesh (one GPU, or a pp-only mesh), so no gradient "
                    "is reduced. Leave it 'fp32'."
                )

        if self.model.is_moe and self.train.compile_model:
            import logging

            logging.getLogger(__name__).warning(
                "torch.compile is not yet optimized for MoE dispatch (data-dependent shapes "
                "cause graph breaks). Set compile_model=false for MoE models."
            )

        if self.distributed.tp > 1:
            if self.vlm is not None and not self.vlm.supports_tensor_parallel:
                raise ValueError(
                    f"vlm.arch={_arch_of(self.vlm)!r} does not support tensor parallelism "
                    f"(distributed.tp={self.distributed.tp}): "
                    f"{self.vlm.tensor_parallel_refusal} Set distributed.tp = 1."
                )
            if (
                self.vlm is not None
                and self.distributed.pp == 1
                and self.model.tp_sequence_parallel
            ):
                ways = (
                    "tied embeddings give (MoMa keeps model.moe.num_experts = 0)"
                    if isinstance(self.vlm, MoMaConfig)
                    else "an MoE model or tied embeddings give"
                )
                fails = (
                    "the cross-attention blocks, which read the image features, have no "
                    "sequence-parallel plan, so apply_tensor_parallel refuses them"
                    if isinstance(self.vlm, CrossAttentionConfig)
                    else "the first forward then fails on mixed torch.Tensor and DTensor operands"
                )
                raise ValueError(
                    f"vlm.arch={_arch_of(self.vlm)!r} does not support tensor parallelism with "
                    f"sequence parallelism on (distributed.tp={self.distributed.tp}): tensor "
                    "parallelism shards the activations along the sequence for a dense model "
                    f"with untied embeddings, and {fails}. Set distributed.tp = 1. This arch "
                    "runs under tensor parallelism only with sequence parallelism off, which "
                    f"{ways}."
                )
            if self.model.n_heads % self.distributed.tp != 0:
                raise ValueError(
                    f"n_heads ({self.model.n_heads}) must be divisible by "
                    f"tp ({self.distributed.tp})"
                )
            if self.model.n_kv_heads and self.model.n_kv_heads % self.distributed.tp != 0:
                raise ValueError(
                    f"n_kv_heads ({self.model.n_kv_heads}) must be divisible by "
                    f"tp ({self.distributed.tp})"
                )
            if (
                (self.distributed.pp == 1 or not training)
                and self.model.tp_sequence_parallel
                and self.train.seq_len % self.distributed.tp != 0
            ):
                raise ValueError(
                    f"train.seq_len ({self.train.seq_len}) must be divisible by "
                    f"tp ({self.distributed.tp}): tensor parallelism runs this model with "
                    "sequence parallelism, which gives every tp rank an equal slice of each "
                    "sequence between blocks. Change train.seq_len or distributed.tp."
                )
            if isinstance(self.vlm, CrossAttentionConfig):
                ca_heads = self.vlm.resolved_heads(self.model.n_heads)
                for name, heads in zip(("n_heads", "n_kv_heads"), ca_heads, strict=True):
                    if heads % self.distributed.tp != 0:
                        raise ValueError(
                            f"vlm.cross_attention_{name} ({heads}) must be divisible by "
                            f"tp ({self.distributed.tp})"
                        )
                ffn = self.model.computed_ffn_hidden_dim
                if ffn % self.distributed.tp != 0:
                    width = str(ffn)
                    if self.model.ffn_hidden_dim is None:
                        width += ", derived from model.dim"
                    raise ValueError(
                        f"model.ffn_hidden_dim ({width}) must be divisible by "
                        f"tp ({self.distributed.tp}): tensor parallelism splits the hidden dim "
                        "of each cross-attention block's MLP across the tp ranks"
                    )
            if isinstance(self.vlm, MoMaConfig):
                expert = self.model.computed_expert_ffn_hidden_dim
                if expert % self.distributed.tp != 0:
                    raise ValueError(
                        f"model.computed_expert_ffn_hidden_dim ({expert}) must be divisible by "
                        f"tp ({self.distributed.tp}): tensor parallelism splits the hidden dim "
                        "of each MoMa expert across the tp ranks. It is model.ffn_hidden_dim "
                        "(or the width derived from model.dim) times "
                        "model.moe.expert_ffn_multiplier, rounded to a multiple of 16."
                    )

        if self.train.is_fp8 and self.model.dim % FP8_DIM_MULTIPLE:
            raise ValueError(
                f"train.compute_precision='fp8' needs model.dim divisible by {FP8_DIM_MULTIPLE} "
                f"(got {self.model.dim}): torch._scaled_mm needs both dimensions of an FP8 "
                f"weight divisible by {FP8_DIM_MULTIPLE}, and every attention and MLP "
                "projection and the output head has model.dim on one side, so no layer would "
                f"run in FP8. Use a multiple of {FP8_DIM_MULTIPLE} or train in bf16."
            )
        tokens = self.train.batch_size * self.train.seq_len
        if self.train.is_fp8 and self.vlm is None and tokens % FP8_DIM_MULTIPLE:
            raise ValueError(
                "train.compute_precision='fp8' needs train.batch_size * train.seq_len divisible "
                f"by {FP8_DIM_MULTIPLE} (got {self.train.batch_size} * {self.train.seq_len} = "
                f"{tokens}): the FP8 weight gradient multiplies over the micro-batch's tokens, "
                f"and torch._scaled_mm needs that dimension divisible by {FP8_DIM_MULTIPLE}, so "
                "the first backward would fail. Change batch_size or seq_len, or train in bf16."
            )

        if self.model.is_moe and self.distributed.pp > 1:
            alternatives = "Use FSDP, TP, or EP instead."
            vlm = self.vlm
            if vlm is not None and not (
                vlm.supports_tensor_parallel or vlm.supports_expert_parallel
            ):
                arch = _arch_of(vlm)
                name = "MoT" if arch == "mot" else f"vlm.arch={arch!r}"
                alternatives = f"Use FSDP instead; {name} runs neither TP nor EP."
            raise ValueError(
                "MoE + Pipeline Parallelism is not supported. MoE layers use "
                "data-dependent routing that is incompatible with pipeline stage "
                f"splitting. {alternatives}"
            )

        if self.distributed.ep > 1:
            if self.vlm is not None and not self.vlm.supports_expert_parallel:
                raise ValueError(
                    f"vlm.arch={_arch_of(self.vlm)!r} does not support expert parallelism "
                    f"(distributed.ep={self.distributed.ep}): "
                    f"{self.vlm.expert_parallel_refusal} Set distributed.ep = 1."
                )
            if not self.model.is_moe:
                raise ValueError("ep > 1 requires an MoE model (moe.num_experts > 0)")
            if self.model.moe.num_experts % self.distributed.ep != 0:
                raise ValueError(
                    f"moe.num_experts ({self.model.moe.num_experts}) must be divisible by "
                    f"ep ({self.distributed.ep})"
                )

        if self.is_vlm:
            assert self.vlm is not None
            assert self.vision_encoder is not None
            if (
                self.vision_encoder.type in _HF_VISION_ENCODER_TYPES
                and not self.vision_encoder.path
            ):
                raise ValueError(
                    f"vision_encoder.type = {self.vision_encoder.type!r} loads a pretrained "
                    "Hugging Face model, but vision_encoder.path is empty; set "
                    "vision_encoder.path to the model's Hub id or local directory"
                )
            if self.video is not None:
                defaults = {f.name: f.default for f in fields(DataConfig)}
                unread = [
                    name
                    for name in _VIDEO_INSTEAD_OF_DATA_HF_FIELDS
                    if _set_away_from_default(getattr(self.data, name), defaults[name])
                ]
                if unread:
                    settings = "; ".join(
                        f"data.{name} = {getattr(self.data, name)!r} "
                        f"({_VIDEO_INSTEAD_OF_DATA_HF_FIELDS[name]})"
                        for name in unread
                    )
                    reset = ", ".join(f"{name} = {defaults[name]!r}" for name in unread)
                    raise ValueError(
                        "[video] is set, so the dataset comes from [video] and these [data] "
                        f"fields would be ignored: {settings}. Leave them at their defaults "
                        f"({reset})."
                    )
            if self.vision_encoder.num_tokens > 0:
                assert self.adapter is not None
                per_frame = self.adapter.output_num_tokens(self.vision_encoder.num_tokens)
                visual_tokens = self.views_per_sample * self.images_per_document * per_frame
                residual_image_tokens = self.vlm.residual_stream_image_tokens(visual_tokens)
                required = residual_image_tokens + self.vlm.max_text_len
                if self.train.seq_len < required:
                    raise ValueError(
                        f"train.seq_len ({self.train.seq_len}) insufficient for VLM: "
                        f"residual_image_tokens ({residual_image_tokens}) + "
                        f"vlm.max_text_len ({self.vlm.max_text_len}) = {required}"
                    )
            if self.distributed.pp > 1:
                raise ValueError(
                    "A VLM run does not support pipeline parallelism "
                    f"(distributed.pp={self.distributed.pp}): each pipeline stage is built from "
                    "[model] alone, so no stage holds the vision encoder or the adapter. Set "
                    "distributed.pp = 1."
                )

            if isinstance(self.vlm, MoMaConfig):
                if self.model.moe.num_experts > 0:
                    raise ValueError(
                        "MoMa + model.moe.num_experts > 0 is rejected. MoMa derives expert "
                        "counts per modality from vlm.moma_experts_per_modality; set "
                        "model.moe.num_experts=0 (the dense-LLM default) when using arch='moma'."
                    )
                if self.train.compile_model:
                    import logging

                    logging.getLogger(__name__).warning(
                        "torch.compile is not yet validated for MoMa dispatch "
                        "(modality_ids-based scatter/gather + expert-choice top-k cause "
                        "graph breaks). Set compile_model=false for MoMa models."
                    )

        if training and self.train.is_fp8 and self.distributed.pp > 1:
            self._check_fp8_pipeline_stages()

        if self.model.builds_core_moe_layers:
            self.model.check_grouped_mm_dims(
                self.train.param_dtype,
                f"train.compute_precision = {self.train.compute_precision!r}",
            )
