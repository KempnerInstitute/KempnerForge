"""Unit tests for data annealing & phase scheduling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from kempnerforge.config.loader import load_config
from kempnerforge.config.schema import (
    DataConfig,
    DatasetSource,
    JobConfig,
    ModelConfig,
    TrainConfig,
    TrainingPhase,
)
from kempnerforge.data.sampler import MixtureSampler
from kempnerforge.training.data_pipeline import (
    DataPipeline,
    advance_phases,
    build_data_pipeline,
    build_phase_state,
)
from kempnerforge.training.runtime import RuntimeContext


class TestTrainingPhase:
    def test_valid_phase(self):
        p = TrainingPhase(start_step=100, dataset_weights={"code": 0.3, "text": 0.7})
        assert p.start_step == 100
        assert p.dataset_weights == {"code": 0.3, "text": 0.7}
        assert p.lr_scale == 1.0

    def test_lr_scale(self):
        p = TrainingPhase(start_step=50, lr_scale=0.5)
        assert p.lr_scale == 0.5

    def test_negative_start_step_rejected(self):
        with pytest.raises(ValueError, match="start_step"):
            TrainingPhase(start_step=-1)

    def test_zero_lr_scale_rejected(self):
        with pytest.raises(ValueError, match="lr_scale"):
            TrainingPhase(lr_scale=0.0)

    def test_negative_lr_scale_rejected(self):
        with pytest.raises(ValueError, match="lr_scale"):
            TrainingPhase(lr_scale=-0.5)

    def test_negative_dataset_weight_rejected(self):
        with pytest.raises(ValueError, match="dataset_weights"):
            TrainingPhase(dataset_weights={"bad": -1.0})

    def test_zero_dataset_weight_allowed(self):
        """Zero weight is valid — it drops a dataset from the mix."""
        p = TrainingPhase(dataset_weights={"drop_me": 0.0, "keep": 1.0})
        assert p.dataset_weights["drop_me"] == 0.0

    def test_empty_weights_allowed(self):
        """Empty weights = no override (use original)."""
        p = TrainingPhase(start_step=10)
        assert p.dataset_weights == {}


class TestDataConfigPhases:
    def test_default_no_phases(self):
        config = DataConfig()
        assert config.phases == []
        assert config.anneal_start_step == 0
        assert config.anneal_weights == {}

    def test_phases_set(self):
        config = DataConfig(
            phases=[
                TrainingPhase(start_step=100, dataset_weights={"a": 0.5}),
                TrainingPhase(start_step=200, dataset_weights={"b": 0.5}),
            ]
        )
        assert len(config.phases) == 2

    def test_phases_must_be_monotonic(self):
        with pytest.raises(ValueError, match="monotonically increasing"):
            DataConfig(
                phases=[
                    TrainingPhase(start_step=200),
                    TrainingPhase(start_step=100),
                ]
            )

    def test_phases_duplicate_start_step_rejected(self):
        with pytest.raises(ValueError, match="monotonically increasing"):
            DataConfig(
                phases=[
                    TrainingPhase(start_step=100),
                    TrainingPhase(start_step=100),
                ]
            )

    def test_phases_and_anneal_mutually_exclusive(self):
        with pytest.raises(ValueError, match="Cannot use both"):
            DataConfig(
                phases=[TrainingPhase(start_step=100)],
                anneal_start_step=200,
            )

    def test_anneal_shortcut_fields(self):
        config = DataConfig(
            anneal_start_step=500,
            anneal_weights={"code": 0.3, "text": 0.7},
        )
        assert config.anneal_start_step == 500
        assert config.anneal_weights["code"] == 0.3

    def test_negative_anneal_start_step_rejected(self):
        with pytest.raises(ValueError, match="anneal_start_step"):
            DataConfig(anneal_start_step=-1)


class TestAnnealingTomlLoading:
    def test_load_phases_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            """
[train]
max_steps = 1000

[[data.phases]]
start_step = 100
lr_scale = 0.5

[data.phases.dataset_weights]
code = 0.3
text = 0.7

[[data.phases]]
start_step = 500
lr_scale = 0.1

[data.phases.dataset_weights]
code = 0.1
text = 0.9
"""
        )
        from kempnerforge.config.loader import load_config

        config = load_config(str(toml_path), cli_args=[])
        assert len(config.data.phases) == 2
        assert isinstance(config.data.phases[0], TrainingPhase)
        assert config.data.phases[0].start_step == 100
        assert config.data.phases[0].lr_scale == 0.5
        assert config.data.phases[0].dataset_weights == {"code": 0.3, "text": 0.7}
        assert config.data.phases[1].start_step == 500

    def test_load_anneal_shortcut_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            """
[data]
anneal_start_step = 800

[data.anneal_weights]
code = 0.2
math = 0.8
"""
        )
        from kempnerforge.config.loader import load_config

        config = load_config(str(toml_path), cli_args=[])
        assert config.data.anneal_start_step == 800
        assert config.data.anneal_weights == {"code": 0.2, "math": 0.8}

    def test_load_phases_with_inline_weights(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            """
[[data.phases]]
start_step = 50
dataset_weights = {a = 0.6, b = 0.4}
"""
        )
        from kempnerforge.config.loader import load_config

        config = load_config(str(toml_path), cli_args=[])
        assert config.data.phases[0].dataset_weights == {"a": 0.6, "b": 0.4}

    def test_unknown_key_in_phase_rejected(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            """
[[data.phases]]
start_step = 100
typo_field = "oops"
"""
        )
        from kempnerforge.config.loader import load_config

        with pytest.raises(ValueError, match="Unknown config keys"):
            load_config(str(toml_path), cli_args=[])


class TestUpdateWeights:
    def test_update_changes_proportions(self):
        """Updating weights shifts sampling proportions."""
        cumulative = [0, 500, 1000]
        sampler = MixtureSampler(
            cumulative, weights=[0.5, 0.5], num_replicas=1, rank=0, shuffle=False
        )
        indices = list(sampler)
        ds0_before = sum(1 for i in indices if i < 500)
        ratio_before = ds0_before / len(indices)
        assert 0.4 < ratio_before < 0.6

        sampler.update_weights([0.9, 0.1])
        indices = list(sampler)
        ds0_after = sum(1 for i in indices if i < 500)
        ratio_after = ds0_after / len(indices)
        assert 0.8 < ratio_after < 1.0

    def test_update_preserves_total(self):
        """Total samples stays the same after weight update."""
        cumulative = [0, 200, 500]
        sampler = MixtureSampler(
            cumulative, weights=[0.5, 0.5], num_replicas=1, rank=0, shuffle=False
        )
        total_before = len(sampler)
        sampler.update_weights([0.8, 0.2])
        assert len(sampler) == total_before

    def test_update_wrong_count_raises(self):
        cumulative = [0, 100, 200]
        sampler = MixtureSampler(cumulative, weights=[0.5, 0.5], num_replicas=1, rank=0)
        with pytest.raises(ValueError, match="Expected 2"):
            sampler.update_weights([1.0])

    def test_update_with_temperature(self):
        """Temperature scaling applies to updated weights."""
        cumulative = [0, 500, 1000]
        sampler = MixtureSampler(
            cumulative, weights=[0.5, 0.5], num_replicas=1, rank=0, shuffle=False
        )
        sampler.update_weights([0.9, 0.1], temperature=5.0)
        indices = list(sampler)
        ds0_count = sum(1 for i in indices if i < 500)
        ratio = ds0_count / len(indices)
        assert 0.4 < ratio < 0.75


class TestPhaseTransitionLogic:
    def test_phase_activates_at_correct_step(self):
        """Phase transition fires when step >= start_step."""
        phases = [
            TrainingPhase(start_step=5, dataset_weights={"a": 0.9, "b": 0.1}),
        ]
        cumulative = [0, 100, 200]
        sampler = MixtureSampler(
            cumulative, weights=[0.5, 0.5], num_replicas=1, rank=0, shuffle=False
        )
        names = ["a", "b"]
        original_weights = {"a": 0.5, "b": 0.5}

        phase_idx = 0
        for step in range(1, 11):
            while phase_idx < len(phases) and step >= phases[phase_idx].start_step:
                phase = phases[phase_idx]
                new_w = [phase.dataset_weights.get(n, original_weights[n]) for n in names]
                sampler.update_weights(new_w)
                phase_idx += 1

        assert phase_idx == 1
        indices = list(sampler)
        ds0_count = sum(1 for i in indices if i < 100)
        ratio = ds0_count / len(indices)
        assert ratio > 0.7

    def test_multiple_phases_activate_sequentially(self):
        """Multiple phases activate in order as steps progress."""
        phases = [
            TrainingPhase(start_step=5, dataset_weights={"a": 0.8, "b": 0.2}),
            TrainingPhase(start_step=10, dataset_weights={"a": 0.2, "b": 0.8}),
        ]
        cumulative = [0, 500, 1000]
        sampler = MixtureSampler(
            cumulative, weights=[0.5, 0.5], num_replicas=1, rank=0, shuffle=False
        )
        names = ["a", "b"]
        original = {"a": 0.5, "b": 0.5}

        phase_idx = 0
        for step in range(1, 15):
            while phase_idx < len(phases) and step >= phases[phase_idx].start_step:
                phase = phases[phase_idx]
                new_w = [phase.dataset_weights.get(n, original[n]) for n in names]
                sampler.update_weights(new_w)
                phase_idx += 1

        assert phase_idx == 2
        indices = list(sampler)
        ds1_count = sum(1 for i in indices if i >= 500)
        ratio = ds1_count / len(indices)
        assert ratio > 0.7

    def test_phase_partial_override(self):
        """Phase that only specifies some datasets inherits original weights for others."""
        phase = TrainingPhase(start_step=1, dataset_weights={"a": 0.9})
        names = ["a", "b"]
        original = {"a": 0.5, "b": 0.5}

        new_w = [phase.dataset_weights.get(n, original[n]) for n in names]
        assert new_w == [0.9, 0.5]

    def test_lr_scale_from_phase(self):
        """LR scale is correctly read from phase config."""
        phases = [
            TrainingPhase(start_step=10, lr_scale=0.5),
            TrainingPhase(start_step=20, lr_scale=0.1),
        ]
        lr_scale = 1.0
        phase_idx = 0
        for step in range(1, 25):
            while phase_idx < len(phases) and step >= phases[phase_idx].start_step:
                lr_scale = phases[phase_idx].lr_scale
                phase_idx += 1

        assert lr_scale == 0.1

    def test_resume_derives_phase_from_step(self):
        """On resume, correct phase is derived from current step."""
        phases = [
            TrainingPhase(start_step=10, dataset_weights={"a": 0.8, "b": 0.2}, lr_scale=0.5),
            TrainingPhase(start_step=50, dataset_weights={"a": 0.2, "b": 0.8}, lr_scale=0.1),
        ]

        resume_step = 30
        phase_idx = 0
        lr_scale = 1.0
        for i, phase in enumerate(phases):
            if resume_step >= phase.start_step:
                lr_scale = phase.lr_scale
                phase_idx = i + 1

        assert phase_idx == 1
        assert lr_scale == 0.5

        resume_step = 60
        phase_idx = 0
        lr_scale = 1.0
        for i, phase in enumerate(phases):
            if resume_step >= phase.start_step:
                lr_scale = phase.lr_scale
                phase_idx = i + 1

        assert phase_idx == 2
        assert lr_scale == 0.1


class TestAnnealingShortcut:
    def test_shortcut_produces_single_phase(self):
        """anneal_start_step + anneal_weights is equivalent to a single TrainingPhase."""
        config = DataConfig(
            anneal_start_step=500,
            anneal_weights={"code": 0.3, "text": 0.7},
        )
        active_phases = []
        if config.phases:
            active_phases = config.phases
        elif config.anneal_start_step > 0 and config.anneal_weights:
            active_phases = [
                TrainingPhase(
                    start_step=config.anneal_start_step,
                    dataset_weights=dict(config.anneal_weights),
                )
            ]

        assert len(active_phases) == 1
        assert active_phases[0].start_step == 500
        assert active_phases[0].dataset_weights == {"code": 0.3, "text": 0.7}
        assert active_phases[0].lr_scale == 1.0

    def test_shortcut_disabled_when_zero(self):
        """anneal_start_step=0 means no annealing."""
        config = DataConfig(anneal_start_step=0, anneal_weights={"code": 0.5})
        active_phases = []
        if config.anneal_start_step > 0 and config.anneal_weights:
            active_phases = [
                TrainingPhase(
                    start_step=config.anneal_start_step,
                    dataset_weights=dict(config.anneal_weights),
                )
            ]
        assert active_phases == []

    def test_shortcut_disabled_when_empty_weights(self):
        """Empty anneal_weights means no annealing even with start_step > 0."""
        config = DataConfig(anneal_start_step=100)
        active_phases = []
        if config.anneal_start_step > 0 and config.anneal_weights:
            active_phases = [
                TrainingPhase(
                    start_step=config.anneal_start_step,
                    dataset_weights=dict(config.anneal_weights),
                )
            ]
        assert active_phases == []

    def test_shortcut_same_result_as_explicit_phase(self):
        """Annealing shortcut produces identical sampling as explicit phase config."""
        cumulative = [0, 500, 1000]
        names = ["code", "text"]

        shortcut_phase = TrainingPhase(start_step=100, dataset_weights={"code": 0.3, "text": 0.7})
        s1 = MixtureSampler(
            cumulative,
            weights=[0.5, 0.5],
            num_replicas=1,
            rank=0,
            shuffle=False,
            seed=42,
        )
        new_w = [shortcut_phase.dataset_weights.get(n, 0.5) for n in names]
        s1.update_weights(new_w)

        s2 = MixtureSampler(
            cumulative,
            weights=[0.5, 0.5],
            num_replicas=1,
            rank=0,
            shuffle=False,
            seed=42,
        )
        s2.update_weights([0.3, 0.7])

        assert list(s1) == list(s2)


class TestMixtureWeightsNeedAMixture:
    """``JobConfig.validate`` refuses mixture weights on a run that builds no mixture: a phase's
    ``dataset_weights`` and the annealing shortcut, on a run without ``[[data.datasets]]`` and on
    a VLM run, which never builds one. A phase's ``lr_scale`` needs no mixture."""

    @staticmethod
    def _vlm(tiny_vlm_configs, data: DataConfig) -> JobConfig:
        model, vision, adapter, vlm = tiny_vlm_configs
        return JobConfig(
            model=model,
            train=TrainConfig(batch_size=1, seq_len=64),
            data=data,
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
        )

    def test_phase_weights_on_a_single_source_run_are_refused(self):
        data = DataConfig(
            dataset_path="/data/tokens",
            phases=[
                TrainingPhase(start_step=5, dataset_weights={"a": 2.0}),
                TrainingPhase(start_step=9, lr_scale=0.5),
                TrainingPhase(start_step=12, dataset_weights={"b": 1.0}),
            ],
        )
        refusal = (
            r"^data\.phases\[0\]\.dataset_weights, data\.phases\[2\]\.dataset_weights would "
            r"reweight a \[\[data\.datasets\]\] mixture, but this run has none \(data\.datasets "
            r"is empty\), so the weights would be ignored\. List the sources as "
            r"\[\[data\.datasets\]\] tables or remove the weights; a data phase's lr_scale "
            r"applies without a mixture\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            JobConfig(data=data).validate(world_size=1)

    def test_the_annealing_shortcut_without_a_mixture_is_refused(self):
        data = DataConfig(
            hf_dataset_name="org/corpus", anneal_start_step=7, anneal_weights={"a": 2.0}
        )
        refusal = r"^data\.anneal_start_step and data\.anneal_weights would reweight"
        with pytest.raises(ValueError, match=refusal):
            JobConfig(data=data).validate(world_size=1)

    def test_a_vlm_run_refuses_phase_weights_even_with_datasets(self, tiny_vlm_configs):
        data = DataConfig(
            datasets=[DatasetSource(path="/data/a", name="a")],
            phases=[TrainingPhase(start_step=5, dataset_weights={"a": 2.0})],
        )
        refusal = (
            r"^A VLM run never builds a \[\[data\.datasets\]\] mixture \(it reads its data from "
            r"data\.hf_dataset_name and the other data\.hf_\* fields\), so these \[data\] fields "
            r"would be ignored: data\.datasets, data\.phases\[0\]\.dataset_weights\. Remove them; "
            r"a data phase's lr_scale applies without a mixture\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            self._vlm(tiny_vlm_configs, data).validate(world_size=1)

    def test_a_vlm_run_refuses_the_annealing_shortcut(self, tiny_vlm_configs):
        data = DataConfig(anneal_start_step=7, anneal_weights={"a": 2.0})
        refusal = (
            r"would be ignored: data\.anneal_start_step and data\.anneal_weights\. Remove them; "
            r"a data phase's lr_scale applies without a mixture\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            self._vlm(tiny_vlm_configs, data).validate(world_size=1)

    def test_lr_scale_phases_need_no_mixture(self, tiny_vlm_configs):
        data = DataConfig(
            phases=[
                TrainingPhase(start_step=0, lr_scale=0.5),
                TrainingPhase(start_step=5, dataset_weights={}, lr_scale=0.1),
            ]
        )
        JobConfig(data=data).validate(world_size=1)
        self._vlm(tiny_vlm_configs, data).validate(world_size=1)

    def test_a_mixture_takes_phase_weights_and_the_annealing_shortcut(self):
        sources = [DatasetSource(path="/data/a", name="a"), DatasetSource(path="/data/b", name="b")]
        phases = [TrainingPhase(start_step=5, dataset_weights={"a": 2.0})]
        JobConfig(data=DataConfig(datasets=sources, phases=phases)).validate(world_size=1)
        shortcut = DataConfig(datasets=sources, anneal_start_step=7, anneal_weights={"b": 3.0})
        JobConfig(data=shortcut).validate(world_size=1)

    def test_the_settings_that_set_mixture_weights(self):
        """Each phase with ``dataset_weights``, and the annealing shortcut only when its two
        fields make a phase."""
        phases = [
            TrainingPhase(start_step=0, lr_scale=0.5),
            TrainingPhase(start_step=5, dataset_weights={"a": 2.0}),
            TrainingPhase(start_step=9, dataset_weights={}),
        ]
        assert DataConfig(phases=phases).mixture_weight_fields() == [
            "data.phases[1].dataset_weights"
        ]
        shortcut = DataConfig(anneal_start_step=7, anneal_weights={"a": 2.0})
        assert shortcut.mixture_weight_fields() == [
            "data.anneal_start_step and data.anneal_weights"
        ]
        assert DataConfig(anneal_weights={"a": 2.0}).mixture_weight_fields() == []

    def test_the_mixture_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: phase weights in the TOML pass with
        the sources given on the command line, and are refused without them."""
        toml = tmp_path / "phases.toml"
        toml.write_text("[[data.phases]]\nstart_step = 5\ndataset_weights = { a = 2.0 }\n")
        sources = "--data.datasets=[{'path': '/data/a', 'name': 'a'}]"
        load_config(str(toml), cli_args=[sources]).validate(world_size=1)
        with pytest.raises(ValueError, match=r"^data\.phases\[0\]\.dataset_weights would"):
            load_config(str(toml), cli_args=[]).validate(world_size=1)


def _cpu_runtime() -> RuntimeContext:
    return RuntimeContext(
        rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), device_mesh=None
    )


def _share(data: DataPipeline, source: int) -> float:
    """The share of one pass of the mixture sampler's draws that come from source ``source``."""
    assert data.mixture_dataset is not None and data.mixture_sampler is not None
    drawn = list(data.mixture_sampler)
    first, end = data.mixture_dataset.cumulative_sizes[source : source + 2]
    return sum(first <= index < end for index in drawn) / len(drawn)


def _share_after_the_phase(config: JobConfig, data: DataPipeline, source: int) -> float:
    """The share of the draws from source ``source`` once the step-1 phase is active."""
    state = build_phase_state(config, data, step=0)
    advance_phases(state, data, step=1)
    return _share(data, source)


def _text_mixture(sources: list[DatasetSource], **schedule) -> JobConfig:
    """A tiny text run over ``sources``, each a directory of 500 tokens written here."""
    for source in sources:
        Path(source.path).mkdir(parents=True, exist_ok=True)
        np.save(Path(source.path, "tokens.npy"), np.arange(500, dtype=np.uint16) % 16)
    return JobConfig(
        model=ModelConfig(dim=8, n_layers=1, n_heads=1, vocab_size=16, max_seq_len=64),
        train=TrainConfig(batch_size=2, seq_len=4, max_steps=4, compile_model=False),
        data=DataConfig(num_workers=0, pin_memory=False, datasets=sources, **schedule),
    )


class TestMixtureWeightsNameSources:
    """``JobConfig.validate`` refuses a phase's ``dataset_weights`` key, or an ``anneal_weights``
    key, that names no ``[[data.datasets]]`` source, naming each field with its unknown keys and
    listing the sources. A source goes by its ``name``, else its ``path``, else its ``hf_name``
    (``DatasetSource.mixture_name``), the name the mixture builder gives it."""

    def test_the_issue_reproduction(self, tmp_path):
        """Two sources of one size at equal weights, and a phase at step 1 that sets ``code`` to
        9.0: spelled right, the config validates and ``code`` takes 0.90 of the draws after the
        phase; misspelled ``cod``, in a phase or in the annealing shortcut, it is refused."""
        sources = [DatasetSource(name=name, path=str(tmp_path / name)) for name in ("web", "code")]
        right = [TrainingPhase(start_step=1, dataset_weights={"code": 9.0})]
        config = _text_mixture(sources, phases=right)
        config.validate(world_size=1)
        data = build_data_pipeline(config, _cpu_runtime())
        assert _share_after_the_phase(config, data, 1) == pytest.approx(0.9, abs=0.01)

        misspelled = [
            (
                {"phases": [TrainingPhase(start_step=1, dataset_weights={"cod": 9.0})]},
                r"data\.phases\[0\]\.dataset_weights",
            ),
            ({"anneal_start_step": 1, "anneal_weights": {"cod": 9.0}}, r"data\.anneal_weights"),
        ]
        for schedule, field in misspelled:
            refusal = (
                rf"^{field} names unknown sources \['cod'\]; the \[\[data\.datasets\]\] sources "
                r"are \['web', 'code'\] \(a source without a name goes by its path or hf_name\), "
                r"and a weight for an unknown source would be ignored\.$"
            )
            with pytest.raises(ValueError, match=refusal):
                _text_mixture(sources, **schedule).validate(world_size=1)

    def test_each_field_is_named_with_its_unknown_keys(self):
        sources = [DatasetSource(name="web", path="/data/web"), DatasetSource(path="/data/code")]
        phases = [
            TrainingPhase(start_step=1, dataset_weights={"web": 1.0, "wbe": 2.0, "code": 1.0}),
            TrainingPhase(start_step=2, dataset_weights={"/data/code": 3.0}),
            TrainingPhase(start_step=3, dataset_weights={"/data/web": 1.0}),
        ]
        refusal = (
            r"^data\.phases\[0\]\.dataset_weights names unknown sources \['code', 'wbe'\], "
            r"data\.phases\[2\]\.dataset_weights names unknown sources \['/data/web'\]; the "
            r"\[\[data\.datasets\]\] sources are \['web', '/data/code'\] "
        )
        with pytest.raises(ValueError, match=refusal):
            JobConfig(data=DataConfig(datasets=sources, phases=phases)).validate(world_size=1)

    def test_a_key_names_the_source_the_phase_reweights(self, tmp_path):
        """The builder names each source as ``validate`` does: a source without a ``name`` goes
        by its ``path``, and a phase keyed by that path takes that source's share."""
        sources = [
            DatasetSource(name="web", path=str(tmp_path / "web")),
            DatasetSource(path=str(tmp_path / "code")),
        ]
        phases = [TrainingPhase(start_step=1, dataset_weights={str(tmp_path / "code"): 9.0})]
        config = _text_mixture(sources, phases=phases)
        config.validate(world_size=1)
        data = build_data_pipeline(config, _cpu_runtime())
        assert data.mixture_dataset is not None
        assert data.mixture_dataset.dataset_names == [s.mixture_name for s in sources]
        assert _share_after_the_phase(config, data, 1) == pytest.approx(0.9, abs=0.01)

    def test_a_source_goes_by_its_name_else_its_path_else_its_hf_name(self):
        assert DatasetSource(name="web", path="/data/web").mixture_name == "web"
        assert DatasetSource(path="/data/web", hf_name="org/web").mixture_name == "/data/web"
        assert DatasetSource(hf_name="org/web").mixture_name == "org/web"

    def test_the_unknown_keys_of_each_setting_that_reweights_the_mixture(self):
        """The settings ``mixture_weight_fields`` lists: each phase's ``dataset_weights``, and
        ``anneal_weights`` when ``anneal_start_step`` makes it a phase."""
        sources = [DatasetSource(name="web", path="/data/web"), DatasetSource(hf_name="org/code")]
        phases = [
            TrainingPhase(start_step=1, dataset_weights={"web": 1.0, "cod": 2.0, "/data/web": 1.0}),
            TrainingPhase(start_step=2, dataset_weights={"org/code": 1.0}),
            TrainingPhase(start_step=3, lr_scale=0.5),
        ]
        weighted = DataConfig(datasets=sources, phases=phases)
        assert weighted.unknown_mixture_weight_keys() == {
            "data.phases[0].dataset_weights": ["/data/web", "cod"]
        }
        shortcut = DataConfig(datasets=sources, anneal_start_step=7, anneal_weights={"code": 2.0})
        assert shortcut.unknown_mixture_weight_keys() == {"data.anneal_weights": ["code"]}
        assert DataConfig(datasets=sources).unknown_mixture_weight_keys() == {}

    def test_the_sources_and_the_weights_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: TOML phase weights against sources
        given on the command line, and command-line anneal weights against TOML sources."""
        phases = tmp_path / "phases.toml"
        phases.write_text("[[data.phases]]\nstart_step = 5\ndataset_weights = { web = 2.0 }\n")
        named = "--data.datasets=[{'path': '/data/web', 'name': 'web'}]"
        load_config(str(phases), cli_args=[named]).validate(world_size=1)
        renamed = "--data.datasets=[{'path': '/data/web', 'name': 'webtext'}]"
        refusal = (
            r"^data\.phases\[0\]\.dataset_weights names unknown sources \['web'\]; the "
            r"\[\[data\.datasets\]\] sources are \['webtext'\] "
        )
        with pytest.raises(ValueError, match=refusal):
            load_config(str(phases), cli_args=[renamed]).validate(world_size=1)

        sources = tmp_path / "sources.toml"
        sources.write_text('[[data.datasets]]\nname = "web"\npath = "/data/web"\n')
        anneal = ["--data.anneal_start_step=5", '--data.anneal_weights={"wbe": 2.0}']
        refusal = r"^data\.anneal_weights names unknown sources \['wbe'\]; the .* \['web'\] "
        with pytest.raises(ValueError, match=refusal):
            load_config(str(sources), cli_args=anneal).validate(world_size=1)


class TestMixtureSourcesHaveDistinctNames:
    """``JobConfig.validate`` refuses ``[[data.datasets]]`` sources that go by one
    ``DatasetSource.mixture_name``, naming each shared name with the sources that go by it. The
    mixture keeps one declared weight per name, so once a data phase starts the sources that
    share a name would take one weight, and their per-source metrics would share one name."""

    REASON = (
        r"; the mixture knows each \[\[data\.datasets\]\] source by its name \(a source without "
        r"a name goes by its path or hf_name\), so these sources would take one weight once a "
        r"data phase starts, and their per-source metrics would share one name\. Give each "
        r"source its own name\.$"
    )

    def test_the_issue_reproduction(self, tmp_path):
        """Two sources of one size, both named ``web``, at weights 1.0 and 3.0, and a phase at
        step 1 that sets only ``lr_scale``: the config validated, and the weight-3.0 source's
        share of the draws fell from 0.75 to 0.50 when the phase fired. It is refused, naming
        both sources; with a name each, that source keeps 0.75 across the phase."""
        paths = [str(tmp_path / "a"), str(tmp_path / "b")]
        phases = [TrainingPhase(start_step=1, lr_scale=0.5)]
        twins = [
            DatasetSource(name="web", path=paths[0], weight=1.0),
            DatasetSource(name="web", path=paths[1], weight=3.0),
        ]
        shared = r"^data\.datasets\[0\] and data\.datasets\[1\] share the name 'web'"
        with pytest.raises(ValueError, match=shared + self.REASON):
            _text_mixture(twins, phases=phases).validate(world_size=1)

        apart = [twins[0], DatasetSource(name="code", path=paths[1], weight=3.0)]
        config = _text_mixture(apart, phases=phases)
        config.validate(world_size=1)
        data = build_data_pipeline(config, _cpu_runtime())
        state = build_phase_state(config, data, step=0)
        assert _share(data, 1) == pytest.approx(0.75, abs=0.01)
        advance_phases(state, data, step=1)
        assert _share(data, 1) == pytest.approx(0.75, abs=0.01)

    def test_unnamed_sources_go_by_their_path_or_hf_name(self):
        """Two configs of one HF dataset share its ``hf_name``, and one directory listed twice
        shares its ``path``. Each shared name is given once with every source that goes by it,
        and a mixture without phases is refused too."""
        configs = [DatasetSource(hf_name="org/corpus", hf_config=c) for c in ("en", "de")]
        shared = r"^data\.datasets\[0\] and data\.datasets\[1\] share the name 'org/corpus'"
        with pytest.raises(ValueError, match=shared + self.REASON):
            JobConfig(data=DataConfig(datasets=configs)).validate(world_size=1)

        sources = [
            DatasetSource(name="web", path="/data/web"),
            DatasetSource(path="/data/code"),
            DatasetSource(name="web", path="/data/web-2"),
            DatasetSource(path="/data/code", weight=2.0),
            DatasetSource(name="web", hf_name="org/web"),
            DatasetSource(name="books", path="/data/books"),
        ]
        shared = (
            r"^data\.datasets\[0\] and data\.datasets\[2\] and data\.datasets\[4\] share the "
            r"name 'web', data\.datasets\[1\] and data\.datasets\[3\] share the name '/data/code'"
        )
        with pytest.raises(ValueError, match=shared + self.REASON):
            JobConfig(data=DataConfig(datasets=sources)).validate(world_size=1)

    def test_the_names_two_or_more_sources_go_by(self):
        """Each maps to the indices of its sources, in order. A ``name`` one source sets and a
        ``path`` another goes by are one name."""
        sources = [
            DatasetSource(name="web", path="/data/web"),
            DatasetSource(path="/data/code"),
            DatasetSource(name="web", path="/data/web-2"),
            DatasetSource(name="/data/code", hf_name="org/code"),
            DatasetSource(name="books", path="/data/books"),
        ]
        assert DataConfig(datasets=sources).duplicate_mixture_names() == {
            "web": [0, 2],
            "/data/code": [1, 3],
        }
        assert DataConfig(datasets=sources[:2] + sources[4:]).duplicate_mixture_names() == {}
        assert DataConfig().duplicate_mixture_names() == {}

    def test_the_sources_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: TOML sources that share a name are
        refused and pass once the command line renames one, and command-line sources that share
        a name are refused."""
        toml = tmp_path / "twins.toml"
        toml.write_text(
            '[[data.datasets]]\nname = "web"\npath = "/data/a"\n\n'
            '[[data.datasets]]\nname = "web"\npath = "/data/b"\n'
        )
        shared = r"^data\.datasets\[0\] and data\.datasets\[1\] share the name 'web'"
        with pytest.raises(ValueError, match=shared + self.REASON):
            load_config(str(toml), cli_args=[]).validate(world_size=1)
        renamed = (
            "--data.datasets=[{'path': '/data/a', 'name': 'web'}, "
            "{'path': '/data/b', 'name': 'code'}]"
        )
        load_config(str(toml), cli_args=[renamed]).validate(world_size=1)
        twins = "--data.datasets=[{'path': '/data/a'}, {'path': '/data/a', 'weight': 2.0}]"
        shared = r"^data\.datasets\[0\] and data\.datasets\[1\] share the name '/data/a'"
        with pytest.raises(ValueError, match=shared + self.REASON):
            load_config(str(toml), cli_args=[twins]).validate(world_size=1)


class TestVlmRunsBuildNoMixture:
    """A VLM run reads its data from ``data.hf_dataset_name`` and the other ``data.hf_*`` fields,
    or from ``[video]``, and never builds a ``[[data.datasets]]`` mixture, so ``JobConfig.validate``
    refuses ``[[data.datasets]]`` there, in one error with any mixture weights (see
    ``TestMixtureWeightsNeedAMixture``) that names each field and where the run reads its data."""

    @staticmethod
    def _vlm(tiny_vlm_configs, data: DataConfig) -> JobConfig:
        model, vision, adapter, vlm = tiny_vlm_configs
        return JobConfig(
            model=model,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=2, compile_model=False),
            data=data,
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
        )

    IMAGE_REFUSAL = (
        r"^A VLM run never builds a \[\[data\.datasets\]\] mixture \(it reads its data from "
        r"data\.hf_dataset_name and the other data\.hf_\* fields\), so these \[data\] fields "
        r"would be ignored: data\.datasets\. Remove them\.$"
    )

    def test_the_issue_reproduction(self, tiny_vlm_configs):
        """One ``[[data.datasets]]`` text source beside an image-text ``data.hf_dataset_name``,
        then the same config without ``data.hf_dataset_name``: both validated, and the run
        trained on the image-text dataset alone or failed naming only ``data.hf_dataset_name``;
        both are refused, naming ``data.datasets``."""
        data = DataConfig(
            num_workers=0,
            pin_memory=False,
            datasets=[DatasetSource(name="text", path="/data/text")],
            hf_dataset_name="/data/captions",
            tokenizer_path="/data/tokenizer",
        )
        config = self._vlm(tiny_vlm_configs, data)
        with pytest.raises(ValueError, match=self.IMAGE_REFUSAL):
            config.validate(world_size=1)
        config.data.hf_dataset_name = None
        with pytest.raises(ValueError, match=self.IMAGE_REFUSAL):
            config.validate(world_size=1)

    def test_lr_scale_phases_leave_the_sources_refused(self, tiny_vlm_configs):
        data = DataConfig(
            datasets=[DatasetSource(path="/data/text")],
            phases=[TrainingPhase(start_step=5, lr_scale=0.5)],
        )
        with pytest.raises(ValueError, match=self.IMAGE_REFUSAL):
            self._vlm(tiny_vlm_configs, data).validate(world_size=1)

    def test_a_video_run_reads_its_data_from_its_video_section(self, tiny_video_configs):
        model, vision, adapter, vlm, video = tiny_video_configs
        config = JobConfig(
            model=model,
            train=TrainConfig(batch_size=1, seq_len=64),
            data=DataConfig(datasets=[DatasetSource(path="/data/text")]),
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
            video=video,
        )
        refusal = (
            r"^A VLM run never builds a \[\[data\.datasets\]\] mixture \(it reads its data from "
            r"\[video\]\), so these \[data\] fields would be ignored: data\.datasets\. Remove "
            r"them\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            config.validate(world_size=1)

    def test_the_sources_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: a VLM TOML validates alone and is
        refused with sources given on the command line."""
        toml = tmp_path / "vlm.toml"
        toml.write_text(
            "[model]\ndim = 64\nn_layers = 2\nn_heads = 4\nn_kv_heads = 4\nvocab_size = 256\n"
            "max_seq_len = 64\n"
            "[train]\nbatch_size = 1\nseq_len = 64\n"
            '[vision_encoder]\ntype = "random"\nfeature_dim = 96\nnum_tokens = 8\n'
            "[vlm]\nmax_text_len = 32\n"
        )
        load_config(str(toml), cli_args=[]).validate(world_size=1)
        sources = "--data.datasets=[{'path': '/data/text', 'name': 'text'}]"
        with pytest.raises(ValueError, match=self.IMAGE_REFUSAL):
            load_config(str(toml), cli_args=[sources]).validate(world_size=1)


class TestAnnealingShortcutNeedsBothFields:
    """The annealing shortcut makes its phase only from ``data.anneal_start_step > 0`` together
    with ``data.anneal_weights``, and ``data.phases`` take its place, so ``JobConfig.validate``
    refuses either field without the other, and ``data.anneal_weights`` next to
    ``data.phases``. On a ``[[data.datasets]]`` mixture the error names both fields and how to
    fix the config; on a run that builds no mixture, a VLM run or a text run without
    ``[[data.datasets]]``, it says that the shortcut reweights a mixture the run does not build
    and asks for the field's removal."""

    WEIGHTS_WITHOUT_A_MIXTURE = (
        r"^data\.anneal_weights would be ignored: the annealing shortcut reweights a "
        r"\[\[data\.datasets\]\] mixture, which this run does not build\. Remove "
        r"data\.anneal_weights\.$"
    )
    WEIGHTS_ALONE = (
        r"^data\.anneal_weights would be ignored: data\.anneal_start_step is 0, and the annealing "
        r"shortcut makes its phase only from both fields\. Set data\.anneal_start_step to the "
        r"step the weights apply from, or remove data\.anneal_weights\.$"
    )
    BESIDE_PHASES = (
        r"^data\.anneal_weights would be ignored: data\.phases take the place of the annealing "
        r"shortcut\. Give the weights to a phase's dataset_weights, or remove "
        r"data\.anneal_weights\.$"
    )

    @staticmethod
    def _step_alone(step: int) -> str:
        return (
            rf"^data\.anneal_start_step = {step} would be ignored: data\.anneal_weights is empty, "
            r"and the annealing shortcut makes its phase only from both fields\. Set "
            r"data\.anneal_weights to the weights that apply from that step, or leave "
            r"data\.anneal_start_step at 0\.$"
        )

    @staticmethod
    def _step_without_a_mixture(step: int) -> str:
        return (
            rf"^data\.anneal_start_step = {step} would be ignored: the annealing shortcut "
            r"reweights a \[\[data\.datasets\]\] mixture, which this run does not build\. "
            r"Remove data\.anneal_start_step\.$"
        )

    @staticmethod
    def _runs_without_a_mixture(tiny_video_configs, **data) -> list[JobConfig]:
        """A text run on ``data.dataset_path``, one on ``data.hf_dataset_name``, one with no data
        source, an image VLM run and a ``[video]`` run, each with the ``[data]`` fields ``data``."""
        model, vision, adapter, vlm, video = tiny_video_configs
        towers = {
            "model": model,
            "train": TrainConfig(batch_size=1, seq_len=64),
            "vision_encoder": vision,
            "adapter": adapter,
            "vlm": vlm,
        }
        return [
            JobConfig(data=DataConfig(dataset_path="/data/tokens", **data)),
            JobConfig(data=DataConfig(hf_dataset_name="org/corpus", **data)),
            JobConfig(data=DataConfig(**data)),
            JobConfig(data=DataConfig(**data), **towers),
            JobConfig(data=DataConfig(**data), video=video, **towers),
        ]

    def test_the_issue_reproduction(self, tmp_path):
        """Two sources of one size at equal weights, and the shortcut setting ``code`` to 9.0 from
        step 2: with both fields the config validates, makes one phase, and ``code`` takes 0.90 of
        the draws at step 4. Each field alone validated, made no phase and left ``code`` at 0.50;
        each is refused."""
        sources = [DatasetSource(name=name, path=str(tmp_path / name)) for name in ("web", "code")]
        config = _text_mixture(sources, anneal_start_step=2, anneal_weights={"code": 9.0})
        config.validate(world_size=1)
        data = build_data_pipeline(config, _cpu_runtime())
        state = build_phase_state(config, data, step=0)
        advance_phases(state, data, step=4)
        assert len(state.phases) == 1
        assert _share(data, 1) == pytest.approx(0.9, abs=0.01)

        with pytest.raises(ValueError, match=self.WEIGHTS_ALONE):
            _text_mixture(sources, anneal_weights={"code": 9.0}).validate(world_size=1)
        with pytest.raises(ValueError, match=self._step_alone(2)):
            _text_mixture(sources, anneal_start_step=2).validate(world_size=1)

    def test_the_weights_beside_phases_are_refused(self):
        """The phases run instead of the shortcut, so its weights would never apply, even beside
        phases that set only ``lr_scale``; given to a phase's ``dataset_weights``, they pass."""
        sources = [DatasetSource(name="web", path="/data/web"), DatasetSource(path="/data/code")]
        data = DataConfig(
            datasets=sources,
            phases=[TrainingPhase(start_step=5, lr_scale=0.5)],
            anneal_weights={"/data/code": 9.0},
        )
        with pytest.raises(ValueError, match=self.BESIDE_PHASES):
            JobConfig(data=data).validate(world_size=1)
        data.phases[0].dataset_weights = data.anneal_weights
        data.anneal_weights = {}
        JobConfig(data=data).validate(world_size=1)

    def test_a_run_without_a_mixture_refuses_one_field_alone_too(self, tiny_video_configs):
        """A text run without ``[[data.datasets]]`` and a VLM run build no mixture, so they refuse
        the whole shortcut as mixture weights (see ``TestMixtureWeightsNeedAMixture``), and
        either field alone with an error that asks for its removal, not for the other field, which
        would make the whole shortcut. Without the field, they pass."""
        halves = [
            ({"anneal_weights": {"a": 2.0}}, self.WEIGHTS_WITHOUT_A_MIXTURE),
            ({"anneal_start_step": 7}, self._step_without_a_mixture(7)),
        ]
        for half, refusal in halves:
            for run in self._runs_without_a_mixture(tiny_video_configs, **half):
                with pytest.raises(ValueError, match=refusal):
                    run.validate(world_size=1)
        both = {"anneal_start_step": 7, "anneal_weights": {"a": 2.0}}
        whole_shortcut = r"data\.anneal_start_step and data\.anneal_weights"
        for run in self._runs_without_a_mixture(tiny_video_configs, **both):
            with pytest.raises(ValueError, match=whole_shortcut):
                run.validate(world_size=1)
        for run in self._runs_without_a_mixture(tiny_video_configs):
            run.validate(world_size=1)

    def test_a_run_without_a_mixture_refuses_the_weights_beside_lr_scale_phases(
        self, tiny_video_configs
    ):
        """Phases that set only ``lr_scale`` need no mixture, but the shortcut's weights beside
        them would be ignored on a run that builds none, and as a phase's ``dataset_weights``
        they would be refused as mixture weights, so the error asks for their removal. The
        phases pass alone."""
        lr_only = [TrainingPhase(start_step=5, lr_scale=0.5)]
        beside = {"phases": lr_only, "anneal_weights": {"a": 2.0}}
        for run in self._runs_without_a_mixture(tiny_video_configs, **beside):
            with pytest.raises(ValueError, match=self.WEIGHTS_WITHOUT_A_MIXTURE):
                run.validate(world_size=1)
        weighted = [TrainingPhase(start_step=5, lr_scale=0.5, dataset_weights={"a": 2.0})]
        for run in self._runs_without_a_mixture(tiny_video_configs, phases=weighted):
            with pytest.raises(ValueError, match=r"data\.phases\[0\]\.dataset_weights"):
                run.validate(world_size=1)
        for run in self._runs_without_a_mixture(tiny_video_configs, phases=lr_only):
            run.validate(world_size=1)

    def test_the_fields_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: TOML weights are refused alone and
        pass with the step given on the command line, and that step is refused once the command
        line also empties the weights."""
        toml = tmp_path / "anneal.toml"
        toml.write_text(
            "[data]\nanneal_weights = { code = 9.0 }\n\n"
            '[[data.datasets]]\nname = "web"\npath = "/data/web"\n\n'
            '[[data.datasets]]\nname = "code"\npath = "/data/code"\n'
        )
        with pytest.raises(ValueError, match=self.WEIGHTS_ALONE):
            load_config(str(toml), cli_args=[]).validate(world_size=1)
        step = "--data.anneal_start_step=5"
        load_config(str(toml), cli_args=[step]).validate(world_size=1)
        emptied = [step, "--data.anneal_weights={}"]
        with pytest.raises(ValueError, match=self._step_alone(5)):
            load_config(str(toml), cli_args=emptied).validate(world_size=1)


class TestMixTemperatureNeedsAMixture:
    """``data.mix_temperature`` scales the weights of a ``[[data.datasets]]`` mixture and nothing
    else, so ``JobConfig.validate`` refuses a value other than 1.0 on a text run without one,
    naming what the run reads instead, and on a run that streams, that a mixture does not. A VLM
    run refuses it with the other ``[data]`` fields it never reads (see
    ``TestVlmRunsNeverReadTokenShards``)."""

    REFUSAL = (
        r"^data\.mix_temperature = 3\.0 would scale the weights of a \[\[data\.datasets\]\] "
        r"mixture, but this run reads data\.dataset_path and builds none, so it would be "
        r"ignored\. List the sources as \[\[data\.datasets\]\] tables or leave "
        r"data\.mix_temperature at 1\.0\.$"
    )

    def test_the_issue_reproduction(self, tmp_path):
        """A text run on one directory of tokens with ``data.mix_temperature = 3.0`` validated and
        trained on it alone, with no mixture whose weights the temperature could scale; it is
        refused, and passes at the default temperature. Over a mixture of weights 1.0 and 3.0
        the temperature validates and flattens the shares from 0.25 and 0.75 to about 0.41 and
        0.59."""
        tokens = tmp_path / "tokens"
        tokens.mkdir()
        np.save(tokens / "tokens.npy", np.arange(500, dtype=np.uint16) % 4)
        config = JobConfig(
            model=ModelConfig(dim=8, n_layers=1, n_heads=1, vocab_size=16, max_seq_len=64),
            train=TrainConfig(batch_size=2, seq_len=4, max_steps=4, compile_model=False),
            data=DataConfig(
                num_workers=0, pin_memory=False, dataset_path=str(tokens), mix_temperature=3.0
            ),
        )
        with pytest.raises(ValueError, match=self.REFUSAL):
            config.validate(world_size=1)
        config.data.mix_temperature = 1.0
        config.validate(world_size=1)

        sources = [
            DatasetSource(name="web", path=str(tmp_path / "web"), weight=1.0),
            DatasetSource(name="code", path=str(tmp_path / "code"), weight=3.0),
        ]
        mixture = _text_mixture(sources, mix_temperature=3.0)
        mixture.validate(world_size=1)
        flattened = 3 ** (1 / 3) / (1 + 3 ** (1 / 3))
        assert _share(build_data_pipeline(mixture, _cpu_runtime()), 1) == pytest.approx(
            flattened, abs=0.01
        )

    def test_the_error_names_what_the_run_reads(self):
        """A run on ``data.hf_dataset_name`` is named by it, and a run without a data source
        trains on random tokens."""
        runs = [
            (
                DataConfig(hf_dataset_name="org/corpus", mix_temperature=0.5),
                r"reads data\.hf_dataset_name",
            ),
            (DataConfig(mix_temperature=0.5), r"trains on random tokens, with no data source,"),
        ]
        for data, reads in runs:
            refusal = (
                r"^data\.mix_temperature = 0\.5 would scale the weights of a "
                rf"\[\[data\.datasets\]\] mixture, but this run {reads} and builds none, so it "
                r"would be ignored\. "
            )
            with pytest.raises(ValueError, match=refusal):
                JobConfig(data=data).validate(world_size=1)

    def test_a_streaming_run_is_told_that_a_mixture_does_not_stream(self):
        """A mixture loads each ``hf_name`` source whole, so on a run with ``data.hf_streaming``
        the error asks for the ``[[data.datasets]]`` tables with streaming off: they pass, and
        with streaming on they would be refused. The temperature back at 1.0 passes too. A run on
        ``data.dataset_path`` never streams, so there ``data.hf_streaming`` is refused first, and
        the temperature error that follows does not mention it."""
        streaming = DataConfig(hf_dataset_name="org/corpus", hf_streaming=True, mix_temperature=2.0)
        refusal = (
            r"^data\.mix_temperature = 2\.0 would scale the weights of a \[\[data\.datasets\]\] "
            r"mixture, but this run reads data\.hf_dataset_name and builds none, so it would be "
            r"ignored\. List the sources as \[\[data\.datasets\]\] tables with "
            r"data\.hf_streaming at False, since a mixture does not stream, or leave "
            r"data\.mix_temperature at 1\.0\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            JobConfig(data=streaming).validate(world_size=1)
        sources = [DatasetSource(hf_name="org/corpus")]
        still_streaming = DataConfig(datasets=sources, hf_streaming=True, mix_temperature=2.0)
        with pytest.raises(ValueError, match=r"^data\.hf_streaming = True streams only"):
            JobConfig(data=still_streaming).validate(world_size=1)
        JobConfig(data=DataConfig(datasets=sources, mix_temperature=2.0)).validate(world_size=1)
        streaming.mix_temperature = 1.0
        JobConfig(data=streaming).validate(world_size=1)

        on_shards = DataConfig(dataset_path="/data/tokens", hf_streaming=True, mix_temperature=3.0)
        not_streamed = r"^data\.hf_streaming = True streams only .* reads data\.dataset_path,"
        with pytest.raises(ValueError, match=not_streamed):
            JobConfig(data=on_shards).validate(world_size=1)
        on_shards.hf_streaming = False
        with pytest.raises(ValueError, match=self.REFUSAL):
            JobConfig(data=on_shards).validate(world_size=1)

    def test_the_temperature_and_the_sources_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: a TOML temperature on one source is
        refused, and passes once the command line puts it back at 1.0 or gives the sources."""
        toml = tmp_path / "temperature.toml"
        toml.write_text('[data]\ndataset_path = "/data/tokens"\nmix_temperature = 3.0\n')
        with pytest.raises(ValueError, match=self.REFUSAL):
            load_config(str(toml), cli_args=[]).validate(world_size=1)
        load_config(str(toml), cli_args=["--data.mix_temperature=1.0"]).validate(world_size=1)
        sources = "--data.datasets=[{'path': '/data/a', 'name': 'a'}, {'path': '/data/b'}]"
        load_config(str(toml), cli_args=[sources]).validate(world_size=1)


class TestVlmRunsNeverReadTokenShards:
    """A VLM run reads its data from ``data.hf_dataset_name``, whose whole split it loads into a
    map-style dataset, or from ``[video]``, and builds no mixture, so ``JobConfig.validate``
    refuses ``data.dataset_path``, ``data.file_pattern``, ``data.token_dtype``,
    ``data.mix_temperature``, and on an image VLM run ``data.hf_streaming``, away from their
    defaults there (``[video]`` refuses ``data.hf_streaming`` with the other ``data.hf_*``
    fields). One error names each field with its value, where the run reads its data, and the
    defaults to put back."""

    IMAGE = (
        r"^An image VLM run loads the whole data\.hf_dataset_name split into a map-style dataset "
        r"and builds no \[\[data\.datasets\]\] mixture, so these \[data\] fields would be "
        r"ignored: "
    )

    @staticmethod
    def _vlm(tiny_vlm_configs, data: DataConfig) -> JobConfig:
        model, vision, adapter, vlm = tiny_vlm_configs
        return JobConfig(
            model=model,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=2, compile_model=False),
            data=data,
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
        )

    def test_the_streaming_issue_reproduction(self, tiny_vlm_configs, tiny_video_configs):
        """An image VLM config with ``data.hf_streaming = true`` validated, then loaded the whole
        split into a map-style dataset with no warning; it is refused, naming the field, and
        passes without it. A ``[video]`` config with the same setting is refused as before, by
        the ``[video]`` check."""
        data = DataConfig(
            num_workers=0,
            pin_memory=False,
            hf_streaming=True,
            hf_dataset_name="/data/captions",
            tokenizer_path="/data/tokenizer",
        )
        refusal = self.IMAGE + (
            r"data\.hf_streaming = True\. Leave them at their defaults \(hf_streaming = False\)\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            self._vlm(tiny_vlm_configs, data).validate(world_size=1)
        data.hf_streaming = False
        self._vlm(tiny_vlm_configs, data).validate(world_size=1)

        model, vision, adapter, vlm, video = tiny_video_configs
        video_run = JobConfig(
            model=model,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=2, compile_model=False),
            data=DataConfig(hf_streaming=True, tokenizer_path="/data/tokenizer"),
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
            video=video,
        )
        refusal = (
            r"^\[video\] is set, so the dataset comes from \[video\] and these \[data\] fields "
            r"would be ignored: data\.hf_streaming = True \(no \[video\] counterpart\)\. Leave "
            r"them at their defaults \(hf_streaming = False\)\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            video_run.validate(world_size=1)

    def test_the_dataset_path_issue_reproduction(self, tiny_vlm_configs):
        """A VLM config with ``data.dataset_path`` and ``data.mix_temperature = 3.0`` beside its
        image-text ``data.hf_dataset_name`` validated and trained on the captions alone; it is
        refused, naming both fields with their values and their defaults."""
        data = DataConfig(
            num_workers=0,
            pin_memory=False,
            dataset_path="/data/tokens",
            mix_temperature=3.0,
            hf_dataset_name="/data/captions",
            tokenizer_path="/data/tokenizer",
        )
        refusal = self.IMAGE + (
            r"data\.dataset_path = '/data/tokens', data\.mix_temperature = 3\.0\. Leave them at "
            r"their defaults \(dataset_path = '', mix_temperature = 1\.0\)\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            self._vlm(tiny_vlm_configs, data).validate(world_size=1)

    def test_each_field_away_from_its_default_is_named(self, tiny_vlm_configs):
        """The shard settings that go with ``data.dataset_path`` are named too, in the order
        ``DataConfig`` declares the fields; a field at its default passes, set or not."""
        data = DataConfig(token_dtype="uint16", file_pattern="tokenized_*.bin", hf_streaming=True)
        refusal = self.IMAGE + (
            r"data\.file_pattern = 'tokenized_\*\.bin', data\.token_dtype = 'uint16', "
            r"data\.hf_streaming = True\. Leave them at their defaults \(file_pattern = '\*\.npy', "
            r"token_dtype = '', hf_streaming = False\)\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            self._vlm(tiny_vlm_configs, data).validate(world_size=1)
        defaults = DataConfig(
            dataset_path="",
            file_pattern="*.npy",
            token_dtype="",
            hf_streaming=False,
            mix_temperature=1.0,
        )
        self._vlm(tiny_vlm_configs, defaults).validate(world_size=1)

    def test_a_video_run_reads_its_data_from_its_video_section(self, tiny_video_configs):
        model, vision, adapter, vlm, video = tiny_video_configs
        config = JobConfig(
            model=model,
            train=TrainConfig(batch_size=1, seq_len=64),
            data=DataConfig(
                dataset_path="/data/tokens", mix_temperature=0.5, tokenizer_path="/data/tok"
            ),
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
            video=video,
        )
        refusal = (
            r"^A \[video\] run reads its data from \[video\] and builds no \[\[data\.datasets\]\] "
            r"mixture, so these \[data\] fields would be ignored: data\.dataset_path = "
            r"'/data/tokens', data\.mix_temperature = 0\.5\. Leave them at their defaults "
            r"\(dataset_path = '', mix_temperature = 1\.0\)\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            config.validate(world_size=1)

    def test_the_fields_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: a VLM TOML with ``data.dataset_path``
        is refused, passes once the command line clears it, and is refused again with
        ``data.hf_streaming`` given on the command line."""
        toml = tmp_path / "vlm.toml"
        toml.write_text(
            "[model]\ndim = 64\nn_layers = 2\nn_heads = 4\nn_kv_heads = 4\nvocab_size = 256\n"
            "max_seq_len = 64\n"
            "[train]\nbatch_size = 1\nseq_len = 64\n"
            '[data]\ndataset_path = "/data/tokens"\n'
            '[vision_encoder]\ntype = "random"\nfeature_dim = 96\nnum_tokens = 8\n'
            "[vlm]\nmax_text_len = 32\n"
        )
        path_set = self.IMAGE + r"data\.dataset_path = '/data/tokens'\. "
        with pytest.raises(ValueError, match=path_set):
            load_config(str(toml), cli_args=[]).validate(world_size=1)
        cleared = "--data.dataset_path="
        load_config(str(toml), cli_args=[cleared]).validate(world_size=1)
        streamed = self.IMAGE + r"data\.hf_streaming = True\. "
        with pytest.raises(ValueError, match=streamed):
            load_config(str(toml), cli_args=[cleared, "--data.hf_streaming=true"]).validate(
                world_size=1
            )


class TestHfStreamingNeedsAHubSourceAlone:
    """Only a text run on ``data.hf_dataset_name`` alone streams: a ``[[data.datasets]]`` mixture
    loads each ``hf_name`` source whole, and a run on ``data.dataset_path`` reads its token
    shards, so ``JobConfig.validate`` refuses ``data.hf_streaming = true`` on both, naming what
    the run reads instead. A run with no data source, on random tokens, is left alone."""

    MIXTURE = (
        r"^data\.hf_streaming = True streams only a run on data\.hf_dataset_name alone, but this "
        r"run builds a \[\[data\.datasets\]\] mixture, which loads each hf_name source whole, so "
        r"it would be ignored\. Leave data\.hf_streaming at False\.$"
    )
    SHARDS = (
        r"^data\.hf_streaming = True streams only a run on data\.hf_dataset_name alone, but this "
        r"run reads data\.dataset_path, so it would be ignored\. Leave data\.hf_streaming at "
        r"False\.$"
    )

    def test_the_issue_reproduction(self):
        """A mixture with one ``hf_name`` source and a run on ``data.dataset_path``, each with
        ``data.hf_streaming = true``, validated and loaded their data whole; both are refused.
        The same corpus as ``data.hf_dataset_name`` alone streams and validates."""
        mixture = DataConfig(
            hf_streaming=True,
            tokenizer_path="/data/tokenizer",
            datasets=[DatasetSource(name="web", hf_name="/data/corpus")],
        )
        with pytest.raises(ValueError, match=self.MIXTURE):
            JobConfig(data=mixture).validate(world_size=1)
        shards = DataConfig(hf_streaming=True, dataset_path="/data/tokens")
        with pytest.raises(ValueError, match=self.SHARDS):
            JobConfig(data=shards).validate(world_size=1)
        alone = DataConfig(
            hf_streaming=True, hf_dataset_name="/data/corpus", tokenizer_path="/data/tokenizer"
        )
        JobConfig(data=alone).validate(world_size=1)

    def test_a_mixture_of_token_shards_refuses_it_too(self):
        sources = [DatasetSource(name="web", path="/data/web"), DatasetSource(path="/data/code")]
        with pytest.raises(ValueError, match=self.MIXTURE):
            JobConfig(data=DataConfig(hf_streaming=True, datasets=sources)).validate(world_size=1)

    def test_a_run_without_a_data_source_is_left_alone(self):
        JobConfig(data=DataConfig(hf_streaming=True)).validate(world_size=1)

    def test_the_setting_and_the_sources_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: a streaming TOML on
        ``data.hf_dataset_name`` validates, is refused once the command line adds token shards
        or mixture sources, and passes again with streaming turned off there."""
        toml = tmp_path / "streaming.toml"
        toml.write_text(
            '[data]\nhf_dataset_name = "org/corpus"\nhf_streaming = true\n'
            'tokenizer_path = "org/tokenizer"\n'
        )
        load_config(str(toml), cli_args=[]).validate(world_size=1)
        shards = ["--data.hf_dataset_name=", "--data.dataset_path=/data/tokens"]
        with pytest.raises(ValueError, match=self.SHARDS):
            load_config(str(toml), cli_args=shards).validate(world_size=1)
        sources = "--data.datasets=[{'hf_name': 'org/corpus', 'name': 'web'}]"
        with pytest.raises(ValueError, match=self.MIXTURE):
            load_config(str(toml), cli_args=[sources]).validate(world_size=1)
        off = [sources, "--data.hf_streaming=false"]
        load_config(str(toml), cli_args=off).validate(world_size=1)


class TestShardFieldsNeedTokenShards:
    """``data.file_pattern`` and ``data.token_dtype`` describe token shards, which only
    ``data.dataset_path`` and a ``[[data.datasets]]`` source with a ``path`` hold, so
    ``JobConfig.validate`` refuses either away from its default on a text run that reads
    Hugging Face data and no token shards, naming what the run reads and the defaults to put
    back. A run with no data source, on random tokens, is left alone."""

    FIELDS = (
        r", so they would be ignored: data\.file_pattern = '\*\.bin', data\.token_dtype = "
        r"'uint32'\. Leave them at their defaults \(file_pattern = '\*\.npy', token_dtype = ''\)\.$"
    )

    def test_the_issue_reproduction(self):
        """A run on ``data.hf_dataset_name`` and a mixture of one ``hf_name`` source, each with
        ``data.file_pattern = "*.bin"`` and ``data.token_dtype = "uint32"``, validated and
        trained on the tokenized corpus; both are refused. Runs that read token shards keep
        the two fields."""
        shard_fields = {"file_pattern": "*.bin", "token_dtype": "uint32"}
        alone = DataConfig(hf_dataset_name="/data/corpus", **shard_fields)
        refusal = (
            r"^These \[data\] fields describe token shards, but this run reads "
            r"data\.hf_dataset_name" + self.FIELDS
        )
        with pytest.raises(ValueError, match=refusal):
            JobConfig(data=alone).validate(world_size=1)
        hub_only = DataConfig(
            datasets=[DatasetSource(name="web", hf_name="/data/corpus")], **shard_fields
        )
        refusal = (
            r"^These \[data\] fields describe token shards, but this run builds a "
            r"\[\[data\.datasets\]\] mixture of hf_name sources only" + self.FIELDS
        )
        with pytest.raises(ValueError, match=refusal):
            JobConfig(data=hub_only).validate(world_size=1)

        on_shards = DataConfig(dataset_path="/data/tokens", **shard_fields)
        JobConfig(data=on_shards).validate(world_size=1)
        sources = [DatasetSource(name="web", hf_name="/data/corpus"), DatasetSource(path="/d/a")]
        JobConfig(data=DataConfig(datasets=sources, **shard_fields)).validate(world_size=1)

    def test_one_field_is_named_alone(self):
        refusal = (
            r"^These \[data\] fields describe token shards, but this run reads "
            r"data\.hf_dataset_name, so they would be ignored: data\.token_dtype = 'uint16'\. "
            r"Leave them at their defaults \(token_dtype = ''\)\.$"
        )
        data = DataConfig(hf_dataset_name="/data/corpus", token_dtype="uint16")
        with pytest.raises(ValueError, match=refusal):
            JobConfig(data=data).validate(world_size=1)

    def test_a_run_without_a_data_source_is_left_alone(self, tmp_path):
        """A shipped config's token-shard settings stay valid when the command line clears its
        ``data.dataset_path`` to train on random tokens."""
        toml = tmp_path / "shards.toml"
        toml.write_text('[data]\ndataset_path = "/data/tokens"\nfile_pattern = "tokenized_*.bin"\n')
        load_config(str(toml), cli_args=["--data.dataset_path="]).validate(world_size=1)

    def test_the_fields_and_the_source_may_come_from_the_command_line(self, tmp_path):
        """The check reads the config after the overrides: a TOML on token shards that the
        command line switches to ``data.hf_dataset_name`` is refused for its ``file_pattern``,
        and passes once the command line puts it back at its default."""
        toml = tmp_path / "shards.toml"
        toml.write_text('[data]\ndataset_path = "/data/tokens"\nfile_pattern = "tokenized_*.bin"\n')
        load_config(str(toml), cli_args=[]).validate(world_size=1)
        switched = ["--data.dataset_path=", "--data.hf_dataset_name=org/corpus"]
        refusal = (
            r"^These \[data\] fields describe token shards, but this run reads "
            r"data\.hf_dataset_name, so they would be ignored: data\.file_pattern = "
            r"'tokenized_\*\.bin'\. "
        )
        with pytest.raises(ValueError, match=refusal):
            load_config(str(toml), cli_args=switched).validate(world_size=1)
        reset = [*switched, "--data.file_pattern=*.npy"]
        load_config(str(toml), cli_args=reset).validate(world_size=1)
