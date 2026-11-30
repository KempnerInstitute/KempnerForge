"""Tests for ``model.model_type`` on each path that builds a model.

Only a text run without pipeline parallelism builds the model ``model.model_type``
names. A VLM run builds the built-in ``Transformer`` inside its wrapper and a
pipeline-parallel run builds each stage from its blocks, so ``JobConfig.validate``
refuses another model type there, and so do those builders for a caller that skips it.
A name nothing registers is refused when the config loads, on every path, and again by
``validate`` for a config built in code; both know core's name before any model module
is imported.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from kempnerforge.config.loader import load_config
from kempnerforge.config.model import CORE_MODEL_TYPE, ModelConfig
from kempnerforge.config.registry import registry
from kempnerforge.distributed.parallel import build_parallel_model
from kempnerforge.distributed.pipeline_parallel import PipelineStageModule, build_stage_module
from kempnerforge.model.transformer import Transformer, TransformerBlock
from kempnerforge.model.vlm import VLMWrapper, build_vlm_wrapper
from kempnerforge.training import runtime
from kempnerforge.training.entry import build_model
from kempnerforge.training.loss import build_loss_fn
from kempnerforge.training.runtime import RuntimeContext

REPO_ROOT = Path(__file__).resolve().parents[2]
DEBUG_TOML = str(REPO_ROOT / "configs" / "train" / "debug.toml")

VLM = [
    "--vlm.arch=joint_decoder",
    "--vlm.max_text_len=64",
    "--vision_encoder.type=random",
    "--vision_encoder.feature_dim=64",
    "--vision_encoder.num_tokens=8",
]

RUNS = {
    "text": ([], 1),
    "vlm": (VLM, 1),
    "pipeline": (["--distributed.pp=2"], 2),
}

CPU = RuntimeContext(
    rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), device_mesh=None
)

TINY = {
    "model": {
        "dim": 64,
        "n_layers": 1,
        "n_heads": 4,
        "n_kv_heads": 4,
        "vocab_size": 64,
        "max_seq_len": 16,
    },
    "train": {"seq_len": 16, "compile_model": False},
}

PLUGIN = """\
from kempnerforge.config.registry import registry
from kempnerforge.model.transformer import Transformer


class PluginModel(Transformer):
    pass


registry.register("model", "{module}_model", PluginModel)
registry.register("norm", "{module}_norm", lambda dim, eps=1e-5: None)
"""

REFUSAL = (
    "model.model_type = 'probe_model' is not supported with {run} and never looks "
    "model.model_type up, so it would train another model than the one named. Only a text "
    "run without pipeline parallelism builds the model that model.model_type names. Set "
    "model.model_type = 'transformer', or train the named model {instead}."
)

BUILDER_REFUSAL = (
    "model.model_type = {model_type!r} is not supported by {builder}, which builds the "
    "built-in Transformer whatever model.model_type names. Only a text run without pipeline "
    "parallelism builds the model that model.model_type names. Set model.model_type = "
    "'transformer'."
)


class ProbeModel(Transformer):
    """The model a plugin registers under ``model.model_type``."""


@pytest.fixture
def probe_model(isolated_registry):
    """Register ``ProbeModel`` as ``probe_model``; returns the model types its builder saw."""
    calls: list[str] = []

    def build(model_config):
        calls.append(model_config.model_type)
        return ProbeModel(model_config)

    isolated_registry.register("model", "probe_model", build)
    return calls


@pytest.fixture
def write_plugin(tmp_path, monkeypatch, isolated_registry):
    """Write a plugin registering ``<module>_model`` and ``<module>_norm``; its
    ``sys.modules`` entry, and the registry entries it adds, go afterward."""
    written: list[str] = []
    monkeypatch.syspath_prepend(str(tmp_path))

    def write(module: str) -> str:
        (tmp_path / f"{module}.py").write_text(PLUGIN.replace("{module}", module))
        importlib.invalidate_caches()
        written.append(module)
        return module

    yield write
    for module in written:
        sys.modules.pop(module, None)


@pytest.fixture
def no_process_group(monkeypatch):
    """Run ``setup_distributed`` as rank 0; returns the calls to ``init_distributed``."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    started: list[tuple] = []
    monkeypatch.setattr(runtime, "init_distributed", lambda *a, **k: started.append(a))
    return started


def _config(run: str, *overrides: str):
    """``configs/train/debug.toml`` as a ``run`` run with ``overrides``, and its world size."""
    args, world_size = RUNS[run]
    return load_config(DEBUG_TOML, cli_args=[*args, *overrides]), world_size


def _load(tmp_path, route: str, model_type: str, plugin: str | None = None, cli=()):
    """A tiny config with ``model_type`` (and ``plugin`` imported), from a TOML or the CLI,
    with the command-line arguments ``cli`` laid over it."""
    sections = {**TINY, "model": {**TINY["model"], "model_type": model_type}}
    plugins = [plugin] if plugin else []
    if route == "cli":
        args = [f"--plugins={plugins!r}"]
        args += [
            f"--{s}.{key}={value}" for s, table in sections.items() for key, value in table.items()
        ]
        return load_config(cli_args=[*args, *cli])
    lines = [f"plugins = {json.dumps(plugins)}"]
    for section, table in sections.items():
        lines.append(f"[{section}]")
        lines += [f"{key} = {json.dumps(value)}" for key, value in table.items()]
    path = tmp_path / "job.toml"
    path.write_text("\n".join(lines) + "\n")
    return load_config(str(path), cli_args=list(cli))


def _unregistered(value: str) -> str:
    """The refusal of ``value`` as ``model.model_type``, at load and in ``validate``."""
    return (
        f"model.model_type = {value} is not registered under 'model'. Registered 'model' "
        f"names: {sorted({CORE_MODEL_TYPE, *registry.list('model')})}. A plugin's model is "
        "registered once the module that registers it is imported, as load_config does for "
        "the modules listed in 'plugins'."
    )


class TestRegisteredModelType:
    def test_a_text_run_builds_it(self, probe_model):
        config, world_size = _config("text", "--model.model_type=probe_model")
        config.validate(world_size)

        model, pipeline = build_model(config, CPU, build_loss_fn(config.train))

        assert (type(model), pipeline, probe_model) == (ProbeModel, None, ["probe_model"])

    @pytest.mark.parametrize("run", ["vlm", "pipeline"])
    def test_a_vlm_or_pipeline_run_refuses_it(self, probe_model, run):
        config, world_size = _config(run, "--model.model_type=probe_model")

        with pytest.raises(ValueError, match="^model.model_type = 'probe_model' is not supported"):
            config.validate(world_size)
        assert probe_model == []

    @pytest.mark.parametrize("run", ["vlm", "pipeline"])
    def test_the_refusal_comes_before_the_process_group_starts(
        self, probe_model, no_process_group, monkeypatch, run
    ):
        config, world_size = _config(run, "--model.model_type=probe_model")
        monkeypatch.setenv("WORLD_SIZE", str(world_size))

        with pytest.raises(ValueError, match="^model.model_type = 'probe_model' is not supported"):
            runtime.setup_distributed(config)
        assert no_process_group == []

    def test_the_vlm_refusal_names_the_setting_and_the_paths(self, probe_model):
        config, world_size = _config("vlm", "--model.model_type=probe_model")

        with pytest.raises(ValueError) as excinfo:
            config.validate(world_size)

        assert str(excinfo.value) == REFUSAL.format(
            run="[vlm]: a VLM run builds the built-in Transformer inside the VLM wrapper",
            instead="without [vlm]",
        )

    def test_the_pipeline_refusal_names_the_setting_and_the_paths(self, probe_model):
        config, world_size = _config("pipeline", "--model.model_type=probe_model")

        with pytest.raises(ValueError) as excinfo:
            config.validate(world_size)

        assert str(excinfo.value) == REFUSAL.format(
            run="pipeline parallelism (distributed.pp = 2): a pipeline-parallel run builds each "
            "stage from the built-in Transformer's blocks",
            instead="with distributed.pp = 1",
        )


class TestUnregisteredModelType:
    @pytest.mark.parametrize("run", ["text", "vlm", "pipeline"])
    def test_refused_when_the_config_loads(self, run):
        with pytest.raises(ValueError) as excinfo:
            _config(run, "--model.model_type=no_such_model")

        assert str(excinfo.value) == _unregistered("'no_such_model'")

    @pytest.mark.parametrize("route", ["toml", "cli"])
    def test_the_refusal_lists_the_registered_models(self, tmp_path, route):
        with pytest.raises(ValueError) as excinfo:
            _load(tmp_path, route, "no_such_model")

        assert str(excinfo.value) == _unregistered("'no_such_model'")
        assert "'transformer'" in str(excinfo.value).split("Registered")[1]

    def test_a_value_that_is_not_a_name_is_refused(self):
        with pytest.raises(ValueError) as excinfo:
            load_config(cli_args=["--model.model_type=5"])

        assert str(excinfo.value) == _unregistered("5")

    @pytest.mark.parametrize("run", ["text", "vlm", "pipeline"])
    def test_a_config_built_in_code_is_refused_before_the_process_group_starts(
        self, no_process_group, monkeypatch, run
    ):
        config, world_size = _config(run)
        config.model.model_type = "no_such_model"
        monkeypatch.setenv("WORLD_SIZE", str(world_size))

        with pytest.raises(ValueError) as excinfo:
            runtime.setup_distributed(config)

        assert str(excinfo.value) == _unregistered("'no_such_model'")
        assert no_process_group == []


@pytest.mark.parametrize(
    "overrides", [(), ("--model.model_type=transformer",)], ids=["default", "set"]
)
class TestBuiltInModelType:
    def test_a_vlm_run_builds_the_built_in_transformer(self, overrides):
        config, world_size = _config("vlm", *overrides)
        config.validate(world_size)

        model, pipeline = build_model(config, CPU, build_loss_fn(config.train))

        assert (type(model), type(model.transformer), pipeline) == (VLMWrapper, Transformer, None)

    def test_a_pipeline_run_builds_each_stage_from_its_blocks(self, overrides):
        config, world_size = _config("pipeline", *overrides)
        config.validate(world_size)

        stages = [build_stage_module(config.model, rank, world_size) for rank in range(world_size)]

        assert {type(stage) for stage in stages} == {PipelineStageModule}
        assert {type(block) for stage in stages for block in stage.layers.values()} == {
            TransformerBlock
        }
        layers = sorted(int(index) for stage in stages for index in stage.layers)
        assert layers == list(range(config.model.n_layers))


@pytest.mark.parametrize("model_type", ["probe_model", "no_such_model"])
class TestBuildersRefuseOtherModelTypes:
    """A caller that builds without ``JobConfig.validate`` gets the refusal from the builder,
    before the vision encoder loads or any block is built."""

    @pytest.fixture(autouse=True)
    def _no_encoder(self, monkeypatch):
        def unexpected(name):
            raise AssertionError(f"the {name!r} encoder was looked up")

        monkeypatch.setattr(registry, "get_vision_encoder", unexpected)

    def test_build_vlm_wrapper(self, probe_model, model_type):
        config, _ = _config("vlm")
        config.model.model_type = model_type

        with pytest.raises(ValueError) as excinfo:
            build_vlm_wrapper(config.model, config.vision_encoder, config.adapter, config.vlm)

        assert str(excinfo.value) == BUILDER_REFUSAL.format(
            model_type=model_type, builder="build_vlm_wrapper"
        )
        assert probe_model == []

    def test_build_parallel_model_with_a_vlm_config(self, probe_model, model_type):
        config, _ = _config("vlm")
        config.model.model_type = model_type

        with pytest.raises(ValueError) as excinfo:
            build_parallel_model(
                config.model,
                torch.device("cpu"),
                None,
                vision_config=config.vision_encoder,
                adapter_config=config.adapter,
                vlm_config=config.vlm,
            )

        assert str(excinfo.value) == BUILDER_REFUSAL.format(
            model_type=model_type, builder="build_parallel_model with a VLM config"
        )
        assert probe_model == []

    def test_a_pipeline_stage(self, probe_model, model_type):
        config, world_size = _config("pipeline")
        config.model.model_type = model_type

        with pytest.raises(ValueError) as excinfo:
            build_stage_module(config.model, 0, world_size)

        assert str(excinfo.value) == BUILDER_REFUSAL.format(
            model_type=model_type, builder="PipelineStageModule"
        )
        assert probe_model == []


class TestPluginModelType:
    @pytest.mark.parametrize("route", ["toml", "cli"])
    def test_a_plugin_model_loads_and_a_text_run_builds_it(self, tmp_path, write_plugin, route):
        module = write_plugin(f"model_plugin_{route}")
        config = _load(tmp_path, route, f"{module}_model", plugin=module)
        config.validate(1)

        model, _ = build_model(config, CPU, build_loss_fn(config.train))

        assert config.model.model_type == f"{module}_model"
        assert (type(model).__module__, type(model).__name__) == (module, "PluginModel")

    def test_a_name_another_category_registers_is_refused(self, tmp_path, write_plugin):
        module = write_plugin("model_plugin_norm")

        with pytest.raises(ValueError) as excinfo:
            _load(tmp_path, "cli", f"{module}_norm", plugin=module)

        assert str(excinfo.value) == _unregistered(f"'{module}_norm'")
        assert f"'{module}_model'" in str(excinfo.value).split("Registered")[1]

    def test_a_toml_name_the_command_line_replaces_needs_no_registration(
        self, tmp_path, write_plugin
    ):
        """The TOML's plugin model, replaced on the command line with the plugin dropped."""
        module = write_plugin("model_plugin_replaced")
        cli = ["--plugins=[]", f"--model.model_type={CORE_MODEL_TYPE}"]
        config = _load(tmp_path, "toml", f"{module}_model", plugin=module, cli=cli)
        config.validate(1)

        assert (config.model.model_type, config.plugins) == (CORE_MODEL_TYPE, [])
        assert module not in sys.modules

    def test_core_model_type_passes_before_its_module_registers_it(self):
        """A fresh interpreter, where core's model module has not registered its name yet."""
        code = (
            "from kempnerforge.config.job import JobConfig\n"
            "from kempnerforge.config.loader import load_config\n"
            "from kempnerforge.config.model import ModelConfig\n"
            "from kempnerforge.config.registry import registry\n"
            "assert registry.list('model') == []\n"
            "load_config(cli_args=['--model.model_type=transformer']).validate(1)\n"
            "print('loaded and validated')\n"
            "for refused in (\n"
            "    lambda: load_config(cli_args=['--model.model_type=no_such_model']),\n"
            "    lambda: JobConfig(model=ModelConfig(model_type='no_such_model')).validate(1),\n"
            "):\n"
            "    try:\n"
            "        refused()\n"
            "    except ValueError as e:\n"
            "        print(e)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            timeout=150,
        )

        assert result.returncode == 0, result.stderr
        refusal = (
            "model.model_type = 'no_such_model' is not registered under 'model'. Registered "
            "'model' names: ['transformer']. A plugin's model is registered once the module "
            "that registers it is imported, as load_config does for the modules listed in "
            "'plugins'."
        )
        assert result.stdout.splitlines() == ["loaded and validated", refusal, refusal]

    def test_core_model_type_is_the_name_the_transformer_registers(self):
        model = registry.get_model(CORE_MODEL_TYPE)(ModelConfig(**TINY["model"]))

        assert type(model) is Transformer
        assert ModelConfig().model_type == CORE_MODEL_TYPE
