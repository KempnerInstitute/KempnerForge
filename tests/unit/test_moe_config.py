"""Tests for the MoE settings nested in ``ModelConfig.moe`` and the shim for their flat names.

The 13 MoE fields used to be flat on ``ModelConfig`` (``num_experts``, ``moe_top_k``, ...).
They now live in ``MoEConfig``, the ``[model.moe]`` table. The flat names still load from a
TOML, the command line, a saved config or keywords, and still read as attributes, each with
a warning; a layer that sets a field both ways, to different values, is refused.
``MoEConfig.type`` never had a flat name. It and ``router`` name registered components,
which ``JobConfig`` checks on an MoE model. ``MoEConfig.latent_dim``, the routed experts'
width in a latent MoE layer, never had one either.
"""

from __future__ import annotations

import dataclasses
import json
import re
import tomllib
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from kempnerforge.config.job import JobConfig
from kempnerforge.config.loader import _instantiate_from_dict, load_config
from kempnerforge.config.model import (
    CORE_MOE_TYPE,
    CORE_MOE_TYPES,
    CORE_ROUTERS,
    LATENT_MOE_TYPE,
    ModelConfig,
)
from kempnerforge.config.registry import registry
from kempnerforge.config.training import TrainConfig
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.loop import add_moe_losses

REPO_ROOT = Path(__file__).resolve().parents[2]

RENAMED = {
    "num_experts": "num_experts",
    "moe_top_k": "top_k",
    "moe_frequency": "frequency",
    "moe_router": "router",
    "moe_shared_experts": "shared_experts",
    "moe_aux_loss_weight": "aux_loss_weight",
    "moe_capacity_factor": "capacity_factor",
    "moe_sequence_aux_loss_weight": "sequence_aux_loss_weight",
    "moe_gradient_scale": "gradient_scale",
    "moe_bias_schedule": "bias_schedule",
    "moe_packed_experts": "packed_experts",
    "moe_expert_ffn_multiplier": "expert_ffn_multiplier",
    "moe_router_z_loss_weight": "router_z_loss_weight",
}

SMALL = {"dim": 64, "n_layers": 4, "n_heads": 4, "vocab_size": 128, "max_seq_len": 32}

EVERY_FIELD = {
    "num_experts": 4,
    "top_k": 3,
    "frequency": 2,
    "router": "sigmoid_topk",
    "shared_experts": 1,
    "aux_loss_weight": 0.02,
    "capacity_factor": 1.25,
    "sequence_aux_loss_weight": 0.003,
    "gradient_scale": True,
    "bias_schedule": "cosine_decay",
    "packed_experts": True,
    "expert_ffn_multiplier": 0.5,
    "router_z_loss_weight": 0.001,
}
"""A value other than the default for every ``MoEConfig`` field with a flat name."""

NEVER_FLAT = {"type", "latent_dim"}
"""The ``MoEConfig`` fields that never had a flat name."""

FLAT_EVERY_FIELD = {flat: EVERY_FIELD[name] for flat, name in RENAMED.items()}

OLD_SAVED_MODEL = """{
  "dim": 64, "n_layers": 4, "n_heads": 4, "n_kv_heads": 4, "head_dim_override": 0,
  "vocab_size": 128, "ffn_dim_multiplier": 1.0, "ffn_hidden_dim": null,
  "norm_type": "rmsnorm", "norm_eps": 1e-05, "activation": "silu", "max_seq_len": 32,
  "rope_theta": 10000.0, "tie_embeddings": false, "qk_norm": false, "init_std": 0.02,
  "model_type": "transformer", "sdpa_backend": "auto", "attention_backend": "sdpa",
  "num_experts": 4, "moe_top_k": 2, "moe_frequency": 1, "moe_router": "softmax_topk",
  "moe_shared_experts": 0, "moe_aux_loss_weight": 0.01, "moe_capacity_factor": 0.0,
  "moe_sequence_aux_loss_weight": 0.0, "moe_gradient_scale": false,
  "moe_bias_schedule": "constant", "moe_packed_experts": false,
  "moe_expert_ffn_multiplier": 1.0, "moe_router_z_loss_weight": 0.0
}"""
"""``json.dumps(dataclasses.asdict(model_config))`` of a 4-expert model, as a config saved
before the MoE fields moved into ``ModelConfig.moe`` holds it."""


def _toml_value(value: object) -> str:
    """``value`` written as a TOML value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value) if isinstance(value, str) else repr(value)


def _write(tmp_path: Path, name: str, tables: dict[str, dict[str, object]]) -> Path:
    """A TOML file ``name`` with one table per item of ``tables``."""
    path = tmp_path / name
    path.write_text(
        "\n".join(
            f"[{table}]\n" + "".join(f"{k} = {_toml_value(v)}\n" for k, v in body.items())
            for table, body in tables.items()
        )
    )
    return path


def _moe_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """The messages of the warnings about flat MoE names among ``caught``."""
    flat = re.compile(r"\b(num_experts|moe_[a-z_]+)\b")
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, (FutureWarning, DeprecationWarning))
        and flat.search(str(w.message))
    ]


def _load(*args, **kwargs) -> tuple[JobConfig, list[str]]:
    """``load_config(*args, **kwargs)`` and the flat-MoE warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = load_config(*args, **kwargs)
    return config, _moe_warnings(caught)


class TestNestedMoEConfig:
    """``[model.moe]`` and ``--model.moe.<field>`` set ``ModelConfig.moe``."""

    def test_a_nested_toml_table_sets_the_moe_fields(self, tmp_path):
        table = {**EVERY_FIELD, "type": LATENT_MOE_TYPE, "latent_dim": 32}
        path = _write(tmp_path, "nested.toml", {"model": SMALL, "model.moe": table})
        config, flat = _load(path, cli_args=[])
        assert dataclasses.asdict(config.model.moe) == table
        assert config.model.is_moe
        assert flat == []

    def test_nested_overrides_replace_one_field_and_keep_the_rest(self, tmp_path):
        path = _write(tmp_path, "nested.toml", {"model.moe": {"num_experts": 4, "top_k": 2}})
        args = ["--model.moe.top_k=1", "--model.moe.router=sigmoid_topk"]
        config, flat = _load(path, cli_args=args)
        moe = config.model.moe
        assert (moe.num_experts, moe.top_k, moe.router) == (4, 1, "sigmoid_topk")
        assert flat == []

    def test_a_dict_round_trips_through_asdict(self):
        config = ModelConfig(**SMALL, moe=dict(EVERY_FIELD))
        assert type(config.moe).__name__ == "MoEConfig"
        assert ModelConfig(**dataclasses.asdict(config)) == config

    def test_the_moe_checks_run_in_moe_config(self):
        from kempnerforge.config.model import MoEConfig

        refusal = r"^moe\.top_k \(3\) must be <= moe\.num_experts \(2\)$"
        with pytest.raises(ValueError, match=refusal):
            MoEConfig(num_experts=2, top_k=3)
        with pytest.raises(ValueError, match=refusal):
            load_config(cli_args=["--model.moe.num_experts=2", "--model.moe.top_k=3"])
        assert MoEConfig(num_experts=0, top_k=3).top_k == 3

    def test_an_unknown_nested_key_names_moe_config(self):
        with pytest.raises(ValueError, match=r"Unknown config keys in MoEConfig: \['topk'\]"):
            load_config(cli_args=["--model.moe.topk=2"])

    def test_a_moe_that_is_neither_a_moe_config_nor_a_table_is_refused(self):
        refusal = r"^moe must be a MoEConfig or a table of its settings, got 8$"
        with pytest.raises(ValueError, match=refusal):
            load_config(cli_args=["--model.moe=8"])

    @pytest.mark.parametrize(("experts", "is_moe"), [(0, False), (2, True)])
    def test_is_moe_reads_moe_num_experts(self, experts, is_moe):
        config = ModelConfig(**SMALL, moe={"num_experts": experts, "top_k": 1})
        assert config.is_moe is is_moe


MOE = ["--model.moe.num_experts=4", "--model.moe.top_k=2"]

NAMED = {
    "type": ("moe", "MoE layer", CORE_MOE_TYPES),
    "router": ("router", "router", CORE_ROUTERS),
}
"""Each ``MoEConfig`` field that names a component: its registry category, the component in
the refusal, and the names core registers there."""


def _unregistered(field: str, value: str) -> str:
    """The refusal of ``value`` as ``model.moe.<field>``, at load and in ``validate``."""
    category, what, core = NAMED[field]
    return (
        f"model.moe.{field} = {value!r} is not registered under {category!r}. Registered "
        f"{category!r} names: {sorted({*core, *registry.list(category)})}. A plugin's {what} "
        "is registered once the module that registers it is imported, as load_config does for "
        "the modules listed in 'plugins'."
    )


class TestMoENames:
    """``model.moe.type`` and ``model.moe.router`` name registered components, which
    ``JobConfig`` checks on an MoE model when it is built and again in ``validate``."""

    def test_type_defaults_to_the_core_layer(self):
        assert ModelConfig().moe.type == CORE_MOE_TYPE
        config, _ = _load(REPO_ROOT / "configs/train/debug_moe.toml", cli_args=[])
        assert config.model.moe.type == CORE_MOE_TYPE

    def test_a_registered_type_loads_from_the_command_line(self, isolated_registry):
        isolated_registry.register("moe", "kf_cli_moe", registry.get("moe", CORE_MOE_TYPE))
        config, flat = _load(cli_args=[*MOE, "--model.moe.type=kf_cli_moe"])
        config.validate(world_size=1)
        assert config.model.moe.type == "kf_cli_moe"
        assert flat == []

    @pytest.mark.parametrize("field", sorted(NAMED))
    def test_an_unregistered_name_is_refused_when_the_config_loads(self, field):
        with pytest.raises(ValueError) as excinfo:
            load_config(cli_args=[*MOE, f"--model.moe.{field}=kf_missing"])
        assert str(excinfo.value) == _unregistered(field, "kf_missing")

    @pytest.mark.parametrize("field", sorted(NAMED))
    def test_validate_refuses_a_name_changed_after_the_config_was_built(self, field):
        config = load_config(cli_args=MOE)
        setattr(config.model.moe, field, "kf_missing")
        with pytest.raises(ValueError) as excinfo:
            config.validate(world_size=1)
        assert str(excinfo.value) == _unregistered(field, "kf_missing")

    def test_a_dense_model_checks_neither_name(self):
        config = load_config(cli_args=["--model.moe.type=kf_missing", "--model.moe.router=kf_x"])
        config.validate(world_size=1)
        assert (config.model.moe.type, config.model.moe.router) == ("kf_missing", "kf_x")

    def test_core_names_pass_before_their_modules_register_them(self, monkeypatch):
        """With nothing registered under ``moe`` or ``router``, as before core's model modules
        are imported, core's names load and the refusals list them alone."""
        monkeypatch.setitem(registry._stores, "moe", {})
        monkeypatch.setitem(registry._stores, "router", {})
        for router in CORE_ROUTERS:
            args = [*MOE, f"--model.moe.type={CORE_MOE_TYPE}", f"--model.moe.router={router}"]
            load_config(cli_args=args).validate(world_size=1)
        latent = [*MOE, f"--model.moe.type={LATENT_MOE_TYPE}", "--model.moe.latent_dim=64"]
        load_config(cli_args=latent).validate(world_size=1)
        listed = r"Registered 'moe' names: \['latent', 'standard'\]\. "
        with pytest.raises(ValueError, match=listed):
            load_config(cli_args=[*MOE, "--model.moe.type=kf_missing"])
        listed = r"Registered 'router' names: \['sigmoid_topk', 'softmax_topk'\]\. "
        with pytest.raises(ValueError, match=listed):
            load_config(cli_args=[*MOE, "--model.moe.router=kf_missing"])


LATENT = {"num_experts": 4, "top_k": 2, "type": LATENT_MOE_TYPE}


class TestLatentDim:
    """``model.moe.latent_dim`` is the width a latent MoE layer's routed experts run at: that
    type needs a positive multiple of 8 up to ``model.dim``, and every other type leaves it at
    0. A dense model checks neither."""

    def test_a_latent_layer_loads_with_its_width(self, tmp_path):
        table = {**LATENT, "latent_dim": 16}
        tables = {"model": SMALL, "model.moe": table, "train": {"seq_len": 32}}
        path = _write(tmp_path, "latent.toml", tables)
        config, flat = _load(path, cli_args=["--model.moe.latent_dim=32"])
        config.validate(world_size=1)
        assert (config.model.moe.type, config.model.moe.latent_dim) == (LATENT_MOE_TYPE, 32)
        assert flat == []

    @pytest.mark.parametrize("latent_dim", [0, -8, 1, 7, 12, 31])
    def test_the_latent_type_needs_a_positive_multiple_of_8(self, tmp_path, latent_dim):
        refusal = (
            rf"^moe\.latent_dim must be a positive multiple of 8 with moe\.type = 'latent', got "
            rf"{latent_dim}: it is the width the routed experts run at, at most model\.dim, and "
            r"their grouped GEMMs take rows of a multiple of 16 bytes in bf16 and fp16\.$"
        )
        with pytest.raises(ValueError, match=refusal):
            ModelConfig(**SMALL, moe={**LATENT, "latent_dim": latent_dim})
        path = _write(tmp_path, "latent.toml", {"model": SMALL, "model.moe": LATENT})
        with pytest.raises(ValueError, match=refusal):
            load_config(path, cli_args=[f"--model.moe.latent_dim={latent_dim}"])

    def test_the_width_runs_up_to_the_model_width(self, tmp_path):
        assert ModelConfig(**SMALL, moe={**LATENT, "latent_dim": 8}).moe.latent_dim == 8
        assert ModelConfig(**SMALL, moe={**LATENT, "latent_dim": 64}).moe.latent_dim == 64
        refusal = (
            r"^moe\.latent_dim \(72\) must be <= dim \(64\): the 'latent' MoE layer projects "
            r"each routed token from dim down to latent_dim$"
        )
        with pytest.raises(ValueError, match=refusal):
            ModelConfig(**SMALL, moe={**LATENT, "latent_dim": 72})
        path = _write(tmp_path, "latent.toml", {"model": SMALL, "model.moe": LATENT})
        with pytest.raises(ValueError, match=refusal):
            load_config(path, cli_args=["--model.moe.latent_dim=72"])

    @pytest.mark.parametrize(
        "field,value,refusal",
        [
            ("latent_dim", 0, r"^moe\.latent_dim must be a positive multiple of 8 "),
            ("latent_dim", 12, r"^moe\.latent_dim must be a positive multiple of 8 "),
            ("latent_dim", 72, r"^moe\.latent_dim \(72\) must be <= dim \(64\)"),
            ("type", CORE_MOE_TYPE, r"^moe\.latent_dim = 32 is read only with moe\.type = "),
        ],
        ids=["no_width", "unaligned", "wider_than_the_model", "standard_type"],
    )
    def test_validate_rechecks_a_config_changed_after_it_was_built(self, field, value, refusal):
        config = JobConfig(
            model=ModelConfig(**SMALL, moe={**LATENT, "latent_dim": 32}),
            train=TrainConfig(seq_len=32),
        )
        config.validate(world_size=1)
        setattr(config.model.moe, field, value)
        with pytest.raises(ValueError, match=refusal):
            config.validate(world_size=1)

    @pytest.mark.parametrize("moe_type", [CORE_MOE_TYPE, "kf_other_moe"])
    def test_another_type_leaves_the_width_at_0(self, moe_type):
        refusal = (
            rf"^moe\.latent_dim = 16 is read only with moe\.type = 'latent', and moe\.type = "
            rf"'{moe_type}'\. Set moe\.type = 'latent' to run the routed experts at that width, "
            r"or leave moe\.latent_dim at 0\.$"
        )
        moe = {"num_experts": 4, "top_k": 2, "type": moe_type}
        with pytest.raises(ValueError, match=refusal):
            ModelConfig(**SMALL, moe={**moe, "latent_dim": 16})
        with pytest.raises(ValueError, match=refusal):
            load_config(
                cli_args=[*MOE, f"--model.moe.type={moe_type}", "--model.moe.latent_dim=16"]
            )
        assert ModelConfig(**SMALL, moe=moe).moe.latent_dim == 0

    @pytest.mark.parametrize(
        "moe",
        [
            {"type": LATENT_MOE_TYPE},
            {"latent_dim": 16},
            {"type": LATENT_MOE_TYPE, "latent_dim": 72},
        ],
        ids=["latent_without_width", "width_without_latent", "wider_than_the_model"],
    )
    def test_a_dense_model_checks_neither(self, moe):
        config = ModelConfig(**SMALL, moe=moe)
        assert not config.is_moe


class TestFlatMoEKeys:
    """The flat names still work, with a warning, and conflict with the nested ones."""

    def test_the_flat_names_map_onto_moe_config(self):
        from kempnerforge.config.model import FLAT_MOE_KEYS, MoEConfig

        assert FLAT_MOE_KEYS == RENAMED
        fields = {f.name for f in dataclasses.fields(MoEConfig)}
        assert set(RENAMED.values()) == fields - NEVER_FLAT
        assert fields > NEVER_FLAT
        assert not set(RENAMED) & {f.name for f in dataclasses.fields(ModelConfig)}

    def test_flat_toml_keys_load_with_one_warning(self, tmp_path):
        flat_path = _write(tmp_path, "flat.toml", {"model": {**SMALL, **FLAT_EVERY_FIELD}})
        nested_path = _write(tmp_path, "nested.toml", {"model": SMALL, "model.moe": EVERY_FIELD})
        flat, messages = _load(flat_path, cli_args=[])
        assert flat == load_config(nested_path, cli_args=[])
        assert len(messages) == 1
        for key, name in RENAMED.items():
            assert f"model.{key} -> model.moe.{name}" in messages[0]
        assert "[model.moe]" in messages[0]

    def test_flat_command_line_keys_load_with_one_warning(self):
        args = ["--model.num_experts=4", "--model.moe_top_k=1", "--model.moe_router=sigmoid_topk"]
        config, messages = _load(cli_args=args)
        moe = config.model.moe
        assert (moe.num_experts, moe.top_k, moe.router) == (4, 1, "sigmoid_topk")
        assert len(messages) == 1
        assert "model.moe_top_k -> model.moe.top_k" in messages[0]

    def test_one_warning_names_the_flat_keys_of_both_layers(self, tmp_path):
        path = _write(tmp_path, "flat.toml", {"model": {"num_experts": 4}})
        config, messages = _load(path, cli_args=["--model.moe_top_k=1"])
        assert (config.model.moe.num_experts, config.model.moe.top_k) == (4, 1)
        assert len(messages) == 1
        assert "model.num_experts -> model.moe.num_experts" in messages[0]
        assert "model.moe_top_k -> model.moe.top_k" in messages[0]

    def test_a_key_flat_in_both_layers_is_named_once(self, tmp_path):
        path = _write(tmp_path, "flat.toml", {"model": {"num_experts": 4}})
        config, messages = _load(path, cli_args=["--model.num_experts=8"])
        assert config.model.moe.num_experts == 8
        assert len(messages) == 1
        assert messages[0].count("model.num_experts ->") == 1

    @pytest.mark.parametrize(
        ("toml", "args"),
        [
            pytest.param({"model": {"num_experts": 4, "moe_top_k": 2}}, ["--model.moe.top_k=1"]),
            pytest.param({"model.moe": {"num_experts": 4, "top_k": 2}}, ["--model.moe_top_k=1"]),
        ],
        ids=["flat-toml-nested-override", "nested-toml-flat-override"],
    )
    def test_an_override_of_either_form_replaces_the_toml_value(self, tmp_path, toml, args):
        config, _ = _load(_write(tmp_path, "job.toml", toml), cli_args=args)
        assert (config.model.moe.num_experts, config.model.moe.top_k) == (4, 1)

    def test_an_old_saved_config_rebuilds_with_the_warning(self):
        saved = json.loads(OLD_SAVED_MODEL)
        with pytest.warns(FutureWarning, match=r"model\.moe_top_k -> model\.moe\.top_k") as caught:
            model = _instantiate_from_dict(ModelConfig, saved)
        assert len(_moe_warnings(caught.list)) == 1
        expected = ModelConfig(**SMALL, moe={"num_experts": 4, "top_k": 2})
        assert model == expected
        with pytest.warns(FutureWarning, match=r"model\.num_experts -> model\.moe\.num_experts"):
            job = _instantiate_from_dict(JobConfig, {"model": saved})
        assert job.model == expected
        with pytest.warns(DeprecationWarning, match=r"moe_top_k -> moe\.top_k"):
            assert ModelConfig(**saved) == expected

    @pytest.mark.parametrize(
        ("tables", "args"),
        [
            pytest.param({"model": {"moe_top_k": 4}, "model.moe": {"top_k": 2}}, [], id="toml"),
            pytest.param({}, ["--model.moe_top_k=4", "--model.moe.top_k=2"], id="command-line"),
        ],
    )
    def test_both_forms_with_different_values_are_refused(self, tmp_path, tables, args):
        path = _write(tmp_path, "job.toml", tables) if tables else None
        refusal = (
            r"^model\.moe_top_k = 4 and model\.moe\.top_k = 2 set the same field: "
            r"model\.moe_top_k is the deprecated name of model\.moe\.top_k, so set "
            r"model\.moe\.top_k alone$"
        )
        with pytest.raises(ValueError, match=refusal):
            load_config(path, cli_args=args)

    def test_both_forms_with_one_value_load(self, tmp_path):
        path = _write(tmp_path, "job.toml", {"model": {"moe_top_k": 1}, "model.moe": {"top_k": 1}})
        config, messages = _load(path, cli_args=["--model.moe.num_experts=2"])
        assert (config.model.moe.num_experts, config.model.moe.top_k) == (2, 1)
        assert len(messages) == 1

    def test_keywords_and_moe_with_different_values_are_refused(self):
        from kempnerforge.config.model import MoEConfig

        with pytest.raises(ValueError, match=r"^moe_top_k = 4 and moe\.top_k = 2 set the same"):
            ModelConfig(moe=MoEConfig(top_k=2), moe_top_k=4)
        with pytest.raises(ValueError, match=r"^num_experts = 8 and moe\.num_experts = 0 set"):
            dataclasses.replace(ModelConfig(), num_experts=8)

    def test_a_moe_that_is_not_a_table_beside_a_flat_key_is_refused(self):
        refusal = r"^model\.moe must be a MoEConfig or a table of its settings, got 4$"
        with pytest.raises(ValueError, match=refusal):
            load_config(cli_args=["--model.moe=4", "--model.num_experts=8"])

    def test_a_moe_of_none_is_refused_with_or_without_a_flat_key(self):
        refusal = r"moe must be a MoEConfig or a table of its settings, got None$"
        with pytest.raises(ValueError, match="^" + refusal):
            ModelConfig(moe=None)
        with pytest.raises(ValueError, match="^" + refusal):
            ModelConfig(moe=None, num_experts=8)
        with pytest.raises(ValueError, match=r"^model\." + refusal):
            load_config(cli_args=["--model.moe=None", "--model.num_experts=8"])

    def test_flat_keywords_that_repeat_moe_keep_its_other_fields(self):
        config = ModelConfig(**SMALL, moe=dict(EVERY_FIELD))
        with pytest.warns(DeprecationWarning, match="Pass moe=MoEConfig"):
            same = dataclasses.replace(config, num_experts=EVERY_FIELD["num_experts"])
        assert same.moe == config.moe

    def test_the_moe_table_given_with_flat_keywords_is_left_as_it_is(self):
        moe = {"num_experts": 4}
        with pytest.warns(DeprecationWarning, match="Pass moe=MoEConfig"):
            config = ModelConfig(**SMALL, moe=moe, moe_top_k=2)
        assert (config.moe.num_experts, config.moe.top_k) == (4, 2)
        assert moe == {"num_experts": 4}

    def test_flat_keywords_build_the_nested_config_with_a_warning(self):
        with pytest.warns(DeprecationWarning, match="Pass moe=MoEConfig") as caught:
            flat = ModelConfig(**SMALL, **FLAT_EVERY_FIELD)
        assert len(_moe_warnings(caught.list)) == 1
        assert flat == ModelConfig(**SMALL, moe=dict(EVERY_FIELD))

    @pytest.mark.parametrize(("key", "name"), list(RENAMED.items()))
    def test_an_old_attribute_name_reads_moe_with_a_warning(self, key, name):
        config = ModelConfig(**SMALL, moe=dict(EVERY_FIELD))
        message = rf"^ModelConfig\.{key} is deprecated and will be removed; read "
        with pytest.warns(DeprecationWarning, match=message + rf"ModelConfig\.moe\.{name}"):
            assert getattr(config, key) == EVERY_FIELD[name]

    def test_an_old_attribute_name_is_read_only(self):
        config = ModelConfig(**SMALL)
        with pytest.raises(AttributeError, match=r"set ModelConfig\.moe\.num_experts$"):
            config.num_experts = 4
        assert config.moe.num_experts == 0


class TestShippedConfigs:
    """Every config the repo ships writes the MoE fields in ``[model.moe]``."""

    @staticmethod
    def _flat_in(model: object) -> list[str]:
        return sorted(set(RENAMED) & set(model)) if isinstance(model, dict) else []

    def test_every_shipped_toml_uses_the_nested_form(self):
        folders = ("configs", "examples", "benchmarks", "plugins", "scripts", "tests")
        paths = [path for folder in folders for path in (REPO_ROOT / folder).rglob("*.toml")]
        assert len(paths) > 20
        flat = {}
        for path in paths:
            with open(path, "rb") as f:
                model = tomllib.load(f).get("model")
            if keys := self._flat_in(model):
                flat[str(path.relative_to(REPO_ROOT))] = keys
        assert flat == {}

    def test_every_toml_block_in_the_docs_uses_the_nested_form(self):
        pages = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").rglob("*.md"))]
        pages += sorted((REPO_ROOT / "examples").rglob("*.md"))
        pages += [REPO_ROOT / "CONTRIBUTING.md", REPO_ROOT / "kempnerforge" / "README.md"]
        pages += sorted((REPO_ROOT / "benchmarks").rglob("*.md"))
        block = re.compile(r"^```toml\n(.*?)^```", re.S | re.M)
        parsed, flat = 0, []
        for page in pages:
            for text in block.findall(page.read_text()):
                try:
                    model = tomllib.loads(text).get("model")
                except tomllib.TOMLDecodeError:
                    continue
                parsed += 1
                if keys := self._flat_in(model):
                    flat.append(f"{page.relative_to(REPO_ROOT)}: {keys}")
        assert parsed > 50
        assert flat == []

    @pytest.mark.parametrize(
        "preset",
        [
            "configs/model/moe_small.toml",
            "configs/train/debug_moe.toml",
            "configs/train/moe_24gpu.toml",
            "configs/train/moe_8gpu_stress.toml",
            "configs/train/moe_ep_32gpu.toml",
            "examples/vlm/configs/vlm_debug_moe.toml",
        ],
    )
    def test_an_moe_preset_loads_without_a_warning(self, preset):
        config, messages = _load(REPO_ROOT / preset, cli_args=[])
        assert config.model.is_moe and config.model.moe.num_experts >= 4
        assert messages == []


def _train_one_step(model_config: ModelConfig) -> tuple[torch.Tensor, dict, dict]:
    """The loss of one training step from seed 0, and the weights before and after it.

    The step makes the training loop's MoE calls: ``set_moe_step``, the auxiliary and
    router z-loss terms (``add_moe_losses``), and ``balance_routers`` after the update.
    """
    torch.manual_seed(0)
    model = Transformer(model_config)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, model_config.vocab_size, (2, 17), generator=generator)
    model.set_moe_step(1, 10)
    logits = model(tokens[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].flatten())
    loss = add_moe_losses(loss, model, model_config)
    loss.backward()
    optimizer.step()
    model.balance_routers()
    return loss.detach(), before, model.state_dict()


class TestFlatAndNestedTrainAlike:
    """A model built from the flat names is the one the nested fields build, bit for bit."""

    def test_flat_and_nested_configs_give_one_model_and_one_training_step(self, tmp_path):
        flat_path = _write(tmp_path, "flat.toml", {"model": {**SMALL, **FLAT_EVERY_FIELD}})
        nested_path = _write(tmp_path, "nested.toml", {"model": SMALL, "model.moe": EVERY_FIELD})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            configs = [
                load_config(flat_path, cli_args=[]).model,
                load_config(nested_path, cli_args=[]).model,
                ModelConfig(**SMALL, **FLAT_EVERY_FIELD),
            ]
        loss, before, after = _train_one_step(configs[1])
        assert configs[1].moe.packed_experts and configs[1].moe.router == "sigmoid_topk"
        for config in (configs[0], configs[2]):
            other_loss, other_before, other_after = _train_one_step(config)
            assert torch.equal(other_loss, loss)
            for weights, other in ((before, other_before), (after, other_after)):
                assert weights.keys() == other.keys()
                for name, value in weights.items():
                    assert torch.equal(other[name], value), name
        assert any(not torch.equal(after[name], before[name]) for name in before)
