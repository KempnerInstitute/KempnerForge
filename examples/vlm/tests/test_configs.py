"""Tests for what this example ships: its configs and its entry point."""

from __future__ import annotations

import importlib.util
import shlex
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kempnerforge.config.loader import load_config
from kempnerforge.config.schema import JobConfig

EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = EXAMPLE_ROOT / "configs"
CONFIGS = sorted(CONFIG_DIR.glob("*.toml"))
CONFIG_IDS = [p.name for p in CONFIGS]


def _strings(node: Any, key_path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, f"{key_path}.{key}" if key_path else key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _strings(value, f"{key_path}[{index}]")
    elif isinstance(node, str):
        yield key_path, node


def _assert_no_machine_specific_paths(path: Path) -> None:
    raw = tomllib.loads(path.read_text())
    for key, value in _strings(raw):
        assert not value.startswith("/"), f"{path.name}: {key} is an absolute path: {value!r}"
        assert "~" not in value, f"{path.name}: {key} references a home directory: {value!r}"


def test_config_dir_is_populated() -> None:
    """Refuse rather than pass vacuously: an empty glob would make every
    parametrized case below disappear silently if the directory moved."""
    assert CONFIGS, f"no configs found under {CONFIG_DIR}"


@pytest.mark.parametrize("path", CONFIGS, ids=CONFIG_IDS)
def test_config_loads_and_validates(path: Path) -> None:
    config = load_config(str(path), cli_args=[])
    assert config.is_vlm is True
    config.validate(world_size=4)


@pytest.mark.parametrize("path", CONFIGS, ids=CONFIG_IDS)
def test_config_has_no_machine_specific_paths(path: Path) -> None:
    _assert_no_machine_specific_paths(path)


def test_machine_specific_path_check_fires(tmp_path: Path) -> None:
    """Self-test for the scan above, so a passing sweep means something."""
    bad = tmp_path / "bad.toml"
    bad.write_text('[video]\ndata_root = "/absolute/cluster/share/webvid-10m"\n')
    with pytest.raises(AssertionError, match="absolute path"):
        _assert_no_machine_specific_paths(bad)

    home = tmp_path / "home.toml"
    home.write_text('[checkpoint]\ndir = "~/scratch/run"\n')
    with pytest.raises(AssertionError, match="home directory"):
        _assert_no_machine_specific_paths(home)


def test_vlm_debug_toml() -> None:
    """Parallel [vision_encoder] / [vlm] tables each load into their own config."""
    config = load_config(str(CONFIG_DIR / "vlm_debug.toml"), cli_args=[])
    assert config.is_vlm is True
    assert config.vision_encoder is not None
    assert config.vlm is not None
    assert config.vision_encoder.type == "random"
    assert config.vision_encoder.num_tokens == 64
    config.validate(world_size=1)


def test_vlm_video_webvid_toml() -> None:
    """The only preset declaring both an [adapter] table and a TOML freeze list,
    so it is the one that exercises list[FreezeSpec] instantiation."""
    config = load_config(str(CONFIG_DIR / "vlm_video_webvid.toml"), cli_args=[])
    assert config.adapter is not None
    assert config.vlm is not None
    assert [(f.module, f.frozen) for f in config.vlm.freeze] == [("vision_encoder", True)]


def test_the_readme_video_smoke_command_loads() -> None:
    """The README's quick video smoke swaps the preset's SigLIP2 encoder for the random one,
    which reads no path, so its overrides clear the path as well."""
    readme = (EXAMPLE_ROOT / "README.md").read_text()
    after = readme.split("# Quick smoke: random encoder", 1)[1]
    command = shlex.split(after.split("\n", 1)[1].split("```", 1)[0].replace("\\\n", " "))
    toml = next(token for token in command if token.endswith(".toml"))
    config = load_config(
        str(EXAMPLE_ROOT.parents[1] / toml), cli_args=command[command.index(toml) + 1 :]
    )
    assert config.vision_encoder is not None
    assert (config.vision_encoder.type, config.vision_encoder.path) == ("random", "")
    config.validate(world_size=2)


def test_vlm_7b_siglip2_toml() -> None:
    config = load_config(str(CONFIG_DIR / "vlm_7b_siglip2.toml"), cli_args=[])
    assert config.is_vlm is True
    assert config.vision_encoder is not None
    assert config.vlm is not None
    assert config.vision_encoder.type == "siglip2"
    assert config.vision_encoder.num_tokens == 0
    config.validate(world_size=4)


def _preset(path: Path) -> JobConfig | None:
    """The preset as ``load_config`` builds it, or None if it does not load.

    The parallelism cases are drawn from the presets at collection time, so a preset that
    does not load is left to ``test_config_loads_and_validates`` to report, rather than
    stopping the collection of every test in this module.
    """
    try:
        return load_config(str(path), cli_args=[])
    except (ValueError, TypeError, KeyError, NotImplementedError):
        return None


def _arch(path: Path) -> str | None:
    """The preset's arch as the loader resolves it, which defaults a missing ``arch`` line."""
    config = _preset(path)
    return config.vlm.arch if config is not None and config.vlm is not None else None


def _tp_sequence_parallel(path: Path) -> bool:
    """Whether the preset is a VLM that tensor parallelism runs with sequence parallelism."""
    config = _preset(path)
    return config is not None and config.vlm is not None and config.model.tp_sequence_parallel


UNSUPPORTED_PARALLELISM = [
    pytest.param(path, "--distributed.tp=2", "tensor", id=f"{path.name}-tp")
    for path in CONFIGS
    if _arch(path) == "mot" or _tp_sequence_parallel(path)
] + [
    pytest.param(path, "--distributed.ep=2", "expert", id=f"{path.name}-ep")
    for path in CONFIGS
    if _arch(path) in {"mot", "moma"}
]


REJECTION_REASONS = {
    ("tensor", "mot"): "MoTBlock renames the attention modules",
    ("expert", "mot"): "expects layer.attention and layer.mlp",
    ("expert", "moma"): "partitions MoEMLP experts only",
}


@pytest.mark.parametrize(("path", "override", "kind"), UNSUPPORTED_PARALLELISM)
def test_preset_rejects_parallelism_its_arch_cannot_run(
    path: Path, override: str, kind: str
) -> None:
    """Given the override a user would add, each preset that cannot run it fails validation
    with its arch's reason, not later at model build or in the first forward: every MoT
    preset, and under tensor parallelism every preset with sequence parallelism on."""
    config = load_config(str(path), cli_args=[override])
    arch = _arch(path)
    reason = REJECTION_REASONS.get((kind, arch), "with sequence parallelism on")
    match = rf"vlm.arch='{arch}' does not support {kind} parallelism.*{reason}"
    with pytest.raises(ValueError, match=match):
        config.validate(world_size=2)


TENSOR_PARALLEL_KEPT = [
    path for path in CONFIGS if _arch(path) not in {None, "mot"} and not _tp_sequence_parallel(path)
]


@pytest.mark.parametrize("path", TENSOR_PARALLEL_KEPT, ids=lambda path: path.name)
def test_preset_keeps_tensor_parallelism_with_sequence_parallelism_off(path: Path) -> None:
    """MoE or tied embeddings turn sequence parallelism off, and every arch but MoT trains
    under tensor parallelism then, so these presets still validate with it."""
    config = load_config(str(path), cli_args=["--distributed.tp=2"])
    config.validate(world_size=2)


def test_presets_cover_every_arch_and_both_tensor_parallel_outcomes() -> None:
    """The parallelism cases come from the presets, so removing a preset would drop its cases
    without a failure: every arch keeps a preset, and so does each tensor-parallel outcome."""
    assert {_arch(path) for path in CONFIGS} >= {"joint_decoder", "cross_attention", "mot", "moma"}
    assert CONFIG_DIR / "vlm_debug_moe.toml" in TENSOR_PARALLEL_KEPT
    assert any(_tp_sequence_parallel(path) for path in CONFIGS)


VLM_PRESETS = [path for path in CONFIGS if _arch(path) is not None]
PRESET_ARCHS = sorted({_arch(path) for path in VLM_PRESETS})

ARCH_OVERRIDES = [
    pytest.param(path, arch, id=f"{path.name}-{arch}")
    for path in VLM_PRESETS
    for arch in PRESET_ARCHS
    if arch != _arch(path)
]


@pytest.mark.parametrize(("path", "arch"), ARCH_OVERRIDES)
def test_an_arch_override_that_needs_another_config_class_is_rejected(
    path: Path, arch: str
) -> None:
    """``--vlm.arch`` cannot change the config class the preset's ``[vlm]`` section built, so the
    preset fails to load and says to set ``arch`` in the TOML, instead of building one arch's
    blocks behind another arch's strategy."""
    match = (
        rf"vlm.arch='{arch}' cannot be applied as an override.*Set arch = \"{arch}\" in the TOML"
    )
    with pytest.raises(ValueError, match=match):
        load_config(str(path), cli_args=[f"--vlm.arch={arch}"])


@pytest.mark.parametrize("path", VLM_PRESETS, ids=lambda path: path.name)
def test_an_arch_override_to_the_presets_own_arch_loads(path: Path) -> None:
    arch = _arch(path)
    config = load_config(str(path), cli_args=[f"--vlm.arch={arch}"])
    assert config.vlm is not None
    assert config.vlm.arch == type(config.vlm).arch == arch


def test_cross_attention_moe_preset_keeps_expert_parallelism() -> None:
    """Cross-attention turns on ``supports_expert_parallel``, so the cross-attention MoE preset
    still validates with EP."""
    config = load_config(str(CONFIG_DIR / "vlm_debug_moe.toml"), cli_args=["--distributed.ep=2"])
    config.validate(world_size=2)


def _load_entry_point() -> Any:
    spec = importlib.util.spec_from_file_location("_vlm_example_train", EXAMPLE_ROOT / "train.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entry_point_passes_the_loaded_config_through(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_entry_point()
    seen: dict[str, Any] = {}
    monkeypatch.setattr(module, "run_training", lambda config: seen.update(config=config))
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", str(CONFIG_DIR / "vlm_debug.toml"), "--train.max_steps=3"],
    )
    module.main()
    assert seen["config"].is_vlm is True
    assert seen["config"].train.max_steps == 3


def test_entry_point_requires_a_config(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_entry_point()
    monkeypatch.setattr(sys, "argv", ["train.py"])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 1


def test_eval_test_doubles_do_not_reach_this_tier() -> None:
    """The eval unit tests put a fake ``lmms_eval`` in ``sys.modules``; sharing a session
    with them must not leave it standing in for the real package here. A real install is
    fine -- the fakes are the ones with no ``__file__``."""
    doubles = sorted(
        name
        for name, module in list(sys.modules.items())
        if (name == "lmms_eval" or name.startswith("lmms_eval."))
        and getattr(module, "__file__", None) is None
    )
    assert not doubles, f"fake lmms_eval modules are live outside their own tier: {doubles}"
