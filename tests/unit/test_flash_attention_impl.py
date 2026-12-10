"""``model.flash_attention_impl``: activating one of PyTorch's prototype flash-attention
implementations at setup.

Torch's registry functions, the GPU they read and the module lookup are faked, so these run
on CPU without the modules the implementations import.
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import pytest
import torch

import kempnerforge.training.runtime as rt
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.training import TrainConfig

ROOT = Path(__file__).resolve().parents[2]
DEBUG_TOML = str(ROOT / "configs" / "train" / "debug.toml")
CUDA = torch.device("cuda", 0)
CPU = torch.device("cpu")
FA3_OVERRIDES = ["--model.sdpa_backend=flash", "--model.flash_attention_impl=FA3"]
EVAL_ARGV = ["eval.py", DEBUG_TOML, *FA3_OVERRIDES, "--eval.dataset_path=/unread/eval"]


def _model(impl: str | None) -> ModelConfig:
    return ModelConfig(
        dim=64,
        n_layers=1,
        n_heads=4,
        vocab_size=128,
        max_seq_len=64,
        sdpa_backend="flash",
        flash_attention_impl=impl,
    )


def _job(impl: str | None) -> JobConfig:
    return JobConfig(
        model=_model(impl),
        train=TrainConfig(batch_size=2, seq_len=4, max_steps=4, compile_model=False),
        checkpoint=CheckpointConfig(dir="unused", interval=2),
    )


class FakeTorch:
    """Torch's flash-attention registry, the GPU and the module lookup, recorded in ``events``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.listed = ["FA3", "FA4"]
        self.capability = (9, 0)
        self.installed = True
        self.error: Exception | None = None
        self.active: str | None = None
        self.events: list[str] = []
        attention = torch.nn.attention
        monkeypatch.setattr(attention, "list_flash_attention_impls", lambda: list(self.listed))
        monkeypatch.setattr(attention, "current_flash_attention_impl", lambda: self.active)
        monkeypatch.setattr(attention, "activate_flash_attention_impl", self._activate)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: self.capability
        )
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "Fake GPU")
        monkeypatch.setattr(rt, "_module_installed", self._installed)

    def _activate(self, impl: str) -> None:
        if self.error is not None:
            raise self.error
        self.events.append(f"activate {impl}")
        self.active = impl

    def _installed(self, name: str) -> bool:
        self.events.append(f"find {name}")
        return self.installed

    @property
    def activated(self) -> list[str]:
        return [event.split()[1] for event in self.events if event.startswith("activate")]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTorch:
    return FakeTorch(monkeypatch)


class TestApplyFlashAttentionImpl:
    def test_none_reads_neither_torch_nor_the_gpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(*args: object, **kwargs: object) -> None:
            pytest.fail("flash_attention_impl=None reached torch")

        for name in (
            "list_flash_attention_impls",
            "current_flash_attention_impl",
            "activate_flash_attention_impl",
        ):
            monkeypatch.setattr(torch.nn.attention, name, refuse)
        monkeypatch.setattr(torch.cuda, "get_device_capability", refuse)
        monkeypatch.setattr(rt, "_module_installed", refuse)
        for device in (CPU, CUDA):
            rt.apply_flash_attention_impl(_model(None), device)

    def test_a_set_value_is_activated_once_by_its_name(self, fake: FakeTorch) -> None:
        rt.apply_flash_attention_impl(_model("FA3"), CUDA)
        rt.apply_flash_attention_impl(_model("FA3"), CUDA)
        assert fake.events == ["find flash_attn_interface", "activate FA3"]

    def test_refuses_a_process_without_cuda(self, fake: FakeTorch) -> None:
        with pytest.raises(RuntimeError, match="needs a CUDA GPU, and this process runs on cpu"):
            rt.apply_flash_attention_impl(_model("FA3"), CPU)
        assert fake.events == []

    def test_refuses_an_implementation_torch_does_not_list(self, fake: FakeTorch) -> None:
        fake.listed = ["FA4"]
        match = r"does not list 'FA3' among its flash-attention implementations \['FA4'\]"
        with pytest.raises(RuntimeError, match=match):
            rt.apply_flash_attention_impl(_model("FA3"), CUDA)
        assert fake.events == []

    @pytest.mark.parametrize("capability", [(8, 0), (8, 9), (10, 0), (12, 0)])
    def test_refuses_a_gpu_its_kernels_do_not_support(
        self, fake: FakeTorch, capability: tuple[int, int]
    ) -> None:
        fake.capability = capability
        major, minor = capability
        match = rf"needs a Hopper GPU .*, and Fake GPU has compute capability {major}\.{minor}"
        with pytest.raises(RuntimeError, match=match):
            rt.apply_flash_attention_impl(_model("FA3"), CUDA)
        assert fake.events == []

    def test_refuses_a_missing_module_and_says_how_to_install_it(self, fake: FakeTorch) -> None:
        fake.installed = False
        match = re.escape("needs the 'flash_attn_interface' module")
        with pytest.raises(RuntimeError, match=match) as refused:
            rt.apply_flash_attention_impl(_model("FA3"), CUDA)
        assert str(refused.value).endswith("(cd hopper && python setup.py install)")
        assert fake.activated == []

    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("Module 'flash_attn_interface' does not expose FA3 kernels"),
            ModuleNotFoundError("No module named 'flash_attn_3._C'"),
        ],
    )
    def test_an_activation_error_is_raised_with_the_setting(
        self, fake: FakeTorch, error: Exception
    ) -> None:
        fake.error = error
        message = f"model.flash_attention_impl='FA3': PyTorch could not activate it: {error}"
        with pytest.raises(RuntimeError, match=re.escape(message)) as refused:
            rt.apply_flash_attention_impl(_model("FA3"), CUDA)
        assert refused.value.__cause__ is error

    def test_each_name_needs_the_module_torch_imports_for_it(self) -> None:
        from torch.nn.attention import _fa3

        from kempnerforge.config.model import FLASH_ATTENTION_IMPLS

        assert set(FLASH_ATTENTION_IMPLS) <= set(torch.nn.attention.list_flash_attention_impls())
        needs = rt.FLASH_ATTENTION_IMPL_NEEDS
        assert set(needs) == set(FLASH_ATTENTION_IMPLS) == {"FA3"}
        module_path = inspect.signature(_fa3.register_flash_attention_fa3).parameters["module_path"]
        assert needs["FA3"].module == module_path.default

    def test_the_module_lookup_imports_nothing_and_raises_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "kf_flash_probe.py").write_text('raise ImportError("imported")\n')
        monkeypatch.syspath_prepend(str(tmp_path))
        assert rt._module_installed("kf_flash_probe")
        assert "kf_flash_probe" not in sys.modules
        assert not rt._module_installed("kempnerforge_no_such_module")
        assert not rt._module_installed("kempnerforge_no_such_package.interface")


class TestTheSetupsActivateIt:
    def test_training_activates_it_before_the_process_group(
        self, monkeypatch: pytest.MonkeyPatch, fake: FakeTorch
    ) -> None:
        monkeypatch.setattr(rt, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(rt, "init_distributed", lambda cfg, seed: fake.events.append("init"))
        monkeypatch.setattr(rt, "log_job_info", lambda: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        rt.setup_distributed(_job("FA3"))
        assert fake.events == ["find flash_attn_interface", "activate FA3", "init"]

    def test_training_on_cpu_is_refused_before_the_process_group(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inits: list[int] = []
        monkeypatch.setattr(rt, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(rt, "init_distributed", lambda cfg, seed: inits.append(seed))
        monkeypatch.setattr(rt, "log_job_info", lambda: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="needs a CUDA GPU, and this process runs on cpu"):
            rt.setup_distributed(_job("FA3"))
        assert inits == []

    def test_eval_activates_it_before_the_process_group(
        self, monkeypatch: pytest.MonkeyPatch, fake: FakeTorch
    ) -> None:
        monkeypatch.syspath_prepend(str(ROOT / "scripts"))
        import eval as eval_script

        class Stop(Exception):
            """Ends the script once its process group would start."""

        def init(cfg: object, seed: int) -> None:
            fake.events.append("init")
            raise Stop

        monkeypatch.setattr(eval_script, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(eval_script, "init_distributed", init)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr("sys.argv", EVAL_ARGV)
        with pytest.raises(Stop):
            eval_script.main()
        assert fake.events == ["find flash_attn_interface", "activate FA3", "init"]

    def test_eval_on_cpu_is_refused_before_the_process_group(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.syspath_prepend(str(ROOT / "scripts"))
        import eval as eval_script

        inits: list[int] = []
        monkeypatch.setattr(eval_script, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(eval_script, "init_distributed", lambda cfg, seed: inits.append(seed))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr("sys.argv", EVAL_ARGV)
        with pytest.raises(RuntimeError, match="needs a CUDA GPU, and this process runs on cpu"):
            eval_script.main()
        assert inits == []

    def test_generate_activates_it_before_building_the_model(
        self, monkeypatch: pytest.MonkeyPatch, fake: FakeTorch
    ) -> None:
        monkeypatch.syspath_prepend(str(ROOT / "scripts"))
        import generate as generate_script

        class Stop(Exception):
            """Ends the script once it would build the model."""

        def load(config: JobConfig, device: torch.device, dtype: torch.dtype) -> None:
            fake.events.append(f"load on {device}")
            raise Stop

        monkeypatch.setattr(generate_script, "_load_model", load)
        argv = ["generate.py", DEBUG_TOML, *FA3_OVERRIDES, "--device", "cuda:0", "--prompt", "Hi"]
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(Stop):
            generate_script.main()
        assert fake.events == ["find flash_attn_interface", "activate FA3", "load on cuda:0"]

    def test_generate_on_cpu_is_refused_before_building_the_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.syspath_prepend(str(ROOT / "scripts"))
        import generate as generate_script

        loads: list[str] = []
        monkeypatch.setattr(generate_script, "_load_model", lambda *args: loads.append("load"))
        argv = ["generate.py", DEBUG_TOML, *FA3_OVERRIDES, "--device", "cpu", "--prompt", "Hi"]
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(RuntimeError, match="needs a CUDA GPU, and this process runs on cpu"):
            generate_script.main()
        assert loads == []
