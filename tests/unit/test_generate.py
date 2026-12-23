"""Unit tests for KV-cache and text generation."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

import kempnerforge.model.generate as generate_module
from kempnerforge.config.schema import ModelConfig
from kempnerforge.model.attention import KVCache
from kempnerforge.model.generate import generate, sample
from kempnerforge.model.transformer import Transformer

ROOT = Path(__file__).resolve().parents[2]


def _tiny_config() -> ModelConfig:
    return ModelConfig(dim=64, n_layers=2, n_heads=2, vocab_size=128, max_seq_len=64)


def _tiny_model() -> Transformer:
    config = _tiny_config()
    model = Transformer(config)
    model.eval()
    return model


def _windowed_model(window: int) -> Transformer:
    """A small model with ``model.sliding_window``; the same weights at every call."""
    torch.manual_seed(0)
    config = ModelConfig(
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=128,
        max_seq_len=64,
        sliding_window=window,
    )
    return Transformer(config).eval()


class TestKVCache:
    def test_update_shapes(self):
        cache = KVCache(
            batch_size=2,
            max_seq_len=32,
            n_kv_heads=2,
            head_dim=16,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        k_new = torch.randn(2, 2, 5, 16)
        v_new = torch.randn(2, 2, 5, 16)

        k_all, v_all = cache.update(k_new, v_new)
        assert k_all.shape == (2, 2, 5, 16)
        assert v_all.shape == (2, 2, 5, 16)
        assert cache.seq_len == 5

    def test_incremental_update(self):
        cache = KVCache(
            batch_size=1,
            max_seq_len=16,
            n_kv_heads=1,
            head_dim=8,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        k1 = torch.randn(1, 1, 3, 8)
        v1 = torch.randn(1, 1, 3, 8)
        k_all, v_all = cache.update(k1, v1)
        assert k_all.shape == (1, 1, 3, 8)
        assert cache.seq_len == 3

        k2 = torch.randn(1, 1, 1, 8)
        v2 = torch.randn(1, 1, 1, 8)
        k_all, v_all = cache.update(k2, v2)
        assert k_all.shape == (1, 1, 4, 8)
        assert cache.seq_len == 4

        assert torch.allclose(k_all[:, :, :3, :], k1)
        assert torch.allclose(k_all[:, :, 3:4, :], k2)

    def test_initial_state(self):
        cache = KVCache(
            batch_size=1,
            max_seq_len=8,
            n_kv_heads=2,
            head_dim=4,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        assert cache.seq_len == 0
        assert cache.k.shape == (1, 2, 8, 4)
        assert cache.v.shape == (1, 2, 8, 4)


class TestSampling:
    def test_greedy(self):
        """Temperature 0 should always pick the highest-logit token."""
        logits = torch.tensor([[1.0, 5.0, 2.0, 3.0]])
        token = sample(logits, temperature=0, top_k=0, top_p=1.0)
        assert token.item() == 1

    def test_greedy_deterministic(self):
        """Greedy should be deterministic across calls."""
        logits = torch.randn(4, 128)
        t1 = sample(logits, temperature=0, top_k=0, top_p=1.0)
        t2 = sample(logits, temperature=0, top_k=0, top_p=1.0)
        assert torch.equal(t1, t2)

    def test_top_k_restricts(self):
        """Top-k should only sample from the top k tokens."""
        logits = torch.full((1, 100), -100.0)
        logits[0, 42] = 10.0
        logits[0, 7] = 9.0
        logits[0, 99] = 8.0

        for _ in range(10):
            token = sample(logits.clone(), temperature=1.0, top_k=1, top_p=1.0)
            assert token.item() == 42

    def test_top_p_restricts(self):
        """Top-p should restrict to the nucleus of highest-probability tokens."""
        logits = torch.tensor([[10.0, -10.0, -10.0, -10.0]])
        for _ in range(10):
            token = sample(logits.clone(), temperature=1.0, top_k=0, top_p=0.5)
            assert token.item() == 0

    def test_temperature_scaling(self):
        """High temperature should make distribution more uniform (higher entropy)."""
        logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])

        low_t = (logits / 0.1).softmax(dim=-1)
        high_t = (logits / 10.0).softmax(dim=-1)

        entropy_low = -(low_t * low_t.log()).sum()
        entropy_high = -(high_t * high_t.log()).sum()
        assert entropy_high > entropy_low

    def test_batch_sampling(self):
        """Sampling should work with batched logits."""
        logits = torch.randn(8, 64)
        tokens = sample(logits, temperature=1.0, top_k=0, top_p=1.0)
        assert tokens.shape == (8,)
        assert (tokens >= 0).all() and (tokens < 64).all()


class TestGenerate:
    def test_output_length(self):
        """Output should be prompt_len + max_new_tokens."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (1, 5))
        output = generate(model, prompt, max_new_tokens=10, temperature=0)
        assert output.shape == (1, 15)

    def test_prompt_preserved(self):
        """The prompt should be preserved at the beginning of the output."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (1, 8))
        output = generate(model, prompt, max_new_tokens=5, temperature=0)
        assert torch.equal(output[:, :8], prompt)

    def test_greedy_deterministic(self):
        """Greedy generation should be deterministic."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (1, 4))
        out1 = generate(model, prompt, max_new_tokens=10, temperature=0)
        out2 = generate(model, prompt, max_new_tokens=10, temperature=0)
        assert torch.equal(out1, out2)

    def test_valid_token_ids(self):
        """All generated tokens should be valid vocab indices."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (1, 4))
        output = generate(model, prompt, max_new_tokens=20, temperature=1.0)
        assert (output >= 0).all()
        assert (output < 128).all()

    def test_eos_stopping(self):
        """Generation should stop early when EOS is produced."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (1, 3))

        full_output = generate(model, prompt, max_new_tokens=10, temperature=0)
        first_token = full_output[0, 3].item()

        output = generate(
            model,
            prompt,
            max_new_tokens=50,
            temperature=0,
            eos_token_id=first_token,
        )
        generated_len = output.shape[1] - prompt.shape[1]
        assert generated_len == 1

    def test_batch_generation(self):
        """Generation should work with batch_size > 1."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (3, 6))
        output = generate(model, prompt, max_new_tokens=8, temperature=1.0)
        assert output.shape == (3, 14)

    def test_model_restored_to_train_mode(self):
        """generate() should restore model to its original training mode."""
        model = _tiny_model()
        model.train()
        assert model.training is True
        prompt = torch.randint(0, 128, (1, 4))
        generate(model, prompt, max_new_tokens=3, temperature=0)
        assert model.training is True

    def test_model_stays_in_eval(self):
        """If model was already in eval, it should stay in eval."""
        model = _tiny_model()
        model.eval()
        prompt = torch.randint(0, 128, (1, 4))
        generate(model, prompt, max_new_tokens=3, temperature=0)
        assert model.training is False

    def test_no_gradients(self):
        """Generation should not accumulate any gradients."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (1, 4))
        generate(model, prompt, max_new_tokens=5, temperature=0)
        for param in model.parameters():
            assert param.grad is None

    def test_kv_cache_with_gqa(self):
        """Generation should work with GQA (n_kv_heads < n_heads)."""
        config = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            vocab_size=128,
            max_seq_len=64,
        )
        model = Transformer(config)
        model.eval()
        prompt = torch.randint(0, 128, (1, 5))
        output = generate(model, prompt, max_new_tokens=8, temperature=0)
        assert output.shape == (1, 13)

    def test_max_new_tokens_zero(self):
        """max_new_tokens=0 should return the prompt unchanged."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (1, 5))
        output = generate(model, prompt, max_new_tokens=0, temperature=0)
        assert torch.equal(output, prompt)

    def test_rejects_exceeding_max_seq_len(self):
        """Should raise if prompt + max_new_tokens exceeds model max_seq_len."""
        model = _tiny_model()
        prompt = torch.randint(0, 128, (1, 50))
        import pytest

        with pytest.raises(ValueError, match="exceeds model max_seq_len"):
            generate(model, prompt, max_new_tokens=20, temperature=0)

    @pytest.mark.parametrize(
        "omitted",
        [("token_embedding",), ("output_head",), ("token_embedding", "output_head")],
    )
    def test_rejects_model_without_embedding_or_head(self, monkeypatch, omitted):
        """A model missing either module is rejected before the mode switch or any cache."""
        allocated = []

        def spy(*args, **kwargs):
            allocated.append(args)
            return KVCache(*args, **kwargs)

        monkeypatch.setattr("kempnerforge.model.generate.KVCache", spy)
        model = Transformer(_tiny_config(), **{f"include_{name}": False for name in omitted})
        prompt = torch.randint(0, 128, (1, 4))
        with pytest.raises(ValueError, match=r"generate\(\)") as exc_info:
            generate(model, prompt, max_new_tokens=3, temperature=0)
        message = str(exc_info.value)
        for name in ("token_embedding", "output_head"):
            assert (f"include_{name}=True" in message) == (name in omitted)
        assert allocated == []
        assert model.training


class TestWindowCache:
    """``window_cache=True`` decodes a windowed model against ``sliding_window`` slots."""

    @staticmethod
    def _built(monkeypatch, name: str) -> list:
        """Every cache of the class ``name`` that ``generate`` builds, in order."""
        cls = getattr(generate_module, name)
        built = []

        def build(*args, **kwargs):
            built.append(cls(*args, **kwargs))
            return built[-1]

        monkeypatch.setattr(generate_module, name, build)
        return built

    @pytest.mark.parametrize(
        "window", [4, 8], ids=["prompt_past_the_window", "prompt_in_the_window"]
    )
    def test_window_cache_generates_the_full_caches_tokens_in_w_slots(self, monkeypatch, window):
        model = _windowed_model(window)
        prompt = torch.randint(0, 128, (2, 6), generator=torch.Generator().manual_seed(0))
        full = generate(model, prompt, max_new_tokens=12, temperature=0)
        slots = self._built(monkeypatch, "SlidingWindowKVCache")
        windowed = generate(model, prompt, max_new_tokens=12, temperature=0, window_cache=True)
        assert torch.equal(windowed, full)
        assert len(slots) == 2
        assert all(cache.k.shape == cache.v.shape == (2, 2, window, 16) for cache in slots)
        assert all(cache.seq_len == 18 for cache in slots)

    def test_window_cache_needs_a_window(self):
        """Refused before the mode switch, as a model without its head is."""
        model = _tiny_model().train()
        prompt = torch.randint(0, 128, (1, 4))
        with pytest.raises(ValueError, match="model.sliding_window is not set"):
            generate(model, prompt, max_new_tokens=3, temperature=0, window_cache=True)
        assert model.training

    @pytest.mark.parametrize(
        ("window", "window_cache"), [(16, True), (4, False)], ids=["covers_every_key", "default"]
    )
    def test_the_full_cache_where_the_window_saves_nothing_or_is_not_asked_for(
        self, monkeypatch, window, window_cache
    ):
        """A window of at least prompt + max_new_tokens needs every slot of the full cache,
        and without ``window_cache`` a windowed model decodes against it as before."""
        full = self._built(monkeypatch, "KVCache")
        model = _windowed_model(window)
        prompt = torch.randint(0, 128, (1, 6), generator=torch.Generator().manual_seed(1))
        asked = {"window_cache": True} if window_cache else {}
        generate(model, prompt, max_new_tokens=10, temperature=0, **asked)
        assert [tuple(cache.k.shape) for cache in full] == [(1, 2, 16, 16)] * 2


def _generate_script():
    """``scripts/generate.py`` as a module, so ``main`` can run with the model load replaced."""
    spec = importlib.util.spec_from_file_location(
        "kempnerforge_generate_script", ROOT / "scripts" / "generate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Loaded(Exception):
    """Stops ``main`` at the model load."""


class TestGenerateScriptOverrides:
    def test_an_override_reaches_the_config(self, monkeypatch):
        """argparse leaves --section.key=value for load_config."""
        script = _generate_script()
        seen = []

        def _load_model(config, device, dtype):
            seen.append(config.checkpoint.load_path)
            raise _Loaded

        monkeypatch.setattr(script, "_load_model", _load_model)
        config = str(ROOT / "configs" / "train" / "debug.toml")
        argv = ["generate.py", config, "--checkpoint.load_path=/ckpt", "--prompt", "Hi"]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(_Loaded):
            script.main()
        assert seen == ["/ckpt"]

    @pytest.mark.parametrize("layer", ["toml", "command-line"])
    def test_the_resume_path_of_a_training_config_is_ignored(self, monkeypatch, tmp_path, layer):
        """``checkpoint.resume_path`` names the checkpoint a training run starts from, and the
        config refuses it beside the ``checkpoint.load_path`` generation loads, so generation
        unsets it."""
        script = _generate_script()
        seen = []

        def _load_model(config, device, dtype):
            seen.append((config.checkpoint.load_path, config.checkpoint.resume_path))
            raise _Loaded

        monkeypatch.setattr(script, "_load_model", _load_model)
        config = tmp_path / "train.toml"
        named = "/runs/a/step_150"
        config.write_text(f'[checkpoint]\nresume_path = "{named}"\n' if layer == "toml" else "")
        resume = [f"--checkpoint.resume_path={named}"] if layer == "command-line" else []
        argv = ["generate.py", str(config), *resume, "--checkpoint.load_path=/ckpt"]
        monkeypatch.setattr(sys, "argv", [*argv, "--prompt", "Hi"])
        with pytest.raises(_Loaded):
            script.main()
        assert seen == [("/ckpt", None)]

    def test_a_space_separated_override_is_refused_before_the_model_loads(self, monkeypatch):
        """argparse also leaves the value after an unknown key, and load_config refuses the
        pair instead of loading the key as true."""
        script = _generate_script()
        monkeypatch.setattr(script, "_load_model", lambda *args: pytest.fail("model loaded"))
        config = str(ROOT / "configs" / "train" / "debug.toml")
        argv = ["generate.py", config, "--checkpoint.load_path", "/ckpt", "--prompt", "Hi"]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(ValueError, match="write --checkpoint.load_path=/ckpt$"):
            script.main()


class _Tokenizer:
    """Stands in for a Hugging Face tokenizer: three prompt ids, an empty decode."""

    eos_token_id = 0

    def encode(self, text, return_tensors=None):
        return torch.tensor([[1, 2, 3]])

    def decode(self, ids, skip_special_tokens=False):
        return ""


class TestGenerateScriptWindowCache:
    @pytest.mark.parametrize("flag", [True, False], ids=["window_cache", "full_cache"])
    def test_the_flag_reaches_generate(self, monkeypatch, flag):
        script = _generate_script()
        seen = {}

        def _generate(model, input_ids, **kwargs):
            seen.update(kwargs)
            return input_ids

        monkeypatch.setattr(script, "_load_model", lambda config, *args: _windowed_model(8))
        monkeypatch.setattr(script, "generate", _generate)
        auto = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: _Tokenizer())
        monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=auto))
        config = str(ROOT / "configs" / "train" / "debug.toml")
        argv = ["generate.py", config, "--model.sliding_window=8", "--data.tokenizer_path=t"]
        argv += ["--prompt", "Hi", "--device", "cpu"] + (["--window_cache"] if flag else [])
        monkeypatch.setattr(sys, "argv", argv)
        script.main()
        assert seen["window_cache"] is flag

    def test_window_cache_needs_a_window_before_the_model_loads(self, monkeypatch, capsys):
        script = _generate_script()
        monkeypatch.setattr(script, "_load_model", lambda *args: pytest.fail("model loaded"))
        config = str(ROOT / "configs" / "train" / "debug.toml")
        monkeypatch.setattr(
            sys, "argv", ["generate.py", config, "--prompt", "Hi", "--window_cache"]
        )
        with pytest.raises(SystemExit) as stopped:
            script.main()
        assert stopped.value.code == 1
        assert "--window_cache needs model.sliding_window" in capsys.readouterr().err


class TestGenerateScriptGroupedGemmDims:
    MOE_DIM_36 = ["--model.dim=36", "--model.n_heads=2", "--model.n_kv_heads=2", "--prompt", "Hi"]

    @pytest.mark.parametrize("dtype", [None, "bfloat16", "float16"])
    def test_a_16_bit_dtype_is_refused_before_the_model_loads(self, monkeypatch, dtype):
        script = _generate_script()
        monkeypatch.setattr(script, "_load_model", lambda *args: pytest.fail("model loaded"))
        config = str(ROOT / "configs" / "train" / "debug_moe.toml")
        asked = ["--dtype", dtype] if dtype else []
        monkeypatch.setattr(sys, "argv", ["generate.py", config, *self.MOE_DIM_36, *asked])
        name = dtype or "bfloat16"
        message = rf"^model.dim \(36\) must be a multiple of 8 .*\(--dtype {name}\)"
        with pytest.raises(ValueError, match=message):
            script.main()

    def test_float32_loads_the_model(self, monkeypatch):
        script = _generate_script()
        seen = []

        def _load_model(config, device, dtype):
            seen.append(dtype)
            raise _Loaded

        monkeypatch.setattr(script, "_load_model", _load_model)
        config = str(ROOT / "configs" / "train" / "debug_moe.toml")
        argv = ["generate.py", config, *self.MOE_DIM_36, "--dtype", "float32", "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(_Loaded):
            script.main()
        assert seen == [torch.float32]

    @pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
    def test_a_latent_moe_model_loads_where_the_standard_type_is_refused(self, monkeypatch, dtype):
        script = _generate_script()
        seen = []

        def _load_model(config, device, dtype):
            seen.append((config.model.moe.type, dtype))
            raise _Loaded

        monkeypatch.setattr(script, "_load_model", _load_model)
        config = str(ROOT / "configs" / "train" / "debug_moe.toml")
        asked = [config, *self.MOE_DIM_36, "--dtype", dtype, "--device", "cpu"]
        latent = ["--model.moe.type=latent", "--model.moe.latent_dim=32"]
        monkeypatch.setattr(sys, "argv", ["generate.py", *asked, *latent])
        with pytest.raises(_Loaded):
            script.main()
        assert seen == [("latent", getattr(torch, dtype))]
        monkeypatch.setattr(sys, "argv", ["generate.py", *asked, "--model.moe.type=standard"])
        message = rf"^model.dim \(36\) must be a multiple of 8 .*\(--dtype {dtype}\)"
        with pytest.raises(ValueError, match=message):
            script.main()
        assert len(seen) == 1
