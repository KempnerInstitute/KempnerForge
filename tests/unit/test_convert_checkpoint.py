"""Unit tests for checkpoint format conversion key mapping."""

from __future__ import annotations

import json
import logging
import re
import shutil
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from convert_checkpoint import (
    _build_hf_config,
    _hf_to_kf_key,
    _kf_to_hf_key,
    dcp_to_hf,
    hf_to_dcp,
    main,
)

from kempnerforge.checkpoint.manager import derive_buffers, derived_buffer_owners
from kempnerforge.config.loader import load_config
from kempnerforge.config.schema import ModelConfig, MoEConfig
from kempnerforge.distributed.pipeline_parallel import build_stage_module
from kempnerforge.model.mlp import build_mlp
from kempnerforge.model.moe import MoEMLP, build_router
from kempnerforge.model.router import SigmoidTopKRouter
from kempnerforge.model.transformer import Transformer


class TestKFtoHFKeyMapping:
    def test_embedding(self):
        assert _kf_to_hf_key("token_embedding.embedding.weight") == "model.embed_tokens.weight"

    def test_output_head(self):
        assert _kf_to_hf_key("output_head.proj.weight") == "lm_head.weight"

    def test_final_norm(self):
        assert _kf_to_hf_key("norm.weight") == "model.norm.weight"

    def test_attention_proj(self):
        assert (
            _kf_to_hf_key("layers.0.attention.q_proj.weight")
            == "model.layers.0.self_attn.q_proj.weight"
        )
        assert (
            _kf_to_hf_key("layers.5.attention.k_proj.weight")
            == "model.layers.5.self_attn.k_proj.weight"
        )
        assert (
            _kf_to_hf_key("layers.31.attention.v_proj.weight")
            == "model.layers.31.self_attn.v_proj.weight"
        )
        assert (
            _kf_to_hf_key("layers.31.attention.o_proj.weight")
            == "model.layers.31.self_attn.o_proj.weight"
        )

    def test_attention_norm(self):
        assert (
            _kf_to_hf_key("layers.0.attention_norm.weight")
            == "model.layers.0.input_layernorm.weight"
        )

    def test_mlp_norm(self):
        assert (
            _kf_to_hf_key("layers.0.mlp_norm.weight")
            == "model.layers.0.post_attention_layernorm.weight"
        )

    def test_mlp_projections(self):
        assert (
            _kf_to_hf_key("layers.0.mlp.gate_proj.weight") == "model.layers.0.mlp.gate_proj.weight"
        )
        assert _kf_to_hf_key("layers.0.mlp.up_proj.weight") == "model.layers.0.mlp.up_proj.weight"
        assert (
            _kf_to_hf_key("layers.0.mlp.down_proj.weight") == "model.layers.0.mlp.down_proj.weight"
        )


class TestHFtoKFKeyMapping:
    def test_embedding(self):
        assert _hf_to_kf_key("model.embed_tokens.weight") == "token_embedding.embedding.weight"

    def test_output_head(self):
        assert _hf_to_kf_key("lm_head.weight") == "output_head.proj.weight"

    def test_final_norm(self):
        assert _hf_to_kf_key("model.norm.weight") == "norm.weight"

    def test_attention_proj(self):
        assert (
            _hf_to_kf_key("model.layers.0.self_attn.q_proj.weight")
            == "layers.0.attention.q_proj.weight"
        )

    def test_attention_norm(self):
        assert (
            _hf_to_kf_key("model.layers.0.input_layernorm.weight")
            == "layers.0.attention_norm.weight"
        )

    def test_mlp_norm(self):
        assert (
            _hf_to_kf_key("model.layers.0.post_attention_layernorm.weight")
            == "layers.0.mlp_norm.weight"
        )


class TestRoundTrip:
    @pytest.mark.parametrize(
        "kf_key",
        [
            "token_embedding.embedding.weight",
            "output_head.proj.weight",
            "norm.weight",
            "layers.0.attention.q_proj.weight",
            "layers.0.attention.k_proj.weight",
            "layers.0.attention.v_proj.weight",
            "layers.0.attention.o_proj.weight",
            "layers.0.attention_norm.weight",
            "layers.0.mlp_norm.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.31.attention.q_proj.weight",
        ],
    )
    def test_kf_to_hf_to_kf(self, kf_key):
        assert _hf_to_kf_key(_kf_to_hf_key(kf_key)) == kf_key


class TestMoEKFtoHFKeyMapping:
    def test_router_gate(self):
        assert (
            _kf_to_hf_key("layers.0.mlp.router.gate.weight")
            == "model.layers.0.block_sparse_moe.gate.weight"
        )

    def test_router_expert_bias(self):
        assert _kf_to_hf_key("layers.0.mlp.router.expert_bias") == "model.layers.0.mlp.expert_bias"

    def test_expert_projections(self):
        """Mixtral's w1, w2 and w3 are the gate, down and up projections."""
        assert (
            _kf_to_hf_key("layers.0.mlp.experts.0.gate_proj.weight")
            == "model.layers.0.block_sparse_moe.experts.0.w1.weight"
        )
        assert (
            _kf_to_hf_key("layers.0.mlp.experts.3.up_proj.weight")
            == "model.layers.0.block_sparse_moe.experts.3.w3.weight"
        )
        assert (
            _kf_to_hf_key("layers.0.mlp.experts.7.down_proj.weight")
            == "model.layers.0.block_sparse_moe.experts.7.w2.weight"
        )

    def test_shared_expert(self):
        assert (
            _kf_to_hf_key("layers.0.mlp.shared_expert.gate_proj.weight")
            == "model.layers.0.mlp.shared_experts.gate_proj.weight"
        )
        assert (
            _kf_to_hf_key("layers.0.mlp.shared_expert.up_proj.weight")
            == "model.layers.0.mlp.shared_experts.up_proj.weight"
        )

    def test_router_gate_different_layers(self):
        assert (
            _kf_to_hf_key("layers.15.mlp.router.gate.weight")
            == "model.layers.15.block_sparse_moe.gate.weight"
        )


class TestMoEHFtoKFKeyMapping:
    def test_mixtral_router_gate(self):
        assert (
            _hf_to_kf_key("model.layers.3.block_sparse_moe.gate.weight")
            == "layers.3.mlp.router.gate.weight"
        )

    @pytest.mark.parametrize(
        "mixtral,kf", [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")]
    )
    def test_mixtral_expert_projections(self, mixtral, kf):
        assert (
            _hf_to_kf_key(f"model.layers.0.block_sparse_moe.experts.5.{mixtral}.weight")
            == f"layers.0.mlp.experts.5.{kf}.weight"
        )

    def test_router_gate(self):
        assert _hf_to_kf_key("model.layers.0.mlp.gate.weight") == "layers.0.mlp.router.gate.weight"

    def test_router_expert_bias(self):
        assert _hf_to_kf_key("model.layers.0.mlp.expert_bias") == "layers.0.mlp.router.expert_bias"

    def test_expert_projections(self):
        assert (
            _hf_to_kf_key("model.layers.0.mlp.experts.0.gate_proj.weight")
            == "layers.0.mlp.experts.0.gate_proj.weight"
        )

    def test_shared_experts(self):
        assert (
            _hf_to_kf_key("model.layers.0.mlp.shared_experts.gate_proj.weight")
            == "layers.0.mlp.shared_expert.gate_proj.weight"
        )

    def test_gate_proj_not_confused_with_router_gate(self):
        """mlp.gate_proj should NOT become mlp.router.gate_proj."""
        assert (
            _hf_to_kf_key("model.layers.0.mlp.gate_proj.weight") == "layers.0.mlp.gate_proj.weight"
        )


class TestMoERoundTrip:
    @pytest.mark.parametrize(
        "kf_key",
        [
            "layers.0.mlp.router.gate.weight",
            "layers.0.mlp.router.expert_bias",
            "layers.0.mlp.experts.0.gate_proj.weight",
            "layers.0.mlp.experts.0.up_proj.weight",
            "layers.0.mlp.experts.0.down_proj.weight",
            "layers.0.mlp.experts.7.gate_proj.weight",
            "layers.0.mlp.shared_expert.gate_proj.weight",
            "layers.0.mlp.shared_expert.up_proj.weight",
            "layers.0.mlp.shared_expert.down_proj.weight",
            "layers.15.mlp.router.gate.weight",
            "layers.15.mlp.experts.3.down_proj.weight",
        ],
    )
    def test_moe_kf_to_hf_to_kf(self, kf_key):
        assert _hf_to_kf_key(_kf_to_hf_key(kf_key)) == kf_key


def _refuse_to_build(*args, **kwargs):
    raise AssertionError("from_pretrained builds the model and can run the repository's code")


class _Opaque:
    """An object ``torch.load(weights_only=True)`` refuses to unpickle."""


class TestWeightFiles:
    """hf-to-dcp reads the weight files transformers loads by default, locally or from the Hub.

    A Hub model is read without building a Hugging Face model or importing the repository's
    code: each file comes from ``hf_hub_download``.
    """

    @staticmethod
    def _repo(path: Path, files: dict[str, dict], index: dict | None = None) -> Path:
        """A model directory holding ``files``, an index if given, and a config whose auto_map
        names the repository's own module, which writes ``ran.txt`` beside it if imported."""
        from safetensors.torch import save_file

        path.mkdir(parents=True)
        auto_map = {"AutoModelForCausalLM": "probe.ProbeForCausalLM"}
        (path / "config.json").write_text(json.dumps({"model_type": "probe", "auto_map": auto_map}))
        marker = str(path / "ran.txt")
        (path / "probe.py").write_text(
            f"import pathlib\npathlib.Path({marker!r}).write_text('ran')\n"
        )
        for name, weights in files.items():
            if name.endswith(".safetensors"):
                save_file(weights, path / name)
            else:
                torch.save(weights, path / name)
        if index is not None:
            (path / index["name"]).write_text(json.dumps({"weight_map": index["weight_map"]}))
        return path

    @staticmethod
    def _hub(
        monkeypatch,
        snapshots: list[Path],
        moves_to: str | None = None,
        cached: set[str] | None = None,
    ) -> list[tuple]:
        """Serve snapshot directories, each named for its commit, through ``hf_hub_download``.

        ``main`` is at the first snapshot; with ``moves_to`` it moves to that commit after the
        first file is downloaded. With ``cached``, a lookup cannot reach the Hub and only those
        files are had, from the cache. Returns each request's ``(filename, revision)``, with
        ``"cache"`` added for a request that reads the cache only.
        """
        import huggingface_hub
        import transformers
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        commits = {snapshot.name: snapshot for snapshot in snapshots}
        refs = {"main": snapshots[0].name}
        asked: list[tuple] = []

        def hf_hub_download(repo_id, filename, revision=None, local_files_only=False, **kwargs):
            assert repo_id == "org/model"
            asked.append(
                (filename, revision, "cache") if local_files_only else (filename, revision)
            )
            commit = revision or refs["main"]
            if (cached is not None or local_files_only) and filename not in (cached or ()):
                raise LocalEntryNotFoundError(f"{filename} cannot be had: the Hub is unreachable")
            if not (commits[commit] / filename).exists():
                raise EntryNotFoundError(f"{filename} is not in {repo_id} at {commit}")
            if moves_to is not None:
                refs["main"] = moves_to
            return str(commits[commit] / filename)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", _refuse_to_build)
        return asked

    INDEX = {
        "name": "model.safetensors.index.json",
        "weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"},
    }
    BIN_INDEX = {
        "name": "pytorch_model.bin.index.json",
        "weight_map": {"a": "pytorch_model-1.bin", "b": "pytorch_model-2.bin"},
    }

    def test_a_hub_id_reads_model_safetensors_and_not_an_adapter(self, tmp_path, monkeypatch):
        from convert_checkpoint import _load_hf_hub

        model = {"model.norm.weight": torch.arange(4, dtype=torch.float32)}
        adapter = {"model.norm.weight": torch.zeros(4)}
        files = {"model.safetensors": model, "adapter_model.safetensors": adapter}
        repo = self._repo(tmp_path / "c0", files)
        asked = self._hub(monkeypatch, [repo])

        loaded = _load_hf_hub("org/model")

        assert asked == [("model.safetensors", None)]
        assert torch.equal(loaded["model.norm.weight"], model["model.norm.weight"])
        assert loaded["model.norm.weight"].dtype == torch.float32
        assert not (repo / "ran.txt").exists(), "the repository's module was imported"

    def test_a_hub_index_gives_its_shards_and_no_other_file(self, tmp_path, monkeypatch):
        from convert_checkpoint import _load_hf_hub

        files = {
            "model-1.safetensors": {"a": torch.ones(2)},
            "model-2.safetensors": {"b": torch.full((2,), 2.0)},
            "stray.safetensors": {"a": torch.zeros(2)},
        }
        repo = self._repo(tmp_path / "c0", files, self.INDEX)
        asked = self._hub(monkeypatch, [repo])

        loaded = _load_hf_hub("org/model")

        assert asked == [
            ("model.safetensors", None),
            (self.INDEX["name"], None),
            ("model-1.safetensors", "c0"),
            ("model-2.safetensors", "c0"),
        ]
        assert torch.equal(loaded["a"], torch.ones(2))
        assert torch.equal(loaded["b"], files["model-2.safetensors"]["b"])

    def test_a_hub_shard_comes_from_its_index_commit_while_main_moves(self, tmp_path, monkeypatch):
        from convert_checkpoint import _load_hf_hub

        old = {
            "model-1.safetensors": {"a": torch.ones(2)},
            "model-2.safetensors": {"b": torch.ones(2)},
        }
        new = {
            "model-1.safetensors": {"a": torch.zeros(2)},
            "model-2.safetensors": {"b": torch.zeros(2)},
        }
        snapshots = [
            self._repo(tmp_path / "old", old, self.INDEX),
            self._repo(tmp_path / "new", new, self.INDEX),
        ]
        asked = self._hub(monkeypatch, snapshots, moves_to="new")

        loaded = _load_hf_hub("org/model")

        assert torch.equal(loaded["a"], torch.ones(2)) and torch.equal(loaded["b"], torch.ones(2))
        assert asked[1:] == [
            (self.INDEX["name"], None),
            ("model-1.safetensors", "old"),
            ("model-2.safetensors", "old"),
        ]

    def test_a_single_file_is_read_before_an_index_beside_it(self, tmp_path, monkeypatch):
        """Transformers takes ``model.safetensors`` before its index, so a stale index is unused."""
        from convert_checkpoint import _load_hf_hub, _load_hf_local

        files = {
            "model.safetensors": {"a": torch.ones(2)},
            "model-1.safetensors": {"a": torch.zeros(2)},
        }
        index = {"name": "model.safetensors.index.json", "weight_map": {"a": "model-1.safetensors"}}
        repo = self._repo(tmp_path / "c0", files, index)
        self._hub(monkeypatch, [repo])

        assert torch.equal(_load_hf_hub("org/model")["a"], torch.ones(2))
        assert torch.equal(_load_hf_local(repo)["a"], torch.ones(2))

    def test_a_hub_shard_that_cannot_be_had_fails_the_load(self, tmp_path, monkeypatch):
        """A shard missing from the repository or from an offline cache is not left out."""
        from convert_checkpoint import _load_hf_hub
        from huggingface_hub.errors import EntryNotFoundError

        files = {"model-1.safetensors": {"a": torch.ones(2)}}
        repo = self._repo(tmp_path / "c0", files, self.INDEX)
        self._hub(monkeypatch, [repo])

        with pytest.raises(EntryNotFoundError, match="model-2.safetensors"):
            _load_hf_hub("org/model")

    def test_a_hub_repository_without_safetensors_gives_its_bin(self, tmp_path, monkeypatch):
        from convert_checkpoint import _load_hf_hub

        files = {
            "pytorch_model.bin": {"model.norm.weight": torch.ones(4)},
            "adapter_model.safetensors": {"model.norm.weight": torch.zeros(4)},
        }
        repo = self._repo(tmp_path / "c0", files)
        asked = self._hub(monkeypatch, [repo])

        loaded = _load_hf_hub("org/model")

        assert asked[-1] == ("pytorch_model.bin", None)
        assert torch.equal(loaded["model.norm.weight"], torch.ones(4))

    def test_a_hub_repository_without_weight_files_is_refused(self, tmp_path, monkeypatch):
        from convert_checkpoint import _load_hf_hub

        repo = self._repo(tmp_path / "c0", {"adapter_model.safetensors": {"x": torch.ones(1)}})
        self._hub(monkeypatch, [repo])

        with pytest.raises(FileNotFoundError, match="Found none of model.safetensors"):
            _load_hf_hub("org/model")

    def test_a_bin_index_gives_its_shards_locally_and_from_the_hub(self, tmp_path, monkeypatch):
        from convert_checkpoint import _load_hf_hub, _load_hf_local

        files = {
            "pytorch_model-1.bin": {"a": torch.ones(2)},
            "pytorch_model-2.bin": {"b": torch.full((2,), 2.0)},
            "pytorch_model-stray.bin": {"a": torch.zeros(2)},
        }
        repo = self._repo(tmp_path / "c0", files, self.BIN_INDEX)
        asked = self._hub(monkeypatch, [repo])

        for loaded in (_load_hf_local(repo), _load_hf_hub("org/model")):
            assert set(loaded) == {"a", "b"}
            assert torch.equal(loaded["a"], torch.ones(2))
            assert torch.equal(loaded["b"], files["pytorch_model-2.bin"]["b"])
        assert asked == [
            ("model.safetensors", None),
            (self.INDEX["name"], None),
            ("pytorch_model.bin", None),
            (self.BIN_INDEX["name"], None),
            ("pytorch_model-1.bin", "c0"),
            ("pytorch_model-2.bin", "c0"),
        ]

    def test_a_hub_repository_that_is_not_found_is_not_taken_for_missing_files(self, monkeypatch):
        import httpx
        import huggingface_hub
        from convert_checkpoint import _load_hf_hub
        from huggingface_hub.errors import RepositoryNotFoundError

        url = "https://huggingface.co/org/model/resolve/main/model.safetensors"
        response = httpx.Response(404, request=httpx.Request("HEAD", url))

        def hf_hub_download(repo_id, filename, **kwargs):
            raise RepositoryNotFoundError(f"Repository Not Found for url: {url}", response=response)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
        with pytest.raises(RepositoryNotFoundError, match="Repository Not Found"):
            _load_hf_hub("org/model")

    def test_a_lookup_that_cannot_reach_the_hub_is_passed_over(self, tmp_path, monkeypatch):
        """A name whose lookup fails, as offline or with the Hub down, is passed over like a
        missing one, and the other names are still looked up as before, so a cached index
        serves; one failed lookup does not turn the rest into cache reads."""
        from convert_checkpoint import _load_hf_hub

        files = {
            "model-1.safetensors": {"a": torch.ones(2)},
            "model-2.safetensors": {"b": torch.ones(2)},
        }
        repo = self._repo(tmp_path / "c0", files, self.INDEX)
        cached = {self.INDEX["name"], *files}
        asked = self._hub(monkeypatch, [repo], cached=cached)

        loaded = _load_hf_hub("org/model")

        assert set(loaded) == {"a", "b"}
        assert asked == [
            ("model.safetensors", None),
            (self.INDEX["name"], None),
            ("model-1.safetensors", "c0"),
            ("model-2.safetensors", "c0"),
        ]

    def test_a_failed_lookup_without_cached_files_is_named_in_the_refusal(
        self, tmp_path, monkeypatch
    ):
        """The refusal does not read as a repository without weight files: it names the first
        lookup that failed and chains its error."""
        from convert_checkpoint import _load_hf_hub
        from huggingface_hub.errors import LocalEntryNotFoundError

        repo = self._repo(tmp_path / "c0", {"model.safetensors": {"a": torch.ones(2)}})
        self._hub(monkeypatch, [repo], cached=set())

        refusal = "the lookup of model.safetensors failed: model.safetensors cannot be had"
        with pytest.raises(FileNotFoundError, match=refusal) as caught:
            _load_hf_hub("org/model")
        assert isinstance(caught.value.__cause__, LocalEntryNotFoundError)

    def test_a_local_directory_reads_its_bin_and_not_an_adapter(self, tmp_path):
        """Beside a ``pytorch_model.bin``, an adapter's safetensors file no longer replaces it."""
        from convert_checkpoint import _load_hf_local

        files = {
            "pytorch_model.bin": {"model.norm.weight": torch.ones(4)},
            "adapter_model.safetensors": {"model.norm.weight": torch.zeros(4)},
        }
        loaded = _load_hf_local(self._repo(tmp_path / "local", files))
        assert torch.equal(loaded["model.norm.weight"], torch.ones(4))

    def test_a_local_index_gives_its_shards_and_no_other_file(self, tmp_path):
        from convert_checkpoint import _load_hf_local

        files = {
            "model-1.safetensors": {"a": torch.ones(2)},
            "model-2.safetensors": {"b": torch.ones(2)},
            "stray.safetensors": {"a": torch.zeros(2)},
        }
        loaded = _load_hf_local(self._repo(tmp_path / "local", files, self.INDEX))
        assert torch.equal(loaded["a"], torch.ones(2)) and set(loaded) == {"a", "b"}

    def test_a_local_directory_without_standard_names_reads_every_safetensors(self, tmp_path):
        from convert_checkpoint import _load_hf_local

        files = {
            "part-a.safetensors": {"a": torch.ones(2)},
            "part-b.safetensors": {"b": torch.ones(2)},
        }
        loaded = _load_hf_local(self._repo(tmp_path / "local", files))
        assert set(loaded) == {"a", "b"}

    def test_a_bin_file_holding_other_objects_is_refused(self, tmp_path):
        """``.bin`` files load with ``weights_only=True``: tensors and plain data only."""
        import pickle

        from convert_checkpoint import _load_hf_local

        local = self._repo(tmp_path / "local", {"pytorch_model.bin": {"x": _Opaque()}})
        with pytest.raises(pickle.UnpicklingError):
            _load_hf_local(local)

    @pytest.mark.parametrize("tied", [False, True])
    def test_a_checkpoint_without_lm_head_gives_the_head_the_embedding(
        self, tmp_path, monkeypatch, tied
    ):
        """A checkpoint with tied embeddings may store no lm_head.weight; the head then takes
        the embedding, whether the model ties them or not."""
        from convert_checkpoint import hf_to_dcp

        config = ModelConfig(
            dim=16, n_layers=1, n_heads=2, vocab_size=32, max_seq_len=16, tie_embeddings=tied
        )
        torch.manual_seed(0)
        source = Transformer(config).state_dict()
        weights = {
            _kf_to_hf_key(key): value.clone()
            for key, value in source.items()
            if key != "output_head.proj.weight"
        }
        assert "lm_head.weight" not in weights
        repo = self._repo(tmp_path / "c0", {"model.safetensors": weights})
        self._hub(monkeypatch, [repo])

        hf_to_dcp("org/model", str(tmp_path / "dcp"), config)

        torch.manual_seed(1)
        state = {"model": Transformer(config).state_dict()}
        dcp.load(state, checkpoint_id=str(tmp_path / "dcp"))
        embedding = source["token_embedding.embedding.weight"]
        assert torch.equal(state["model"]["output_head.proj.weight"], embedding)
        assert torch.equal(state["model"]["token_embedding.embedding.weight"], embedding)

    def test_hf_to_dcp_imports_the_weights_of_a_hub_model(self, tmp_path, monkeypatch):
        from convert_checkpoint import hf_to_dcp

        config = ModelConfig(dim=16, n_layers=1, n_heads=2, vocab_size=32, max_seq_len=16)
        torch.manual_seed(0)
        source = Transformer(config).state_dict()
        weights = {_kf_to_hf_key(key): value.clone() for key, value in source.items()}
        repo = self._repo(tmp_path / "c0", {"model.safetensors": weights})
        self._hub(monkeypatch, [repo])

        hf_to_dcp("org/model", str(tmp_path / "dcp"), config)

        torch.manual_seed(1)
        state = {"model": Transformer(config).state_dict()}
        dcp.load(state, checkpoint_id=str(tmp_path / "dcp"))
        for key, value in source.items():
            assert torch.equal(state["model"][key], value), key
        assert not (repo / "ran.txt").exists(), "the repository's module was imported"


class TestBuildHFConfig:
    def test_config_fields(self):
        mc = ModelConfig(
            dim=4096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=8,
            vocab_size=32000,
            max_seq_len=4096,
        )
        hf_cfg = _build_hf_config(mc)

        assert hf_cfg["model_type"] == "llama"
        assert hf_cfg["architectures"] == ["LlamaForCausalLM"]
        assert hf_cfg["hidden_size"] == 4096
        assert hf_cfg["num_hidden_layers"] == 32
        assert hf_cfg["num_attention_heads"] == 32
        assert hf_cfg["num_key_value_heads"] == 8
        assert hf_cfg["vocab_size"] == 32000
        assert hf_cfg["max_position_embeddings"] == 4096
        assert hf_cfg["torch_dtype"] == "bfloat16"

    def test_tie_embeddings_propagated(self):
        mc = ModelConfig(dim=64, n_layers=4, n_heads=4, vocab_size=256, tie_embeddings=True)
        hf_cfg = _build_hf_config(mc)
        assert hf_cfg["tie_word_embeddings"] is True

        mc2 = ModelConfig(dim=64, n_layers=4, n_heads=4, vocab_size=256, tie_embeddings=False)
        hf_cfg2 = _build_hf_config(mc2)
        assert hf_cfg2["tie_word_embeddings"] is False

    def test_moe_config(self):
        mc = ModelConfig(
            dim=512,
            n_layers=8,
            n_heads=8,
            vocab_size=32000,
            moe=MoEConfig(num_experts=8, top_k=2, aux_loss_weight=0.01),
        )
        hf_cfg = _build_hf_config(mc)

        assert hf_cfg["model_type"] == "mixtral"
        assert hf_cfg["architectures"] == ["MixtralForCausalLM"]
        assert hf_cfg["num_local_experts"] == 8
        assert hf_cfg["num_experts_per_tok"] == 2
        assert hf_cfg["router_aux_loss_coef"] == 0.01

    def test_moe_intermediate_size_is_the_expert_width(self):
        """Mixtral reads intermediate_size as each expert's width; a dense model keeps the
        dense width."""
        mc = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=2,
            vocab_size=256,
            moe=MoEConfig(num_experts=4, expert_ffn_multiplier=0.5),
        )
        assert mc.computed_expert_ffn_hidden_dim != mc.computed_ffn_hidden_dim
        assert _build_hf_config(mc)["intermediate_size"] == mc.computed_expert_ffn_hidden_dim
        dense = replace(mc, moe=replace(mc.moe, num_experts=0))
        assert _build_hf_config(dense)["intermediate_size"] == mc.computed_ffn_hidden_dim

    def test_head_dim_is_exported(self):
        """A decoupled width is not recoverable from dim // n_heads, so the
        export must carry it explicitly."""
        coupled = ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256)
        assert _build_hf_config(coupled)["head_dim"] == 16

        decoupled = ModelConfig(
            dim=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim_override=32, vocab_size=256
        )
        hf_cfg = _build_hf_config(decoupled)
        assert hf_cfg["head_dim"] == 32 != decoupled.dim // decoupled.n_heads

    def test_moe_head_dim_is_exported(self):
        mc = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim_override=32,
            vocab_size=256,
            moe=MoEConfig(num_experts=4, top_k=2),
        )
        assert _build_hf_config(mc)["head_dim"] == 32

    def test_dim_indivisible_by_n_heads_is_rejected(self):
        """``head_dim_override`` lifts that requirement for training, but the
        target architectures reject it even with an explicit head_dim."""
        mc = ModelConfig(
            dim=100, n_layers=2, n_heads=8, n_kv_heads=8, head_dim_override=16, vocab_size=256
        )
        with pytest.raises(ValueError, match="not divisible by n_heads"):
            _build_hf_config(mc)

    @pytest.mark.parametrize("override", [0, 32])
    def test_exported_config_rebuilds_the_attention_shapes(self, override):
        """The end the export exists for: a model built from config.json must
        take the checkpoint's attention weights."""
        import torch

        transformers = pytest.importorskip("transformers")

        from kempnerforge.model.transformer import Transformer

        mc = ModelConfig(
            dim=64,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            head_dim_override=override,
            vocab_size=256,
            max_seq_len=64,
        )
        hf_cfg = _build_hf_config(mc)
        cfg = transformers.LlamaConfig(
            hidden_size=hf_cfg["hidden_size"],
            num_attention_heads=hf_cfg["num_attention_heads"],
            num_key_value_heads=hf_cfg["num_key_value_heads"],
            head_dim=hf_cfg["head_dim"],
            intermediate_size=hf_cfg["intermediate_size"],
            num_hidden_layers=hf_cfg["num_hidden_layers"],
            vocab_size=hf_cfg["vocab_size"],
            max_position_embeddings=hf_cfg["max_position_embeddings"],
        )
        with torch.device("meta"):
            kf = Transformer(mc).state_dict()
            hf = transformers.LlamaForCausalLM(cfg).state_dict()
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert (
                hf[f"model.layers.0.self_attn.{proj}.weight"].shape
                == kf[f"layers.0.attention.{proj}.weight"].shape
            ), proj

    def test_dense_has_no_moe_fields(self):
        mc = ModelConfig(dim=64, n_layers=4, n_heads=4, vocab_size=256)
        hf_cfg = _build_hf_config(mc)
        assert "num_local_experts" not in hf_cfg
        assert hf_cfg["model_type"] == "llama"


def _tiny_dcp(path: Path, model_config: ModelConfig) -> None:
    """Save a freshly initialized model as a single-process DCP checkpoint."""
    dcp.save({"model": Transformer(model_config).state_dict()}, checkpoint_id=str(path))


def _written(hf_dir: Path) -> tuple[set[torch.dtype], str]:
    """The dtypes of an export's tensors and the ``torch_dtype`` its config.json names."""
    weights = load_file(hf_dir / "model.safetensors")
    hf_cfg = json.loads((hf_dir / "config.json").read_text())
    return {t.dtype for t in weights.values()}, hf_cfg["torch_dtype"]


class TestExportDtypeMetadata:
    @pytest.mark.parametrize(
        ("dtype", "name"),
        [(torch.float32, "float32"), (torch.bfloat16, "bfloat16"), (torch.float16, "float16")],
    )
    def test_config_json_names_the_written_dtype(self, tmp_path, tiny_model_config, dtype, name):
        """torch_dtype names the dtype the tensors were written in, not a fixed bfloat16."""
        _tiny_dcp(tmp_path / "dcp", tiny_model_config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), tiny_model_config, dtype=dtype)
        assert _written(tmp_path / "hf") == ({dtype}, name)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_transformers_loads_the_written_dtype(self, tmp_path, tiny_model_config, dtype):
        """``from_pretrained(dtype="auto")`` follows torch_dtype, so a fixed
        bfloat16 there would load these weights as bf16."""
        transformers = pytest.importorskip("transformers")
        _tiny_dcp(tmp_path / "dcp", tiny_model_config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), tiny_model_config, dtype=dtype)
        model = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "hf", dtype="auto")
        assert {p.dtype for p in model.parameters()} == {dtype}


_TINY_TOML = """\
[model]
dim = 64
n_layers = 2
n_heads = 2
n_kv_heads = 2
vocab_size = 256
max_seq_len = 64
"""


def _run_dcp_to_hf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, export_dtype: str | None, flag: str | None
) -> tuple[set[torch.dtype], str]:
    """Export a tiny checkpoint through the CLI and return what it wrote.

    ``export_dtype`` goes in the TOML's ``[checkpoint]`` table and ``flag`` is
    passed as ``--dtype``; ``None`` leaves either out.
    """
    toml = tmp_path / "job.toml"
    table = "" if export_dtype is None else f'[checkpoint]\nexport_dtype = "{export_dtype}"\n'
    toml.write_text(_TINY_TOML + table)
    _tiny_dcp(tmp_path / "dcp", load_config(toml, cli_args=[]).model)
    argv = ["convert_checkpoint.py", "dcp-to-hf", "--config", str(toml)]
    argv += ["--dcp-dir", str(tmp_path / "dcp"), "--hf-dir", str(tmp_path / "hf")]
    if flag is not None:
        argv += ["--dtype", flag]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    return _written(tmp_path / "hf")


class TestExportDtypePrecedence:
    """dcp-to-hf takes ``--dtype``, then ``checkpoint.export_dtype``, then bfloat16."""

    def test_flag_alone_sets_the_dtype(self, tmp_path, monkeypatch):
        written = _run_dcp_to_hf(tmp_path, monkeypatch, None, "float16")
        assert written == ({torch.float16}, "float16")

    def test_config_alone_sets_the_dtype(self, tmp_path, monkeypatch):
        written = _run_dcp_to_hf(tmp_path, monkeypatch, "float32", None)
        assert written == ({torch.float32}, "float32")

    @pytest.mark.parametrize(
        ("flag", "dtype"), [("bfloat16", torch.bfloat16), ("float16", torch.float16)]
    )
    def test_flag_overrides_the_config(self, tmp_path, monkeypatch, flag, dtype):
        """Even a flag that names the default wins over the TOML."""
        written = _run_dcp_to_hf(tmp_path, monkeypatch, "float32", flag)
        assert written == ({dtype}, flag)

    def test_bfloat16_without_flag_or_config(self, tmp_path, monkeypatch):
        written = _run_dcp_to_hf(tmp_path, monkeypatch, None, None)
        assert written == ({torch.bfloat16}, "bfloat16")

    @pytest.mark.parametrize(
        ("export_dtype", "flag", "source"),
        [(None, "float32", "--dtype"), ("float32", None, "checkpoint.export_dtype")],
    )
    def test_log_names_where_the_dtype_came_from(
        self, tmp_path, monkeypatch, caplog, export_dtype, flag, source
    ):
        """The log line says whether the flag or the config chose the export dtype."""
        with caplog.at_level(logging.INFO, logger="convert_checkpoint"):
            _run_dcp_to_hf(tmp_path, monkeypatch, export_dtype, flag)
        assert f"Export dtype: float32 (from {source})" in caplog.text


def _random_dcp(path: Path, model_config: ModelConfig, std: float = 1.0) -> Transformer:
    """Save a model whose every weight, norms included, is drawn at random; return it.

    Buffers derived from the weights, such as the sigmoid router's FP32 masters, are
    derived again from the drawn ones, as a trained model keeps them.
    """
    model = Transformer(model_config)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=std, generator=generator)
    derive_buffers(model, derived_buffer_owners(model))
    dcp.save({"model": model.state_dict()}, checkpoint_id=str(path))
    return model


class TestTiedExport:
    """A model with tied embeddings exports at every dtype, float32 included."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_head_is_written_as_a_copy_of_the_embedding(self, tmp_path, tiny_model_config, dtype):
        """At float32 the cast leaves the tied head on the embedding's storage, which
        safetensors refuses, so the export writes the head as its own copy."""
        config = replace(tiny_model_config, tie_embeddings=True)
        source = _random_dcp(tmp_path / "dcp", config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=dtype)
        weights = load_file(tmp_path / "hf" / "model.safetensors")
        embedding = source.state_dict()["token_embedding.embedding.weight"].to(dtype)
        assert torch.equal(weights["model.embed_tokens.weight"], embedding)
        assert torch.equal(weights["lm_head.weight"], embedding)
        assert json.loads((tmp_path / "hf" / "config.json").read_text())["tie_word_embeddings"]

    def test_transformers_loads_a_float32_export_tied(self, tmp_path, tiny_model_config):
        """transformers ties the copied head back to the embedding, at float32."""
        transformers = pytest.importorskip("transformers")
        config = replace(tiny_model_config, tie_embeddings=True)
        source = _random_dcp(tmp_path / "dcp", config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=torch.float32)
        model = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "hf", dtype="auto")
        head, embedding = model.get_output_embeddings().weight, model.get_input_embeddings().weight
        assert head is embedding
        assert embedding.dtype == torch.float32
        assert torch.equal(embedding, source.state_dict()["token_embedding.embedding.weight"])


def _llama_weights(model: Transformer) -> dict[str, torch.Tensor]:
    """A dense model's weights under the names ``LlamaForCausalLM`` loads them by."""
    assert model.token_embedding is not None and model.output_head is not None
    weights = {
        "model.embed_tokens.weight": model.token_embedding.embedding.weight,
        "model.norm.weight": model.norm.weight,
        "lm_head.weight": model.output_head.proj.weight,
    }
    for i, block in model.layers.items():
        prefix = f"model.layers.{i}"
        weights[f"{prefix}.input_layernorm.weight"] = block.get_parameter("attention_norm.weight")
        weights[f"{prefix}.post_attention_layernorm.weight"] = block.get_parameter(
            "mlp_norm.weight"
        )
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{prefix}.self_attn.{proj}.weight"] = getattr(block.attention, proj).weight
        for proj in ("gate_proj", "up_proj", "down_proj"):
            weights[f"{prefix}.mlp.{proj}.weight"] = getattr(block.mlp, proj).weight
    return weights


class TestExportValues:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_exported_tensors_are_the_source_weights(self, tmp_path, tiny_model_config, dtype):
        """Each exported tensor is the source weight its name stands for, cast to the
        export dtype, so a key mapping that swaps or drops weights fails here even
        though every dtype comes out right."""
        source = _random_dcp(tmp_path / "dcp", tiny_model_config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), tiny_model_config, dtype=dtype)
        weights = load_file(tmp_path / "hf" / "model.safetensors")
        expected = _llama_weights(source)
        assert weights.keys() == expected.keys()
        for name, tensor in expected.items():
            assert torch.equal(weights[name], tensor.detach().to(dtype)), name


def _moe_config(moe: dict[str, Any] | None = None, **overrides: Any) -> ModelConfig:
    """A small MoE model that differs from Mixtral's defaults where an export could slip:
    grouped-query attention, an expert width other than the dense width, and rope_theta.
    ``moe`` sets ``MoEConfig`` fields and ``overrides`` the other ``ModelConfig`` fields."""
    fields = {
        "dim": 64,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab_size": 256,
        "max_seq_len": 64,
        "rope_theta": 10000.0,
    }
    fields.update(overrides)
    experts = {"num_experts": 4, "top_k": 2, "expert_ffn_multiplier": 1.5, **(moe or {})}
    return ModelConfig(**fields, moe=MoEConfig(**experts))


def _as_unpacked(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``state`` under the names an unpacked model gives its experts, each one's slice of a
    packed weight transposed to the (out, in) layout of a linear layer."""
    unpacked = {}
    for name, tensor in state.items():
        packed = re.fullmatch(r"(layers\.\d+\.mlp\.)(gate|up|down)_w", name)
        if packed is None:
            unpacked[name] = tensor
            continue
        for j, expert in enumerate(tensor.unbind(0)):
            unpacked[f"{packed[1]}experts.{j}.{packed[2]}_proj.weight"] = expert.t()
    return unpacked


def _read_back(hf_dir: Path, dcp_dir: Path, config: ModelConfig) -> dict[str, torch.Tensor]:
    """Import an export with ``hf_to_dcp`` and return the model state it saved."""
    hf_to_dcp(str(hf_dir), str(dcp_dir), config)
    state = {"model": Transformer(config).state_dict()}
    dcp.load(state, checkpoint_id=str(dcp_dir))
    return state["model"]


class TestMixtralExport:
    """An MoE model exports as a Mixtral checkpoint, which transformers loads as trained."""

    @pytest.mark.parametrize("packed", [False, True])
    def test_transformers_loads_every_weight_and_matches_the_logits(self, tmp_path, packed):
        transformers = pytest.importorskip("transformers")
        config = _moe_config(moe={"packed_experts": packed})
        source = _random_dcp(tmp_path / "dcp", config, std=0.05).eval()
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=torch.float32)
        model, info = transformers.AutoModelForCausalLM.from_pretrained(
            tmp_path / "hf", dtype=torch.float32, output_loading_info=True
        )
        assert type(model).__name__ == "MixtralForCausalLM"
        assert not info["missing_keys"]
        assert not info["unexpected_keys"]
        assert not info["mismatched_keys"]
        tokens = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            torch.testing.assert_close(model.eval()(tokens).logits, source(tokens))

    def test_a_sliding_window_reaches_transformers_and_matches_the_logits(self, tmp_path):
        """Mixtral masks the keys outside its window as the model does, so the export
        attends as trained; at 16 tokens a window of 5 changes the logits."""
        transformers = pytest.importorskip("transformers")
        config = _moe_config(sliding_window=5)
        source = _random_dcp(tmp_path / "dcp", config, std=0.05).eval()
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=torch.float32)
        written = json.loads((tmp_path / "hf" / "config.json").read_text())
        assert written["sliding_window"] == 5
        model = transformers.AutoModelForCausalLM.from_pretrained(
            tmp_path / "hf", dtype=torch.float32
        ).eval()
        windowless = Transformer(replace(config, sliding_window=None)).eval()
        windowless.load_state_dict(source.state_dict())
        tokens = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            expected = source(tokens)
            torch.testing.assert_close(model(tokens).logits, expected)
            assert not torch.allclose(windowless(tokens), expected)

    def test_a_model_without_a_window_writes_no_sliding_window(self):
        assert "sliding_window" not in _build_hf_config(_moe_config())

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_packed_experts_are_written_one_tensor_per_expert(self, tmp_path, dtype):
        """A packed model writes the names an unpacked one does, each expert's slice of the
        packed weight transposed to the (out, in) layout of a linear layer."""
        config = _moe_config(moe={"packed_experts": True})
        source = _random_dcp(tmp_path / "dcp", config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=dtype)
        weights = load_file(tmp_path / "hf" / "model.safetensors")
        unpacked = Transformer(
            replace(config, moe=replace(config.moe, packed_experts=False))
        ).state_dict()
        assert weights.keys() == {_kf_to_hf_key(name) for name in unpacked}
        for i, block in source.layers.items():
            for proj, mixtral in (("gate", "w1"), ("down", "w2"), ("up", "w3")):
                packed = block.mlp.get_parameter(f"{proj}_w")
                for j in range(config.moe.num_experts):
                    name = f"model.layers.{i}.block_sparse_moe.experts.{j}.{mixtral}.weight"
                    assert torch.equal(weights[name], packed[j].t().to(dtype)), name

    @pytest.mark.parametrize("packed", [False, True])
    def test_hf_to_dcp_reads_an_export_back(self, tmp_path, packed):
        config = _moe_config(moe={"packed_experts": packed})
        source = _random_dcp(tmp_path / "dcp", config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=torch.float32)
        back = _read_back(tmp_path / "hf", tmp_path / "back", config)
        for name, tensor in source.state_dict().items():
            assert torch.equal(back[name], tensor), name

    @pytest.mark.parametrize("packed", [False, True], ids=["to_packed", "to_unpacked"])
    def test_an_export_imports_into_the_other_expert_layout(self, tmp_path, packed):
        """The route a refused load of the other ``moe.packed_experts`` names: export under the
        layout that saved the checkpoint, import under the other, and every weight carries."""
        config = _moe_config(moe={"packed_experts": packed})
        source = _random_dcp(tmp_path / "dcp", config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=torch.float32)
        other = replace(config, moe=replace(config.moe, packed_experts=not packed))
        back = _read_back(tmp_path / "hf", tmp_path / "back", other)
        unpacked = _as_unpacked(dict(source.state_dict()))
        assert _as_unpacked(back).keys() == unpacked.keys()
        for name, tensor in _as_unpacked(back).items():
            assert torch.equal(tensor, unpacked[name]), name

    def test_hf_to_dcp_reads_the_expert_names_written_before(self, tmp_path):
        """An export written with mlp.gate and mlp.experts.{j}.*_proj still imports."""
        config = _moe_config()
        source = _random_dcp(tmp_path / "dcp", config)

        def written_before(name: str) -> str:
            if ".mlp.experts." in name:
                return "model." + name
            return _kf_to_hf_key(name).replace(".block_sparse_moe.gate.", ".mlp.gate.")

        (tmp_path / "hf").mkdir()
        old = {written_before(name): tensor for name, tensor in source.state_dict().items()}
        assert any(".mlp.experts.0.gate_proj." in name for name in old)
        save_file(old, tmp_path / "hf" / "model.safetensors")
        back = _read_back(tmp_path / "hf", tmp_path / "back", config)
        for name, tensor in source.state_dict().items():
            assert torch.equal(back[name], tensor), name

    @pytest.mark.parametrize(
        "overrides,named",
        [
            ({"moe": {"shared_experts": 1}}, "moe.shared_experts=1: Mixtral has none"),
            ({"moe": {"frequency": 2}}, "moe.frequency=2: every Mixtral layer is an MoE layer"),
            (
                {"moe": {"router": "sigmoid_topk"}},
                "moe.router='sigmoid_topk': Mixtral routes with softmax top-k",
            ),
            (
                {"moe": {"type": "scaled_moe"}},
                "moe.type='scaled_moe': Mixtral's experts are the standard MoE layer",
            ),
            ({"activation": "gelu"}, "activation='gelu': Mixtral experts are SwiGLU"),
            ({"norm_type": "layernorm"}, "norm_type='layernorm': Mixtral norms are RMSNorm"),
            ({"qk_norm": True}, "qk_norm=True: Mixtral has no query or key norm"),
        ],
    )
    def test_refuses_what_mixtral_cannot_hold_before_reading(self, tmp_path, overrides, named):
        """The refusal names the setting before the checkpoint is read, here one that does
        not exist, or anything is written."""
        config = _moe_config(**overrides)
        with pytest.raises(ValueError, match=re.escape(named)):
            dcp_to_hf(str(tmp_path / "missing"), str(tmp_path / "hf"), config)
        assert not (tmp_path / "hf").exists()

    def test_hf_to_dcp_splits_experts_a_mixtral_checkpoint_holds_packed(self, tmp_path):
        """transformers 5 packs each layer's experts, and saves them so with
        ``save_original_format=False``; the import splits them back into every expert's
        weights."""
        transformers = pytest.importorskip("transformers")
        from safetensors.torch import load_file

        config = _moe_config()
        source = _random_dcp(tmp_path / "dcp", config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=torch.float32)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            tmp_path / "hf", dtype=torch.float32
        )
        model.save_pretrained(tmp_path / "packed", save_original_format=False)
        saved = load_file(tmp_path / "packed" / "model.safetensors")
        assert "model.layers.0.mlp.experts.gate_up_proj" in saved
        back = _read_back(tmp_path / "packed", tmp_path / "back", config)
        for name, tensor in source.state_dict().items():
            assert torch.equal(back[name], tensor), name

    def test_capacity_warns_that_transformers_drops_no_tokens(self, tmp_path, caplog):
        config = _moe_config(moe={"capacity_factor": 1.25})
        _random_dcp(tmp_path / "dcp", config)
        with caplog.at_level(logging.WARNING, logger="convert_checkpoint"):
            dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=torch.float32)
        assert "moe.capacity_factor=1.25: transformers has no expert capacity" in caplog.text
        assert (tmp_path / "hf" / "model.safetensors").exists()

    def test_every_refused_setting_is_named(self):
        config = _moe_config(moe={"shared_experts": 2, "router": "sigmoid_topk"})
        with pytest.raises(
            ValueError, match=r"moe\.shared_experts=2.*; moe\.router='sigmoid_topk'"
        ):
            _build_hf_config(config)

    def test_without_the_check_a_model_exports_for_hf_to_dcp(self, tmp_path, caplog):
        """A DeepSeek-style model exports with a warning that names what Mixtral lacks, and
        hf-to-dcp reads every weight back, as the resharding round trip needs."""
        config = _moe_config(moe={"router": "sigmoid_topk", "shared_experts": 1, "frequency": 2})
        source = _random_dcp(tmp_path / "dcp", config)
        with caplog.at_level(logging.WARNING, logger="convert_checkpoint"):
            dcp_to_hf(
                str(tmp_path / "dcp"),
                str(tmp_path / "hf"),
                config,
                dtype=torch.float32,
                check_architecture=False,
            )
        assert "moe.shared_experts=1: Mixtral has none" in caplog.text
        assert "read it only with hf-to-dcp" in caplog.text
        back = _read_back(tmp_path / "hf", tmp_path / "back", config)
        for name, tensor in source.state_dict().items():
            assert torch.equal(back[name], tensor), name

    def test_the_cli_flag_turns_the_check_off(self, tmp_path, monkeypatch):
        toml = tmp_path / "job.toml"
        toml.write_text(_TINY_TOML + "\n[model.moe]\nnum_experts = 2\nshared_experts = 1\n")
        _tiny_dcp(tmp_path / "dcp", load_config(toml, cli_args=[]).model)
        argv = ["convert_checkpoint.py", "dcp-to-hf", "--config", str(toml)]
        argv += ["--dcp-dir", str(tmp_path / "dcp"), "--hf-dir", str(tmp_path / "hf")]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(ValueError, match="pass --no-architecture-check"):
            main()
        monkeypatch.setattr(sys, "argv", [*argv, "--no-architecture-check"])
        main()
        assert (tmp_path / "hf" / "model.safetensors").exists()


class TestLlamaExport:
    """A dense model exports as Llama, and one that Llama cannot hold is refused."""

    @pytest.mark.parametrize(
        "overrides,named",
        [
            ({"qk_norm": True}, "qk_norm=True: Llama has no query or key norm"),
            ({"norm_type": "layernorm"}, "norm_type='layernorm': Llama norms are RMSNorm"),
            ({"activation": "gelu"}, "activation='gelu': Llama MLPs are SwiGLU"),
            ({"activation": "relu"}, "activation='relu': Llama MLPs are SwiGLU"),
            (
                {"sliding_window": 8},
                "sliding_window=8: Llama attends to every earlier position",
            ),
        ],
    )
    def test_refuses_what_llama_cannot_hold_before_reading(
        self, tmp_path, tiny_model_config, overrides, named
    ):
        """The refusal names the setting before the checkpoint is read, here one that does
        not exist, or anything is written."""
        config = replace(tiny_model_config, **overrides)
        with pytest.raises(
            ValueError, match="Cannot export this model as Llama: " + re.escape(named)
        ):
            dcp_to_hf(str(tmp_path / "missing"), str(tmp_path / "hf"), config)
        assert not (tmp_path / "hf").exists()

    def test_without_the_check_a_dense_model_exports_for_hf_to_dcp(
        self, tmp_path, tiny_model_config, caplog
    ):
        """A model with a query and key norm and LayerNorm exports with a warning, and
        hf-to-dcp reads every weight back."""
        config = replace(tiny_model_config, qk_norm=True, norm_type="layernorm")
        source = _random_dcp(tmp_path / "dcp", config)
        with caplog.at_level(logging.WARNING, logger="convert_checkpoint"):
            dcp_to_hf(
                str(tmp_path / "dcp"),
                str(tmp_path / "hf"),
                config,
                dtype=torch.float32,
                check_architecture=False,
            )
        assert "Exporting a model that Llama cannot hold" in caplog.text
        assert "qk_norm=True: Llama has no query or key norm" in caplog.text
        back = _read_back(tmp_path / "hf", tmp_path / "back", config)
        for name, tensor in source.state_dict().items():
            assert torch.equal(back[name], tensor), name


class ScaledModel(Transformer):
    """A registered model: the built-in Transformer plus a learned scale on its logits."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.logit_scale = torch.nn.Parameter(torch.full((config.vocab_size,), 2.0))


_REGISTERED_REFUSAL = (
    "Cannot export this model as Llama: model_type='scaled_model': the export reads the "
    "checkpoint into the built-in Transformer, so weights only the model registered under "
    "that name has are not exported, and hf-to-dcp reads the export back with "
    "model_type = 'transformer'."
)


class TestRegisteredModelExport:
    """The export reads the checkpoint into the built-in Transformer, so a model_type that
    names another registered model is refused unless the architecture check is off."""

    def test_refused_from_its_config_before_anything_is_written(
        self, tmp_path, monkeypatch, isolated_registry
    ):
        isolated_registry.register("model", "scaled_model", ScaledModel)
        toml = tmp_path / "job.toml"
        toml.write_text(_TINY_TOML + 'model_type = "scaled_model"\n')
        config = load_config(toml, cli_args=[]).model
        dcp.save({"model": ScaledModel(config).state_dict()}, checkpoint_id=str(tmp_path / "dcp"))
        argv = ["convert_checkpoint.py", "dcp-to-hf", "--config", str(toml)]
        argv += ["--dcp-dir", str(tmp_path / "dcp"), "--hf-dir", str(tmp_path / "hf")]
        monkeypatch.setattr(sys, "argv", argv)

        with pytest.raises(ValueError, match=re.escape(_REGISTERED_REFUSAL)):
            main()
        assert not (tmp_path / "hf").exists()

    def test_without_the_check_it_exports_the_transformer_weights_with_a_warning(
        self, tmp_path, tiny_model_config, caplog
    ):
        config = replace(tiny_model_config, model_type="scaled_model")
        source = ScaledModel(config)
        dcp.save({"model": source.state_dict()}, checkpoint_id=str(tmp_path / "dcp"))

        with caplog.at_level(logging.WARNING, logger="convert_checkpoint"):
            dcp_to_hf(
                str(tmp_path / "dcp"),
                str(tmp_path / "hf"),
                config,
                dtype=torch.float32,
                check_architecture=False,
            )

        assert "model_type='scaled_model': the export reads the checkpoint" in caplog.text
        assert "hf-to-dcp reads the export back with model_type = 'transformer'" in caplog.text
        exported = load_file(tmp_path / "hf" / "model.safetensors")
        assert len(exported) == len(Transformer(tiny_model_config).state_dict())
        assert not any("logit_scale" in name for name in exported)

    def test_hf_to_dcp_refuses_it_before_anything_is_read(self, tmp_path, tiny_model_config):
        """The import writes the built-in Transformer's tensors; the HF directory here holds
        no weights at all, so a read would fail with another error."""
        (tmp_path / "hf").mkdir()
        config = replace(tiny_model_config, model_type="scaled_model")

        with pytest.raises(ValueError) as excinfo:
            hf_to_dcp(str(tmp_path / "hf"), str(tmp_path / "dcp"), config)

        assert str(excinfo.value) == (
            "model_type='scaled_model': hf-to-dcp writes the built-in Transformer's tensors, "
            "so a checkpoint for the model registered under that name would miss the tensors "
            "only it has. Convert with model_type = 'transformer' when that model holds "
            "exactly the built-in Transformer's tensors."
        )
        assert not (tmp_path / "dcp").exists()


class ScaledMoE(MoEMLP):
    """A registered MoE layer: the standard layer plus a weight of its own."""

    def __init__(self, router: torch.nn.Module, experts: torch.nn.ModuleList, dim: int) -> None:
        super().__init__(router, experts)
        self.input_scale = torch.nn.Parameter(torch.full((dim,), 2.0))


def _scaled_moe(config: ModelConfig) -> ScaledMoE:
    """A ``moe`` builder of ``ScaledMoE``, with the router ``build_router`` builds."""
    moe = config.moe
    router = build_router(config.dim, moe.num_experts, moe.top_k, router_type=moe.router)
    experts = torch.nn.ModuleList(
        build_mlp(config.dim, config.computed_expert_ffn_hidden_dim, config.activation)
        for _ in range(moe.num_experts)
    )
    return ScaledMoE(router, experts, config.dim)


_REGISTERED_MOE_REFUSAL = (
    "Cannot export this model as Mixtral: moe.type='scaled_moe': Mixtral's experts are the "
    "standard MoE layer, so the export reads the experts into the standard layer, without the "
    "weights only the MoE layer registered under that name has, and hf-to-dcp reads the "
    "export back with moe.type = 'standard'."
)


class TestRegisteredMoEExport:
    """The export reads an MoE model's experts into the standard MoE layer, as Mixtral's
    experts are, so a moe.type that names another registered MoE layer is refused unless the
    architecture check is off, and the import refuses it; a dense model's moe.type is not
    looked at."""

    def test_refused_from_its_config_before_anything_is_written(
        self, tmp_path, monkeypatch, isolated_registry
    ):
        isolated_registry.register("moe", "scaled_moe", _scaled_moe)
        toml = tmp_path / "job.toml"
        toml.write_text(_TINY_TOML + '\n[model.moe]\nnum_experts = 2\ntype = "scaled_moe"\n')
        _tiny_dcp(tmp_path / "dcp", load_config(toml, cli_args=[]).model)
        argv = ["convert_checkpoint.py", "dcp-to-hf", "--config", str(toml)]
        argv += ["--dcp-dir", str(tmp_path / "dcp"), "--hf-dir", str(tmp_path / "hf")]
        monkeypatch.setattr(sys, "argv", argv)

        with pytest.raises(ValueError, match=re.escape(_REGISTERED_MOE_REFUSAL)):
            main()
        assert not (tmp_path / "hf").exists()

    def test_without_the_check_it_exports_the_standard_layers_weights_with_a_warning(
        self, tmp_path, isolated_registry, caplog
    ):
        """The export holds the standard layer's tensors from the checkpoint, which
        hf-to-dcp reads back with moe.type = "standard"."""
        isolated_registry.register("moe", "scaled_moe", _scaled_moe)
        config = _moe_config(moe={"type": "scaled_moe"})
        source = _random_dcp(tmp_path / "dcp", config)

        with caplog.at_level(logging.WARNING, logger="convert_checkpoint"):
            dcp_to_hf(
                str(tmp_path / "dcp"),
                str(tmp_path / "hf"),
                config,
                dtype=torch.float32,
                check_architecture=False,
            )

        assert "Exporting a model that Mixtral cannot hold" in caplog.text
        assert "hf-to-dcp reads the export back with moe.type = 'standard'" in caplog.text
        exported = load_file(tmp_path / "hf" / "model.safetensors")
        assert not any("input_scale" in name for name in exported)
        back = _read_back(tmp_path / "hf", tmp_path / "back", _moe_config())
        saved = source.state_dict()
        for name, tensor in back.items():
            assert torch.equal(tensor, saved[name]), name

    def test_hf_to_dcp_refuses_it_before_anything_is_read(self, tmp_path):
        """The import reads Mixtral's experts into the standard MoE layer; the HF directory
        here holds no weights at all, so a read would fail with another error."""
        (tmp_path / "hf").mkdir()
        config = _moe_config(moe={"type": "scaled_moe"})

        with pytest.raises(ValueError) as excinfo:
            hf_to_dcp(str(tmp_path / "hf"), str(tmp_path / "dcp"), config)

        assert str(excinfo.value) == (
            "moe.type='scaled_moe': hf-to-dcp reads Mixtral's experts, the standard MoE "
            "layer's tensors, so a checkpoint for the MoE layer registered under that name "
            "would miss the tensors only it has. Convert with moe.type = 'standard' when that "
            "layer holds exactly the standard layer's tensors."
        )
        assert not (tmp_path / "dcp").exists()

    def test_a_dense_model_converts_whatever_its_moe_type(self, tmp_path, tiny_model_config):
        """A dense model builds no MoE layer, so neither direction looks at its moe.type."""
        config = replace(tiny_model_config, moe=MoEConfig(type="scaled_moe"))
        source = _random_dcp(tmp_path / "dcp", config)
        dcp_to_hf(str(tmp_path / "dcp"), str(tmp_path / "hf"), config, dtype=torch.float32)
        back = _read_back(tmp_path / "hf", tmp_path / "back", config)
        for name, tensor in source.state_dict().items():
            assert torch.equal(back[name], tensor), name


_LATENT_EXPORT_REFUSAL = (
    "moe.type='latent': dcp-to-hf reads the experts into the standard MoE layer, whose tensors "
    "are Mixtral's experts, and the standard layer cannot read a latent layer's tensors: its "
    "routed experts run at moe.latent_dim = 32, and its latent_down and latent_up projections "
    "have no place in Mixtral. --no-architecture-check (check_architecture=False) reads the "
    "checkpoint into the standard layer too, so it cannot export this model either."
)


class TestLatentMoEExport:
    """dcp-to-hf reads an MoE model's experts into the standard MoE layer, which cannot read a
    latent layer's tensors, so it refuses a latent model before anything is read or written,
    with the architecture check or without it."""

    @pytest.mark.parametrize("flags", [[], ["--no-architecture-check"]])
    def test_the_cli_refuses_it_with_or_without_the_flag(self, tmp_path, monkeypatch, flags):
        toml = tmp_path / "job.toml"
        toml.write_text(
            _TINY_TOML + '\n[model.moe]\nnum_experts = 2\ntype = "latent"\nlatent_dim = 32\n'
        )
        _tiny_dcp(tmp_path / "dcp", load_config(toml, cli_args=[]).model)
        argv = ["convert_checkpoint.py", "dcp-to-hf", "--config", str(toml)]
        argv += ["--dcp-dir", str(tmp_path / "dcp"), "--hf-dir", str(tmp_path / "hf"), *flags]
        monkeypatch.setattr(sys, "argv", argv)

        with pytest.raises(ValueError) as excinfo:
            main()

        assert str(excinfo.value) == _LATENT_EXPORT_REFUSAL
        assert not (tmp_path / "hf").exists()

    @pytest.mark.parametrize("check_architecture", [True, False])
    def test_refused_before_anything_is_read(self, tmp_path, check_architecture):
        """The refusal comes before the checkpoint is read, here one that does not exist, or
        anything is written."""
        config = _moe_config(moe={"type": "latent", "latent_dim": 32})

        with pytest.raises(ValueError) as excinfo:
            dcp_to_hf(
                str(tmp_path / "missing"),
                str(tmp_path / "hf"),
                config,
                check_architecture=check_architecture,
            )

        assert str(excinfo.value) == _LATENT_EXPORT_REFUSAL
        assert not (tmp_path / "hf").exists()


class TestSigmoidRouterMasters:
    """The sigmoid router's FP32 masters stay out of the export and are derived on import.

    Mixtral routes with softmax top-k, so these exports turn the architecture check off,
    as a round trip through hf-to-dcp does.
    """

    CONFIG = ModelConfig(
        dim=32,
        n_layers=2,
        n_heads=2,
        vocab_size=64,
        max_seq_len=16,
        moe=MoEConfig(num_experts=4, top_k=2, router="sigmoid_topk"),
    )

    def _save(self, path: Path, *, with_masters: bool) -> list[SigmoidTopKRouter]:
        """Save a model whose routers balanced from random counts; return its routers."""
        model = Transformer(self.CONFIG)
        routers = [m for m in model.modules() if isinstance(m, SigmoidTopKRouter)]
        generator = torch.Generator().manual_seed(0)
        for router in routers:
            router.balance(
                torch.randint(1, 50, (self.CONFIG.moe.num_experts,), generator=generator)
            )
        state = model.state_dict()
        if not with_masters:
            state = {k: v for k, v in state.items() if not k.endswith("_bits")}
        dcp.save({"model": state}, checkpoint_id=str(path))
        return routers

    def _assert_exported(self, hf_dir: Path, routers: list[SigmoidTopKRouter]) -> None:
        weights = load_file(hf_dir / "model.safetensors")
        assert not [k for k in weights if k.endswith("_bits")]
        for i, router in enumerate(routers):
            assert torch.equal(weights[f"model.layers.{i}.mlp.expert_bias"], router.expert_bias)
            assert torch.equal(
                weights[f"model.layers.{i}.mlp.router.expert_ema"], router.expert_ema
            )

    def test_the_masters_are_not_exported(self, tmp_path):
        routers = self._save(tmp_path / "dcp", with_masters=True)
        dcp_to_hf(
            str(tmp_path / "dcp"),
            str(tmp_path / "hf"),
            self.CONFIG,
            dtype=torch.float32,
            check_architecture=False,
        )
        self._assert_exported(tmp_path / "hf", routers)

    def test_a_checkpoint_saved_before_the_masters_exports(self, tmp_path):
        routers = self._save(tmp_path / "dcp", with_masters=False)
        dcp_to_hf(
            str(tmp_path / "dcp"),
            str(tmp_path / "hf"),
            self.CONFIG,
            dtype=torch.float32,
            check_architecture=False,
        )
        self._assert_exported(tmp_path / "hf", routers)

    def test_an_import_derives_the_masters_from_the_bias_and_the_ema(self, tmp_path, caplog):
        routers = self._save(tmp_path / "dcp", with_masters=True)
        dcp_to_hf(
            str(tmp_path / "dcp"),
            str(tmp_path / "hf"),
            self.CONFIG,
            dtype=torch.float32,
            check_architecture=False,
        )
        with caplog.at_level(logging.WARNING):
            hf_to_dcp(str(tmp_path / "hf"), str(tmp_path / "back"), self.CONFIG)
        assert "Missing" not in caplog.text
        model = Transformer(self.CONFIG)
        state = {"model": model.state_dict()}
        dcp.load(state, checkpoint_id=str(tmp_path / "back"))
        model.load_state_dict(state["model"])
        loaded = [m for m in model.modules() if isinstance(m, SigmoidTopKRouter)]
        for router, source in zip(loaded, routers, strict=True):
            for got, want in zip(router._masters(), source._masters(), strict=True):
                assert torch.equal(got, want)


def _keep_all(key: str) -> bool:
    return True


def _stage_dcp(
    path: Path,
    model: Transformer,
    config: ModelConfig,
    stages: int,
    *,
    record: bool = True,
    keep: Callable[[str], bool] = _keep_all,
) -> None:
    """Save ``model`` as a run with ``stages`` pipeline stages saves it.

    Each stage writes its model and optimizer state into ``pp{k}/``, its model entries the
    ones ``keep`` passes, and with ``record`` the degree goes in ``metadata.json``.
    """
    weights = model.state_dict()
    for k in range(stages):
        stage = build_stage_module(config, k, stages)
        stage.load_state_dict({key: weights[key] for key in stage.state_dict()})
        optimizer = torch.optim.AdamW(stage.parameters(), lr=0.0)
        for param in stage.parameters():
            param.grad = torch.ones_like(param)
        optimizer.step()
        state = {
            "model": {key: value for key, value in stage.state_dict().items() if keep(key)},
            "optimizer": get_optimizer_state_dict(stage, optimizer),
        }
        dcp.save(state, checkpoint_id=str(path / f"pp{k}"))
    meta = {"step": 1, "tokens_seen": 0, **({"pp": stages} if record else {})}
    (path / "metadata.json").write_text(json.dumps(meta))


def _same_exports(first: Path, second: Path) -> None:
    for name in ("model.safetensors", "config.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


class TestPipelineParallelExport:
    """A checkpoint saved under pipeline parallelism exports as the same weights saved without."""

    CONFIG = ModelConfig(dim=32, n_layers=4, n_heads=4, vocab_size=64, max_seq_len=16)

    @pytest.mark.parametrize("stages", [2, 4])
    @pytest.mark.parametrize("record", [True, False], ids=["recorded", "unrecorded"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
    def test_the_export_is_the_one_saved_without_pp(self, tmp_path, stages, record, dtype):
        """Each stage gives the tensors its own index lists; its optimizer entries are ignored."""
        source = _random_dcp(tmp_path / "flat", self.CONFIG)
        _stage_dcp(tmp_path / "staged", source, self.CONFIG, stages, record=record)
        for name in ("flat", "staged"):
            dcp_to_hf(str(tmp_path / name), str(tmp_path / f"hf-{name}"), self.CONFIG, dtype=dtype)
        _same_exports(tmp_path / "hf-flat", tmp_path / "hf-staged")

    def test_stages_saved_before_the_router_masters_export(self, tmp_path):
        """The derived buffers no stage holds are left out of the load, as for a flat save."""
        config = TestSigmoidRouterMasters.CONFIG
        source = _random_dcp(tmp_path / "unused", config)

        def no_masters(key: str) -> bool:
            return not key.endswith("_bits")

        flat = {k: v for k, v in source.state_dict().items() if no_masters(k)}
        dcp.save({"model": flat}, checkpoint_id=str(tmp_path / "flat"))
        _stage_dcp(tmp_path / "staged", source, config, 2, keep=no_masters)
        for name in ("flat", "staged"):
            dcp_to_hf(
                str(tmp_path / name),
                str(tmp_path / f"hf-{name}"),
                config,
                dtype=torch.float32,
                check_architecture=False,
            )
        _same_exports(tmp_path / "hf-flat", tmp_path / "hf-staged")

    def test_a_stage_without_its_index_is_refused(self, tmp_path):
        _stage_dcp(tmp_path / "staged", Transformer(self.CONFIG), self.CONFIG, 2)
        shutil.rmtree(tmp_path / "staged" / "pp1")
        with pytest.raises(ValueError, match=r"\['pp1'\] hold no DCP index"):
            dcp_to_hf(str(tmp_path / "staged"), str(tmp_path / "hf"), self.CONFIG)
        assert not (tmp_path / "hf").exists()

    def test_stages_that_lack_a_tensor_are_refused(self, tmp_path):
        """Without a recorded degree, a missing stage directory shows as missing tensors."""
        _stage_dcp(tmp_path / "staged", Transformer(self.CONFIG), self.CONFIG, 2, record=False)
        shutil.rmtree(tmp_path / "staged" / "pp1")
        with pytest.raises(ValueError, match=r"none of its stages holds 20 tensors"):
            dcp_to_hf(str(tmp_path / "staged"), str(tmp_path / "hf"), self.CONFIG)

    def test_a_tensor_two_stages_hold_is_refused(self, tmp_path):
        _stage_dcp(tmp_path / "staged", Transformer(self.CONFIG), self.CONFIG, 2, record=False)
        shutil.copytree(tmp_path / "staged" / "pp1", tmp_path / "staged" / "pp2")
        with pytest.raises(ValueError, match=r"pp1 and pp2 both hold model\.layers\.2\."):
            dcp_to_hf(str(tmp_path / "staged"), str(tmp_path / "hf"), self.CONFIG)

    def test_a_tied_config_is_refused(self, tmp_path):
        """A pipeline-parallel run never ties, so its stages hold the embedding and the head."""
        _stage_dcp(tmp_path / "staged", Transformer(self.CONFIG), self.CONFIG, 2)
        tied = replace(self.CONFIG, tie_embeddings=True)
        with pytest.raises(ValueError, match=r"pp=2.*tie_embeddings = true"):
            dcp_to_hf(str(tmp_path / "staged"), str(tmp_path / "hf"), tied)

    def test_stages_short_of_experts_are_refused(self, tmp_path):
        """The experts are counted over every stage's index, as over a flat checkpoint's."""
        saved = _moe_config(moe={"num_experts": 2})
        _stage_dcp(tmp_path / "staged", Transformer(saved), saved, 2)
        with pytest.raises(ValueError, match=r"holds 2 of the 4 experts of 2 MoE layers"):
            dcp_to_hf(
                str(tmp_path / "staged"), str(tmp_path / "hf"), _moe_config(moe={"num_experts": 4})
            )
