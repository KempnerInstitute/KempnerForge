"""Unit tests for multi-dataset mixing."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter

import numpy as np
import pytest

from kempnerforge.config.schema import DataConfig, DatasetSource
from kempnerforge.data.dataset import MixtureDataset
from kempnerforge.data.sampler import MixtureSampler


@pytest.fixture
def two_mmap_dirs(tmp_path):
    """Create two temp directories with .npy token files of different sizes."""
    dir_a = tmp_path / "dataset_a"
    dir_a.mkdir()
    np.save(dir_a / "shard.npy", np.arange(160, dtype=np.uint16))

    dir_b = tmp_path / "dataset_b"
    dir_b.mkdir()
    np.save(dir_b / "shard.npy", np.arange(320, dtype=np.uint16))

    return dir_a, dir_b


def _make_mmap_dataset(data_dir, seq_len=16):
    from kempnerforge.data.dataset import MemoryMappedDataset

    return MemoryMappedDataset(str(data_dir), seq_len=seq_len)


class TestDatasetSource:
    def test_valid_path_source(self):
        src = DatasetSource(path="/data/code", weight=0.7, name="code")
        assert src.weight == 0.7

    def test_valid_hf_source(self):
        src = DatasetSource(hf_name="allenai/c4", weight=1.0, name="c4")
        assert src.hf_name == "allenai/c4"

    def test_weight_must_be_positive(self):
        with pytest.raises(ValueError, match="positive"):
            DatasetSource(path="/data", weight=0.0)
        with pytest.raises(ValueError, match="positive"):
            DatasetSource(path="/data", weight=-1.0)

    def test_token_dtype_defaults_to_empty(self):
        assert DatasetSource(path="/data/code").token_dtype == ""

    def test_token_dtype_rejects_anything_else(self):
        with pytest.raises(ValueError, match=r"\[\[data.datasets\]\] token_dtype must be"):
            DatasetSource(path="/data/code", token_dtype="int32")

    def test_must_have_path_or_hf_name(self):
        """Validated at DataConfig level (not DatasetSource) to allow TOML loader defaults."""
        with pytest.raises(ValueError, match="path or hf_name"):
            DataConfig(datasets=[DatasetSource(weight=1.0)])

    def test_name_auto_empty(self):
        src = DatasetSource(path="/data/code")
        assert src.name == ""


class TestDataConfigMixing:
    def test_default_datasets_empty(self):
        config = DataConfig()
        assert config.datasets == []

    def test_default_temperature(self):
        config = DataConfig()
        assert config.mix_temperature == 1.0

    def test_temperature_must_be_positive(self):
        with pytest.raises(ValueError, match="mix_temperature"):
            DataConfig(mix_temperature=0.0)

    def test_datasets_set(self):
        config = DataConfig(
            datasets=[
                DatasetSource(path="/a", weight=0.7, name="a"),
                DatasetSource(path="/b", weight=0.3, name="b"),
            ]
        )
        assert len(config.datasets) == 2
        assert config.datasets[0].weight == 0.7


class TestMixingTomlLoading:
    def test_load_datasets_from_toml(self, tmp_path):
        """TOML [[data.datasets]] table arrays parse into DatasetSource list."""
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            """
[train]
max_steps = 10

[[data.datasets]]
path = "/data/code"
weight = 0.7
name = "code"

[[data.datasets]]
path = "/data/text"
weight = 0.3
name = "text"
"""
        )
        from kempnerforge.config.loader import load_config

        config = load_config(str(toml_path), cli_args=[])
        assert len(config.data.datasets) == 2
        assert isinstance(config.data.datasets[0], DatasetSource)
        assert config.data.datasets[0].path == "/data/code"
        assert config.data.datasets[0].weight == 0.7
        assert config.data.datasets[1].name == "text"

    def test_load_hf_dataset_source(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            """
[[data.datasets]]
hf_name = "allenai/c4"
weight = 1.0
name = "c4"
"""
        )
        from kempnerforge.config.loader import load_config

        config = load_config(str(toml_path), cli_args=[])
        assert config.data.datasets[0].hf_name == "allenai/c4"

    def test_unknown_key_in_dataset_source_rejected(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            """
[[data.datasets]]
path = "/data/code"
typo_field = "oops"
"""
        )
        from kempnerforge.config.loader import load_config

        with pytest.raises(ValueError, match="Unknown config keys"):
            load_config(str(toml_path), cli_args=[])


class TestMixtureDataset:
    def test_len_is_sum(self, two_mmap_dirs):
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])
        assert len(mix) == len(ds_a) + len(ds_b)

    def test_cumulative_sizes(self, two_mmap_dirs):
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])
        assert mix.cumulative_sizes == [0, len(ds_a), len(ds_a) + len(ds_b)]

    def test_getitem_first_dataset(self, two_mmap_dirs):
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])
        sample = mix[0]
        assert sample["dataset_idx"] == 0
        assert "input_ids" in sample
        assert "labels" in sample

    def test_getitem_second_dataset(self, two_mmap_dirs):
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])
        sample = mix[len(ds_a)]
        assert sample["dataset_idx"] == 1

    def test_getitem_last_index(self, two_mmap_dirs):
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])
        sample = mix[len(mix) - 1]
        assert sample["dataset_idx"] == 1

    def test_index_out_of_range(self, two_mmap_dirs):
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])
        with pytest.raises(IndexError):
            mix[len(mix)]

    def test_dataset_names(self, two_mmap_dirs):
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["alpha", "beta"])
        assert mix.dataset_names == ["alpha", "beta"]

    def test_state_dict_round_trip(self, two_mmap_dirs):
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])
        state = mix.state_dict()
        assert "dataset_0" in state
        assert "dataset_1" in state

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="At least one"):
            MixtureDataset([], [])

    def test_mismatched_lengths_raises(self, two_mmap_dirs):
        dir_a, _ = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        with pytest.raises(ValueError, match="same length"):
            MixtureDataset([ds_a], ["a", "b"])


class TestMixtureSampler:
    def test_total_samples_matches_datasets(self):
        """Total samples = sum of per-rank available across datasets."""
        cumulative = [0, 100, 300]
        sampler = MixtureSampler(
            cumulative, weights=[1.0, 1.0], num_replicas=1, rank=0, shuffle=False
        )
        assert len(sampler) == 300

    def test_weight_proportionality(self):
        """Higher weight → more samples from that dataset."""
        cumulative = [0, 1000, 2000]
        sampler = MixtureSampler(
            cumulative, weights=[0.8, 0.2], num_replicas=1, rank=0, shuffle=False
        )
        indices = list(sampler)
        ds0_count = sum(1 for i in indices if i < 1000)
        ratio = ds0_count / len(indices)
        assert 0.7 < ratio < 0.9

    def test_distributed_no_overlap(self):
        """Indices across ranks should not overlap within the same dataset."""
        cumulative = [0, 100]
        all_indices = []
        for rank in range(4):
            sampler = MixtureSampler(
                cumulative, weights=[1.0], num_replicas=4, rank=rank, shuffle=False
            )
            all_indices.extend(list(sampler))
        assert len(all_indices) == len(set(all_indices))

    def test_distributed_covers_data(self):
        """Union of all ranks' samples covers the dataset (with drop_last)."""
        cumulative = [0, 100]
        all_indices = set()
        for rank in range(4):
            sampler = MixtureSampler(
                cumulative, weights=[1.0], num_replicas=4, rank=rank, shuffle=False
            )
            all_indices.update(list(sampler))
        assert len(all_indices) == 100

    def test_deterministic(self):
        """Same seed and epoch produce identical sequences."""
        cumulative = [0, 50, 100]
        s1 = MixtureSampler(cumulative, weights=[0.5, 0.5], num_replicas=1, rank=0, seed=42)
        s2 = MixtureSampler(cumulative, weights=[0.5, 0.5], num_replicas=1, rank=0, seed=42)
        assert list(s1) == list(s2)

    def test_different_epoch_different_order(self):
        """Different epochs produce different orderings."""
        cumulative = [0, 100]
        sampler = MixtureSampler(cumulative, weights=[1.0], num_replicas=1, rank=0, seed=42)
        order_0 = list(sampler)
        sampler.set_epoch(1)
        order_1 = list(sampler)
        assert order_0 != order_1

    def test_skip_ahead(self):
        """Skip-ahead produces tail of full iteration."""
        cumulative = [0, 100]
        sampler = MixtureSampler(cumulative, weights=[1.0], num_replicas=1, rank=0, shuffle=False)
        full = list(sampler)
        sampler.set_skip(10)
        skipped = list(sampler)
        assert skipped == full[10:]

    def test_state_dict_round_trip(self):
        cumulative = [0, 50, 100]
        sampler = MixtureSampler(cumulative, weights=[0.5, 0.5], num_replicas=2, rank=1, seed=99)
        sampler.set_epoch(5)
        state = sampler.state_dict()
        assert state["epoch"] == 5
        assert state["seed"] == 99
        assert state["rank"] == 1

        sampler2 = MixtureSampler(cumulative, weights=[0.5, 0.5], num_replicas=2, rank=1, seed=99)
        sampler2.load_state_dict(state)
        assert sampler2._epoch == 5

    def test_oversampling_with_high_weight(self):
        """Small dataset with high weight should be oversampled (repeats)."""
        cumulative = [0, 10, 1000]
        sampler = MixtureSampler(
            cumulative, weights=[0.9, 0.1], num_replicas=1, rank=0, shuffle=False
        )
        indices = list(sampler)
        ds0_indices = [i for i in indices if i < 10]
        assert len(ds0_indices) > 100

    def test_a_dataset_smaller_than_half_the_ranks_is_drawn_on_every_rank(self):
        """1 and 60 samples with equal weights on 3 ranks without drop_last."""
        for rank in range(3):
            sampler = MixtureSampler(
                [0, 1, 61], [1.0, 1.0], num_replicas=3, rank=rank, seed=5, drop_last=False
            )
            drawn = list(sampler)
            assert len(drawn) == len(sampler) == 21
            assert drawn.count(0) == 11

    @pytest.mark.parametrize("shuffle", [True, False])
    @pytest.mark.parametrize("num_replicas", [2, 3, 4, 5, 8, 16])
    def test_every_rank_yields_len_samples_from_small_datasets(self, num_replicas, shuffle):
        """Datasets of 1, 2, 3 and 7 samples beside one of 50, without drop_last.

        Every rank yields ``len()`` samples and draws as many from each dataset
        as every other rank.
        """
        cumulative = [0, 1, 3, 6, 13, 63]
        for weights in ([1.0] * 5, [5.0, 1.0, 0.5, 2.0, 1.0]):
            counts = []
            for rank in range(num_replicas):
                sampler = MixtureSampler(
                    cumulative,
                    weights,
                    num_replicas,
                    rank,
                    shuffle=shuffle,
                    seed=1,
                    drop_last=False,
                )
                drawn = list(sampler)
                assert len(drawn) == len(sampler)
                counts.append(Counter(bisect_right(cumulative, i) - 1 for i in drawn))
            assert all(count == counts[0] for count in counts)

    def test_datasets_that_cover_their_padding_are_split_as_before(self):
        """Without drop_last, a dataset at least as long as its padding repeats its own start once.

        Weights in proportion to each rank's share make every target the share,
        so an unshuffled rank yields its share of each dataset in order.
        """
        sizes, cumulative, num_replicas = [2, 5, 6, 12], [0, 2, 7, 13, 25], 4
        weights = [float(-(-size // num_replicas)) for size in sizes]
        for rank in range(num_replicas):
            sampler = MixtureSampler(
                cumulative, weights, num_replicas, rank, shuffle=False, drop_last=False
            )
            expected: list[int] = []
            for size, offset in zip(sizes, cumulative, strict=False):
                padded = list(range(size)) + list(range(size))[: -size % num_replicas]
                expected += [offset + i for i in padded[rank::num_replicas]]
            assert list(sampler) == expected

    def test_a_small_dataset_keeps_the_ranks_in_step_through_a_mid_epoch_change(self):
        """1, 60 and 60 samples on 3 ranks without drop_last; the third joins at 5.

        Every rank yields ``len()`` samples across the change, and a resume from
        the saved state draws what the uninterrupted epoch draws.
        """
        cumulative = [0, 1, 61, 121]
        for rank in range(3):
            sampler = MixtureSampler(cumulative, [1.0, 1.0, 0.0], 3, rank, seed=5, drop_last=False)
            epoch = list(sampler)[:5]
            sampler.update_weights([1.0, 1.0, 1.0])
            sampler.set_skip(5)
            epoch += list(sampler)
            resumed = MixtureSampler(cumulative, [1.0, 1.0, 0.0], 3, rank, seed=5, drop_last=False)
            resumed.load_state_dict(sampler.state_dict())
            resumed.update_weights([1.0, 1.0, 1.0])
            resumed.set_skip(20)

            assert len(epoch) == len(sampler) == 41
            assert list(resumed) == epoch[20:]

    def test_a_weighted_dataset_smaller_than_the_ranks_is_refused_with_drop_last(self):
        """2 and 60 samples with equal weights on 3 ranks, drop_last left at its default."""
        for rank in range(3):
            with pytest.raises(ValueError) as refused:
                MixtureSampler([0, 2, 62], [1.0, 1.0], num_replicas=3, rank=rank, seed=5)

            assert str(refused.value) == (
                "Sub-dataset 0 has fewer samples (2) than data-parallel ranks (3), so with "
                "drop_last=True no rank would draw from it and its weight 1 would be ignored. "
                "Give it as many samples as there are ranks, use no more ranks than it has "
                "samples, leave it out of the mixture, or give it weight 0 (in a training run, "
                "through a data phase). A caller building the sampler directly can also pass "
                "drop_last=False, which repeats a short sub-dataset so that every rank draws "
                "from it."
            )

    def test_an_empty_weighted_dataset_is_refused_by_name_with_drop_last(self):
        with pytest.raises(ValueError) as refused:
            MixtureSampler([0, 0, 60], [1.0, 1.0], 1, 0, names=["empty", "web"])

        assert str(refused.value) == (
            "Sub-dataset 'empty' has no samples, so no rank would draw from it and its weight "
            "1 would be ignored. Give it samples, leave it out of the mixture, or give it "
            "weight 0 (in a training run, through a data phase)."
        )

    def test_an_empty_weighted_dataset_is_refused_by_name_without_drop_last(self):
        """Padding gives every rank a share of any sub-dataset but an empty one."""
        message = (
            "Sub-dataset 'empty' has no samples, so no rank would draw from it and its weight "
            "1 would be ignored. Give it samples, leave it out of the mixture, or give it "
            "weight 0 (in a training run, through a data phase)."
        )
        with pytest.raises(ValueError) as refused:
            MixtureSampler([0, 0, 60], [1.0, 1.0], 3, 0, drop_last=False, names=["empty", "web"])
        assert str(refused.value) == message

        sampler = MixtureSampler(
            [0, 0, 60], [0.0, 1.0], 3, 0, drop_last=False, names=["empty", "web"]
        )
        with pytest.raises(ValueError) as refused:
            sampler.update_weights([1.0, 1.0])
        assert str(refused.value) == message

    def test_weights_and_names_must_cover_every_dataset(self):
        with pytest.raises(ValueError, match="Expected 2 weights, got 3"):
            MixtureSampler([0, 10, 20], [1.0, 1.0, 1.0], 1, 0)
        with pytest.raises(ValueError, match="Expected 2 names, got 1"):
            MixtureSampler([0, 10, 20], [1.0, 1.0], 1, 0, names=["web"])

    def test_update_weights_refuses_a_weight_on_a_dataset_smaller_than_the_ranks(self):
        """A zero-weight 2-sample dataset on 3 ranks builds; weighting it later is refused.

        The refused update leaves the sampler drawing what it drew before.
        """
        sampler = MixtureSampler([0, 2, 62], [0.0, 1.0], 3, 0, seed=5, names=["tiny", "web"])
        before = list(sampler)

        with pytest.raises(ValueError, match=r"^Sub-dataset 'tiny' has fewer samples \(2\)"):
            sampler.update_weights([1.0, 1.0])
        assert len(sampler) == len(before) == 20
        assert list(sampler) == before

    @pytest.mark.parametrize("shuffle", [True, False])
    @pytest.mark.parametrize("num_replicas", [2, 3, 4, 5, 8, 16])
    def test_with_drop_last_every_rank_yields_len_samples_or_the_sampler_refuses(
        self, num_replicas, shuffle
    ):
        """Datasets of 0, 1, 2, 3 and 7 samples beside one of 50, with drop_last.

        A positive weight on a dataset with fewer samples than ranks is refused.
        Under any other weighting every rank yields ``len()`` samples, as many
        from each dataset as every other rank, and none from a zero-weight one.
        """
        sizes, cumulative = [0, 1, 2, 3, 7, 50], [0, 0, 1, 3, 6, 13, 63]
        for weights in (
            [1.0] * 6,
            [0.0, 0.0, 3.0, 0.5, 2.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 2.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ):
            short = any(w > 0 and n < num_replicas for w, n in zip(weights, sizes, strict=True))
            counts = []
            for rank in range(num_replicas):
                if short:
                    with pytest.raises(ValueError, match="would be ignored"):
                        MixtureSampler(cumulative, weights, num_replicas, rank, shuffle=shuffle)
                    continue
                sampler = MixtureSampler(cumulative, weights, num_replicas, rank, shuffle=shuffle)
                drawn = list(sampler)
                count = Counter(bisect_right(cumulative, i) - 1 for i in drawn)
                assert len(drawn) == len(sampler)
                assert not any(count[d] for d, w in enumerate(weights) if w == 0)
                counts.append(count)
            assert all(count == counts[0] for count in counts)

    def test_check_weights_refuses_what_update_weights_refuses_and_changes_nothing(self):
        """A 2-sample and a 60-sample dataset on 3 ranks, built with weights 0 and 1."""
        sampler = MixtureSampler([0, 2, 62], [0.0, 1.0], 3, 0, seed=5, names=["tiny", "web"])
        before = list(sampler)

        sampler.check_weights([0.0, 2.0])
        with pytest.raises(ValueError, match=r"^Sub-dataset 'tiny' has fewer samples \(2\)"):
            sampler.check_weights([1.0, 1.0])
        with pytest.raises(ValueError, match="Expected 2 weights, got 1"):
            sampler.check_weights([1.0])
        with pytest.raises(ValueError, match="sum to > 0"):
            sampler.check_weights([0.0, 0.0])
        assert len(sampler) == 20
        assert list(sampler) == before

    @pytest.mark.parametrize("temperature", [0.5, 2.0, 10.0])
    def test_a_zero_weight_dataset_smaller_than_the_ranks_takes_no_draws(self, temperature):
        """A 2-sample dataset with weight 0 beside a 60-sample one on 3 ranks, with drop_last.

        A temperature gives the zero weight a positive probability, but no rank
        has a sample of that dataset, so its share goes to the other one and
        every rank still yields ``len()`` samples.
        """
        for rank in range(3):
            sampler = MixtureSampler(
                [0, 2, 62], [0.0, 1.0], 3, rank, seed=5, temperature=temperature
            )
            drawn = list(sampler)
            assert len(drawn) == len(sampler) == 20
            assert not any(index < 2 for index in drawn)

    def test_a_zero_weight_empty_dataset_without_drop_last_takes_no_draws(self):
        """An empty dataset with weight 0 beside a 60-sample one on 3 ranks, without drop_last.

        Temperature 10 gives the zero weight a positive probability, but the
        empty dataset has nothing to draw, so its share goes to the other one
        and every rank yields ``len()`` samples.
        """
        for rank in range(3):
            sampler = MixtureSampler(
                [0, 0, 60], [0.0, 1.0], 3, rank, seed=5, drop_last=False, temperature=10.0
            )
            drawn = list(sampler)
            assert len(drawn) == len(sampler) == 20


class TestTemperatureScaling:
    def test_temperature_1_unchanged(self):
        """Temperature=1.0 should produce same proportions as raw weights."""
        cumulative = [0, 500, 1000]
        s_t1 = MixtureSampler(
            cumulative,
            weights=[0.7, 0.3],
            num_replicas=1,
            rank=0,
            shuffle=False,
            temperature=1.0,
        )
        s_raw = MixtureSampler(
            cumulative,
            weights=[0.7, 0.3],
            num_replicas=1,
            rank=0,
            shuffle=False,
        )
        assert list(s_t1) == list(s_raw)

    def test_high_temperature_more_uniform(self):
        """High temperature should make distribution more uniform."""
        cumulative = [0, 500, 1000]
        s_hot = MixtureSampler(
            cumulative,
            weights=[0.9, 0.1],
            num_replicas=1,
            rank=0,
            shuffle=False,
            temperature=5.0,
        )
        indices = list(s_hot)
        ds0_count = sum(1 for i in indices if i < 500)
        ratio = ds0_count / len(indices)
        assert 0.4 < ratio < 0.75

    def test_low_temperature_more_peaked(self):
        """Low temperature should concentrate on the highest-weight dataset."""
        cumulative = [0, 500, 1000]
        s_cold = MixtureSampler(
            cumulative,
            weights=[0.6, 0.4],
            num_replicas=1,
            rank=0,
            shuffle=False,
            temperature=0.1,
        )
        indices = list(s_cold)
        ds0_count = sum(1 for i in indices if i < 500)
        ratio = ds0_count / len(indices)
        assert ratio > 0.9


class TestMixtureSamplerWithDataset:
    def test_sampler_indices_valid(self, two_mmap_dirs):
        """All indices from sampler are valid MixtureDataset indices."""
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])

        sampler = MixtureSampler(
            mix.cumulative_sizes,
            weights=[0.5, 0.5],
            num_replicas=1,
            rank=0,
            shuffle=True,
            seed=42,
        )
        for idx in sampler:
            assert 0 <= idx < len(mix)
            sample = mix[idx]
            assert "input_ids" in sample
            assert "dataset_idx" in sample

    def test_dataset_idx_matches_sampler_intent(self, two_mmap_dirs):
        """Samples from each dataset range return correct dataset_idx."""
        dir_a, dir_b = two_mmap_dirs
        ds_a = _make_mmap_dataset(dir_a)
        ds_b = _make_mmap_dataset(dir_b)
        mix = MixtureDataset([ds_a, ds_b], ["a", "b"])

        for i in range(len(ds_a)):
            assert mix[i]["dataset_idx"] == 0
        for i in range(len(ds_a), len(mix)):
            assert mix[i]["dataset_idx"] == 1


class TestMixtureSamplerZeroWeights:
    """Both normalization branches must reject all-zero weights up-front.

    Previously, ``temperature == 1.0`` crashed with ZeroDivisionError at the
    ``/`` inside __init__/update_weights, and ``temperature != 1.0`` silently
    degraded to uniform sampling via the ``max(w, 1e-12)`` clamp. Both are
    config errors and should raise the same ValueError with a clear message.
    """

    def test_init_rejects_all_zero_weights(self):
        with pytest.raises(ValueError, match="sum to > 0"):
            MixtureSampler(
                cumulative_sizes=[0, 10, 20],
                weights=[0.0, 0.0],
                num_replicas=1,
                rank=0,
            )

    def test_init_rejects_empty_weights(self):
        with pytest.raises(ValueError, match="empty"):
            MixtureSampler(
                cumulative_sizes=[0],
                weights=[],
                num_replicas=1,
                rank=0,
            )

    def test_init_rejects_negative_weights(self):
        with pytest.raises(ValueError, match="non-negative"):
            MixtureSampler(
                cumulative_sizes=[0, 10, 20],
                weights=[1.0, -0.5],
                num_replicas=1,
                rank=0,
            )

    def test_init_rejects_all_zero_with_temperature(self):
        """Regression guard: temperature branch previously silently produced uniform."""
        with pytest.raises(ValueError, match="sum to > 0"):
            MixtureSampler(
                cumulative_sizes=[0, 10, 20],
                weights=[0.0, 0.0],
                num_replicas=1,
                rank=0,
                temperature=2.0,
            )

    def test_update_weights_rejects_all_zero(self):
        sampler = MixtureSampler(
            cumulative_sizes=[0, 10, 20],
            weights=[0.5, 0.5],
            num_replicas=1,
            rank=0,
        )
        with pytest.raises(ValueError, match="sum to > 0"):
            sampler.update_weights([0.0, 0.0])

    def test_update_weights_rejects_all_zero_with_temperature(self):
        """Regression guard: the temperature != 1.0 branch must also reject
        all-zero weights."""
        sampler = MixtureSampler(
            cumulative_sizes=[0, 10, 20],
            weights=[0.5, 0.5],
            num_replicas=1,
            rank=0,
            temperature=2.0,
        )
        with pytest.raises(ValueError, match="sum to > 0"):
            sampler.update_weights([0.0, 0.0], temperature=2.0)

    def test_update_weights_accepts_single_zero_with_nonzero_companion(self):
        """A single dataset can be zeroed out as long as at least one stays positive."""
        sampler = MixtureSampler(
            cumulative_sizes=[0, 10, 20],
            weights=[0.5, 0.5],
            num_replicas=1,
            rank=0,
        )
        sampler.update_weights([0.0, 1.0])
        assert sampler._probs == [0.0, 1.0]

    def test_update_weights_rejects_negative(self):
        sampler = MixtureSampler(
            cumulative_sizes=[0, 10, 20],
            weights=[0.5, 0.5],
            num_replicas=1,
            rank=0,
        )
        with pytest.raises(ValueError, match="non-negative"):
            sampler.update_weights([1.0, -0.2])
