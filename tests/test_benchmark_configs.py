import pytest

from benchmarks.configs import DatasetConfig, MethodConfig


def test_relative_representative_budget_is_capped():
    config = MethodConfig(
        name="example",
        factory="builtins:dict",
        representative_rate=0.05,
        max_representatives=25_000,
    )

    assert config.resolve_n_representatives(
        n_samples=4_042_976,
        n_clusters=338,
    ) == 25_000


def test_representative_cap_must_allow_requested_clusters():
    config = MethodConfig(
        name="example",
        factory="builtins:dict",
        representative_rate=0.01,
        max_representatives=100,
    )

    with pytest.raises(ValueError, match="at least n_clusters"):
        config.resolve_n_representatives(
            n_samples=10_000,
            n_clusters=338,
        )


def test_representative_cap_round_trips_through_json_dict():
    config = MethodConfig(
        name="example",
        factory="builtins:dict",
        representative_rate=0.01,
        max_representatives=10_000,
    )

    restored = MethodConfig.from_dict(config.to_dict())

    assert restored.representative_rate == 0.01
    assert restored.max_representatives == 10_000


def test_dataset_metadata_and_repeat_policy_round_trip():
    config = DatasetConfig(
        name="example",
        loader="builtins:dict",
        metadata={"source": "unit test", "representation": "two features"},
        resample_each_repeat=True,
    )

    restored = DatasetConfig.from_dict(config.to_dict())

    assert restored.metadata == config.metadata
    assert restored.resample_each_repeat is True


def test_knn_query_batch_size_is_exposed_in_method_configs():
    from benchmarks.configs import available_method_configs

    catalog = available_method_configs(query_batch_size=12_345)

    assert catalog["scalar_kmeans_knn"].params["query_batch_size"] == 12_345
    assert catalog["scalar_random_knn"].params["query_batch_size"] == 12_345
