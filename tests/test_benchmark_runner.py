import numpy as np

import benchmarks.run_experiment as runner


class _Dataset:
    name = "tiny"
    n_clusters = 2
    sparse = False
    tags = ("real",)
    description = "tiny fixed dataset"
    metadata = {"source": "unit test", "representation": "one feature"}
    resample_each_repeat = False

    def __init__(self, *, resample_each_repeat=False):
        self.resample_each_repeat = resample_each_repeat
        self.load_count = 0

    def load(self, random_state=None):
        self.load_count += 1
        X = np.array([[0.0], [0.1], [1.0], [1.1]])
        y = np.array([0, 0, 1, 1])
        return X, y

    def to_dict(self):
        return {
            "name": self.name,
            "n_clusters": self.n_clusters,
            "metadata": self.metadata,
            "resample_each_repeat": self.resample_each_repeat,
        }


class _Estimator:
    def fit(self, X):
        self.labels_ = np.array([0, 0, 1, 1])
        return self


class _Method:
    supports_sparse = False
    representative_rate = 0.5
    max_representatives = 2
    description = "tiny method"
    tags = ("scalar",)

    def __init__(self, name):
        self.name = name

    def resolve_n_representatives(self, *, n_samples, n_clusters):
        return 2

    def make_estimator(self, *, n_clusters, n_samples, random_state):
        return _Estimator()

    def to_dict(self):
        return {
            "name": self.name,
            "representative_rate": self.representative_rate,
            "max_representatives": self.max_representatives,
        }


def test_runner_checkpoints_after_each_method(tmp_path, monkeypatch):
    checkpoint_sizes = []

    def record_checkpoint(rows, size_bin_rows, results_dir):
        checkpoint_sizes.append(len(rows))

    monkeypatch.setattr(runner, "write_results", record_checkpoint)

    rows, _ = runner.run_experiment(
        [_Dataset()],
        [_Method("first"), _Method("second")],
        repeats=1,
        results_dir=tmp_path,
        measure_memory=False,
        fail_fast=True,
    )

    assert len(rows) == 2
    assert checkpoint_sizes[:2] == [1, 2]
    assert rows[0]["effective_representative_rate"] == 0.5
    assert rows[0]["max_representatives"] == 2


def test_fixed_dataset_is_loaded_once_across_repeats(tmp_path):
    dataset = _Dataset(resample_each_repeat=False)

    rows, _ = runner.run_experiment(
        [dataset],
        [_Method("method")],
        repeats=3,
        results_dir=tmp_path,
        measure_memory=False,
        fail_fast=True,
    )

    assert dataset.load_count == 1
    assert len(rows) == 3
    assert rows[0]["dataset_meta_source"] == "unit test"
    assert rows[0]["dataset_reused"] is False
    assert rows[1]["dataset_reused"] is True


def test_resampled_dataset_is_loaded_for_each_repeat(tmp_path):
    dataset = _Dataset(resample_each_repeat=True)

    runner.run_experiment(
        [dataset],
        [_Method("method")],
        repeats=3,
        results_dir=tmp_path,
        measure_memory=False,
        fail_fast=True,
    )

    assert dataset.load_count == 3


def test_resume_skips_completed_combinations_without_loading_data(tmp_path):
    first_dataset = _Dataset()
    method = _Method("method")

    runner.run_experiment(
        [first_dataset],
        [method],
        repeats=1,
        results_dir=tmp_path,
        measure_memory=False,
        fail_fast=True,
    )
    assert first_dataset.load_count == 1

    second_dataset = _Dataset()
    rows, _ = runner.run_experiment(
        [second_dataset],
        [method],
        repeats=1,
        results_dir=tmp_path,
        measure_memory=False,
        fail_fast=True,
        resume=True,
    )

    assert second_dataset.load_count == 0
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
