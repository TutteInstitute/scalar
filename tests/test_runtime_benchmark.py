import pandas as pd

from benchmarks.run_runtime_benchmark import (
    RuntimeCase,
    default_runtime_cases,
    make_runtime_dataset,
    run_runtime_benchmark,
    skip_reason,
)


def test_default_plan_has_three_experiments():
    cases = default_runtime_cases(aggressive=False)
    assert {case.experiment for case in cases} == {
        "vary_n_fixed_representatives",
        "vary_representatives_fixed_n",
        "vary_n_and_representatives_2pct",
    }


def test_runtime_dataset_shapes_and_zipf_imbalance():
    case = RuntimeCase(
        experiment="test",
        problem="zipf_blobs",
        n_samples=1_000,
        n_clusters=8,
        n_features=12,
        n_representatives=100,
        repeats=1,
    )
    X, y = make_runtime_dataset(case, random_state=0)
    assert X.shape == (1_000, 12)
    assert y.shape == (1_000,)
    counts = pd.Series(y).value_counts()
    assert counts.max() > counts.min()


def test_fps_truncation_is_explicit():
    case = RuntimeCase(
        experiment="vary_representatives_fixed_n",
        problem="zipf_blobs",
        n_samples=100_000,
        n_clusters=8,
        n_features=100,
        n_representatives=1_000,
        repeats=1,
    )
    assert skip_reason(case, "scalar_fps_voronoi") is not None
    assert skip_reason(case, "scalar_random_classifier") is None


def test_tiny_runtime_smoke(tmp_path):
    case = RuntimeCase(
        experiment="tiny",
        problem="balanced_blobs",
        n_samples=500,
        n_clusters=4,
        n_features=5,
        n_representatives=50,
        repeats=1,
    )
    rows = run_runtime_benchmark(
        [case],
        method_names=["minibatch_kmeans", "scalar_random_knn"],
        results_dir=tmp_path,
        resume=False,
        fail_fast=True,
    )
    assert len(rows) == 2
    assert all(row["status"] == "ok" for row in rows)
    assert (tmp_path / "runtime_results.csv").exists()
