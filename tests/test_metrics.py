import numpy as np
import pytest

from benchmarks.metrics import (
    cluster_size_bucket_metrics,
    clustering_metrics,
    contingency_table,
    time_call,
)


def test_contingency_table_counts_labels():
    y_true = np.array([0, 0, 1, 1, -1])
    y_pred = np.array([1, 1, 1, 2, 2])
    counts, true_labels, pred_labels = contingency_table(y_true, y_pred)

    assert true_labels.tolist() == [0, 1]
    assert pred_labels.tolist() == [1, 2]
    assert counts.tolist() == [[2, 0], [1, 1]]


def test_clustering_metrics_perfect_labels():
    y = np.array([0, 0, 1, 1, 2, 2])
    m = clustering_metrics(y, y)

    assert m["ari"] == 1.0
    assert m["macro_true_recall"] == 1.0
    assert m["macro_pred_precision"] == 1.0
    assert m["macro_best_f1"] == 1.0
    assert m["split_cluster_fraction"] == 0.0
    assert m["merge_cluster_fraction"] == 0.0


def test_clustering_metrics_detects_bad_merge():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.zeros_like(y_true)
    m = clustering_metrics(y_true, y_pred)

    assert m["macro_true_recall"] == 1.0
    assert m["macro_pred_precision"] < 1.0
    assert m["macro_best_f1"] < 1.0
    assert m["merge_cluster_fraction"] == 1.0


def test_cluster_size_bucket_metrics_returns_bins():
    y_true = np.array([0, 0, 0, 1, 1, 2, 3, 4])
    y_pred = y_true.copy()
    rows = cluster_size_bucket_metrics(y_true, y_pred, n_bins=3)

    assert len(rows) == 3
    assert rows[0]["n_clusters"] > 0
    assert rows[-1]["max_size"] >= rows[0]["min_size"]


def test_time_call():
    result, timing = time_call(lambda x: x + 1, 2, n_repeats=2)
    assert result == 3
    assert timing["wall_time_sec"] >= 0.0


def test_percent_clustered_and_composite_scores():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, -1, -1, 2, 2])

    out = clustering_metrics(y_true, y_pred)

    assert out["pred_clustered_fraction"] == pytest.approx(4 / 6)
    assert out["pred_noise_fraction"] == pytest.approx(2 / 6)
    assert 0.0 <= out["hmean_ari_clustered"] <= 1.0
    assert 0.0 <= out["hmean_ami_clustered"] <= 1.0
    assert 0.0 <= out["hmean_v_measure_clustered"] <= 1.0
    assert 0.0 <= out["hmean_recovery_clustered"] <= 1.0


def test_composite_quality_is_zero_for_all_noise_prediction():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([-1, -1, -1, -1])

    out = clustering_metrics(y_true, y_pred)

    assert out["pred_clustered_fraction"] == 0.0
    assert out["hmean_ari_clustered"] == 0.0
    assert out["hmean_recovery_clustered"] == 0.0
