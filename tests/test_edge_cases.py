import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.datasets import make_blobs

from scalar.core import ClusterScalar
from scalar.downsampling import KMeansDownsampler, RandomDownsampler
from scalar.upsampling import VoronoiUpsampler


class _RecordingClustererWithWeights(ClusterMixin, BaseEstimator):
    def __init__(self):
        pass

    def fit(self, X, y=None, sample_weight=None):
        self.seen_sample_weight_ = sample_weight
        # Deterministic, valid labels for the sampled representatives.
        self.labels_ = np.arange(X.shape[0]) % 2
        return self


class _RecordingClustererNoWeights(ClusterMixin, BaseEstimator):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        self.labels_ = np.arange(X.shape[0]) % 2
        return self


def test_random_downsampler_caps_sample_count_at_dataset_size():
    X = np.arange(24, dtype=float).reshape(12, 2)

    X_sampled, weights, context = RandomDownsampler(
        n_samples=50, random_state=0
    ).fit_downsample(X)

    assert X_sampled.shape == X.shape
    assert weights.shape == (X.shape[0],)
    assert np.allclose(weights, 1.0)
    assert context["indices"].shape == (X.shape[0],)
    assert sorted(context["indices"].tolist()) == list(range(X.shape[0]))


def test_kmeans_downsampler_context_shapes_and_weight_sum_when_capped():
    X, _ = make_blobs(n_samples=20, centers=4, n_features=3, random_state=0)

    X_sampled, weights, context = KMeansDownsampler(
        n_clusters=100, random_state=0
    ).fit_downsample(X)

    assert X_sampled.shape == X.shape
    assert weights.shape == (X.shape[0],)
    assert np.isclose(weights.sum(), X.shape[0])
    assert context["original_to_representative"].shape == (X.shape[0],)
    assert context["original_to_representative"].min() >= 0
    assert context["original_to_representative"].max() < X_sampled.shape[0]


def test_voronoi_transductive_mapping_length_mismatch_raises():
    X = np.array([[0.0], [1.0], [2.0]])
    X_sampled = np.array([[0.0], [2.0]])
    sampled_labels = np.array([10, 20])
    context = {"original_to_representative": np.array([0, 1, 1])}

    with pytest.raises(ValueError, match="original_to_representative"):
        VoronoiUpsampler().upsample(
            X[:2], X_sampled, sampled_labels, context, transductive=True
        )


def test_cluster_scalar_passes_sample_weight_when_clusterer_supports_it():
    X, _ = make_blobs(n_samples=60, centers=3, n_features=2, random_state=0)
    model = ClusterScalar(
        clusterer=_RecordingClustererWithWeights(),
        downsampler=RandomDownsampler(n_samples=12, random_state=0),
        upsampler=VoronoiUpsampler(),
    )

    model.fit(X)

    assert model.clusterer_.seen_sample_weight_ is not None
    assert model.clusterer_.seen_sample_weight_.shape == (12,)
    assert model.labels_.shape == (X.shape[0],)


def test_cluster_scalar_does_not_require_clusterer_sample_weight():
    X, _ = make_blobs(n_samples=60, centers=3, n_features=2, random_state=0)
    model = ClusterScalar(
        clusterer=_RecordingClustererNoWeights(),
        downsampler=RandomDownsampler(n_samples=12, random_state=0),
        upsampler=VoronoiUpsampler(),
    )

    model.fit(X)

    assert model.labels_.shape == (X.shape[0],)


def test_cluster_scalar_inherited_fit_predict_returns_fitted_labels():
    X, _ = make_blobs(n_samples=80, centers=3, n_features=2, random_state=0)
    model = ClusterScalar(
        clusterer=_RecordingClustererNoWeights(),
        downsampler=RandomDownsampler(n_samples=15, random_state=0),
        upsampler=VoronoiUpsampler(),
    )

    labels = model.fit_predict(X)

    assert labels.shape == (X.shape[0],)
    assert np.array_equal(labels, model.labels_)
