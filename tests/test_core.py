import pytest
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

from scalar.core import ClusterScalar
from scalar.downsampling import RandomDownsampler, KMeansDownsampler
from scalar.upsampling import VoronoiUpsampler, KNNUpsampler


def test_cluster_scalar_basic():
    X, _ = make_blobs(n_samples=500, centers=4, n_features=2, random_state=42)

    clusterer = KMeans(n_clusters=4, random_state=42, n_init="auto")
    downsampler = RandomDownsampler(n_samples=50, random_state=42)
    upsampler = VoronoiUpsampler()

    model = ClusterScalar(
        clusterer=clusterer, downsampler=downsampler, upsampler=upsampler
    )

    model.fit(X)

    assert hasattr(model, "labels_")
    assert model.labels_.shape == (500,)
    assert len(np.unique(model.labels_)) == 4
    assert hasattr(model, "clusterer_")
    assert hasattr(model, "downsampler_")
    assert hasattr(model, "upsampler_")


def test_cluster_scalar_predict():
    """predict() should assign labels to held-out data after fit()."""
    X, _ = make_blobs(n_samples=600, centers=4, n_features=2, random_state=0)
    X_train, X_test = X[:500], X[500:]

    model = ClusterScalar(
        clusterer=KMeans(n_clusters=4, random_state=0, n_init="auto"),
        downsampler=KMeansDownsampler(n_clusters=50, random_state=0),
        upsampler=KNNUpsampler(n_neighbors=3),
    )
    model.fit(X_train)
    labels = model.predict(X_test)

    assert labels.shape == (100,)
    # All returned labels should come from the same label set as training
    assert set(np.unique(labels)).issubset(set(np.unique(model.labels_)))


def test_predict_before_fit_raises():
    model = ClusterScalar(
        clusterer=KMeans(n_clusters=2, n_init="auto"),
        downsampler=RandomDownsampler(n_samples=10),
        upsampler=VoronoiUpsampler(),
    )
    X = np.random.default_rng(0).standard_normal((20, 2))
    with pytest.raises(Exception):
        model.predict(X)
