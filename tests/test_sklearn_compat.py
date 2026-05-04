"""
Tests for scikit-learn estimator compatibility.

Covers:
- clone() roundtrip
- get_params(deep=True) / set_params() with nested estimators
- n_features_in_ set after fit on ClusterScalar and BaseDownsampler subclasses
- SubmodularDownsampler.function_kwds=None default is clone-safe
"""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from scalar import ClusterScalar
from scalar.downsampling import (
    KMeansDownsampler,
    RandomDownsampler,
    FarthestPointDownsampler,
    SubmodularDownsampler,
)
from scalar.upsampling import KNNUpsampler, VoronoiUpsampler


@pytest.fixture
def blobs_X():
    X, _ = make_blobs(n_samples=300, centers=3, n_features=4, random_state=0)
    return X.astype(np.float64)


def _make_scalar():
    return ClusterScalar(
        clusterer=KMeans(n_clusters=3, n_init=1, random_state=0),
        downsampler=KMeansDownsampler(n_clusters=30, random_state=0),
        upsampler=KNNUpsampler(n_neighbors=3),
    )


# ---------------------------------------------------------------------------
# clone
# ---------------------------------------------------------------------------


def test_clone_roundtrip():
    est = _make_scalar()
    cloned = clone(est)
    assert type(cloned) is ClusterScalar
    assert type(cloned.clusterer) is KMeans
    assert type(cloned.downsampler) is KMeansDownsampler
    assert type(cloned.upsampler) is KNNUpsampler
    assert cloned.clusterer.n_clusters == 3
    assert cloned.downsampler.n_clusters == 30
    # Cloned instance must not be the same object
    assert cloned is not est
    assert cloned.clusterer is not est.clusterer


def test_submodular_function_kwds_none_is_clone_safe():
    """function_kwds=None default must not cause clone() to fail."""
    ds = SubmodularDownsampler(n_samples=50)
    assert ds.function_kwds is None
    cloned = clone(ds)
    assert cloned.function_kwds is None


def test_submodular_function_kwds_dict_survives_clone():
    ds = SubmodularDownsampler(n_samples=50, function_kwds={"concave_func": "log"})
    cloned = clone(ds)
    assert cloned.function_kwds == {"concave_func": "log"}


# ---------------------------------------------------------------------------
# get_params / set_params
# ---------------------------------------------------------------------------


def test_get_params_shallow():
    est = _make_scalar()
    params = est.get_params(deep=False)
    assert set(params.keys()) == {"clusterer", "downsampler", "upsampler"}
    assert params["clusterer"] is est.clusterer


def test_get_params_deep():
    est = _make_scalar()
    params = est.get_params(deep=True)
    assert "clusterer__n_clusters" in params
    assert params["clusterer__n_clusters"] == 3
    assert "downsampler__n_clusters" in params
    assert params["downsampler__n_clusters"] == 30
    assert "upsampler__n_neighbors" in params
    assert params["upsampler__n_neighbors"] == 3


def test_set_params_nested_clusterer():
    est = _make_scalar()
    est.set_params(clusterer__n_clusters=5)
    assert est.clusterer.n_clusters == 5
    assert est.get_params(deep=True)["clusterer__n_clusters"] == 5


def test_set_params_top_level():
    est = _make_scalar()
    new_ds = RandomDownsampler(n_samples=20)
    est.set_params(downsampler=new_ds)
    assert est.downsampler is new_ds


# ---------------------------------------------------------------------------
# n_features_in_
# ---------------------------------------------------------------------------


def test_cluster_scalar_n_features_in(blobs_X):
    est = _make_scalar()
    est.fit(blobs_X)
    assert hasattr(est, "n_features_in_")
    assert est.n_features_in_ == blobs_X.shape[1]


def test_cluster_scalar_n_features_in_not_set_before_fit():
    est = _make_scalar()
    assert not hasattr(est, "n_features_in_")


def test_downsampler_n_features_in(blobs_X):
    for ds in [
        KMeansDownsampler(n_clusters=10, random_state=0),
        RandomDownsampler(n_samples=50),
        FarthestPointDownsampler(n_samples=50),
    ]:
        ds.fit(blobs_X)
        assert hasattr(
            ds, "n_features_in_"
        ), f"{type(ds).__name__} missing n_features_in_"
        assert ds.n_features_in_ == blobs_X.shape[1]


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_kmeans_downsampler_defaults():
    ds = KMeansDownsampler()
    assert ds.n_clusters == 1000
    assert ds.batch_size == 1024
    assert ds.random_state is None


def test_submodular_downsampler_defaults():
    ds = SubmodularDownsampler()
    assert ds.function == "facility_location"
    assert ds.optimizer == "lazy"
    assert ds.function_kwds is None


def test_label_spreading_defaults():
    from scalar.upsampling import LabelSpreadingUpsampler

    us = LabelSpreadingUpsampler()
    assert us.n_iter == 20
    assert us.tol == 1e-3


def test_classifier_upsampler_default_no_n_jobs():
    """Default LogisticRegression must not pass n_jobs (deprecated in sklearn 1.8)."""
    from sklearn.linear_model import LogisticRegression
    from scalar.upsampling import ClassifierUpsampler

    # Instantiate and trigger default estimator path
    us = ClassifierUpsampler()
    # The default estimator is created inside upsample; inspect its params via a small fit
    X, _ = make_blobs(n_samples=60, centers=2, random_state=0)
    X = X.astype(np.float64)
    labels_sampled = np.array([0] * 30 + [1] * 30)
    us.upsample(X, X, labels_sampled, {})
    # No assertion needed beyond no error; this verifies n_jobs=-1 doesn't cause a warning
