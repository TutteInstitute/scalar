"""
Regression tests for SCALAR's transductive vs inductive upsampling behavior.

Intended placement in the repo:
    tests/test_predict_transductive.py

These tests assume the API change where:
  - ClusterScalar.fit(...): calls upsampler.upsample(..., transductive=True)
  - ClusterScalar.predict(...): calls upsampler.upsample(..., transductive=False)
  - BaseUpsampler.supports_inductive_predict defaults to False
  - VoronoiUpsampler / KNNUpsampler / ApproximateKNNUpsampler / ClassifierUpsampler
    set supports_inductive_predict = True
  - BayesianLabelPropagationUpsampler and LabelSpreadingUpsampler are transductive-only.
"""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from scalar import (
    BayesianLabelPropagationUpsampler,
    ClusterScalar,
    KMeansDownsampler,
    LabelSpreadingUpsampler,
    RandomDownsampler,
    VoronoiUpsampler,
)
from scalar.base import BaseUpsampler


class RecordingUpsampler(BaseUpsampler):
    """Tiny test upsampler that records the transductive flag it receives."""

    supports_inductive_predict = True

    def upsample(
        self,
        X_original,
        X_sampled,
        sampled_labels,
        context_dict,
        transductive=False,
        **kwargs,
    ):
        if not hasattr(self, "transductive_calls_"):
            self.transductive_calls_ = []
        self.transductive_calls_.append(bool(transductive))
        return np.zeros(X_original.shape[0], dtype=int)


def _toy_data(n_samples=120, random_state=0):
    X, _ = make_blobs(
        n_samples=n_samples,
        centers=np.array([[-10.0, 0.0], [10.0, 0.0]]),
        cluster_std=0.45,
        random_state=random_state,
    )
    return X


def _voronoi_model():
    return ClusterScalar(
        clusterer=KMeans(n_clusters=2, n_init=10, random_state=0),
        downsampler=KMeansDownsampler(
            n_clusters=8,
            batch_size=32,
            random_state=0,
        ),
        upsampler=VoronoiUpsampler(),
    )


def test_cluster_scalar_passes_transductive_flag_to_upsampler():
    """fit should be transductive; predict should be inductive."""
    X = _toy_data(n_samples=60)
    model = ClusterScalar(
        clusterer=KMeans(n_clusters=2, n_init=10, random_state=0),
        downsampler=RandomDownsampler(n_samples=20, random_state=0),
        upsampler=RecordingUpsampler(),
    )

    model.fit(X)
    assert model.upsampler_.transductive_calls_ == [True]

    pred = model.predict(X[:5])
    assert pred.shape == (5,)
    assert model.upsampler_.transductive_calls_ == [True, False]


def test_voronoi_predict_returns_one_label_per_new_row():
    """
    Regression test for the old Voronoi fast-path bug.

    Before the transductive flag fix, this could return len(X_train) labels,
    because VoronoiUpsampler reused the training-row mapping stored in
    context_dict['original_to_representative'].
    """
    X = _toy_data(n_samples=120)
    model = _voronoi_model().fit(X)

    pred = model.predict(X[:3])

    assert pred.shape == (3,)


def test_voronoi_predict_uses_input_geometry_not_training_row_mapping():
    """
    Same-length silent-failure regression test.

    Querying the same representative point repeatedly should assign every query
    row to that representative's cluster label. Before the fix, predict could
    ignore X_query entirely and return the fitted training-row labels instead.
    """
    X = _toy_data(n_samples=120)
    model = _voronoi_model().fit(X)

    assert np.unique(model.labels_).size == 2

    # Pick a fitted representative and make a query set with the same number of
    # rows as X_train. This catches the silent case where shape checks pass.
    rep_idx = int(np.argmax(model._X_sampled_[:, 0]))
    expected_label = int(model._sampled_labels_[rep_idx])
    X_query = np.repeat(model._X_sampled_[[rep_idx]], repeats=X.shape[0], axis=0)

    pred = model.predict(X_query)

    assert pred.shape == (X.shape[0],)
    assert np.all(pred == expected_label)


@pytest.mark.parametrize(
    "upsampler",
    [
        BayesianLabelPropagationUpsampler(n_neighbors=3, n_iterations=1),
        LabelSpreadingUpsampler(n_neighbors=3, n_iter=1),
    ],
)
def test_transductive_only_upsamplers_refuse_predict(upsampler):
    """
    Transductive graph/spreading upsamplers should not be exposed as inductive
    predictors until they have explicit prediction semantics.

    This test manually supplies fitted attributes so it checks ClusterScalar's
    predict gate without needing optional graph dependencies to run fit().
    """
    model = ClusterScalar(
        clusterer=KMeans(n_clusters=2, n_init=10, random_state=0),
        downsampler=KMeansDownsampler(n_clusters=2, random_state=0),
        upsampler=upsampler,
    )
    model.upsampler_ = upsampler
    model._X_sampled_ = np.array([[-1.0, 0.0], [1.0, 0.0]])
    model._sampled_labels_ = np.array([0, 1], dtype=int)
    model._context_dict_ = {"original_to_representative": np.array([0, 1], dtype=int)}

    with pytest.raises(NotImplementedError, match="inductive|predict|new data"):
        model.predict(np.array([[0.0, 0.0]]))
