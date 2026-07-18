import importlib.util

import pytest
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.svm import SVC

from scalar.downsampling import KMeansDownsampler
PYNNDESCENT_AVAILABLE = importlib.util.find_spec("pynndescent") is not None
requires_pynndescent = pytest.mark.skipif(
    not PYNNDESCENT_AVAILABLE,
    reason="test requires pynndescent",
)


from scalar.upsampling import (
    VoronoiUpsampler,
    KNNUpsampler,
    ApproximateKNNUpsampler,
    LabelPropagationUpsampler,  # backward-compat alias
    GraphLabelPropagationUpsampler,
    BayesianLabelPropagationUpsampler,
    LabelSpreadingUpsampler,
    ClassifierUpsampler,
)


@pytest.fixture
def sampling_data():
    X, _ = make_blobs(n_samples=200, centers=3, n_features=2, random_state=42)
    ds = KMeansDownsampler(n_clusters=20, random_state=42)
    X_sampled, weights, context = ds.fit_downsample(X)
    clusterer = KMeans(n_clusters=3, random_state=42, n_init="auto")
    sampled_labels = clusterer.fit_predict(X_sampled)
    return X, X_sampled, sampled_labels, context


def test_voronoi_upsampler(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = VoronoiUpsampler()
    labels = us.upsample(X, X_sampled, sampled_labels, context)

    assert labels.shape == (200,)
    assert len(np.unique(labels)) == 3


def test_voronoi_upsampler_fast_path(sampling_data):
    """VoronoiUpsampler should use context_dict fast-path when available."""
    X, X_sampled, sampled_labels, context = sampling_data
    assert "original_to_representative" in context

    us = VoronoiUpsampler()
    labels_fast = us.upsample(
        X, X_sampled, sampled_labels, context, transductive=True
    )

    # Also run without the fast-path key to ensure results match.
    ctx_no_fast = {
        k: v for k, v in context.items() if k != "original_to_representative"
    }
    labels_slow = us.upsample(
        X, X_sampled, sampled_labels, ctx_no_fast, transductive=False
    )

    # Both paths should produce the same result for KMeans (exact partition).
    assert np.array_equal(labels_fast, labels_slow)


def test_knn_upsampler(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = KNNUpsampler(n_neighbors=3, noise_voting_weight=0.1)
    labels = us.upsample(X, X_sampled, sampled_labels, context)

    assert labels.shape == (200,)
    assert len(np.unique(labels)) == 3


def test_knn_upsampler_noise_discounting(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    noisy = sampled_labels.copy()
    noisy[0] = -1
    noisy[1] = -1

    us = KNNUpsampler(n_neighbors=3, noise_voting_weight=0.1)
    labels = us.upsample(X, X_sampled, noisy, context)
    assert labels.shape == (200,)


@requires_pynndescent
def test_approximate_knn_upsampler(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = ApproximateKNNUpsampler(n_neighbors=5, noise_voting_weight=0.1)
    labels = us.upsample(X, X_sampled, sampled_labels, context)

    assert labels.shape == (200,)
    assert len(np.unique(labels)) == 3


@requires_pynndescent
def test_label_propagation_alias(sampling_data):
    """LabelPropagationUpsampler must still work as a backward-compat alias."""
    X, X_sampled, sampled_labels, context = sampling_data
    us = LabelPropagationUpsampler(n_neighbors=5)
    labels = us.upsample(X, X_sampled, sampled_labels, context)
    assert labels.shape == (200,)


@requires_pynndescent
def test_graph_label_propagation_upsampler(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = GraphLabelPropagationUpsampler(n_neighbors=10, max_iter=3)
    labels = us.upsample(X, X_sampled, sampled_labels, context)

    assert labels.shape == (200,)
    # No unlabelled nodes should remain (-2 sentinel)
    assert -2 not in labels
    assert len(np.unique(labels)) == 3


@requires_pynndescent
def test_bayesian_label_propagation_upsampler(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = BayesianLabelPropagationUpsampler(n_neighbors=10, n_iterations=3)
    labels = us.upsample(
        X, X_sampled, sampled_labels, context, transductive=True
    )

    assert labels.shape == (200,)
    assert len(np.unique(labels)) == 3
    # Soft outputs should be stored
    assert hasattr(us, "label_probabilities_")
    assert us.label_probabilities_.shape == (200, 3)
    assert hasattr(us, "label_entropy_")
    assert us.label_entropy_.shape == (200,)
    # Probabilities should sum to ~1
    assert np.allclose(us.label_probabilities_.sum(axis=1), 1.0, atol=1e-6)


@requires_pynndescent
def test_bayesian_label_propagation_noise_handling(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    noisy = sampled_labels.copy()
    noisy[0] = -1
    us = BayesianLabelPropagationUpsampler(
        n_neighbors=5, n_iterations=2, noise_voting_weight=0.01
    )
    labels = us.upsample(
        X, X_sampled, noisy, context, transductive=True
    )
    assert labels.shape == (200,)


def test_label_spreading_upsampler(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = LabelSpreadingUpsampler(n_neighbors=10, alpha=0.8, n_iter=10)
    labels = us.upsample(
        X, X_sampled, sampled_labels, context, transductive=True
    )

    assert labels.shape == (200,)
    assert len(np.unique(labels)) == 3


def test_classifier_upsampler_default(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = ClassifierUpsampler(prediction_batch_size=37)
    labels = us.upsample(X, X_sampled, sampled_labels, context)

    assert labels.shape == (200,)
    assert len(np.unique(labels)) == 3
    assert not hasattr(us, "label_probabilities_")


def test_classifier_upsampler_probability_storage(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = ClassifierUpsampler(
        store_probabilities=True,
        prediction_batch_size=37,
    )
    labels = us.upsample(X, X_sampled, sampled_labels, context)

    assert labels.shape == (200,)
    assert us.label_probabilities_.shape == (200, 3)
    assert np.allclose(us.label_probabilities_.sum(axis=1), 1.0)


def test_classifier_upsampler_batched_matches_unbatched(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    batched = ClassifierUpsampler(prediction_batch_size=31)
    unbatched = ClassifierUpsampler(prediction_batch_size=None)

    labels_batched = batched.upsample(X, X_sampled, sampled_labels, context)
    labels_unbatched = unbatched.upsample(X, X_sampled, sampled_labels, context)

    assert np.array_equal(labels_batched, labels_unbatched)


def test_classifier_upsampler_custom_estimator(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = ClassifierUpsampler(estimator=SVC(kernel="rbf", probability=True))
    labels = us.upsample(X, X_sampled, sampled_labels, context)

    assert labels.shape == (200,)
    assert len(np.unique(labels)) == 3


def test_classifier_upsampler_noise_exclusion(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    noisy = sampled_labels.copy()
    noisy[:3] = -1
    us = ClassifierUpsampler(exclude_noise_from_fit=True)
    labels = us.upsample(X, X_sampled, noisy, context)
    assert labels.shape == (200,)


def test_voronoi_upsampler_batched_matches_unbatched(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    batched = VoronoiUpsampler(query_batch_size=31)
    unbatched = VoronoiUpsampler(query_batch_size=None)

    labels_batched = batched.upsample(X, X_sampled, sampled_labels, context)
    labels_unbatched = unbatched.upsample(X, X_sampled, sampled_labels, context)

    assert np.array_equal(labels_batched, labels_unbatched)


def test_knn_upsampler_batched_matches_unbatched(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    batched = KNNUpsampler(n_neighbors=3, query_batch_size=29)
    unbatched = KNNUpsampler(n_neighbors=3, query_batch_size=None)

    labels_batched = batched.upsample(X, X_sampled, sampled_labels, context)
    labels_unbatched = unbatched.upsample(X, X_sampled, sampled_labels, context)

    assert np.array_equal(labels_batched, labels_unbatched)


def test_knn_upsampler_rejects_nonpositive_batch_size(sampling_data):
    X, X_sampled, sampled_labels, context = sampling_data
    us = KNNUpsampler(n_neighbors=3, query_batch_size=0)

    with pytest.raises(ValueError, match="query_batch_size"):
        us.upsample(X, X_sampled, sampled_labels, context)
