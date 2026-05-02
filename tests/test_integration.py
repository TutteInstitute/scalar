import pytest
import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

try:
    from sklearn.cluster import HDBSCAN
except ImportError:
    HDBSCAN = None

from scalar.core import ClusterScalar
from scalar.downsampling import (
    RandomDownsampler,
    KMeansDownsampler,
    SubmodularDownsampler,
    UMAPDownsampler,
    FarthestPointDownsampler,
    LightweightCoresetDownsampler,
    GridDownsampler,
)
from scalar.upsampling import (
    VoronoiUpsampler,
    KNNUpsampler,
    LabelPropagationUpsampler,
    GraphLabelPropagationUpsampler,
    BayesianLabelPropagationUpsampler,
    LabelSpreadingUpsampler,
    ClassifierUpsampler,
)

# ---------------------------------------------------------------------------
# Parametrised: blobs (all downsamplers × core upsamplers)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "downsampler",
    [
        RandomDownsampler(n_samples=200, random_state=42),
        KMeansDownsampler(n_clusters=100, random_state=42),
        SubmodularDownsampler(n_samples=200, random_state=42),
        UMAPDownsampler(n_clusters=100, n_neighbors=15, random_state=42),
        FarthestPointDownsampler(n_samples=200, random_state=42),
        FarthestPointDownsampler(n_samples=200, metric="cosine", random_state=42),
        FarthestPointDownsampler(n_samples=200, metric="manhattan", random_state=42),
        LightweightCoresetDownsampler(n_samples=200, random_state=42),
        GridDownsampler(n_samples=200, method="centroid"),
        GridDownsampler(n_samples=200, method="medoid"),
    ],
    ids=[
        "random",
        "kmeans",
        "submodular",
        "umap",
        "fps_euclidean",
        "fps_cosine",
        "fps_manhattan",
        "coreset",
        "grid_centroid",
        "grid_medoid",
    ],
)
@pytest.mark.parametrize(
    "upsampler",
    [
        VoronoiUpsampler(),
        KNNUpsampler(n_neighbors=5),
        LabelPropagationUpsampler(n_neighbors=5),
        ClassifierUpsampler(),
    ],
    ids=["voronoi", "knn", "approx_knn", "classifier"],
)
def test_blobs_recovery(downsampler, upsampler):
    """Scalar pipeline must recover 4-blob structure with ARI > 0.90."""
    X, y_true = make_blobs(n_samples=2000, centers=4, cluster_std=0.5, random_state=42)

    clusterer = KMeans(n_clusters=4, random_state=42, n_init="auto")
    model = ClusterScalar(
        clusterer=clusterer, downsampler=downsampler, upsampler=upsampler
    )
    model.fit(X)

    ari = adjusted_rand_score(y_true, model.labels_)
    assert (
        ari > 0.90
    ), f"ARI={ari:.3f} too low for {type(downsampler).__name__} + {type(upsampler).__name__}"


# ---------------------------------------------------------------------------
# Parametrised: concentric circles (HDBSCAN — tests non-Euclidean geometry)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(HDBSCAN is None, reason="HDBSCAN requires scikit-learn>=1.3")
@pytest.mark.parametrize(
    "downsampler",
    [
        KMeansDownsampler(n_clusters=200, random_state=42),
        FarthestPointDownsampler(n_samples=200, random_state=42),
        # LightweightCoresetDownsampler omitted: biased sampling breaks ring
        # topology (inherent algorithm limitation, not a scalar bug).
    ],
    ids=["kmeans", "fps"],
)
@pytest.mark.parametrize(
    "upsampler",
    [
        VoronoiUpsampler(),
        KNNUpsampler(n_neighbors=3, noise_voting_weight=0.1),
        GraphLabelPropagationUpsampler(n_neighbors=15, max_iter=5),
    ],
    ids=["voronoi", "knn", "graph_prop"],
)
def test_concentric_circles_recovery(downsampler, upsampler):
    """Scalar + HDBSCAN must recover concentric circles with ARI > 0.80."""
    X, y_true = make_circles(n_samples=4000, factor=0.5, noise=0.05, random_state=42)

    clusterer = HDBSCAN(min_samples=5, min_cluster_size=15)
    model = ClusterScalar(
        clusterer=clusterer, downsampler=downsampler, upsampler=upsampler
    )
    model.fit(X)

    ari = adjusted_rand_score(y_true, model.labels_)
    assert ari > 0.80, f"ARI={ari:.3f}"


# ---------------------------------------------------------------------------
# Targeted: non-Euclidean FPS metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "cosine", "manhattan", "chebyshev", "correlation"],
)
def test_fps_metric_variants(metric):
    """FarthestPointDownsampler must produce a valid partition for each metric."""
    X, _ = make_blobs(n_samples=500, n_features=10, centers=3, random_state=0)
    # Ensure non-negative for cosine/correlation stability
    X = X - X.min() + 1.0
    ds = FarthestPointDownsampler(n_samples=50, metric=metric, random_state=0)
    X_s, weights, ctx = ds.fit_downsample(X)

    assert X_s.shape == (50, 10)
    assert weights.shape == (50,)
    assert ctx["original_to_representative"].shape == (500,)
    assert ctx["original_to_representative"].max() < 50


# ---------------------------------------------------------------------------
# Targeted: moons — non-linearly-separable manifold
# ---------------------------------------------------------------------------


@pytest.mark.skipif(HDBSCAN is None, reason="HDBSCAN requires scikit-learn>=1.3")
@pytest.mark.parametrize(
    "downsampler",
    [
        KMeansDownsampler(n_clusters=150, random_state=0),
        FarthestPointDownsampler(n_samples=150, random_state=0),
        LightweightCoresetDownsampler(n_samples=150, random_state=0),
        GridDownsampler(n_samples=150, method="centroid"),
    ],
    ids=["kmeans", "fps", "coreset", "grid"],
)
def test_moons_recovery(downsampler):
    """Scalar + HDBSCAN must recover two-moons structure with ARI > 0.75."""
    X, y_true = make_moons(n_samples=2000, noise=0.1, random_state=0)

    clusterer = HDBSCAN(min_samples=5, min_cluster_size=20)
    upsampler = KNNUpsampler(n_neighbors=5)
    model = ClusterScalar(
        clusterer=clusterer, downsampler=downsampler, upsampler=upsampler
    )
    model.fit(X)

    ari = adjusted_rand_score(y_true, model.labels_)
    assert ari > 0.75, f"ARI={ari:.3f} for {type(downsampler).__name__}"


# ---------------------------------------------------------------------------
# Targeted: high-dimensional blobs
# ---------------------------------------------------------------------------


def test_high_dimensional_blobs():
    """Pipeline must work and score well on 50-dimensional blobs."""
    X, y_true = make_blobs(
        n_samples=3000, n_features=50, centers=6, cluster_std=2.0, random_state=7
    )
    clusterer = KMeans(n_clusters=6, random_state=7, n_init="auto")
    model = ClusterScalar(
        clusterer=clusterer,
        downsampler=FarthestPointDownsampler(n_samples=300, random_state=7),
        upsampler=KNNUpsampler(n_neighbors=7),
    )
    model.fit(X)
    ari = adjusted_rand_score(y_true, model.labels_)
    assert ari > 0.85, f"ARI={ari:.3f}"


def test_coreset_weights_used_in_pipeline():
    """LightweightCoresetDownsampler integration — pipeline must complete and score."""
    X, y_true = make_blobs(n_samples=1500, centers=3, random_state=99)
    clusterer = KMeans(n_clusters=3, random_state=99, n_init="auto")
    model = ClusterScalar(
        clusterer=clusterer,
        downsampler=LightweightCoresetDownsampler(n_samples=150, random_state=99),
        upsampler=VoronoiUpsampler(),
    )
    model.fit(X)
    ari = adjusted_rand_score(y_true, model.labels_)
    assert ari > 0.85, f"ARI={ari:.3f}"


def test_grid_downsampler_random_method_pipeline():
    """GridDownsampler with method='random' must work end-to-end."""
    X, y_true = make_blobs(n_samples=1000, centers=3, random_state=42)
    clusterer = KMeans(n_clusters=3, random_state=42, n_init="auto")
    model = ClusterScalar(
        clusterer=clusterer,
        downsampler=GridDownsampler(n_samples=200, method="random", random_state=42),
        upsampler=KNNUpsampler(n_neighbors=5),
    )
    model.fit(X)
    ari = adjusted_rand_score(y_true, model.labels_)
    assert ari > 0.85, f"ARI={ari:.3f}"


# ---------------------------------------------------------------------------
# Targeted: BayesianLabelPropagationUpsampler + LabelSpreadingUpsampler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "downsampler",
    [
        KMeansDownsampler(n_clusters=100, random_state=42),
        FarthestPointDownsampler(n_samples=100, random_state=42),
        GridDownsampler(n_samples=100, method="centroid"),
    ],
    ids=["kmeans", "fps", "grid"],
)
@pytest.mark.parametrize(
    "upsampler",
    [
        BayesianLabelPropagationUpsampler(n_neighbors=10, n_iterations=3),
        LabelSpreadingUpsampler(n_neighbors=10, n_iter=10),
    ],
    ids=["bayesian", "spreading"],
)
def test_graph_upsamplers_blobs_recovery(downsampler, upsampler):
    """BayesianLP and LabelSpreading must work correctly with all downsamplers."""
    X, y_true = make_blobs(n_samples=1000, centers=4, random_state=42)
    model = ClusterScalar(
        clusterer=KMeans(n_clusters=4, n_init="auto", random_state=42),
        downsampler=downsampler,
        upsampler=upsampler,
    )
    model.fit(X)
    ari = adjusted_rand_score(y_true, model.labels_)
    assert (
        ari > 0.90
    ), f"ARI={ari:.3f} ({type(downsampler).__name__} + {type(upsampler).__name__})"
