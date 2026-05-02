import pytest
import numpy as np
from sklearn.datasets import make_blobs

from scalar.downsampling import (
    RandomDownsampler,
    KMeansDownsampler,
    SubmodularDownsampler,
    UMAPDownsampler,
    FarthestPointDownsampler,
    LightweightCoresetDownsampler,
    GridDownsampler,
)


@pytest.fixture
def data():
    X, y = make_blobs(n_samples=200, centers=3, n_features=2, random_state=42)
    return X, y


def test_random_downsampler(data):
    X, _ = data
    ds = RandomDownsampler(n_samples=50, random_state=42)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert X_sampled.shape == (50, 2)
    assert weights.shape == (50,)
    assert np.allclose(weights, 200 / 50)
    assert "indices" in context


def test_kmeans_downsampler(data):
    X, _ = data
    ds = KMeansDownsampler(n_clusters=20, random_state=42)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert X_sampled.shape == (20, 2)
    assert weights.shape == (20,)
    assert np.isclose(np.sum(weights), 200)
    # Must expose the partition mapping
    assert "original_to_representative" in context
    assert context["original_to_representative"].shape == (200,)


def test_submodular_downsampler(data):
    X, _ = data
    ds = SubmodularDownsampler(n_samples=25, random_state=42)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert X_sampled.shape == (25, 2)
    assert weights.shape == (25,)
    assert "indices" in context
    # Must expose a partition mapping for fast upsampling
    assert "original_to_representative" in context
    mapping = context["original_to_representative"]
    assert mapping.shape == (200,)
    assert mapping.min() >= 0
    assert mapping.max() < 25


def test_umap_downsampler(data):
    X, _ = data
    ds = UMAPDownsampler(n_clusters=15, n_neighbors=5, random_state=42)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert X_sampled.shape == (15, 2)
    assert weights.shape == (15,)
    assert np.isclose(np.sum(weights), 200)
    assert "umap_mapper" in context
    assert "original_to_representative" in context
    mapping = context["original_to_representative"]
    assert mapping.shape == (200,)
    assert mapping.min() >= 0
    assert mapping.max() < 15


def test_fit_transform_api(data):
    """fit() then transform() should return the same result as fit_downsample()."""
    X, _ = data
    ds = KMeansDownsampler(n_clusters=10, random_state=7)
    X_s1, w1, ctx1 = ds.fit_downsample(X)

    ds2 = KMeansDownsampler(n_clusters=10, random_state=7)
    ds2.fit(X)
    X_s2, w2, ctx2 = ds2.transform(X)

    assert X_s1.shape == X_s2.shape
    assert w1.shape == w2.shape


def test_farthest_point_downsampler(data):
    X, _ = data
    ds = FarthestPointDownsampler(n_samples=40, random_state=0)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert X_sampled.shape == (40, 2)
    assert weights.shape == (40,)
    assert np.allclose(weights, 200 / 40)
    assert "indices" in context
    assert "original_to_representative" in context
    mapping = context["original_to_representative"]
    assert mapping.shape == (200,)
    assert mapping.min() >= 0
    assert mapping.max() < 40


def test_farthest_point_downsampler_coverage(data):
    """FPS should select more geometrically spread points than random sampling."""
    X, _ = data
    fps = FarthestPointDownsampler(n_samples=20, random_state=1)
    X_fps, _, _ = fps.fit_downsample(X)
    rnd = RandomDownsampler(n_samples=20, random_state=1)
    X_rnd, _, _ = rnd.fit_downsample(X)

    # Minimum pairwise distance for FPS should be >= random (spread metric)
    def min_pairwise(Z):
        diffs = Z[:, np.newaxis, :] - Z[np.newaxis, :, :]
        dists = np.sqrt((diffs**2).sum(axis=-1))
        np.fill_diagonal(dists, np.inf)
        return dists.min()

    assert min_pairwise(X_fps) >= min_pairwise(X_rnd)


def test_lightweight_coreset_downsampler(data):
    X, _ = data
    ds = LightweightCoresetDownsampler(n_samples=30, random_state=42)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert X_sampled.shape == (30, 2)
    assert weights.shape == (30,)
    # Weights should be positive
    assert (weights >= 0).all()
    assert "indices" in context
    assert "original_to_representative" in context
    mapping = context["original_to_representative"]
    assert mapping.shape == (200,)
    assert mapping.min() >= 0
    assert mapping.max() < 30


def test_grid_downsampler_centroid(data):
    X, _ = data
    ds = GridDownsampler(n_samples=50, method="centroid", random_state=0)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert X_sampled.ndim == 2
    assert X_sampled.shape[1] == 2
    assert weights.shape[0] == X_sampled.shape[0]
    assert np.isclose(weights.sum(), 200)
    assert "original_to_representative" in context
    mapping = context["original_to_representative"]
    assert mapping.shape == (200,)
    assert mapping.max() < X_sampled.shape[0]


def test_grid_downsampler_random(data):
    X, _ = data
    ds = GridDownsampler(n_samples=50, method="random", random_state=0)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert "indices" in context
    # Representatives must be actual rows from X
    rep_indices = context["indices"]
    assert np.all(np.isin(rep_indices, np.arange(200)))


def test_grid_downsampler_medoid(data):
    X, _ = data
    ds = GridDownsampler(n_samples=50, method="medoid", random_state=0)
    X_sampled, weights, context = ds.fit_downsample(X)

    assert "indices" in context
    rep_indices = context["indices"]
    assert np.all(np.isin(rep_indices, np.arange(200)))


def test_grid_downsampler_cell_size(data):
    X, _ = data
    ds = GridDownsampler(cell_size=1.0, method="centroid")
    X_sampled, weights, context = ds.fit_downsample(X)
    assert np.isclose(weights.sum(), 200)


def test_submodular_function_param(data):
    """SubmodularDownsampler should accept any valid function name."""
    X, _ = data
    # sum_redundancy is graph-based and fast for small data
    ds = SubmodularDownsampler(
        n_samples=20, function="sum_redundancy", optimizer="two-stage", random_state=0
    )
    X_sampled, weights, context = ds.fit_downsample(X)
    assert X_sampled.shape[0] == 20
    assert "original_to_representative" in context


def test_submodular_invalid_function(data):
    X, _ = data
    ds = SubmodularDownsampler(n_samples=10, function="nonexistent_fn")
    with pytest.raises((ValueError, ImportError)):
        ds.fit_downsample(X)
