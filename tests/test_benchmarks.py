"""
Performance benchmark suite for scalar.

Run benchmarks only::

    pytest tests/test_benchmarks.py --benchmark-only -v

Compare against a saved baseline::

    pytest tests/test_benchmarks.py --benchmark-compare=<baseline.json>

Save a new baseline::

    pytest tests/test_benchmarks.py --benchmark-save=baseline

All benchmarks warm up JIT-compiled code on a small dataset before the timed
run, so numba compilation overhead is excluded from reported statistics.
The ``benchmark.pedantic`` call with ``warmup_rounds=1`` ensures at least one
untimed warm-up pass is executed; additional warm-up is done manually for the
first JIT specialisation that pynndescent triggers.
"""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

try:
    from sklearn.cluster import HDBSCAN
except ImportError:
    HDBSCAN = None

from scalar.core import ClusterScalar
from scalar.downsampling import (
    FarthestPointDownsampler,
    GridDownsampler,
    KMeansDownsampler,
    LightweightCoresetDownsampler,
    RandomDownsampler,
)
from scalar.upsampling import (
    KNNUpsampler,
    LabelPropagationUpsampler,
    VoronoiUpsampler,
)

# Benchmarks are useful, but they are not correctness tests.
# Normal `pytest` runs skip this module via pyproject's `-m not benchmark`.
pytestmark = pytest.mark.benchmark

# ---------------------------------------------------------------------------
# Shared fixtures & helpers
# ---------------------------------------------------------------------------

_WARMUP_DONE: set = set()


def _warmup_fps(metric: str) -> None:
    """Trigger numba JIT compilation for a given FPS metric once per session."""
    if f"fps_{metric}" in _WARMUP_DONE:
        return
    X_warm = np.random.default_rng(0).standard_normal((200, 10)).astype(np.float64)
    if metric == "cosine":
        X_warm = np.abs(X_warm) + 0.1
    FarthestPointDownsampler(
        n_samples=20, metric=metric, random_state=0
    ).fit_downsample(X_warm)
    _WARMUP_DONE.add(f"fps_{metric}")


def _warmup_upsampler(cls, **kwargs) -> None:
    key = cls.__name__
    if key in _WARMUP_DONE:
        return
    X_s, _, ctx = KMeansDownsampler(n_clusters=20, random_state=0).fit_downsample(
        np.random.default_rng(1).standard_normal((200, 5))
    )
    from sklearn.cluster import KMeans as _KM

    labels = _KM(n_clusters=3, n_init="auto", random_state=0).fit_predict(X_s)
    cls(**kwargs).upsample(
        np.random.default_rng(1).standard_normal((200, 5)), X_s, labels, ctx
    )
    _WARMUP_DONE.add(key)


@pytest.fixture(scope="module")
def blobs_5k():
    return make_blobs(n_samples=5_000, n_features=20, centers=6, random_state=42)


@pytest.fixture(scope="module")
def blobs_20k():
    return make_blobs(n_samples=20_000, n_features=20, centers=8, random_state=42)


@pytest.fixture(scope="module")
def blobs_50k():
    return make_blobs(n_samples=50_000, n_features=20, centers=10, random_state=42)


# ---------------------------------------------------------------------------
# Downsampler benchmarks
# ---------------------------------------------------------------------------


def test_bench_fps_euclidean(benchmark, blobs_5k):
    """FarthestPointDownsampler (euclidean) on 5 k × 20 d data."""
    X, _ = blobs_5k
    _warmup_fps("euclidean")
    ds = FarthestPointDownsampler(n_samples=500, metric="euclidean", random_state=0)
    benchmark.pedantic(ds.fit_downsample, args=(X,), rounds=10, warmup_rounds=1)


def test_bench_fps_cosine(benchmark, blobs_5k):
    """FarthestPointDownsampler (cosine / pynndescent JIT) on 5 k × 20 d data."""
    X, _ = blobs_5k
    X_pos = np.abs(X) + 0.1
    _warmup_fps("cosine")
    ds = FarthestPointDownsampler(n_samples=500, metric="cosine", random_state=0)
    benchmark.pedantic(ds.fit_downsample, args=(X_pos,), rounds=10, warmup_rounds=1)


def test_bench_fps_manhattan(benchmark, blobs_5k):
    """FarthestPointDownsampler (manhattan / pynndescent JIT) on 5 k × 20 d data."""
    X, _ = blobs_5k
    _warmup_fps("manhattan")
    ds = FarthestPointDownsampler(n_samples=500, metric="manhattan", random_state=0)
    benchmark.pedantic(ds.fit_downsample, args=(X,), rounds=10, warmup_rounds=1)


def test_bench_kmeans_downsampler_20k(benchmark, blobs_20k):
    """KMeansDownsampler on 20 k points."""
    X, _ = blobs_20k
    ds = KMeansDownsampler(n_clusters=500, random_state=0)
    benchmark.pedantic(ds.fit_downsample, args=(X,), rounds=5, warmup_rounds=1)


def test_bench_random_downsampler_20k(benchmark, blobs_20k):
    """RandomDownsampler on 20 k points (baseline — should be nearly instant)."""
    X, _ = blobs_20k
    ds = RandomDownsampler(n_samples=500, random_state=0)
    benchmark.pedantic(ds.fit_downsample, args=(X,), rounds=20, warmup_rounds=1)


def test_bench_coreset_downsampler_20k(benchmark, blobs_20k):
    """LightweightCoresetDownsampler on 20 k points."""
    X, _ = blobs_20k
    ds = LightweightCoresetDownsampler(n_samples=500, random_state=0)
    benchmark.pedantic(ds.fit_downsample, args=(X,), rounds=5, warmup_rounds=1)


def test_bench_grid_downsampler_20k(benchmark, blobs_20k):
    """GridDownsampler (centroid) on 20 k points."""
    X, _ = blobs_20k
    ds = GridDownsampler(n_samples=500, method="centroid")
    benchmark.pedantic(ds.fit_downsample, args=(X,), rounds=10, warmup_rounds=1)


# ---------------------------------------------------------------------------
# Upsampler benchmarks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sampling_setup_20k(blobs_20k):
    X, _ = blobs_20k
    ds = KMeansDownsampler(n_clusters=500, random_state=0)
    X_s, weights, ctx = ds.fit_downsample(X)
    km = KMeans(n_clusters=8, n_init="auto", random_state=0)
    labels = km.fit_predict(X_s)
    return X, X_s, labels, ctx


def test_bench_voronoi_upsampler_20k(benchmark, sampling_setup_20k):
    """VoronoiUpsampler (fast-path) on 20 k → 500 reps."""
    X, X_s, labels, ctx = sampling_setup_20k
    us = VoronoiUpsampler()
    benchmark.pedantic(
        us.upsample,
        args=(X, X_s, labels, ctx),
        kwargs={"transductive": True},
        rounds=20,
        warmup_rounds=1,
    )


def test_bench_knn_upsampler_20k(benchmark, sampling_setup_20k):
    """KNNUpsampler (k=5) on 20 k → 500 reps."""
    X, X_s, labels, ctx = sampling_setup_20k
    _warmup_upsampler(KNNUpsampler, n_neighbors=5)
    us = KNNUpsampler(n_neighbors=5)
    benchmark.pedantic(
        us.upsample, args=(X, X_s, labels, ctx), rounds=10, warmup_rounds=1
    )


def test_bench_approx_knn_upsampler_20k(benchmark, sampling_setup_20k):
    """ApproximateKNNUpsampler (pynndescent, k=15) on 20 k → 500 reps."""
    X, X_s, labels, ctx = sampling_setup_20k
    _warmup_upsampler(LabelPropagationUpsampler, n_neighbors=15)
    us = LabelPropagationUpsampler(n_neighbors=15)
    benchmark.pedantic(
        us.upsample, args=(X, X_s, labels, ctx), rounds=10, warmup_rounds=1
    )


# ---------------------------------------------------------------------------
# End-to-end pipeline benchmarks (scalar vs vanilla KMeans)
# ---------------------------------------------------------------------------


def _run_vanilla_kmeans(X, k):
    km = KMeans(n_clusters=k, n_init="auto", random_state=0)
    km.fit(X)
    return km.labels_


def _run_scalar_pipeline(X, k, n_rep=500):
    model = ClusterScalar(
        clusterer=KMeans(n_clusters=k, n_init="auto", random_state=0),
        downsampler=KMeansDownsampler(n_clusters=n_rep, random_state=0),
        upsampler=VoronoiUpsampler(),
    )
    model.fit(X)
    return model.labels_


def test_bench_pipeline_scalar_vs_vanilla_20k(benchmark, blobs_20k):
    """Full scalar pipeline on 20 k points (KMeans → 500 reps → Voronoi)."""
    X, _ = blobs_20k
    # warm up vanilla sklearn so JIT isn't penalising either side
    _run_scalar_pipeline(X[:1000], k=8, n_rep=50)
    benchmark.pedantic(
        _run_scalar_pipeline,
        args=(X, 8),
        kwargs={"n_rep": 500},
        rounds=5,
        warmup_rounds=1,
    )


def test_bench_vanilla_kmeans_20k(benchmark, blobs_20k):
    """Vanilla sklearn KMeans on 20 k points (baseline for comparison)."""
    X, _ = blobs_20k
    benchmark.pedantic(_run_vanilla_kmeans, args=(X, 8), rounds=5, warmup_rounds=1)


def test_bench_pipeline_scalar_vs_vanilla_50k(benchmark, blobs_50k):
    """Full scalar pipeline on 50 k points (KMeans → 1 k reps → Voronoi)."""
    X, _ = blobs_50k
    _run_scalar_pipeline(X[:2000], k=10, n_rep=100)
    benchmark.pedantic(
        _run_scalar_pipeline,
        args=(X, 10),
        kwargs={"n_rep": 1_000},
        rounds=3,
        warmup_rounds=1,
    )


def test_bench_vanilla_kmeans_50k(benchmark, blobs_50k):
    """Vanilla sklearn KMeans on 50 k points (baseline for comparison)."""
    X, _ = blobs_50k
    benchmark.pedantic(_run_vanilla_kmeans, args=(X, 10), rounds=3, warmup_rounds=1)


# ---------------------------------------------------------------------------
# Regression-guard: quality and reasonable overhead checks
# ---------------------------------------------------------------------------


def test_scalar_overhead_vs_vanilla_20k(blobs_20k):
    """
    Scalar overhead must be within 10× of vanilla KMeans at 20 k points.

    Note: scalar's *speed advantage* over KMeans appears at larger scales
    (~100 k+) and with expensive clusterers (HDBSCAN, spectral, …) where the
    O(n²) clusterer applied to n_rep ≪ n representatives gives the main gain.
    This test guards against catastrophic overhead regressions only.
    """
    import time

    X, _ = blobs_20k
    k = 8
    n_rep = 500

    # warm up
    _run_scalar_pipeline(X[:1000], k=k, n_rep=50)

    def _median_time(fn, *args, n=3, **kwargs):
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn(*args, **kwargs)
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    vanilla_t = _median_time(_run_vanilla_kmeans, X, k)
    scalar_t = _median_time(_run_scalar_pipeline, X, k, n_rep=n_rep)

    # Scalar must not be more than 10× slower than vanilla at 20k.
    # (Real speedup emerges at 100k+ and with expensive clusterers.)
    assert scalar_t < vanilla_t * 10.0, (
        f"Scalar ({scalar_t:.2f}s) is more than 10× slower than vanilla KMeans "
        f"({vanilla_t:.2f}s) at 20k — possible catastrophic regression."
    )


@pytest.mark.skipif(HDBSCAN is None, reason="HDBSCAN requires scikit-learn>=1.3")
def test_scalar_hdbscan_not_catastrophically_slower_than_vanilla_10k():
    """
    Scalar+HDBSCAN should not have catastrophic overhead on a small smoke problem.

    This is not a reliable speedup test. The speedup crossover depends on
    dataset size, geometry, HDBSCAN implementation details, hardware, BLAS
    threading, and current machine load. Real speed comparisons belong in
    benchmark reports, not in correctness tests.
    """
    import time

    X, _ = make_blobs(n_samples=10_000, n_features=10, centers=5, random_state=0)

    def _vanilla_hdbscan(X):
        clf = HDBSCAN(min_samples=5, min_cluster_size=20)
        clf.fit(X)
        return clf.labels_

    def _scalar_hdbscan(X, n_rep=300):
        model = ClusterScalar(
            clusterer=HDBSCAN(min_samples=5, min_cluster_size=20),
            downsampler=KMeansDownsampler(n_clusters=n_rep, random_state=0),
            upsampler=VoronoiUpsampler(),
        )
        model.fit(X)
        return model.labels_

    # warm up
    _scalar_hdbscan(X[:500], n_rep=50)

    def _median_time(fn, *args, n=3, **kwargs):
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            labels = fn(*args, **kwargs)
            times.append(time.perf_counter() - t0)
            assert labels.shape == (args[0].shape[0],)
        return float(np.median(times))

    vanilla_t = _median_time(_vanilla_hdbscan, X)
    scalar_t = _median_time(_scalar_hdbscan, X, n_rep=300)

    assert scalar_t < max(2.0, vanilla_t * 5.0), (
        f"Scalar HDBSCAN ({scalar_t:.2f}s) has unexpectedly high overhead "
        f"relative to vanilla HDBSCAN ({vanilla_t:.2f}s) on 10k points."
    )


def test_scalar_quality_vs_vanilla_20k(blobs_20k):
    """
    Scalar pipeline must produce ARI within 5 pp of vanilla KMeans on 20 k blobs.

    This guards against quality regressions introduced by new components.
    """
    X, y_true = blobs_20k
    k = 8

    vanilla_labels = _run_vanilla_kmeans(X, k)
    scalar_labels = _run_scalar_pipeline(X, k, n_rep=500)

    ari_vanilla = adjusted_rand_score(y_true, vanilla_labels)
    ari_scalar = adjusted_rand_score(y_true, scalar_labels)

    assert (
        ari_scalar >= ari_vanilla - 0.05
    ), f"Scalar ARI ({ari_scalar:.3f}) more than 0.05 below vanilla ({ari_vanilla:.3f})"
