import numpy as np
from sklearn.utils import check_random_state
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors

try:
    from apricot import (
        FeatureBasedSelection as _FeatureBasedSelection,
        MaxCoverageSelection as _MaxCoverageSelection,
        FacilityLocationSelection as _FacilityLocationSelection,
        GraphCutSelection as _GraphCutSelection,
        SumRedundancySelection as _SumRedundancySelection,
        SaturatedCoverageSelection as _SaturatedCoverageSelection,
    )

    _APRICOT_SELECTOR_MAP = {
        "feature_based": _FeatureBasedSelection,
        "max_coverage": _MaxCoverageSelection,
        "facility_location": _FacilityLocationSelection,
        "graph_cut": _GraphCutSelection,
        "sum_redundancy": _SumRedundancySelection,
        "saturated_coverage": _SaturatedCoverageSelection,
    }
    _APRICOT_AVAILABLE = True
except ImportError:
    _APRICOT_AVAILABLE = False
    _APRICOT_SELECTOR_MAP = {}

_GRAPH_BASED_FUNCTIONS = frozenset(
    {"facility_location", "graph_cut", "sum_redundancy", "saturated_coverage"}
)

try:
    import umap
except ImportError:
    umap = None

try:
    import pynndescent as _pynndescent
    from pynndescent.distances import named_distances as _PYN_NAMED_DISTS
except ImportError:  # pragma: no cover
    _pynndescent = None
    _PYN_NAMED_DISTS = {}

from .base import BaseDownsampler
from .utils import (
    farthest_point_sampling as _fps_numba,
    _farthest_point_sampling_numpy as _fps_numpy,
)


class RandomDownsampler(BaseDownsampler):
    """
    Random downsampling by uniform subsampling.
    """

    def __init__(self, n_samples=1000, random_state=None):
        self.n_samples = n_samples
        self.random_state = random_state

    def fit_downsample(self, X, y=None, **kwargs):
        random_state = check_random_state(self.random_state)
        n_total_samples = X.shape[0]

        n_to_sample = min(self.n_samples, n_total_samples)

        indices = random_state.choice(n_total_samples, size=n_to_sample, replace=False)
        X_sampled = X[indices]

        # In uniform random sampling, each sampled point roughly represents (N/n) original points
        weight_val = n_total_samples / n_to_sample
        weights = np.full(n_to_sample, weight_val)

        context_dict = {"indices": indices}

        return X_sampled, weights, context_dict


class KMeansDownsampler(BaseDownsampler):
    """
    Downsamples by generating cluster centroids using MiniBatchKMeans.
    """

    def __init__(self, n_clusters=1000, batch_size=1024, random_state=None):
        self.n_clusters = n_clusters
        self.batch_size = batch_size
        self.random_state = random_state

    def fit_downsample(self, X, y=None, **kwargs):
        n_total_samples = X.shape[0]
        n_clusters = min(self.n_clusters, n_total_samples)

        batch_size = max(
            self.batch_size, n_clusters * 4, min(n_total_samples // 4, 65536)
        )
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=batch_size,
            random_state=self.random_state,
            n_init=1,
            init="random",
            reassignment_ratio=0.0,
        )

        labels = kmeans.fit_predict(X)
        X_sampled = kmeans.cluster_centers_

        # Weights are the sizes of each kmeans cluster
        weights = np.bincount(labels, minlength=n_clusters).astype(float)

        context_dict = {
            "kmeans_labels": labels,
            "original_to_representative": labels,
        }

        return X_sampled, weights, context_dict


class SubmodularDownsampler(BaseDownsampler):
    """
    Downsamples via submodular function maximisation using apricot-select.

    Supports all six apricot selection functions via the ``function``
    parameter.  The default (``"facility_location"``) is backward-compatible
    with the previous single-function implementation.

    Parameters
    ----------
    n_samples : int, default 1000
        Number of representative points to select.
    function : str or apricot selector instance, default ``"facility_location"``
        Which submodular function to use.  Valid string values:
        ``"facility_location"``, ``"feature_based"``, ``"max_coverage"``,
        ``"graph_cut"``, ``"sum_redundancy"``, ``"saturated_coverage"``.
        Pass a pre-constructed apricot selector instance to bypass the
        string dispatch entirely.
    metric : str, default ``"euclidean"``
        Distance metric forwarded to graph-based functions
        (``facility_location``, ``graph_cut``, ``sum_redundancy``,
        ``saturated_coverage``).  Ignored for feature-based functions.
    optimizer : str, default ``"two-stage"``
        apricot optimizer to use when constructing the selector.
    function_kwds : dict or None, default None
        Extra keyword arguments forwarded to the apricot selector constructor.
        Examples: ``{"concave_func": "log"}`` for ``"feature_based"``;
        ``{"n_neighbors": 50}`` for sparse graph-based variants.
    random_state : int or None, default None
        Random seed.
    """

    def __init__(
        self,
        n_samples=1000,
        function="facility_location",
        metric="euclidean",
        optimizer="lazy",
        function_kwds=None,
        random_state=None,
    ):
        self.n_samples = n_samples
        self.function = function
        self.metric = metric
        self.optimizer = optimizer
        self.function_kwds = function_kwds
        self.random_state = random_state

    def fit_downsample(self, X, y=None, **kwargs):
        if not _APRICOT_AVAILABLE:
            raise ImportError("SubmodularDownsampler requires apricot-select.")

        n_total_samples = X.shape[0]
        n_to_sample = min(self.n_samples, n_total_samples)

        # Resolve selector
        if hasattr(self.function, "fit"):
            # Pre-constructed apricot selector instance
            selector = self.function
        else:
            function_name = self.function
            if function_name not in _APRICOT_SELECTOR_MAP:
                raise ValueError(
                    f"Unknown function {function_name!r}. "
                    f"Must be one of {sorted(_APRICOT_SELECTOR_MAP)}."
                )
            selector_cls = _APRICOT_SELECTOR_MAP[function_name]
            ctor_kwargs = {
                "n_samples": n_to_sample,
                "optimizer": self.optimizer,
                "random_state": self.random_state,
            }
            if function_name in _GRAPH_BASED_FUNCTIONS:
                ctor_kwargs["metric"] = self.metric
            ctor_kwargs.update(self.function_kwds or {})
            selector = selector_cls(**ctor_kwargs)

        # Feature-based functions require non-negative input.  Shift to non-negative
        # so that standard (potentially centred) datasets work out of the box.
        # Shifting preserves pairwise distances so graph-based functions are unaffected.
        X_min = X.min(axis=0)
        X_fit = X - X_min if (X_min < 0).any() else X

        selector.fit_transform(X_fit)  # populates selector.ranking

        weights = np.full(n_to_sample, n_total_samples / n_to_sample)

        try:
            indices = np.array(selector.ranking)
        except AttributeError:
            try:
                indices = np.array(selector.ranking_)
            except AttributeError:
                indices = np.arange(n_to_sample)

        # Return representatives in the original (unshifted) coordinate space.
        X_sampled = X[indices]

        nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
        nn.fit(X_sampled)
        _, mapping = nn.kneighbors(X)
        original_to_representative = mapping.flatten()

        context_dict = {
            "indices": indices,
            "original_to_representative": original_to_representative,
        }

        return X_sampled, weights, context_dict


class UMAPDownsampler(BaseDownsampler):
    """
    Downsamples by projecting to a UMAP manifold and running MiniBatchKMeans.
    """

    def __init__(
        self,
        n_clusters=1000,
        n_neighbors=15,
        n_components=2,
        batch_size=1024,
        random_state=None,
    ):
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.batch_size = batch_size
        self.random_state = random_state

    def fit_downsample(self, X, y=None, **kwargs):
        if umap is None:
            raise ImportError("UMAPDownsampler requires umap-learn.")

        n_total_samples = X.shape[0]
        n_clusters = min(self.n_clusters, n_total_samples)

        mapper = umap.UMAP(
            n_neighbors=self.n_neighbors,
            n_components=self.n_components,
            random_state=self.random_state,
        )
        X_projected = mapper.fit_transform(X)

        batch_size = max(
            self.batch_size, n_clusters * 4, min(n_total_samples // 4, 65536)
        )
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=batch_size,
            random_state=self.random_state,
            n_init=1,
            init="random",
            reassignment_ratio=0.0,
        )
        labels = kmeans.fit_predict(X_projected)

        # Compute per-cluster means in original space using vectorised accumulation.
        counts = np.bincount(labels, minlength=n_clusters).astype(float)
        X_sampled = np.zeros((n_clusters, X.shape[1]), dtype=float)
        np.add.at(X_sampled, labels, X)
        # Avoid division by zero for empty clusters; fall back to first point.
        empty = counts == 0
        counts[empty] = 1
        X_sampled /= counts[:, np.newaxis]
        X_sampled[empty] = X[0]
        weights = np.bincount(labels, minlength=n_clusters).astype(float)
        weights[empty] = 0.0

        context_dict = {
            "umap_mapper": mapper,
            "kmeans_labels": labels,
            "original_to_representative": labels,
        }

        return X_sampled, weights, context_dict


class FarthestPointDownsampler(BaseDownsampler):
    """
    Greedy maxmin (farthest-point) downsampling.

    Iteratively selects the point farthest from the already-selected set,
    producing a maximally spread sample that covers the data geometry well.

    When numba is available the inner loop is JIT-compiled using any metric
    supplied by ``pynndescent`` (euclidean, cosine, manhattan, chebyshev,
    correlation, …).  Metrics not in pynndescent fall back to
    ``scipy.spatial.distance.cdist``.

    Parameters
    ----------
    n_samples : int, default 1000
        Number of points to select.
    metric : str, default ``"euclidean"``
        Distance metric.  Any metric in
        ``pynndescent.distances.named_distances`` (cosine, manhattan,
        chebyshev, correlation, …) gets a fully JIT-accelerated path.
    random_state : int or None, default None
        Seed for the initial random anchor point.
    """

    def __init__(self, n_samples=1000, metric="euclidean", random_state=None):
        self.n_samples = n_samples
        self.metric = metric
        self.random_state = random_state

    def fit_downsample(self, X, y=None, **kwargs):
        rng = check_random_state(self.random_state)
        n = X.shape[0]
        n_to_sample = min(self.n_samples, n)
        first_idx = int(rng.randint(0, n))
        X_f64 = np.asarray(X, dtype=np.float64)

        if _fps_numba is not None and self.metric in _PYN_NAMED_DISTS:
            # JIT-accelerated path for any metric pynndescent knows about.
            dist_fn = _PYN_NAMED_DISTS[self.metric]
            selected, nearest_rep = _fps_numba(X_f64, n_to_sample, first_idx, dist_fn)
        elif self.metric in ("euclidean", "l2"):
            # numba unavailable but euclidean: fast vectorised numpy path.
            selected, nearest_rep = _fps_numpy(X_f64, n_to_sample, first_idx)
        else:
            selected, nearest_rep = _fps_general_metric(
                X_f64, n_to_sample, first_idx, self.metric
            )

        X_sampled = X[selected]
        weights = np.full(n_to_sample, float(n) / n_to_sample)

        context_dict = {
            "indices": selected,
            "original_to_representative": nearest_rep,
        }
        return X_sampled, weights, context_dict


def _fps_general_metric(X, n_samples, first_idx, metric):
    """FPS fallback for non-Euclidean metrics via SciPy cdist."""
    from scipy.spatial.distance import cdist

    n = X.shape[0]
    selected = np.empty(n_samples, dtype=np.int64)
    nearest_rep = np.zeros(n, dtype=np.int64)

    selected[0] = first_idx
    d_min = cdist(X, X[[first_idx]], metric=metric).flatten()
    d_min[first_idx] = 0.0

    for s in range(1, n_samples):
        next_idx = int(np.argmax(d_min))
        selected[s] = next_idx
        new_d = cdist(X, X[[next_idx]], metric=metric).flatten()
        improved = new_d < d_min
        nearest_rep[improved] = s
        np.minimum(d_min, new_d, out=d_min)
        d_min[next_idx] = 0.0
        nearest_rep[next_idx] = s

    return selected, nearest_rep


class LightweightCoresetDownsampler(BaseDownsampler):
    """
    Lightweight coreset downsampling (Bachem et al., 2017).

    Samples uniformly at random, then reweights each representative by the
    sum of per-point sensitivity estimates of its Voronoi cell.  Points that
    are farther from the sample (harder to represent) receive higher weight,
    giving a provably good coreset for k-means and related objectives.

    Parameters
    ----------
    n_samples : int, default 1000
        Number of coreset points.
    epsilon : float, default 1.0
        Balance between uniform count weighting and distance-based weighting.
        Higher values put more emphasis on the distance term.
    metric : str, default ``"euclidean"``
        Distance metric for the 1-NN mapping.
    random_state : int or None, default None
    """

    def __init__(
        self, n_samples=1000, epsilon=1.0, metric="euclidean", random_state=None
    ):
        self.n_samples = n_samples
        self.epsilon = epsilon
        self.metric = metric
        self.random_state = random_state

    def fit_downsample(self, X, y=None, **kwargs):
        rng = check_random_state(self.random_state)
        n = X.shape[0]
        n_to_sample = min(self.n_samples, n)

        # Step 1: uniform random sample
        indices = rng.choice(n, size=n_to_sample, replace=False).astype(np.int64)
        X_sampled = X[indices]

        # Step 2: 1-NN from all points to sampled set
        if _pynndescent is not None and n_to_sample > 15:
            n_nn = min(15, n_to_sample - 1)
            index = _pynndescent.NNDescent(
                X_sampled,
                n_neighbors=n_nn,
                metric=self.metric,
                n_jobs=-1,
                random_state=self.random_state,
            )
            nn_indices, nn_distances = index.query(X, k=1)
            original_to_representative = nn_indices[:, 0].astype(np.int64)
            distances = nn_distances[:, 0]
        else:
            nn = NearestNeighbors(n_neighbors=1, metric=self.metric)
            nn.fit(X_sampled)
            raw_distances, mapping = nn.kneighbors(X)
            distances = raw_distances.flatten()
            original_to_representative = mapping.flatten()

        # Step 3: Bachem 2017 sensitivity — φ_i = 1/(2n) + d²_i / (2·D²)
        sq_distances = distances**2
        D_sq = sq_distances.sum()
        if D_sq == 0.0:
            weights = np.full(n_to_sample, float(n) / n_to_sample)
        else:
            phi = 0.5 / n + 0.5 * sq_distances / D_sq
            weights = np.zeros(n_to_sample, dtype=float)
            np.add.at(weights, original_to_representative, phi)
            weights *= float(n) / n_to_sample

        context_dict = {
            "indices": indices,
            "original_to_representative": original_to_representative,
        }
        return X_sampled, weights, context_dict


class GridDownsampler(BaseDownsampler):
    """
    Spatial grid (voxel) downsampling.

    Partitions the bounding box of ``X`` into a uniform hypercube grid of
    side ``cell_size`` and selects one representative per occupied cell.
    Automatically derives ``cell_size`` from ``n_samples`` when not given.

    Parameters
    ----------
    n_samples : int or None, default None
        Approximate target number of samples.  Used to auto-derive
        ``cell_size`` from the bounding-box volume when ``cell_size`` is
        ``None``.  At least one of ``n_samples`` / ``cell_size`` must be set.
    cell_size : float or None, default None
        Side length of each hypercube cell.  Overrides ``n_samples``.
    method : {``"centroid"``, ``"random"``, ``"medoid"``}, default ``"centroid"``
        How to pick the representative of each cell:

        * ``"centroid"`` – mean of all points in the cell (may be synthetic).
        * ``"random"`` – uniformly random actual point from the cell.
        * ``"medoid"`` – actual point closest to the cell centroid.
    random_state : int or None, default None
        Seed for ``method="random"``.
    """

    def __init__(
        self, n_samples=None, cell_size=None, method="centroid", random_state=None
    ):
        self.n_samples = n_samples
        self.cell_size = cell_size
        self.method = method
        self.random_state = random_state

    def fit_downsample(self, X, y=None, **kwargs):
        if self.n_samples is None and self.cell_size is None:
            raise ValueError("Either n_samples or cell_size must be specified.")

        rng = check_random_state(self.random_state)
        n, d = X.shape

        # Resolve cell_size
        if self.cell_size is not None:
            cell_size = float(self.cell_size)
        else:
            X_min = X.min(axis=0)
            X_max = X.max(axis=0)
            extents = X_max - X_min
            nonzero = extents[extents > 0]
            if len(nonzero) == 0:
                cell_size = 1.0
            else:
                vol = float(np.prod(nonzero))
                n_dims = len(nonzero)
                cell_size = max((vol / max(self.n_samples, 1)) ** (1.0 / n_dims), 1e-12)

        X_min = X.min(axis=0)
        cell_indices = np.floor((X - X_min) / cell_size).astype(np.int64)

        # Map multi-dim cell tuples to contiguous integer labels
        _, cell_labels = np.unique(cell_indices, axis=0, return_inverse=True)
        n_cells = int(cell_labels.max()) + 1
        cell_counts = np.bincount(cell_labels, minlength=n_cells).astype(float)

        if self.method == "centroid":
            X_sampled = np.zeros((n_cells, d), dtype=float)
            np.add.at(X_sampled, cell_labels, X)
            X_sampled /= cell_counts[:, np.newaxis]
            context_dict = {"original_to_representative": cell_labels}

        elif self.method == "random":
            perm = rng.permutation(n)
            _, first_in_cell = np.unique(cell_labels[perm], return_index=True)
            rep_indices = perm[first_in_cell].astype(np.int64)
            X_sampled = X[rep_indices]
            context_dict = {
                "indices": rep_indices,
                "original_to_representative": cell_labels,
            }

        elif self.method == "medoid":
            centroids = np.zeros((n_cells, d), dtype=float)
            np.add.at(centroids, cell_labels, X)
            centroids /= cell_counts[:, np.newaxis]
            dists = np.sum((X - centroids[cell_labels]) ** 2, axis=1)
            # Group by cell and pick argmin per group
            sort_order = np.argsort(cell_labels, kind="stable")
            sorted_dists = dists[sort_order]
            splits_lo = np.searchsorted(
                cell_labels[sort_order], np.arange(n_cells), side="left"
            )
            splits_hi = np.searchsorted(
                cell_labels[sort_order], np.arange(n_cells), side="right"
            )
            rep_indices = np.array(
                [
                    sort_order[
                        splits_lo[c]
                        + np.argmin(sorted_dists[splits_lo[c] : splits_hi[c]])
                    ]
                    for c in range(n_cells)
                ],
                dtype=np.int64,
            )
            X_sampled = X[rep_indices]
            context_dict = {
                "indices": rep_indices,
                "original_to_representative": cell_labels,
            }

        else:
            raise ValueError(
                f"Unknown method {self.method!r}. Must be 'centroid', 'random', or 'medoid'."
            )

        return X_sampled, cell_counts, context_dict
