import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array

try:
    import pynndescent
except ImportError:
    pynndescent = None

from .base import BaseUpsampler
from .utils import weighted_vote, propagate_labels, bayesian_propagate


def _batch_slices(n_samples, batch_size):
    if batch_size is None:
        yield slice(0, n_samples)
        return
    if batch_size <= 0:
        raise ValueError("query_batch_size must be positive or None")
    for start in range(0, n_samples, batch_size):
        yield slice(start, min(start + batch_size, n_samples))


class VoronoiUpsampler(BaseUpsampler):
    """
    Upsamples by assigning each original point to its nearest representative.

    If the ``context_dict`` contains ``"original_to_representative"`` (populated
    by downsamplers that maintain a hard partition, e.g. ``KMeansDownsampler``),
    the NN search is skipped entirely and the mapping is used directly.
    """
    supports_inductive_predict = True

    def __init__(self, metric="euclidean", n_jobs=None, query_batch_size=100_000):
        self.metric = metric
        self.n_jobs = n_jobs
        self.query_batch_size = query_batch_size

    def upsample(
        self,
        X_original,
        X_sampled,
        sampled_labels,
        context_dict,
        transductive=False,
        **kwargs,
    ):
        X_original = check_array(X_original, accept_sparse=False)

        # Fast-path: downsampler already provides the partition, and method not being called to predict for new data.
        if transductive and "original_to_representative" in context_dict:
            mapping = context_dict["original_to_representative"]
            if len(mapping) != X_original.shape[0]:
                raise ValueError(
                    "context_dict['original_to_representative'] has length "
                    f"{len(mapping)}, but X_original has {X_original.shape[0]} rows. "
                    "This mapping is only valid for the fitted training rows."
                )
            return sampled_labels[mapping]

        # Fallback: 1-NN search in original space. Query in batches so large
        # datasets do not require one full distance/index output array.
        nn = NearestNeighbors(n_neighbors=1, metric=self.metric, n_jobs=self.n_jobs)
        nn.fit(X_sampled)
        labels = np.empty(X_original.shape[0], dtype=int)
        for batch in _batch_slices(X_original.shape[0], self.query_batch_size):
            _, indices = nn.kneighbors(X_original[batch])
            labels[batch] = sampled_labels[indices[:, 0]]
        return labels


class KNNUpsampler(BaseUpsampler):
    """
    Upsamples via distance-weighted k-nearest neighbours voting.

    Voting is accelerated with a numba JIT inner loop (falling back to a
    pure-NumPy implementation when numba is unavailable).
    """

    supports_inductive_predict = True
    
    def __init__(
        self,
        n_neighbors=5,
        metric="euclidean",
        noise_voting_weight=0.1,
        n_jobs=None,
        query_batch_size=100_000,
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.noise_voting_weight = noise_voting_weight
        self.n_jobs = n_jobs
        self.query_batch_size = query_batch_size

    def upsample(self, X_original, X_sampled, sampled_labels, context_dict, **kwargs):
        X_original = check_array(X_original, accept_sparse=False)

        n_neighbors = min(self.n_neighbors, X_sampled.shape[0])
        nn = NearestNeighbors(
            n_neighbors=n_neighbors, metric=self.metric, n_jobs=self.n_jobs
        )
        nn.fit(X_sampled)
        label_map = np.unique(sampled_labels).astype(np.int64)
        labels = np.empty(X_original.shape[0], dtype=int)

        for batch in _batch_slices(X_original.shape[0], self.query_batch_size):
            distances, indices = nn.kneighbors(X_original[batch])
            distances = np.maximum(distances, 1e-12)
            weights = (1.0 / distances).astype(np.float64)
            neighbor_labels = sampled_labels[indices].astype(np.int64)
            labels[batch] = weighted_vote(
                neighbor_labels,
                weights,
                label_map,
                float(self.noise_voting_weight),
            ).astype(int)

        return labels


class ApproximateKNNUpsampler(BaseUpsampler):
    """
    Upsamples via approximate distance-weighted k-NN voting using pynndescent.

    This is a faster, approximate variant of ``KNNUpsampler`` suited for very
    large datasets where building an exact NN index is prohibitive.  The voting
    logic (including noise discounting) is identical to ``KNNUpsampler``.

    .. note::
        This class was previously named ``LabelPropagationUpsampler``.  An
        alias is provided for backward compatibility.
    """
    supports_inductive_predict = True

    def __init__(
        self,
        n_neighbors=15,
        metric="euclidean",
        noise_voting_weight=0.1,
        n_jobs=None,
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.noise_voting_weight = noise_voting_weight
        self.n_jobs = n_jobs if n_jobs is not None else -1

    def upsample(self, X_original, X_sampled, sampled_labels, context_dict, **kwargs):
        if pynndescent is None:
            raise ImportError("ApproximateKNNUpsampler requires pynndescent.")

        X_original = check_array(X_original, accept_sparse=False)

        index = pynndescent.NNDescent(X_sampled, metric=self.metric, n_jobs=self.n_jobs)
        n_neighbors = min(self.n_neighbors, X_sampled.shape[0])
        indices, distances = index.query(X_original, k=n_neighbors)

        distances = np.maximum(distances, 1e-12)
        weights = (1.0 / distances).astype(np.float64)

        neighbor_labels = sampled_labels[indices].astype(np.int64)
        label_map = np.unique(sampled_labels).astype(np.int64)

        return weighted_vote(
            neighbor_labels, weights, label_map, float(self.noise_voting_weight)
        ).astype(int)


class GraphLabelPropagationUpsampler(BaseUpsampler):
    """
    True iterative label propagation over a k-NN graph of the full dataset.

    Algorithm
    ---------
    1. Build a k-NN graph over all ``n_original`` points using pynndescent.
    2. Seed each node whose nearest original-space neighbour is a sampled
       representative with that representative's cluster label.  All other
       nodes start unlabelled (sentinel ``-2``).
    3. For ``max_iter`` rounds, propagate labels from labelled to unlabelled
       nodes by distance-weighted majority vote (numba-accelerated).
    4. Any node still unlabelled after propagation falls back to direct 1-NN
       against the sampled representatives.

    This is qualitatively different from ``KNNUpsampler`` for graph-structured
    data (e.g. manifolds) where the shortest graph path diverges from the
    Euclidean path.
    """

    def __init__(
        self,
        n_neighbors=15,
        metric="euclidean",
        noise_voting_weight=0.1,
        max_iter=5,
        n_jobs=None,
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.noise_voting_weight = noise_voting_weight
        self.max_iter = max_iter
        self.n_jobs = n_jobs if n_jobs is not None else -1

    def upsample(self, X_original, X_sampled, sampled_labels, context_dict, **kwargs):
        if pynndescent is None:
            raise ImportError("GraphLabelPropagationUpsampler requires pynndescent.")

        X_original = check_array(X_original, accept_sparse=False)
        n_original = X_original.shape[0]
        n_sampled = X_sampled.shape[0]

        # --- 1. Build full k-NN graph on original data ---
        index = pynndescent.NNDescent(
            X_original, metric=self.metric, n_jobs=self.n_jobs
        )
        graph_indices, graph_distances = index.neighbor_graph

        # --- 2. Seed labels ---
        labels = np.full(n_original, -2, dtype=np.int64)  # -2 = unlabelled

        seed_nn = NearestNeighbors(n_neighbors=1, metric=self.metric)
        seed_nn.fit(X_original)
        _, seed_map = seed_nn.kneighbors(X_sampled)
        seed_map = seed_map.flatten()

        for rep_idx in range(n_sampled):
            orig_idx = seed_map[rep_idx]
            labels[orig_idx] = int(sampled_labels[rep_idx])

        # --- 3. Iterative spread via numba JIT ---
        labels = propagate_labels(
            labels,
            graph_indices.astype(np.int64),
            graph_distances.astype(np.float64),
            float(self.noise_voting_weight),
            self.max_iter,
        )

        # --- 4. Fallback for any still-unlabelled nodes ---
        still_unlabelled = np.where(labels == -2)[0]
        if still_unlabelled.size > 0:
            fallback_nn = NearestNeighbors(n_neighbors=1, metric=self.metric)
            fallback_nn.fit(X_sampled)
            _, fb_indices = fallback_nn.kneighbors(X_original[still_unlabelled])
            labels[still_unlabelled] = sampled_labels[fb_indices.flatten()]

        return labels.astype(int)


# ---------------------------------------------------------------------------
# BayesianLabelPropagationUpsampler
# ---------------------------------------------------------------------------


class BayesianLabelPropagationUpsampler(BaseUpsampler):
    """
    Soft Bayesian label propagation over a k-NN graph of the full dataset.

    Like :class:`GraphLabelPropagationUpsampler` but maintains a full
    posterior distribution over classes at each node.  Seeds the graph from
    the nearest original-space neighbours of the sampled representatives and
    iterates distance-weighted posterior averaging until convergence.

    After calling :meth:`upsample`, the posterior matrix and per-node entropy
    are available as ``label_probabilities_`` and ``label_entropy_``
    attributes.

    Parameters
    ----------
    n_neighbors : int, default 15
        Number of neighbours in the k-NN graph built over ``X_original``.
    metric : str, default ``\"euclidean\"``
    noise_voting_weight : float, default 0.1
        Weight multiplier applied to votes from noise-labelled nodes.
    n_iterations : int, default 5
        Number of propagation iterations.
    n_jobs : int or None, default None
        Passed to pynndescent; ``None`` falls back to ``-1`` (all cores).
    """

    def __init__(
        self,
        n_neighbors=15,
        metric="euclidean",
        noise_voting_weight=0.1,
        n_iterations=5,
        n_jobs=None,
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.noise_voting_weight = noise_voting_weight
        self.n_iterations = n_iterations
        self.n_jobs = n_jobs if n_jobs is not None else -1

    def upsample(
        self,
        X_original,
        X_sampled,
        sampled_labels,
        context_dict,
        transductive=False,
        **kwargs,
    ):
        if not transductive:
            raise NotImplementedError(
                "BayesianLabelPropagationUpsampler is transductive-only. "
                "Use labels_ for the fitted dataset or choose an inductive upsampler."
            )
    
        if pynndescent is None:
            raise ImportError("BayesianLabelPropagationUpsampler requires pynndescent.")

        X_original = check_array(X_original, accept_sparse=False)
        n_original = X_original.shape[0]
        n_sampled = X_sampled.shape[0]

        # Build k-NN graph on all original points
        index = pynndescent.NNDescent(
            X_original, metric=self.metric, n_jobs=self.n_jobs
        )
        graph_indices, graph_distances = index.neighbor_graph

        # Map class labels to 0-based indices
        label_map = np.array(
            sorted(set(int(l) for l in sampled_labels if l >= 0)), dtype=np.int64
        )
        K = len(label_map)
        if K == 0:
            raise ValueError("No valid (non-noise) labels in sampled_labels.")
        label_to_idx = {int(v): i for i, v in enumerate(label_map)}

        # Seed all original nodes via the Voronoi mapping when available.
        # Sparse 1-per-rep kNN seeding produces poor propagation when reps
        # lie on the data periphery (FPS, Grid) rather than cluster interiors
        # (KMeans centroids).  The context_dict assignment covers every node.
        seed_labels_jit = np.full(n_original, -2, dtype=np.int64)
        if "original_to_representative" in context_dict:
            rep_ids = context_dict["original_to_representative"]
            for i in range(n_original):
                lbl = int(sampled_labels[rep_ids[i]])
                if lbl == -1:
                    seed_labels_jit[i] = -1
                elif lbl >= 0:
                    seed_labels_jit[i] = label_to_idx.get(lbl, -2)
        else:
            # Fall back to nearest-neighbour seeding (n_sampled seeds only)
            seed_nn = NearestNeighbors(n_neighbors=1, metric=self.metric)
            seed_nn.fit(X_original)
            _, seed_map = seed_nn.kneighbors(X_sampled)
            seed_map = seed_map.flatten()
            for rep_idx in range(n_sampled):
                orig_idx = int(seed_map[rep_idx])
                lbl = int(sampled_labels[rep_idx])
                if lbl == -1:
                    seed_labels_jit[orig_idx] = -1
                elif lbl >= 0:
                    seed_labels_jit[orig_idx] = label_to_idx[lbl]

        # Bayesian propagation
        posterior = bayesian_propagate(
            seed_labels_jit,
            np.int64(K),
            graph_indices.astype(np.int64),
            graph_distances.astype(np.float64),
            float(self.noise_voting_weight),
            np.int64(self.n_iterations),
        )

        # Store soft outputs as attributes
        self.label_probabilities_ = posterior
        self.label_entropy_ = -np.sum(
            posterior * np.log(np.clip(posterior, 1e-15, 1.0)), axis=1
        )

        hard_col = np.argmax(posterior, axis=1)
        return label_map[hard_col].astype(int)


# ---------------------------------------------------------------------------
# LabelSpreadingUpsampler
# ---------------------------------------------------------------------------


class LabelSpreadingUpsampler(BaseUpsampler):
    """
    Label spreading via a normalised k-NN graph (Zhou et al., 2004).

    Constructs a k-NN graph over ``X_original``, seeds it from the sampled
    representatives, then iterates:

    .. math::

        F^{(t+1)} = \\alpha S F^{(t)} + (1-\\alpha) Y_0

    where :math:`S = D^{-1/2} W D^{-1/2}` is the symmetrically normalised
    adjacency and :math:`Y_0` is the one-hot seed matrix.  Final labels are
    argmax of the converged :math:`F`.

    Parameters
    ----------
    n_neighbors : int, default 15
        Neighbourhood size for graph construction.
    alpha : float, default 0.85
        Spreading coefficient (0 < alpha < 1).  Higher values spread further
        from the seeds.
    metric : str, default ``\"euclidean\"``
    n_iter : int, default 30
        Maximum number of spreading iterations.
    tol : float, default 1e-4
        Convergence tolerance (max absolute change in F).
    n_jobs : int or None, default None
    """

    def __init__(
        self,
        n_neighbors=15,
        alpha=0.85,
        metric="euclidean",
        n_iter=20,
        tol=1e-3,
        n_jobs=None,
    ):
        self.n_neighbors = n_neighbors
        self.alpha = alpha
        self.metric = metric
        self.n_iter = n_iter
        self.tol = tol
        self.n_jobs = n_jobs

    def upsample(
        self,
        X_original,
        X_sampled,
        sampled_labels,
        context_dict,
        transductive=False,
        **kwargs,
    ):
        if not transductive:
            raise NotImplementedError(
                "LabelSpreadingUpsampler is transductive-only. "
                "Use labels_ for the fitted dataset or choose an inductive upsampler."
            )

        import scipy.sparse as sp

        X_original = check_array(X_original, accept_sparse=False)
        n = X_original.shape[0]
        n_sampled = X_sampled.shape[0]
        n_jobs_val = self.n_jobs if self.n_jobs is not None else -1

        # Build k-NN graph
        k = min(self.n_neighbors, n - 1)
        if pynndescent is not None:
            index = pynndescent.NNDescent(
                X_original, metric=self.metric, n_jobs=n_jobs_val
            )
            nn_indices, nn_distances = index.neighbor_graph
            nn_indices = nn_indices[:, :k]
            nn_distances = nn_distances[:, :k]
        else:
            nn = NearestNeighbors(
                n_neighbors=k + 1, metric=self.metric, n_jobs=self.n_jobs
            )
            nn.fit(X_original)
            nn_distances, nn_indices = nn.kneighbors(X_original)
            nn_indices = nn_indices[:, 1:]  # drop self
            nn_distances = nn_distances[:, 1:]

        # Similarity weights: w_ij = 1 / (d_ij + eps)
        weights_W = 1.0 / np.maximum(nn_distances, 1e-12)

        # Build sparse symmetric W
        row_idx = np.repeat(np.arange(n, dtype=np.int32), k)
        col_idx = nn_indices.flatten().astype(np.int32)
        data = weights_W.flatten()
        W = sp.csr_matrix((data, (row_idx, col_idx)), shape=(n, n))
        W = (W + W.T) * 0.5

        # S = D^{-1/2} W D^{-1/2}
        degrees = np.asarray(W.sum(axis=1)).flatten()
        degrees = np.where(degrees > 0, degrees, 1.0)
        D_inv_sqrt = sp.diags(1.0 / np.sqrt(degrees))
        S = D_inv_sqrt @ W @ D_inv_sqrt

        # Unique non-noise classes
        unique_labels = np.array(
            sorted(set(int(l) for l in sampled_labels if l >= 0)), dtype=np.int64
        )
        K = len(unique_labels)
        if K == 0:
            raise ValueError("No valid (non-noise) labels in sampled_labels.")
        label_to_col = {int(v): c for c, v in enumerate(unique_labels)}

        # Build Y_0 from the Voronoi mapping when available (dense seeding).
        # Sparse 1-per-rep seeding leaves most Y_0 rows as zero, so the
        # (1-alpha)*Y_0 gravity term is near-zero for unseeded nodes and
        # spreading fails to converge correctly with peripheral seeds.
        Y_0 = np.zeros((n, K), dtype=float)
        if "original_to_representative" in context_dict:
            rep_ids = context_dict["original_to_representative"]
            for i in range(n):
                lbl = int(sampled_labels[rep_ids[i]])
                if lbl >= 0 and lbl in label_to_col:
                    Y_0[i, label_to_col[lbl]] = 1.0
        else:
            # Fall back to nearest-neighbour seeding (n_sampled seeds only)
            seed_nn = NearestNeighbors(n_neighbors=1, metric=self.metric)
            seed_nn.fit(X_original)
            _, seed_map = seed_nn.kneighbors(X_sampled)
            seed_map = seed_map.flatten()
            for rep_idx in range(n_sampled):
                lbl = int(sampled_labels[rep_idx])
                if lbl < 0:
                    continue
                Y_0[seed_map[rep_idx], label_to_col[lbl]] = 1.0

        # Spreading iteration
        F = Y_0.copy()
        for _ in range(self.n_iter):
            F_new = self.alpha * S.dot(F) + (1.0 - self.alpha) * Y_0
            if np.max(np.abs(F_new - F)) < self.tol:
                F = F_new
                break
            F = F_new

        return unique_labels[np.argmax(F, axis=1)].astype(int)


# ---------------------------------------------------------------------------
# ClassifierUpsampler
# ---------------------------------------------------------------------------


class ClassifierUpsampler(BaseUpsampler):
    """
    Upsamples by fitting any scikit-learn compatible classifier on the sampled
    points and predicting labels for the full original dataset.

    By default uses :class:`sklearn.linear_model.LogisticRegression` with
    ``max_iter=200``. Pass any sklearn estimator or pipeline via ``estimator``
    to customise.

    Hard labels are returned by default. Full class probabilities can be stored
    by setting ``store_probabilities=True``; this may require substantial memory
    on large datasets with many classes.

    Parameters
    ----------
    estimator : sklearn estimator or None, default None
        Classifier to clone and fit. ``None`` uses
        ``LogisticRegression(max_iter=200)``.
    exclude_noise_from_fit : bool, default True
        When ``True``, rows with label ``-1`` (noise) are excluded from the
        training set.
    store_probabilities : bool, default False
        Store the full ``predict_proba`` output in ``label_probabilities_``.
    prediction_batch_size : int or None, default 100000
        Number of original rows predicted at once. ``None`` predicts all rows
        in one call.
    """

    supports_inductive_predict = True

    def __init__(
        self,
        estimator=None,
        exclude_noise_from_fit=True,
        store_probabilities=False,
        prediction_batch_size=100_000,
    ):
        self.estimator = estimator
        self.exclude_noise_from_fit = exclude_noise_from_fit
        self.store_probabilities = store_probabilities
        self.prediction_batch_size = prediction_batch_size

    def _slices(self, n_samples):
        if self.prediction_batch_size is None:
            yield slice(0, n_samples)
            return
        if self.prediction_batch_size <= 0:
            raise ValueError("prediction_batch_size must be positive or None")
        for start in range(0, n_samples, self.prediction_batch_size):
            yield slice(start, min(start + self.prediction_batch_size, n_samples))

    def upsample(self, X_original, X_sampled, sampled_labels, context_dict, **kwargs):
        from sklearn.linear_model import LogisticRegression
        from sklearn.base import clone

        X_original = check_array(X_original, accept_sparse=False)

        if hasattr(self, "label_probabilities_"):
            del self.label_probabilities_

        if self.estimator is None:
            est = LogisticRegression(max_iter=200)
        else:
            est = clone(self.estimator)

        if self.exclude_noise_from_fit:
            mask = sampled_labels >= 0
            X_fit = X_sampled[mask]
            y_fit = sampled_labels[mask]
        else:
            X_fit = X_sampled
            y_fit = sampled_labels

        if len(X_fit) == 0:
            # All labels are noise; fall back to 1-NN.
            nn = NearestNeighbors(n_neighbors=1)
            nn.fit(X_sampled)
            _, idx = nn.kneighbors(X_original)
            return sampled_labels[idx.flatten()].astype(int)

        est.fit(X_fit, y_fit)
        labels = np.empty(X_original.shape[0], dtype=int)

        if self.store_probabilities and hasattr(est, "predict_proba"):
            probabilities = np.empty(
                (X_original.shape[0], len(est.classes_)),
                dtype=float,
            )
            for batch in self._slices(X_original.shape[0]):
                batch_probabilities = est.predict_proba(X_original[batch])
                probabilities[batch] = batch_probabilities
                labels[batch] = est.classes_[np.argmax(batch_probabilities, axis=1)]
            self.label_probabilities_ = probabilities
        else:
            for batch in self._slices(X_original.shape[0]):
                labels[batch] = est.predict(X_original[batch])

        return labels.astype(int)


# Backward-compatibility alias
LabelPropagationUpsampler = ApproximateKNNUpsampler
