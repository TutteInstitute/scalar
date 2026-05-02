"""
Numba-accelerated inner loops for SCALAR upsamplers.

All public functions have a pure-NumPy fallback used when numba is not
available (e.g. during documentation builds or on platforms where numba
is not yet supported).  The JIT-compiled variants are compiled on first
call and cached; subsequent calls pay no compilation overhead.
"""

import numpy as np

try:
    import numba

    _NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NUMBA_AVAILABLE = False


# ---------------------------------------------------------------------------
# Weighted KNN voting
# ---------------------------------------------------------------------------


def _weighted_vote_numpy(neighbor_labels, neighbor_weights, label_map, noise_weight):
    """Pure-NumPy fallback for weighted voting over a (n_samples, k) neighbourhood."""
    n_samples, k = neighbor_labels.shape
    n_classes = len(label_map)
    result = np.empty(n_samples, dtype=np.int64)

    for i in range(n_samples):
        best_label = -1
        best_score = -1.0
        for ci in range(n_classes):
            c = label_map[ci]
            score = 0.0
            for j in range(k):
                lbl = neighbor_labels[i, j]
                w = neighbor_weights[i, j]
                if lbl == -1:
                    w *= noise_weight
                if lbl == c:
                    score += w
            if score > best_score:
                best_score = score
                best_label = c
        result[i] = best_label
    return result


if _NUMBA_AVAILABLE:

    @numba.njit(cache=True, parallel=False)
    def _weighted_vote_numba(
        neighbor_labels, neighbor_weights, label_map, noise_weight
    ):
        """
        Numba JIT inner loop for weighted KNN voting.

        Parameters
        ----------
        neighbor_labels  : int64 array (n_samples, k)
        neighbor_weights : float64 array (n_samples, k)
        label_map        : int64 array (n_classes,) — sorted unique labels
        noise_weight     : float — weight multiplier for noise label (-1)

        Returns
        -------
        result : int64 array (n_samples,)
        """
        n_samples = neighbor_labels.shape[0]
        k = neighbor_labels.shape[1]
        n_classes = label_map.shape[0]
        result = np.empty(n_samples, dtype=np.int64)

        for i in range(n_samples):
            best_label = -1
            best_score = -1.0
            for ci in range(n_classes):
                c = label_map[ci]
                score = 0.0
                for j in range(k):
                    lbl = neighbor_labels[i, j]
                    w = neighbor_weights[i, j]
                    if lbl == -1:
                        w = w * noise_weight
                    if lbl == c:
                        score += w
                if score > best_score:
                    best_score = score
                    best_label = c
            result[i] = best_label

        return result

    weighted_vote = _weighted_vote_numba
else:  # pragma: no cover
    weighted_vote = _weighted_vote_numpy


# ---------------------------------------------------------------------------
# Label propagation spread step
# ---------------------------------------------------------------------------


def _propagate_labels_numpy(labels, indices, distances, noise_weight, n_iterations):
    """
    Pure-NumPy iterative label propagation over a k-NN graph.

    Parameters
    ----------
    labels      : int64 array (n_nodes,) — -2 means 'unlabelled'
    indices     : int64 array (n_nodes, k) — neighbour indices
    distances   : float64 array (n_nodes, k)
    noise_weight: float
    n_iterations: int

    Returns
    -------
    labels : int64 array (n_nodes,) — updated in-place copy
    """
    labels = labels.copy()
    n_nodes, k = indices.shape
    for _ in range(n_iterations):
        new_labels = labels.copy()
        for i in range(n_nodes):
            if labels[i] != -2:
                continue  # already labelled
            # Gather neighbour labels and weights
            best_label = -2
            best_score = -1.0
            w_sum = {}
            for j in range(k):
                nb = indices[i, j]
                lbl = labels[nb]
                if lbl == -2:
                    continue
                d = distances[i, j]
                w = 1.0 / max(d, 1e-12)
                if lbl == -1:
                    w *= noise_weight
                if lbl not in w_sum:
                    w_sum[lbl] = 0.0
                w_sum[lbl] += w
            for lbl, score in w_sum.items():
                if score > best_score:
                    best_score = score
                    best_label = lbl
            if best_label != -2:
                new_labels[i] = best_label
        labels = new_labels
    return labels


if _NUMBA_AVAILABLE:

    @numba.njit(cache=True, parallel=False)
    def _propagate_labels_numba(labels, indices, distances, noise_weight, n_iterations):
        """
        Numba JIT iterative label propagation over a k-NN graph.

        ``-2`` is used as the sentinel for 'unlabelled'.
        """
        labels = labels.copy()
        n_nodes = labels.shape[0]
        k = indices.shape[1]

        for _ in range(n_iterations):
            new_labels = labels.copy()
            for i in range(n_nodes):
                if labels[i] != -2:
                    continue
                # Scan neighbours; find best label by weighted vote.
                # We keep two parallel arrays (max 256 unique labels) to avoid
                # dynamic allocation inside njit.
                best_label = -2
                best_score = -1.0
                # We'll do a linear scan over neighbours for each candidate.
                # Collect unique labels first.
                n_unique = 0
                unique_labels = np.empty(k, dtype=np.int64)
                for j in range(k):
                    lbl = labels[indices[i, j]]
                    if lbl == -2:
                        continue
                    found = False
                    for u in range(n_unique):
                        if unique_labels[u] == lbl:
                            found = True
                            break
                    if not found:
                        unique_labels[n_unique] = lbl
                        n_unique += 1
                # Score each unique label
                for u in range(n_unique):
                    c = unique_labels[u]
                    score = 0.0
                    for j in range(k):
                        nb = indices[i, j]
                        lbl = labels[nb]
                        if lbl != c:
                            continue
                        d = distances[i, j]
                        w = 1.0 / (d if d > 1e-12 else 1e-12)
                        if lbl == -1:
                            w = w * noise_weight
                        score += w
                    if score > best_score:
                        best_score = score
                        best_label = c
                if best_label != -2:
                    new_labels[i] = best_label
            labels = new_labels

        return labels

    propagate_labels = _propagate_labels_numba
else:  # pragma: no cover
    propagate_labels = _propagate_labels_numpy


# ---------------------------------------------------------------------------
# Farthest-point sampling (greedy maxmin, general metric)
# ---------------------------------------------------------------------------


def _farthest_point_sampling_numpy(X, n_samples, first_idx):
    """Pure-NumPy farthest-point sampling (squared-Euclidean, vectorised).

    Used as the no-numba fallback for the euclidean metric only.

    Returns
    -------
    selected : ndarray, shape (n_samples,)  – indices into X
    nearest_rep : ndarray, shape (n,) – index into *selected* for each point
    """
    n = X.shape[0]
    selected = np.empty(n_samples, dtype=np.int64)
    nearest_rep = np.zeros(n, dtype=np.int64)

    selected[0] = first_idx
    d_min = np.sum((X - X[first_idx]) ** 2, axis=1)
    d_min[first_idx] = 0.0

    for s in range(1, n_samples):
        next_idx = int(np.argmax(d_min))
        selected[s] = next_idx
        new_d = np.sum((X - X[next_idx]) ** 2, axis=1)
        improved = new_d < d_min
        nearest_rep[improved] = s
        np.minimum(d_min, new_d, out=d_min)
        d_min[next_idx] = 0.0
        nearest_rep[next_idx] = s

    return selected, nearest_rep


if _NUMBA_AVAILABLE:

    @numba.njit(cache=True, parallel=False)
    def _farthest_point_sampling_numba(X, n_samples, first_idx, dist_fn):
        """
        Numba JIT farthest-point sampling with a caller-supplied distance function.

        ``dist_fn`` must be a numba-jitted callable with the signature::

            dist_fn(x: float64[::1], y: float64[::1]) -> float64

        All distance functions in ``pynndescent.distances.named_distances``
        satisfy this contract, enabling JIT-compiled FPS for any metric that
        pynndescent supports (cosine, manhattan, chebyshev, correlation, …).
        Numba specialises this function for each unique ``dist_fn`` type at
        JIT-compile time; specialisations are cached to disk after the first
        call.

        Returns
        -------
        selected : int64 (n_samples,)
        nearest_rep : int64 (n,) – 0-based index into *selected* for each point
        """
        n = X.shape[0]
        selected = np.empty(n_samples, dtype=np.int64)
        d_min = np.empty(n, dtype=np.float64)
        nearest_rep = np.zeros(n, dtype=np.int64)

        selected[0] = first_idx
        for i in range(n):
            d_min[i] = dist_fn(X[i], X[first_idx])
        d_min[first_idx] = 0.0

        for s in range(1, n_samples):
            # Argmax of d_min
            next_idx = 0
            best = -1.0
            for i in range(n):
                if d_min[i] > best:
                    best = d_min[i]
                    next_idx = i
            selected[s] = next_idx

            # Update d_min and nearest_rep
            for i in range(n):
                d = dist_fn(X[i], X[next_idx])
                if d < d_min[i]:
                    d_min[i] = d
                    nearest_rep[i] = s
            d_min[next_idx] = 0.0
            nearest_rep[next_idx] = s

        return selected, nearest_rep

    #: General JIT-compiled FPS.  Signature: (X, n_samples, first_idx, dist_fn).
    farthest_point_sampling = _farthest_point_sampling_numba
else:  # pragma: no cover
    #: Sentinel used by FarthestPointDownsampler to detect no-numba environment.
    farthest_point_sampling = None


# ---------------------------------------------------------------------------
# Bayesian label propagation (soft posterior spreading over a k-NN graph)
# ---------------------------------------------------------------------------


def _bayesian_propagate_numpy(
    seed_labels, K, indices, distances, noise_weight, n_iterations
):
    """Pure-NumPy Bayesian label propagation.

    Parameters
    ----------
    seed_labels : int64 (n,)
        -2 = unlabelled, -1 = noise, 0..K-1 = class index in label_map.
    K : int
        Number of classes.
    indices : int64 (n, k)
    distances : float64 (n, k)
    noise_weight : float
    n_iterations : int

    Returns
    -------
    posterior : float64 (n, K)
    """
    n = seed_labels.shape[0]
    k = indices.shape[1]

    posterior = np.full((n, K), 1.0 / K, dtype=np.float64)
    for i in range(n):
        lbl = seed_labels[i]
        if lbl >= 0:
            posterior[i] = 0.0
            posterior[i, lbl] = 1.0
        # noise (-1) and unlabelled (-2) start with uniform prior

    for _ in range(n_iterations):
        new_posterior = posterior.copy()
        for i in range(n):
            if seed_labels[i] >= 0:
                continue  # keep seeded nodes fixed
            w_total = 0.0
            agg = np.zeros(K, dtype=np.float64)
            for j in range(k):
                nb = indices[i, j]
                d = max(float(distances[i, j]), 1e-12)
                w = 1.0 / d
                if seed_labels[nb] == -1:
                    w *= noise_weight
                w_total += w
                agg += w * posterior[nb]
            if w_total > 0.0:
                new_posterior[i] = agg / w_total
        posterior = new_posterior

    return posterior


if _NUMBA_AVAILABLE:

    @numba.njit(cache=True, parallel=False)
    def _bayesian_propagate_numba(
        seed_labels, K, indices, distances, noise_weight, n_iterations
    ):
        """
        Numba JIT Bayesian label propagation.

        Parameters
        ----------
        seed_labels : int64 (n,)
            -2 = unlabelled, -1 = noise, 0..K-1 = class index in label_map.
        K : int64
            Number of classes.
        indices : int64 (n, k)
        distances : float64 (n, k)
        noise_weight : float64
        n_iterations : int64

        Returns
        -------
        posterior : float64 (n, K)
        """
        n = seed_labels.shape[0]
        k = indices.shape[1]

        posterior = np.empty((n, K), dtype=np.float64)
        for i in range(n):
            lbl = seed_labels[i]
            if lbl >= 0:
                for c in range(K):
                    posterior[i, c] = 0.0
                posterior[i, lbl] = 1.0
            else:
                for c in range(K):
                    posterior[i, c] = 1.0 / K

        for _ in range(n_iterations):
            new_posterior = posterior.copy()
            for i in range(n):
                if seed_labels[i] >= 0:
                    continue
                w_total = 0.0
                agg = np.zeros(K, dtype=np.float64)
                for j in range(k):
                    nb = indices[i, j]
                    d = distances[i, j]
                    if d < 1e-12:
                        d = 1e-12
                    w = 1.0 / d
                    if seed_labels[nb] == -1:
                        w = w * noise_weight
                    w_total += w
                    for c in range(K):
                        agg[c] += w * posterior[nb, c]
                if w_total > 0.0:
                    for c in range(K):
                        new_posterior[i, c] = agg[c] / w_total
            posterior = new_posterior

        return posterior

    bayesian_propagate = _bayesian_propagate_numba
else:  # pragma: no cover
    bayesian_propagate = _bayesian_propagate_numpy
