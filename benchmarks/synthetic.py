"""Small synthetic clustering problems for SCALAR benchmarks.

Each generator returns ``(X, y)`` where ``X`` is an array-like feature matrix and
``y`` contains integer reference labels. Some generators may use ``-1`` for
background/noise points.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import sparse


def _rng(random_state=None):
    return np.random.default_rng(random_state)


def _shuffle(X, y, rng):
    """Shuffle rows once so generators do not expose cluster ordering."""
    order = rng.permutation(len(y))
    return X[order], y[order]


def _zipf_sizes(n_samples: int, n_clusters: int, alpha: float, random_state=None):
    """Integer cluster sizes with a Zipf-like profile."""
    rng = _rng(random_state)
    if n_clusters > n_samples:
        raise ValueError("n_clusters must be <= n_samples")
    ranks = np.arange(1, n_clusters + 1, dtype=float)
    probs = ranks ** (-alpha)
    probs /= probs.sum()
    return rng.multinomial(n_samples - n_clusters, probs) + 1


def _anisotropic_noise(rng, n: int, n_features: int, aspect: float = 20.0):
    """Gaussian noise with random orientation and unequal axis lengths."""
    Q, _ = np.linalg.qr(rng.normal(size=(n_features, n_features)))
    scales = np.exp(rng.uniform(-np.log(aspect) / 2, np.log(aspect) / 2, n_features))
    return rng.normal(size=(n, n_features)) @ (Q * scales).T


def zipf_anisotropic_blobs(
    n_samples: int = 20_000,
    n_clusters: int = 20,
    n_features: int = 10,
    alpha: float = 1.2,
    center_scale: float = 12.0,
    aspect: float = 30.0,
    random_state=None,
):
    """Zipf-sized anisotropic Gaussian clusters."""
    rng = _rng(random_state)
    sizes = _zipf_sizes(n_samples, n_clusters, alpha, rng)
    centers = rng.normal(scale=center_scale, size=(n_clusters, n_features))

    X, y = [], []
    for k, size in enumerate(sizes):
        X.append(centers[k] + _anisotropic_noise(rng, size, n_features, aspect))
        y.append(np.full(size, k, dtype=int))
    return _shuffle(np.vstack(X), np.concatenate(y), rng)


def giant_plus_tiny_blobs(
    n_samples: int = 20_000,
    n_tiny: int = 25,
    n_features: int = 2,
    giant_fraction: float = 0.75,
    giant_scale: float = 1.0,
    tiny_scale: float = 0.06,
    ring_radius: float = 2.2,
    random_state=None,
):
    """One giant diffuse cluster surrounded by many tiny compact clusters."""
    rng = _rng(random_state)
    n_giant = int(n_samples * giant_fraction)
    tiny_sizes = _zipf_sizes(n_samples - n_giant, n_tiny, alpha=1.0, random_state=rng)

    X = [rng.normal(scale=giant_scale, size=(n_giant, n_features))]
    y = [np.zeros(n_giant, dtype=int)]

    for j, size in enumerate(tiny_sizes, start=1):
        angle = 2 * np.pi * (j - 1) / n_tiny
        center = np.zeros(n_features)
        center[:2] = ring_radius * np.array([np.cos(angle), np.sin(angle)])
        X.append(center + rng.normal(scale=tiny_scale, size=(size, n_features)))
        y.append(np.full(size, j, dtype=int))
    return _shuffle(np.vstack(X), np.concatenate(y), rng)


def varying_density_blobs(
    n_samples: int = 20_000,
    n_clusters: int = 14,
    n_features: int = 2,
    alpha: float = 1.15,
    min_scale: float = 0.04,
    max_scale: float = 1.2,
    center_scale: float = 8.0,
    random_state=None,
):
    """Clusters with both imbalanced sizes and strongly varying densities."""
    rng = _rng(random_state)
    sizes = _zipf_sizes(n_samples, n_clusters, alpha, random_state=rng)
    centers = rng.normal(scale=center_scale, size=(n_clusters, n_features))
    scales = np.exp(np.linspace(np.log(min_scale), np.log(max_scale), n_clusters))
    rng.shuffle(scales)

    X, y = [], []
    for k, size in enumerate(sizes):
        X.append(centers[k] + scales[k] * _anisotropic_noise(rng, size, n_features, 10.0))
        y.append(np.full(size, k, dtype=int))
    return _shuffle(np.vstack(X), np.concatenate(y), rng)


def rings_varying_density(
    n_samples: int = 20_000,
    n_rings: int = 5,
    alpha: float = 1.1,
    radial_noise: float = 0.035,
    random_state=None,
):
    """Concentric ring clusters with imbalanced ring populations."""
    rng = _rng(random_state)
    sizes = _zipf_sizes(n_samples, n_rings, alpha, random_state=rng)
    radii = np.linspace(1.0, 5.0, n_rings)

    X, y = [], []
    for k, size in enumerate(sizes):
        theta = rng.uniform(0, 2 * np.pi, size)
        r = radii[k] + rng.normal(scale=radial_noise * radii[k], size=size)
        X.append(np.column_stack([r * np.cos(theta), r * np.sin(theta)]))
        y.append(np.full(size, k, dtype=int))
    return _shuffle(np.vstack(X), np.concatenate(y), rng)


def moon_segments(
    n_samples: int = 20_000,
    segments_per_moon: int = 8,
    alpha: float = 1.15,
    noise: float = 0.045,
    random_state=None,
):
    """Two moons split into Zipf-sized local arc-segment clusters."""
    rng = _rng(random_state)
    n_clusters = 2 * segments_per_moon
    sizes = _zipf_sizes(n_samples, n_clusters, alpha, random_state=rng)

    X, y = [], []
    for k, size in enumerate(sizes):
        moon = k // segments_per_moon
        seg = k % segments_per_moon
        lo, hi = np.pi * seg / segments_per_moon, np.pi * (seg + 1) / segments_per_moon
        t = rng.uniform(lo, hi, size)
        if moon == 0:
            pts = np.column_stack([np.cos(t), np.sin(t)])
        else:
            pts = np.column_stack([1.0 - np.cos(t), -np.sin(t) - 0.5])
        X.append(pts + rng.normal(scale=noise, size=(size, 2)))
        y.append(np.full(size, k, dtype=int))
    return _shuffle(np.vstack(X), np.concatenate(y), rng)


def curved_ribbons(
    n_samples: int = 20_000,
    n_ribbons: int = 6,
    alpha: float = 1.1,
    length: float = 8.0,
    noise: float = 0.06,
    random_state=None,
):
    """Long nonconvex ribbon-shaped clusters."""
    rng = _rng(random_state)
    sizes = _zipf_sizes(n_samples, n_ribbons, alpha, random_state=rng)

    X, y = [], []
    for k, size in enumerate(sizes):
        t = rng.uniform(-length / 2, length / 2, size)
        phase = 0.8 * k
        offset = 1.8 * k
        pts = np.column_stack([t, np.sin(t + phase) + offset])
        pts += rng.normal(scale=noise, size=(size, 2))
        X.append(pts)
        y.append(np.full(size, k, dtype=int))
    return _shuffle(np.vstack(X), np.concatenate(y), rng)


def bridge_blobs(
    n_samples: int = 20_000,
    bridge_fraction: float = 0.08,
    noise_label: int = -1,
    random_state=None,
):
    """Two dense blobs connected by a sparse bridge labelled as noise."""
    rng = _rng(random_state)
    n_bridge = int(n_samples * bridge_fraction)
    n_blob = (n_samples - n_bridge) // 2
    n_last = n_samples - n_bridge - n_blob

    left = rng.normal(loc=[-2.0, 0.0], scale=0.35, size=(n_blob, 2))
    right = rng.normal(loc=[2.0, 0.0], scale=0.35, size=(n_last, 2))
    t = rng.uniform(-2.0, 2.0, n_bridge)
    bridge = np.column_stack([t, rng.normal(scale=0.08, size=n_bridge)])

    X = np.vstack([left, right, bridge])
    y = np.concatenate([
        np.zeros(n_blob, dtype=int),
        np.ones(n_last, dtype=int),
        np.full(n_bridge, noise_label, dtype=int),
    ])
    return _shuffle(X, y, rng)


def nested_circles_and_blob(
    n_samples: int = 20_000,
    alpha: float = 1.1,
    noise: float = 0.04,
    random_state=None,
):
    """A central blob plus several nonconvex surrounding rings."""
    rng = _rng(random_state)
    n_clusters = 5
    sizes = _zipf_sizes(n_samples, n_clusters, alpha, random_state=rng)

    X = [rng.normal(scale=0.25, size=(sizes[0], 2))]
    y = [np.zeros(sizes[0], dtype=int)]
    for k, size in enumerate(sizes[1:], start=1):
        theta = rng.uniform(0, 2 * np.pi, size)
        r = 0.9 * k + rng.normal(scale=noise * k, size=size)
        X.append(np.column_stack([r * np.cos(theta), r * np.sin(theta)]))
        y.append(np.full(size, k, dtype=int))
    return _shuffle(np.vstack(X), np.concatenate(y), rng)


def duplicate_heavy_blobs(
    n_samples: int = 20_000,
    n_unique: int = 2_000,
    n_clusters: int = 20,
    duplicate_jitter: float = 0.0,
    random_state=None,
):
    """Many exact or near-exact duplicate rows sampled from fewer unique points."""
    rng = _rng(random_state)
    X0, y0 = zipf_anisotropic_blobs(
        n_samples=n_unique,
        n_clusters=n_clusters,
        n_features=6,
        alpha=1.2,
        random_state=rng,
    )
    idx = rng.choice(n_unique, size=n_samples, replace=True)
    X = X0[idx].copy()
    if duplicate_jitter:
        X += rng.normal(scale=duplicate_jitter, size=X.shape)
    return _shuffle(X, y0[idx], rng)


def high_dim_low_rank_blobs(
    n_samples: int = 20_000,
    n_clusters: int = 20,
    n_features: int = 100,
    n_latent: int = 5,
    alpha: float = 1.2,
    noise: float = 0.03,
    random_state=None,
):
    """High-dimensional observations with low-rank cluster structure."""
    rng = _rng(random_state)
    Z, y = zipf_anisotropic_blobs(
        n_samples=n_samples,
        n_clusters=n_clusters,
        n_features=n_latent,
        alpha=alpha,
        random_state=rng,
    )
    projection = rng.normal(size=(n_latent, n_features)) / np.sqrt(n_latent)
    X = Z @ projection + rng.normal(scale=noise, size=(n_samples, n_features))
    return _shuffle(X, y, rng)


def sparse_block_matrix(
    n_samples: int = 20_000,
    n_clusters: int = 20,
    n_features: int = 2_000,
    active_per_cluster: int = 35,
    noise_features: int = 8,
    alpha: float = 1.2,
    random_state=None,
):
    """Sparse text-like block data with cluster-specific active features."""
    rng = _rng(random_state)
    sizes = _zipf_sizes(n_samples, n_clusters, alpha, random_state=rng)
    blocks = [rng.choice(n_features, active_per_cluster, replace=False) for _ in range(n_clusters)]

    rows, cols, data, y = [], [], [], []
    row0 = 0
    for k, size in enumerate(sizes):
        for i in range(row0, row0 + size):
            signal = rng.choice(blocks[k], active_per_cluster // 2, replace=False)
            noise = rng.choice(n_features, noise_features, replace=False)
            features = np.unique(np.concatenate([signal, noise]))
            rows.extend([i] * len(features))
            cols.extend(features.tolist())
            data.extend(rng.poisson(2.0, size=len(features)) + 1.0)
        y.append(np.full(size, k, dtype=int))
        row0 += size

    X = sparse.csr_matrix((data, (rows, cols)), shape=(n_samples, n_features), dtype=float)
    return _shuffle(X, np.concatenate(y), rng)


def outliers_plus_clusters(
    n_samples: int = 20_000,
    n_clusters: int = 12,
    outlier_fraction: float = 0.08,
    random_state=None,
):
    """Anisotropic clusters plus uniform background points labelled as noise."""
    rng = _rng(random_state)
    n_out = int(n_samples * outlier_fraction)
    X, y = zipf_anisotropic_blobs(
        n_samples=n_samples - n_out,
        n_clusters=n_clusters,
        n_features=2,
        alpha=1.15,
        random_state=rng,
    )
    lo, hi = X.min(axis=0) - 2.0, X.max(axis=0) + 2.0
    out = rng.uniform(lo, hi, size=(n_out, 2))
    X_all = np.vstack([X, out])
    y_all = np.concatenate([y, np.full(n_out, -1, dtype=int)])
    return _shuffle(X_all, y_all, rng)


PROBLEMS: dict[str, Callable[..., tuple[object, np.ndarray]]] = {
    "zipf_anisotropic_blobs": zipf_anisotropic_blobs,
    "giant_plus_tiny_blobs": giant_plus_tiny_blobs,
    "varying_density_blobs": varying_density_blobs,
    "rings_varying_density": rings_varying_density,
    "moon_segments": moon_segments,
    "curved_ribbons": curved_ribbons,
    "bridge_blobs": bridge_blobs,
    "nested_circles_and_blob": nested_circles_and_blob,
    "duplicate_heavy_blobs": duplicate_heavy_blobs,
    "high_dim_low_rank_blobs": high_dim_low_rank_blobs,
    "sparse_block_matrix": sparse_block_matrix,
    "outliers_plus_clusters": outliers_plus_clusters,
}


def make_problem(name: str, **kwargs):
    """Generate one named problem from ``PROBLEMS``."""
    try:
        return PROBLEMS[name](**kwargs)
    except KeyError as exc:
        names = ", ".join(sorted(PROBLEMS))
        raise KeyError(f"Unknown synthetic problem {name!r}. Available: {names}") from exc
