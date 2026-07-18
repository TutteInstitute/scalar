"""Prepare and load real datasets for SCALAR benchmarks.

Each loader returns ``(X, y)``, matching ``benchmarks.synthetic``. Downloaded
or converted datasets are cached as dense NPZ files under
``data_dir / 'prepared'``.

Single-cell atlases are intentionally prepared from an existing embedding and
an existing label column. The benchmark does not choose a biological
normalization, embedding, or taxonomy level on the user's behalf.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np


def _encode_labels(labels):
    labels = np.asarray([
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in labels
    ])
    _, encoded = np.unique(labels, return_inverse=True)
    return encoded.astype(np.int32)


def _standardize(X):
    X = np.asarray(X, dtype=np.float32)
    mean = X.mean(axis=0, dtype=np.float64)
    scale = X.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1.0
    return ((X - mean) / scale).astype(np.float32)


def _one_hot(columns):
    columns = np.asarray(columns)
    pieces = []
    for j in range(columns.shape[1]):
        _, codes = np.unique(columns[:, j], return_inverse=True)
        part = np.zeros((len(codes), codes.max() + 1), dtype=np.float32)
        part[np.arange(len(codes)), codes] = 1.0
        pieces.append(part)
    return np.concatenate(pieces, axis=1)


def _shuffle(X, y, random_state=0):
    order = np.random.default_rng(random_state).permutation(len(y))
    return X[order], y[order]


def _save(path, X, y):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int32))
    return path


def save_prepared(path, X, y, *, random_state=0):
    """Shuffle and save arbitrary labelled arrays in benchmark NPZ format."""
    X, y = _shuffle(np.asarray(X), _encode_labels(y), random_state)
    return _save(path, X, y)


def load_prepared(path):
    """Load an NPZ containing dense arrays named ``X`` and ``y``."""
    with np.load(path, allow_pickle=False) as data:
        return data["X"], data["y"]


def prepare_fashion_mnist(
    data_dir="benchmark_data",
    *,
    n_components=50,
    force=False,
    random_state=0,
):
    """Download Fashion-MNIST, optionally apply PCA, shuffle, and cache it.

    The default 50-dimensional PCA representation keeps this familiar image
    benchmark manageable for repeated clustering runs. Set ``n_components=None``
    to retain all 784 scaled pixel features.
    """
    from sklearn.datasets import fetch_openml

    data_dir = Path(data_dir)
    suffix = "raw" if n_components is None else f"pca{int(n_components)}"
    output = data_dir / "prepared" / f"fashion_mnist_{suffix}.npz"
    if output.exists() and not force:
        return output

    bunch = fetch_openml(
        "Fashion-MNIST",
        version=1,
        as_frame=False,
        data_home=data_dir / "downloads",
    )
    X = np.asarray(bunch.data, dtype=np.float32) / 255.0
    if n_components is not None:
        from sklearn.decomposition import PCA

        X = PCA(
            n_components=int(n_components),
            svd_solver="randomized",
            random_state=random_state,
        ).fit_transform(X).astype(np.float32)

    y = _encode_labels(bunch.target)
    X, y = _shuffle(X, y, random_state)
    return _save(output, X, y)


def load_fashion_mnist(data_dir="benchmark_data", **kwargs):
    return load_prepared(prepare_fashion_mnist(data_dir, **kwargs))


def prepare_covtype(data_dir="benchmark_data", *, force=False, random_state=0):
    """Download, lightly scale, shuffle, and cache Covertype."""
    from sklearn.datasets import fetch_covtype

    data_dir = Path(data_dir)
    output = data_dir / "prepared" / "covtype.npz"
    if output.exists() and not force:
        return output

    bunch = fetch_covtype(data_home=data_dir / "downloads")
    X = np.asarray(bunch.data, dtype=np.float32)
    X[:, :10] = _standardize(X[:, :10])  # leave binary indicator columns alone
    y = _encode_labels(bunch.target)
    X, y = _shuffle(X, y, random_state)
    return _save(output, X, y)


def load_covtype(data_dir="benchmark_data", **kwargs):
    return load_prepared(prepare_covtype(data_dir, **kwargs))


def prepare_kddcup99(
    data_dir="benchmark_data",
    *,
    percent10=True,
    force=False,
    random_state=0,
):
    """Download, encode, scale, shuffle, and cache KDD Cup 1999.

    The three categorical columns are one-hot encoded. Numeric columns are
    standardized. The 10% version has roughly 494,000 rows and is the default.
    """
    from sklearn.datasets import fetch_kddcup99

    data_dir = Path(data_dir)
    suffix = "10pct" if percent10 else "full"
    output = data_dir / "prepared" / f"kddcup99_{suffix}.npz"
    if output.exists() and not force:
        return output

    bunch = fetch_kddcup99(
        data_home=data_dir / "downloads",
        percent10=percent10,
        shuffle=False,
    )
    raw = np.asarray(bunch.data)
    categorical_columns = [1, 2, 3]
    numeric_columns = [j for j in range(raw.shape[1]) if j not in categorical_columns]

    numeric = _standardize(raw[:, numeric_columns].astype(np.float32))
    categorical = _one_hot(raw[:, categorical_columns])
    X = np.concatenate([numeric, categorical], axis=1)
    y = _encode_labels(bunch.target)
    X, y = _shuffle(X, y, random_state)
    return _save(output, X, y)


def load_kddcup99(data_dir="benchmark_data", **kwargs):
    return load_prepared(prepare_kddcup99(data_dir, **kwargs))


def prepare_h5ad_embedding(
    h5ad_path,
    output_path,
    *,
    label_key="cell_type",
    representation="X_pca",
    drop_labels=("", "nan", "unknown"),
    max_samples=None,
    random_state=0,
    force=False,
):
    """Save a labelled H5AD embedding as the benchmark's dense ``(X, y)`` NPZ.

    ``representation`` must name an existing matrix in ``adata.obsm``. This
    function intentionally does not choose or compute a single-cell embedding.
    """
    output_path = Path(output_path)
    if output_path.exists() and not force:
        return output_path

    try:
        import anndata
    except ImportError as exc:
        raise ImportError("prepare_h5ad_embedding requires anndata") from exc

    adata = anndata.read_h5ad(h5ad_path, backed="r")
    try:
        if label_key not in adata.obs:
            raise KeyError(f"missing obs column {label_key!r}")
        if representation not in adata.obsm:
            choices = ", ".join(adata.obsm.keys())
            raise KeyError(f"missing obsm key {representation!r}; available: {choices}")

        labels = np.asarray(adata.obs[label_key].astype(str))
        keep = ~np.isin(np.char.lower(labels.astype(str)), [x.lower() for x in drop_labels])
        X = adata.obsm[representation]
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)[keep]
        labels = labels[keep]
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()

    if max_samples is not None and len(labels) > max_samples:
        rng = np.random.default_rng(random_state)
        take = rng.choice(len(labels), size=max_samples, replace=False)
        X, labels = X[take], labels[take]

    return save_prepared(output_path, X, labels, random_state=random_state)


DATASETS: dict[str, Callable] = {
    "fashion_mnist": load_fashion_mnist,
    "covtype": load_covtype,
    "kddcup99": load_kddcup99,
    "prepared": load_prepared,
}


def make_dataset(name, **kwargs):
    """Load one named real benchmark dataset."""
    try:
        return DATASETS[name](**kwargs)
    except KeyError as exc:
        choices = ", ".join(sorted(DATASETS))
        raise KeyError(f"unknown real dataset {name!r}; choices: {choices}") from exc
