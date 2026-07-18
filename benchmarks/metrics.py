"""Small clustering metrics for SCALAR benchmarks.

Most metrics ignore true noise labels by default. Predicted noise labels are kept
as predictions, but they are not counted as recovered clusters for split/merge
summaries.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, v_measure_score


NOISE_LABEL = -1


def _as_labels(x, name: str) -> np.ndarray:
    labels = np.asarray(x)
    if labels.ndim != 1:
        raise ValueError(f"{name} must be a 1D label array")
    return labels


def _label_count(labels: np.ndarray, noise_label: int = NOISE_LABEL) -> int:
    return int(np.sum(np.unique(labels) != noise_label))


def _positive_score(x: float) -> float:
    """Return a score clipped to [0, 1] for composite metrics."""
    if not np.isfinite(x):
        return 0.0
    return float(min(1.0, max(0.0, x)))


def _harmonic_mean(scores) -> float:
    """Harmonic mean of nonnegative scores, returning 0 if any score is 0."""
    arr = np.asarray([_positive_score(s) for s in scores], dtype=float)
    if arr.size == 0 or np.any(arr <= 0):
        return 0.0
    return float(arr.size / np.sum(1.0 / arr))


def contingency_table(
    y_true,
    y_pred,
    noise_label: int = NOISE_LABEL,
    ignore_true_noise: bool = True,
):
    """Return a simple true-label by predicted-label count table.

    Returns
    -------
    counts : ndarray of shape (n_true_labels, n_pred_labels)
        ``counts[i, j]`` is the number of rows with true label ``true_labels[i]``
        and predicted label ``pred_labels[j]``.
    true_labels : ndarray
        Row labels for ``counts``.
    pred_labels : ndarray
        Column labels for ``counts``.
    """
    y_true = _as_labels(y_true, "y_true")
    y_pred = _as_labels(y_pred, "y_pred")
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true and y_pred must have the same length")

    mask = np.ones(y_true.shape[0], dtype=bool)
    if ignore_true_noise:
        mask &= y_true != noise_label

    yt = y_true[mask]
    yp = y_pred[mask]
    if yt.size == 0:
        return np.zeros((0, 0), dtype=int), np.array([], dtype=int), np.array([], dtype=int)

    true_labels, true_inverse = np.unique(yt, return_inverse=True)
    pred_labels, pred_inverse = np.unique(yp, return_inverse=True)

    counts = np.zeros((true_labels.size, pred_labels.size), dtype=int)
    np.add.at(counts, (true_inverse, pred_inverse), 1)
    return counts, true_labels, pred_labels


def clustering_metrics(
    y_true,
    y_pred,
    noise_label: int = NOISE_LABEL,
    rare_quantile: float = 0.20,
    split_threshold: float = 0.05,
    merge_threshold: float = 0.05,
) -> dict[str, float | int]:
    """Compute a flat dictionary of clustering-quality summaries.

    The sklearn scores give standard global agreement. The remaining summaries
    are deliberately simple diagnostics for imbalance failures:

    - ``macro_true_recall``: for each true cluster, how much of it is captured
      by its best predicted cluster? Low values suggest splitting.
    - ``macro_pred_precision``: for each predicted cluster, how pure is it with
      respect to its best true cluster? Low values suggest merging.
    - ``macro_best_f1``: best true-vs-predicted F1 averaged over true clusters.
    - ``rare_*``: the same true-cluster summaries restricted to small clusters.
    - ``split_*`` and ``merge_*``: coarse counts using fractional thresholds.
    - ``hmean_*``: convenience composite scores for quick plots/ranking.
    """
    y_true = _as_labels(y_true, "y_true")
    y_pred = _as_labels(y_pred, "y_pred")
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true and y_pred must have the same length")

    counts, true_labels, pred_labels = contingency_table(
        y_true, y_pred, noise_label=noise_label, ignore_true_noise=True
    )

    n = int(y_true.shape[0])
    true_noise_fraction = float(np.mean(y_true == noise_label)) if n else 0.0
    pred_noise_fraction = float(np.mean(y_pred == noise_label)) if n else 0.0

    ari = float(adjusted_rand_score(y_true, y_pred))
    ami = float(adjusted_mutual_info_score(y_true, y_pred))
    v_measure = float(v_measure_score(y_true, y_pred))
    pred_clustered_fraction = 1.0 - pred_noise_fraction

    out: dict[str, float | int] = {
        "n_samples": n,
        "n_true_clusters": _label_count(y_true, noise_label),
        "n_pred_clusters": _label_count(y_pred, noise_label),
        "true_noise_fraction": true_noise_fraction,
        "pred_noise_fraction": pred_noise_fraction,
        "true_clustered_fraction": 1.0 - true_noise_fraction,
        "pred_clustered_fraction": pred_clustered_fraction,
        "ari": ari,
        "ami": ami,
        "v_measure": v_measure,
    }

    if counts.size == 0:
        out.update(
            {
                "largest_true_cluster_fraction": 0.0,
                "largest_pred_cluster_fraction": 0.0,
                "macro_true_recall": 0.0,
                "macro_pred_precision": 0.0,
                "macro_best_f1": 0.0,
                "rare_cluster_count": 0,
                "rare_true_recall": 0.0,
                "rare_best_f1": 0.0,
                "split_cluster_fraction": 0.0,
                "mean_significant_splits": 0.0,
                "merge_cluster_fraction": 0.0,
                "mean_significant_merges": 0.0,
                "hmean_ari_clustered": _harmonic_mean([ari, pred_clustered_fraction]),
                "hmean_ami_clustered": _harmonic_mean([ami, pred_clustered_fraction]),
                "hmean_v_measure_clustered": _harmonic_mean([v_measure, pred_clustered_fraction]),
                "hmean_recovery_clustered": 0.0,
            }
        )
        return out

    true_sizes = counts.sum(axis=1).astype(float)
    pred_sizes = counts.sum(axis=0).astype(float)
    pred_nonnoise = pred_labels != noise_label
    counts_eval = counts[:, pred_nonnoise]
    pred_sizes_eval = pred_sizes[pred_nonnoise]

    out["largest_true_cluster_fraction"] = float(true_sizes.max() / true_sizes.sum())
    out["largest_pred_cluster_fraction"] = float(pred_sizes.max() / pred_sizes.sum())

    if counts_eval.shape[1] == 0:
        best_recall = np.zeros(counts.shape[0], dtype=float)
        best_f1 = np.zeros(counts.shape[0], dtype=float)
        pred_precision = np.array([], dtype=float)
        split_counts = np.zeros(counts.shape[0], dtype=int)
        merge_counts = np.array([], dtype=int)
    else:
        recall = counts_eval / true_sizes[:, None]
        precision = counts_eval / pred_sizes_eval[None, :]
        f1 = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(recall, dtype=float),
            where=(precision + recall) > 0,
        )

        best_recall = recall.max(axis=1)
        best_f1 = f1.max(axis=1)
        pred_precision = precision.max(axis=0)

        split_counts = (recall >= split_threshold).sum(axis=1)
        merge_counts = (precision >= merge_threshold).sum(axis=0)

    out["macro_true_recall"] = float(best_recall.mean())
    out["macro_pred_precision"] = float(pred_precision.mean()) if pred_precision.size else 0.0
    out["macro_best_f1"] = float(best_f1.mean())

    rare_cutoff = np.quantile(true_sizes, rare_quantile)
    rare = true_sizes <= rare_cutoff
    out["rare_cluster_count"] = int(rare.sum())
    out["rare_true_recall"] = float(best_recall[rare].mean()) if np.any(rare) else 0.0
    out["rare_best_f1"] = float(best_f1[rare].mean()) if np.any(rare) else 0.0

    out["split_cluster_fraction"] = float(np.mean(split_counts > 1))
    out["mean_significant_splits"] = float(split_counts.mean())
    out["merge_cluster_fraction"] = float(np.mean(merge_counts > 1)) if merge_counts.size else 0.0
    out["mean_significant_merges"] = float(merge_counts.mean()) if merge_counts.size else 0.0

    # Convenience composite scores for quick ranking/plots. Adjusted scores can
    # be negative, so they are clipped to [0, 1] before taking harmonic means.
    # Use the component metrics for diagnosis; these composites intentionally
    # collapse several concerns into one number.
    out["hmean_ari_clustered"] = _harmonic_mean([ari, pred_clustered_fraction])
    out["hmean_ami_clustered"] = _harmonic_mean([ami, pred_clustered_fraction])
    out["hmean_v_measure_clustered"] = _harmonic_mean([v_measure, pred_clustered_fraction])
    out["hmean_recovery_clustered"] = _harmonic_mean(
        [pred_clustered_fraction, out["macro_best_f1"], out["rare_best_f1"]]
    )

    return out


def cluster_size_bucket_metrics(
    y_true,
    y_pred,
    noise_label: int = NOISE_LABEL,
    n_bins: int = 4,
) -> list[dict[str, float | int]]:
    """Return recovery/F1 summaries grouped by true-cluster size.

    The output is a list of small dictionaries ordered from smallest to largest
    true clusters. This is useful for plots where rare-cluster performance should
    not be hidden by one or two giant clusters.
    """
    counts, true_labels, pred_labels = contingency_table(
        y_true, y_pred, noise_label=noise_label, ignore_true_noise=True
    )
    if counts.size == 0:
        return []

    true_sizes = counts.sum(axis=1).astype(float)
    pred_nonnoise = pred_labels != noise_label
    counts_eval = counts[:, pred_nonnoise]
    if counts_eval.shape[1] == 0:
        best_recall = np.zeros(counts.shape[0], dtype=float)
        best_f1 = np.zeros(counts.shape[0], dtype=float)
    else:
        pred_sizes = counts_eval.sum(axis=0).astype(float)
        recall = counts_eval / true_sizes[:, None]
        precision = counts_eval / pred_sizes[None, :]
        f1 = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(recall, dtype=float),
            where=(precision + recall) > 0,
        )
        best_recall = recall.max(axis=1)
        best_f1 = f1.max(axis=1)

    order = np.argsort(true_sizes)
    bins = np.array_split(order, max(1, int(n_bins)))

    rows = []
    for b, idx in enumerate(bins):
        if idx.size == 0:
            continue
        rows.append(
            {
                "bin": int(b),
                "n_clusters": int(idx.size),
                "min_size": int(true_sizes[idx].min()),
                "max_size": int(true_sizes[idx].max()),
                "mean_size": float(true_sizes[idx].mean()),
                "mean_true_recall": float(best_recall[idx].mean()),
                "mean_best_f1": float(best_f1[idx].mean()),
            }
        )
    return rows


def time_call(
    fn: Callable[..., Any],
    *args,
    n_repeats: int = 1,
    **kwargs,
) -> tuple[Any, dict[str, float]]:
    """Run ``fn`` a few times and return ``(last_result, timing_dict)``.
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")

    result = None
    times = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        times.append(time.perf_counter() - start)

    arr = np.asarray(times, dtype=float)
    return result, {
        "wall_time_sec": float(np.median(arr)),
        "wall_time_min_sec": float(arr.min()),
        "wall_time_max_sec": float(arr.max()),
    }
