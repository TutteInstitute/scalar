"""Runtime-scaling benchmark helpers for SCALAR.

The benchmark deliberately uses three simple, non-factorial studies:

1. vary dataset size with a fixed representative count;
2. vary representative count with a fixed dataset size;
3. grow dataset size and representatives together at a fixed rate.

Datasets are generated once per condition and reused across methods.  Results
are checkpointed after each fit and can be resumed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import gc
import hashlib
import json
from math import ceil
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from benchmarks.configs import available_method_configs


BASELINE_METHODS = [
    "kmeans",
    "minibatch_kmeans",
]

SCALAR_METHODS = [
    "scalar_kmeans_voronoi",
    "scalar_kmeans_knn",
    "scalar_kmeans_classifier",
    "scalar_random_knn",
    "scalar_random_classifier",
    "scalar_fps_voronoi",
    "scalar_coreset_voronoi",
]

ALL_METHODS = BASELINE_METHODS + SCALAR_METHODS


@dataclass(frozen=True)
class RuntimeCase:
    experiment: str
    problem: str
    n_samples: int
    n_clusters: int
    n_features: int
    n_representatives: int
    repeats: int
    include_baselines: bool = True
    cluster_std: float = 2.5
    zipf_alpha: float = 1.2
    description: str = ""

    def to_dict(self):
        return asdict(self)


def _zipf_sizes(n_samples: int, n_clusters: int, alpha: float, rng) -> np.ndarray:
    ranks = np.arange(1, n_clusters + 1, dtype=float)
    probabilities = ranks ** (-alpha)
    probabilities /= probabilities.sum()
    return rng.multinomial(n_samples - n_clusters, probabilities) + 1


def make_runtime_dataset(case: RuntimeCase, random_state: int = 0):
    """Generate one float32 blob problem for a runtime case."""
    if case.problem == "balanced_blobs":
        X, y = make_blobs(
            n_samples=case.n_samples,
            n_features=case.n_features,
            centers=case.n_clusters,
            cluster_std=case.cluster_std,
            random_state=random_state,
        )
        return X.astype(np.float32), y.astype(np.int32)

    if case.problem != "zipf_blobs":
        raise KeyError(f"unknown runtime problem {case.problem!r}")

    rng = np.random.default_rng(random_state)
    sizes = _zipf_sizes(
        case.n_samples,
        case.n_clusters,
        case.zipf_alpha,
        rng,
    )
    centers = rng.normal(
        scale=10.0,
        size=(case.n_clusters, case.n_features),
    )

    X_parts = []
    y_parts = []
    for label, size in enumerate(sizes):
        X_parts.append(
            rng.normal(
                loc=centers[label],
                scale=case.cluster_std,
                size=(size, case.n_features),
            )
        )
        y_parts.append(np.full(size, label, dtype=np.int32))

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts)
    order = rng.permutation(case.n_samples)
    return X[order], y[order]


def default_runtime_cases(aggressive: bool = False) -> list[RuntimeCase]:
    """Return the three default one-dimensional scaling studies."""
    size_values = [10_000, 30_000, 100_000, 300_000, 1_000_000]
    joint_values = [10_000, 30_000, 100_000, 300_000]
    if aggressive:
        size_values.append(3_000_000)
        joint_values.append(1_000_000)

    cases = []

    # A. Dataset-size scaling: easy, balanced, low cluster count/dimension.
    for n_samples in size_values:
        cases.append(RuntimeCase(
            experiment="vary_n_fixed_representatives",
            problem="balanced_blobs",
            n_samples=n_samples,
            n_clusters=8,
            n_features=20,
            n_representatives=500,
            repeats=3 if n_samples <= 100_000 else 1,
            description="Balanced 8-cluster, 20-dimensional blobs; 500 representatives.",
        ))

    # B. Representative-count scaling: imbalanced, low cluster count/high dimension.
    representative_values = [100, 300, 1_000, 3_000, 10_000]
    for i, n_representatives in enumerate(representative_values):
        cases.append(RuntimeCase(
            experiment="vary_representatives_fixed_n",
            problem="zipf_blobs",
            n_samples=100_000,
            n_clusters=8,
            n_features=100,
            n_representatives=n_representatives,
            repeats=3 if n_representatives <= 1_000 else 1,
            include_baselines=(i == 0),
            description="Zipf-sized 8-cluster, 100-dimensional blobs; n fixed at 100,000.",
        ))

    # C. Joint scaling: imbalanced, many clusters/high dimension, fixed 2% rate.
    for n_samples in joint_values:
        cases.append(RuntimeCase(
            experiment="vary_n_and_representatives_2pct",
            problem="zipf_blobs",
            n_samples=n_samples,
            n_clusters=64,
            n_features=100,
            n_representatives=max(64, ceil(0.02 * n_samples)),
            repeats=3 if n_samples <= 100_000 else 1,
            description="Zipf-sized 64-cluster, 100-dimensional blobs; representatives are 2% of n.",
        ))

    return cases


def skip_reason(case: RuntimeCase, method_name: str) -> str | None:
    """Explicit truncations for methods that become impractical.

    These are runtime guards, not memory estimates.  Missing points are retained
    in the result table as skipped rows with the reason shown.
    """
    n = case.n_samples
    r = case.n_representatives

    if method_name == "scalar_fps_voronoi":
        if case.experiment == "vary_n_fixed_representatives" and n > 300_000:
            return "FPS truncated above 300,000 rows"
        if case.experiment == "vary_representatives_fixed_n" and r > 300:
            return "FPS truncated above 300 representatives in 100 dimensions"
        if case.experiment == "vary_n_and_representatives_2pct" and n > 30_000:
            return "FPS truncated above 30,000 rows at a 2% representative rate"

    if case.experiment == "vary_representatives_fixed_n":
        if method_name in {
            "scalar_kmeans_voronoi",
            "scalar_kmeans_knn",
            "scalar_kmeans_classifier",
            "scalar_random_knn",
            "scalar_coreset_voronoi",
        } and r > 3_000:
            return "method truncated above 3,000 representatives in the high-dimensional sweep"

    if case.experiment == "vary_n_and_representatives_2pct":
        if method_name == "kmeans" and n > 100_000:
            return "full KMeans truncated above 100,000 rows in the 64-cluster sweep"
        if method_name in {
            "scalar_kmeans_voronoi",
            "scalar_kmeans_knn",
            "scalar_kmeans_classifier",
            "scalar_random_knn",
            "scalar_coreset_voronoi",
        } and n > 100_000:
            return "method truncated above 100,000 rows in the joint high-dimensional sweep"

    if (
        case.experiment == "vary_n_fixed_representatives"
        and method_name == "kmeans"
        and n > 1_000_000
    ):
        return "full KMeans truncated above 1,000,000 rows"

    return None


def _case_id(case: RuntimeCase) -> str:
    payload = json.dumps(case.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _result_key(row: dict[str, Any]):
    return (
        row["case_id"],
        row["method"],
        int(row["repeat"]),
    )


def _load_rows(path: Path):
    if not path.exists():
        return []
    return list(json.loads(path.read_text()))


def _atomic_write(path: Path, text: str):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _write_csv(path: Path, rows):
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_runtime_results(rows, results_dir):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        results_dir / "runtime_results.json",
        json.dumps(rows, indent=2),
    )
    _write_csv(results_dir / "runtime_results.csv", rows)


def warmup_runtime_methods(
    method_names=ALL_METHODS,
    *,
    n_neighbors: int = 7,
    random_state: int = 0,
):
    """Run tiny untimed fits so JIT/import overhead does not affect first points."""
    case = RuntimeCase(
        experiment="warmup",
        problem="balanced_blobs",
        n_samples=2_000,
        n_clusters=8,
        n_features=20,
        n_representatives=100,
        repeats=1,
    )
    X, _ = make_runtime_dataset(case, random_state=random_state)
    catalog = available_method_configs(
        n_representatives=case.n_representatives,
        n_neighbors=n_neighbors,
    )
    for method_name in method_names:
        estimator = catalog[method_name].make_estimator(
            n_clusters=case.n_clusters,
            n_samples=case.n_samples,
            random_state=random_state,
        )
        estimator.fit(X)
        del estimator
    del X
    gc.collect()


def run_runtime_benchmark(
    cases: list[RuntimeCase],
    *,
    method_names=ALL_METHODS,
    results_dir: str | Path = "benchmark_runs/runtime",
    n_neighbors: int = 7,
    random_state: int = 0,
    resume: bool = True,
    fail_fast: bool = False,
):
    """Run and checkpoint the runtime benchmark."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "runtime_results.json"
    rows = _load_rows(results_path) if resume else []

    valid_case_ids = {_case_id(case) for case in cases}
    valid_methods = set(method_names)
    rows = [
        row for row in rows
        if row.get("case_id") in valid_case_ids
        and row.get("method") in valid_methods
    ]

    # Retain only the most recent row for each completed combination.
    deduplicated = {}
    for row in rows:
        deduplicated[_result_key(row)] = row
    rows = list(deduplicated.values())

    completed = {
        _result_key(row)
        for row in rows
        if row.get("status") in {"ok", "skipped"}
    }

    for case in cases:
        case_id = _case_id(case)
        methods_for_case = list(SCALAR_METHODS)
        if case.include_baselines:
            methods_for_case = list(BASELINE_METHODS) + methods_for_case
        methods_for_case = [name for name in method_names if name in methods_for_case]

        pending = [
            (method_name, repeat)
            for repeat in range(case.repeats)
            for method_name in methods_for_case
            if (case_id, method_name, repeat) not in completed
        ]
        if not pending:
            print(f"resume: {case.experiment} n={case.n_samples:,} complete", flush=True)
            continue

        generation_start = time.perf_counter()
        X, y = make_runtime_dataset(case, random_state=random_state)
        generation_time = time.perf_counter() - generation_start
        dataset_mb = (X.nbytes + y.nbytes) / 1_000_000

        catalog = available_method_configs(
            n_representatives=case.n_representatives,
            n_neighbors=n_neighbors,
        )

        for method_name, repeat in pending:
            seed = random_state + repeat
            reason = skip_reason(case, method_name)
            row = {
                **case.to_dict(),
                "case_id": case_id,
                "method": method_name,
                "repeat": repeat,
                "random_state": seed,
                "case_n_representatives": case.n_representatives,
                "n_representatives": (
                    None
                    if method_name in BASELINE_METHODS
                    else case.n_representatives
                ),
                "representative_rate": (
                    None
                    if method_name in BASELINE_METHODS
                    else case.n_representatives / case.n_samples
                ),
                "dataset_generation_time_sec": generation_time,
                "dataset_mb": dataset_mb,
                "status": "ok",
            }

            if reason is not None:
                row.update({"status": "skipped", "error": reason})
                rows.append(row)
                completed.add((case_id, method_name, repeat))
                write_runtime_results(rows, results_dir)
                continue

            print(
                f"experiment={case.experiment} "
                f"n={case.n_samples:,} "
                f"d={case.n_features} "
                f"k={case.n_clusters} "
                f"reps={case.n_representatives:,} "
                f"method={method_name} "
                f"repeat={repeat}",
                flush=True,
            )

            caught = None
            try:
                estimator = catalog[method_name].make_estimator(
                    n_clusters=case.n_clusters,
                    n_samples=case.n_samples,
                    random_state=seed,
                )
                start = time.perf_counter()
                estimator.fit(X)
                wall_time = time.perf_counter() - start
                labels = np.asarray(estimator.labels_)
                row.update({
                    "wall_time_sec": wall_time,
                    "ari": float(adjusted_rand_score(y, labels)),
                })
                del estimator, labels
            except Exception as exc:
                row.update({"status": "error", "error": repr(exc)})
                caught = exc

            rows.append(row)
            if row["status"] in {"ok", "skipped"}:
                completed.add((case_id, method_name, repeat))
            write_runtime_results(rows, results_dir)
            gc.collect()

            if caught is not None and fail_fast:
                raise caught

        del X, y
        gc.collect()

    write_runtime_results(rows, results_dir)
    return rows
