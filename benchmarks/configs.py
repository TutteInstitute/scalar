"""Small JSON-friendly benchmark configs for SCALAR."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable
import importlib
import json
from math import ceil


@dataclass
class DatasetConfig:
    name: str
    loader: str
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    tags: tuple[str, ...] = ()
    sparse: bool = False
    n_clusters: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    resample_each_repeat: bool = False

    def load(self, *, random_state: int | None = None):
        params = dict(self.params)
        if random_state is not None and "random_state" not in params and "synthetic" in self.tags:
            params["random_state"] = random_state
        return _resolve(self.loader)(**params)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DatasetConfig":
        d = dict(d)
        d["tags"] = tuple(d.get("tags", ()))
        return cls(**d)


@dataclass
class MethodConfig:
    name: str
    factory: str
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    tags: tuple[str, ...] = ()
    supports_sparse: bool = False
    representative_rate: float | None = None
    max_representatives: int | None = None

    def resolve_n_representatives(
        self,
        *,
        n_samples: int | None,
        n_clusters: int,
    ) -> int | None:
        """Resolve a relative or absolute representative budget."""
        if self.representative_rate is None:
            value = self.params.get("n_representatives")
            if value is None:
                return None
            n_representatives = int(value)
        else:
            if n_samples is None:
                raise ValueError(
                    "n_samples is required for a relative representative rate"
                )
            if not 0 < self.representative_rate <= 1:
                raise ValueError("representative_rate must be in (0, 1]")
            n_representatives = ceil(self.representative_rate * n_samples)

        if self.max_representatives is not None:
            if self.max_representatives < n_clusters:
                raise ValueError(
                    "max_representatives must be at least n_clusters"
                )
            n_representatives = min(
                n_representatives,
                self.max_representatives,
            )

        if n_samples is not None:
            n_representatives = min(n_representatives, n_samples)
        return max(n_clusters, n_representatives)

    def make_estimator(
        self,
        *,
        n_clusters: int,
        n_samples: int | None = None,
        random_state: int | None = None,
    ):
        params = dict(self.params)
        n_representatives = self.resolve_n_representatives(
            n_samples=n_samples,
            n_clusters=n_clusters,
        )
        if n_representatives is not None:
            params["n_representatives"] = n_representatives
        params.setdefault("n_clusters", n_clusters)
        if random_state is not None:
            params.setdefault("random_state", random_state)
        return _resolve(self.factory)(**params)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MethodConfig":
        d = dict(d)
        d["tags"] = tuple(d.get("tags", ()))
        return cls(**d)


def _resolve(path: str) -> Callable:
    module_name, object_name = path.split(":", 1)
    return getattr(importlib.import_module(module_name), object_name)


def load_synthetic(name: str, **params):
    """Load one named problem from ``benchmarks.synthetic``."""
    from benchmarks.synthetic import PROBLEMS

    return PROBLEMS[name](**params)


def load_original_blobs(
    *,
    n_samples: int = 20_000,
    n_features: int = 20,
    centers: int = 8,
    cluster_std: float = 2.5,
    random_state: int | None = 42,
):
    """Blob problem used in the original benchmark notebook."""
    from sklearn.datasets import make_blobs

    return make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=centers,
        cluster_std=cluster_std,
        random_state=random_state,
    )


def load_original_moons(
    *,
    n_samples: int = 20_000,
    noise: float = 0.08,
    random_state: int | None = 42,
):
    """Moon problem used in the original benchmark notebook."""
    from sklearn.datasets import make_moons

    return make_moons(n_samples=n_samples, noise=noise, random_state=random_state)


def original_notebook_dataset_configs(
    *,
    n_samples: int = 20_000,
) -> list[DatasetConfig]:
    """Exact dataset anchors from the original benchmark notebook."""
    return [
        DatasetConfig(
            name="original_blobs",
            loader="benchmarks.configs:load_original_blobs",
            params={"n_samples": n_samples},
            tags=("synthetic", "dense", "original"),
            description="Original benchmark blobs: 8 centers, 20 features, std=2.5.",
            n_clusters=8,
            resample_each_repeat=True,
        ),
        DatasetConfig(
            name="original_moons",
            loader="benchmarks.configs:load_original_moons",
            params={"n_samples": n_samples},
            tags=("synthetic", "dense", "original", "nonconvex"),
            description="Original benchmark moons: noise=0.08.",
            n_clusters=2,
            resample_each_repeat=True,
        ),
    ]

def default_dataset_configs(
    *,
    n_samples: int = 20_000,
    n_features: int = 2,
    n_clusters: int = 20,
) -> list[DatasetConfig]:
    """Small synthetic subset for quick notebook runs."""
    return expanded_dataset_configs(
        n_samples=n_samples,
        n_features=n_features,
        n_clusters=n_clusters,
        include_sparse=False,
    )[:5]


def sparse_dataset_configs(
    *,
    n_samples: int = 20_000,
    n_features: int = 5_000,
    n_clusters: int = 25,
) -> list[DatasetConfig]:
    return [
        DatasetConfig(
            name="sparse_block",
            loader="benchmarks.configs:load_synthetic",
            params={
                "name": "sparse_block_matrix",
                "n_samples": n_samples,
                "n_clusters": n_clusters,
                "n_features": n_features,
            },
            tags=("synthetic", "sparse", "counts"),
            sparse=True,
            description="Sparse count matrix with cluster-specific feature blocks.",
            n_clusters=n_clusters,
            resample_each_repeat=True,
        )
    ]


def expanded_dataset_configs(
    *,
    n_samples: int = 20_000,
    n_features: int = 20,
    n_clusters: int = 20,
    include_sparse: bool = False,
) -> list[DatasetConfig]:
    """Synthetic accuracy suite used by the benchmark notebook."""
    specs = [
        (
            "zipf_anisotropic",
            "zipf_anisotropic_blobs",
            {
                "n_clusters": n_clusters,
                "n_features": n_features,
                "center_scale": 8.0,
                "aspect": 40.0,
            },
            ("synthetic", "dense", "imbalanced", "anisotropic"),
            "Zipfian sizes with overlapping elongated Gaussian clusters.",
            n_clusters,
        ),
        (
            "giant_plus_tiny",
            "giant_plus_tiny_blobs",
            {},
            ("synthetic", "dense", "rare-clusters"),
            "One giant cluster plus many nearby tiny clusters.",
            26,
        ),
        (
            "varying_density",
            "varying_density_blobs",
            {
                "n_clusters": n_clusters,
                "n_features": n_features,
                "center_scale": 2.0,
                "max_scale": 4.0,
            },
            ("synthetic", "dense", "varying-density"),
            "Imbalanced clusters with strongly varying density and overlap.",
            n_clusters,
        ),
        (
            "rings_varying_density",
            "rings_varying_density",
            {},
            ("synthetic", "dense", "nonconvex"),
            "Nested rings with imbalanced ring sizes.",
            5,
        ),
        (
            "curved",
            "curved_ribbons",
            {},
            ("synthetic", "dense", "curved"),
            "Long curved clusters where spherical assumptions are poor.",
            6,
        ),
        (
            "moon_segments",
            "moon_segments",
            {},
            ("synthetic", "dense", "nonconvex"),
            "Two moons split into local arc-segment clusters.",
            16,
        ),
        (
            "bridge_blobs",
            "bridge_blobs",
            {},
            ("synthetic", "dense", "noise", "bridge"),
            "Two dense blobs connected by background/noise bridge points.",
            2,
        ),
        (
            "nested_circles_and_blob",
            "nested_circles_and_blob",
            {},
            ("synthetic", "dense", "nonconvex"),
            "Central blob plus several surrounding ring clusters.",
            5,
        ),
        (
            "duplicate_heavy",
            "duplicate_heavy_blobs",
            {"n_clusters": n_clusters},
            ("synthetic", "dense", "duplicates"),
            "Many exact or near-exact duplicate rows.",
            n_clusters,
        ),
        (
            "high_dim_low_rank",
            "high_dim_low_rank_blobs",
            {"n_clusters": n_clusters, "n_features": 100, "n_latent": 5},
            ("synthetic", "dense", "high-dimensional"),
            "100-dimensional observations with five-dimensional cluster structure.",
            n_clusters,
        ),
        (
            "outliers_plus_clusters",
            "outliers_plus_clusters",
            {"n_clusters": 12},
            ("synthetic", "dense", "noise", "outliers"),
            "Anisotropic clusters plus uniform background noise.",
            12,
        ),
    ]

    datasets = [
        DatasetConfig(
            name=display_name,
            loader="benchmarks.configs:load_synthetic",
            params={"name": problem_name, "n_samples": n_samples, **params},
            tags=tags,
            description=description,
            n_clusters=expected_clusters,
            resample_each_repeat=True,
        )
        for display_name, problem_name, params, tags, description, expected_clusters in specs
    ]
    if include_sparse:
        datasets.extend(sparse_dataset_configs(n_samples=n_samples, n_clusters=n_clusters))
    return datasets


def make_vanilla_kmeans(*, n_clusters: int, random_state: int | None = None, n_init: int = 10):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)


def make_minibatch_kmeans(*, n_clusters: int, random_state: int | None = None, batch_size: int = 2048, n_init: int = 3):
    from sklearn.cluster import MiniBatchKMeans
    return MiniBatchKMeans(n_clusters=n_clusters, batch_size=batch_size, n_init=n_init, random_state=random_state)


def _kmeans_clusterer(n_clusters: int, random_state: int | None = None, n_init: int = 10):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)


def _classifier(random_state: int | None = None, n_estimators: int = 100):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )


def make_scalar_kmeans_voronoi(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500):
    from scalar import ClusterScalar, KMeansDownsampler, VoronoiUpsampler
    return ClusterScalar(
        downsampler=KMeansDownsampler(n_clusters=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=VoronoiUpsampler(),
    )


def make_scalar_kmeans_knn(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500, n_neighbors: int = 5, query_batch_size: int | None = 100_000):
    from scalar import ClusterScalar, KMeansDownsampler, KNNUpsampler
    return ClusterScalar(
        downsampler=KMeansDownsampler(n_clusters=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=KNNUpsampler(
            n_neighbors=n_neighbors,
            query_batch_size=query_batch_size,
        ),
    )


def make_scalar_kmeans_classifier(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500, n_estimators: int = 100, prediction_batch_size: int | None = 100_000):
    from scalar import ClassifierUpsampler, ClusterScalar, KMeansDownsampler
    return ClusterScalar(
        downsampler=KMeansDownsampler(n_clusters=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=ClassifierUpsampler(
            estimator=_classifier(random_state, n_estimators=n_estimators),
            store_probabilities=False,
            prediction_batch_size=prediction_batch_size,
        ),
    )

def make_scalar_random_voronoi(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500):
    from scalar import ClusterScalar, RandomDownsampler, VoronoiUpsampler
    return ClusterScalar(
        downsampler=RandomDownsampler(n_samples=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=VoronoiUpsampler(),
    )


def make_scalar_random_knn(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500, n_neighbors: int = 5, query_batch_size: int | None = 100_000):
    from scalar import ClusterScalar, KNNUpsampler, RandomDownsampler
    return ClusterScalar(
        downsampler=RandomDownsampler(n_samples=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=KNNUpsampler(
            n_neighbors=n_neighbors,
            query_batch_size=query_batch_size,
        ),
    )


def make_scalar_random_classifier(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500, n_estimators: int = 100, prediction_batch_size: int | None = 100_000):
    from scalar import ClassifierUpsampler, ClusterScalar, RandomDownsampler
    return ClusterScalar(
        downsampler=RandomDownsampler(n_samples=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=ClassifierUpsampler(
            estimator=_classifier(random_state, n_estimators=n_estimators),
            store_probabilities=False,
            prediction_batch_size=prediction_batch_size,
        ),
    )

def make_scalar_fps_voronoi(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500):
    from scalar import ClusterScalar, FarthestPointDownsampler, VoronoiUpsampler
    return ClusterScalar(
        downsampler=FarthestPointDownsampler(n_samples=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=VoronoiUpsampler(),
    )


def make_scalar_coreset_voronoi(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500):
    from scalar import ClusterScalar, LightweightCoresetDownsampler, VoronoiUpsampler
    return ClusterScalar(
        downsampler=LightweightCoresetDownsampler(
            n_samples=n_representatives,
            random_state=random_state,
        ),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=VoronoiUpsampler(),
    )


def make_scalar_fps_knn(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500, n_neighbors: int = 5, query_batch_size: int | None = 100_000):
    from scalar import ClusterScalar, FarthestPointDownsampler, KNNUpsampler
    return ClusterScalar(
        downsampler=FarthestPointDownsampler(n_samples=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=KNNUpsampler(
            n_neighbors=n_neighbors,
            query_batch_size=query_batch_size,
        ),
    )


def make_scalar_fps_classifier(*, n_clusters: int, random_state: int | None = None, n_representatives: int = 500, n_estimators: int = 100, prediction_batch_size: int | None = 100_000):
    from scalar import ClassifierUpsampler, ClusterScalar, FarthestPointDownsampler
    return ClusterScalar(
        downsampler=FarthestPointDownsampler(n_samples=n_representatives, random_state=random_state),
        clusterer=_kmeans_clusterer(n_clusters, random_state),
        upsampler=ClassifierUpsampler(
            estimator=_classifier(random_state, n_estimators=n_estimators),
            store_probabilities=False,
            prediction_batch_size=prediction_batch_size,
        ),
    )

def make_hdbscan_original(
    *,
    n_clusters: int | None = None,
    random_state: int | None = None,
    min_samples: int = 5,
    min_cluster_size: int = 15,
):
    from sklearn.cluster import HDBSCAN

    return HDBSCAN(min_samples=min_samples, min_cluster_size=min_cluster_size)


def make_scalar_hdbscan_original(
    *,
    n_clusters: int | None = None,
    random_state: int | None = None,
    n_representatives: int = 300,
    n_neighbors: int = 7,
    min_samples: int = 5,
    min_cluster_size: int = 15,
):
    from sklearn.cluster import HDBSCAN
    from scalar import ClusterScalar, KMeansDownsampler, KNNUpsampler

    return ClusterScalar(
        downsampler=KMeansDownsampler(
            n_clusters=n_representatives,
            random_state=random_state,
        ),
        clusterer=HDBSCAN(
            min_samples=min_samples,
            min_cluster_size=min_cluster_size,
        ),
        upsampler=KNNUpsampler(n_neighbors=n_neighbors),
    )


def original_hdbscan_method_configs() -> list[MethodConfig]:
    """Optional HDBSCAN configs from the original moon benchmark."""
    return [
        MethodConfig(
            name="hdbscan_original",
            factory="benchmarks.configs:make_hdbscan_original",
            params={"min_samples": 5, "min_cluster_size": 15},
            tags=("original", "baseline", "hdbscan"),
            description="Vanilla HDBSCAN used in the original moon benchmark.",
        ),
        MethodConfig(
            name="scalar_hdbscan_original",
            factory="benchmarks.configs:make_scalar_hdbscan_original",
            params={
                "n_representatives": 300,
                "n_neighbors": 7,
                "min_samples": 5,
                "min_cluster_size": 15,
            },
            tags=("original", "scalar", "hdbscan"),
            description="KMeans representatives, HDBSCAN, and 7-NN upsampling.",
        ),
    ]

def available_method_configs(
    n_representatives: int = 500,
    n_neighbors: int = 5,
    representative_rate: float | None = None,
    max_representatives: int | None = None,
    query_batch_size: int | None = 100_000,
) -> dict[str, MethodConfig]:
    """Return all named method configs known to this file.

    To add a new method, add one factory above and one entry here. The notebook
    can then include it by adding its name to ``METHOD_NAMES``.
    """
    configs = {
        "kmeans": MethodConfig(
            name="kmeans",
            factory="benchmarks.configs:make_vanilla_kmeans",
            tags=("baseline", "dense"),
            description="Vanilla sklearn KMeans on the full dataset.",
        ),
        "minibatch_kmeans": MethodConfig(
            name="minibatch_kmeans",
            factory="benchmarks.configs:make_minibatch_kmeans",
            tags=("baseline", "dense", "sparse-ready"),
            supports_sparse=True,
            description="Vanilla sklearn MiniBatchKMeans on the full dataset.",
        ),
        "scalar_kmeans_voronoi": MethodConfig(
            name="scalar_kmeans_voronoi",
            factory="benchmarks.configs:make_scalar_kmeans_voronoi",
            params={"n_representatives": n_representatives},
            tags=("scalar", "downsample:kmeans", "upsample:voronoi", "dense"),
            description="KMeans representatives, KMeans clusterer, Voronoi upsampling.",
        ),
        "scalar_kmeans_knn": MethodConfig(
            name="scalar_kmeans_knn",
            factory="benchmarks.configs:make_scalar_kmeans_knn",
            params={
                "n_representatives": n_representatives,
                "n_neighbors": n_neighbors,
                "query_batch_size": query_batch_size,
            },
            tags=("scalar", "downsample:kmeans", "upsample:knn", "dense"),
            description="KMeans representatives, KMeans clusterer, kNN upsampling.",
        ),
        "scalar_kmeans_classifier": MethodConfig(
            name="scalar_kmeans_classifier",
            factory="benchmarks.configs:make_scalar_kmeans_classifier",
            params={"n_representatives": n_representatives},
            tags=("scalar", "downsample:kmeans", "upsample:classifier", "dense"),
            description="KMeans representatives, KMeans clusterer, random-forest classifier upsampling.",
        ),
        "scalar_random_voronoi": MethodConfig(
            name="scalar_random_voronoi",
            factory="benchmarks.configs:make_scalar_random_voronoi",
            params={"n_representatives": n_representatives},
            tags=("scalar", "downsample:random", "upsample:voronoi", "dense"),
            description="Random representatives, KMeans clusterer, Voronoi upsampling.",
        ),
        "scalar_random_knn": MethodConfig(
            name="scalar_random_knn",
            factory="benchmarks.configs:make_scalar_random_knn",
            params={
                "n_representatives": n_representatives,
                "n_neighbors": n_neighbors,
                "query_batch_size": query_batch_size,
            },
            tags=("scalar", "downsample:random", "upsample:knn", "dense"),
            description="Random representatives, KMeans clusterer, kNN upsampling.",
        ),
        "scalar_random_classifier": MethodConfig(
            name="scalar_random_classifier",
            factory="benchmarks.configs:make_scalar_random_classifier",
            params={"n_representatives": n_representatives},
            tags=("scalar", "downsample:random", "upsample:classifier", "dense"),
            description="Random representatives, KMeans clusterer, random-forest classifier upsampling.",
        ),
        "scalar_fps_voronoi": MethodConfig(
            name="scalar_fps_voronoi",
            factory="benchmarks.configs:make_scalar_fps_voronoi",
            params={"n_representatives": n_representatives},
            tags=("scalar", "downsample:fps", "upsample:voronoi", "dense"),
            description="Farthest-point representatives, KMeans clusterer, Voronoi upsampling.",
        ),
        "scalar_coreset_voronoi": MethodConfig(
            name="scalar_coreset_voronoi",
            factory="benchmarks.configs:make_scalar_coreset_voronoi",
            params={"n_representatives": n_representatives},
            tags=("scalar", "downsample:coreset", "upsample:voronoi", "dense"),
            description="Lightweight coreset representatives, KMeans clusterer, Voronoi upsampling.",
        ),
        "scalar_fps_knn": MethodConfig(
            name="scalar_fps_knn",
            factory="benchmarks.configs:make_scalar_fps_knn",
            params={
                "n_representatives": n_representatives,
                "n_neighbors": n_neighbors,
                "query_batch_size": query_batch_size,
            },
            tags=("scalar", "downsample:fps", "upsample:knn", "dense"),
            description="Farthest-point representatives, KMeans clusterer, kNN upsampling.",
        ),
        "scalar_fps_classifier": MethodConfig(
            name="scalar_fps_classifier",
            factory="benchmarks.configs:make_scalar_fps_classifier",
            params={"n_representatives": n_representatives},
            tags=("scalar", "downsample:fps", "upsample:classifier", "dense"),
            description="Farthest-point representatives, KMeans clusterer, random-forest classifier upsampling.",
        ),
    }

    for config in configs.values():
        if "scalar" not in config.tags:
            continue
        if representative_rate is not None:
            config.params.pop("n_representatives", None)
            config.representative_rate = representative_rate
        config.max_representatives = max_representatives
    return configs

def default_method_configs(
    n_representatives: int = 500,
    *,
    n_neighbors: int = 5,
    max_representatives: int | None = None,
    names: list[str] | tuple[str, ...] | None = None,
) -> list[MethodConfig]:
    catalog = available_method_configs(
        n_representatives=n_representatives,
        n_neighbors=n_neighbors,
        max_representatives=max_representatives,
    )
    if names is None:
        names = [
            "kmeans",
            "minibatch_kmeans",
            "scalar_kmeans_voronoi",
            "scalar_kmeans_knn",
            "scalar_kmeans_classifier",
            "scalar_random_knn",
            "scalar_random_classifier",
            "scalar_fps_voronoi",
            "scalar_coreset_voronoi",
        ]
    missing = [name for name in names if name not in catalog]
    if missing:
        choices = ", ".join(sorted(catalog))
        raise KeyError(f"unknown method config(s) {missing}; choices: {choices}")
    return [catalog[name] for name in names]


def write_config_files(out_dir: str | Path, datasets: list[DatasetConfig], methods: list[MethodConfig]):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets_path = out_dir / "datasets.json"
    methods_path = out_dir / "methods.json"
    datasets_path.write_text(json.dumps([d.to_dict() for d in datasets], indent=2))
    methods_path.write_text(json.dumps([m.to_dict() for m in methods], indent=2))
    return datasets_path, methods_path


def read_dataset_configs(path: str | Path) -> list[DatasetConfig]:
    return [DatasetConfig.from_dict(x) for x in json.loads(Path(path).read_text())]


def read_method_configs(path: str | Path) -> list[MethodConfig]:
    return [MethodConfig.from_dict(x) for x in json.loads(Path(path).read_text())]

# ---------------------------------------------------------------------------
# Real-data benchmark configs
# ---------------------------------------------------------------------------


def load_real(name: str, **params):
    """Load one dataset from ``benchmarks.prep_benchmark_data``."""
    from benchmarks.prep_benchmark_data import make_dataset

    return make_dataset(name, **params)


def default_real_dataset_configs(
    *,
    data_dir: str | Path = "benchmark_data",
    fashion_n_components: int | None = 50,
    kdd_percent10: bool = True,
) -> list[DatasetConfig]:
    """Automatically downloaded real-data benchmarks."""
    data_dir = str(data_dir)
    fashion_representation = (
        "784 scaled pixel features"
        if fashion_n_components is None
        else f"{fashion_n_components}-component PCA of scaled pixels"
    )
    kdd_version = "10% subset" if kdd_percent10 else "full dataset"

    return [
        DatasetConfig(
            name="fashion_mnist",
            loader="benchmarks.configs:load_real",
            params={
                "name": "fashion_mnist",
                "data_dir": data_dir,
                "n_components": fashion_n_components,
            },
            tags=("real", "dense", "image", "balanced", "familiar"),
            description=(
                "Fashion-MNIST: 70k labelled 28x28 images; default representation "
                "is 50-dimensional PCA."
            ),
            n_clusters=10,
            metadata={
                "source": "Fashion-MNIST via OpenML",
                "version": "OpenML version 1",
                "representation": fashion_representation,
                "preprocessing": "pixel values divided by 255; optional randomized PCA",
                "reference_labels": "10 apparel classes",
            },
        ),
        DatasetConfig(
            name="covtype",
            loader="benchmarks.configs:load_real",
            params={"name": "covtype", "data_dir": data_dir},
            tags=("real", "dense", "tabular", "imbalanced"),
            description="Covertype: 581k rows, 54 features, 7 cover classes.",
            n_clusters=7,
            metadata={
                "source": "UCI Covertype via sklearn fetch_covtype",
                "version": "sklearn dataset snapshot",
                "representation": "54 tabular features",
                "preprocessing": "10 continuous features standardized; 44 indicators unchanged",
                "reference_labels": "7 forest-cover classes",
            },
        ),
        DatasetConfig(
            name="kddcup99_10pct" if kdd_percent10 else "kddcup99_full",
            loader="benchmarks.configs:load_real",
            params={
                "name": "kddcup99",
                "data_dir": data_dir,
                "percent10": kdd_percent10,
            },
            tags=("real", "dense", "tabular", "imbalanced", "duplicates"),
            description="KDD Cup 1999 with numeric scaling and one-hot categoricals.",
            n_clusters=23,
            metadata={
                "source": "KDD Cup 1999 via sklearn fetch_kddcup99",
                "version": kdd_version,
                "representation": "standardized numeric plus one-hot categorical features",
                "preprocessing": "numeric standardization; one-hot encoding of 3 categorical fields",
                "reference_labels": "23 normal/attack labels",
            },
        ),
    ]


def prepared_real_dataset_config(
    name: str,
    path: str | Path,
    *,
    description: str = "",
    tags: tuple[str, ...] = (),
    n_clusters: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> DatasetConfig:
    """Config for a labelled dense NPZ produced by the prep module."""
    return DatasetConfig(
        name=name,
        loader="benchmarks.configs:load_real",
        params={"name": "prepared", "path": str(path)},
        tags=("real", "dense", *tags),
        description=description,
        n_clusters=n_clusters,
        metadata=dict(metadata or {}),
    )


def single_cell_dataset_configs(
    *,
    allen_mouse_brain_path: str | Path | None = None,
    tabula_sapiens_path: str | Path | None = None,
    hlca_path: str | Path | None = None,
) -> list[DatasetConfig]:
    """Optional large labelled single-cell embeddings prepared as NPZ files."""
    datasets = []
    if allen_mouse_brain_path is not None:
        datasets.append(prepared_real_dataset_config(
            "allen_mouse_brain",
            allen_mouse_brain_path,
            tags=("single-cell", "mouse", "brain", "very-large"),
            description="Allen whole-mouse-brain published UMAP with subclass labels.",
            n_clusters=338,
            metadata={
                "source": "Allen Brain Cell Atlas WMB-10X",
                "version": "20241115 release",
                "representation": "published whole-brain 2D UMAP",
                "preprocessing": "Allen published embedding; shuffled and stored as float32",
                "reference_labels": "Allen subclass taxonomy (338 labels)",
            },
        ))
    if tabula_sapiens_path is not None:
        datasets.append(prepared_real_dataset_config(
            "tabula_sapiens",
            tabula_sapiens_path,
            tags=("single-cell", "human", "multi-organ", "very-large"),
            description="Tabula Sapiens embedding with existing cell-type labels.",
            metadata={
                "source": "Tabula Sapiens",
                "version": "user-supplied prepared release",
                "representation": "user-supplied prepared embedding",
                "preprocessing": "recorded by the dataset preparer",
                "reference_labels": "user-supplied cell-type labels",
            },
        ))
    if hlca_path is not None:
        datasets.append(prepared_real_dataset_config(
            "human_lung_cell_atlas",
            hlca_path,
            tags=("single-cell", "human", "lung", "very-large"),
            description="Integrated Human Lung Cell Atlas embedding with consensus labels.",
            metadata={
                "source": "Human Lung Cell Atlas",
                "version": "user-supplied prepared release",
                "representation": "user-supplied integrated embedding",
                "preprocessing": "recorded by the dataset preparer",
                "reference_labels": "user-supplied consensus cell-type labels",
            },
        ))
    return datasets


def real_dataset_configs(
    *,
    data_dir: str | Path = "benchmark_data",
    fashion_n_components: int | None = 50,
    kdd_percent10: bool = True,
    allen_mouse_brain_path: str | Path | None = None,
    tabula_sapiens_path: str | Path | None = None,
    hlca_path: str | Path | None = None,
) -> list[DatasetConfig]:
    """Default real datasets plus any supplied single-cell embeddings."""
    datasets = default_real_dataset_configs(
        data_dir=data_dir,
        fashion_n_components=fashion_n_components,
        kdd_percent10=kdd_percent10,
    )
    datasets.extend(single_cell_dataset_configs(
        allen_mouse_brain_path=allen_mouse_brain_path,
        tabula_sapiens_path=tabula_sapiens_path,
        hlca_path=hlca_path,
    ))
    return datasets
