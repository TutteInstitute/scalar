from .core import ClusterScalar
from .downsampling import (
    RandomDownsampler,
    KMeansDownsampler,
    SubmodularDownsampler,
    UMAPDownsampler,
    FarthestPointDownsampler,
    LightweightCoresetDownsampler,
    GridDownsampler,
)
from .upsampling import (
    VoronoiUpsampler,
    KNNUpsampler,
    ApproximateKNNUpsampler,
    LabelPropagationUpsampler,  # backward-compat alias
    GraphLabelPropagationUpsampler,
    BayesianLabelPropagationUpsampler,
    LabelSpreadingUpsampler,
    ClassifierUpsampler,
)

__all__ = [
    "ClusterScalar",
    "RandomDownsampler",
    "KMeansDownsampler",
    "SubmodularDownsampler",
    "UMAPDownsampler",
    "FarthestPointDownsampler",
    "LightweightCoresetDownsampler",
    "GridDownsampler",
    "VoronoiUpsampler",
    "KNNUpsampler",
    "ApproximateKNNUpsampler",
    "LabelPropagationUpsampler",
    "GraphLabelPropagationUpsampler",
    "BayesianLabelPropagationUpsampler",
    "LabelSpreadingUpsampler",
    "ClassifierUpsampler",
]
