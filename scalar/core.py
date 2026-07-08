import inspect
import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin, clone
from sklearn.utils.validation import check_array


class ClusterScalar(ClusterMixin, BaseEstimator):
    """
    Meta-estimator to scale clustering algorithms using a
    Downsampler -> Clusterer -> Upsampler pipeline.
    """

    def __init__(self, clusterer, downsampler, upsampler):
        self.clusterer = clusterer
        self.downsampler = downsampler
        self.upsampler = upsampler

    def _clusterer_supports_sample_weight(self, clusterer):
        """Check if the provided clusterer supports a sample_weight parameter in its fit method."""
        sig = inspect.signature(clusterer.fit)
        return "sample_weight" in sig.parameters

    def fit(self, X, y=None, **fit_params):
        """
        Fit the clusterer pipeline.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training instances to cluster.
        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        self : object
            Returns the fitted instance.
        """
        X = check_array(X, accept_sparse=False)
        self.n_features_in_ = X.shape[1]

        self.clusterer_ = clone(self.clusterer)
        self.downsampler_ = clone(self.downsampler)
        self.upsampler_ = clone(self.upsampler)

        # 1. Downsample
        X_sampled, weights, context_dict = self.downsampler_.fit_downsample(X)
        self._X_sampled_ = X_sampled
        self._context_dict_ = context_dict

        # 2. Cluster
        if weights is not None and self._clusterer_supports_sample_weight(
            self.clusterer_
        ):
            self.clusterer_.fit(X_sampled, sample_weight=weights, **fit_params)
        else:
            self.clusterer_.fit(X_sampled, **fit_params)

        self._sampled_labels_ = self.clusterer_.labels_

        # 3. Upsample
        self.labels_ = self.upsampler_.upsample(
            X_original=X,
            X_sampled=X_sampled,
            sampled_labels=self._sampled_labels_,
            context_dict=context_dict,
            transductive=True,
        )

        return self

    def predict(self, X):
        """
        Assign cluster labels to new data points.

        Uses the fitted upsampler to propagate labels from the training
        representatives to ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to assign labels to.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Cluster labels for each point in ``X``.
        """
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, ["_X_sampled_", "_sampled_labels_", "_context_dict_"])
        X = check_array(X, accept_sparse=False)

        if not getattr(self.upsampler_, "supports_inductive_predict", False):
            raise NotImplementedError(
                f"{self.upsampler_.__class__.__name__} does not support "
                "inductive prediction on new data. Use labels_ for the fitted "
                "dataset, or choose an inductive upsampler such as "
                "VoronoiUpsampler, KNNUpsampler, ApproximateKNNUpsampler, "
                "or ClassifierUpsampler."
            )

        return self.upsampler_.upsample(
            X_original=X,
            X_sampled=self._X_sampled_,
            sampled_labels=self._sampled_labels_,
            context_dict=self._context_dict_,
            transductive=False,
        )
