from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_array


class BaseDownsampler(BaseEstimator, ABC):
    """
    Base class for SCALAR downsamplers.

    Subclasses must implement ``fit`` and ``transform``.  The convenience
    method ``fit_downsample`` calls both in sequence and is provided for
    backward compatibility.

    ``context_dict`` contract
    ~~~~~~~~~~~~~~~~~~~~~~~~
    Every downsampler returns a ``context_dict`` from ``transform``.  The
    following keys are defined by convention:

    ``"original_to_representative"`` : ndarray of shape ``(n_original,)``, dtype int, *optional*
        For downsamplers that maintain a hard partition (e.g. KMeans), maps
        each original-data row index to the index of its representative in
        ``X_sampled``.  Upsamplers can use this to skip a redundant NN search.

    ``"indices"`` : ndarray of shape ``(n_sampled,)``, dtype int, *optional*
        Row indices into the original data array for downsamplers that select
        actual data points (e.g. Random, Submodular, UMAP).

    Additional keys are permitted; upsamplers must ignore keys they do not
    recognise.
    """

    def fit(self, X, y=None):
        """
        Fit the downsampler to ``X``.

        The default implementation calls ``fit_downsample`` and discards the
        result; subclasses should override if they maintain separate fit state.
        """
        X = check_array(X, accept_sparse=False)
        self.n_features_in_ = X.shape[1]
        self.fit_downsample(X, y)
        return self

    def transform(self, X, y=None):
        """
        Apply the fitted downsampler to ``X`` and return
        ``(X_sampled, weights, context_dict)``.

        The default implementation calls ``fit_downsample``; subclasses with
        separate fit/transform logic should override.
        """
        X = check_array(X, accept_sparse=False)
        return self.fit_downsample(X, y)

    def fit_downsample(self, X, y=None, **kwargs):
        """
        Fit and downsample in a single call.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The original dataset.
        y : Ignored

        Returns
        -------
        X_sampled : ndarray of shape (n_sampled, n_features)
        weights : ndarray of shape (n_sampled,)
        context_dict : dict
            See class docstring for the key contract.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement fit_downsample."
        )


class BaseUpsampler(BaseEstimator, ABC):
    """
    Base class for SCALAR upsamplers.
    """
    supports_inductive_predict = False

    @abstractmethod
    def upsample(
        self,
        X_original,
        X_sampled,
        sampled_labels,
        context_dict,
        transductive=False,
        **kwargs,
    ):
        """
        Upsample the cluster labels to the original dataset.

        Parameters
        ----------
        X_original : array-like of shape (n_samples, n_features)
            The original dataset.
        X_sampled : array-like of shape (n_sampled_samples, n_features)
            The downsampled dataset or representatives.
        sampled_labels : array-like of shape (n_sampled_samples,)
            The cluster labels generated for the downsampled representatives.
        context_dict : dict
            Context dictionary passed from the downsampler.
        transductive : bool, default False
            If True, X_original is the same row-indexed dataset used to produce
            context_dict during fit_downsample. If False, X_original is
            treated as new data and row-indexed training context must not be used.

        Returns
        -------
        labels : array-like of shape (n_samples,)
            The upsampled cluster labels for the original dataset.
        """
        pass
