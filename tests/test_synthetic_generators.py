import numpy as np
from scipy import sparse

from benchmarks.synthetic import PROBLEMS, make_problem


def test_synthetic_generators_return_matching_shapes():
    for name in PROBLEMS:
        kwargs = {"n_samples": 300, "random_state": 0}
        if name == "sparse_block_matrix":
            kwargs.update({"n_features": 100, "active_per_cluster": 10, "noise_features": 3})
        X, y = make_problem(name, **kwargs)

        assert X.shape[0] == 300
        assert y.shape == (300,)
        assert np.issubdtype(y.dtype, np.integer)
        assert sparse.issparse(X) or np.isfinite(X).all()
