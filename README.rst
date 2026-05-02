======
SCALAR
======

The Scalable Clustering Library (SCALAR) provides a simple, flexible pipeline to scale up any scikit-learn compatible clustering algorithm. It works by combining three customizable steps:

1. **Downsampling**: Select a subset of points or generate representatives from the original data.
2. **Clustering**: Apply any user-provided clustering algorithm to the smaller dataset.
3. **Upsampling**: Extend the cluster labels back to the full original dataset.

SCALAR is designed to be fully scikit-learn compatible and allows users to flexibly mix and match downsampling and upsampling techniques to suit their particular datasets and clustering goals.

Installation
------------

You can install SCALAR from source using pip (or uv):

.. code:: bash

    git clone https://github.com/your-username/scalar.git
    cd scalar
    pip install .

For developers, optional dependencies for testing and documentation can be installed with:

.. code:: bash

    pip install .[test,docs]

Basic Usage
-----------

SCALAR provides a meta-estimator ``ClusterScalar`` that can wrap any scikit-learn compatible clusterer. Here is a quick example using HDBSCAN:

.. code:: python

    from sklearn.datasets import make_blobs
    from sklearn.cluster import HDBSCAN
    from scalar import ClusterScalar
    from scalar.downsampling import KMeansDownsampler
    from scalar.upsampling import KNNUpsampler

    # Generate some data
    X, y = make_blobs(n_samples=100000, centers=10, random_state=42)

    # Define the downsampler and upsampler
    downsampler = KMeansDownsampler(n_clusters=5000, random_state=42)
    upsampler = KNNUpsampler(n_neighbors=5, noise_voting_weight=0.1)

    # Choose a base clusterer
    clusterer = HDBSCAN(min_cluster_size=15)

    # Create the SCALAR pipeline
    scalar_model = ClusterScalar(
        clusterer=clusterer,
        downsampler=downsampler,
        upsampler=upsampler
    )

    # Fit the model and get labels for the original dataset
    scalar_model.fit(X)
    labels = scalar_model.labels_

License
-------

The SCALAR package is 3-clause BSD licensed.
