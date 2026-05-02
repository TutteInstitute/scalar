SCALAR Documentation
====================

The Scalable Clustering Library (SCALAR) offers a streamlined scikit-learn compatible meta-estimator pipeline to effectively scale any clustering algorithm using three steps: Downsampling -> Clustering -> Upsampling.

In many clustering scenarios, datasets outgrow the capabilities of traditional high-quality clustering algorithms like HDBSCAN or Affinity Propagation. SCALAR solves this by intelligently downsampling the dataset to a feasible size, clustering that subset, and accurately upsampling the identified cluster labels back to the original points.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   api
   benchmarks

Installation
------------

SCALAR is straightforward to install and can be retrieved directly from the repository using pip:

.. code:: bash

    git clone https://github.com/your-username/scalar.git
    cd scalar
    pip install .

Quickstart Example
------------------

.. code:: python

    from sklearn.datasets import make_blobs
    from sklearn.cluster import HDBSCAN
    from scalar import ClusterScalar
    from scalar.downsampling import KMeansDownsampler
    from scalar.upsampling import KNNUpsampler

    # Generate some data
    X, y = make_blobs(n_samples=100000, centers=10, random_state=42)

    downsampler = KMeansDownsampler(n_clusters=5000, random_state=42)
    upsampler = KNNUpsampler(n_neighbors=5, noise_voting_weight=0.1)
    clusterer = HDBSCAN(min_cluster_size=15)

    scalar_model = ClusterScalar(
        clusterer=clusterer,
        downsampler=downsampler,
        upsampler=upsampler
    )

    scalar_model.fit(X)
    labels = scalar_model.labels_

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
