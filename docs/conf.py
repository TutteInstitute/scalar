# Configuration file for the Sphinx documentation builder.
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "SCALAR"
copyright = "2026, Scalable Clustering Contributors"
author = "Scalable Clustering Contributors"

# The full version, including alpha/beta/rc tags
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# HTML Output styling matching UMAP/HDBSCAN nicely
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_logo = None

# autodoc config
autodoc_default_options = {
    "members": True,
    "inherited-members": True,
    "show-inheritance": True,
}
