"""Sphinx configuration for the ales-nrm documentation."""

from importlib.metadata import version as get_version

project = "ales-nrm"
author = "Thomas Alexander Stuber"
copyright = "2026, Thomas Alexander Stuber"
release = get_version("ales-nrm")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "autoapi.extension",
    "myst_parser",
]

exclude_patterns = ["_build"]

# Included README sections start at H2/H3 headings.
suppress_warnings = ["myst.header"]

# Napoleon: Google-style docstrings only.
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True

# sphinx-autoapi: API reference generated from the source tree.
autoapi_dirs = ["../src"]
autoapi_root = "api"
autoapi_options = [
    "members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_keep_files = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "astropy": ("https://docs.astropy.org/en/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

html_theme = "sphinx_rtd_theme"
