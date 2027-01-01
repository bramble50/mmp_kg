"""Sphinx configuration for the MMP_KG documentation.

Build with ``make html`` from this directory, after ``pip install -e '.[docs]'``.

The API reference under ``api/`` is generated at build time by
``sphinx.ext.apidoc`` (built in since Sphinx 8.2). Earlier versions of this file
shelled out to ``sphinx-apidoc`` and used ``pkg_resources`` to compare versions;
``pkg_resources`` was removed from setuptools, so that no longer imports.
"""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version
from pathlib import Path

_HERE = Path(__file__).parent.resolve()

# Prefer an installed copy of the package; fall back to the source tree so the
# docs can be built without installing.
sys.path.insert(0, str(_HERE.parent / "src"))

# -- Project information -----------------------------------------------------

project = "MMP_KG"
copyright = "2019-2026, Matthew Sellwood"
author = "Matthew Sellwood"

try:
    release = _version("mmp_kg")
except PackageNotFoundError:  # running from an uninstalled source tree
    release = "0.0.0"
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.apidoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
source_suffix = [".rst"]
root_doc = "index"
# Note: do not exclude "api" here — sphinx.ext.apidoc generates into it.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
pygments_style = "sphinx"

# -- API reference generation ------------------------------------------------
# Replaces the hand-rolled sphinx-apidoc invocation this file used to perform,
# and works on Read the Docs without a pre-build step.

apidoc_modules = [
    {
        "path": "../src/mmp_kg",
        "destination": "api/",
        "separate_modules": True,
    },
]

# -- Autodoc -----------------------------------------------------------------

autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}
# Importing the package must not require a ChEMBL dump or a live Neo4j; these
# are heavyweight scientific dependencies that need not be installed to build.
# ``torch`` is mocked for the same reason and one more: the docs job installs
# the ``dev`` extra, not ``ml``, so that CI never downloads PyTorch, and
# ``mmp_kg.ml.gnn`` imports it at module level. Without the mock, autodoc fails
# to import that module and every reference to it is an unresolved target.
autodoc_mock_imports = ["rdkit", "mmpdblib", "torch"]

napoleon_google_docstring = True
napoleon_numpy_docstring = True

# -- HTML output -------------------------------------------------------------

html_theme = "alabaster"
html_theme_options = {
    "sidebar_width": "300px",
    "page_width": "1200px",
    "description": "A matched molecular pair knowledge graph in Neo4j",
    "github_user": "bramble50",
    "github_repo": "mmp_kg",
}
html_static_path = ["_static"]
htmlhelp_basename = "mmp_kg-doc"

# -- LaTeX output ------------------------------------------------------------

latex_documents = [
    (root_doc, "user_guide.tex", "MMP_KG Documentation", author, "manual"),
]

# -- Intersphinx -------------------------------------------------------------
# Trimmed to the projects mmp_kg actually uses, with current URLs; the previous
# list pointed at several addresses that no longer serve an objects.inv.

intersphinx_mapping = {
    "python": (f"https://docs.python.org/{sys.version_info[0]}.{sys.version_info[1]}", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "sqlalchemy": ("https://docs.sqlalchemy.org/en/20/", None),
    "neo4j": ("https://neo4j.com/docs/api/python-driver/current/", None),
}

# Nitpicky mode (``make html SPHINXOPTS="-n -W"``) flags type annotations that
# Sphinx cannot resolve to a documented object. These are third-party names that
# leak in through annotations and have no resolvable target:
#   * ``neo4j.Driver`` is re-exported from a private module, so autodoc emits
#     the private path, which the published inventory does not carry.
#   * ``from __future__ import annotations`` leaves annotations as written, so
#     bare ``Path``/``SecretStr`` never match the ``pathlib.Path`` inventory
#     entry.
#   * pydantic-settings' own aliases appear via ``SettingsConfigDict``.
#   * ``torch`` publishes an objects.inv, but adding it to the intersphinx map
#     would make every docs build fetch it, and the ``ml`` extra is optional:
#     these docs build on a machine with no torch, where the annotations are
#     strings. The names are ignored instead.
nitpick_ignore_regex = [
    ("py:class", r"neo4j\._sync\..*"),
    ("py:class", r"pydantic.*"),
    ("py:class", r"torch\..*"),
]
nitpick_ignore = [
    ("py:class", "Path"),
    ("py:class", "SecretStr"),
    ("py:class", "EnvPrefixTarget"),
    ("py:class", "DotenvType"),
    ("py:class", "PathType"),
    ("py:class", "CliSettingsSource"),
    ("py:class", "PydanticBaseSettingsSource"),
]

todo_include_todos = True
