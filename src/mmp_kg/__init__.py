# -*- coding: utf-8 -*-
"""mmp_kg: build a matched molecular pair knowledge graph in Neo4j."""

from __future__ import annotations

try:  # Python 3.8+
    from importlib.metadata import PackageNotFoundError, version
except ImportError:  # pragma: no cover
    from importlib_metadata import PackageNotFoundError, version  # type: ignore

try:
    __version__ = version("mmp_kg")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "unknown"

__all__ = ["__version__"]
