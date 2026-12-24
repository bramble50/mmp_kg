# -*- coding: utf-8 -*-
"""Data source connectors."""

from __future__ import annotations

from mmp_kg.connectors.base_con import ChemDb
from mmp_kg.connectors.chembl_sql import ChemSqlDb
from mmp_kg.connectors.mmpdb_sql import MmpSqlDb

# Constructed lazily: instantiating at import time used to read config.py and
# fail on a machine without a ChEMBL dump.
_SOURCES: dict[str, type[ChemDb]] = {
    ChemSqlDb.source_name(): ChemSqlDb,
    MmpSqlDb.source_name(): MmpSqlDb,
}


def get_dbase(source: str, **kwargs) -> ChemDb:
    """Return a connector instance for ``source`` (``chembl`` or ``mmpdb``)."""
    try:
        return _SOURCES[source](**kwargs)
    except KeyError:
        raise KeyError(
            f"Unknown source {source!r}. Available: {sorted(_SOURCES)}"
        ) from None


def get_available_dbases() -> list[str]:
    return sorted(_SOURCES)


__all__ = ["ChemDb", "ChemSqlDb", "MmpSqlDb", "get_dbase", "get_available_dbases"]
