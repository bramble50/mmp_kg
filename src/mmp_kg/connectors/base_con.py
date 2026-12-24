# -*- coding: utf-8 -*-
"""Abstract base class for the chemical databases mmp_kg reads from."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class ChemDb(ABC):
    """A queryable chemical data source addressed through named SQL templates."""

    @staticmethod
    @abstractmethod
    def source_name() -> str:
        """Short name of the data source, e.g. ``chembl``."""

    @abstractmethod
    def get_connection(self, *args, **kwargs):
        """Return a SQLAlchemy engine for this database."""

    @abstractmethod
    def make_query(self, template: str, **kwargs) -> pd.DataFrame:
        """Run a predefined query template with bound parameters."""

    @staticmethod
    @abstractmethod
    def get_available_query_templates() -> list[str]:
        """Names of the templates this source understands."""
