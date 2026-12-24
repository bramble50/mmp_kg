# -*- coding: utf-8 -*-
"""Queries that reshape an mmpdb database into graph nodes and edges.

Verified against the mmpdb 3.1.6 schema:
https://github.com/rdkit/mmpdb/blob/master/mmpdblib/schema.sql

Note for anyone porting from mmp_kg 0.1: mmpdb 3.x replaced the
``environment_fingerprint.fingerprint`` column with ``smarts``,
``pseudosmiles`` and ``parent_smarts``. The queries below use
``pseudosmiles`` (a readable SMILES-like depiction of the environment) and
carry ``smarts`` alongside it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import sqlalchemy as sa

from mmp_kg.connectors.base_con import ChemDb

_logger = logging.getLogger(__name__)


# Each entry describes one set of graph elements exported from mmpdb.
# ``key`` columns identify the element; everything else becomes a property.
QUERIES: dict[str, str] = {
    # ---------------------------------------------------------------- nodes
    "get_compound_nodes": """
        SELECT c.id            AS compound_id,
               c.public_id     AS public_id,
               c.clean_smiles  AS smiles,
               c.clean_num_heavies AS num_heavies
        FROM compound c
    """,
    "get_fragment_nodes": """
        SELECT DISTINCT rs.id          AS fragment_id,
                        rs.smiles      AS smiles,
                        rs.num_heavies AS num_heavies
        FROM rule_smiles rs
        WHERE rs.id IN (SELECT from_smiles_id FROM rule
                        UNION
                        SELECT to_smiles_id FROM rule)
    """,
    "get_environment_nodes": """
        SELECT ef.id            AS environment_id,
               ef.pseudosmiles  AS pseudosmiles,
               ef.smarts        AS smarts,
               ef.parent_smarts AS parent_smarts,
               MIN(re.radius)   AS radius
        FROM environment_fingerprint ef
        JOIN rule_environment re ON re.environment_fingerprint_id = ef.id
        GROUP BY ef.id
    """,
    # ---------------------------------------------------------------- edges
    # Fragment -> Environment : IS_IN_ENVIRONMENT
    "get_fragment_environment_edges": """
        SELECT DISTINCT t.fragment_id    AS start_id,
                        t.environment_id AS end_id
        FROM (
            SELECT re.environment_fingerprint_id AS environment_id,
                   r.from_smiles_id              AS fragment_id
            FROM rule_environment re
            JOIN rule r ON re.rule_id = r.id
            UNION
            SELECT re.environment_fingerprint_id AS environment_id,
                   r.to_smiles_id                AS fragment_id
            FROM rule_environment re
            JOIN rule r ON re.rule_id = r.id
        ) t
    """,
    # Fragment -> Fragment : MMP_RULE_ENVIRONMENT (the transformation rules)
    "get_fragment_fragment_edges": """
        SELECT r.from_smiles_id AS start_id,
               r.to_smiles_id   AS end_id,
               res.id           AS stat_id,
               pn.name          AS property_name,
               res.count        AS count,
               res.avg          AS avg,
               res.std          AS std,
               res.kurtosis     AS kurtosis,
               res.skewness     AS skewness,
               res.min          AS min,
               res.q1           AS q1,
               res.median       AS median,
               res.q3           AS q3,
               res.max          AS max,
               res.paired_t     AS paired_t,
               res.p_value      AS p_value,
               re.radius        AS radius,
               re.num_pairs     AS num_pairs,
               re.environment_fingerprint_id AS environment_id,
               ef.pseudosmiles  AS environment_pseudosmiles
        FROM rule_environment_statistics res
        JOIN rule_environment re ON re.id = res.rule_environment_id
        JOIN rule r ON re.rule_id = r.id
        JOIN environment_fingerprint ef ON re.environment_fingerprint_id = ef.id
        JOIN property_name pn ON res.property_name_id = pn.id
        ORDER BY res.count DESC
    """,
    # Compound -> Compound : IS_MMP_OF
    "get_compound_compound_edges": """
        SELECT DISTINCT p.compound1_id AS start_id,
                        p.compound2_id AS end_id
        FROM pair p
    """,
    # Compound -> Fragment : IS_FRAGMENT_OF
    # NB: the direction is Compound -> Fragment, as in mmp_kg 0.1, because the
    # NODES 2020 notebook projects IS_FRAGMENT_OF in both orientations.
    "get_compound_fragment_edges": """
        SELECT DISTINCT t.compound_id AS start_id,
                        t.fragment_id AS end_id
        FROM (
            SELECT p.compound1_id AS compound_id, r.from_smiles_id AS fragment_id
            FROM pair p
            JOIN rule_environment re ON p.rule_environment_id = re.id
            JOIN rule r ON re.rule_id = r.id
            UNION
            SELECT p.compound2_id AS compound_id, r.to_smiles_id AS fragment_id
            FROM pair p
            JOIN rule_environment re ON p.rule_environment_id = re.id
            JOIN rule r ON re.rule_id = r.id
        ) t
    """,
    # ------------------------------------------------------------- metadata
    "get_dataset": """
        SELECT d.id, d.mmpdb_version, d.title, d.num_compounds, d.num_rules,
               d.num_pairs, d.num_rule_environments, d.num_rule_environment_stats
        FROM dataset d
    """,
}


class MmpSqlDb(ChemDb):
    """Read-only access to an mmpdb (SQLite) database."""

    def __init__(self, db_path: Path | str | None = None):
        self.name = self.source_name()
        self.db_path = Path(db_path) if db_path else None
        self._engine: sa.Engine | None = None

    @staticmethod
    def source_name() -> str:
        return "mmpdb"

    def get_connection(self, db_path: Path | str | None = None) -> sa.Engine:
        path = Path(db_path) if db_path else self.db_path
        if path is None:
            raise ValueError("No mmpdb path given.")
        if self._engine is None or Path(path) != self.db_path:
            if not Path(path).exists():
                raise FileNotFoundError(f"mmpdb database not found at {path}")
            self.db_path = Path(path)
            self._engine = sa.create_engine(
                f"sqlite+pysqlite:///file:{path}?mode=ro&uri=true"
            )
        return self._engine

    def make_query(self, template: str, db_path: Path | str | None = None, **kwargs) -> pd.DataFrame:
        try:
            sql = QUERIES[template]
        except KeyError:
            raise KeyError(
                f"Unknown query template {template!r}. Available: {sorted(QUERIES)}"
            ) from None

        with self.get_connection(db_path).connect() as conn:
            df = pd.read_sql_query(sa.text(sql), conn, params=kwargs or None)

        df.attrs["query"] = {"template": template, **kwargs}
        df.attrs["source"] = self.name
        _logger.info("mmpdb.%s returned %d rows", template, len(df))
        return df

    @staticmethod
    def get_available_query_templates() -> list[str]:
        return sorted(QUERIES)
