"""ChEMBL queries.

The column names used here are stable across ChEMBL releases and were verified
against the ChEMBL 37 schema documentation:
https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/schema_documentation.txt

All parameters are bound, not interpolated, so a document id or assay id can
never be injected into the SQL text.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import sqlalchemy as sa

from mmp_kg.connectors.base_con import ChemDb
from mmp_kg.settings import get_settings

_logger = logging.getLogger(__name__)


# ``assay_concat`` builds a single human-readable property name per assay, which
# becomes a column in the mmpdb properties file and a property on MMP edges.
_ASSAY_CONCAT = (
    "a.assay_id || ' ' || COALESCE(act.standard_type, '?')"
    " || ' ' || COALESCE(act.standard_units, 'none')"
    " || ' ' || COALESCE(a.assay_organism, 'none') AS assay_concat"
)

QUERIES: dict[str, str] = {
    # Assays belonging to one or more documents, restricted by assay_type.
    "assays_for_docid": """
        SELECT a.assay_id, a.doc_id, a.description, a.assay_type,
               a.assay_organism, a.assay_strain, a.assay_cell_type,
               a.tid, td.chembl_id AS target_chembl_id
        FROM assays a
        LEFT JOIN target_dictionary td ON td.tid = a.tid
        WHERE a.doc_id IN :doc_ids
          AND a.assay_type IN :assay_types
    """,
    # Every measured compound for a set of assays, with its structure.
    #
    # The target is joined rather than taken as the raw ``tid`` alone, for the
    # reason ``canonical_document_ids`` gives for documents: a dump's integer
    # key is local to that dump, so ``target_chembl_id`` is what identifies a
    # target between sources. The join is a LEFT JOIN because an assay need not
    # name a target at all -- most ADME and physicochemical assays do not -- and
    # an inner join would silently drop every one of their measurements.
    #
    # ``doc_id`` rides along so that each measurement knows which document it
    # came from. An assay belongs to exactly one document, so this is a plain
    # column rather than a join: see ``canonical_document_ids`` for turning it
    # into the canonical CHEMBL id the graph records.
    "assay_compounds_for_assay_ids": f"""
        SELECT cs.molregno, cs.canonical_smiles, act.standard_relation,
               act.standard_value, act.standard_units, act.standard_type,
               a.assay_id, a.doc_id, a.description, a.assay_organism,
               a.assay_strain, a.assay_cell_type, a.assay_type,
               a.tid, td.chembl_id AS target_chembl_id,
               {_ASSAY_CONCAT}
        FROM activities act
        JOIN compound_structures cs ON act.molregno = cs.molregno
        JOIN assays a ON a.assay_id = act.assay_id
        LEFT JOIN target_dictionary td ON td.tid = a.tid
        WHERE act.assay_id IN :assay_ids
          AND act.standard_value IS NOT NULL
          AND cs.canonical_smiles IS NOT NULL
    """,
    # Resolve a CHEMBL document id (e.g. CHEMBL3301361) to the dump's integer key.
    "doc_id_for_chembl_id": """
        SELECT doc_id, document_chembl_id
        FROM docs
        WHERE document_chembl_id IN :chembl_ids
    """,
    # The reverse: a dump's integer doc_id is local to that dump, so the
    # canonical CHEMBL id is what identifies a document between dumps.
    "chembl_id_for_doc_id": """
        SELECT doc_id, document_chembl_id
        FROM docs
        WHERE doc_id IN :doc_ids
    """,
}

# Parameters that must be expanded into an SQL ``IN`` list.
_EXPANDING = {"doc_ids", "assay_types", "assay_ids", "chembl_ids"}


class ChemSqlDb(ChemDb):
    """Read-only access to a ChEMBL SQLite dump."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else get_settings().chembl_sqlite_db
        self.name = self.source_name()
        self._engine: sa.Engine | None = None

    @staticmethod
    def source_name() -> str:
        return "chembl"

    def get_connection(self) -> sa.Engine:
        if self._engine is None:
            if not self.db_path.exists():
                raise FileNotFoundError(
                    f"ChEMBL SQLite database not found at {self.db_path}. "
                    "Set MMPKG_CHEMBL_SQLITE_DB, or run tools/fetch_chembl_dump.sh."
                )
            # ``mode=ro`` keeps a 30 GB reference dump safe from accidental writes.
            uri = f"sqlite+pysqlite:///file:{self.db_path}?mode=ro&uri=true"
            self._engine = sa.create_engine(uri)
        return self._engine

    def make_query(self, template: str, **kwargs) -> pd.DataFrame:
        try:
            sql = QUERIES[template]
        except KeyError:
            raise KeyError(
                f"Unknown query template {template!r}. "
                f"Available: {sorted(QUERIES)}"
            ) from None

        stmt = sa.text(sql)
        params = {}
        for key, value in kwargs.items():
            if key in _EXPANDING:
                value = _as_tuple(value)
                if not value:
                    raise ValueError(f"{key} is empty; nothing to query for.")
                stmt = stmt.bindparams(sa.bindparam(key, expanding=True))
            params[key] = value

        with self.get_connection().connect() as conn:
            df = pd.read_sql_query(stmt, conn, params=params)

        df.attrs["query"] = {"template": template, **kwargs}
        df.attrs["source"] = self.name
        _logger.info("chembl.%s returned %d rows", template, len(df))
        return df

    @staticmethod
    def get_available_query_templates() -> list[str]:
        return sorted(QUERIES)

    def canonical_document_ids(self, doc_ids: Sequence[int]) -> list[str]:
        """Canonical CHEMBL document ids for this dump's local integer keys.

        A dump's ``doc_id`` is local to that dump: two different sources
        routinely map different documents to the same integer, so the local key
        cannot identify a document between sources.
        """
        if not doc_ids:
            return []
        found = self.make_query("chembl_id_for_doc_id", doc_ids=list(doc_ids))
        mapping = dict(zip(found["doc_id"], found["document_chembl_id"]))
        missing = [d for d in doc_ids if d not in mapping]
        if missing:
            raise ValueError(
                f"No document with doc_id {missing} in {self.db_path}."
            )
        return [str(mapping[d]) for d in doc_ids]

    def resolve_doc_ids(self, doc_ids: Sequence[int | str]) -> list[int]:
        """Accept integer doc_ids and/or CHEMBL document ids, return integers."""
        numeric = [int(d) for d in doc_ids if str(d).isdigit()]
        chembl_ids = [str(d) for d in doc_ids if not str(d).isdigit()]
        if chembl_ids:
            found = self.make_query("doc_id_for_chembl_id", chembl_ids=chembl_ids)
            missing = set(chembl_ids) - set(found["document_chembl_id"])
            if missing:
                raise ValueError(f"Document id(s) not present in this ChEMBL dump: {sorted(missing)}")
            numeric.extend(int(x) for x in found["doc_id"])
        return sorted(set(numeric))


def _as_tuple(value) -> tuple:
    if isinstance(value, (str, bytes)):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(value)
    return (value,)
