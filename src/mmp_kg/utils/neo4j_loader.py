"""Load mmpdb-derived nodes and edges into Neo4j via the official driver.

This replaces mmp_kg 0.1's use of the ``neo4j-import`` tool, which no longer
exists (Neo4j 5+ ships ``neo4j-admin database import full``, which must be run
offline against a stopped server, and on Community Edition can only target the
single permitted standard database).

Writing through the driver instead means:
  * the server stays online, so the pipeline can be re-run incrementally;
  * everything is MERGEd, so re-running a document is idempotent;
  * one graph accumulates data from however many ChEMBL documents are loaded.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence

import pandas as pd
from neo4j import Driver, GraphDatabase

from mmp_kg.settings import Settings, get_settings
from mmp_kg.utils import provenance
from mmp_kg.utils.mmpdb_utils import GRAPH_SPEC

_logger = logging.getLogger(__name__)

# Uniqueness constraints double as the index MERGE needs to stay fast.
#
# The keys are globally stable values, not mmpdb's per-database integer row
# ids: those are reused across independently built mmpdb files, so keying on
# them would merge unrelated compounds, fragments and environments together.
# See mmp_kg.connectors.mmpdb_sql for the full explanation.
CONSTRAINTS = (
    ("compound_public_id_unique", "Compound", "public_id"),
    ("fragment_smiles_unique", "Fragment", "smiles"),
    ("environment_smarts_unique", "Environment", "smarts"),
    ("document_chembl_id_unique", provenance.DOCUMENT_LABEL,
     provenance.DOCUMENT_KEY_PROPERTY),
)

_KEY_PROPERTY = {
    "Compound": "public_id",
    "Fragment": "smiles",
    "Environment": "smarts",
    provenance.DOCUMENT_LABEL: provenance.DOCUMENT_KEY_PROPERTY,
}

#: Relationship properties that form a relationship's identity, in the order
#: they appear in the merge pattern. Which of them a given frame uses is taken
#: from the frame's own columns, so a frame carrying no document provenance is
#: keyed exactly as it was before provenance existed.
MERGE_KEY_PROPERTIES = ("rule_key", provenance.DOCUMENT_KEY)

#: Relationship properties that accumulate rather than being replaced. A
#: compound, fragment or environment is routinely shared between documents, so
#: a second document's load must add to the list rather than overwrite it.
ACCUMULATING_PROPERTIES = (provenance.DOCUMENTS,)


def connect(settings: Settings | None = None) -> Driver:
    settings = settings or get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
    )
    driver.verify_connectivity()
    return driver


def _is_missing(value) -> bool:
    """Whether a cell should be written as null.

    ``pd.isna`` on a list returns an element-wise array, not a scalar, so the
    list-valued properties -- the document lists -- have to be taken out of the
    test. ``bool()`` of a one-element array happens to work, which is why this
    only ever failed for a build over more than one document.
    """
    if isinstance(value, (list, tuple, set, frozenset)):
        return False
    return bool(pd.isna(value))


def _batches(frame: pd.DataFrame, size: int) -> Iterator[list[dict]]:
    records = frame.to_dict("records")
    for start in range(0, len(records), size):
        yield [
            {k: (None if _is_missing(v) else v) for k, v in row.items()}
            for row in records[start : start + size]
        ]


def node_query(label: str, key: str, properties: list[str]) -> str:
    """Cypher to upsert a batch of nodes of one label."""
    sets = "\n".join(f"    SET n.{p} = row.{p}" for p in properties if p != key)
    return (
        "UNWIND $rows AS row\n"
        f"MERGE (n:{label} {{{key}: row.{key}}})\n"
        f"{sets}"
    ).rstrip()


def _accumulate(prop: str) -> str:
    """Cypher that appends to a list property instead of replacing it.

    Only the ids not already recorded are appended, so re-running a document is
    still idempotent, and the ids already there keep their position.

    ``row.<prop>`` is coalesced because a missing cell is an absence, not an
    instruction. Without it a null cell made the whole expression null --
    ``[d IN null WHERE ...]`` is null and ``[] + null`` is null -- so the
    ``SET`` removed the list the relationship already held. Verified against a
    live server: a relationship holding ``['A']`` came back with no documents
    at all after one row with a null cell. That is reachable whenever an
    attributed frame is concatenated with an unattributed one, and it applies
    to every accumulating property on every relationship type.
    """
    return (
        f"    SET r.{prop} = coalesce(r.{prop}, []) + "
        f"[d IN coalesce(row.{prop}, []) WHERE NOT d IN coalesce(r.{prop}, [])]"
    )


def edge_query(rel_type: str, start_label: str, end_label: str,
               properties: list[str], merge_keys: Sequence[str] = ()) -> str:
    """Cypher to upsert a batch of relationships of one type.

    When ``merge_keys`` are given the relationship is keyed on all of them, so
    several parallel relationships can coexist between the same pair of nodes:
    one per property/environment statistic, as under the bulk importer, and --
    once ``document_key`` is among them -- one per document set that produced
    that statistic.

    A property in :data:`ACCUMULATING_PROPERTIES` is appended to rather than
    replaced, because the same element is reached again by every document it
    appears in.
    """
    start_key = _KEY_PROPERTY[start_label]
    end_key = _KEY_PROPERTY[end_label]
    keys = tuple(merge_keys)
    if keys:
        pattern_keys = ", ".join(f"{k}: row.{k}" for k in keys)
        rel_pattern = f"[r:{rel_type} {{{pattern_keys}}}]"
    else:
        rel_pattern = f"[r:{rel_type}]"
    sets = "\n".join(
        _accumulate(p) if p in ACCUMULATING_PROPERTIES else f"    SET r.{p} = row.{p}"
        for p in properties
        if p not in {"start_id", "end_id", *keys}
    )
    return (
        "UNWIND $rows AS row\n"
        f"MATCH (a:{start_label} {{{start_key}: row.start_id}})\n"
        f"MATCH (b:{end_label} {{{end_key}: row.end_id}})\n"
        f"MERGE (a)-{rel_pattern}->(b)\n"
        f"{sets}"
    ).rstrip()


def create_constraints(driver: Driver, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    with driver.session(database=settings.neo4j_database) as session:
        for name, label, prop in CONSTRAINTS:
            # consume() forces the write to be acknowledged; without it a
            # failure can be swallowed when the session closes.
            session.run(
                f"CREATE CONSTRAINT {name} IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
            ).consume()
        # MMP_RULE_ENVIRONMENT carries one relationship per statistic.
        session.run(
            "CREATE INDEX mmp_rule_key IF NOT EXISTS "
            "FOR ()-[r:MMP_RULE_ENVIRONMENT]-() ON (r.rule_key)"
        ).consume()
        # The composite index is what the MERGE now looks up: a statistic is
        # identified by its rule and by the document set it was computed over.
        session.run(
            "CREATE INDEX mmp_rule_key_document IF NOT EXISTS "
            "FOR ()-[r:MMP_RULE_ENVIRONMENT]-() "
            f"ON (r.rule_key, r.{provenance.DOCUMENT_KEY})"
        ).consume()
        # A composite index cannot serve a lookup on its second component
        # alone, and restricting an analysis to one document is exactly that
        # lookup, so it gets an index of its own.
        session.run(
            "CREATE INDEX mmp_rule_document_key IF NOT EXISTS "
            "FOR ()-[r:MMP_RULE_ENVIRONMENT]-() "
            f"ON (r.{provenance.DOCUMENT_KEY})"
        ).consume()
    _logger.info("Constraints and indexes are in place")


def load_frames(
    frames: dict[str, pd.DataFrame],
    settings: Settings | None = None,
    driver: Driver | None = None,
    spec: tuple[dict, ...] = GRAPH_SPEC,
) -> dict[str, int]:
    """Write every exported DataFrame into Neo4j. Returns rows written per element."""
    settings = settings or get_settings()
    own_driver = driver is None
    driver = driver or connect(settings)
    written: dict[str, int] = {}

    try:
        create_constraints(driver, settings)
        for item in spec:
            frame = frames.get(item["query"])
            if frame is None or frame.empty:
                _logger.warning("Nothing to load for %s", item["query"])
                written[item["query"]] = 0
                continue

            properties = list(frame.columns)
            if item["kind"] == "nodes":
                label = item["label"]
                query = node_query(label, item["key"], properties)
                name = label
            else:
                # An export made without provenance still has to be keyed on a
                # document, or its single row matches every attributed copy of
                # the rule at once and one SET replaces all their statistics
                # while leaving the document labels in place. Giving it
                # UNATTRIBUTED makes it its own relationship instead.
                if "rule_key" in properties and provenance.DOCUMENT_KEY not in properties:
                    frame = frame.assign(
                        **{provenance.DOCUMENT_KEY: provenance.UNATTRIBUTED}
                    )
                    properties = list(frame.columns)
                    _logger.warning(
                        "%s carries no document provenance; its statistics are "
                        "keyed as %r so they cannot overwrite attributed ones",
                        item["query"], provenance.UNATTRIBUTED,
                    )
                merge_keys = [k for k in MERGE_KEY_PROPERTIES if k in properties]
                query = edge_query(
                    item["type"], item["start"], item["end"], properties, merge_keys
                )
                name = item["type"]

            count = 0
            with driver.session(database=settings.neo4j_database) as session:
                for batch in _batches(frame, settings.batch_size):
                    # consume() before counting: session.run() can return
                    # before the implicit transaction has committed, and a
                    # failure on an unprocessed result is suppressed when the
                    # session closes, which would report a successful load
                    # that never happened.
                    session.run(query, rows=batch).consume()
                    count += len(batch)
                    _logger.info("  %s: %d/%d", name, count, len(frame))
            written[item["query"]] = count
            _logger.info("Loaded %d %s", count, name)
    finally:
        if own_driver:
            driver.close()

    return written


def graph_summary(driver: Driver, settings: Settings | None = None) -> dict[str, int]:
    """Node and relationship counts, for reporting after a load."""
    settings = settings or get_settings()
    out: dict[str, int] = {}
    with driver.session(database=settings.neo4j_database) as session:
        for label in _KEY_PROPERTY:
            out[label] = session.run(
                f"MATCH (n:{label}) RETURN count(n) AS c"
            ).single()["c"]
        for rel in ("IS_MMP_OF", "IS_FRAGMENT_OF", "IS_IN_ENVIRONMENT",
                    "HAS_PARENT_ENVIRONMENT", "MMP_RULE_ENVIRONMENT",
                    "MEASURED_IN", "DERIVED_FROM"):
            out[rel] = session.run(
                f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c"
            ).single()["c"]
    return out
