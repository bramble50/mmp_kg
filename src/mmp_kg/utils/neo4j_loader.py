"""Load mmpdb-derived nodes and edges into Neo4j via the official driver.

This replaces mmp_kg 0.1's use of the ``neo4j-import`` tool, which no longer
exists (Neo4j 5+ ships ``neo4j-admin database import full``, which must be run
offline against a stopped server, and on Community Edition can only target the
single permitted standard database).

Writing through the driver instead means:
  * the server stays online, so the pipeline can be re-run incrementally;
  * re-running a document is idempotent;
  * one graph accumulates data from however many ChEMBL documents are loaded.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd
from neo4j import Driver, GraphDatabase

from mmp_kg.settings import Settings, get_settings
from mmp_kg.utils import endpoints, provenance
from mmp_kg.utils.mmpdb_utils import GRAPH_SPEC
from mmp_kg.utils.rule_batches import RuleBatches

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
    ("constant_smiles_unique", "Constant", "smiles"),
    ("property_name_unique", "Property", "name"),
    ("document_chembl_id_unique", provenance.DOCUMENT_LABEL,
     provenance.DOCUMENT_KEY_PROPERTY),
    # One node per (standard_type, standard_units, assay_organism). Keyed on
    # the composed key rather than the three fields, because an index on one
    # scalar is what a query filtering by endpoint actually uses; the three are
    # carried as properties beside it.
    ("endpoint_key_unique", endpoints.ENDPOINT_LABEL, endpoints.ENDPOINT_KEY),
)

_KEY_PROPERTY = {
    "Compound": "public_id",
    "Fragment": "smiles",
    "Environment": "smarts",
    # A scaffold and a fragment are both keyed on their SMILES and are
    # different kinds of thing: a Fragment is the part that *changes* between
    # two compounds, a Constant the part that does not. mmpdb writes them in
    # separate tables and a SMILES can appear in both, so they are separate
    # labels with separate constraints.
    "Constant": "smiles",
    "Property": "name",
    provenance.DOCUMENT_LABEL: provenance.DOCUMENT_KEY_PROPERTY,
    endpoints.ENDPOINT_LABEL: endpoints.ENDPOINT_KEY,
}

#: Relationship properties that form a relationship's identity, in the order
#: they appear in the merge pattern. Which of them a given frame uses is taken
#: from the frame's own columns, so a frame carrying no document provenance is
#: keyed exactly as it was before provenance existed.
#:
#: This is the default, and it is filtered by the frame's columns because it
#: lists the keys of every relationship type at once. Keys a type cannot do
#: without belong in ``TYPE_MERGE_KEYS``, which is required rather than
#: filtered; an entry of ``NODE_EDGE_SPEC`` may also give ``merge_keys`` of its
#: own, and the two are combined.
MERGE_KEY_PROPERTIES = (
    "rule_key",
    # MEASURED_PAIR's identity. The constant is part of it, not decoration: in
    # the database built from CHEMBL3301361, 197 (compound pair, rule
    # environment) groups hold more than one constant across 580 rows, so a key
    # of (pair, rule environment) alone merges them down to 197 and loses 383
    # rows -- silently, MERGE having nothing to object to. Together with the two
    # endpoints these reproduce mmpdb's own (compound1, compound2,
    # rule_environment, constant), which is unique across the ``pair`` table:
    # 264,432 rows, 264,432 distinct combinations.
    "rule_environment_key",
    "constant",
    provenance.DOCUMENT_KEY,
)

#: Merge keys a relationship type cannot be written without, whatever spec
#: names it. ``PROPERTY_DELTA`` is one relationship per (compound pair,
#: property, document set): ``property_name`` is part of its identity and is in
#: no other type's key -- ``MMP_RULE_ENVIRONMENT`` carries the column too, but
#: keyed on ``rule_key``, which already encodes it.
#:
#: Keyed on the *type* rather than left to the spec entry, for the reason the
#: document fallback is. ``load_frames(spec=...)`` takes a caller's own spec,
#: and one writing ``PROPERTY_DELTA`` without ``merge_keys`` fell back to the
#: filtered default, which for a delta frame is ``document_key`` alone: two
#: properties of one pair merged into a single relationship, the second
#: ``SET`` replacing the first, and both inputs counted as written. The type is
#: what the graph sees, so a spec cannot route around it.
#: ``HAS_PROPERTY`` and ``MMP_RULE_ENVIRONMENT`` are here for the same reason,
#: and because a declaration is *added* to the defaults rather than put in
#: their place: the entry makes the key required -- present and non-null --
#: instead of merely picked up when the frame happens to carry it.
TYPE_MERGE_KEYS: dict[str, tuple[str, ...]] = {
    "PROPERTY_DELTA": ("property_name", provenance.DOCUMENT_KEY),
    "PROPERTY_DELTA_BOUND": ("property_name", provenance.DOCUMENT_KEY),
    "HAS_PROPERTY": (provenance.DOCUMENT_KEY,),
    "MMP_RULE_ENVIRONMENT": ("rule_key", provenance.DOCUMENT_KEY),
}

#: Relationship properties that accumulate rather than being replaced. A
#: compound, fragment or environment is routinely shared between documents, so
#: a second document's load must add to the list rather than overwrite it.
ACCUMULATING_PROPERTIES = (provenance.DOCUMENTS,)

#: Node properties that accumulate rather than being replaced, for the same
#: reason -- a node keyed on something shared between builds is reached again by
#: every build that mentions it, and :func:`node_query` otherwise assigns each
#: incoming property unconditionally.
#:
#: An ``Endpoint`` is the case this exists for. It is keyed on its endpoint key
#: alone, so every build measuring that endpoint writes the same node, and the
#: targets its assays name are a property of the assays rather than of the key.
#: Stored flat, a build whose assays name one target would overwrite a build
#: that found two, and the graph would claim the endpoint has one. Verified
#: against a live server before this existed -- an endpoint written with two
#: targets and then with one read back as having one.
ACCUMULATING_NODE_PROPERTIES = (endpoints.TARGET_CHEMBL_IDS,)

#: The relationship whose direction carries no meaning, so the graph holds one
#: per unordered pair of compounds. See
#: ``mmp_kg.connectors.mmpdb_sql.QUERIES["get_compound_compound_edges"]``.
PAIR_RELATIONSHIP = "IS_MMP_OF"

#: Rewrite each ``IS_MMP_OF`` stored against the ordering convention so that it
#: runs the canonical way round, folding it into the relationship already there
#: if there is one.
#:
#: Needed because the rows are canonical but the ``MERGE`` is not: it matches a
#: directed pattern, so a relationship a graph already holds the other way round
#: is not found and a second one is created beside it. A graph loaded before the
#: convention existed holds the pairs in mmpdb's order, which means that for
#: every pair stored the other way round a reload would leave the old
#: relationship in place and add the canonical one -- two relationships between
#: one pair of compounds, the stale one with no ``context_count``, and the
#: documented undirected lookup returning that partner twice.
#:
#: **Scoped to the pairs being written, which is all it needs to be.** The rows
#: are canonical by the time this runs, so the only relationship that can go
#: stale under one of them is its exact reverse: both endpoints are looked up by
#: key, and nothing else in the graph is read or touched. A pair no load covers
#: keeps whatever direction it was stored in; rewriting it would mean a
#: graph-wide ``MATCH`` whose blast radius is the whole database. The cost of
#: that scope, documented in README.rst rather than buried: a pair an earlier
#: version stored in *both* directions and that no load has covered still has
#: two relationships, so one per unordered pair is a guarantee about the pairs
#: this release has written, not about every pair in an accumulated graph.
#:
#: Every property is carried over, not just the ones this pipeline writes, so
#: nothing anyone has added to a relationship is lost. That holds only because
#: :data:`_CONFLICTING_PAIR_PROPERTIES` has already ruled out the case where
#: both relationships carry the same property with *different* values, which
#: ``+=`` would resolve by overwriting before ``DELETE`` destroyed the evidence.
#: ``documents`` is exempt and re-set to the union of both, being a set and
#: accumulated everywhere else.
_NORMALISE_PAIR_DIRECTION = f"""
UNWIND $pairs AS pair
MATCH (a:Compound {{public_id: pair.end_id}})
      -[r:{PAIR_RELATIONSHIP}]->
      (b:Compound {{public_id: pair.start_id}})
MERGE (b)-[c:{PAIR_RELATIONSHIP}]->(a)
WITH r, c, coalesce(c.{provenance.DOCUMENTS}, [])
     + [d IN coalesce(r.{provenance.DOCUMENTS}, [])
        WHERE NOT d IN coalesce(c.{provenance.DOCUMENTS}, [])] AS merged
SET c += properties(r)
SET c.{provenance.DOCUMENTS} = merged
DELETE r
RETURN count(*) AS normalised
"""

#: The relationship carrying the evidence for pooling two property columns. It
#: is attached between ``Property`` nodes, and a ``Property`` is per *scale*, so
#: which node a comparison hangs from depends on which scales an export wrote.
COMPARISON_RELATIONSHIP = "COMPARABLE_WITH"

#: Remove any ``COMPARABLE_WITH`` for a base pair this load is writing that is
#: not between the nodes this load attaches it to.
#:
#: Needed because ``MERGE`` matches a pattern between two *named* nodes, and the
#: names differ between builds: a default build resolves the comparison of two
#: columns onto their unsuffixed ``Property`` nodes, while a
#: ``--property-scale z`` build of the same columns resolves it onto their
#: ``__z`` nodes. Loaded into one graph, the second ``MERGE`` finds no
#: relationship to match and writes a second one, so a query counting
#: comparisons double-counts the pair and the two can carry contradictory
#: verdicts once the exact-value policy or the data has moved on.
#:
#: The base pair is the identity that does not move -- see
#: :data:`mmp_kg.utils.endpoints.BASE_START` -- so it is what this matches on.
#: Scoped to the pairs in the frame, like
#: :data:`_NORMALISE_PAIR_DIRECTION`: a load folds no comparison it is not
#: itself writing.
#:
#: Only relationships are deleted. Both scales' ``Property`` nodes stay exactly
#: as they were, which is why the surviving comparison carries the latest
#: evidence rather than a merge of two builds' figures -- averaging a
#: correlation with a stale one would describe no dataset at all.
_FOLD_COMPARISON_SCALES = f"""
UNWIND $pairs AS pair
MATCH (a:Property)-[r:{COMPARISON_RELATIONSHIP}]->(b:Property)
WHERE r.{endpoints.BASE_START} = pair.{endpoints.BASE_START}
  AND r.{endpoints.BASE_END} = pair.{endpoints.BASE_END}
  AND NOT (a.name = pair.start_id AND b.name = pair.end_id)
DELETE r
RETURN count(r) AS folded
"""

#: Properties that both relationships of a reciprocal pair carry with different
#: values, which is the one case where folding one into the other cannot keep
#: both. Read-only, and run before any write, so a graph that would lose
#: something is refused rather than half-migrated.
#:
#: ``documents`` is excluded because it has a conflict policy -- the union --
#: and so does not conflict. Anything else does: the migration has no way to
#: know whether ``annotation: 'reviewed'`` or ``annotation: 'pending'`` is the
#: one to keep, and picking silently is the kind of quiet loss this whole
#: relationship was rewritten to stop.
_CONFLICTING_PAIR_PROPERTIES = f"""
UNWIND $pairs AS pair
MATCH (a:Compound {{public_id: pair.end_id}})
      -[stale:{PAIR_RELATIONSHIP}]->
      (b:Compound {{public_id: pair.start_id}})
MATCH (b)-[live:{PAIR_RELATIONSHIP}]->(a)
UNWIND [k IN keys(stale)
        WHERE k <> '{provenance.DOCUMENTS}'
          AND k IN keys(live)
          AND live[k] <> stale[k]] AS property
RETURN b.public_id AS start_id, a.public_id AS end_id, property,
       toString(live[property]) AS live_value,
       toString(stale[property]) AS stale_value
"""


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


def _batches(frame: pd.DataFrame | RuleBatches, size: int) -> Iterator[list[dict]]:
    if isinstance(frame, RuleBatches):
        for chunk in frame.batches():
            yield from _batches(chunk, size)
        return
    for start in range(0, len(frame), size):
        yield [
            {k: (None if _is_missing(v) else v) for k, v in row.items()}
            for row in frame.iloc[start : start + size].to_dict("records")
        ]


def node_query(label: str, key: str, properties: list[str]) -> str:
    """Cypher to upsert a batch of nodes of one label.

    A property in :data:`ACCUMULATING_NODE_PROPERTIES` is appended to rather
    than replaced, because a node keyed on something shared between builds is
    written again by each of them.
    """
    sets = "\n".join(
        _accumulate(p, var="n") if p in ACCUMULATING_NODE_PROPERTIES
        else f"    SET n.{p} = row.{p}"
        for p in properties if p != key
    )
    return (
        "UNWIND $rows AS row\n"
        f"MERGE (n:{label} {{{key}: row.{key}}})\n"
        f"{sets}"
    ).rstrip()


def _accumulate(prop: str, var: str = "r") -> str:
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
        f"    SET {var}.{prop} = coalesce({var}.{prop}, []) + "
        f"[d IN coalesce(row.{prop}, []) "
        f"WHERE NOT d IN coalesce({var}.{prop}, [])]"
    )


def edge_query(rel_type: str, start_label: str, end_label: str,
               properties: list[str], merge_keys: Sequence[str] = (), *,
               indexed_pair: bool = False) -> str:
    """Cypher to upsert a batch of relationships of one type.

    When ``merge_keys`` are given the relationship is keyed on all of them, so
    several parallel relationships can coexist between the same pair of nodes:
    one per property/environment statistic, as under the bulk importer, and --
    once ``document_key`` is among them -- one per document set that produced
    that statistic.

    A property in :data:`ACCUMULATING_PROPERTIES` is appended to rather than
    replaced, because the same element is reached again by every document it
    appears in.

    ``indexed_pair`` requires distinct measured-pair identities, checked by
    :func:`load_frames`, and the rule index from :func:`create_constraints`.
    """
    start_key = _KEY_PROPERTY[start_label]
    end_key = _KEY_PROPERTY[end_label]
    keys = tuple(merge_keys)
    if keys:
        pattern_keys = ", ".join(f"{k}: row.{k}" for k in keys)
        rel_pattern = f"[r:{rel_type} {{{pattern_keys}}}]"
    else:
        rel_pattern = f"[r:{rel_type}]"
    write = f"MERGE (a)-{rel_pattern}->(b)"
    if indexed_pair:
        if rel_type != "MEASURED_PAIR" or set(keys) != {"rule_environment_key", "constant"}:
            raise ValueError("Indexed lookup requires the standard MEASURED_PAIR key")
        # With both endpoints bound, MERGE plans Expand(Into) even with the
        # rule index. Seek on an unbound relationship and check both ends.
        # Both branches import with WITH for Neo4j before 5.23. The importing
        # WITH cannot filter, so the second WITH handles the null check.
        write = f"""OPTIONAL MATCH (x)-[old:{rel_type} {{{pattern_keys}}}]->(y)
USING INDEX old:{rel_type}(rule_environment_key)
WHERE x = a AND y = b
CALL {{
    WITH old
    WITH old WHERE old IS NOT NULL
    RETURN old AS r
    UNION ALL
    WITH a, b, row, old
    WITH a, b, row, old WHERE old IS NULL
    CREATE (a)-{rel_pattern}->(b)
    RETURN r
}}"""
    sets = "\n".join(
        _accumulate(p) if p in ACCUMULATING_PROPERTIES else f"    SET r.{p} = row.{p}"
        for p in properties
        if p not in {"start_id", "end_id", *keys}
    )
    return (
        "UNWIND $rows AS row\n"
        f"MATCH (a:{start_label} {{{start_key}: row.start_id}})\n"
        f"MATCH (b:{end_label} {{{end_key}: row.end_id}})\n"
        f"{write}\n"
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
        # MEASURED_PAIR gets one index, on the rule environment alone.
        #
        # Measured on the CHEMBL3301361 build, 264,432 relationships:
        # ``MATCH ()-[r:MEASURED_PAIR {rule_environment_key: $k}]->()`` -- "which
        # compound pairs show this transformation" -- took 203 ms and 528,865
        # dbHits unindexed, against 1.8 ms and 20 with this index, which built in
        # 1.4 s.
        #
        # Nothing else is indexed, on evidence rather than thrift:
        #
        # - The headline query, "what changed between A and B", is anchored on
        #   both compounds and served by the Compound.public_id constraint
        #   already: 1.3 ms and 1,235 dbHits, unchanged by any relationship
        #   index. The loader now seeks by rule first in edge_query.
        # - ``radius`` holds 6 values over the whole set -- 44,072 relationships
        #   each in this build -- so an index on it returns a sixth of the graph
        #   and saves little; a radius filter scans, by choice.
        session.run(
            "CREATE INDEX measured_pair_rule_environment IF NOT EXISTS "
            "FOR ()-[r:MEASURED_PAIR]-() ON (r.rule_environment_key)"
        ).consume()
        # PROPERTY_DELTA is read in two shapes. One is anchored on a compound
        # ("what changed around A"), and the Compound.public_id constraint
        # already serves it. The other asks the whole graph for the pairs whose
        # delta in one property crosses a threshold, which is a relationship
        # type scan without an index.
        #
        # Measured on the CHEMBL3301361 build, 53,599 relationships, for
        # base_property = '3301363_LogD7.4_none_none', scale = 'raw',
        # delta > 2.0 (848 matches):
        #
        # - unanchored: 143,175 dbHits scanning the type, 849 with this index
        #   (DirectedRelationshipTypeScan becomes DirectedRelationshipIndexSeek)
        # - compound-anchored: 644 dbHits either way, so the index neither helps
        #   nor hurts that shape
        #
        # The index took 0.5 s to build over the whole set.
        session.run(
            "CREATE INDEX property_delta_base_scale_value IF NOT EXISTS "
            "FOR ()-[r:PROPERTY_DELTA]-() ON (r.base_property, r.scale, r.delta)"
        ).consume()
        # HAS_PROPERTY gets one composite index, on the property, the scale and
        # the value, in that order.
        #
        # It serves the selection a reader of this graph actually makes --
        # "which compounds measure above x for this property, on this scale" --
        # without anchoring on either end. Measured on the CHEMBL3301361 build,
        # 19,284 relationships: ``MATCH ()-[r:HAS_PROPERTY]->() WHERE
        # r.base_property = $p AND r.scale = 'raw' AND r.value > 3.0`` took
        # 47,947 dbHits as a DirectedRelationshipTypeScan over every
        # relationship, against 864 as a DirectedRelationshipIndexSeek with this
        # index, which built in 0.2 s.
        #
        # Nothing else is indexed, on the same evidence:
        #
        # - "a named compound's measured values" is anchored on
        #   ``Compound.public_id`` and served by its constraint: 111 dbHits,
        #   unchanged by this index.
        # - "which compounds have a value for this property" is anchored on
        #   ``Property.name`` and served by its constraint: 9,382 dbHits for
        #   3,126 measurements, likewise unchanged.
        # - ``scale`` alone holds three values, so an index on it returns a
        #   third of the relationships; a composite cannot serve its second
        #   component alone in any case.
        session.run(
            "CREATE INDEX has_property_base_scale_value IF NOT EXISTS "
            "FOR ()-[r:HAS_PROPERTY]-() ON (r.base_property, r.scale, r.value)"
        ).consume()
    _logger.info("Constraints and indexes are in place")


class ConflictingPairProperties(RuntimeError):
    """One matched pair carries one property with two different values.

    Raised before anything is written, so the graph is left exactly as it was
    and the person can decide which value to keep. Two cases reach it: the graph
    holds the pair as two reciprocal relationships whose properties disagree,
    and the incoming frame holds the pair as two rows whose properties disagree.
    Both are the same problem -- folding two records into one when they do not
    agree on what the pair is -- and neither has an answer this code can pick.
    The comment on this module's ``_CONFLICTING_PAIR_PROPERTIES`` says why.
    """


class MissingMergeKey(RuntimeError):
    """A frame cannot supply a merge key its relationship type requires.

    A merge key is a statement about identity, not a
    suggestion: ``PROPERTY_DELTA`` is one relationship per (pair, property,
    document set), so a frame without ``property_name`` has no identity to
    merge on. The keys used to be filtered by what the frame happened to hold,
    which silently narrowed the pattern instead -- a delta frame missing
    ``property_name`` merged on ``document_key`` alone and every property of a
    pair collapsed into one relationship, counted as a complete load because
    every input row matched its endpoints.

    Raised before anything is written, for the same reason the pair-conflict
    check is: each batch is its own auto-commit transaction, so a refusal part
    way through would leave the graph half migrated.

    Which keys a type requires is :data:`TYPE_MERGE_KEYS`, combined with the
    spec entry's own ``merge_keys``. The default ``MERGE_KEY_PROPERTIES`` is a
    list for every relationship type at once, so it stays filtered by the
    frame: a frame carrying none of them -- ``IS_FRAGMENT_OF``, say -- is keyed
    on its endpoints by design.
    """


class RowsNotWritten(RuntimeError):
    """Fewer rows reached the graph than the batch held.

    ``load_frames`` used to count the rows it *sent*, so a batch whose endpoints
    matched nothing was reported as a complete load. The generated query now
    returns its own count, which is the number of rows whose endpoints were
    found and whose node or relationship was merged, and a shortfall is this.

    The usual cause is an endpoint missing from the graph: a key present in an
    edge frame but not in the node frame it refers to, or the two frames
    disagreeing on the key's *type*, which a CSV round trip does when one is
    read with a default ``pd.read_csv``.

    ``rolled_back`` says which of the two write paths raised it, because the
    answer to "what do I retry?" differs. An ordinary batch is written in its
    own auto-commit transaction and whatever landed stays. A comparison batch is
    written with the removal of what it replaces in one transaction, raised from
    inside it, so that batch leaves no trace at all -- see
    :func:`fold_comparison_scales`.
    """

    def __init__(
        self,
        name: str,
        query: str,
        expected: int,
        written: int,
        batch: list[dict],
        rolled_back: bool = False,
    ) -> None:
        self.name = name
        self.query = query
        self.expected = expected
        self.written = written
        self.rolled_back = rolled_back
        missing = expected - written
        example = ""
        if batch:
            row = batch[0]
            keys = [k for k in ("start_id", "end_id") if k in row] or list(row)[:1]
            shown = ", ".join(f"{k}={row[k]!r} ({type(row[k]).__name__})" for k in keys)
            example = f" The batch's first row is {shown}."
        # What an operator has to know is what to retry, and that differs
        # between the two write paths. Saying "nothing is rolled back" of a
        # batch that *was* rolled back would send them looking for rows the
        # graph never took.
        outcome = (
            "This batch was rolled back, so neither its rows nor the removal of "
            "what they replace is in the graph; batches before it are "
            "committed, so retry from this one."
            if rolled_back else
            "Nothing is rolled back: the rows that did land are written."
        )
        super().__init__(
            f"{name}: {written} of {expected} rows reached the graph from "
            f"{query}, so {missing} did not. An endpoint is missing from the "
            f"graph, or the node frame and this frame disagree on the key's "
            f"type.{example} {outcome}"
        )


#: The opening clause every generated query starts with, which
#: :func:`_counting_query` rewrites so each input row keeps an identity.
_UNWIND_ROWS = "UNWIND $rows AS row\n"


def _counting_query(query: str, variable: str) -> str:
    """``query`` rewritten to count the input rows that reached the graph.

    The batch is unwound **by index**, and the count is of distinct indices
    rather than of the bound node or relationship. Counting the binding is
    wrong, because ``MERGE`` binds an existing match the way ``MATCH`` does: if
    the graph already holds two parallel relationships between one pair of
    nodes that satisfy the merge key, one input row yields two rows, and a batch
    of (A, B) and (A, missing) returns 2 for 2 inputs -- the missing endpoint
    masked by the duplicate. Verified against a live server on
    ``HAS_PARENT_ENVIRONMENT``, whose merge key is empty, with two parallel
    relationships planted: the binding count returned 2 of 2 and raised nothing,
    and a single input row with two matches returned 2 for 1 row sent.

    Parallel relationships are not hypothetical here: ``edge_query``'s own
    docstring contemplates them, mmp_kg 0.1 loaded this graph with the bulk
    importer, which does not de-duplicate, and a graph may predate any of this.

    Counting distinct indices also keeps two identical input rows distinct,
    where counting bindings would fold them together.

    Being an aggregate, the query returns one record per batch, holding the
    number of input positions whose ``MATCH`` succeeded -- which is what
    ``load_frames`` reads, with ``single()``. It costs no extra round trip,
    unlike reading the rows back, which would double the round trips on the
    largest frames to learn what the write itself can report. It is
    also exact where the result summary's counters are not: those cannot tell an
    idempotent reload from a total failure, reporting
    ``relationships_created=0`` either way and, for a query carrying no ``SET``,
    ``properties_set=0`` as well.
    """
    if not query.startswith(_UNWIND_ROWS):
        raise ValueError(
            f"a generated query must start with {_UNWIND_ROWS!r} so its rows can "
            f"be counted by input position; this one starts {query[:40]!r}"
        )
    indexed = (
        "UNWIND range(0, size($rows) - 1) AS input_index\n"
        "WITH input_index, $rows[input_index] AS row\n"
        + query[len(_UNWIND_ROWS):]
    )
    return f"{indexed}\nRETURN count(DISTINCT input_index) AS written"


class UnreadablePairFrame(ValueError):
    """A cell of a matched-pair frame cannot be read as the property it names.

    Raised before anything is written. The two cases are a list that arrived as
    text and a count that is not a number; both come from reading an export back
    from CSV, where every cell is a string.
    """


class UnreadableListProperty(UnreadablePairFrame):
    """A list-valued property arrived as text rather than as a list.

    What a CSV round trip does to ``documents``: ``to_csv`` writes the list's
    ``repr`` and ``read_csv`` hands back the string ``"['CHEMBL3301361']"``.
    Guessing at the text would mean a parser deciding what counts as a document
    id, and reading it as "no documents" would quietly drop provenance, so the
    frame is refused and the caller is told how to convert it.
    """


class UnreadableContextCount(UnreadablePairFrame):
    """``context_count`` holds something that is not a number.

    Unlike a list, the text form of a count is unambiguous, so it is converted
    rather than refused; this is for a value that is not a number at all.
    """


def _reject_unreadable_lists(frame: pd.DataFrame) -> None:
    """Refuse a frame whose list-valued properties are strings.

    Checked before anything else, including the early return for a frame with
    no duplicate pairs, because the hazard is not the folding: a string cell
    survives the fold untouched and then reaches Cypher, where appending to a
    list property with ``[d IN row.documents ...]`` over a string is a type
    error at best. The fold made it worse rather than causing it -- a string is
    neither list nor tuple, so the union saw no documents and wrote an empty
    list over whatever the relationship held.
    """
    for column in ACCUMULATING_PROPERTIES:
        if column not in frame.columns:
            continue
        for position, value in enumerate(frame[column]):
            if value is None or isinstance(value, (list, tuple)):
                continue
            if _is_missing(value):
                continue
            raise UnreadableListProperty(
                f"Column {column!r} of the matched-pair frame holds "
                f"{value!r} at row {position}, which is text and not a list. "
                f"A CSV written by an earlier run stores the list's repr, and "
                f"reading it back gives the text; nothing has been written. "
                f"Convert the column before loading, for example with "
                f"ast.literal_eval, or re-export from the mmpdb database, "
                f"which yields lists directly."
            )


def _refuse_count(column: pd.Series, bad: pd.Series, because: str) -> None:
    """Raise for the first offending cell, found by position and not by label.

    ``idxmax`` returns the index *label*, which is not a row number: on a frame
    indexed ``['x', 'y', 'z']`` it gave ``'z'`` and ``int('z')`` raised a bare
    ``ValueError``, and on the repeated index that ``concat`` produces, looking
    the label up returned several cells and printed them all as "the" value.
    """
    positions = bad.to_numpy().nonzero()[0]
    if not len(positions):
        return
    position = int(positions[0])
    value = column.iloc[position]
    # numpy scalars repr as np.float64(1.5), which is noise in a message meant
    # to point at a cell of someone's export.
    value = value.item() if hasattr(value, "item") else value
    raise UnreadableContextCount(
        f"Column 'context_count' of the matched-pair frame holds "
        f"{value!r} at row {position} (of "
        f"{len(positions)} such), which is {because}. It is a count of mmpdb "
        f"pair rows, so it has to be a whole number of them and cannot be "
        f"negative; nothing has been written. Correct the export, or "
        f"re-export from the mmpdb database."
    )


def _numeric_context_count(frame: pd.DataFrame) -> pd.DataFrame:
    """Make ``context_count`` a whole non-negative number, or refuse the frame.

    A CSV read with ``dtype=str`` hands the counts back as text, and two of
    those summed concatenate rather than add: 2 and 3 became ``'23'``. A single
    row escaped the fold entirely and reached Neo4j as a string, so the property
    was stored as text and every comparison and aggregation over it in the
    documented queries silently did the wrong thing.

    Converted rather than only rejected, because the text is unambiguous here --
    a count is an integer, with none of the "what is a document id" question a
    list of strings raises -- and left as a nullable integer so that a pair with
    no count keeps none.

    The values are then checked, on *both* paths, rather than only the ones that
    arrived as text. A number that is already numeric can still be no possible
    count: 1.5 and 2.0 summed to 3.5, -1.0 came through unchanged, ``True`` and
    ``False`` converted to 1 and 0, and the string ``'1.5'`` reached
    ``astype("Int64")`` and raised a bare ``TypeError`` about casting rather
    than saying what was wrong with the data. Each of those is now
    :exc:`UnreadableContextCount` with the offending cell named.
    """
    if "context_count" not in frame.columns:
        return frame
    column = frame["context_count"]
    present = column.notna()

    # A bool is an int in Python's arithmetic but not a count of anything, and
    # to_numeric turns it into 1 or 0 without complaint. Caught by dtype for a
    # bool column and element-wise for an object column holding Python bools.
    is_bool = pd.Series(
        [isinstance(v, bool) for v in column], index=column.index
    ) if column.dtype == object else pd.Series(
        pd.api.types.is_bool_dtype(column), index=column.index
    )
    _refuse_count(column, is_bool & present, "true or false and not a number")

    if pd.api.types.is_numeric_dtype(column):
        numeric = column
    else:
        numeric = pd.to_numeric(column, errors="coerce")
        # An empty cell is an absence, as a missing one is, not a bad value.
        blank = column.astype(str).str.strip() == ""
        _refuse_count(column, numeric.isna() & present & ~blank, "not a number")
        present = present & ~blank

    as_float = pd.to_numeric(numeric, errors="coerce").astype(float)
    _refuse_count(column, present & ~np.isfinite(as_float), "not a finite number")
    _refuse_count(column, present & (as_float < 0), "negative")
    _refuse_count(
        column, present & np.isfinite(as_float) & (as_float % 1 != 0),
        "not a whole number",
    )
    if pd.api.types.is_integer_dtype(column) and not isinstance(
        column.dtype, pd.api.extensions.ExtensionDtype
    ):
        # Already a plain integer column and every value has passed: leave the
        # frame exactly as the export produced it.
        return frame
    return frame.assign(context_count=as_float.astype("Int64"))


def _incoming_pair_conflicts(
    ordered: pd.DataFrame, properties: Sequence[str]
) -> list[dict]:
    """Pairs whose rows disagree on a property, before anything is folded.

    Read-only. Needed because folding two rows into one has to answer what the
    pair's properties are, and where the rows disagree there is no answer: the
    earlier version of this returned null, which is not "unknown" to the write
    that follows but ``SET r.property = null``, i.e. remove whatever the graph
    held. Reported here with the pair and both values so the caller can fix the
    export rather than discovering a property had gone.

    ``documents`` is exempt, having the union as its policy, and so is
    ``context_count``, whose rows are counts over disjoint sets of ``pair`` rows
    and so sum rather than conflict.
    """
    checked = [
        c for c in properties
        if c not in ACCUMULATING_PROPERTIES and c != "context_count"
    ]
    if not checked:
        return []
    grouped = ordered.groupby(["start_id", "end_id"], sort=False)
    conflicts: list[dict] = []
    for column in checked:
        try:
            counts = grouped[column].nunique(dropna=True)
        except TypeError as exc:
            # unique() hashes, so a column of lists cannot be compared at all.
            raise ConflictingPairProperties(
                f"Column {column!r} of the matched-pair frame holds values "
                f"that cannot be compared ({exc}), so rows for one pair cannot "
                f"be folded into one relationship. Only "
                f"{', '.join(ACCUMULATING_PROPERTIES)} is merged as a list; "
                f"nothing has been written."
            ) from exc
        for start, end in counts[counts > 1].index:
            values = ordered.loc[
                (ordered["start_id"] == start) & (ordered["end_id"] == end), column
            ].dropna().unique()
            conflicts.append({
                "start_id": start, "end_id": end, "property": column,
                "values": [str(v) for v in values],
            })
    return conflicts


def canonical_pair_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Order each row's two compound ids and group on the ordered pair.

    The export query already does this, so for a frame this pipeline produced
    the result is the frame itself. It is done again here because the *loader*
    is what must not create a duplicate, and it cannot assume its input is
    canonical: a frame from a CSV an older version wrote holds mmpdb's order,
    and passing those rows to a directed ``MERGE`` recreates exactly the pair of
    relationships this release exists to collapse -- on the second load of a
    reverse-only row, even without a reciprocal in the frame.

    ``documents`` is unioned, as it is everywhere else. ``context_count`` is
    summed only where *every* row of a group has one, because the counts are
    over disjoint sets of ``pair`` rows and so add up; where none has one the
    result has none, and where only some do the answer is unknown and is left
    empty rather than invented by treating the others as zero.

    Raises :exc:`ConflictingPairProperties` where the rows for one pair disagree
    on any other property, and :exc:`UnreadableListProperty` where a list-valued
    property arrived as text. Both are raised before the caller writes anything.
    """
    if frame.empty or not {"start_id", "end_id"} <= set(frame.columns):
        return frame

    _reject_unreadable_lists(frame)
    frame = _numeric_context_count(frame)

    ordered = frame.copy()
    # Compare as text -- the convention is lexicographic -- but write the values
    # back as they arrived. Casting them would retype the Compound keys that the
    # endpoint MATCH looks up while the node frame keeps whatever dtype it has:
    # a CSV replay read with a default ``pd.read_csv`` gives integers in both,
    # and stringifying only these columns made the MATCH find no node, so the
    # load wrote no relationship while still reporting every row as sent.
    first, second = ordered["start_id"], ordered["end_id"]
    swap = first.astype(str) > second.astype(str)
    ordered["start_id"] = first.where(~swap, second)
    ordered["end_id"] = second.where(~swap, first)
    if not ordered.duplicated(subset=["start_id", "end_id"]).any():
        return ordered

    others = [c for c in ordered.columns if c not in ("start_id", "end_id")]
    conflicts = _incoming_pair_conflicts(ordered, others)
    if conflicts:
        shown = "; ".join(
            f"{c['start_id']}/{c['end_id']} {c['property']}="
            f"{' against '.join(repr(v) for v in c['values'])}"
            for c in conflicts[:5]
        )
        raise ConflictingPairProperties(
            f"{len(conflicts)} matched pair(s) arrive as two rows carrying the "
            f"same property with different values, so folding them into one "
            f"relationship would discard a value: {shown}"
            f"{', ...' if len(conflicts) > 5 else ''}. Nothing has been "
            f"written. Reconcile the rows in the export and load again; only "
            f"{', '.join(ACCUMULATING_PROPERTIES)} is merged automatically, "
            f"and context_count is summed."
        )

    def _fold(group: pd.Series):
        if group.name in ACCUMULATING_PROPERTIES:
            seen: list[str] = []
            for value in group:
                for document in value if isinstance(value, (list, tuple)) else []:
                    if document not in seen:
                        seen.append(document)
            return seen
        if group.name == "context_count":
            return group.sum() if group.notna().all() else None
        # Any other property: one value, the rows having been checked to agree
        # on it, or nothing where no row has one.
        distinct = group.dropna().unique()
        return distinct[0] if len(distinct) else None

    folded = (
        ordered.groupby(["start_id", "end_id"], as_index=False, sort=False)[others]
        .agg(_fold)
        if others
        else ordered.drop_duplicates(subset=["start_id", "end_id"])
    )
    _logger.warning(
        "Matched pairs: %d of %d incoming rows were not in the canonical order; "
        "they have been ordered and grouped into %d, so the load cannot create "
        "a second relationship between one pair of compounds. A frame from an "
        "export older than this release holds mmpdb's order; re-export it to "
        "get context_count as well.",
        int(swap.sum()), len(ordered), len(folded),
    )
    return folded.reset_index(drop=True)


def _has_pair_columns(frame: pd.DataFrame) -> bool:
    return not frame.empty and {"start_id", "end_id"} <= set(frame.columns)


def _pair_batches(pairs: list[dict], size: int) -> Iterator[list[dict]]:
    for start in range(0, len(pairs), size):
        yield pairs[start:start + size]


def _pair_endpoints(frame: pd.DataFrame) -> list[dict]:
    """The ``{start_id, end_id}`` rows the migration looks the reverse of up.

    A row whose two ids are equal is left out. Its "reverse" is the very
    relationship it names, so the migration would match a compound's
    relationship to itself, merge it with itself and then delete it. mmpdb does
    not produce such a pair -- ``compound1_id`` and ``compound2_id`` are
    different compounds -- but a caller passing frames of its own can, and
    destroying the relationship is the worst available answer.

    The ids are passed on as they arrived rather than stringified. They are
    looked up against ``Compound.public_id``, so retyping them here would stop
    the lookup matching a graph whose keys came from a frame this never saw.
    """
    return [
        {"start_id": start, "end_id": end}
        for start, end in zip(frame["start_id"], frame["end_id"], strict=True)
        if str(start) != str(end)
    ]


def check_pair_property_conflicts(
    driver: Driver,
    frame: pd.DataFrame,
    settings: Settings | None = None,
    *,
    before_any_write: bool = True,
) -> None:
    """Refuse, before anything is written, a graph the migration cannot fold.

    Read-only. Raises :exc:`ConflictingPairProperties` where the graph holds one
    of ``frame``'s pairs as two reciprocal relationships carrying the same
    property with different values, naming the pair, the property and both
    values.

    Separate from :func:`normalise_pair_direction`, and run over *every* batch
    before that function writes anything, because each ``session.run`` is its
    own auto-commit transaction: checking a batch and then migrating it, batch
    by batch, left the batches before the conflict migrated and committed while
    the exception said nothing had been written. Neo4j has no transaction that
    could span the whole migration at any realistic size, so the guarantee has
    to come from reading everything first and only then writing.

    :func:`load_frames` calls this before its own first write, so a load that
    will be refused has not created a node or a constraint either. That is what
    ``before_any_write`` reports: the call :func:`normalise_pair_direction`
    makes for itself passes ``False``, because a conflict that appears between
    the two checks is caught after the load has committed nodes, and the message
    should not then claim the graph is untouched.

    **One writer at a time.** The guarantee is about this load, not about the
    database: it reads every pair first and only then writes, so it cannot
    half-migrate on a conflict that was already there. It does not isolate the
    pairs between the check and the migration, which Neo4j could only do in a
    transaction spanning the whole migration -- not available at this size. A
    conflict another process introduces in that window is either caught by the
    second check, after nodes have been written, or folded by the migration
    without being seen. Nothing else should be editing the ``IS_MMP_OF``
    relationships of the pairs a load covers while it runs.
    """
    settings = settings or get_settings()
    pairs = _pair_endpoints(frame) if _has_pair_columns(frame) else []
    if not pairs:
        return
    conflicts: list[dict] = []
    with driver.session(database=settings.neo4j_database) as session:
        for batch in _pair_batches(pairs, settings.batch_size):
            conflicts += [
                dict(record)
                for record in session.run(_CONFLICTING_PAIR_PROPERTIES, pairs=batch)
            ]
    if not conflicts:
        return
    shown = "; ".join(
        f"{c['start_id']}/{c['end_id']} {c['property']}="
        f"{c['live_value']!r} against {c['stale_value']!r}"
        for c in conflicts[:5]
    )
    raise ConflictingPairProperties(
        f"{len(conflicts)} matched pair(s) are stored as two relationships "
        f"carrying the same property with different values, so folding them "
        f"into one would discard a value: {shown}"
        f"{', ...' if len(conflicts) > 5 else ''}. "
        + ("Nothing has been written. " if before_any_write else
           f"No {PAIR_RELATIONSHIP} has been migrated, but a load that had "
           f"already begun may have written nodes or other relationships "
           f"before this. ")
        + f"Reconcile or remove the property on one of each pair's two "
        f"{PAIR_RELATIONSHIP} relationships and load again; only "
        f"{', '.join(ACCUMULATING_PROPERTIES)} is merged automatically."
    )


def normalise_pair_direction(
    driver: Driver,
    frame: pd.DataFrame,
    settings: Settings | None = None,
) -> int:
    """Put the pairs ``frame`` is about to write the canonical way round.

    Returns how many relationships moved. Run immediately before those rows are
    written, so that a graph loaded before the ordering convention existed is
    brought up to it for exactly those pairs instead of gaining a second
    relationship beside each stale one. The comment on this module's
    ``_NORMALISE_PAIR_DIRECTION`` says why the ``MERGE`` cannot do this itself,
    and why this is scoped to the frame rather than to the graph.

    Idempotent: once a pair is stored the canonical way round there is no
    reverse of it left to match, so a second run moves nothing.

    A relationship moved here keeps every property it had, so nothing is lost.
    Where that cannot be honoured -- a reciprocal pair carrying one property
    with two different values -- :exc:`ConflictingPairProperties` is raised by
    :func:`check_pair_property_conflicts`, over every batch, before this writes
    anything at all, rather than one value being chosen silently.

    What it cannot do is invent a ``context_count`` for a relationship that
    never had one: the count was never recorded and cannot be recovered from the
    graph. The pairs in this frame gain one from the load that follows; any
    other pair keeps none until its documents are rebuilt.
    """
    settings = settings or get_settings()
    if not _has_pair_columns(frame):
        return 0

    pairs = _pair_endpoints(frame)
    if not pairs:
        return 0
    # Every batch, read-only, before the first one is written. Checking and
    # then migrating batch by batch committed the batches before a conflict,
    # because each session.run is its own auto-commit transaction.
    check_pair_property_conflicts(driver, frame, settings, before_any_write=False)
    normalised = 0
    with driver.session(database=settings.neo4j_database) as session:
        for batch in _pair_batches(pairs, settings.batch_size):
            # One statement, so a relationship is never left deleted with its
            # replacement unwritten.
            result = session.run(_NORMALISE_PAIR_DIRECTION, pairs=batch)
            normalised += result.single()["normalised"]
            result.consume()

        if not normalised:
            _logger.info(
                "Matched pairs: every %s this load writes is already stored the "
                "canonical way round", PAIR_RELATIONSHIP,
            )
            return 0
        countless = session.run(
            f"MATCH ()-[r:{PAIR_RELATIONSHIP}]->() WHERE r.context_count IS NULL "
            "RETURN count(r) AS c"
        ).single()["c"]
    _logger.warning(
        "Matched pairs: moved %d %s stored against the ordering convention, "
        "folding each into the relationship already there where there was one. "
        "A graph loaded before the convention existed holds them in mmpdb's "
        "order, and loading over them would otherwise have added a second "
        "relationship beside each one. %d %s in the graph now carry no "
        "context_count; the pairs in this load gain one from it, and any other "
        "keeps none until its documents are rebuilt.",
        normalised, PAIR_RELATIONSHIP, countless, PAIR_RELATIONSHIP,
    )
    return normalised


def comparison_pairs(rows: list[dict]) -> list[dict]:
    """The base pairs and resolved endpoints of one batch of comparison rows."""
    wanted = ("start_id", "end_id", endpoints.BASE_START, endpoints.BASE_END)
    seen: dict[tuple, dict] = {}
    for row in rows:
        if any(row.get(key) is None for key in wanted):
            continue
        pair = {key: str(row[key]) for key in wanted}
        seen[tuple(pair.values())] = pair
    return list(seen.values())


def fold_comparison_scales(tx, rows: list[dict]) -> int:
    """Leave one ``COMPARABLE_WITH`` per base pair in ``rows``.

    Returns how many stale relationships were removed. Takes a transaction
    rather than a driver, and **must** run in the same transaction that writes
    the replacement, after that write: the old evidence is then removed only if
    its replacement has landed, and a write that fails -- a missing endpoint, a
    server error, a later batch that never ran -- rolls the deletion back with
    it. Consuming the deletes first, in their own auto-commit transactions, lost
    the previous comparisons for every pair in the frame including the batches
    that were never attempted. This module's ``_FOLD_COMPARISON_SCALES`` says
    why ``MERGE`` cannot do the folding itself, and why it is scoped to the rows
    in hand.

    Idempotent: a second run of the same rows finds only the relationship they
    wrote, which it does not match.

    The surviving comparison is the one this batch wrote, carrying this build's
    evidence. Both scales' ``Property`` nodes are untouched.
    """
    pairs = comparison_pairs(rows)
    if not pairs:
        return 0
    result = tx.run(_FOLD_COMPARISON_SCALES, pairs=pairs)
    folded = result.single()["folded"]
    result.consume()
    if folded:
        _logger.warning(
            "Endpoint pooling: removed %d stale %s relationship(s) attached to "
            "another scale's Property nodes for %d base pair(s) this load "
            "writes. A graph built with different --property-scale settings "
            "holds the same comparison between differently named nodes, and "
            "loading over it would otherwise have left two relationships for "
            "one pair of columns. The surviving one carries this build's "
            "evidence; both scales' Property nodes are unchanged.",
            folded, COMPARISON_RELATIONSHIP, len(pairs),
        )
    return folded


def _with_document_fallback(
    item: dict, frame: pd.DataFrame | RuleBatches
) -> pd.DataFrame | RuleBatches:
    """Give an unattributed edge frame the reserved document key.

    An export made without provenance still has to be keyed on a document, or
    its single row matches every attributed copy of the relationship at once and
    one ``SET`` replaces all their values while leaving the document labels in
    place. ``UNATTRIBUTED`` makes it its own relationship instead.

    Which relationships that applies to is declared in
    :data:`provenance.DOCUMENT_KEYED_TYPES` rather than inferred from a column:
    a pair delta is keyed on the document set for the same reason a statistic
    is -- the values it is computed from are a function of the build -- but it
    carries no ``rule_key`` to be recognised by.

    Keyed on the relationship *type*, not the query name, because
    ``load_frames(spec=...)`` takes a frame under any name the caller likes: an
    aliased frame writing ``MMP_RULE_ENVIRONMENT`` or ``PROPERTY_DELTA`` is the
    same relationship in the graph and needs the same protection. The
    ``rule_key`` test is kept beside it, so a caller's own type carrying
    ``rule_key`` is still covered.
    """
    if provenance.DOCUMENT_KEY in frame.columns:
        return frame
    if (item["type"] not in provenance.DOCUMENT_KEYED_TYPES
            and "rule_key" not in frame.columns):
        return frame
    _logger.warning(
        "%s carries no document provenance; its %s rows are keyed as %r so they "
        "cannot overwrite attributed ones",
        item["query"], item["type"], provenance.UNATTRIBUTED,
    )
    return frame.assign(**{provenance.DOCUMENT_KEY: provenance.UNATTRIBUTED})


def _required_merge_keys(item: dict) -> tuple[str, ...]:
    """The merge keys this edge must be written on, in pattern order.

    The relationship type's own keys and the spec entry's declared ones, with
    the type's taken whether or not the entry declares anything: an aliased
    spec, or one that simply leaves ``merge_keys`` out, must not be able to
    write a ``PROPERTY_DELTA`` on a narrower identity than the graph holds.
    Empty for a type with no required keys, which is then keyed on the filtered
    default as before.
    """
    return tuple(dict.fromkeys((
        *TYPE_MERGE_KEYS.get(item["type"], ()),
        *(item.get("merge_keys") or ()),
    )))


def _merge_keys_for(item: dict, properties: list[str]) -> list[str]:
    """Every merge key this edge is written on, in pattern order.

    The required keys -- the type's and the entry's -- and then whichever of
    the defaults the frame carries. A spec entry's ``merge_keys`` **adds** to
    the identity rather than replacing it, because a declaration that narrows
    the key does not narrow what the graph holds: ``HAS_PROPERTY`` declared as
    ``("property_name",)`` merged two builds' measurements of one compound into
    one relationship, and ``document_key``, no longer part of the pattern, was
    written by the following ``SET``, so the second build replaced the first
    build's key *and* its value while every input row still matched its
    endpoints. The same held for ``MMP_RULE_ENVIRONMENT`` declared as
    ``("rule_key",)``. Only a key the frame cannot supply is dropped, as before.
    """
    keys = list(_required_merge_keys(item))
    keys += [
        key for key in MERGE_KEY_PROPERTIES
        if key in properties and key not in keys
    ]
    return keys


def _require_merge_keys(item: dict, frame: pd.DataFrame) -> None:
    """Refuse a frame that cannot supply a merge key this edge requires.

    Presence *and* content: a column of nulls keys every row on ``null``, which
    merges them together as surely as a missing column narrows the pattern.
    Raises :class:`MissingMergeKey`, which says what the narrowed pattern would
    have done.
    """
    declared = _required_merge_keys(item)
    if not declared:
        return
    absent = [key for key in declared if key not in frame.columns]
    null = [
        key for key in declared
        if key in frame.columns and frame[key].isna().any()
    ]
    if not absent and not null:
        return
    reasons = []
    if absent:
        reasons.append(f"no column for {', '.join(repr(k) for k in absent)}")
    if null:
        reasons.append(
            "null values in "
            + ", ".join(
                f"{k!r} ({int(frame[k].isna().sum())} of {len(frame)} rows)"
                for k in null
            )
        )
    kept = [k for k in declared if k not in absent and k not in null]
    raise MissingMergeKey(
        f"{item['query']} is declared as one {item['type']} per "
        f"({', '.join(declared)}) and its two endpoints, but the frame has "
        f"{' and '.join(reasons)}. Written as it stands it would merge on "
        f"{('the endpoints and ' + ', '.join(kept)) if kept else 'the endpoints'} "
        f"alone, collapsing rows that differ only in the missing key into one "
        f"relationship -- and every input row would still match its endpoints, "
        f"so the load would report itself complete. Add the column to the frame, "
        f"or declare the identity the frame actually has."
    )


def load_frames(
    frames: dict[str, pd.DataFrame | RuleBatches],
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
        # Before create_constraints, which is itself a write, and before any
        # node: a load that is going to be refused must not have changed the
        # graph at all, and the refusal says so. The fold is done here too, so
        # a frame that cannot be folded is refused for the same reason and at
        # the same point, and so that it is not done twice.
        #
        # Keyed on the query, not the spec's position, and only for a frame
        # that is actually present and not empty: the default spec names the
        # pair relationship whatever the export holds, which is how testing the
        # spec came to run the migration for a load with no pair rows at all.
        pair_frames = {
            item["query"]: canonical_pair_frame(frames[item["query"]])
            for item in spec
            if item["kind"] == "edges" and item["type"] == PAIR_RELATIONSHIP
            and frames.get(item["query"]) is not None
            and not frames[item["query"]].empty
        }
        for pair_frame in pair_frames.values():
            check_pair_property_conflicts(driver, pair_frame, settings)

        # The document fallback and the merge-key check both happen here,
        # before create_constraints and before the first batch: a load that is
        # going to be refused must not have changed the graph, and the keys a
        # frame is written under must be settled before any of it lands.
        prepared: dict[str, pd.DataFrame | RuleBatches] = {}
        for item in spec:
            frame = pair_frames.get(item["query"], frames.get(item["query"]))
            if frame is None or frame.empty or item["kind"] != "edges":
                continue
            frame = _with_document_fallback(item, frame)
            if isinstance(frame, RuleBatches):
                for chunk in frame.batches():
                    _require_merge_keys(item, chunk)
            else:
                _require_merge_keys(item, frame)
            prepared[item["query"]] = frame

        create_constraints(driver, settings)
        for item in spec:
            frame = prepared.get(
                item["query"],
                pair_frames.get(item["query"], frames.get(item["query"])),
            )
            if frame is None or frame.empty:
                _logger.warning("Nothing to load for %s", item["query"])
                written[item["query"]] = 0
                continue

            if item["kind"] == "edges" and item["type"] == PAIR_RELATIONSHIP:
                # Immediately before this frame is written. Both steps are
                # scoped to the rows in hand -- see canonical_pair_frame and
                # normalise_pair_direction -- so a load writes no pair it was
                # not given and touches no pair it does not write.
                normalise_pair_direction(driver, frame, settings)

            properties = list(frame.columns)
            if item["kind"] == "nodes":
                label = item["label"]
                query = node_query(label, item["key"], properties)
                name = label
            else:
                # The UNATTRIBUTED fallback was applied above, before any write.
                #
                # The keys the type requires and the entry declares -- the
                # same list the preflight checked, so they are all present and
                # non-null here -- and then the defaults the frame carries.
                # Taken by type as well as by entry because a spec that omits
                # merge_keys must not fall back to the filtered default, which
                # for a delta frame is document_key alone: every property of one
                # pair would merge into a single relationship, and the loader's
                # count -- of input rows whose endpoints matched, not of
                # relationships written -- would report that as a complete load.
                # A declaration adds to the identity rather than replacing it,
                # for the reason given in _merge_keys_for.
                merge_keys = _merge_keys_for(item, properties)
                # An optional lookup can see several misses before any CREATE.
                # Use it only for distinct, complete exported identities. Keep
                # MERGE semantics for repeated rows, nulls and custom keys.
                indexed_pair = (
                    item["type"] == "MEASURED_PAIR"
                    and set(merge_keys) == {"rule_environment_key", "constant"}
                    and isinstance(frame, pd.DataFrame)
                    and not frame[merge_keys].isna().any().any()
                    and not frame.duplicated(["start_id", "end_id", *merge_keys]).any()
                )
                query = edge_query(
                    item["type"], item["start"], item["end"], properties, merge_keys,
                    indexed_pair=indexed_pair,
                )
                name = item["type"]

            count = 0
            counting = _counting_query(query, "n" if item["kind"] == "nodes" else "r")
            # A comparison replaces whatever the graph holds for its base pair,
            # so its write and that removal have to succeed or fail together.
            folds = (item["kind"] == "edges"
                     and item["type"] == COMPARISON_RELATIONSHIP)
            with driver.session(database=settings.neo4j_database) as session:
                for batch in _batches(frame, settings.batch_size):
                    if folds:
                        # One explicit write transaction per batch: the count is
                        # checked and the shortfall raised inside it, so the
                        # fold rolls back with the write that did not land, and
                        # a batch that is never reached leaves the graph as it
                        # was. See fold_comparison_scales.
                        landed = session.execute_write(
                            _write_then_fold, counting, batch, name, item["query"]
                        )
                    else:
                        # The query returns its own count, so this is what the
                        # server wrote rather than what was sent, at no extra
                        # round trip. Reading the value also consumes the
                        # result: session.run() can return before the implicit
                        # transaction has committed, and a failure on an
                        # unprocessed result is suppressed when the session
                        # closes, which would report a successful load that
                        # never happened.
                        record = session.run(counting, rows=batch).single()
                        landed = 0 if record is None else record["written"]
                    if landed != len(batch):
                        raise RowsNotWritten(
                            name, item["query"], len(batch), landed, batch
                        )
                    count += landed
                    _logger.info("  %s: %d/%d", name, count, len(frame))
            written[item["query"]] = count
            _logger.info("Loaded %d %s", count, name)
    finally:
        if own_driver:
            driver.close()

    return written


def _write_then_fold(
    tx, counting: str, batch: list[dict], name: str, query: str
) -> int:
    """Write one batch of comparisons, then remove what it replaces.

    The transaction function behind the comparison path of :func:`load_frames`.
    The shortfall is raised **here**, inside the transaction, rather than by the
    caller: raising after the transaction committed would leave the fold's
    deletions in the graph with nothing written in their place.
    """
    record = tx.run(counting, rows=batch).single()
    landed = 0 if record is None else record["written"]
    if landed != len(batch):
        raise RowsNotWritten(
            name, query, len(batch), landed, batch, rolled_back=True
        )
    fold_comparison_scales(tx, batch)
    return landed


def graph_summary(
    driver: Driver,
    settings: Settings | None = None,
    spec: tuple[dict, ...] = GRAPH_SPEC,
) -> dict[str, int]:
    """Node and relationship counts, for reporting after a load.

    The relationship types come from ``spec``, so an element the pipeline loads
    cannot be missing from what it reports.
    """
    settings = settings or get_settings()
    out: dict[str, int] = {}
    with driver.session(database=settings.neo4j_database) as session:
        for label in _KEY_PROPERTY:
            out[label] = session.run(
                f"MATCH (n:{label}) RETURN count(n) AS c"
            ).single()["c"]
        # Taken from the spec rather than listed here. The list was hand-written
        # and adding MEASURED_PAIR to the spec left it out, so the pipeline
        # loaded 264,432 relationships and then reported a graph with none of
        # them -- the summary being the only thing most runs look at. Ordered by
        # first appearance in the spec, de-duplicated: DERIVED_FROM is exported
        # by two queries.
        for rel in dict.fromkeys(
            item["type"] for item in spec if item["kind"] == "edges"
        ):
            out[rel] = session.run(
                f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c"
            ).single()["c"]
    return out
