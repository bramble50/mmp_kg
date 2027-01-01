"""Queries that reshape an mmpdb database into graph nodes and edges.

Verified against the mmpdb 3.1.6 schema:
https://github.com/rdkit/mmpdb/blob/master/mmpdblib/schema.sql

Note for anyone porting from mmp_kg 0.1: mmpdb 3.x replaced the
``environment_fingerprint.fingerprint`` column with ``smarts``,
``pseudosmiles`` and ``parent_smarts``. The queries below use
``pseudosmiles`` (a readable SMILES-like depiction of the environment) and
carry ``smarts`` alongside it.

The one place the graph deliberately differs from mmpdb
=======================================================

``get_fragment_fragment_edges`` stores nothing where mmpdb stored
:data:`SENTINEL_PAIRED_T`. Everywhere else these queries carry mmpdb's values
through unchanged, and :func:`mmp_kg.utils.rule_statistics.report_statistic_distribution_agreement`
checks that what it wrote follows its own definitions.

The placeholder is not a measurement. It is what mmpdb writes when ``std`` is
nought and ``avg / std`` therefore has no value, and NULL is already what this
graph means by "this statistic is not a measurement": mmpdb itself writes NULL
for all five spread statistics on a single-pair rule environment, and
:data:`mmp_kg.utils.censored_edges.SUPERSEDED_STATISTICS` is written as nulls on
a ``count = 0`` relationship, on the principle that a build which counted
nothing "can assert nothing -- neither a figure nor the nought that would claim
it had looked". ``100000000`` is such a figure.

Storing it was a trap in three places where NULL behaves correctly and the
placeholder does not: it is included in ``avg()`` and the other aggregations,
which NULL is excluded from; it passes a threshold such as
``WHERE r.paired_t > 5``, which NULL fails; and it reaches a model as a feature
eight orders of magnitude from any real value, where NULL would be imputed or
dropped. It is also unsigned, so 1,121 relationships whose ``avg`` is negative
carried the largest positive t statistic in the table.

Nothing is lost. ``count > 1 AND paired_t IS NULL`` selects exactly the rows
whose statistic was suppressed, mmpdb writing a null ``paired_t`` only where
``count`` is 1; ``count > 1 AND std = 0``, the condition mmpdb branched on,
gives the zero-spread rows alone and misses the clipped ones. ``avg`` still
carries the size and direction of the change, and
``get_rule_environment_statistics`` -- the query the agreement check reads -- is
left raw, so the check still compares mmpdb's own values against the deltas,
and ``WHERE paired_t = 100000000`` on the mmpdb file counts the suppressions
without reference to the export at all.

What this does **not** fix: ``ORDER BY r.paired_t DESC`` returns NULLs first in
Neo4j, so a ranking query is led by the single-pair rows whatever is done here.
Rankings need ``WHERE r.paired_t IS NOT NULL``; see ``docs/index.rst``.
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
# ``rule_key`` is a deterministic identity for one rule-environment statistic,
# built from the values that define it rather than from a per-build row id.
_RULE_KEY = (
    "rs_from.smiles || '>>' || rs_to.smiles || '|' || ef.smarts"
    " || '|' || CAST(re.radius AS TEXT) || '|' || pn.name AS rule_key"
)

#: mmpdb's placeholder for a ``paired_t`` it cannot compute. Where ``std`` is
#: nought, ``avg / std`` has no value -- an infinite limit where ``avg`` is
#: non-nought, an undefined ``0 / 0`` where it is not -- and
#: ``compute_aggregate_values`` branches before dividing and writes this number,
#: its source comment naming the reason: "MySQL doesn't handle infinity". It is
#: also the ceiling a computed ``paired_t`` is clipped to in the positive tail.
#:
#: Defined here rather than in :mod:`mmp_kg.utils.rule_statistics`, which
#: imports it, because the queries below act on it.
SENTINEL_PAIRED_T = 100_000_000.0

# The environments the graph holds, as ``get_environment_nodes`` defines them,
# with the parent each names. Shared by the two hierarchy queries below.
#
# It is a CTE, and the membership test is applied once inside it, because
# writing the test into a join condition instead is quadratic: SQLite then
# re-checks "is this parent used?" for every candidate parent of every child,
# which EXPLAIN QUERY PLAN shows as a SEARCH on (smarts=? AND rowid=?) with the
# rule_environment subquery inside it. Measured on a tree of 500/1,000/2,000/
# 4,000 used fingerprints that was 20/92/354/1,439 ms against 0.8/1.4/3.1/7.7 ms
# for this form, and on the 15,198-environment database built from CHEMBL3301361
# 7,178 ms against 100 ms, for identical rows.
#
# DISTINCT on the pair, not on the fingerprint row: ``smarts`` carries no UNIQUE
# constraint in mmpdb's schema, and two rows with the same SMARTS are one
# Environment node, so they must not count or export twice.
_USED_ENVIRONMENTS = """
        WITH used AS (
            SELECT DISTINCT ef.smarts        AS smarts,
                            ef.parent_smarts AS parent_smarts
            FROM environment_fingerprint ef
            WHERE ef.id IN (SELECT environment_fingerprint_id
                            FROM rule_environment)
        )
""".strip()

QUERIES: dict[str, str] = {
    # ---------------------------------------------------------------- nodes
    "get_compound_nodes": """
        SELECT c.public_id          AS public_id,
               c.clean_smiles       AS smiles,
               c.input_smiles       AS input_smiles,
               c.clean_num_heavies  AS num_heavies
        FROM compound c
    """,
    "get_fragment_nodes": """
        SELECT rs.smiles      AS smiles,
               rs.num_heavies AS num_heavies
        FROM rule_smiles rs
        WHERE rs.id IN (SELECT from_smiles_id FROM rule
                        UNION
                        SELECT to_smiles_id FROM rule)
    """,
    # Radius belongs to a rule_environment, not to the environment itself, so
    # it is carried on the relationships rather than on the node.
    "get_environment_nodes": """
        SELECT ef.smarts        AS smarts,
               ef.pseudosmiles  AS pseudosmiles,
               ef.parent_smarts AS parent_smarts
        FROM environment_fingerprint ef
        WHERE ef.id IN (SELECT environment_fingerprint_id FROM rule_environment)
    """,
    # The constant part of each matched pair -- the scaffold the two compounds
    # hold in common while the fragment at the attachment point changes.
    #
    # Only the constants some ``pair`` row uses, which in the database built
    # from CHEMBL3301361 is all 7,021 of them. The filter is not thrift: a
    # constant no pair uses would be a node with no compound attached to it,
    # and ``constant_smiles`` can hold such a row -- mmpdb writes it during
    # fragmentation, before indexing decides which fragmentations become pairs.
    #
    # DISTINCT because ``constant_smiles.smiles`` carries no UNIQUE constraint
    # in mmpdb's schema -- "smiles VARCHAR(255)", nullable at that -- and two
    # rows with the same SMILES are one scaffold, so they must not count or
    # export twice. 7,021 rows and 7,021 distinct values in this build.
    # ``get_pairs_with_unresolvable_constants`` refuses the NULL case before any
    # export, because a node keyed on NULL is not a node.
    "get_constant_nodes": """
        SELECT DISTINCT cs.smiles AS smiles
        FROM constant_smiles cs
        WHERE cs.id IN (SELECT constant_id FROM pair)
          AND cs.smiles IS NOT NULL
    """,
    # The properties mmpdb indexed, one node per ``property_name`` row.
    #
    # Every row is exported, not only the ones some compound has a value for.
    # In the database built from CHEMBL3301361 that is 39 names of which 37
    # carry measurements: ``3301374_pKa_B3_none_none`` and its ``__z`` variant
    # have none, because the properties file holds that column for exactly two
    # compounds (``280148`` and ``2144205``) and neither survives into mmpdb's
    # ``compound`` table. Filtering them out would make the graph quietly
    # disagree with the database about how many properties the build defined;
    # they are exported instead and carry no ``HAS_PROPERTY`` relationship,
    # which says the same thing and says it where it can be read.
    #
    # ``base_property`` and ``scale`` are added after the query by
    # ``mmp_kg.utils.property_scaling.annotate_property_scale``, which the
    # export runs over the ``name`` column for this frame; see the
    # ``scale_column`` entry in ``mmp_kg.utils.mmpdb_utils.NODE_EDGE_SPEC``.
    "get_property_nodes": """
        SELECT pn.name AS name
        FROM property_name pn
    """,
    # ---------------------------------------------------------------- edges
    # Environment -> Environment : HAS_PARENT_ENVIRONMENT
    #
    # mmpdb's ``environment_fingerprint.parent_smarts`` names the next
    # environment outwards in the containment hierarchy -- the more general
    # context that this one sits inside. The direction is therefore
    # child (specific) -> parent (general); see README.rst, "The environment
    # hierarchy".
    #
    # Both filters matter, because mmp_kg.utils.neo4j_loader.edge_query()
    # MATCHes each endpoint before the MERGE and a row whose endpoint is
    # missing is dropped without an error:
    #
    #   * ``parent_smarts <> ''`` drops the roots. The column is NOT NULL in
    #     mmpdb's schema and holds the empty string where there is no parent,
    #     so a root would otherwise export a row pointing at an environment
    #     that cannot exist.
    #   * both ends must be in ``_USED_ENVIRONMENTS``, because that is what
    #     ``get_environment_nodes`` filters on. A fingerprint that no rule
    #     environment uses is not a node, so an edge naming it would be
    #     discarded. ``get_environment_parent_gaps`` counts the children lost
    #     that way, so the loss is reported rather than silent.
    #
    # The outer DISTINCT is belt and braces over the CTE's: a SMARTS recorded
    # twice with *different* parents contributes a row per parent, and those
    # are different edges rather than a duplicate.
    "get_environment_parent_edges": f"""
        {_USED_ENVIRONMENTS}
        SELECT DISTINCT child.smarts  AS start_id,
                        parent.smarts AS end_id
        FROM used child
        JOIN used parent ON parent.smarts = child.parent_smarts
        WHERE child.parent_smarts <> ''
    """,
    # Fragment -> Environment : IS_IN_ENVIRONMENT
    "get_fragment_environment_edges": """
        SELECT DISTINCT t.smiles AS start_id,
                        t.smarts AS end_id
        FROM (
            SELECT ef.smarts AS smarts, rs.smiles AS smiles
            FROM rule_environment re
            JOIN rule r ON re.rule_id = r.id
            JOIN rule_smiles rs ON rs.id = r.from_smiles_id
            JOIN environment_fingerprint ef
                 ON ef.id = re.environment_fingerprint_id
            UNION
            SELECT ef.smarts AS smarts, rs.smiles AS smiles
            FROM rule_environment re
            JOIN rule r ON re.rule_id = r.id
            JOIN rule_smiles rs ON rs.id = r.to_smiles_id
            JOIN environment_fingerprint ef
                 ON ef.id = re.environment_fingerprint_id
        ) t
    """,
    # Fragment -> Fragment : MMP_RULE_ENVIRONMENT (the transformation rules)
    "get_fragment_fragment_edges": f"""
        SELECT rs_from.smiles AS start_id,
               rs_to.smiles   AS end_id,
               {_RULE_KEY},
               pn.name        AS property_name,
               ef.smarts      AS environment_smarts,
               ef.pseudosmiles AS environment_pseudosmiles,
               re.radius      AS radius,
               re.num_pairs   AS num_pairs,
               res.count      AS count,
               res.avg        AS avg,
               res.std        AS std,
               res.kurtosis   AS kurtosis,
               res.skewness   AS skewness,
               res.min        AS min,
               res.q1         AS q1,
               res.median     AS median,
               res.q3         AS q3,
               res.max        AS max,
               -- The graph stores nothing where mmpdb stored its placeholder.
               -- See SENTINEL_PAIRED_T above for what the placeholder means and
               -- the module docstring for why it is not carried through. The
               -- set is not lost: ``count > 1 AND paired_t IS NULL`` is exactly
               -- it, mmpdb writing a null paired_t only where count is 1.
               -- ``count > 1 AND std = 0`` gives the zero-spread rows alone.
               --
               -- ``p_value`` goes with it. It is already NULL on every row
               -- whose ``std`` is nought, so this only reaches the clipped
               -- rows, where leaving it would assert a significance with no t
               -- statistic behind it.
               CASE WHEN res.paired_t = {SENTINEL_PAIRED_T}
                    THEN NULL ELSE res.paired_t END AS paired_t,
               CASE WHEN res.paired_t = {SENTINEL_PAIRED_T}
                    THEN NULL ELSE res.p_value END  AS p_value
        FROM rule_environment_statistics res
        JOIN rule_environment re ON re.id = res.rule_environment_id
        JOIN rule r ON re.rule_id = r.id
        JOIN rule_smiles rs_from ON rs_from.id = r.from_smiles_id
        JOIN rule_smiles rs_to ON rs_to.id = r.to_smiles_id
        JOIN environment_fingerprint ef
             ON ef.id = re.environment_fingerprint_id
        JOIN property_name pn ON res.property_name_id = pn.id
        ORDER BY res.count DESC
    """,
    # Compound <-> Compound : IS_MMP_OF
    #
    # "is a matched pair of" is symmetric, so the graph holds exactly one
    # relationship per *unordered* pair of compounds and it is to be read
    # undirected: ``-[:IS_MMP_OF]-``. See README.rst, "Matched pairs".
    #
    # mmpdb's ``pair`` table is one row per (compound pair, rule environment,
    # constant), and which compound is ``compound1_id`` follows from mmpdb's
    # canonicalisation of the *rule* -- from-fragment to to-fragment -- not from
    # any asymmetry between the two compounds. Exporting that order as the
    # relationship's direction made a directed Cypher query return a subset of a
    # compound's pairs, with nothing to say rows were missing.
    #
    # The two public_ids are therefore ordered by the CASE expressions below and
    # grouped, which is what makes the collapse one edge per unordered pair.
    #
    #   * The order is **lexicographic**, SQLite's default BINARY collation on
    #     the column (mmpdb leaves ``$COLLATE$`` empty for SQLite; see
    #     mmpdblib/schema.py). It is not numeric: ``public_id`` is
    #     ``VARCHAR(255)``, and although a ChEMBL-derived build writes a
    #     molregno into it, nothing in mmpdb requires that, so ``CAST(... AS
    #     INTEGER)`` would collapse every non-numeric id to 0 and order them
    #     arbitrarily. Lexicographic order is total over every string mmpdb can
    #     hold, and it is the ordering the loader's MERGE has to reproduce
    #     exactly on every re-run for the load to stay idempotent.
    #   * Which of the two ends up at ``start_id`` carries no chemical meaning.
    #     The direction is an artefact of the sort, which is why the
    #     relationship is documented as undirected rather than given a reading.
    #
    # ``context_count`` is the number of ``pair`` rows the edge stands for, so
    # that the collapse is visible on the edge instead of being hidden by it. It
    # sums over both of the former directions. The per-context detail itself --
    # which transformation, in which environment, against which constant -- is
    # not on this relationship; a separate per-``pair``-row relationship is the
    # place for that.
    "get_compound_compound_edges": """
        SELECT ordered.start_id AS start_id,
               ordered.end_id   AS end_id,
               COUNT(*)         AS context_count
        FROM (
            SELECT CASE WHEN cp1.public_id <= cp2.public_id
                        THEN cp1.public_id ELSE cp2.public_id END AS start_id,
                   CASE WHEN cp1.public_id <= cp2.public_id
                        THEN cp2.public_id ELSE cp1.public_id END AS end_id
            FROM pair p
            JOIN compound cp1 ON cp1.id = p.compound1_id
            JOIN compound cp2 ON cp2.id = p.compound2_id
        ) ordered
        GROUP BY ordered.start_id, ordered.end_id
    """,
    # Compound -> Compound : MEASURED_PAIR
    #
    # One relationship per ``pair`` row, where ``get_compound_compound_edges``
    # above gives one per unordered pair of compounds. The two answer different
    # questions: IS_MMP_OF says "are these two related at all", MEASURED_PAIR
    # says "by which transformation, in which environment, against which
    # constant part".
    #
    # The direction is mmpdb's own and is kept. ``pair.compound1_id`` holds the
    # rule's FROM fragment and ``compound2_id`` its TO fragment, so the arrow is
    # the direction the transformation applies in. Checked on the database built
    # from CHEMBL3301361: of 264,432 rows, 264,426 have
    # ``clean_num_heavies(c1) - num_heavies(from)`` equal to
    # ``clean_num_heavies(c2) - num_heavies(to)`` -- both being the constant's
    # size -- and none is consistent only with the opposite assignment. The 6
    # that balance neither way are one compound pair under a hydrogen
    # substitution (``[*:1][H]``, whose ``num_heavies`` is 0), where the
    # arithmetic cannot settle it either way.
    #
    # "only" is the load-bearing word. Where the from and to fragments have the
    # same heavy-atom count, swapping them leaves the balance unchanged, so the
    # row fits both assignments and discriminates nothing: 66,798 rows here,
    # exactly those with equal from/to counts. The evidence is the other 197,628
    # (74.7%), which fit the from/to assignment and not its reverse, against
    # none the other way about.
    #
    # This is why MEASURED_PAIR is directed where IS_MMP_OF is not. IS_MMP_OF's
    # direction was an artefact *because the rule was discarded*: with nothing
    # on the edge to say what changed, which compound came first carried no
    # meaning. Here the rule is on the edge, so the direction is the rule's.
    #
    # The constant is part of the identity, not decoration. In this build 197
    # (compound pair, rule environment) groups hold more than one constant,
    # across 580 rows; keying on the rule environment alone would merge them
    # down to 197 and lose 383 rows. See ``MERGE_KEY_PROPERTIES`` in
    # ``mmp_kg.utils.neo4j_loader``.
    #
    # No DISTINCT and no GROUP BY: (compound1, compound2, rule_environment,
    # constant) is already unique across the ``pair`` table -- 264,432 rows and
    # 264,432 distinct combinations in this build -- so one row out per row in.
    "get_compound_measured_pair_edges": """
        SELECT cp1.public_id AS start_id,
               cp2.public_id AS end_id,
               rs_from.smiles || '>>' || rs_to.smiles || '|' || ef.smarts
                   || '|' || CAST(re.radius AS TEXT) AS rule_environment_key,
               cs.smiles      AS constant,
               rs_from.smiles || '>>' || rs_to.smiles AS rule_smiles,
               ef.smarts      AS environment_smarts,
               ef.pseudosmiles AS environment_pseudosmiles,
               re.radius      AS radius
        FROM pair p
        JOIN compound cp1 ON cp1.id = p.compound1_id
        JOIN compound cp2 ON cp2.id = p.compound2_id
        JOIN constant_smiles cs ON cs.id = p.constant_id
        JOIN rule_environment re ON re.id = p.rule_environment_id
        JOIN rule r ON r.id = re.rule_id
        JOIN rule_smiles rs_from ON rs_from.id = r.from_smiles_id
        JOIN rule_smiles rs_to ON rs_to.id = r.to_smiles_id
        JOIN environment_fingerprint ef ON ef.id = re.environment_fingerprint_id
    """,
    # Pairs whose constant does not resolve, for validation before export.
    #
    # ``pair.constant_id`` is the one column of the four that mmpdb leaves
    # nullable -- "constant_id INTEGER REFERENCES constant_smiles(id)", against
    # NOT NULL on rule_environment_id, compound1_id and compound2_id -- and a
    # dangling id is possible besides. Either way the inner join above drops the
    # row, so the export would be short with nothing raised, and the loader
    # cannot see it: the row is gone before any batch is sent.
    #
    # The constant is part of MEASURED_PAIR's merge key, so a LEFT JOIN is not
    # the answer either; that would write a null key. There is nothing to do
    # with such a row but refuse it and name it.
    #
    # A third case joins the two now that the constant is a node as well: a
    # ``constant_smiles`` row that resolves but whose ``smiles`` is NULL.
    # mmpdb's schema allows it -- "smiles VARCHAR(255)", with no NOT NULL --
    # and it is no better than the other two. ``MEASURED_PAIR`` would carry a
    # null in its merge key, and ``get_constant_nodes`` would be asked for a
    # node keyed on nothing, which Neo4j's uniqueness constraint does not even
    # constrain. ``resolves`` says which case a row is, so the refusal can name
    # it.
    "get_pairs_with_unresolvable_constants": """
        SELECT p.id          AS pair_id,
               cp1.public_id AS compound1,
               cp2.public_id AS compound2,
               p.constant_id AS constant_id,
               CASE WHEN cs.id IS NULL THEN 0 ELSE 1 END AS resolves
        FROM pair p
        JOIN compound cp1 ON cp1.id = p.compound1_id
        JOIN compound cp2 ON cp2.id = p.compound2_id
        LEFT JOIN constant_smiles cs ON cs.id = p.constant_id
        WHERE cs.id IS NULL OR cs.smiles IS NULL
        ORDER BY p.id
    """,
    # Compound -> Constant : HAS_CONSTANT (the scaffolds compounds share)
    #
    # This is what makes "compounds linked through the scaffolds they share"
    # -- the first claim in README.rst and docs/index.rst -- true of the graph;
    # until now ``constant_smiles`` reached it only as a string property on
    # MEASURED_PAIR, which two compounds cannot be joined on.
    #
    # Both compounds of every ``pair`` row hold that row's constant: that is
    # what a matched pair is. So the row contributes two (compound, constant)
    # links, which is why this is a UNION of the two endpoints rather than a
    # join on one. 264,432 pair rows give 20,547 distinct links over 7,021
    # constants and 4,190 compounds in this build.
    #
    # DISTINCT over the union: a compound holds one constant across however
    # many pairs, rule environments and partners -- the most shared constant
    # here, ``[*:1]c1ccccc1``, is held by 104 compounds and appears in far more
    # rows than that -- and "holds this scaffold" is one fact however many times
    # it is recorded. The per-context detail is MEASURED_PAIR's.
    "get_compound_constant_edges": """
        SELECT DISTINCT t.public_id AS start_id,
                        t.smiles    AS end_id
        FROM (
            SELECT cp.public_id AS public_id, cs.smiles AS smiles
            FROM pair p
            JOIN compound cp ON cp.id = p.compound1_id
            JOIN constant_smiles cs ON cs.id = p.constant_id
            UNION
            SELECT cp.public_id AS public_id, cs.smiles AS smiles
            FROM pair p
            JOIN compound cp ON cp.id = p.compound2_id
            JOIN constant_smiles cs ON cs.id = p.constant_id
        ) t
        WHERE t.smiles IS NOT NULL
    """,
    # Compound -> Property : HAS_PROPERTY (the measurements themselves)
    #
    # mmpdb's ``compound_property`` table is one row per (compound, property)
    # with the value the properties file gave it: 19,284 rows over 4,190
    # compounds in the database built from CHEMBL3301361, every compound
    # carrying at least two. Until now nothing read it, so the graph held the
    # rule statistics computed *from* these values but not the values.
    #
    # One relationship per row, to a ``Property`` node rather than a key on the
    # ``Compound`` node; see README.rst, "Compound property values", for why.
    #
    # ``value`` is the number mmpdb indexed, which for a ``__log`` or ``__z``
    # name is the transformed or standardised value, and for the plain name is
    # the raw ChEMBL measurement. ``property_name`` is carried as well as being
    # the end node's key, so a measurement can be read off the relationship
    # alone; ``base_property`` and ``scale`` are derived from it after the
    # query by ``property_scaling.annotate_property_scale``, so a query can ask
    # for one scale without matching suffixes in Cypher.
    #
    # No DISTINCT: ``compound_property`` is one row per (compound_id,
    # property_name_id) -- 19,284 rows and 19,284 distinct combinations in this
    # build -- so one row out per row in. mmpdb's schema only *indexes* that
    # pair, it does not make it unique, so a database this pipeline did not
    # build could hold two; ``get_duplicate_compound_properties`` below is what
    # refuses one before anything is written.
    "get_compound_property_edges": """
        SELECT c.public_id AS start_id,
               pn.name     AS end_id,
               pn.name     AS property_name,
               cp.value    AS value
        FROM compound_property cp
        JOIN compound c ON c.id = cp.compound_id
        JOIN property_name pn ON pn.id = cp.property_name_id
    """,
    # Compounds measured twice for the same property. HAS_PROPERTY is keyed on
    # (compound, property, document set), so two rows for one key reach the same
    # MERGE and the second SET replaces the first value -- and because the loader
    # counts the input rows whose endpoints matched, both are counted and the
    # load looks complete. The export refuses rather than choose a winner; see
    # Compound -> Compound : PROPERTY_DELTA (how much the property changed)
    #
    # One relationship per (unordered compound pair, property both compounds
    # have a value for): 53,599 in the database built from CHEMBL3301361, over
    # 17,089 of the 21,481 unordered pairs. The remaining 4,392 pairs -- 20% --
    # share no property at all and get none; see README.rst, "Pairs with no
    # delta".
    #
    # **Direction and sign follow the IS_MMP_OF ordering convention.** The two
    # public_ids are ordered lexicographically by the CASE expressions below,
    # exactly as ``get_compound_compound_edges`` orders them, and the delta is
    # then
    #
    #     delta = value(end_id) - value(start_id)
    #
    # i.e. measured *from* the compound at the tail of the arrow *to* the
    # compound at its head. A reader has to know which compound it is measured
    # from, so that is stated in README.rst as well as here.
    #
    # The ordering is on ``compound.public_id``, lexicographic, for the reasons
    # ``get_compound_compound_edges`` gives; the CTE then groups on the
    # ``compound.id`` values it selected, which is equivalent because
    # ``public_id`` is UNIQUE, and keeps the property join on an indexed integer
    # column.
    #
    # Deliberately *not* on MEASURED_PAIR. A delta is a function of (compound
    # pair, property) and has nothing to do with the rule environment or the
    # radius, so putting it there would duplicate each value about twelve times
    # over -- 264,432 MEASURED_PAIR rows against 21,481 unordered pairs -- and
    # invite inconsistency between copies. MEASURED_PAIR carries the context;
    # the delta belongs to the pair.
    #
    # These deltas are not derived from the rule statistics and the statistics
    # are not recomputed from them: both come from the same measurements. That
    # they agree is therefore a check and not a tautology -- see
    # ``mmp_kg.utils.mmpdb_utils.report_statistic_delta_agreement``.
    #
    # ``compound_property.value`` is NOT NULL in mmpdb's schema, so a row
    # exists only where both compounds really have a value; a missing delta is a
    # missing measurement, with the censoring caveat README.rst states.
    "get_compound_property_delta_edges": """
        WITH ordered AS (
            SELECT DISTINCT
                CASE WHEN cp1.public_id <= cp2.public_id THEN p.compound1_id
                     ELSE p.compound2_id END AS first_id,
                CASE WHEN cp1.public_id <= cp2.public_id THEN p.compound2_id
                     ELSE p.compound1_id END AS second_id
            FROM pair p
            JOIN compound cp1 ON cp1.id = p.compound1_id
            JOIN compound cp2 ON cp2.id = p.compound2_id
        )
        SELECT c_first.public_id            AS start_id,
               c_second.public_id           AS end_id,
               pn.name                      AS property_name,
               v_second.value - v_first.value AS delta
        FROM ordered
        JOIN compound c_first ON c_first.id = ordered.first_id
        JOIN compound c_second ON c_second.id = ordered.second_id
        JOIN compound_property v_first ON v_first.compound_id = ordered.first_id
        JOIN compound_property v_second
             ON v_second.compound_id = ordered.second_id
            AND v_second.property_name_id = v_first.property_name_id
        JOIN property_name pn ON pn.id = v_first.property_name_id
    """,
    # Matched pairs that share no property, so no delta can be computed for
    # them. Not a graph element: it exists so that the gap is counted and
    # reported rather than inferred from a count that came up short. See
    # ``mmp_kg.utils.mmpdb_utils.report_pairs_without_deltas``.
    # Compounds measured twice for the same property. Every delta is computed
    # from one value of each compound, so a second row for one key produces a
    # second delta for the same (pair, property, document set) -- the two reach
    # the same MERGE and the second SET replaces the first, while the loader,
    # counting input rows whose endpoints matched, reports both as written. The
    # export refuses rather than choose a winner; see
    # ``require_unique_measurements`` in mmp_kg.utils.mmpdb_utils.
    #
    # ``mmpdb index`` cannot produce such a row from this pipeline's properties
    # file, which is pivoted one value per (compound, property) before it is
    # written, so this guards the schema's allowance and a database loaded by
    # other means.
    "get_duplicate_compound_properties": """
        SELECT c.public_id          AS public_id,
               pn.name              AS property_name,
               cp.compound_id       AS compound_id,
               cp.property_name_id  AS property_name_id,
               count(*)             AS rows_held,
               min(cp.value)        AS lowest_value,
               max(cp.value)        AS highest_value
        FROM compound_property cp
        JOIN compound c ON c.id = cp.compound_id
        JOIN property_name pn ON pn.id = cp.property_name_id
        GROUP BY cp.compound_id, cp.property_name_id
        HAVING count(*) > 1
        ORDER BY count(*) DESC, c.public_id, pn.name
    """,
    "get_pairs_without_shared_properties": """
        WITH ordered AS (
            SELECT DISTINCT
                CASE WHEN cp1.public_id <= cp2.public_id THEN p.compound1_id
                     ELSE p.compound2_id END AS first_id,
                CASE WHEN cp1.public_id <= cp2.public_id THEN p.compound2_id
                     ELSE p.compound1_id END AS second_id
            FROM pair p
            JOIN compound cp1 ON cp1.id = p.compound1_id
            JOIN compound cp2 ON cp2.id = p.compound2_id
        )
        SELECT c_first.public_id  AS start_id,
               c_second.public_id AS end_id
        FROM ordered
        JOIN compound c_first ON c_first.id = ordered.first_id
        JOIN compound c_second ON c_second.id = ordered.second_id
        WHERE NOT EXISTS (
            SELECT 1
            FROM compound_property v_first
            JOIN compound_property v_second
                 ON v_second.compound_id = ordered.second_id
                AND v_second.property_name_id = v_first.property_name_id
            WHERE v_first.compound_id = ordered.first_id
        )
    """,
    # The agreement check between a rule's statistics and the pair deltas those
    # statistics are computed over. One row per rule environment statistic,
    # carrying mmpdb's recorded ``count`` and ``avg`` beside the number and mean
    # of the deltas for the same (rule environment, property).
    #
    # The deltas here are in **mmpdb's own direction** -- compound1 to
    # compound2, which is the rule's from-fragment to its to-fragment -- because
    # that is the direction mmpdb computed its statistics in. The exported
    # relationship is in the lexicographic direction instead, so a check run
    # against the graph has to re-sign each delta to the arrow it is comparing
    # against; README.rst shows that query.
    #
    # Neither side is derived from the other. A disagreement is a finding.
    "get_statistic_delta_agreement": """
        WITH deltas AS (
            SELECT p.rule_environment_id   AS rule_environment_id,
                   v1.property_name_id     AS property_name_id,
                   v2.value - v1.value     AS delta
            FROM pair p
            JOIN compound_property v1 ON v1.compound_id = p.compound1_id
            JOIN compound_property v2
                 ON v2.compound_id = p.compound2_id
                AND v2.property_name_id = v1.property_name_id
        ),
        summed AS (
            SELECT rule_environment_id, property_name_id,
                   COUNT(*) AS delta_count, AVG(delta) AS delta_mean
            FROM deltas
            GROUP BY rule_environment_id, property_name_id
        )
        SELECT res.rule_environment_id AS rule_environment_id,
               pn.name                 AS property_name,
               res.count               AS stat_count,
               res.avg                 AS stat_avg,
               summed.delta_count      AS delta_count,
               summed.delta_mean       AS delta_mean
        FROM rule_environment_statistics res
        JOIN property_name pn ON pn.id = res.property_name_id
        LEFT JOIN summed
               ON summed.rule_environment_id = res.rule_environment_id
              AND summed.property_name_id = res.property_name_id
    """,
    # Every delta behind the rule statistics, keyed as the statistics are.
    #
    # The same differences ``get_compound_property_delta_edges`` exports, but
    # one row per ``pair`` row rather than one per unordered compound pair, and
    # carrying the rule environment. That is the granularity ``mmpdb index``
    # aggregates at: ``RuleEnvironment.append_pair_properties``
    # (mmpdblib/index_algorithm.py:1668) appends ``value2 - value1`` to the
    # rule environment's list once per pair row, skipping the pair where either
    # compound has no value, and ``compute_aggregate_values`` is run over that
    # list. So a compound pair related by two rule environments contributes a
    # delta to each, and one related at six radii contributes six.
    #
    # ``mmp_kg.utils.rule_statistics`` recomputes every statistic from these
    # rows and reports any that disagrees. Not a graph element: the deltas
    # reach the graph as PROPERTY_DELTA, where they belong to the compound pair
    # rather than to the rule environment, for the reason
    # ``get_compound_property_delta_edges`` gives.
    "get_rule_environment_deltas": """
        SELECT p.rule_environment_id   AS rule_environment_id,
               pn.name                 AS property_name,
               v2.value - v1.value     AS delta
        FROM pair p
        JOIN compound_property v1 ON v1.compound_id = p.compound1_id
        JOIN compound_property v2
             ON v2.compound_id = p.compound2_id
            AND v2.property_name_id = v1.property_name_id
        JOIN property_name pn ON pn.id = v1.property_name_id
    """,
    # The stored statistics themselves, keyed the same way, for the comparison
    # against those deltas. ``get_fragment_fragment_edges`` carries the same
    # twelve columns but keyed on ``rule_key``, which is built for the graph and
    # names the fragments and the environment; the check is against the
    # database's own key, so that a disagreement names the row to look at.
    "get_rule_environment_statistics": """
        SELECT res.rule_environment_id AS rule_environment_id,
               pn.name                 AS property_name,
               res.count               AS count,
               res.avg                 AS avg,
               res.std                 AS std,
               res.kurtosis            AS kurtosis,
               res.skewness            AS skewness,
               res.min                 AS min,
               res.q1                  AS q1,
               res.median              AS median,
               res.q3                  AS q3,
               res.max                 AS max,
               res.paired_t            AS paired_t,
               res.p_value             AS p_value
        FROM rule_environment_statistics res
        JOIN property_name pn ON pn.id = res.property_name_id
    """,
    # Compound -> Fragment : IS_FRAGMENT_OF
    # NB: the direction is Compound -> Fragment, as in mmp_kg 0.1, because the
    # NODES 2020 notebook projects IS_FRAGMENT_OF in both orientations.
    "get_compound_fragment_edges": """
        SELECT DISTINCT t.public_id AS start_id,
                        t.smiles    AS end_id
        FROM (
            SELECT cp.public_id AS public_id, rs.smiles AS smiles
            FROM pair p
            JOIN compound cp ON cp.id = p.compound1_id
            JOIN rule_environment re ON p.rule_environment_id = re.id
            JOIN rule r ON re.rule_id = r.id
            JOIN rule_smiles rs ON rs.id = r.from_smiles_id
            UNION
            SELECT cp.public_id AS public_id, rs.smiles AS smiles
            FROM pair p
            JOIN compound cp ON cp.id = p.compound2_id
            JOIN rule_environment re ON p.rule_environment_id = re.id
            JOIN rule r ON re.rule_id = r.id
            JOIN rule_smiles rs ON rs.id = r.to_smiles_id
        ) t
    """,
    # ------------------------------------------------------------- metadata
    # Children of the hierarchy that ``get_environment_parent_edges`` cannot
    # export, because the parent they name is not itself an Environment node.
    #
    # Not a graph element, so it is not in NODE_EDGE_SPEC; it exists so that
    # the gap is counted rather than assumed away.
    # ``get_environment_nodes`` keeps only the fingerprints some
    # ``rule_environment`` uses, and nothing in mmpdb's schema says a parent
    # must be among them. Where every fingerprint is used -- as in a build
    # from a single ChEMBL document -- this returns nothing.
    # One row per missing edge, not per fingerprint row: the CTE is DISTINCT
    # on the pair, so a SMARTS recorded twice with the same missing parent is
    # one gap, as it is one absent edge between two nodes.
    "get_environment_parent_gaps": f"""
        {_USED_ENVIRONMENTS}
        SELECT child.smarts        AS smarts,
               child.parent_smarts AS parent_smarts
        FROM used child
        WHERE child.parent_smarts <> ''
          AND NOT EXISTS (SELECT 1 FROM used parent
                          WHERE parent.smarts = child.parent_smarts)
    """,
    # Every ``pair`` row as the two compounds it relates, for counting what the
    # censored measurements cost. Not a graph element -- ``MEASURED_PAIR``
    # already carries the pair rows with their context -- and deliberately a
    # query of its own rather than a reuse of that export, for two reasons.
    #
    #   * ``get_compound_measured_pair_edges`` inner-joins ``constant_smiles``,
    #     so a row whose constant does not resolve is absent from it. Those rows
    #     are refused before any export, but a count of what censoring cost must
    #     not depend on a check that runs elsewhere.
    #   * It is exported only when the spec names it, and the censoring report
    #     is written whether or not the pair relationship is being loaded.
    #
    # No DISTINCT. One row per ``pair`` row is what the report counts at "pair
    # row granularity"; the distinct unordered pairs are counted from the same
    # rows by ``mmp_kg.utils.censoring.unordered_pair_key``.
    #
    # ``rule_environment_id`` rides along because the censored relationships of
    # ``mmp_kg.utils.censored_edges`` are counted per rule environment and the
    # blocked rows are the same rows. The report ignores the column.
    #
    # ``compound1`` is the transformation's *from* side and ``compound2`` its
    # *to* side, which is the direction ``rule_environment_statistics.avg``
    # is signed in: verified on this dataset, where ``avg`` equals
    # ``mean(value(compound2) - value(compound1))`` exactly for every rule
    # environment statistic. A censored pair's direction depends on that
    # orientation, so it is stated here rather than assumed at the call site.
    "get_pair_compounds": """
        SELECT p.rule_environment_id AS rule_environment_id,
               c1.public_id AS compound1,
               c2.public_id AS compound2
        FROM pair p
        JOIN compound c1 ON c1.id = p.compound1_id
        JOIN compound c2 ON c2.id = p.compound2_id
    """,
    # The context of every rule environment, with no join to the statistics:
    # what a censored relationship needs to name the same transformation, in
    # the same environment, at the same radius, as a measured one.
    #
    # ``num_pairs`` is the rule environment's own column, not a count of the
    # pairs that had values -- the same column ``get_fragment_fragment_edges``
    # carries, so the two agree for a transformation that has both kinds of
    # relationship.
    "get_rule_environment_contexts": """
        SELECT re.id              AS rule_environment_id,
               rs_from.smiles     AS start_id,
               rs_to.smiles       AS end_id,
               ef.smarts          AS environment_smarts,
               ef.pseudosmiles    AS environment_pseudosmiles,
               re.radius          AS radius,
               re.num_pairs       AS num_pairs
        FROM rule_environment re
        JOIN rule r ON r.id = re.rule_id
        JOIN rule_smiles rs_from ON rs_from.id = r.from_smiles_id
        JOIN rule_smiles rs_to ON rs_to.id = r.to_smiles_id
        JOIN environment_fingerprint ef ON ef.id = re.environment_fingerprint_id
    """,
    # Which (rule environment, property) pairs mmpdb computed a statistic for,
    # read from the database rather than inferred from whichever export frames
    # a run selected: a caller may export a spec without the statistics frame,
    # and a censored relationship must never be written for a transformation
    # that has a statistic, whose ``count`` it would overwrite with nought.
    # See :mod:`mmp_kg.utils.censored_edges`.
    "get_rule_environment_statistic_keys": """
        SELECT res.rule_environment_id AS rule_environment_id,
               pn.name                 AS property_name
        FROM rule_environment_statistics res
        JOIN property_name pn ON pn.id = res.property_name_id
    """,
    "get_dataset": """
        SELECT d.id, d.mmpdb_version, d.title, d.num_compounds, d.num_rules,
               d.num_pairs, d.num_rule_environments, d.num_rule_environment_stats
        FROM dataset d
    """,
}


#: Rows per chunk when reading a query. Large enough that the per-chunk
#: overhead is negligible, small enough that one chunk's duplicated strings are
#: a small fraction of memory.
_READ_CHUNK_ROWS = 500_000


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
            # Read in chunks and share each chunk's repeated strings before the
            # next is read. Read whole, a rule-statistics export holds a
            # separate copy of the same few thousand environment SMARTS for
            # every one of millions of rows, which on a large build exhausts
            # memory inside this call -- before anything downstream gets the
            # chance to deduplicate them. Interning per chunk keeps the peak to
            # one chunk's worth of copies, and concatenating interned chunks
            # keeps the sharing. The frame returned is identical in values,
            # dtypes and order to the unchunked read.
            from mmp_kg.utils.mmpdb_utils import share_repeated_strings

            chunks = [
                share_repeated_strings(chunk)
                for chunk in pd.read_sql_query(
                    sa.text(sql), conn, params=kwargs or None,
                    chunksize=_READ_CHUNK_ROWS,
                )
            ]
        if len(chunks) == 1:
            df = chunks[0]
        elif chunks:
            df = pd.concat(chunks, ignore_index=True, copy=False)
        else:
            # chunksize yields nothing for an empty result, where an unchunked
            # read still gives an empty frame with the right columns. Fall back
            # rather than return something with no columns, which a caller that
            # selects columns would fail on.
            with self.get_connection(db_path).connect() as conn:
                df = pd.read_sql_query(sa.text(sql), conn, params=kwargs or None)
        del chunks

        df.attrs["query"] = {"template": template, **kwargs}
        df.attrs["source"] = self.name
        _logger.info("mmpdb.%s returned %d rows", template, len(df))
        return df

    @staticmethod
    def get_available_query_templates() -> list[str]:
        return sorted(QUERIES)
