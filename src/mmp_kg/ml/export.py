"""Read the graph out of Neo4j as frames a model can be built from.

Every count and every row here is read **from Neo4j by Cypher**, never from a
loader report or a build log, for the reason
``tools/measure_build_scale.py`` gives: the rows a loader wrote and the
relationships standing in the graph are different quantities, and several
input rows can merge into one relationship.

What is exported, and what is pointedly not
===========================================

:func:`export_graph` returns a :class:`GraphExport` of six frames and a count
dictionary. Five of the frames are the graph as it stands. The sixth,
``rule_statistics``, is the one that needs care, and by default it carries
**no statistics**: ``rule_key``, ``property_name``, ``radius``, ``count`` and
``censored_pairs`` and nothing else.

That is trap 3 in this package's docstring, and it is the one that would
invalidate the whole experiment unaided. ``MMP_RULE_ENVIRONMENT.avg`` is the
mean of the deltas of that rule environment's pairs for that property,
computed over *every* pair including the ones held out for evaluation, so
using it as an input feature while predicting a held-out pair's delta hands
the model a fraction of its own label -- at ``count = 3``, a third of it.
``median``, ``std``, ``paired_t`` and ``p_value`` carry the same label.
:func:`mmp_kg.ml.leakage.training_rule_statistics` recomputes the ones a model
may see from the training pairs alone.

``count`` and ``censored_pairs`` are kept because neither is a function of the
held-out deltas: ``count`` is how many pairs mmpdb had, and ``censored_pairs``
is how many it lost to detection limits before any value was computed. Passing
``include_stored_statistics=True`` adds the statistics back, for the tests and
the audit that compare recomputed figures with stored ones; nothing in the
modelling path asks for it.

Determinism
===========

Every query carries an ``ORDER BY`` over columns that identify a row, so two
exports of one graph produce byte-identical frames whatever order the server
returns rows in. :func:`export_graph` records the seed it was given and the
scale it filtered on in :attr:`GraphExport.provenance`, so a result can be tied
to the export it came from. No sampling happens here -- the seed is recorded
for the splitters and models downstream, which do sample.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from mmp_kg.settings import Settings, get_settings
from mmp_kg.utils import neo4j_loader

_logger = logging.getLogger(__name__)

#: The scale the labels are read on, and it is not one of the three the graph
#: stores. ``log`` is the scale a quantity belongs on, so an error in it reads
#: as a fold change rather than as a mixture of units -- but the ``log`` column
#: is only written where it would differ from ``raw``. A property already on a
#: log scale, ``LogD7.4`` above all, gets no ``log`` column at all, because one
#: would only duplicate ``raw`` (``scaling_report``,
#: :mod:`mmp_kg.utils.property_scaling`). Asking for ``log`` alone therefore
#: silently drops the largest endpoint on this build -- 15,174 of the 57,316
#: raw-scale deltas. ``log_or_raw`` takes the ``log`` column where it exists and
#: the ``raw`` column where it does not, which is one row per (pair, assay) on
#: the scale the quantity belongs on.
#:
#: The stored ``z`` scale is never a label: its centre and spread are fitted
#: over the whole build, evaluation rows included. See :mod:`mmp_kg.ml.scaling`.
MODELLING_SCALE = "log_or_raw"
DEFAULT_SCALE = MODELLING_SCALE

#: The scales a model may be trained and scored on here.
#:
#: ``z`` is absent on purpose, and the absence is trap 2 itself. The stored
#: ``__z`` columns were standardised over the whole build, held-out rows
#: included, so a delta on that scale is a function of values the model is not
#: allowed to have seen -- changing one held-out value changes a training
#: label. A fold-local refit (:func:`mmp_kg.ml.scaling.fit_train_only`) is the
#: honest way to a standardised figure; reading the stored column is not, and a
#: command-line option is no safer than an import.
MODELLING_SCALES: tuple[str, ...] = (MODELLING_SCALE, "raw", "log")

#: Scales whose stored values were fitted over the whole build.
STORED_STANDARDISED_SCALES: tuple[str, ...] = ("z",)

#: The statistics a rule environment carries that are computed *from the
#: deltas*, and so are a leak when used as an input feature for a held-out
#: pair. ``count`` and ``censored_pairs`` are not among them, being counts of
#: pairs rather than functions of their values.
LABEL_DERIVED_STATISTICS = (
    "avg",
    "median",
    "std",
    "min",
    "q1",
    "q3",
    "max",
    "paired_t",
    "p_value",
    "kurtosis",
    "skewness",
)

#: One Cypher query per label and relationship type whose size a report
#: quotes. Read separately from the rows, so that a short export shows up as a
#: disagreement between the two rather than passing as the whole graph.
COUNT_QUERIES = {
    "Compound": "MATCH (n:Compound) RETURN count(n) AS n",
    "Fragment": "MATCH (n:Fragment) RETURN count(n) AS n",
    "Constant": "MATCH (n:Constant) RETURN count(n) AS n",
    "Property": "MATCH (n:Property) RETURN count(n) AS n",
    "Endpoint": "MATCH (n:Endpoint) RETURN count(n) AS n",
    "Document": "MATCH (n:Document) RETURN count(n) AS n",
    "PROPERTY_DELTA": "MATCH ()-[r:PROPERTY_DELTA]->() RETURN count(r) AS n",
    "MEASURED_PAIR": "MATCH ()-[r:MEASURED_PAIR]->() RETURN count(r) AS n",
    "MMP_RULE_ENVIRONMENT": "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() RETURN count(r) AS n",
    "IS_MMP_OF": "MATCH ()-[r:IS_MMP_OF]-() RETURN count(r) / 2 AS n",
    "HAS_CONSTANT": "MATCH ()-[r:HAS_CONSTANT]->() RETURN count(r) AS n",
    "HAS_PROPERTY": "MATCH ()-[r:HAS_PROPERTY]->() RETURN count(r) AS n",
}

_COMPOUNDS = """
    MATCH (c:Compound)
    RETURN c.public_id AS public_id, c.smiles AS smiles
    ORDER BY public_id
"""

# The labels. ``PROPERTY_DELTA`` is directed in IS_MMP_OF's canonical order --
# the two public_id values compared as strings, lower first -- and ``delta`` is
# the head's value minus the tail's, so the sign is read off the arrow and no
# re-orientation is needed here.
_DELTAS = """
    MATCH (a:Compound)-[r:PROPERTY_DELTA]->(b:Compound)
    WHERE r.scale IN $scales
      AND ($document_keys IS NULL OR r.document_key IN $document_keys)
    RETURN a.public_id      AS from_id,
           b.public_id      AS to_id,
           r.property_name  AS property_name,
           r.base_property  AS base_property,
           r.scale          AS scale,
           r.document_key   AS document_key,
           r.delta          AS delta
    ORDER BY property_name, from_id, to_id, document_key
"""

# Which transformation, in which environment, at which radius, turns one
# compound of a pair into the other. ``MEASURED_PAIR`` is one row per mmpdb
# ``pair`` row, so a (pair, rule environment) can appear more than once --
# once per constant -- and the constant is not needed to identify the rule, so
# the rows are collapsed here with DISTINCT.
_PAIR_RULES = """
    MATCH (a:Compound)-[r:MEASURED_PAIR]->(b:Compound)
    RETURN DISTINCT
           a.public_id            AS from_id,
           b.public_id            AS to_id,
           r.rule_environment_key AS rule_environment_key,
           r.radius               AS radius
    ORDER BY from_id, to_id, radius, rule_environment_key
"""

# Rule statistics without the statistics. ``rule_key`` is
# ``from>>to|smarts|radius|property_name``, so dropping its last field gives
# the ``rule_environment_key`` MEASURED_PAIR carries; that is done in pandas by
# :func:`_add_rule_environment_key` rather than in Cypher, where a split would
# have to be written as nested substring arithmetic.
_RULE_STATISTICS = """
    MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
    WHERE r.scale IN $scales
      AND ($properties IS NULL OR r.property_name IN $properties)
      AND ($document_keys IS NULL OR r.document_key IN $document_keys)
    RETURN r.rule_key       AS rule_key,
           r.property_name  AS property_name,
           r.scale          AS scale,
           r.radius         AS radius,
           r.document_key   AS document_key,
           r.count          AS count,
           r.censored_pairs AS censored_pairs
    ORDER BY rule_key
"""

_RULE_STATISTICS_WITH_STORED = """
    MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
    WHERE r.scale IN $scales
      AND ($properties IS NULL OR r.property_name IN $properties)
      AND ($document_keys IS NULL OR r.document_key IN $document_keys)
    RETURN r.rule_key       AS rule_key,
           r.property_name  AS property_name,
           r.scale          AS scale,
           r.radius         AS radius,
           r.document_key   AS document_key,
           r.count          AS count,
           r.censored_pairs AS censored_pairs,
           r.avg            AS avg,
           r.median         AS median,
           r.std            AS std,
           r.paired_t       AS paired_t,
           r.p_value        AS p_value
    ORDER BY rule_key
"""

_SCAFFOLDS = """
    MATCH (c:Compound)-[:HAS_CONSTANT]->(k:Constant)
    RETURN c.public_id AS public_id, k.smiles AS constant
    ORDER BY public_id, constant
"""

# Restricted to the selected build's documents, because the document split is
# defined by which campaign a compound was measured in *within the data being
# modelled*. A compound measured in the selected build and also in another one
# would otherwise take the other build's document as its primary -- it sorts
# first by ChEMBL id about half the time -- which moves it into a fold of its
# own and makes every pair it belongs to cross the boundary, so those pairs are
# dropped from the evaluation without appearing anywhere as a loss.
_DOCUMENTS = """
    MATCH (c:Compound)-[:MEASURED_IN]->(d:Document)
    WHERE $documents IS NULL OR d.chembl_id IN $documents
    RETURN c.public_id AS public_id, d.chembl_id AS document
    ORDER BY public_id, document
"""

# ``endpoint_key`` is read from the Property node and from the Endpoint the
# node MEASURES, and the two are coalesced: a graph loaded before the endpoint
# decomposition existed carries neither, and one loaded since carries both.
_PROPERTIES = """
    MATCH (p:Property)
    OPTIONAL MATCH (p)-[:MEASURES]->(e:Endpoint)
    RETURN p.name            AS name,
           p.base_property   AS base_property,
           p.scale           AS scale,
           p.assay_id        AS assay_id,
           p.assay_type      AS assay_type,
           p.standard_type   AS standard_type,
           p.standard_units  AS standard_units,
           p.assay_organism  AS assay_organism,
           coalesce(p.endpoint_key, e.endpoint_key) AS endpoint_key
    ORDER BY name
"""

# The measured values themselves, which is what a train-only refit of the z
# scale needs: ``centre`` and ``spread`` are statistics of the compound values,
# not of the deltas.
_VALUES = """
    MATCH (c:Compound)-[r:HAS_PROPERTY]->(p:Property)
    WHERE r.scale IN $scales
      AND ($document_keys IS NULL OR r.document_key IN $document_keys)
    RETURN c.public_id     AS public_id,
           p.name          AS property_name,
           r.base_property AS base_property,
           r.scale         AS scale,
           r.document_key  AS document_key,
           r.value         AS value
    ORDER BY property_name, public_id, document_key
"""


@dataclass(frozen=True)
class GraphExport:
    """The graph as frames, with the counts it was read against.

    ``counts`` holds one entry per label and relationship type in
    :data:`~mmp_kg.ml.export.COUNT_QUERIES`, each read by its own Cypher query. They are the
    figures a report quotes, and they are read separately from the rows so
    that a short export shows up as a disagreement rather than passing as the
    whole graph.
    """

    compounds: pd.DataFrame
    deltas: pd.DataFrame
    pair_rules: pd.DataFrame
    rule_statistics: pd.DataFrame
    scaffolds: pd.DataFrame
    documents: pd.DataFrame
    properties: pd.DataFrame
    values: pd.DataFrame
    counts: dict[str, int]
    provenance: dict[str, Any] = field(default_factory=dict)

    def endpoint_of(self) -> pd.Series:
        """Map each property column name to its endpoint key.

        A property whose endpoint is unknown -- a graph loaded before the
        endpoint decomposition existed -- maps to its own ``base_property``,
        so grouping by endpoint degrades to grouping by assay rather than
        collapsing every such column into one group.
        """
        properties = self.properties
        keys = properties["endpoint_key"].where(
            properties["endpoint_key"].notna(), properties["base_property"]
        )
        return pd.Series(keys.to_numpy(), index=properties["name"].to_numpy())

    def with_endpoints(self) -> pd.DataFrame:
        """``deltas`` with an ``endpoint_key`` column joined on from the graph.

        The join is on ``property_name``, which is the Property node's ``name``
        -- the assay label with the scale suffix -- so a delta on the ``log``
        scale and the same delta on ``raw`` resolve to the one endpoint.
        """
        mapping = self.endpoint_of()
        frame = self.deltas.copy()
        frame["endpoint_key"] = frame["property_name"].map(mapping)
        unresolved = int(frame["endpoint_key"].isna().sum())
        if unresolved:
            _logger.warning(
                "%d delta(s) name a property column with no Property node; "
                "grouping those by base_property instead.", unresolved
            )
            frame["endpoint_key"] = frame["endpoint_key"].where(
                frame["endpoint_key"].notna(), frame["base_property"]
            )
        return frame


def _add_rule_environment_key(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive ``rule_environment_key`` from ``rule_key``.

    ``rule_key`` is ``from_smiles>>to_smiles|smarts|radius|property_name``
    (``_RULE_KEY``, :mod:`mmp_kg.connectors.mmpdb_sql`) and
    ``MEASURED_PAIR.rule_environment_key`` is the same string without the
    property, so the two join once the last field is removed. Splitting from
    the right is safe because a property column name is sanitised to
    ``[A-Za-z0-9_.+-]`` (``sanitise_property_name``,
    :mod:`mmp_kg.utils.property_scaling`) and so cannot contain the separator.
    """
    if frame.empty:
        return frame.assign(rule_environment_key=pd.Series(dtype="object"))
    return frame.assign(
        rule_environment_key=frame["rule_key"].str.rsplit("|", n=1).str[0]
    )


def _run(session, query: str, **parameters) -> pd.DataFrame:
    result = session.run(query, **parameters)
    return pd.DataFrame([record.data() for record in result], columns=result.keys())


def session_on(driver, settings: Settings):
    """A session that does not warn about labels this graph may lack.

    Public because a caller that wants one frame rather than a whole export --
    the rule-statistic audit, which reads the statistics this package otherwise
    refuses to read -- needs the same session settings this module uses.
    """
    try:
        return driver.session(
            database=settings.neo4j_database,
            notifications_disabled_classifications=["UNRECOGNIZED"],
        )
    except TypeError:  # pragma: no cover - driver older than 5.21
        return driver.session(database=settings.neo4j_database)


def _base_property_of(properties: pd.DataFrame) -> pd.Series:
    """Map a property column name to its assay label, from the Property nodes."""
    if properties.empty:
        return pd.Series(dtype="object")
    return pd.Series(
        properties["base_property"].to_numpy(), index=properties["name"].to_numpy()
    )


def assert_scale_is_safe_for_modelling(scale: str) -> None:
    """Raise unless ``scale`` can carry a label a model may be trained on.

    Trap 2 in one line: the stored ``z`` deltas were standardised using the
    mean and spread of every value in the build, so each one is a function of
    the held-out values too. In a four-value example, changing only a held-out
    value from 3 to 300 moves a *training* delta from 0.775 to 0.00669. The
    refit in :func:`mmp_kg.ml.scaling.fit_train_only` is the fold-local answer;
    this function is what stops the stored column reaching a model in the
    meantime, whichever entry point asked for it.
    """
    if scale not in MODELLING_SCALES:
        raise ValueError(
            f"{scale!r} is not a scale a model may be trained on here; "
            f"choose one of {', '.join(MODELLING_SCALES)}. The stored "
            f"{', '.join(STORED_STANDARDISED_SCALES)} column(s) were "
            "standardised over the whole build, held-out rows included, so a "
            "delta on that scale is a function of values the model must not "
            "have seen. Refit per fold with ml.scaling.fit_train_only instead."
        )


def scales_for(scale: str) -> list[str]:
    """The stored scales a requested scale has to read.

    :data:`MODELLING_SCALE` reads ``log`` and ``raw`` together, because which
    of the two a property belongs on is a property of the property.
    """
    return ["log", "raw"] if scale == MODELLING_SCALE else [scale]


def base_properties_with_a_log_column(properties: pd.DataFrame) -> set[str]:
    """Which assays had a ``log`` column written for them.

    Read from the ``Property`` nodes rather than inferred from the transform,
    so that it is a fact about this graph rather than a re-derivation of the
    decision that produced it.
    """
    if properties.empty or "scale" not in properties.columns:
        return set()
    with_log = properties[properties["scale"] == "log"]
    return set(with_log["base_property"].dropna().astype(str))


def _base_properties_with_a_log_value(values: pd.DataFrame) -> set[str]:
    """Which assays this build actually measured on a ``log`` column.

    Read from ``HAS_PROPERTY`` rather than from the ``Property`` nodes, so that
    it is a fact about the rows being modelled. The two differ exactly when one
    database holds several builds and they were written with different property
    scales.
    """
    if values.empty or "scale" not in values.columns:
        return set()
    with_log = values[values["scale"] == "log"]
    return set(with_log["base_property"].dropna().astype(str))


def select_modelling_scale(
    frame: pd.DataFrame, with_log: set[str], *, scale: str = MODELLING_SCALE
) -> pd.DataFrame:
    """Keep one row per (pair, assay): the ``log`` column where there is one.

    A property with a ``log`` column keeps its ``log`` rows and drops its
    ``raw`` ones; a property without keeps its ``raw`` rows. The ``scale``
    column is left on the frame, because a mean absolute error in log10 units
    and one in the property's own units are not the same quantity and a report
    has to be able to say which it is quoting.
    """
    if scale != MODELLING_SCALE or frame.empty or "scale" not in frame.columns:
        return frame
    has_log = frame["base_property"].astype(str).isin(with_log)
    keep = (has_log & (frame["scale"] == "log")) | (~has_log & (frame["scale"] == "raw"))
    return frame[keep].reset_index(drop=True)


def read_rule_statistics(
    session,
    *,
    scale: str = DEFAULT_SCALE,
    include_stored_statistics: bool = False,
    properties: Sequence[str] | None = None,
    document_keys: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read ``MMP_RULE_ENVIRONMENT`` as a frame, statistics excluded by default.

    Separate from :func:`export_graph` so that the one query trap 3 turns on
    can be run on its own, against one property column, by a test on a
    populated graph -- an export of the whole graph would be both slow and
    unable to assert anything, since it would pick up every other build's rows.

    ``properties`` restricts the rows to the named property columns and
    ``document_keys`` to the named builds; ``None`` reads them all.
    """
    query = (
        _RULE_STATISTICS_WITH_STORED if include_stored_statistics else _RULE_STATISTICS
    )
    frame = _run(
        session,
        query,
        scales=scales_for(scale),
        properties=list(properties) if properties is not None else None,
        document_keys=list(document_keys) if document_keys is not None else None,
    )
    return _add_rule_environment_key(frame)


def export_graph(
    settings: Settings | None = None,
    *,
    scale: str = DEFAULT_SCALE,
    seed: int = 0,
    include_stored_statistics: bool = False,
    document_key: str | Sequence[str] | None = None,
    allow_stored_standardised_scale: bool = False,
    driver=None,
) -> GraphExport:
    """Read the graph out of Neo4j into frames.

    ``scale`` filters the deltas, the rule statistics and the measured values;
    it does not filter the Property nodes, which carry one row per written
    column and are what the endpoint join needs.

    ``include_stored_statistics`` adds ``avg``, ``median``, ``std``,
    ``paired_t`` and ``p_value`` to ``rule_statistics``. Leave it false for
    anything that feeds a model: those five are computed from the deltas, the
    held-out ones included. ``p_value`` and ``paired_t`` are additionally NULL
    on purpose in two cases -- a spread of nought and mmpdb's unsigned
    placeholder -- and are missing, not nought, where they are.

    ``document_key`` selects which build's rows to read. One database can hold
    several: ``PROPERTY_DELTA``, ``HAS_PROPERTY`` and ``MMP_RULE_ENVIRONMENT``
    are merged on ``document_key`` as well as their own identity, so a document
    indexed on its own and again inside a larger set is stored as two
    relationships, and reading both would count the same measurement twice --
    inflating a rule's training count, satisfying a back-off cutoff it has not
    earned, and averaging two copies of a compound's value into the properties
    file. Left as ``None`` and the export **refuses** a graph that holds more
    than one build rather than quietly adding them together; pass the key to
    choose one, or a sequence of keys to say that adding them is meant.

    ``scale`` must be one of :data:`MODELLING_SCALES`. ``z`` is refused, since
    the stored ``__z`` columns were standardised over the whole build and a
    delta on that scale is a function of the held-out values --
    :func:`assert_scale_is_safe_for_modelling` says it at more length.
    ``allow_stored_standardised_scale`` lifts the refusal for a caller that is
    *measuring* the stored scale rather than modelling on it, such as the
    diagnostic behind :func:`mmp_kg.ml.scaling.stored_scale_is_a_leak`; nothing
    that trains a model passes it.

    ``MEASURED_PAIR`` carries no ``document_key`` -- the loader does not key it
    on one -- so ``pair_rules`` is the whole database's, whatever is selected
    here. That is sound as it stands, because it is a structural statement
    about which transformation relates two compounds and is read with DISTINCT,
    but it does mean a selection narrows the labels and not the topology.
    """
    if not allow_stored_standardised_scale:
        assert_scale_is_safe_for_modelling(scale)
    settings = settings or get_settings()
    selected_keys = (
        None if document_key is None
        else [document_key] if isinstance(document_key, str)
        else list(document_key)
    )
    # A build's document_key is its documents' ChEMBL ids joined with "+",
    # which is how the loader writes it, so the selection names the documents
    # as well as the build.
    selected_documents = (
        None if selected_keys is None
        else sorted({
            part for key in selected_keys for part in str(key).split("+") if part
        })
    )
    own_driver = driver is None
    driver = driver or neo4j_loader.connect(settings)
    try:
        with session_on(driver, settings) as session:
            counts = {
                name: int(_run(session, query).iloc[0, 0])
                for name, query in COUNT_QUERIES.items()
            }
            compounds = _run(session, _COMPOUNDS)
            deltas = _run(
                session, _DELTAS, scales=scales_for(scale),
                document_keys=selected_keys,
            )
            pair_rules = _run(session, _PAIR_RULES)
            rule_statistics = read_rule_statistics(
                session,
                scale=scale,
                include_stored_statistics=include_stored_statistics,
                document_keys=selected_keys,
            )
            scaffolds = _run(session, _SCAFFOLDS)
            documents = _run(session, _DOCUMENTS, documents=selected_documents)
            properties = _run(session, _PROPERTIES)
            values = _run(
                session, _VALUES, scales=scales_for(scale),
                document_keys=selected_keys,
            )
    finally:
        if own_driver:
            driver.close()

    builds = sorted({str(key) for key in deltas["document_key"].dropna().unique()})
    if document_key is None and len(builds) > 1:
        raise ValueError(
            "This database holds more than one build and the export would add "
            f"them together: {builds}. The same pair and property is stored "
            "once per build, so reading them all counts a measurement twice. "
            "Pass document_key= to choose one, or a sequence of them if adding "
            "them is what you mean."
        )

    # Which assays have a log column is read from the selected build's own
    # measured values when a build was selected, and from the Property nodes
    # otherwise. A Property node is not keyed by a document, so another build's
    # log column for the same base property would otherwise decide the scale
    # for this one: a build written with --property-scale raw would have its
    # raw rows dropped in favour of log rows it does not have, leaving the
    # assay with no labels at all.
    with_log = (
        base_properties_with_a_log_column(properties)
        if selected_keys is None
        else _base_properties_with_a_log_value(values)
    )
    deltas = select_modelling_scale(deltas, with_log, scale=scale)
    values = select_modelling_scale(values, with_log, scale=scale)
    rule_statistics = select_modelling_scale(
        rule_statistics.assign(
            base_property=rule_statistics["property_name"].map(
                _base_property_of(properties)
            )
        )
        if len(rule_statistics)
        else rule_statistics,
        with_log,
        scale=scale,
    )

    _logger.info(
        "Exported %d compounds, %d deltas on the %s scale over %d assay(s) with a "
        "log column, %d pair-rule rows, %d rule environments",
        len(compounds), len(deltas), scale, len(with_log), len(pair_rules),
        len(rule_statistics),
    )

    return GraphExport(
        compounds=compounds,
        deltas=deltas,
        pair_rules=pair_rules,
        rule_statistics=rule_statistics,
        scaffolds=scaffolds,
        documents=documents,
        properties=properties,
        values=values,
        counts=counts,
        provenance={
            "scale": scale,
            "seed": seed,
            "neo4j_uri": settings.neo4j_uri,
            "neo4j_database": settings.neo4j_database,
            "include_stored_statistics": include_stored_statistics,
            "document_key": document_key,
            "builds_read": builds,
        },
    )
