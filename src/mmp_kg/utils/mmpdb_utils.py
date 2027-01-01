"""Drive the mmpdb command line tools and export graph elements.

mmpdb 3.0 replaced the old whitespace-delimited ``.fragment`` file with a
SQLite-backed ``.fragdb``; this module targets the 3.x pipeline:

    mmpdb fragment smiles.smi -o fragments.fragdb --delimiter comma
    mmpdb index fragments.fragdb --properties properties.tsv -o mmp.mmpdb
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from mmp_kg.connectors import get_dbase
from mmp_kg.settings import Settings, get_settings
from mmp_kg.utils import (
    censored_edges,
    censoring,
    endpoints,
    property_scaling,
    provenance,
    rule_statistics,
)
from mmp_kg.utils.other_utils import run_and_log_process

_logger = logging.getLogger(__name__)

SMILES_FILENAME = "smiles.smi"
PROPERTIES_FILENAME = "properties.tsv"
#: Where :func:`write_scaling_report` records the transform and the centre and
#: spread used for each property column, beside the properties file.
SCALING_FILENAME = "property_scaling.json"
#: Where :func:`write_censoring_report` records, per property, the measurements
#: the exact-value policy excluded and the matched pairs they cost. Written
#: beside the scaling report, which is the established place for a report about
#: the properties this build indexed. See :mod:`mmp_kg.utils.censoring`.
CENSORING_FILENAME = "property_censoring.json"
#: Where :func:`write_endpoint_report` records what each property column
#: measures and what evidence there is for pooling any two of them.
ENDPOINT_FILENAME = "endpoint_pooling.json"
FRAGDB_FILENAME = "fragments.fragdb"
MMPDB_FILENAME = "mmp.mmpdb"

#: The one export whose rows the Neo4j loader can discard without saying so,
#: and the query that counts what it would discard. See
#: :func:`report_environment_parent_gaps`.
PARENT_EDGE_QUERY = "get_environment_parent_edges"
PARENT_GAP_QUERY = "get_environment_parent_gaps"
#: Pairs whose ``constant_id`` resolves to no ``constant_smiles`` row.
CONSTANT_GAP_QUERY = "get_pairs_with_unresolvable_constants"
#: The per-``pair``-row export, which the constant check guards.
MEASURED_PAIR_QUERY = "get_compound_measured_pair_edges"
#: The compound-to-scaffold export, which the constant check guards too --
#: its end node is keyed on the constant's SMILES. Kept free of colons,
#: because Sphinx reads the text before a colon in one of these comments
#: as the value's type, and nitpick mode then fails the build on the
#: class it cannot find.
CONSTANT_EDGE_QUERY = "get_compound_constant_edges"
#: The scaffold nodes. Guarded by the same check, because the node query filters
#: a NULL ``smiles`` out before it can be seen -- an export of the scaffold list
#: alone would otherwise be short by exactly the unkeyable rows, with nothing
#: said about them.
CONSTANT_NODE_QUERY = "get_constant_nodes"
#: The measured values, and the query that finds a compound measured twice for
#: one property. Such a row is refused before the export, because HAS_PROPERTY
#: is keyed on the compound, the property and the document set, so the second
#: row would replace the first value in place.
PROPERTY_EDGE_QUERY = "get_compound_property_edges"
#: The per-(pair, property) deltas, and the two checks reported beside them:
#: the pairs that share no property and so can have none, and the agreement
#: between mmpdb's rule statistics and the deltas they were computed over.
PAIR_DELTA_QUERY = "get_compound_property_delta_edges"
DELTA_GAP_QUERY = "get_pairs_without_shared_properties"
STATISTIC_AGREEMENT_QUERY = "get_statistic_delta_agreement"
#: Compounds measured twice for one property. Refused before either export,
#: because HAS_PROPERTY is keyed on the compound, the property and the document
#: set, and a delta from such a row carries the same (pair, property, document
#: set) as its twin -- so in both cases the second row replaces the first in
#: place.
DUPLICATE_PROPERTY_QUERY = "get_duplicate_compound_properties"

# Graph elements exported from the mmpdb database, in load order.
# ``query`` names a template in mmp_kg.connectors.mmpdb_sql.QUERIES.
# ``key`` is the globally stable identity for the element; see
# mmp_kg.connectors.mmpdb_sql for why mmpdb's integer row ids are not used.
NODE_EDGE_SPEC: tuple[dict, ...] = (
    {"kind": "nodes", "label": "Compound", "query": "get_compound_nodes", "key": "public_id"},
    {"kind": "nodes", "label": "Fragment", "query": "get_fragment_nodes", "key": "smiles"},
    {"kind": "nodes", "label": "Environment", "query": "get_environment_nodes", "key": "smarts"},
    # The scaffold each matched pair holds constant. One node per
    # ``constant_smiles`` row some ``pair`` row uses.
    {"kind": "nodes", "label": "Constant", "query": CONSTANT_NODE_QUERY, "key": "smiles"},
    # One node per ``property_name`` row. ``scale_column`` names the column
    # ``property_scaling.annotate_property_scale`` splits into
    # ``base_property`` and ``scale``; this frame's property name is its key,
    # where every other frame carries it as ``property_name``.
    {"kind": "nodes", "label": "Property", "query": "get_property_nodes",
     "key": "name", "scale_column": "name"},
    {"kind": "edges", "type": "IS_MMP_OF", "query": "get_compound_compound_edges",
     "start": "Compound", "end": "Compound"},
    # One per ``pair`` row, against IS_MMP_OF's one per unordered pair. Directed,
    # unlike IS_MMP_OF: the arrow is the transformation's own direction. Loaded
    # after the Compound nodes above, so both endpoints exist.
    {"kind": "edges", "type": "MEASURED_PAIR", "query": "get_compound_measured_pair_edges",
     "start": "Compound", "end": "Compound"},
    # What makes "compounds linked through the scaffolds they share" true of
    # the graph. Loaded after the Compound and Constant nodes above.
    {"kind": "edges", "type": "HAS_CONSTANT", "query": CONSTANT_EDGE_QUERY,
     "start": "Compound", "end": "Constant"},
    # The measurements themselves, one per ``compound_property`` row. Loaded
    # after the Compound and Property nodes above, so both endpoints exist.
    {"kind": "edges", "type": "HAS_PROPERTY", "query": PROPERTY_EDGE_QUERY,
     "start": "Compound", "end": "Property"},
    # One per (unordered compound pair, shared property). ``merge_keys`` is
    # given explicitly: without ``property_name`` in it every property's delta
    # for one pair would merge into a single relationship, and because the
    # loader counts the input rows whose endpoints matched -- not the
    # relationships written -- that would be reported as a complete load.
    # ``document_key`` is appended by the default list; see MERGE_KEY_PROPERTIES.
    {"kind": "edges", "type": "PROPERTY_DELTA", "query": PAIR_DELTA_QUERY,
     "start": "Compound", "end": "Compound",
     "merge_keys": ("property_name", provenance.DOCUMENT_KEY)},
    {"kind": "edges", "type": "IS_FRAGMENT_OF", "query": "get_compound_fragment_edges",
     "start": "Compound", "end": "Fragment"},
    {"kind": "edges", "type": "IS_IN_ENVIRONMENT", "query": "get_fragment_environment_edges",
     "start": "Fragment", "end": "Environment"},
    # Child (specific) -> parent (general). The Environment nodes above are
    # loaded first, so both endpoints exist by the time this runs.
    {"kind": "edges", "type": "HAS_PARENT_ENVIRONMENT",
     "query": PARENT_EDGE_QUERY,
     "start": "Environment", "end": "Environment"},
    {"kind": "edges", "type": "MMP_RULE_ENVIRONMENT", "query": "get_fragment_fragment_edges",
     "start": "Fragment", "end": "Fragment"},
)

# The transformations that have no statistics for a property because censoring
# blocked every candidate pair. The same relationship type as the statistics
# above, on the same ``rule_key``, carrying ``count = 0`` and no statistics
# column at all -- a frame of its own so that a blank statistic is never
# written over a real one. Not exported from mmpdb: the frame needs the run's
# assay data as well as the database, so it is attached to the export, as the
# document provenance is, and kept in a spec of its own.
# See :mod:`mmp_kg.utils.censored_edges`.
CENSORED_SPEC: tuple[dict, ...] = (
    {"kind": "edges", "type": "MMP_RULE_ENVIRONMENT",
     "query": censored_edges.CENSORED_EDGE_QUERY,
     "start": "Fragment", "end": "Fragment"},
)

# Graph elements that record which ChEMBL document(s) an element came from.
# They are not exported from mmpdb -- mmpdb knows nothing about ChEMBL
# documents -- but derived from the run's own assay data and attached to the
# export by mmp_kg.utils.provenance, so they are kept in a spec of their own
# and only the loader sees both.
DOCUMENT_SPEC: tuple[dict, ...] = (
    {"kind": "nodes", "label": provenance.DOCUMENT_LABEL,
     "query": "get_document_nodes", "key": provenance.DOCUMENT_KEY_PROPERTY},
    {"kind": "edges", "type": "MEASURED_IN", "query": "get_compound_document_edges",
     "start": "Compound", "end": provenance.DOCUMENT_LABEL},
    {"kind": "edges", "type": "DERIVED_FROM", "query": "get_fragment_document_edges",
     "start": "Fragment", "end": provenance.DOCUMENT_LABEL},
    {"kind": "edges", "type": "DERIVED_FROM", "query": "get_environment_document_edges",
     "start": "Environment", "end": provenance.DOCUMENT_LABEL},
)

# What each property column measures, and the evidence for pooling any two of
# them. Like the document provenance above, none of this is exported from
# mmpdb -- mmpdb knows nothing about ChEMBL assays -- but derived from the
# run's own assay data by mmp_kg.utils.endpoints.
#
# Nothing here declares a ``merge_keys``, and that is the point: the per-assay
# property name stays the identity of every measurement, delta and statistic,
# and the endpoint rides beside it. Adding ``endpoint_key`` to a merge key
# would fold two assays' statistics into one relationship, which is the
# decision this is deliberately not making. See
# :func:`mmp_kg.utils.endpoints.merge_keys_unchanged`, which a test asserts.
ENDPOINT_SPEC: tuple[dict, ...] = (
    {"kind": "nodes", "label": endpoints.ENDPOINT_LABEL,
     "query": "get_endpoint_nodes", "key": endpoints.ENDPOINT_KEY},
    {"kind": "edges", "type": "MEASURES", "query": "get_property_endpoint_edges",
     "start": "Property", "end": endpoints.ENDPOINT_LABEL},
    # One per unordered pair of property columns measuring one endpoint,
    # including the pairs that share no compounds at all. Directed in the graph
    # because a relationship has to point somewhere; read it undirected --
    # "these two were compared" is symmetric, and one row is written per pair.
    {"kind": "edges", "type": "COMPARABLE_WITH",
     "query": "get_property_comparability_edges",
     "start": "Property", "end": "Property"},
)

#: Every element the loader writes, being what mmpdb exports followed by the
#: document provenance and the endpoint decomposition attached to it.
GRAPH_SPEC: tuple[dict, ...] = (
    NODE_EDGE_SPEC + CENSORED_SPEC + DOCUMENT_SPEC + ENDPOINT_SPEC
)


def _require_mmpdb() -> list[str]:
    """Locate the mmpdb command.

    Prefers a console script on PATH, then one alongside the running
    interpreter (so an activated-or-not virtualenv works), and finally falls
    back to ``python -m mmpdblib``.
    """
    exe = shutil.which("mmpdb")
    if exe:
        return [exe]

    candidate = Path(sys.executable).with_name("mmpdb")
    if candidate.exists():
        return [str(candidate)]

    if importlib.util.find_spec("mmpdblib") is not None:
        return [sys.executable, "-m", "mmpdblib"]

    raise RuntimeError(
        "The 'mmpdb' command was not found. Install it with "
        "'pip install mmpdb' (3.1.6 or newer)."
    )


#: Make an assay label safe to use as a property column and graph value.
#: Defined in :mod:`mmp_kg.utils.property_scaling`, which also has to apply it
#: to the keys of a transform override, and re-exported here because this is
#: where the properties file is written.
sanitise_property_name = property_scaling.sanitise_property_name


def write_smiles_file(assay_data: pd.DataFrame, settings: Settings | None = None) -> Path:
    """Write the deduplicated SMILES file mmpdb fragments from."""
    settings = settings or get_settings()
    out = guard_output_path(settings.ensure_temp_dir() / SMILES_FILENAME, settings)
    smiles = (
        assay_data[["canonical_smiles", "molregno"]]
        .dropna()
        .drop_duplicates(subset=["molregno"])
    )
    # mmpdb reads "<smiles><delimiter><id>"; no header.
    atomic_write(out, lambda target: smiles.to_csv(target, header=False, index=False))
    _logger.info("Wrote %d structures to %s", len(smiles), out)
    return out


#: ChEMBL ``standard_relation`` values that mark a measurement as censored,
#: i.e. a detection-limit threshold rather than an exact value.
CENSORED_RELATIONS = frozenset({"<", ">", "<=", ">=", "<<", ">>"})

#: Relations that denote an exact measurement. Anything else -- ``~``
#: (approximately), ``!=``, or any value ChEMBL adds later -- is not exact and
#: is excluded, so an unrecognised relation fails closed rather than being
#: averaged in as though it were a measurement.
EXACT_RELATIONS = frozenset({"="})


def split_censored_measurements(
    frame: pd.DataFrame, settings: Settings | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split measurements into the exact values and the censored ones.

    Returns ``(kept, censored)``, the two halves being disjoint and together
    the whole frame.

    ChEMBL records detection-limit results as a threshold in
    ``standard_value`` with the direction in ``standard_relation``, so a result
    reported as ">11" is stored as 11. Averaging such a row, or feeding it to
    mmpdb, silently asserts an exact value that was never measured, and the
    error propagates into every rule statistic derived from it.

    Two policies:

    * **Default.** Censored relations (:data:`CENSORED_RELATIONS`) are
      excluded. Rows with no relation are kept, because in ChEMBL a null
      relation normally means an exact value and accounts for the great
      majority of measurements. Any other relation, such as ``~`` or ``!=``,
      is also excluded: it is not an exact value either.
    * **Strict** (``MMPKG_REQUIRE_EXACT_RELATION``). Only rows whose relation
      is exactly ``=`` are kept, as documented. Nothing is inferred.

    Strict mode needs the relation to be present to mean anything, so a frame
    with no ``standard_relation`` column is rejected rather than silently
    passed through.

    **The censored half is returned rather than dropped on the floor.** Until
    this existed, :func:`drop_censored_measurements` ended at
    ``return frame.loc[keep]`` and nothing downstream could see the rows it
    removed, so a loss that falls on 32.5% of one assay's measurements left no
    trace in the graph or beside it. Nothing here imputes anything; the rows
    are kept to be counted. See :mod:`mmp_kg.utils.censoring`.
    """
    settings = settings or get_settings()
    strict = settings.require_exact_relation

    if "standard_relation" not in frame.columns:
        if strict:
            raise ValueError(
                "MMPKG_REQUIRE_EXACT_RELATION is set but the data has no "
                "standard_relation column, so exact values cannot be "
                "identified. Unset it, or supply the column."
            )
        return frame, frame.iloc[0:0]

    relation = frame["standard_relation"].astype("string").str.strip()
    if strict:
        keep = relation.eq("=").fillna(False)
    else:
        keep = relation.isin(EXACT_RELATIONS) | relation.isna() | relation.eq("")

    log_censoring_by_property(frame, relation, keep, strict)
    return frame.loc[keep], frame.loc[~keep]


def log_censoring_by_property(
    frame: pd.DataFrame,
    relation: pd.Series,
    keep: pd.Series,
    strict: bool = False,
    assay_column: str = "assay_concat",
) -> None:
    """Report the excluded measurements per property, then in total.

    One aggregate warning covering every assay at once -- which is what this
    replaced -- says nothing about where the loss falls, and it is not spread
    evenly: on the CHEMBL3301361 build 732 of 11,649 measurements are censored
    overall, 358 of them in assay 3301370 alone, which is 32.5% of that assay's
    rows against 6.3% of the build's. A build now says which assays it lost and
    in which direction, because an assay losing a third of its measurements is
    a different finding from one losing none.

    The summary line is kept and names how many assays carry the loss, so a
    reader of a truncated log still sees the total.
    """
    dropped = int((~keep).sum())
    if not dropped:
        return

    if assay_column in frame.columns:
        by_assay = (
            frame.loc[~keep]
            .assign(_relation=relation[~keep].fillna("(none)").replace("", "(none)"))
            .groupby([assay_column, "_relation"])
            .size()
        )
        assays = sorted({str(name) for name, _ in by_assay.index})
        seen = frame[assay_column].astype(str).value_counts()
    else:
        by_assay = None
        assays = []
        seen = {}

    counts = relation[~keep].fillna("(none)").replace("", "(none)").value_counts()
    _logger.warning(
        "Excluding %d of %d measurements as not exact values (%s), "
        "falling on %d of %d assay(s)%s",
        dropped, len(frame),
        ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())),
        len(assays),
        frame[assay_column].nunique() if assay_column in frame.columns else 0,
        "; strict mode keeps only '='" if strict else "",
    )
    if by_assay is None:
        return
    for assay in assays:
        detail = by_assay.loc[assay]
        total = int(detail.sum())
        _logger.warning(
            "  %s: excluding %d of %d measurement(s) (%s)",
            assay, total, int(seen.get(assay, total)),
            ", ".join(f"{k}: {v}" for k, v in sorted(detail.items())),
        )


def drop_censored_measurements(
    frame: pd.DataFrame, settings: Settings | None = None
) -> pd.DataFrame:
    """The exact measurements alone, as the properties file is written from.

    A thin wrapper over :func:`split_censored_measurements`, which documents
    the policies and returns the censored rows as well.
    """
    kept, _ = split_censored_measurements(frame, settings)
    return kept


def prepared_properties(kept: pd.DataFrame) -> pd.DataFrame:
    """One property frame, prepared the way the properties writer prepares it.

    Shared so that anything resolving a property's transform resolves it on the
    rows the build actually indexes. :func:`write_properties_file` and
    :meth:`mmp_kg.utils.censoring.CensoredMeasurements.from_assay_data` both go
    through this, because
    :func:`mmp_kg.utils.property_scaling.choose_transform` reads the *values* to
    decide whether a column reported in ``%`` behaves like a percentage, and a
    censored row left in the frame carries a value that the build never indexes
    -- one ``>105`` result is enough to take a genuine percentage column off its
    ``logit`` scale. It groups on the label as well, since the writer pivots on
    the sanitised name, so two labels sanitising alike are one property and must
    be resolved as one.

    Takes a frame whose censored rows are already gone, so that a caller which
    has split them off does not split again; see
    :func:`drop_censored_measurements`. ``standard_value`` is coerced only where
    it is present, for frames that carry no values at all.
    """
    frame = kept.copy()
    frame["assay_concat"] = frame["assay_concat"].map(sanitise_property_name)
    if "standard_value" in frame:
        frame["standard_value"] = pd.to_numeric(frame["standard_value"], errors="coerce")
    return frame


def write_properties_file(assay_data: pd.DataFrame, settings: Settings | None = None) -> Path:
    """Pivot one column per assay into an mmpdb properties file.

    Each assay is written on every scale in ``settings.property_scales``, as
    separate columns that mmpdb indexes as separate properties: the raw ChEMBL
    value, the value on the scale the quantity belongs on, and that scale
    standardised so effect sizes are comparable between properties. See
    :mod:`mmp_kg.utils.property_scaling` for why the statistics cannot be
    rescaled after indexing.

    Missing measurements are written as ``*``, which mmpdb reads as "no value".
    Censored measurements are excluded; see :func:`drop_censored_measurements`.
    """
    settings = settings or get_settings()
    out = guard_output_path(settings.ensure_temp_dir() / PROPERTIES_FILENAME, settings)

    frame = prepared_properties(drop_censored_measurements(assay_data.copy(), settings))

    if frame.empty:
        raise ValueError(
            "No exact measurements remain after excluding censored values; "
            "nothing to index."
        )

    transforms = property_scaling.resolve_transforms(frame, settings.property_transforms)
    pivot = frame.pivot_table(
        index="molregno",
        columns="assay_concat",
        values="standard_value",
        aggfunc="mean",          # several measurements of one compound -> mean
    )
    scaled, report = property_scaling.scaled_columns(
        pivot, transforms, settings.property_scales
    )
    scaled = scaled.reset_index().rename(columns={"molregno": "ID"})

    # Format as text so NaN can become mmpdb's '*' sentinel.
    body = scaled.astype(object).where(scaled.notna(), "*")
    atomic_write(out, lambda target: body.to_csv(target, sep="\t", index=False))
    write_scaling_report(report, settings)
    _logger.info(
        "Wrote properties for %d compounds across %d assays (%d columns, scales: %s) to %s",
        len(scaled), len(pivot.columns), len(scaled.columns) - 1,
        ",".join(settings.property_scales), out,
    )
    for column, entry in sorted(report.items()):
        if entry["scale"] == "log":
            _logger.info("  %s: %s of %s", column, entry["transform"], entry["property"])
    return out


def write_scaling_report(report: dict[str, dict], settings: Settings | None = None) -> Path:
    """Record how each property column was scaled, beside the properties file.

    The ``z`` columns are standardised over every compound in the build, so a
    model trained on them has seen the test split's mean and spread. Writing
    the parameters out is what makes a train-only refit possible.
    """
    settings = settings or get_settings()
    out = guard_output_path(settings.ensure_temp_dir() / SCALING_FILENAME, settings)
    payload = property_scaling.scaling_report(report)
    atomic_write(
        out,
        lambda target: Path(target).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        ),
    )
    return out


#: Pair rows read to count what censoring cost. Not a graph element; see the
#: query's own comment in :mod:`mmp_kg.connectors.mmpdb_sql`.
PAIR_COMPOUND_QUERY = "get_pair_compounds"


def censoring_summary(
    mmpdb, record: censoring.CensoredMeasurements
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Per-property figures for what the censored measurements cost.

    Returns ``(properties, unindexed)`` -- the properties the build indexed,
    keyed as the graph names them, and the assays it indexed none for, keyed by
    base property. See :func:`mmp_kg.utils.censoring.summarise_unindexed` for
    why the second cannot come from the first.

    The measurement counts come from ``record``, which was taken before
    indexing; the pair counts need the mmpdb, because only the built database
    knows which pairs exist and which compounds ended up with a value.

    ``get_compound_property_edges`` is read directly rather than taken from the
    export's frames, so the report does not depend on the spec naming it.
    """
    properties = mmpdb.make_query("get_property_nodes")
    values = mmpdb.make_query(PROPERTY_EDGE_QUERY)
    pairs = mmpdb.make_query(PAIR_COMPOUND_QUERY)
    pairs = pairs.astype({"compound1": "string", "compound2": "string"})
    pairs["pair_key"] = censoring.unordered_pair_key(pairs)

    measured_by_property: dict[str, set[str]] = {}
    if not values.empty:
        for name, group in values.groupby("property_name"):
            measured_by_property[str(name)] = set(group["start_id"].astype(str))

    names = [str(name) for name in properties.get("name", [])]
    return (
        censoring.summarise(record, names, measured_by_property, pairs),
        censoring.summarise_unindexed(record, names, pairs),
    )


def attach_censored_edges(
    mmpdb,
    frames: dict[str, pd.DataFrame],
    record: censoring.CensoredMeasurements,
) -> dict[str, pd.DataFrame]:
    """Add the censored rule relationships to an export, in place.

    Reads the same three things :func:`censoring_summary` does -- the property
    names, the compounds that ended with a value, and the ``pair`` rows -- plus
    the rule environment contexts, which only this needs. Read directly rather
    than taken from the export's frames for the reason the report reads them
    that way: the figures must not depend on the spec naming a query.
    """
    properties = mmpdb.make_query("get_property_nodes")
    values = mmpdb.make_query(PROPERTY_EDGE_QUERY)
    pairs = mmpdb.make_query(PAIR_COMPOUND_QUERY)
    pairs = pairs.astype({"compound1": "string", "compound2": "string"})
    contexts = mmpdb.make_query(censored_edges.CONTEXT_QUERY)
    statistic_keys = mmpdb.make_query(censored_edges.STATISTIC_KEY_QUERY)

    measured_by_property: dict[str, set[str]] = {}
    if not values.empty:
        for name, group in values.groupby("property_name"):
            measured_by_property[str(name)] = set(group["start_id"].astype(str))

    return censored_edges.attach(
        frames, record, pairs, contexts,
        [str(name) for name in properties.get("name", [])],
        measured_by_property, statistic_keys,
    )


def write_censoring_report(
    record: censoring.CensoredMeasurements,
    properties: dict[str, dict],
    settings: Settings | None = None,
    protected: tuple[Path, ...] = (),
    unindexed: dict[str, dict] | None = None,
) -> Path:
    """Record what censoring cost, beside the property scaling report.

    Written whatever the figures are, zeros included. A report that appears
    only when something was lost cannot be told apart from a build that was
    never asked, and "no measurement was censored" is itself worth stating.

    ``protected`` names files this write must not land on, for the reason the
    CSV writer passes the mmpdb database through: by the time the report is
    written that database exists, so filesystem identity catches a report path
    that names it under another spelling, which the up-front
    :func:`validate_paths` cannot do while neither file exists yet -- and a
    direct :func:`export_graph_elements` call never runs that check at all.
    Without it, exporting a database that happens to sit at
    ``<temp_dir>/property_censoring.json`` replaced the database with the
    report.
    """
    settings = settings or get_settings()
    out = guard_output_path(
        settings.ensure_temp_dir() / CENSORING_FILENAME, settings, extra=protected
    )
    payload = censoring.report_payload(record, properties, unindexed)
    atomic_write(
        out,
        lambda target: Path(target).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        ),
    )
    return out


def discard_censoring_report(
    settings: Settings | None = None, protected: tuple[Path, ...] = ()
) -> Path | None:
    """Remove a censoring report this export is not in a position to replace.

    An absent report means "this export counted nothing", which is the
    contract :func:`export_graph_elements` documents. A report left behind by
    an earlier export breaks it: a reader of the working directory sees a
    valid-looking file of unrelated counts beside this export's CSVs, with
    nothing in it to say which dataset it describes. This is the case
    :func:`mmp_kg.utils.provenance.empty_document_frames` exists for, answered
    the same way -- the stale file does not get to stand for this export.

    Returns the path removed, or ``None`` where there was nothing to remove.
    """
    settings = settings or get_settings()
    # Guarded before the unlink, not only before a write: a report path that
    # resolves to the database being exported would otherwise be deleted.
    out = guard_output_path(
        settings.ensure_temp_dir() / CENSORING_FILENAME, settings, extra=protected
    )
    if not out.exists():
        return None
    out.unlink()
    _logger.warning(
        "Removed the censoring report at %s: this export carries no censoring "
        "record, and the report it found describes an earlier one. An absent "
        "report means nothing was counted; a stale one would be read as this "
        "export's figures.", out,
    )
    return out


def write_endpoint_report(
    build_endpoints: endpoints.BuildEndpoints,
    evidence: pd.DataFrame | None,
    settings: Settings | None = None,
    protected: tuple[Path, ...] = (),
) -> Path:
    """Record what each property column measures, beside the other reports.

    Written whatever the figures are, an empty evidence table included. A
    single-document build normally has no two assays measuring one endpoint at
    all, and that *is* the answer to "may these be pooled?" -- stating it is
    not the same as leaving the question unasked.

    ``protected`` is passed through for the reason
    :func:`write_censoring_report` passes it.
    """
    settings = settings or get_settings()
    out = guard_output_path(
        settings.ensure_temp_dir() / ENDPOINT_FILENAME, settings, extra=protected
    )
    payload = endpoints.report_payload(build_endpoints, evidence)
    atomic_write(
        out,
        lambda target: Path(target).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        ),
    )
    return out


def discard_endpoint_report(
    settings: Settings | None = None, protected: tuple[Path, ...] = ()
) -> Path | None:
    """Remove a pooling report this export is not in a position to replace.

    The same contract as :func:`discard_censoring_report`, for the same reason:
    an absent report means this export decomposed nothing, and a report left by
    an earlier one would be read as this export's evidence about this export's
    columns.
    """
    settings = settings or get_settings()
    out = guard_output_path(
        settings.ensure_temp_dir() / ENDPOINT_FILENAME, settings, extra=protected
    )
    if not out.exists():
        return None
    out.unlink()
    _logger.warning(
        "Removed the endpoint pooling report at %s: this export decomposed no "
        "property columns, and the report it found describes an earlier "
        "export's.", out,
    )
    return out


def report_endpoints(
    build_endpoints: endpoints.BuildEndpoints,
    evidence: pd.DataFrame | None,
    settings: Settings | None = None,
    protected: tuple[Path, ...] = (),
) -> Path:
    """Log what the pooling evidence says and write the report."""
    shared = build_endpoints.shared_endpoints()
    if not shared:
        _logger.info(
            "Endpoint pooling: no two of this build's %d property column(s) "
            "measure the same (standard_type, standard_units, assay_organism), "
            "so there is nothing to pool.",
            len(build_endpoints.columns),
        )
    else:
        counts: dict[str, int] = {}
        if evidence is not None and not evidence.empty:
            counts = evidence["verdict"].value_counts().to_dict()
        _logger.warning(
            "Endpoint pooling: %d endpoint(s) are measured by more than one "
            "assay, giving %d candidate pair(s) -- %d with no compounds in "
            "common, %d with too few to compare, %d measured. Nothing is "
            "pooled; the per-assay columns are unchanged and the evidence is "
            "recorded for the decision.",
            len(shared), 0 if evidence is None else len(evidence),
            int(counts.get("no_overlap", 0)),
            int(counts.get("too_few_shared", 0)),
            int(counts.get("measured", 0)),
        )
    out = write_endpoint_report(build_endpoints, evidence, settings, protected)
    _logger.info("  wrote %s", out)
    return out


def report_censoring(
    mmpdb,
    record: censoring.CensoredMeasurements,
    settings: Settings | None = None,
    protected: tuple[Path, ...] = (),
) -> tuple[dict[str, dict], Path]:
    """Count the censoring loss, log it per property and write the report."""
    settings = settings or get_settings()
    properties, unindexed = censoring_summary(mmpdb, record)
    totals = record.totals()
    if totals["censored"] or unindexed:
        _logger.warning(
            "Censored measurements: %d of %d (%.1f%%) were excluded as "
            "thresholds rather than values (below: %d, above: %d), and a "
            "further %d as inexact for another reason. Nothing is imputed in "
            "their place; the pairs below are absent from the graph.",
            totals["censored"], totals["measurements_seen"],
            100.0 * totals["censored"] / totals["measurements_seen"]
            if totals["measurements_seen"] else 0.0,
            totals["below"], totals["above"], totals["excluded_other"],
        )
        censoring.log_property_losses(record, properties, unindexed)
    else:
        _logger.info(
            "Censored measurements: none of the %d measurements in this build "
            "was censored (%d were excluded as inexact for another reason)",
            totals["measurements_seen"], totals["excluded_other"],
        )
    out = write_censoring_report(
        record, properties, settings, protected, unindexed
    )
    _logger.info("  wrote %s", out)
    return properties, out


def _resolve(path: Path | str) -> Path:
    """Absolute, symlink-free path, for comparing paths that do not exist yet.

    Symlinks are followed because writing through a symlink writes to its
    target: a working file that is a symlink to the ChEMBL database would
    truncate the database itself.
    """
    return Path(path).expanduser().resolve()


def write_path(path: Path | str) -> Path:
    """The directory entry to write: parent resolved, final component kept.

    Two different wrong answers are avoided here.

    Fully resolving follows the final symlink, so acting on the result acts on
    the symlink's *target*: unlinking or replacing it destroys an unrelated
    file and leaves a dangling link.

    Normalising lexically, as ``os.path.abspath`` does, collapses ``..``
    before any symlink is followed, so ``link/../work`` becomes a sibling of
    ``link`` while resolving reaches the parent of ``link``'s target. The
    writer and ``path_identity`` would then disagree about the *directory*,
    and a check against one directory would not protect a write to the other.

    Resolving the parent and appending the final component gives the entry the
    caller named inside the directory the identity check resolves to.
    """
    entry = Path(path).expanduser()
    return entry.parent.resolve() / entry.name


def atomic_write(destination: Path, write: Callable[[Path], None]) -> Path:
    """Write via a temporary file beside *destination*, then replace the entry.

    Returning the entry from :func:`write_path` is not enough on its own:
    anything that opens that path for writing, ``DataFrame.to_csv`` included,
    follows a symlink standing there and truncates its target. Writing to a
    staged file and calling :func:`os.replace` on the intended entry replaces
    the link itself, and leaves the previous file untouched if the write
    fails.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mmpkg-") as staging:
        staged = Path(staging) / destination.name
        write(staged)
        os.replace(staged, destination)
    return destination


def path_identity(path: Path | str) -> tuple:
    """A value that is equal for any two names of the same file.

    Resolving a path is not enough to decide whether two names are the same
    file. Hard links share an inode but resolve to different paths, and on a
    case-insensitive volume ``SMILES.SMI`` and ``smiles.smi`` are one file with
    two spellings. For a file that exists, identity is therefore the
    filesystem's own: device and inode. For a path that does not exist yet
    there is nothing to stat, so the resolved path is the best available
    answer.
    """
    # Expand and resolve first. os.stat() does not expand "~", and it fails
    # outright on a path with a missing intermediate directory such as
    # "missing/../source.db", so statting the path as written would fall back
    # to a path key while the file it actually names gets a device/inode key.
    # The two would then compare unequal even though they are one file.
    resolved = _resolve(path)
    try:
        info = os.stat(resolved)      # follows symlinks
    except (OSError, ValueError):
        return ("path", resolved)
    return ("file", info.st_dev, info.st_ino)


def input_paths(settings: Settings | None = None) -> dict[Path, str]:
    """Paths the pipeline reads and must never write to, whatever its role.

    Protection of an input is unconditional. An earlier version let the
    fragment step waive it for its own target, which meant that pointing the
    ChEMBL path at the fragdb path waived protection of the source and then
    unlinked it.
    """
    settings = settings or get_settings()
    return {path_identity(settings.chembl_sqlite_db): "the ChEMBL database"}


def planned_output_paths(
    settings: Settings | None = None,
    mmpdb_file: Path | None = None,
    write_csv: bool = False,
    spec: tuple[dict, ...] = (),
) -> dict[str, Path]:
    """Every path the pipeline will write, by role, before anything is written."""
    settings = settings or get_settings()
    temp_dir = settings.temp_dir
    planned = {
        "the SMILES file": temp_dir / SMILES_FILENAME,
        "the properties file": temp_dir / PROPERTIES_FILENAME,
        "the property scaling report": temp_dir / SCALING_FILENAME,
        "the censoring report": temp_dir / CENSORING_FILENAME,
        "the endpoint pooling report": temp_dir / ENDPOINT_FILENAME,
        "the fragment database": temp_dir / FRAGDB_FILENAME,
        "the mmpdb database": Path(mmpdb_file) if mmpdb_file else temp_dir / MMPDB_FILENAME,
    }
    if write_csv:
        # GRAPH_SPEC, not NODE_EDGE_SPEC: the document provenance elements are
        # written as CSVs too, so their paths must be validated up front like
        # any other output.
        for item in spec or GRAPH_SPEC:
            planned[f"the {item['query']} CSV"] = temp_dir / f"{item['query']}.csv"
    return planned


def validate_paths(
    settings: Settings | None = None,
    mmpdb_file: Path | None = None,
    write_csv: bool = False,
    spec: tuple[dict, ...] = (),
) -> dict[str, Path]:
    """Check every planned output against the inputs and each other.

    Called before the first write, so a conflict stops the run while the
    source files are still intact.
    """
    settings = settings or get_settings()
    inputs = input_paths(settings)
    planned = planned_output_paths(settings, mmpdb_file, write_csv, spec)

    problems: list[str] = []
    for role, path in planned.items():
        identity = path_identity(path)
        if identity in inputs:
            problems.append(f"{role} ({path}) is {inputs[identity]}")

    by_identity: dict[tuple, list[str]] = {}
    for role, path in planned.items():
        by_identity.setdefault(path_identity(path), []).append(role)
    for roles in by_identity.values():
        if len(roles) > 1:
            problems.append(f"{' and '.join(sorted(roles))} are the same file")

    if problems:
        raise ValueError(
            "Refusing to run: the configured paths would overwrite each other "
            "or an input. " + "; ".join(problems)
            + ". Choose a different --temp-dir or --mmpdb-file."
        )
    # Entries to write, matching what guard_output_path returns; identity
    # comparison above used the resolved paths.
    return {role: write_path(path) for role, path in planned.items()}


def guard_output_path(output: Path, settings: Settings | None = None,
                      extra: tuple[Path, ...] = ()) -> Path:
    """Refuse to write ``output`` if it is one of the pipeline's inputs.

    A per-write backstop; :func:`validate_paths` is the up-front check that
    also catches two outputs colliding with each other.
    """
    settings = settings or get_settings()
    identity = path_identity(output)
    protected = dict(input_paths(settings))
    protected.update({path_identity(e): "an input file" for e in extra})
    if identity in protected:
        raise ValueError(
            f"Refusing to write to {output}: that path is {protected[identity]}. "
            f"Choose a different path."
        )
    # The entry, not its target: see write_path.
    return write_path(output)


#: Bumped when the meaning of a recorded field changes, or when the same
#: recorded inputs start producing different properties, so that a database
#: built by an older version is treated as unverifiable rather than compared
#: against fields that meant something different.
#:
#: 5 is the scaling fixes: a concentration or rate column holding a
#: non-positive value is now put on a log scale with that value dropped, where
#: version 4 left the whole column unscaled and standardised the raw numbers,
#: and a column that is constant to within floating-point error no longer
#: yields a ``z`` column at all. The recorded inputs do not change, so without
#: the bump ``--skip-mmpdb`` would reuse a version 4 database whose statistics
#: are not the ones this version would produce.
PROVENANCE_VERSION = 5


#: Columns of the selected assay rows that determine what a build contains.
DATA_DIGEST_COLUMNS = (
    "molregno", "canonical_smiles", "assay_concat", "standard_relation",
    "standard_value",
)


def data_digest(assay_data: pd.DataFrame | None) -> str | None:
    """Digest of the selected measurements themselves.

    Document and assay identifiers do not pin a build's contents: a dataset can
    be revised in place, leaving the ids alone while every value changes. This
    digest covers the rows the build is actually made from, so a revision
    invalidates a database built from the previous values.

    Only the selected rows are read -- the ones already fetched for the build
    -- not the whole dump. Rows are sorted first, so the digest does not depend
    on the order the database returned them in.
    """
    if assay_data is None:
        return None
    columns = [c for c in DATA_DIGEST_COLUMNS if c in assay_data.columns]
    if not columns:
        return None

    frame = assay_data[columns]
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rendered = []
        for value in row:
            if value is None or (isinstance(value, float) and pd.isna(value)):
                rendered.append("\x00")
            elif isinstance(value, float):
                # repr round-trips a float exactly, so equal values digest
                # equally and a changed value cannot collide.
                rendered.append(repr(float(value)))
            else:
                rendered.append(str(value))
        rows.append("\x1f".join(rendered))

    digest = hashlib.sha256()
    for rendered in sorted(rows):
        digest.update(rendered.encode())
        digest.update(b"\x1e")
    return digest.hexdigest()[:32]


def provenance_record(
    document_ids: Sequence[str],
    settings: Settings | None = None,
    assay_data: pd.DataFrame | None = None,
) -> dict:
    """The inputs that determine a build's contents.

    ``document_ids`` are canonical CHEMBL document ids, not a dump's local
    integer keys: the local keys are reused between dumps, so two different
    documents can both be ``doc_id=1``.
    """
    settings = settings or get_settings()
    return {
        "version": PROVENANCE_VERSION,
        "documents": sorted(str(d) for d in document_ids),
        "assay_types": sorted(settings.assay_types),
        "require_exact_relation": bool(settings.require_exact_relation),
        # The scales decide which properties the database holds at all, so a
        # database built with fewer of them is not a substitute for one built
        # with more. The transform overrides decide what those columns mean.
        "property_scales": sorted(settings.property_scales),
        # Keyed as a build applies them, so that two spellings of the same
        # override -- the assay label as ChEMBL reads it, or already
        # sanitised -- describe the same database.
        "property_transforms": property_scaling.normalised_transform_overrides(
            settings.property_transforms
        ),
        "data": data_digest(assay_data),
    }


def provenance_digest(record: dict) -> str:
    """A short, fixed-length digest of a provenance record.

    Fixed length matters: mmpdb's title column is capped, and a title that
    listed the fields in full could be truncated, which previously dropped the
    assay types and made that part of the check pass vacuously.
    """
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def build_title(
    document_ids: Sequence[str] | None = None,
    settings: Settings | None = None,
    assay_data: pd.DataFrame | None = None,
) -> str:
    """Encode provenance into the mmpdb dataset title.

    mmpdb stores the title inside the database, so provenance travels with the
    file. The digest comes first so that it survives truncation; the readable
    fields that follow are for humans and may be cut.

    The version is written as a ``version=`` field as well as in the opening
    words, because only ``key=value`` tokens survive :func:`parse_title`: a
    database built by an older version fails the digest check whatever the
    title says, but without the field the reuse check cannot say that the
    version is why.
    """
    record = provenance_record(document_ids or [], settings, assay_data)
    parts = [
        f"mmp_kg v{PROVENANCE_VERSION}",
        f"digest={provenance_digest(record)}",
        f"version={PROVENANCE_VERSION}",
    ]
    if record["documents"]:
        parts.append("docs=" + ",".join(record["documents"]))
    parts.append("assay_types=" + ",".join(record["assay_types"]))
    if record["require_exact_relation"]:
        parts.append("exact_only=1")
    return " ".join(parts)[:255]


def parse_title(title: str) -> dict[str, str]:
    """Read back what :func:`build_title` wrote."""
    out: dict[str, str] = {}
    for token in str(title or "").split():
        if "=" in token:
            key, _, value = token.partition("=")
            out[key] = value
    return out


def read_provenance(mmpdb_file: Path) -> dict[str, str]:
    """Provenance recorded in an existing mmpdb database's title."""
    from mmp_kg.connectors import get_dbase

    info = get_dbase("mmpdb", db_path=mmpdb_file).make_query("get_dataset")
    if info.empty:
        return {}
    return parse_title(info.iloc[0]["title"])


#: A name a query binds in a ``WITH`` clause: ``WITH x AS (`` or ``, y AS (``.
#: The trailing parenthesis is what distinguishes it from a column alias,
#: which is ``AS name`` with no bracket after it.
_CTE_NAME = re.compile(r"(?:WITH|,)\s+([a-z_]+)\s+AS\s*\(", re.IGNORECASE)


def _required_tables() -> frozenset[str]:
    """Tables the export queries read, taken from the queries themselves.

    Derived rather than hand-listed: an earlier hand-written list omitted
    ``rule_environment_statistics``, which every rule statistic comes from, so
    a database missing it validated and then failed at export.

    A query's own ``WITH`` names are subtracted. Without that, a CTE reads as
    a table that no mmpdb database has, and every build fails validation
    saying the database is "not an mmpdb one" -- a scrape of ``FROM``/``JOIN``
    cannot tell a real table from a name the query just defined.
    """
    from mmp_kg.connectors.mmpdb_sql import QUERIES

    tables: set[str] = set()
    for query in QUERIES.values():
        named = set(re.findall(r"(?:FROM|JOIN)\s+([a-z_]+)", query))
        tables.update(named - set(_CTE_NAME.findall(query)))
    return frozenset(tables)


#: Tables an indexed mmpdb database must have for the export to work. Checked
#: before a staged build replaces a previous one.
MMPDB_TABLES = _required_tables()


def validate_mmpdb_file(path: Path) -> None:
    """Raise unless ``path`` is an mmpdb database with a dataset record.

    ``mmpdb index`` chooses its output format from the destination's suffix
    unless told otherwise, so it can exit successfully having written CSV or
    an mmpa text file. Checking only that the subprocess succeeded and left a
    file behind is not enough to know a database was produced.
    """
    path = Path(path)
    with path.open("rb") as handle:
        if handle.read(16) != b"SQLite format 3\x00":
            raise RuntimeError(
                f"'mmpdb index' wrote {path}, but it is not a SQLite database "
                f"(mmpdb may have chosen a text output format)."
            )

    uri = f"file:{path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        missing = MMPDB_TABLES - tables
        if missing:
            raise RuntimeError(
                f"{path} is a SQLite database but not an mmpdb one; missing "
                f"tables: {', '.join(sorted(missing))}."
            )
        if not connection.execute("SELECT 1 FROM dataset LIMIT 1").fetchone():
            raise RuntimeError(f"{path} has no dataset record.")


def run_smiles_fragment(
    assay_data: pd.DataFrame,
    settings: Settings | None = None,
    fragdb_file: Path | None = None,
) -> Path:
    """Run ``mmpdb fragment`` and return the path to the fragdb."""
    settings = settings or get_settings()
    smiles_file = write_smiles_file(assay_data, settings)
    destination = guard_output_path(
        Path(fragdb_file or settings.ensure_temp_dir() / FRAGDB_FILENAME), settings
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Staged and moved into place, as the index step is: a failed run then
    # leaves whatever was there untouched, and replacing the directory entry
    # cannot delete the target of a symlink standing at that entry.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mmpkg-") as staging:
        staged = Path(staging) / destination.name
        command = [
            *_require_mmpdb(), "fragment", str(smiles_file),
            "-o", str(staged),
            "--delimiter", "comma",
            "-j", str(settings.cpu_cores),
        ]
        rc = run_and_log_process(command)
        if rc != 0:
            raise RuntimeError(
                f"'mmpdb fragment' failed with exit code {rc}; "
                f"{destination} is unchanged."
            )
        if not staged.exists():
            raise RuntimeError(
                f"'mmpdb fragment' reported success but wrote no {staged}."
            )
        os.replace(staged, destination)
    return destination


def run_mmpdb_index(
    assay_data: pd.DataFrame,
    settings: Settings | None = None,
    fragdb_file: Path | None = None,
    mmpdb_file: Path | None = None,
    document_ids: Sequence[str] | None = None,
) -> Path:
    """Run ``mmpdb index`` over the fragdb and return the mmpdb path.

    The database is built into a temporary file beside the destination and
    moved into place only once indexing has succeeded, so a failed rebuild
    cannot destroy a previously valid output.
    """
    settings = settings or get_settings()
    temp_dir = settings.ensure_temp_dir()
    fragdb_file = _resolve(fragdb_file or temp_dir / FRAGDB_FILENAME)
    destination = guard_output_path(
        Path(mmpdb_file or temp_dir / MMPDB_FILENAME), settings, extra=(fragdb_file,)
    )
    if not fragdb_file.exists():
        raise FileNotFoundError(
            f"No fragment database at {fragdb_file}; run run_smiles_fragment first."
        )

    properties_file = write_properties_file(assay_data, settings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mmpkg-") as staging:
        staged = Path(staging) / destination.name
        command = [
            *_require_mmpdb(), "index", str(fragdb_file),
            "--properties", str(properties_file),
            "-o", str(staged),
            # Without this mmpdb guesses the format from the suffix, so a
            # destination named e.g. previous.csv yields text, not a database.
            "--out", "mmpdb",
            "--title", build_title(document_ids, settings, assay_data),
        ]
        rc = run_and_log_process(command)
        if rc != 0:
            raise RuntimeError(
                f"'mmpdb index' failed with exit code {rc}; "
                f"{destination} is unchanged."
            )
        if not staged.exists():
            raise RuntimeError(f"'mmpdb index' reported success but wrote no {staged}.")
        # Check the staged file really is an mmpdb database before it replaces
        # a previous one, so a successful subprocess that produced the wrong
        # thing cannot destroy a valid destination.
        validate_mmpdb_file(staged)
        # os.replace is atomic within a filesystem, so the destination is
        # either the old database or the complete new one, never a partial.
        # It replaces the directory entry, so a symlink there is replaced
        # rather than its target being overwritten.
        os.replace(staged, destination)
    return destination


def report_environment_parent_gaps(mmpdb) -> int:
    """Log how many environments could not be given a parent edge.

    ``get_environment_parent_edges`` exports an edge only where both the child
    and the parent are ``Environment`` nodes, because
    :func:`mmp_kg.utils.neo4j_loader.edge_query` MATCHes both endpoints and
    drops a row naming a missing one without raising. Filtering in SQL makes
    the loader's count honest; this makes the filtering visible, so that
    "every environment but the roots has a parent" is a claim about the graph
    rather than an assumption about mmpdb.

    Returns the number of children whose parent is not a node.
    """
    gaps = mmpdb.make_query(PARENT_GAP_QUERY)
    if gaps.empty:
        _logger.info(
            "Environment hierarchy: every non-root parent is itself an "
            "Environment node, so no parent edge was dropped"
        )
        return 0
    _logger.warning(
        "Environment hierarchy: %d environment(s) name a parent that no "
        "rule environment uses, so it is not a node and they are exported "
        "with no parent edge. Example: %r -> %r",
        len(gaps), gaps.iloc[0]["smarts"], gaps.iloc[0]["parent_smarts"],
    )
    return len(gaps)


def report_pairs_without_deltas(mmpdb) -> int:
    """Log how many matched pairs share no property, so have no delta.

    A delta needs both compounds to have a value for the same property. Where
    they share none there is nothing to compute, and the export is simply
    shorter than the number of pairs -- which looks the same as rows going
    missing. Counting the gap is what tells the two apart, and the number bounds
    how much supervision the graph can offer.

    Returns the number of pairs with no shared property.
    """
    gaps = mmpdb.make_query(DELTA_GAP_QUERY)
    pairs = len(mmpdb.make_query("get_compound_compound_edges"))
    if gaps.empty:
        _logger.info(
            "Pair deltas: every one of the %d matched pairs shares at least one "
            "property, so every pair has a delta", pairs,
        )
        return 0
    share = 100.0 * len(gaps) / pairs if pairs else 0.0
    _logger.warning(
        "Pair deltas: %d of %d matched pairs (%.1f%%) share no property at all, "
        "so no delta exists for them in any property. They are structurally "
        "matched pairs with nothing measured in common. Example: %s / %s",
        len(gaps), pairs, share, gaps.iloc[0]["start_id"], gaps.iloc[0]["end_id"],
    )
    return len(gaps)


def report_statistic_delta_agreement(mmpdb, rel_tol: float = 1e-9) -> dict:
    """Check each rule statistic against the deltas it was computed over.

    ``mmpdb index`` computes ``rule_environment_statistics`` from the same
    measurements these deltas come from, so for a statistic with ``count = n``
    the mean of the corresponding deltas must equal its ``avg``. Neither side is
    derived from the other here -- the statistics are not recomputed and the
    deltas are not read off the statistics -- so the agreement is evidence that
    both describe the same data, and a disagreement is a finding rather than
    something to reconcile silently.

    The comparison is in mmpdb's own direction (compound1 to compound2, the
    rule's from-fragment to its to-fragment), which is the direction mmpdb
    computed in. The exported relationship runs in the lexicographic direction
    instead, so a check against the graph must re-sign each delta; README.rst
    carries that query.

    Returns the counts, and never raises: a mismatch is reported, not acted on.
    """
    frame = mmpdb.make_query(STATISTIC_AGREEMENT_QUERY)
    if frame.empty:
        _logger.info("Pair deltas: no rule statistics to check against")
        return {"statistics": 0, "disagreeing": 0, "count_mismatches": 0,
                "mean_mismatches": 0, "missing": 0, "max_difference": 0.0}

    missing = int(frame["delta_count"].isna().sum())
    present = frame[frame["delta_count"].notna()]
    count_mask = present["delta_count"] != present["stat_count"]
    difference = (present["delta_mean"] - present["stat_avg"]).abs()
    tolerance = present["stat_avg"].abs().clip(lower=1.0) * rel_tol
    mean_mask = difference > tolerance
    count_mismatches = int(count_mask.sum())
    mean_mismatches = int(mean_mask.sum())
    max_difference = float(difference.max()) if len(difference) else 0.0
    # The union, not the sum: one statistic can differ in both count and mean,
    # and adding the two categories counted it twice -- "2 of 1 rule statistics
    # do not agree" for a single row. The categories are still reported, in the
    # parenthetical, where overlapping is what they mean.
    disagreeing = int((count_mask | mean_mask).sum()) + missing

    result = {
        "statistics": len(frame),
        "disagreeing": disagreeing,
        "count_mismatches": count_mismatches,
        "mean_mismatches": mean_mismatches,
        "missing": missing,
        "max_difference": max_difference,
    }
    if disagreeing:
        _logger.warning(
            "Pair deltas: %d of %d rule statistics do not agree with the deltas "
            "they were computed over (%d differ in count, %d in mean -- a "
            "statistic can do both -- and %d have no deltas at all; largest "
            "difference %g). They come from the same measurements, so this is a "
            "finding and not a rounding artefact.",
            disagreeing, len(frame),
            count_mismatches, mean_mismatches, missing, max_difference,
        )
    else:
        _logger.info(
            "Pair deltas: all %d rule statistics agree with the deltas they were "
            "computed over -- same count, and the mean of the deltas equals avg "
            "to within %g relative (largest difference %g)",
            len(frame), rel_tol, max_difference,
        )
    return result


class UnresolvableConstant(ValueError):
    """A ``pair`` row names a constant the database does not hold.

    ``MEASURED_PAIR`` is keyed on the constant, so such a row can be neither
    exported nor written: the inner join drops it silently and a ``LEFT JOIN``
    would write a null merge key. Raised before the export rather than after,
    because the row is gone before any batch reaches the loader -- which is why
    the loader's own count cannot catch this one.
    """


def require_resolvable_constants(mmpdb) -> None:
    """Raise unless every ``pair`` row resolves to a constant.

    ``pair.constant_id`` is the one of the four columns mmpdb leaves nullable,
    and a dangling id is possible besides, so an inner join on
    ``constant_smiles`` can drop rows. Nothing downstream would show it:
    ``IS_MMP_OF``'s ``context_count`` is computed from ``pair`` alone and would
    still count the missing context, so the graph would claim more contexts than
    it holds -- and the documented cross-check, ``count(MEASURED_PAIR)`` equal to
    ``sum(IS_MMP_OF.context_count)``, would quietly stop holding.

    A constant that resolves but whose ``smiles`` is NULL is refused for the
    same reason and by the same query: mmpdb's schema allows it, ``smiles``
    being nullable, and it would put a null in MEASURED_PAIR's merge key and
    ask for a ``Constant`` node keyed on nothing.

    No such row appears in a database built by ``mmpdb index`` from this
    pipeline's own fragmentation; this guards the schema's allowance, not an
    observed case.
    """
    gaps = mmpdb.make_query(CONSTANT_GAP_QUERY)
    if gaps.empty:
        _logger.info(
            "Matched pairs: every pair row resolves to a constant with a "
            "SMILES, so none is dropped from the MEASURED_PAIR or HAS_CONSTANT "
            "export"
        )
        return
    first = gaps.iloc[0]
    unheld = int((gaps["resolves"] == 0).sum()) if "resolves" in gaps else len(gaps)
    blank = len(gaps) - unheld
    # pandas reads the column as numpy int64 where no row is null, and repr of
    # one is "np.int64(2)" -- not what a reader fixing the database wants.
    named = first["constant_id"]
    named = None if pd.isna(named) else int(named)
    raise UnresolvableConstant(
        f"{len(gaps)} pair row(s) name a constant this database cannot give a "
        f"SMILES for ({unheld} naming no constant_smiles row, {blank} naming "
        f"one whose smiles is NULL), so they cannot be exported as "
        f"MEASURED_PAIR, which is keyed on the constant, or as HAS_CONSTANT, "
        f"whose end node is keyed on the SMILES. First: pair id "
        f"{first['pair_id']} "
        f"({first['compound1']} -> {first['compound2']}) names constant_id "
        f"{named!r}. Pair ids: "
        f"{', '.join(str(i) for i in gaps['pair_id'].head(20))}"
        f"{' ...' if len(gaps) > 20 else ''}. "
        f"IS_MMP_OF would still count these contexts, so the graph would claim "
        f"more than it holds. Rebuild the mmpdb file with mmpdb index."
    )


class DuplicateMeasurement(ValueError):
    """A compound holds more than one value for one property.

    ``HAS_PROPERTY`` is keyed on the compound, the property and the build's
    document set, so two such rows reach the same ``MERGE`` and the second
    ``SET`` replaces the first value in place. The loader cannot catch it: it
    counts the input rows whose endpoints matched, and both rows match, so the
    load reports itself complete while the graph holds one number.

    The same row breaks ``PROPERTY_DELTA``, which is why the check guards that
    export as well: every delta is computed from one value of each compound, so
    a pair whose compounds hold 2.5 and 4.5 against the other's 3.5 exports both
    -1.0 and +1.0 for one (pair, property, document set) and keeps whichever
    lands last.

    Raised before the export, like :class:`UnresolvableConstant`, because
    choosing between the two values is a decision about the data and not one
    this pipeline can make. Where a mean is wanted, that is what
    :func:`write_properties_file` already computes before ``mmpdb index`` is
    run; where the rows disagree because they came from different documents,
    the documents should be built separately so each value carries its own
    ``document_key``.
    """


def require_unique_measurements(mmpdb) -> None:
    """Raise unless each compound holds one value per property.

    mmpdb's schema indexes ``(compound_id, property_name_id)`` but does not make
    it unique, so a database loaded by other means -- ``mmpdb loadprops`` run
    twice over overlapping files, for instance -- can hold two rows for one key.
    This pipeline's own properties file cannot produce one: it is pivoted to a
    single value per (compound, property) before ``mmpdb index`` sees it. The
    CHEMBL3301361 build holds 19,284 rows and 19,284 distinct keys.
    """
    duplicates = mmpdb.make_query(DUPLICATE_PROPERTY_QUERY)
    if duplicates.empty:
        _logger.info(
            "Compound properties: every compound holds at most one value per "
            "property, so no measurement or delta can overwrite another"
        )
        return
    first = duplicates.iloc[0]
    named = ", ".join(
        f"{row.public_id}/{row.property_name} ({row.rows_held} rows)"
        for row in duplicates.head(20).itertuples()
    )
    raise DuplicateMeasurement(
        f"{len(duplicates)} (compound, property) pair(s) hold more than one "
        f"compound_property row, so one value would silently replace another in "
        f"the HAS_PROPERTY export, which is keyed on the compound, the property "
        f"and the document set. First: compound {first['public_id']} "
        f"(compound_id {first['compound_id']}) holds {first['rows_held']} rows "
        f"for {first['property_name']!r} (property_name_id "
        f"{first['property_name_id']}), from {first['lowest_value']} to "
        f"{first['highest_value']}. Affected: {named}"
        f"{' ...' if len(duplicates) > 20 else ''}. Resolve the duplicates in "
        f"the database -- this pipeline's own properties file holds one value "
        f"per compound and property, so rebuild with create_graph, or build the "
        f"documents separately so each value carries its own document_key."
    )


#: Columns below this many distinct values, as a fraction of their length, are
#: worth interning. An identifier column is nearly all distinct and interning
#: it would cost a dictionary lookup per row for nothing.
_SHARE_STRINGS_BELOW = 0.2


def share_repeated_strings(frame: pd.DataFrame) -> pd.DataFrame:
    """Make a frame's repeated strings share one object each.

    A database driver builds a fresh :class:`str` for every cell, so a column
    holding one of a few thousand environment SMARTS across millions of rows
    holds millions of separate copies of the same few thousand strings. On a
    rule-statistics export that is most of the process's memory: the SMARTS
    average 203 characters and the pseudo-SMILES 77, and at ~49 bytes of
    object overhead each the copies cost more than every other frame together.

    Interning replaces them with one shared object per distinct value. The
    values, the dtype and the column order are unchanged -- only object
    identity is -- so nothing downstream can tell the difference except by
    ``is``, and nothing does. It also makes the loader's row dicts cheap,
    since those hold references rather than copies.

    Columns whose values are mostly distinct are left alone; see
    :data:`_SHARE_STRINGS_BELOW`.
    """
    if frame.empty:
        return frame
    for column in frame.columns:
        if frame[column].dtype != object:
            continue
        values = frame[column]
        # nunique on a long object column is itself expensive, so judge from a
        # sample: a column of identifiers shows as nearly all distinct in any
        # sample, and a column of a few thousand repeated SMARTS does not.
        sample = values.iloc[: min(len(values), 20_000)]
        if sample.nunique(dropna=False) > _SHARE_STRINGS_BELOW * len(sample):
            continue
        pool: dict[str, str] = {}

        def intern(value, pool=pool):
            if not isinstance(value, str):
                return value
            shared = pool.get(value)
            if shared is None:
                pool[value] = shared = sys.intern(value)
            return shared

        frame[column] = values.map(intern)
    return frame


def export_graph_elements(
    mmpdb_file: Path,
    settings: Settings | None = None,
    spec: tuple[dict, ...] = NODE_EDGE_SPEC,
    write_csv: bool = False,
    documents: provenance.BuildDocuments | None = None,
    censored: censoring.CensoredMeasurements | None = None,
    build_endpoints: endpoints.BuildEndpoints | None = None,
    endpoint_evidence: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Run every export query against the mmpdb database.

    Returns a mapping of query name -> DataFrame. CSVs are written only when
    ``write_csv`` is set; the Neo4j loader consumes the DataFrames directly.

    ``documents`` carries the run's ChEMBL document provenance. It is attached
    before the CSVs are written, so the CSVs and the Neo4j load hold the same
    elements. Left out, the export is exactly what mmpdb holds and carries no
    provenance.

    ``censored`` carries the measurements the exact-value policy excluded
    before indexing. Given, the censoring report is written beside the scaling
    report and the loss is logged per property; left out, no report is written
    and any report already in the working directory is removed, because a
    report of no censoring and a report made without the record are not the
    same statement, and an earlier export's figures must not pass for this
    one's. See :mod:`mmp_kg.utils.censoring`.

    ``build_endpoints`` carries what each property column measures, and
    ``endpoint_evidence`` what the comparison of any two columns sharing an
    endpoint found. Given, the endpoint fields are attached and the pooling
    report is written beside the other two; left out, the export carries no
    endpoint fields and any earlier report is removed, on the same terms as the
    censoring report. See :mod:`mmp_kg.utils.endpoints`.
    """
    settings = settings or get_settings()
    mmpdb = get_dbase("mmpdb", db_path=mmpdb_file)
    frames: dict[str, pd.DataFrame] = {}

    for item in spec:
        query = item["query"]
        _logger.info("Exporting %s ...", query)
        df = mmpdb.make_query(query)
        # Statistics and measurements carry the written property name, which
        # encodes the scale; splitting it here means the graph can be filtered
        # on ``scale`` instead of matching suffixes in Cypher. ``scale_column``
        # says which column holds the name where it is not ``property_name``:
        # the Property nodes carry it as their key, ``name``.
        df = property_scaling.annotate_property_scale(
            df, item.get("scale_column", "property_name")
        )
        frames[query] = share_repeated_strings(df)

    if PARENT_EDGE_QUERY in frames:
        report_environment_parent_gaps(mmpdb)

    if (MEASURED_PAIR_QUERY in frames or CONSTANT_EDGE_QUERY in frames
            or CONSTANT_NODE_QUERY in frames):
        require_resolvable_constants(mmpdb)

    # Before the reports, and before any CSV is written: neither a measurement
    # nor a delta computed from an ambiguous value can be reconciled downstream.
    if PROPERTY_EDGE_QUERY in frames or PAIR_DELTA_QUERY in frames:
        require_unique_measurements(mmpdb)
    if PAIR_DELTA_QUERY in frames:
        report_pairs_without_deltas(mmpdb)
        report_statistic_delta_agreement(mmpdb)
        # ``count`` and ``avg`` above; the other ten statistics here, including
        # the two an analyst filters on. Same terms: nothing is recomputed into
        # the graph, and a disagreement is reported rather than reconciled.
        rule_statistics.report_statistic_distribution_agreement(mmpdb)

    # After the checks that can refuse the export and before the CSVs: a run
    # that is going to be refused should not leave a censoring report behind
    # describing a graph it never wrote. The database is passed as a protected
    # input for the reason the CSV writer passes it.
    if censored is not None:
        report_censoring(mmpdb, censored, settings, protected=(mmpdb_file,))
        attach_censored_edges(mmpdb, frames, censored)
    else:
        discard_censoring_report(settings, protected=(mmpdb_file,))
        # An export with no record writes the frame empty rather than leaving
        # it out, for the reason the provenance frames are written empty: an
        # earlier export's censored relationships sitting beside these CSVs
        # would be read as this export's.
        frames[censored_edges.CENSORED_EDGE_QUERY] = censored_edges.empty_edge_frame()
        # And its statistics carry the censoring columns as nulls, for the same
        # reason: this export counted nothing, so it asserts nothing, and an
        # earlier build's counts must not stay attached to statistics this one
        # recomputed.
        censored_edges.clear_counts(frames.get("get_fragment_fragment_edges"))

    if documents is not None:
        provenance.attach(frames, documents)

    # After the provenance, because the Property frame has to carry
    # ``base_property`` before the endpoint fields can be matched to it, and
    # the two annotations are independent. Before the CSVs, so the CSVs and the
    # Neo4j load hold the same elements.
    if build_endpoints is not None:
        endpoints.attach(frames, build_endpoints, endpoint_evidence)
        report_endpoints(
            build_endpoints, endpoint_evidence, settings, protected=(mmpdb_file,)
        )
    else:
        # The frames themselves are not written empty into the export, as the
        # censored ones are: an export without endpoints is exactly what mmpdb
        # holds, which is the contract the provenance frames keep too. The
        # empty CSVs are written below, where a stale file on disk is the
        # hazard.
        discard_endpoint_report(settings, protected=(mmpdb_file,))

    if write_csv:
        # Any provenance frame this export did not produce is written empty
        # rather than skipped. Skipping it would leave an earlier attributed
        # export's CSV in place beside this export's graph CSVs, so a reader
        # of the directory would associate this graph with documents it was
        # never attributed to. Covers both an export without ``documents``
        # and one whose documents turned out to be empty.
        outputs = {
            **provenance.empty_document_frames(),
            **endpoints.empty_endpoint_frames(),
            **frames,
        }
        for query, df in outputs.items():
            # The database being read is passed as a protected input: by now
            # it exists, so filesystem identity catches a CSV path that names
            # it under another spelling, which an up-front check cannot do
            # while neither file exists yet.
            target = guard_output_path(
                settings.ensure_temp_dir() / f"{query}.csv", settings,
                extra=(mmpdb_file,),
            )
            atomic_write(target, lambda path, frame=df: frame.to_csv(path, index=False))
            _logger.info("  wrote %s (%d rows)", target, len(df))
    return frames
