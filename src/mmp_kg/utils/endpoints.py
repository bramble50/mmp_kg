"""What each property column actually measures, and whether two may be pooled.

A property column's name is built from ``assay_id``, ``standard_type``,
``standard_units`` and ``assay_organism`` together
(:mod:`mmp_kg.connectors.chembl_sql`), and an assay belongs to exactly one
ChEMBL document. ``3301370_CL_mL.min-1.g-1_Homo_sapiens`` is therefore unique to
one assay in one document, which is what keeps two documents' calibrations
separable -- and also what stopped the graph from being asked a question as
ordinary as "every human liver microsome clearance delta". The endpoint was in
the column name as a substring and nowhere else.

This module puts the decomposition in the graph as data: an :data:`ENDPOINT_LABEL`
node per distinct ``(standard_type, standard_units, assay_organism)``, a
``MEASURES`` relationship from each ``Property`` to it, and
:data:`ENDPOINT_KEY` beside ``property_name`` on the measurements, the deltas and
the rule statistics so a query can filter without matching substrings.

What this is not
================

**It is not pooling.** Nothing is merged, averaged or renamed. The per-assay
property column stays exactly as it was and stays the identity of every
measurement, delta and statistic: :data:`ENDPOINT_KEY` is never part of a merge
key, and a build that loaded before this module existed gains the endpoint
fields without a single value changing. Two assays measuring one endpoint remain
two columns and two sets of statistics.

That is the point of it. A model can treat each column as its own task and
ignore the endpoint entirely, or treat the endpoint as the task and the column
as a calibration covariate, and the same graph supports both -- which is what
makes the two comparable on one dataset. Merging the columns would decide the
question by throwing away the losing option.

**It does not claim two assays agree.** Whether they may be pooled is a
question about data, so this module answers it with data:
:func:`comparability` reports, for every pair of columns sharing an endpoint,
how many compounds the two have in common and how well they agree on them. A
pair with no compounds in common is reported too, with ``verdict``
``no_overlap``, because across ChEMBL that is the usual case and "there is no
evidence for pooling these two" is the finding that matters most. The verdicts
are recorded, never acted on.

What the key does not separate
==============================

An endpoint is ``(standard_type, standard_units, assay_organism)`` and nothing
else, so it does **not** separate potency assays by target. An ``IC50`` in nM
against human is one endpoint whether it was measured against a kinase or a
protease. Potency is target-specific in a way that logD and clearance are not,
so two such columns have no reason to agree and a poor ``COMPARABLE_WITH``
verdict between them says nothing about whether ADME assays may be pooled.

Measured on a five-document build of ChEMBL assay types ``A``, ``P``, ``B`` and
``F``, every pair with enough overlap to compare was a potency pair, and five of
the six disagreed (Pearson *r* from -0.49 to 0.28). That is the expected result
for assays against different targets, not evidence about pooling.

The target is therefore not in the key and is not claimed to be. It *is*
carried beside it -- :data:`TARGET_CHEMBL_ID` on each ``Property`` and
:data:`TARGET_CHEMBL_IDS` on each ``Endpoint`` -- so which endpoints pool assays
against different targets is a question the graph answers rather than one a
reader has to infer. :data:`ASSAY_TYPE` is carried too, and is the cheaper
filter when the intent is simply to leave ``B`` and ``F`` out of a grouping
rather than parsing names.

Why the units are a problem
===========================

``standard_units`` is free text. ``Papp`` appears in ChEMBL 37 as
``10^-6 cm/s``, ``10'-6 cm/s``, ``10-6 cm/s`` and ``nm/s`` -- four endpoint keys
for one endpoint, one of them a different unit. :func:`endpoint_key` normalises
whitespace and case and nothing else, deliberately: deciding that two spellings
mean the same unit is a chemistry judgement, and guessing it here would quietly
pool assays on a typo. The spellings stay distinct and the evidence says what
overlap they have.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from mmp_kg.utils import censoring, property_scaling

_logger = logging.getLogger(__name__)

#: Property naming the endpoint a measurement is of, as one scalar -- the
#: standardised type, units and organism of the assay, with the assay itself
#: left out. Indexable and directly comparable, which the decomposed fields are
#: not when all three are wanted at once.
ENDPOINT_KEY = "endpoint_key"

#: Label of the node one endpoint takes.
ENDPOINT_LABEL = "Endpoint"

#: The decomposed fields, on the ``Endpoint`` node and on each ``Property``.
STANDARD_TYPE = "standard_type"
STANDARD_UNITS = "standard_units"
ASSAY_ORGANISM = "assay_organism"

#: The assay a property column came from, on the ``Property`` node. The column
#: name already begins with it; carrying it as a field of its own means a query
#: can group by assay without parsing the name.
ASSAY_ID = "assay_id"

#: The base property columns a ``COMPARABLE_WITH`` relationship compares, on
#: the relationship itself. The graph holds a ``Property`` node per *scale*, so
#: which node a comparison is attached to depends on which scales the export
#: wrote -- and that differs between builds. These two carry the identity that
#: does not: the pair of columns. See
#: :func:`mmp_kg.utils.neo4j_loader.fold_comparison_scales`, which uses them to
#: keep one comparison per base pair when builds disagree about scales.
BASE_START = "base_start"
BASE_END = "base_end"

#: ChEMBL's assay type, on the ``Property`` node. Carried because the endpoint
#: key does **not** separate potency assays by target -- an ``IC50`` in nM
#: against human is one endpoint whatever protein it was measured against -- so
#: a query that groups columns by endpoint needs a cheap way to leave the
#: potency columns (``B``, ``F``) out of the grouping. See the module docstring
#: on what the key does not do.
ASSAY_TYPE = "assay_type"

#: ChEMBL's target, on the ``Property`` node and -- conditionally -- on the
#: ``Endpoint``. The canonical CHEMBL id rather than the dump's integer ``tid``,
#: for the reason ``canonical_document_ids`` in
#: :mod:`mmp_kg.connectors.chembl_sql` gives for documents -- the integer key is
#: local to one dump, so it identifies nothing between sources.
#:
#: An assay names at most one target, so this is unambiguous on a ``Property``.
#: An ``Endpoint`` pools assays and they need not agree, so see
#: :func:`endpoint_targets` for what it means there.
TARGET_CHEMBL_ID = "target_chembl_id"

#: Every target the assays of one endpoint name, on the ``Endpoint`` node --
#: a list, and an **accumulating** one, see
#: :data:`mmp_kg.utils.neo4j_loader.ACCUMULATING_NODE_PROPERTIES`.
#:
#: A list rather than a scalar because an endpoint pools assays and they need
#: not have been measured against the same thing. Measured on the 23 candidate
#: documents of ChEMBL 37, 24 of 193 endpoints pool assays naming more than one
#: target, and ``ic50|nm|homo sapiens`` alone spans 44 of them. It is not only
#: the potency assays -- 6 of those 24 are wholly ``assay_type`` ``A``.
#:
#: Accumulating because the node is keyed on the endpoint key alone and so is
#: shared by every build measuring it, while the targets belong to the assays.
#: A flat value would let a build naming one target overwrite a build that
#: found two. Empty where no assay names a target, which is the usual case for
#: ADME and physicochemical endpoints -- an empty list, never a null, which
#: would delete what the graph holds.
#:
#: How many there are is ``size(e.target_chembl_ids)`` at read time rather than
#: a stored count, for the reason the assay count is not stored either.
TARGET_CHEMBL_IDS = "target_chembl_ids"

#: Separator between the three fields of :func:`endpoint_key`. Not a character
#: :func:`mmp_kg.utils.property_scaling.sanitise_property_name` leaves in a
#: property name, so an endpoint key cannot be confused with one, and not a
#: character the three fields are allowed to contain -- any that appears in one
#: is replaced before the key is built.
KEY_SEPARATOR = "|"

#: Stands in for a field the assay data does not give. A value rather than an
#: absent property, for the reason
#: :data:`mmp_kg.utils.provenance.UNATTRIBUTED` is one -- a null cell in an
#: export frame is not "unknown" to the write that follows but
#: ``SET n.field = null``, which removes whatever the graph holds. Writing the
#: sentinel says "this build did not know", which is true; writing null would
#: delete an earlier build's answer.
UNKNOWN = "(unknown)"

#: Export frames that carry a property name and therefore take
#: :data:`ENDPOINT_KEY` beside it. The rule statistics are included -- a
#: statistic is computed per (rule environment, property), so the endpoint it
#: belongs to is as well defined for it as for a measurement.
#:
#: ``get_property_nodes`` is not here. It takes the whole decomposition rather
#: than the key alone, being the node the decomposition is *about*.
KEYED_FRAMES: tuple[str, ...] = (
    "get_compound_property_edges",
    "get_compound_property_delta_edges",
    "get_compound_property_delta_bounds",
    "get_fragment_fragment_edges",
    "get_censored_rule_environment_edges",
)

#: How few compounds in common make a comparison not worth reporting a
#: correlation for. Four points can show ``r = 1.0`` by chance often enough to
#: be misleading, and the verdict says so rather than the number pretending to
#: be evidence.
MIN_SHARED_FOR_STATISTICS = 5


def normalise_field(value) -> str:
    """One field of an endpoint key, with its whitespace and case settled.

    Case is folded because ChEMBL spells one organism several ways across
    depositions; whitespace is collapsed for the same reason. Nothing else is
    touched -- see this module's docstring on why the unit spellings are left
    alone.
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return UNKNOWN
    text = " ".join(str(value).split())
    if not text:
        return UNKNOWN
    return text.replace(KEY_SEPARATOR, "/").casefold()


def _target_field(value) -> str:
    """One assay's target, as the ``Property`` node spells it.

    Like :func:`normalise_field` but without case folding, for the reason given
    at :data:`TARGET_CHEMBL_ID` -- this is an identifier.
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return UNKNOWN
    text = " ".join(str(value).split())
    return text.replace(KEY_SEPARATOR, "/") if text else UNKNOWN


def endpoint_targets(columns: Sequence[AssayColumn]) -> list[str]:
    """Every target this build's assays for one endpoint name, sorted.

    The value for :data:`TARGET_CHEMBL_IDS` on the ``Endpoint`` node.

    An endpoint is a pool of assays, and the three fields of its key say nothing
    about what the assays were measured *against*. So, unlike the type, units
    and organism, the target cannot be read off any one of them -- there is no
    representative column, and taking the first would label the endpoint with
    one of its assays' targets and read exactly like an endpoint whose assays
    agree.

    Empty where no assay names a target. Assays that name none contribute
    nothing rather than a sentinel -- an endpoint where one assay names a
    target and another is silent names one target, not one target and an
    unknown.
    """
    return sorted({c.target for c in columns if c.target != UNKNOWN})


def endpoint_key(
    standard_type, standard_units, assay_organism
) -> str:
    """The endpoint three assay fields describe, as one comparable scalar."""
    return KEY_SEPARATOR.join(
        normalise_field(v) for v in (standard_type, standard_units, assay_organism)
    )


@dataclass(frozen=True)
class AssayColumn:
    """One property column, and the assay behind it.

    ``base_property`` is the column name as the properties file and the graph
    spell it -- the written name less any scale suffix -- and is the join
    between this and the export.
    """

    base_property: str
    assay_id: str
    standard_type: str
    standard_units: str
    assay_organism: str
    assay_type: str
    target: str
    endpoint: str

    def as_properties(self) -> dict[str, str]:
        """The fields this column contributes to its ``Property`` node."""
        return {
            ASSAY_ID: self.assay_id,
            STANDARD_TYPE: self.standard_type,
            STANDARD_UNITS: self.standard_units,
            ASSAY_ORGANISM: self.assay_organism,
            ASSAY_TYPE: self.assay_type,
            TARGET_CHEMBL_ID: self.target,
            ENDPOINT_KEY: self.endpoint,
        }


@dataclass(frozen=True)
class BuildEndpoints:
    """What each of one build's property columns measures.

    ``columns`` is keyed on ``base_property``, the name the export carries, so
    attaching needs no parsing of the written names.
    """

    columns: Mapping[str, AssayColumn]

    @classmethod
    def from_assay_data(cls, assay_data: pd.DataFrame | None) -> BuildEndpoints:
        """Decompose every column of the frame ``fetch_assay_data`` returned.

        ``assay_concat`` is the column name before sanitising, which is the
        same value :func:`mmp_kg.utils.mmpdb_utils.write_properties_file` turns
        into the header of the properties file. Passing it through the same
        function is what makes the two agree; deriving the name any other way
        would leave columns unmatched for the ordinary reason that a character
        was replaced.
        """
        required = {"assay_concat", "assay_id", "standard_type",
                    "standard_units", "assay_organism"}
        if assay_data is None or assay_data.empty:
            return cls(columns={})
        missing = required - set(assay_data.columns)
        if missing:
            _logger.warning(
                "The assay data does not carry %s, so property columns cannot "
                "be decomposed into endpoints; the graph will carry no "
                "endpoint fields.", ", ".join(sorted(missing)),
            )
            return cls(columns={})

        columns: dict[str, AssayColumn] = {}
        # ``assay_type`` is read where the frame has it and left as the
        # sentinel where it does not, rather than being required: a caller that
        # built the frame itself, as several tests do, should still get the
        # decomposition it can have.
        optional = {"assay_type", "target_chembl_id"} & set(assay_data.columns)
        wanted = sorted(required | optional)
        seen = assay_data[wanted].drop_duplicates()
        for row in seen.itertuples(index=False):
            name = property_scaling.sanitise_property_name(row.assay_concat)
            if not name:
                continue
            column = AssayColumn(
                base_property=name,
                assay_id=normalise_field(row.assay_id),
                standard_type=normalise_field(row.standard_type),
                standard_units=normalise_field(row.standard_units),
                assay_organism=normalise_field(row.assay_organism),
                assay_type=normalise_field(getattr(row, "assay_type", None)),
                # Case is *not* folded -- a CHEMBL id is an identifier, not a
                # free-text field that depositors spell several ways, and
                # folding it would stop it matching ChEMBL's own spelling.
                target=_target_field(getattr(row, "target_chembl_id", None)),
                endpoint=endpoint_key(
                    row.standard_type, row.standard_units, row.assay_organism
                ),
            )
            # One assay gives one column, so a second row for a column is the
            # same assay again -- unless the dump disagrees with itself, in
            # which case the first spelling is kept and the disagreement said
            # out loud rather than resolved silently.
            if name in columns and columns[name] != column:
                _logger.warning(
                    "Property column %s is described two ways by the assay "
                    "data (%s against %s); keeping the first.",
                    name, columns[name], column,
                )
                continue
            columns[name] = column
        return cls(columns=columns)

    def by_endpoint(self) -> dict[str, list[str]]:
        """Columns grouped by the endpoint they measure, endpoints with one
        included -- an endpoint measured by a single assay is still an
        endpoint, and leaving it out would make the graph's endpoint set depend
        on how many assays happened to be loaded."""
        grouped: dict[str, list[str]] = {}
        for name, column in sorted(self.columns.items()):
            grouped.setdefault(column.endpoint, []).append(name)
        return grouped

    def shared_endpoints(self) -> dict[str, list[str]]:
        """Only the endpoints more than one column of this build measures."""
        return {
            endpoint: names
            for endpoint, names in self.by_endpoint().items()
            if len(names) > 1
        }


def _exact_values(retained: pd.DataFrame | None) -> pd.DataFrame:
    """One value per (column, compound) from the build's retained measurements.

    ``retained`` is :attr:`mmp_kg.utils.censoring.CensoredMeasurements.exact`,
    the rows the build's own exact-value policy kept -- which is the point.
    Re-deriving the policy here got it wrong in three ways at once: it dropped
    only ``<`` and ``>``, keeping the ``~`` and ``!=`` rows that
    ``write_properties_file`` excludes; it compared the relation without
    stripping whitespace, so ``" < "`` passed; and it ignored
    ``require_exact_relation`` entirely. Each inflated ``n_shared`` with
    measurements the graph does not hold, and a verdict of ``measured`` on
    numbers the build never used is worse than no verdict.

    Replicates are averaged, as ``write_properties_file`` averages them, so the
    comparison is of the values the build actually indexed.
    """
    columns = ["base_property", "molregno", "value"]
    if retained is None or retained.empty:
        return pd.DataFrame(columns=columns)
    wanted = {censoring.COMPOUND, censoring.BASE_PROPERTY, censoring.VALUE}
    if not wanted <= set(retained.columns):
        missing = ", ".join(sorted(wanted - set(retained.columns)))
        if "assay_concat" in retained.columns:
            # Raw assay data, not the retained measurements. Loud rather than
            # quiet: a second copy of the exact-value policy here is what put
            # '~', '!=' and a padded ' < ' into the evidence as exact values,
            # and a correlation drawn through measurements the build excluded
            # is worse than no correlation at all.
            raise ValueError(
                "comparability() was given raw assay data (missing "
                f"{missing}). Pass CensoredMeasurements.exact, so the "
                "comparison uses the measurements this build kept."
            )
        _logger.warning(
            "The retained-measurement frame is missing %s, so no pair of "
            "columns can be compared.", missing,
        )
        return pd.DataFrame(columns=columns)

    rows = pd.DataFrame({
        "base_property": retained[censoring.BASE_PROPERTY].astype(str),
        "molregno": retained[censoring.COMPOUND].astype(str),
        "value": pd.to_numeric(retained[censoring.VALUE], errors="coerce"),
    }).dropna(subset=["value"])
    if rows.empty:
        return pd.DataFrame(columns=columns)
    return rows.groupby(["base_property", "molregno"], as_index=False)["value"].mean()


def comparability(
    retained: pd.DataFrame | None, endpoints: BuildEndpoints
) -> pd.DataFrame:
    """The evidence for or against pooling each pair of columns in an endpoint.

    One row per unordered pair of property columns measuring the same endpoint,
    **including pairs with no compounds in common**. Those are the ones worth
    recording: across ChEMBL 37 most pairs of assays sharing an endpoint share
    no compounds at all, so a report of only the comparable pairs would read as
    though pooling were generally supported.

    ``verdict`` is one of ``no_overlap``, ``too_few_shared`` or ``measured``.
    It says what kind of evidence there is, never what to do with it.

    ``retained`` is
    :attr:`mmp_kg.utils.censoring.CensoredMeasurements.exact` -- the
    measurements this build kept, not the raw assay data. Drawing a
    correlation through a measurement the build excluded would describe
    numbers the graph does not hold.
    """
    pairs = endpoints.shared_endpoints()
    columns = ["start_id", "end_id", ENDPOINT_KEY, "n_shared", "verdict",
               "pearson_r", "spearman_rho", "mean_difference",
               "sd_difference", "median_abs_difference"]
    if not pairs:
        return pd.DataFrame(columns=columns)

    values = _exact_values(retained)
    per_column = {
        name: group.set_index("molregno")["value"]
        for name, group in values.groupby("base_property")
    }

    rows = []
    for endpoint, names in pairs.items():
        for left, right in itertools.combinations(names, 2):
            a = per_column.get(left, pd.Series(dtype=float))
            b = per_column.get(right, pd.Series(dtype=float))
            shared = a.index.intersection(b.index)
            row = {
                "start_id": left, "end_id": right, ENDPOINT_KEY: endpoint,
                "n_shared": len(shared),
            }
            if len(shared) == 0:
                row["verdict"] = "no_overlap"
            elif len(shared) < MIN_SHARED_FOR_STATISTICS:
                row["verdict"] = "too_few_shared"
            else:
                row["verdict"] = "measured"
                row.update(_statistics(a.loc[shared], b.loc[shared]))
            rows.append(row)

    frame = pd.DataFrame(rows)
    # Every statistic column is present whatever the verdicts were, and filled
    # with the sentinel rather than left null: a null cell removes a stored
    # property, so a rerun whose pairs stopped overlapping would silently strip
    # the figures off relationships written by an earlier one.
    for column in columns:
        if column not in frame.columns:
            frame[column] = UNKNOWN
    return frame[columns].fillna(UNKNOWN)


def evidence_for(
    censored: censoring.CensoredMeasurements, endpoints: BuildEndpoints
) -> pd.DataFrame:
    """The pooling evidence for a build, from its censoring record.

    The one place that decides which measurements the comparison may draw on.
    It is a function rather than two lines in
    :func:`mmp_kg.create_graph.build_graph` so that the decision is tested
    where it is made: ``censored.exact`` is the build's retained rows, and
    reaching past it to the raw assay data is the fault this exists to prevent.
    """
    return comparability(censored.exact, endpoints)


def _statistics(left: pd.Series, right: pd.Series) -> dict[str, float]:
    """How well two assays agree on the compounds they share."""
    difference = left - right
    out = {
        "mean_difference": float(difference.mean()),
        "sd_difference": float(difference.std(ddof=1))
        if len(difference) > 1 else 0.0,
        "median_abs_difference": float(difference.abs().median()),
    }
    for name, method in (("pearson_r", "pearson"), ("spearman_rho", "spearman")):
        value = left.corr(right, method=method)
        # A column with no spread has no correlation with anything, and pandas
        # says so with NaN. Recorded as the sentinel for the reason every other
        # absent figure is.
        out[name] = float(value) if value is not None and not math.isnan(value) \
            else UNKNOWN
    return out


def annotate_endpoint(frame: pd.DataFrame, endpoints: BuildEndpoints) -> None:
    """Resolve endpoint keys for a frame or one batch of its rows."""
    if endpoints.columns and not frame.empty and "base_property" in frame:
        frame[ENDPOINT_KEY] = [
            endpoints.columns[base].endpoint if base in endpoints.columns
            else UNKNOWN
            for base in frame["base_property"]
        ]


def attach(
    frames: dict[str, pd.DataFrame],
    endpoints: BuildEndpoints,
    evidence: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Add the endpoint decomposition to an export, in place, and return it.

    Adds the ``Endpoint`` nodes, a ``MEASURES`` relationship from each
    ``Property`` to the endpoint it measures, the decomposed fields on the
    ``Property`` nodes themselves, :data:`ENDPOINT_KEY` on every frame in
    :data:`KEYED_FRAMES`, and -- where ``evidence`` is given -- a
    ``COMPARABLE_WITH`` relationship between each pair of columns sharing an
    endpoint, carrying what :func:`comparability` measured.

    **No merge key changes.** The per-assay property name stays the identity of
    every measurement, delta and statistic, so this is additive on a graph that
    already holds a build: the fields appear and nothing is merged.
    """
    if not endpoints.columns:
        _logger.warning(
            "No property columns could be decomposed for this build; the "
            "graph will carry no endpoint fields."
        )
        return frames

    grouped = endpoints.by_endpoint()
    endpoint_rows = []
    for endpoint, names in sorted(grouped.items()):
        # The first column represents the endpoint for the three fields that
        # *are* the key -- every column under it agrees on those by
        # construction. The target is not one of them, so it is resolved over
        # all of them: see :func:`endpoint_targets`.
        endpoint_rows.append({
            ENDPOINT_KEY: endpoint,
            STANDARD_TYPE: endpoints.columns[names[0]].standard_type,
            STANDARD_UNITS: endpoints.columns[names[0]].standard_units,
            ASSAY_ORGANISM: endpoints.columns[names[0]].assay_organism,
            TARGET_CHEMBL_IDS: endpoint_targets(
                [endpoints.columns[name] for name in names]
            ),
        })
    frames["get_endpoint_nodes"] = pd.DataFrame(
        endpoint_rows,
        columns=[ENDPOINT_KEY, STANDARD_TYPE, STANDARD_UNITS, ASSAY_ORGANISM,
                 TARGET_CHEMBL_IDS],
    )

    properties = frames.get("get_property_nodes")
    if properties is not None and not properties.empty:
        _annotate_properties(properties, endpoints)
        frames["get_property_endpoint_edges"] = pd.DataFrame(
            [
                {"start_id": name, "end_id": endpoints.columns[base].endpoint}
                for name, base in zip(
                    properties["name"], properties["base_property"], strict=True
                )
                if base in endpoints.columns
            ],
            columns=["start_id", "end_id"],
        )

    for name in KEYED_FRAMES:
        if name in frames:
            annotate_endpoint(frames[name], endpoints)

    if evidence is not None and not evidence.empty:
        frames["get_property_comparability_edges"] = _resolved_comparability(
            evidence, frames.get("get_property_nodes")
        )

    _logger.info(
        "Attached %d endpoint(s) over %d property column(s); %d endpoint(s) "
        "are measured by more than one assay",
        len(grouped), len(endpoints.columns), len(endpoints.shared_endpoints()),
    )
    return frames


def _representatives(properties: pd.DataFrame | None) -> dict[str, str]:
    """One exported ``Property`` node name per base property column.

    The evidence names columns by their base property, but the graph holds a
    node per *scale* -- ``<base>``, ``<base>__log``, ``<base>__z`` -- and which
    of those exist is a build setting. A column can also have no node at all:
    one whose every measurement was censored is dropped before
    ``write_properties_file`` pivots the data, so it never becomes a property.

    Picking the first scale this export actually wrote, in the order the scales
    are written, keeps the choice deterministic across runs.
    """
    if properties is None or properties.empty:
        return {}
    if not {"name", "base_property"} <= set(properties.columns):
        return {}
    out: dict[str, str] = {}
    for base, group in properties.groupby("base_property", sort=True):
        names = sorted(str(name) for name in group["name"])
        # The unsuffixed name is the raw scale and the natural representative;
        # sorted order puts it first anyway, since a suffix only lengthens it.
        out[str(base)] = names[0]
    return out


def _resolved_comparability(
    evidence: pd.DataFrame, properties: pd.DataFrame | None
) -> pd.DataFrame:
    """The evidence as graph rows, pointing at nodes this export wrote.

    A ``COMPARABLE_WITH`` row naming a column with no ``Property`` node has no
    endpoints to attach to. The loader is right to refuse it --
    ``RowsNotWritten`` after earlier elements have already been committed -- and
    worse, a graph holding an earlier build could silently attach it to a stale
    node of the same name, which would state a comparison this build did not
    make. Those rows are dropped from the graph and kept in the report, where
    naming a column that was not exported is a true statement about the build.
    """
    representatives = _representatives(properties)
    start = evidence["start_id"].map(representatives)
    end = evidence["end_id"].map(representatives)
    keep = start.notna() & end.notna()
    if not keep.all():
        dropped = sorted(
            set(evidence.loc[~keep, "start_id"]).union(
                evidence.loc[~keep, "end_id"]
            )
            - set(representatives)
        )
        _logger.warning(
            "%d comparability row(s) name a property column this export did "
            "not write, so they are in the report but not in the graph: %s. A "
            "column whose every measurement was censored has no Property node "
            "to attach to.",
            int((~keep).sum()), ", ".join(dropped),
        )
    out = evidence.loc[keep].copy()
    # The base pair, kept beside the resolved endpoints rather than thrown away
    # with them: it is the one identity of a comparison that does not move when
    # a build writes a different set of scales.
    out[BASE_START] = evidence.loc[keep, "start_id"]
    out[BASE_END] = evidence.loc[keep, "end_id"]
    out["start_id"] = start.loc[keep]
    out["end_id"] = end.loc[keep]
    return out.reset_index(drop=True)


def _annotate_properties(
    properties: pd.DataFrame, endpoints: BuildEndpoints
) -> None:
    """Put each column's assay fields on its ``Property`` node, in place."""
    if "base_property" not in properties.columns:
        _logger.warning(
            "The Property frame carries no base_property column, so the "
            "endpoint fields cannot be matched to it."
        )
        return
    unmatched = sorted(
        {
            str(base) for base in properties["base_property"]
            if base not in endpoints.columns
        }
    )
    if unmatched:
        # Not an error. A --skip-mmpdb reuse can export a database holding
        # columns this run's assay data does not describe, and the sentinel is
        # the true statement about them.
        _logger.warning(
            "%d property column(s) are in the export but not in this build's "
            "assay data, so their endpoint fields are %r: %s",
            len(unmatched), UNKNOWN, ", ".join(unmatched[:5]),
        )
    for field, default in (
        (ASSAY_ID, UNKNOWN), (STANDARD_TYPE, UNKNOWN),
        (STANDARD_UNITS, UNKNOWN), (ASSAY_ORGANISM, UNKNOWN),
        (ASSAY_TYPE, UNKNOWN), (TARGET_CHEMBL_ID, UNKNOWN),
        (ENDPOINT_KEY, UNKNOWN),
    ):
        properties[field] = [
            endpoints.columns[base].as_properties()[field]
            if base in endpoints.columns else default
            for base in properties["base_property"]
        ]


#: The export queries :func:`attach` adds, each with the columns it gives them.
#: Written empty rather than left out by an export that decomposed nothing, for
#: the reason :func:`mmp_kg.utils.provenance.empty_document_frames` gives -- an
#: earlier export's CSVs sitting beside this one's would be read as this one's.
ENDPOINT_FRAME_COLUMNS: dict[str, tuple[str, ...]] = {
    "get_endpoint_nodes": (
        ENDPOINT_KEY, STANDARD_TYPE, STANDARD_UNITS, ASSAY_ORGANISM,
        TARGET_CHEMBL_IDS,
    ),
    "get_property_endpoint_edges": ("start_id", "end_id"),
    "get_property_comparability_edges": (
        "start_id", "end_id", BASE_START, BASE_END, ENDPOINT_KEY, "n_shared",
        "verdict", "pearson_r", "spearman_rho", "mean_difference",
        "sd_difference", "median_abs_difference",
    ),
}


def empty_endpoint_frames() -> dict[str, pd.DataFrame]:
    """The endpoint frames of an export that decomposed nothing."""
    return {
        name: pd.DataFrame(columns=list(columns))
        for name, columns in ENDPOINT_FRAME_COLUMNS.items()
    }


def report_payload(
    endpoints: BuildEndpoints, evidence: pd.DataFrame | None
) -> dict:
    """The pooling report, as JSON-ready data.

    Written whatever the figures are. A build whose assays share no endpoint at
    all is the common case for a single document and is itself the answer to
    "may these be pooled?", so it is stated rather than left to an absent file.
    """
    shared = endpoints.shared_endpoints()
    rows = [] if evidence is None else evidence.to_dict("records")
    verdicts: dict[str, int] = {}
    for row in rows:
        verdicts[str(row.get("verdict"))] = verdicts.get(str(row.get("verdict")), 0) + 1
    return {
        "columns": {
            name: column.as_properties()
            for name, column in sorted(endpoints.columns.items())
        },
        "endpoints": {
            endpoint: names for endpoint, names in sorted(
                endpoints.by_endpoint().items()
            )
        },
        "endpoints_with_several_assays": {
            endpoint: names for endpoint, names in sorted(shared.items())
        },
        # The per-build view of the targets, which the graph deliberately no
        # longer holds: its list accumulates across builds, so "the assays of
        # this endpoint, in this build, disagreed" is a statement only a report
        # describing one build can make. The pairs under these endpoints are
        # the ones whose disagreement has an explanation other than
        # calibration.
        "endpoints_with_several_targets": {
            endpoint: endpoint_targets(
                [endpoints.columns[name] for name in names]
            )
            for endpoint, names in sorted(endpoints.by_endpoint().items())
            if len(endpoint_targets(
                [endpoints.columns[name] for name in names]
            )) > 1
        },
        "candidate_pairs": len(rows),
        "verdicts": verdicts,
        "evidence": rows,
        "note": (
            "One row per unordered pair of property columns measuring the same "
            "endpoint, pairs with no shared compounds included. A verdict says "
            "what kind of evidence there is, not what to do with it: nothing "
            "here pools anything, and the per-assay property columns are "
            "unchanged. Correlations are over the compounds the two assays "
            "share, on exact measurements only -- a bounded value is not a "
            f"number -- and are omitted below {MIN_SHARED_FOR_STATISTICS} "
            "shared compounds. Where an endpoint appears under "
            "endpoints_with_several_targets, its assays were not measured "
            "against the same thing, so a disagreement between them is not "
            "evidence about calibration."
        ),
    }


def merge_keys_unchanged(spec: Sequence[Mapping]) -> bool:
    """Whether any element's merge key mentions the endpoint.

    Here so a test can assert the central promise of this module rather than
    trusting a comment: the endpoint is carried beside the per-assay key, never
    as part of an identity. If this ever returns ``False``, two assays'
    statistics will merge into one relationship.
    """
    return not any(
        ENDPOINT_KEY in tuple(item.get("merge_keys", ())) for item in spec
    )
