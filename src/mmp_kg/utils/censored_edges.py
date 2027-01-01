"""The pairs censoring cost, as relationships rather than as an absence.

:mod:`mmp_kg.utils.censoring` counts what the detection limits cost and writes
it beside the build. The count answers a question about a *property*; it cannot
answer one about a transformation, and a transformation is what an analyst --
or a model -- asks about.

The absence this module fills
=============================

``mmpdb index`` computes a ``rule_environment_statistics`` row only where at
least one pair of the rule environment has a value for the property on both
sides, and ``get_fragment_fragment_edges`` exports one relationship per
statistics row. So a transformation whose every candidate pair was blocked by
censoring has **no relationship for that property at all**, and a query cannot
tell it apart from a transformation nobody ever had data for. On the
CHEMBL3301361 build, for human liver microsome clearance, that is 9,802 of the
10,237 rule environments censoring touched.

So the loss is surfaced twice, in the two places it falls.

**On the statistics that exist.** Every ``MMP_RULE_ENVIRONMENT`` relationship
gains ``censored_pairs`` and its three direction counts, nought included, so a
reader can put what was measured beside what was lost on one relationship: the
worked example reads ``count = 3, censored_pairs = 11``. ``avg`` and
``p_value`` are untouched -- they are what mmpdb computed over the pairs it
had, and this change does not correct them.

**Where no statistic exists at all.** The relationship written here is the same
relationship, for the same transformation, in the same environment, at the same
radius, on the same property and scale, keyed on the same ``rule_key``. It
differs in carrying ``count = 0`` and in holding **no statistics**: a censored
relationship has no ``avg``, ``std``, ``p_value`` or quartiles, because none was
computed. ``r.avg IS NULL`` is the truthful reading, and a query that means "a
transformation we measured" should say ``r.count > 0``.

Those statistics are written as explicit nulls rather than left out, so that
``count`` and the statistics always agree on a relationship; the section below
says why that is safe.

Why a frame of its own, writing the same type
=============================================

Because in this codebase a null cell is a **deletion**: ``edge_query`` emits
``SET r.<p> = row.<p>`` for every column of the frame, and a missing cell is
written as ``null``. A censored row carried in the measured frame would
therefore blank the statistics of whatever row it sat beside, which within one
build is a real statistic computed from real pairs. Keeping the two in separate
frames makes that impossible: frames are keyed by query name and
:data:`mmp_kg.utils.neo4j_loader.TYPE_MERGE_KEYS` by relationship type, so two
frames write one type and merge on one key, and :func:`attach` asks the
*database* which keys have a statistic, so the two sets are disjoint within a
build whatever spec the run selected.

Given that separation, the censored frame writes the statistics as explicit
nulls -- see :data:`SUPERSEDED_STATISTICS` -- and the deletion is the point: the
only relationship such a row can land on is one an **earlier** build wrote,
whose statistics describe pairs that this build finds censored. (An earlier
revision of this module left the columns out instead, to protect a statistic
from being blanked. That protection is what the disjoint key sets now provide,
and leaving them out had the cost of publishing ``count = 0`` beside a live
``avg``.)

The same reasoning runs the other way, in :func:`clear_counts`: an export that
carried no censoring record writes ``censored_pairs`` and its directions as
nulls, because it counted nothing and so can assert nothing -- neither a figure
nor the nought that would claim it had looked.

What is counted, and in what unit
=================================

Only pairs **censoring alone** blocked: every member of the pair without a
value for the property had one, and it was a detection-limit threshold. A pair
whose partner was never measured for the property at all would be unusable
whatever the instrument reported, and is not counted here; see
:mod:`mmp_kg.utils.censoring` for both readings and why the report gives each.

Counted in ``pair`` **rows**, which is the unit ``count`` uses: verified on
this dataset, where ``rule_environment_statistics.count`` equals the number of
``pair`` rows having a value on both sides for all 674,873 statistics, and the
number of *distinct* unordered pairs in all but 819 of them. A reader comparing
``censored_pairs`` with ``count`` is therefore comparing like with like. The
per-property report counts distinct unordered pairs as well, and says which is
which.

Direction, which is evidence and not an imputation
==================================================

A bound and an exact value together can prove which way a pair moved, without
saying how far. If the ``from`` compound reads 7.0 and the ``to`` compound reads
``<3.0``, the property fell -- by more than 4.0, by an unknown amount. That is
a fact, not an estimate, and it is the fact a Tobit or survival model would
later need.

So the total is split three ways, and the parts sum to it:

``censored_pairs_decrease``
    The pair can be proved to have gone **down** in the transformation's own
    direction, the one ``avg`` is signed in.

``censored_pairs_increase``
    Proved to have gone **up**.

``censored_pairs_no_direction``
    Neither can be proved. Both members against the same bound is the common
    case -- two results of ``<3.0`` may differ either way by almost anything.

A direction is proved from the bounds alone: the pair went down when the
highest value the ``to`` compound can hold is no greater than the lowest the
``from`` compound can hold, and up in the mirror case. A missing bound proves
nothing, which falls out of the comparison rather than being special-cased. The
comparison is made on the **raw** ChEMBL values, and holds on every scale: the
transforms ``mmp_kg.utils.property_scaling`` applies -- log10, logit, and
standardisation by a positive spread -- are monotonically increasing, so each
preserves the sign of a difference even though none preserves its size.

Nothing here imputes a value. No censored measurement is replaced by its limit,
by half its limit or by anything else; the limits are read only to decide
whether an inequality can be proved.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from mmp_kg.utils import censoring, property_scaling

_logger = logging.getLogger(__name__)

#: The export query name this module's frame is attached under, and the spec
#: entry that declares it. Not an mmpdb query: the frame is derived from the
#: run's own assay data and the database together, as the document provenance
#: is, so it is attached to the export rather than read out of it.
CENSORED_EDGE_QUERY = "get_censored_rule_environment_edges"

#: The mmpdb queries this module reads.
CONTEXT_QUERY = "get_rule_environment_contexts"

#: The query naming the (rule environment, property) pairs that have a
#: statistic. Those keep their censored counts on the statistics relationship
#: and must not be given a second, ``count = 0`` one.
STATISTIC_KEY_QUERY = "get_rule_environment_statistic_keys"

#: ``count`` on a censored relationship. Written, rather than left out, so a
#: query can select on it: a relationship with no statistics is one with no
#: usable pair, and that is a number rather than an absence.
NO_USABLE_PAIRS = 0

#: The relations that exclude their limit. ``<=`` and ``>=`` do not, so a pair
#: that only touches such a bound has moved by an unknown amount **or not at
#: all**, and no direction is proved. Kept as the complement of what
#: :data:`mmp_kg.utils.censoring.BELOW` and ``ABOVE`` accept rather than as a
#: list of its own, so a relation added to the policy is non-strict here until
#: it is declared strict.
STRICT = frozenset({"<", "<<", ">", ">>"})


@dataclass(frozen=True)
class Bound:
    """A limit a compound's value is known to lie beyond, and how.

    ``strict`` says whether the limit itself is excluded -- true for ``<`` and
    ``>``, false for ``<=`` and ``>=``. Two values that merely touch are equal
    unless at least one bound excludes the point they meet at.
    """

    limit: float
    strict: bool

#: The relationship properties this module adds. ``censored_pairs`` is the
#: total; the three directions partition it.
CENSORED_PAIRS = "censored_pairs"
DECREASE = "censored_pairs_decrease"
INCREASE = "censored_pairs_increase"
NO_DIRECTION = "censored_pairs_no_direction"

#: The directions, in the order the frame's columns take.
DIRECTION_COLUMNS = (DECREASE, INCREASE, NO_DIRECTION)

#: Columns of the frame, in order. Deliberately holds no statistics column --
#: see this module's docstring on why they are absent rather than null.
#: The statistics ``get_fragment_fragment_edges`` writes, other than ``count``.
#: A censored relationship carries every one of them as an explicit **null**,
#: which the loader writes as ``SET r.<p> = null`` and which therefore removes
#: whatever an earlier build stored under that key. That deletion is the point.
#: Within one build the two frames never share a key -- :func:`attach` takes
#: the answer from the database -- so the only relationship a censored row can
#: land on is one an earlier build wrote, whose statistics describe pairs that
#: this build finds censored. Leaving them would publish ``count = 0`` beside a
#: live ``avg``: absent from the ``r.count > 0`` queries this module documents,
#: yet still measured to anything reading ``avg``. Clearing them keeps the pair
#: consistent, and ``r.avg IS NULL`` true wherever ``count`` is nought.
SUPERSEDED_STATISTICS = (
    "avg", "std", "kurtosis", "skewness", "min", "q1", "median", "q3", "max",
    "paired_t", "p_value",
)


EDGE_COLUMNS = (
    "start_id", "end_id", "rule_key", "property_name",
    "environment_smarts", "environment_pseudosmiles", "radius", "num_pairs",
    "count", CENSORED_PAIRS, DECREASE, INCREASE, NO_DIRECTION,
    *SUPERSEDED_STATISTICS,
)


#: The columns this module *computes*, which are therefore never null and are
#: written as integers. ``radius`` and ``num_pairs`` are not among them: they
#: are carried through from ``rule_environment`` exactly as
#: ``get_fragment_fragment_edges`` carries them, so a transformation's two
#: kinds of relationship cannot disagree about either, and a database that left
#: ``num_pairs`` unset is reported as unset rather than as nought.
COUNTED_COLUMNS = ("count", CENSORED_PAIRS, *DIRECTION_COLUMNS)


def empty_edge_frame() -> pd.DataFrame:
    """An empty censored-edge frame, with the columns a populated one carries."""
    frame = pd.DataFrame({name: [] for name in EDGE_COLUMNS})
    for name in SUPERSEDED_STATISTICS:
        frame[name] = frame[name].astype("object")
    for name in COUNTED_COLUMNS:
        frame[name] = frame[name].astype("int64")
    return property_scaling.annotate_property_scale(frame, "property_name")


def rule_key(
    start_id: pd.Series, end_id: pd.Series, smarts: pd.Series,
    radius: pd.Series, property_name: pd.Series | str,
) -> pd.Series:
    """The identity ``get_fragment_fragment_edges`` gives a rule statistic.

    Spelled here as well as in SQL because a censored relationship must land on
    the *same* relationship a later measured build would write, and the two are
    only the same if the keys match character for character. See
    ``mmp_kg.connectors.mmpdb_sql._RULE_KEY``.
    """
    return (
        start_id.astype(str) + ">>" + end_id.astype(str) + "|"
        + smarts.astype(str) + "|" + radius.astype(str) + "|"
        + (property_name if isinstance(property_name, str)
           else property_name.astype(str))
    )


def _bounds(
    record: censoring.CensoredMeasurements, base_property: str
) -> tuple[dict[str, Bound], dict[str, Bound]]:
    """The mean bound each censored compound has, in each direction.

    Returns ``(upper, lower)`` -- the greatest value a compound can hold and
    the least -- for the compounds whose only result for this property was a
    bound. A compound bounded on *both* sides without an exact value appears in
    neither: the two bounds cannot both be read as evidence, and claiming a
    direction from them would be claiming more than was measured.
    """
    rows = record.frame
    if rows.empty:
        return {}, {}
    rows = rows.loc[rows[censoring.BASE_PROPERTY] == str(base_property)]
    if rows.empty:
        return {}, {}
    below = rows.loc[rows[censoring.DIRECTION] == "below"]
    above = rows.loc[rows[censoring.DIRECTION] == "above"]
    # A bound on the *mean* of the compound's measurements; see _mean_bound.
    upper = _mean_bound(below)
    lower = _mean_bound(above)
    both = set(upper) & set(lower)
    for compound in both:
        del upper[compound]
        del lower[compound]
    return upper, lower


def _mean_bound(rows: pd.DataFrame) -> dict[str, Bound]:
    """A bound on the **mean** of each compound's measurements for a property.

    The quantity being bounded is the one the build would have indexed, and the
    build indexes the *mean* of a compound's replicates
    (``write_properties_file``, ``aggfunc="mean"``). So the bound is the mean
    of the limits, not the tightest of them: if every measurement satisfies
    ``v_i < L_i`` then ``mean(v) < mean(L)``, and nothing stronger follows.

    Taking the smallest limit instead would treat separate observations as
    constraints on one identical value. Measurements of ``<3`` and ``<15``
    permit true values of 2 and 14, whose mean is 8 -- so against an exact 5.0
    the smallest limit claims a decrease that the data does not support, while
    the mean of the limits, 9.0, correctly proves nothing.

    Strictness is kept because the policy accepts ``<=`` and ``>=`` as well as
    ``<`` and ``>`` (:data:`mmp_kg.utils.censoring.BELOW` and ``ABOVE``):
    ``<=3`` against an exact 3.0 permits equality, so it proves no decrease,
    while ``<3`` does. One strict row makes the sum strictly less than the sum
    of limits, so the bound on the mean is strict if **any** row is.
    """
    if rows.empty:
        return {}
    grouped = rows.groupby(censoring.COMPOUND)
    limits = grouped[censoring.VALUE].mean()
    any_strict = (
        rows.assign(_s=rows[censoring.RELATION].isin(STRICT))
        .groupby(censoring.COMPOUND)["_s"].any()
    )
    return {
        str(compound): Bound(float(limit), bool(any_strict[compound]))
        for compound, limit in limits.items()
    }


def _exact_by_compound(
    record: censoring.CensoredMeasurements, base_property: str
) -> dict[str, float]:
    """The raw value each compound kept for this property, by compound id."""
    exact = record.exact
    if exact.empty:
        return {}
    rows = exact.loc[exact[censoring.BASE_PROPERTY] == str(base_property)]
    if rows.empty:
        return {}
    # The **mean** of a compound's replicates, because that is the value mmpdb
    # was given: ``write_properties_file`` pivots with ``aggfunc="mean"``
    # (:func:`mmp_kg.utils.mmpdb_utils.write_properties_file`). Taking the last
    # row instead would compare a bound against a value the build never
    # indexed, and would change the direction counts when the input rows
    # arrived in a different order.
    means = rows.groupby(censoring.COMPOUND)[censoring.VALUE].mean()
    return {str(compound): float(value) for compound, value in means.items()}


def pair_directions(
    pairs: pd.DataFrame,
    exact: Mapping[str, float],
    upper: Mapping[str, float],
    lower: Mapping[str, float],
    transform: str = property_scaling.IDENTITY,
) -> pd.Series:
    """Which way each pair row can be proved to have moved, or ``no_direction``.

    ``pairs`` carries ``compound1`` -- the transformation's *from* side -- and
    ``compound2``, its *to* side; see
    ``mmp_kg.connectors.mmpdb_sql.QUERIES["get_pair_compounds"]`` for why that
    is the orientation ``avg`` is signed in.

    A compound's ceiling is its exact value where it has one and its ``<``
    limit otherwise; its floor is its exact value or its ``>`` limit. Where
    neither exists the bound is missing, and a comparison against a missing
    bound is false -- so an unbounded side proves nothing, without a case of
    its own.

    ``upper`` and ``lower`` hold :class:`Bound`, or a bare number for a bound
    taken as non-strict. **Two bounds that merely touch prove nothing unless
    one of them excludes the point they meet at**: ``<=3`` against an exact 3.0
    permits the two values to be equal, so no decrease follows, while ``<3``
    rules equality out. An exact value is not a bound and excludes nothing, so
    two equal exact values are no change -- which is why a pair needs a strict
    bound on one side, not merely a censored member, before equality counts as
    movement.

    ``transform`` is the scale the relationship being counted is on, and the
    comparison is made **there**, not in the raw data, because that is the
    scale its ``avg`` would have been signed in. The transforms are
    non-decreasing, so a raw inequality carries over -- but they are not all
    injective: ``log10`` sends a non-positive value to NaN and ``logit`` clips
    the fraction, so two distinct raw percentages below 0.1% are one number on
    the ``log`` and ``z`` scales. Where the transform collapses the two sides
    the raw difference is not a difference there, and nothing is claimed. That
    collapse is one-sided at the logit's clipping endpoints -- a ``>0.1%``
    result still proves an increase, since only the values below 0.1% come out
    together -- so each bound is asked about its own direction; see
    :func:`mmp_kg.utils.property_scaling.is_order_faithful`.
    """
    def side(
        column: str, bounds: Mapping[str, object], direction: str
    ) -> tuple[pd.Series, pd.Series]:
        """The column's limit on this side, on ``transform``'s scale.

        Returns the transformed limit, and whether a strict raw bound is still
        strict there -- which it is only where the transform is faithful at
        that value *in the direction the bound points*, since a strict
        inequality across a flat stretch of the transform becomes an equality
        on the scale. ``direction`` is :data:`property_scaling.ABOVE` for a
        floor and :data:`property_scaling.BELOW` for a ceiling: at the logit's
        clipping endpoints only one of the two collapses, so asking about both
        would discard evidence the scale does carry.
        """
        values = pairs[column].map(exact)
        fallback = pairs[column].map(
            {key: _limit(bound) for key, bound in bounds.items()}
        )
        strict = pairs[column].map(
            {key: _is_strict(bound) for key, bound in bounds.items()}
        )
        # An exact value wins over a bound, and is never strict.
        raw = values.where(values.notna(), fallback)
        scaled = property_scaling.apply_transform(raw, transform)
        faithful = property_scaling.is_order_faithful(raw, transform, direction)
        return (
            scaled,
            (strict.where(values.isna(), False).fillna(False).astype(bool)
             & faithful.fillna(False)),
        )

    above, below = property_scaling.ABOVE, property_scaling.BELOW
    to_ceiling, to_ceiling_strict = side("compound2", upper, below)
    from_floor, from_floor_strict = side("compound1", lower, above)
    to_floor, to_floor_strict = side("compound2", lower, above)
    from_ceiling, from_ceiling_strict = side("compound1", upper, below)

    # Proved down when the most the 'to' side can be is *less* than the least
    # the 'from' side can be -- or no more than it, with one of the two bounds
    # excluding the point they meet at. Up is the mirror image. Both are read
    # on the transformed scale, so a pair the transform collapses to one value
    # compares equal with neither bound strict, and proves nothing.
    down = (to_ceiling < from_floor) | (
        (to_ceiling == from_floor) & (to_ceiling_strict | from_floor_strict)
    )
    up = (to_floor > from_ceiling) | (
        (to_floor == from_ceiling) & (to_floor_strict | from_ceiling_strict)
    )
    out = pd.Series(NO_DIRECTION, index=pairs.index, dtype="object")
    out[up.fillna(False)] = INCREASE
    out[down.fillna(False)] = DECREASE
    return out


def transform_for(record: censoring.CensoredMeasurements, property_name: str) -> str:
    """The transform the named property's scale is indexed on.

    The ``raw`` scale is the identity whatever the property. ``log`` and ``z``
    share the transform the record resolved for the base property -- ``z``
    being that scale standardised, which is affine with a positive scale and so
    orders values exactly as ``log`` does. A property the record has no
    transform for falls back to the identity, which is what the raw scale would
    have given: the record is only without one when it was built from a frame
    carrying no type or unit columns, which no pipeline run does.
    """
    base, scale = property_scaling.split_scale(property_name)
    if scale == "raw":
        return property_scaling.IDENTITY
    return record.transforms.get(str(base), property_scaling.IDENTITY)


def _limit(bound: object) -> float:
    """The number a bound names, whether it is a :class:`Bound` or a float."""
    return float(bound.limit if isinstance(bound, Bound) else bound)


def _is_strict(bound: object) -> bool:
    """Whether a bound excludes its own limit; a bare number is taken as not.

    Non-strict is the cautious reading: it proves less, never more.
    """
    return bool(bound.strict) if isinstance(bound, Bound) else False


def blocked_pairs(
    record: censoring.CensoredMeasurements,
    pairs: pd.DataFrame,
    property_name: str,
    measured: frozenset[str],
) -> pd.DataFrame:
    """The ``pair`` rows censoring alone made unusable, with their direction.

    ``measured`` names the compounds that reached mmpdb with a value for this
    *written* property, which is what decides usability; the direction is read
    from the raw values, which is what decides sign. The two differ by design:
    a non-positive value is dropped from a log column but still orders.
    """
    base, _ = property_scaling.split_scale(property_name)
    censored_only = record.censored_only(base)
    if pairs.empty or not censored_only:
        return pairs.iloc[0:0].assign(direction=pd.Series(dtype="object"))

    first_has = pairs["compound1"].isin(measured)
    second_has = pairs["compound2"].isin(measured)
    first_censored = pairs["compound1"].isin(censored_only)
    second_censored = pairs["compound2"].isin(censored_only)
    usable = first_has & second_has
    # Censoring alone: every member without a value had one, and it was a bound.
    narrow = (
        (~usable)
        & (first_has | first_censored)
        & (second_has | second_censored)
    )
    out = pairs.loc[narrow].copy()
    if out.empty:
        return out.assign(direction=pd.Series(dtype="object"))
    out["direction"] = pair_directions(
        out, _exact_by_compound(record, base), *_bounds(record, base),
        transform_for(record, property_name),
    )
    return out


def counts_by_rule_key(
    record: censoring.CensoredMeasurements,
    pairs: pd.DataFrame,
    contexts: pd.DataFrame,
    property_names: Sequence[str],
    measured_by_property: Mapping[str, frozenset[str] | set[str]],
) -> pd.DataFrame:
    """Blocked ``pair`` rows per (rule environment, property), keyed and split.

    Computed once for *every* rule environment the censoring touched, whether
    or not it has statistics for the property, because the two cases want the
    same numbers: a transformation that was measured carries them beside its
    statistics, and one that was not becomes a relationship of its own. Keyed on
    ``rule_key`` so either can be matched without mmpdb's row ids reaching the
    graph.
    """
    if pairs.empty or contexts.empty:
        return _empty_counts()

    context = contexts.set_index("rule_environment_id")
    collected: list[pd.DataFrame] = []
    for name in property_names:
        measured = frozenset(str(c) for c in measured_by_property.get(name, ()))
        blocked = blocked_pairs(record, pairs, str(name), measured)
        if blocked.empty:
            continue
        counts = (
            blocked.pivot_table(
                index="rule_environment_id", columns="direction",
                values="compound1", aggfunc="size", fill_value=0,
            )
            .reindex(columns=list(DIRECTION_COLUMNS), fill_value=0)
        )
        counts[CENSORED_PAIRS] = counts[list(DIRECTION_COLUMNS)].sum(axis=1)
        frame = counts.join(context, how="inner")
        frame["property_name"] = str(name)
        collected.append(frame.reset_index())

    if not collected:
        return _empty_counts()

    out = pd.concat(collected, ignore_index=True)
    out["rule_key"] = rule_key(
        out["start_id"], out["end_id"], out["environment_smarts"],
        out["radius"], out["property_name"],
    )
    for name in (CENSORED_PAIRS, *DIRECTION_COLUMNS):
        out[name] = out[name].astype("int64")
    return out


def _empty_counts() -> pd.DataFrame:
    """An empty count table, with the columns a populated one carries."""
    frame = empty_edge_frame().drop(columns=["count"])
    frame["rule_environment_id"] = pd.Series([], dtype="int64")
    return frame


def annotate_measured(
    measured: pd.DataFrame, counts: pd.DataFrame
) -> pd.DataFrame:
    """Add the censored counts to the statistics frame, in place.

    Every measured relationship gets the columns, **nought included**: a
    transformation censoring cost nothing is a different statement from one
    nobody counted, and leaving the column off some relationships would make
    ``r.censored_pairs IS NULL`` mean both. This is the brief's first
    requirement, and the reason a reader can now put ``count`` and
    ``censored_pairs`` side by side on the same relationship -- the worked
    example reads ``count = 3, censored_pairs = 11``.
    """
    if measured is None or measured.empty:
        return measured
    columns = (CENSORED_PAIRS, *DIRECTION_COLUMNS)
    lookup = (
        counts.set_index("rule_key")[list(columns)]
        if not counts.empty
        else pd.DataFrame(columns=list(columns))
    )
    keys = measured["rule_key"].astype(str)
    for name in columns:
        values = keys.map(lookup[name]) if not lookup.empty else None
        measured[name] = (
            pd.Series(0, index=measured.index, dtype="int64")
            if values is None
            else values.fillna(0).astype("int64")
        )
    return measured


def _has_statistic(counts: pd.DataFrame, statistic_keys: pd.DataFrame) -> pd.Series:
    """Which counted rows belong to a (rule environment, property) with a statistic."""
    if counts.empty:
        return pd.Series([], dtype="bool")
    if statistic_keys is None or statistic_keys.empty:
        return pd.Series(False, index=counts.index)
    keyed = set(
        zip(
            statistic_keys["rule_environment_id"].astype("int64"),
            statistic_keys["property_name"].astype(str),
            strict=True,
        )
    )
    pairs = zip(
        counts["rule_environment_id"].astype("int64"),
        counts["property_name"].astype(str),
        strict=True,
    )
    return pd.Series([pair in keyed for pair in pairs], index=counts.index)


def clear_counts(measured: pd.DataFrame) -> pd.DataFrame:
    """Write the censoring columns as nulls on a statistics frame, in place.

    For an export that carried **no censoring record**: it cannot substantiate
    any count, so it must publish none. Writing nought instead would assert
    that nothing was blocked, and leaving the columns out would let an earlier
    build's counts stay attached to statistics that this build recomputed --
    counts whose pairs the new ``count`` and ``avg`` may already include.

    Null is the third reading the columns were given a value on every
    relationship to make available: ``0`` means counted and nothing was
    blocked, a positive number means counted, and null means **not counted by
    the build that wrote these statistics**.
    """
    if measured is None or measured.empty:
        return measured
    for name in (CENSORED_PAIRS, *DIRECTION_COLUMNS):
        measured[name] = None
    return measured


def censored_edges(counts: pd.DataFrame) -> pd.DataFrame:
    """One relationship per (rule environment, property) with no statistics.

    ``counts`` has already had the rows with a statistic removed, by
    :func:`attach`, from the database's own answer rather than from the
    export's frames. Those rule environments carry their censored counts on the
    statistics relationship instead, added by :func:`annotate_measured`; what
    is left is the transformations the graph would otherwise not mention for
    this property at all.
    """
    if counts.empty:
        return empty_edge_frame()
    out = counts.copy()
    if out.empty:
        return empty_edge_frame()
    out["count"] = NO_USABLE_PAIRS
    for name in SUPERSEDED_STATISTICS:
        out[name] = None
    for name in COUNTED_COLUMNS:
        out[name] = out[name].astype("int64")
    out = out[list(EDGE_COLUMNS)].reset_index(drop=True)
    return property_scaling.annotate_property_scale(out, "property_name")


BOUND_QUERY = "get_compound_property_delta_bounds"
BOUND_COLUMNS = ["start_id", "end_id", "property_name", "direction", "bound"]


def empty_bound_frame() -> pd.DataFrame:
    """Keep the CSV header even on a build without censoring evidence."""
    return property_scaling.annotate_property_scale(pd.DataFrame(columns=BOUND_COLUMNS))


def delta_bounds(
    record: censoring.CensoredMeasurements,
    pairs: pd.DataFrame,
    values: pd.DataFrame,
    names: Sequence[str],
) -> pd.DataFrame:
    """One inclusive half-line per informative pair and written raw/log property.

    The floor of B minus the ceiling of A bounds B - A below. Exchanging
    floor and ceiling bounds it above. A missing operand makes that side
    infinite. Use indexed points, including the build's replicate handling.
    """
    if pairs.empty or record.frame.empty:
        return empty_bound_frame()
    unique = pairs[["compound1", "compound2"]].astype(str).drop_duplicates()
    canonical = sorted({tuple(sorted(pair)) for pair in unique.itertuples(index=False, name=None)})
    rows = []
    for name in names:
        base, scale = property_scaling.split_scale(name)
        lost = record.censored_only(base)
        if scale == "z" or not lost:
            continue
        exact = {}
        if not values.empty:
            group = values.loc[values["property_name"] == name]
            exact = dict(zip(group["start_id"].astype(str), group["value"], strict=True))
        sides = []
        for limits in _bounds(record, base):
            raw = pd.Series({k: v.limit for k, v in limits.items() if k in lost}, dtype=float)
            scaled = property_scaling.apply_transform(raw, transform_for(record, name))
            sides.append({**scaled.dropna().to_dict(), **exact})
        ceiling, floor = sides
        for a, b in canonical:
            if a in exact and b in exact:
                continue
            if a in ceiling and b in floor:
                rows.append((a, b, name, "lower", floor[b] - ceiling[a]))
            elif a in floor and b in ceiling:
                rows.append((a, b, name, "upper", ceiling[b] - floor[a]))
    return property_scaling.annotate_property_scale(pd.DataFrame(rows, columns=BOUND_COLUMNS))


def attach(
    frames: dict[str, pd.DataFrame],
    record: censoring.CensoredMeasurements,
    pairs: pd.DataFrame,
    contexts: pd.DataFrame,
    property_names: Sequence[str],
    measured_by_property: Mapping[str, frozenset[str] | set[str]],
    statistic_keys: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Add the censored relationships to an export, in place, and return it.

    ``statistic_keys`` names every (rule environment, property) mmpdb computed
    a statistic for, read from the database. It is **not** taken from the
    export's own statistics frame: a caller may select a spec that omits that
    frame, and then every measured transformation would look unmeasured and be
    written a ``count = 0`` relationship, whose load would overwrite its real
    ``count`` with nought. The database answers the question whatever the spec
    asked for.
    """
    counts = counts_by_rule_key(
        record, pairs, contexts, property_names, measured_by_property
    )
    measured_frame = frames.get("get_fragment_fragment_edges")
    if measured_frame is not None and not measured_frame.empty:
        annotate_measured(measured_frame, counts)
        carried = int(measured_frame[CENSORED_PAIRS].sum())
        _logger.warning(
            "Censored pairs: %d of the %d rule statistic relationship(s) carry "
            "censored_pairs > 0, %d censored pair row(s) in all. Those pairs "
            "are absent from count, avg and p_value; nothing is imputed for "
            "them.",
            int((measured_frame[CENSORED_PAIRS] > 0).sum()),
            len(measured_frame), carried,
        )
    # Filtered only now: ``annotate_measured`` above wants exactly the rows
    # removed here, since those are the transformations whose censored pairs
    # belong beside a statistic rather than on a relationship of their own.
    frame = censored_edges(counts.loc[~_has_statistic(counts, statistic_keys)])
    frames[CENSORED_EDGE_QUERY] = frame
    if frame.empty:
        _logger.info(
            "Censored pairs: no transformation lost every pair of a property, "
            "so no censored rule relationship is written."
        )
        return frames
    _logger.warning(
        "Censored pairs: %d rule relationship(s) carry count=0 for a property "
        "whose every candidate pair censoring blocked -- %d censored pair row(s), "
        "of which %d proved a decrease, %d an increase and %d no direction. They "
        "are MMP_RULE_ENVIRONMENT relationships with no statistics; a query "
        "meaning \"measured\" should say r.count > 0.",
        len(frame), int(frame[CENSORED_PAIRS].sum()),
        int(frame[DECREASE].sum()), int(frame[INCREASE].sum()),
        int(frame[NO_DIRECTION].sum()),
    )
    return frames
