"""The pairs censoring cost, where the graph can be asked about them.

Every test here fails against the commit before this change: the counts
reached no relationship, and a transformation whose every pair was blocked had
none at all.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mmp_kg.connectors import get_dbase
from mmp_kg.settings import Settings
from mmp_kg.utils import (
    censored_edges,
    censoring,
    mmpdb_utils,
    property_scaling,
    provenance,
)

#: Assay labels, standing in for the two kinds: one with a detection limit and
#: one without. ``FLOOR`` is shaped like ChEMBL assay 3301370, which reads from
#: 3 to 150 and reports ``<3.0`` below that.
FLOOR = "1 CL mL.min-1.g-1 Homo sapiens"
FLOOR_PROPERTY = "1_CL_mL.min-1.g-1_Homo_sapiens"


def _assay_data(rows) -> pd.DataFrame:
    """A frame shaped like the ChEMBL query's."""
    return pd.DataFrame([
        {
            "molregno": molregno,
            "canonical_smiles": "CCO",
            "standard_value": value,
            "standard_relation": relation,
            "standard_units": "none",
            "standard_type": "CL",
            "assay_id": 1,
            "assay_organism": None,
            "assay_concat": assay,
        }
        for molregno, assay, value, relation in rows
    ])


def _record(rows, tmp_path) -> censoring.CensoredMeasurements:
    return censoring.CensoredMeasurements.from_assay_data(
        _assay_data(rows), Settings(temp_dir=tmp_path)
    )


def _attach(database, record) -> dict[str, pd.DataFrame]:
    """Run the export's two rule frames over a built database."""
    mmpdb = get_dbase("mmpdb", db_path=database)
    frames = {
        "get_fragment_fragment_edges": mmpdb.make_query(
            "get_fragment_fragment_edges"
        )
    }
    mmpdb_utils.attach_censored_edges(mmpdb, frames, record)
    return frames


# --------------------------------------------------- proving a direction
#
# ``pair_directions`` is exercised directly: the inequality it decides is the
# one claim in this change that is about evidence rather than about counting,
# and each case below is a different shape of evidence.
def _direction(exact, upper, lower) -> str:
    pairs = pd.DataFrame({"compound1": ["F"], "compound2": ["T"]})
    return censored_edges.pair_directions(pairs, exact, upper, lower).iloc[0]


def test_an_exact_value_above_a_ceiling_bound_proves_a_decrease():
    """7.0 -> "<3.0" fell, by more than 4.0 and by an unknown amount."""
    assert _direction({"F": 7.0}, {"T": 3.0}, {}) == censored_edges.DECREASE


def test_an_exact_value_below_a_floor_bound_proves_an_increase():
    """7.0 -> ">150.0" rose, by more than 143.0."""
    assert _direction({"F": 7.0}, {}, {"T": 150.0}) == censored_edges.INCREASE


def test_a_bound_on_the_from_side_proves_the_mirror_case():
    assert _direction({"T": 7.0}, {"F": 3.0}, {}) == censored_edges.INCREASE
    assert _direction({"T": 7.0}, {}, {"F": 150.0}) == censored_edges.DECREASE


def test_two_bounds_on_the_same_side_prove_nothing():
    """Two results of "<3.0" may differ either way by almost anything."""
    assert _direction({}, {"F": 3.0, "T": 3.0}, {}) == censored_edges.NO_DIRECTION
    assert _direction({}, {}, {"F": 150.0, "T": 150.0}) == censored_edges.NO_DIRECTION


def test_two_bounds_on_opposite_sides_do_prove_a_direction():
    """"<3.0" -> ">150.0" is a rise of more than 147, the value unknown.

    The case the first draft of the documentation got wrong by calling every
    doubly bounded pair directionless.
    """
    assert _direction({}, {"F": 3.0}, {"T": 150.0}) == censored_edges.INCREASE
    assert _direction({}, {"T": 3.0}, {"F": 150.0}) == censored_edges.DECREASE


def test_a_bound_that_does_not_settle_it_proves_nothing():
    """1.0 -> "<3.0": the second value may be above or below the first."""
    assert _direction({"F": 1.0}, {"T": 3.0}, {}) == censored_edges.NO_DIRECTION


# The three cases below came from review of this change; each is a direction
# the first draft claimed on evidence that did not establish it.
def test_a_non_strict_bound_that_only_touches_proves_nothing():
    """``<=3`` against an exact 3.0 permits equality, so nothing fell.

    The policy accepts ``<=`` and ``>=`` as well as ``<`` and ``>``
    (``censoring.BELOW``, ``censoring.ABOVE``), and the first draft compared
    with ``<=`` throughout, so a pair that merely touched its bound was counted
    as a decrease.
    """
    touching = censored_edges.Bound(3.0, strict=False)
    assert _direction({"F": 3.0}, {"T": touching}, {}) == censored_edges.NO_DIRECTION
    assert _direction({"T": 3.0}, {}, {"F": touching}) == censored_edges.NO_DIRECTION
    # ``<3`` on the same numbers does rule equality out.
    strict = censored_edges.Bound(3.0, strict=True)
    assert _direction({"F": 3.0}, {"T": strict}, {}) == censored_edges.DECREASE


def test_a_non_strict_bound_still_proves_a_gap():
    """``<=3`` against an exact 7.0 is a fall of at least 4.0."""
    touching = censored_edges.Bound(3.0, strict=False)
    assert _direction({"F": 7.0}, {"T": touching}, {}) == censored_edges.DECREASE


def test_the_tightest_bound_keeps_its_strictness(tmp_path):
    """Two rows at the same limit: the strict one is the tighter."""
    record = _record([
        ("B", FLOOR, 3.0, "<="),
        ("B", FLOOR, 3.0, "<"),
        ("C", FLOOR, 3.0, "<="),
    ], tmp_path)
    upper, _ = censored_edges._bounds(record, FLOOR_PROPERTY)
    assert upper["B"] == censored_edges.Bound(3.0, strict=True)
    assert upper["C"] == censored_edges.Bound(3.0, strict=False)


def test_replicate_exact_values_are_averaged_as_the_build_averages_them(tmp_path):
    """The direction must be read against the value mmpdb was actually given.

    ``write_properties_file`` pivots replicates with ``aggfunc="mean"``, so a
    compound measured at 1.0 and 9.0 is indexed as 5.0. Against a partner
    reported as ``<7.0`` no decrease is provable; taking the last row (9.0)
    instead would record one, and reversing the input rows would change the
    count without changing the indexed data.
    """
    rows = [
        ("A", FLOOR, 1.0, None),
        ("A", FLOOR, 9.0, None),
        ("C", FLOOR, 7.0, "<"),
    ]
    exact = censored_edges._exact_by_compound(
        _record(rows, tmp_path), FLOOR_PROPERTY
    )
    assert exact == {"A": 5.0}
    reversed_order = censored_edges._exact_by_compound(
        _record(list(reversed(rows)), tmp_path), FLOOR_PROPERTY
    )
    assert reversed_order == exact

    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["C"]})
    direction = censored_edges.pair_directions(
        pairs, exact, {"C": censored_edges.Bound(7.0, strict=True)}, {}
    )
    assert direction.iloc[0] == censored_edges.NO_DIRECTION


def test_two_censored_replicates_bound_their_mean_not_the_tightest_limit(tmp_path):
    """``<3`` and ``<15`` permit 2 and 14, whose mean of 8 is no decrease.

    The build indexes the mean of a compound's replicates, so the bound has to
    be a bound on that mean: ``mean(v) < mean(L)``, and nothing stronger
    follows. Taking the smallest limit would treat two separate observations as
    constraints on one identical value, and would claim a fall from an exact
    5.0 that the data does not support.
    """
    record = _record([
        ("A", FLOOR, 5.0, None),
        ("B", FLOOR, 3.0, "<"),
        ("B", FLOOR, 15.0, "<"),
    ], tmp_path)
    upper, _ = censored_edges._bounds(record, FLOOR_PROPERTY)
    assert upper["B"] == censored_edges.Bound(9.0, strict=True)
    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
    assert censored_edges.pair_directions(
        pairs, {"A": 5.0}, upper, {}
    ).iloc[0] == censored_edges.NO_DIRECTION
    # Below the bound on the mean it still proves a fall.
    assert censored_edges.pair_directions(
        pd.DataFrame({"compound1": ["A2"], "compound2": ["B"]}),
        {"A2": 20.0}, upper, {},
    ).iloc[0] == censored_edges.DECREASE


def test_the_mirror_case_bounds_the_mean_of_lower_limits(tmp_path):
    """``>150`` and ``>10`` bound the mean at 80, not at 150."""
    record = _record([
        ("A", FLOOR, 100.0, None),
        ("B", FLOOR, 150.0, ">"),
        ("B", FLOOR, 10.0, ">"),
    ], tmp_path)
    _, lower = censored_edges._bounds(record, FLOOR_PROPERTY)
    assert lower["B"] == censored_edges.Bound(80.0, strict=True)
    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
    assert censored_edges.pair_directions(
        pairs, {"A": 100.0}, {}, lower
    ).iloc[0] == censored_edges.NO_DIRECTION
    assert censored_edges.pair_directions(
        pd.DataFrame({"compound1": ["A2"], "compound2": ["B"]}),
        {"A2": 50.0}, {}, lower,
    ).iloc[0] == censored_edges.INCREASE


def test_one_strict_replicate_makes_the_bound_on_the_mean_strict(tmp_path):
    """``v1 < L1`` and ``v2 <= L2`` give ``mean(v) < mean(L)``."""
    record = _record([
        ("B", FLOOR, 3.0, "<"),
        ("B", FLOOR, 15.0, "<="),
        ("C", FLOOR, 3.0, "<="),
        ("C", FLOOR, 15.0, "<="),
    ], tmp_path)
    upper, _ = censored_edges._bounds(record, FLOOR_PROPERTY)
    assert upper["B"] == censored_edges.Bound(9.0, strict=True)
    assert upper["C"] == censored_edges.Bound(9.0, strict=False)


#: A percentage property, which the scaling resolves to the logit transform --
#: whose clipping is what makes a raw direction scale-dependent.
PERCENT = "1 PPB  Homo sapiens"
PERCENT_PROPERTY = "1_PPB_Homo_sapiens"


def _percent_frame(rows) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "molregno": molregno, "canonical_smiles": "CCO",
            "standard_value": value, "standard_relation": relation,
            "standard_units": None, "standard_type": "PPB", "assay_id": 1,
            "assay_organism": None, "assay_concat": PERCENT,
        }
        for molregno, value, relation in rows
    ])


def _percent_record(rows, tmp_path) -> censoring.CensoredMeasurements:
    return censoring.CensoredMeasurements.from_assay_data(
        _percent_frame(rows), Settings(temp_dir=tmp_path)
    )


def test_a_direction_is_proved_on_the_scale_the_relationship_is_on(tmp_path):
    """0.08% against ``<0.05%`` is a fall in the raw data and not on the log.

    ``apply_transform`` clips the logit's fraction to 0.1% either side, so both
    percentages come out as one number: there is a raw decrease but no
    decrease in the quantity ``avg`` would have been signed in. Claiming one on
    the ``__log`` and ``__z`` relationships would contradict what they mean.
    """
    record = _percent_record([("A", 0.08, None), ("B", 0.05, "<")], tmp_path)
    assert record.transforms == {PERCENT_PROPERTY: "logit"}
    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
    exact = censored_edges._exact_by_compound(record, PERCENT_PROPERTY)
    bounds = censored_edges._bounds(record, PERCENT_PROPERTY)

    raw = censored_edges.pair_directions(pairs, exact, *bounds, "identity")
    scaled = censored_edges.pair_directions(pairs, exact, *bounds, "logit")
    assert raw.iloc[0] == censored_edges.DECREASE
    assert scaled.iloc[0] == censored_edges.NO_DIRECTION


def test_the_same_bound_above_the_clip_proves_a_fall_on_every_scale(tmp_path):
    """Away from the clipped region the logit is faithful, so the fall holds."""
    record = _percent_record([("A", 40.0, None), ("B", 20.0, "<")], tmp_path)
    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
    exact = censored_edges._exact_by_compound(record, PERCENT_PROPERTY)
    bounds = censored_edges._bounds(record, PERCENT_PROPERTY)
    for transform in ("identity", "logit"):
        assert censored_edges.pair_directions(
            pairs, exact, *bounds, transform
        ).iloc[0] == censored_edges.DECREASE


def test_strictness_survives_the_clipping_endpoint_it_points_away_from(tmp_path):
    """At 0.1% a ``>`` bound still proves a rise; only what is below collapses.

    ``apply_transform`` clips the fraction at 0.1% and 99.9%, but the collapse
    is one-sided at each endpoint: every valid percentage above 0.1% has a
    strictly larger logit, so ``>0.1%`` against an exact 0.1% is a rise on the
    indexed scale as much as on the raw one. Excluding both endpoints whatever
    the bound's direction threw that evidence away.
    """
    record = _percent_record([("A", 0.1, None), ("B", 0.1, ">")], tmp_path)
    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
    exact = censored_edges._exact_by_compound(record, PERCENT_PROPERTY)
    bounds = censored_edges._bounds(record, PERCENT_PROPERTY)
    for transform in ("identity", "logit"):
        assert censored_edges.pair_directions(
            pairs, exact, *bounds, transform
        ).iloc[0] == censored_edges.INCREASE


def test_the_upper_endpoint_is_the_mirror_of_the_lower_one(tmp_path):
    """At 99.9% a ``<`` bound proves a fall, since only what is above collapses.

    This test previously asserted the opposite, on the grounds that
    ``99.9 / 100`` is ``0.9990000000000001`` and so lands a representable step
    *above* the clip point. That conflated two different questions: whether a
    value's own fraction is clipped, and whether the values on one side of it
    collapse together. No percentage lies between the clip point and 99.9%, so
    every smaller one still has a strictly smaller logit and the fall is real.
    The comparison is made in percentage units for exactly this reason.
    """
    record = _percent_record([("A", 99.9, None), ("B", 99.9, "<")], tmp_path)
    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
    exact = censored_edges._exact_by_compound(record, PERCENT_PROPERTY)
    bounds = censored_edges._bounds(record, PERCENT_PROPERTY)
    for transform in ("identity", "logit"):
        assert censored_edges.pair_directions(
            pairs, exact, *bounds, transform
        ).iloc[0] == censored_edges.DECREASE


def test_a_non_strict_bound_at_an_endpoint_proves_nothing_either_way(tmp_path):
    """``<=99.9`` permits equality, so the scale cannot rescue it."""
    record = _percent_record([("A", 99.9, None), ("B", 99.9, "<=")], tmp_path)
    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
    exact = censored_edges._exact_by_compound(record, PERCENT_PROPERTY)
    bounds = censored_edges._bounds(record, PERCENT_PROPERTY)
    for transform in ("identity", "logit"):
        assert censored_edges.pair_directions(
            pairs, exact, *bounds, transform
        ).iloc[0] == censored_edges.NO_DIRECTION


def test_the_direction_the_endpoint_does_collapse_still_proves_nothing(tmp_path):
    """The other side of each endpoint is where the values really do coincide.

    ``<0.1%`` against an exact 0.1% is a fall in the raw data and no fall on
    the logit, because every percentage below 0.1% clips to the same number.
    Widening faithfulness must not reach this case.
    """
    for value, relation, raw_direction in (
        # Each endpoint collapses the side it faces: below 0.1% and above 99.9%.
        (0.1, "<", censored_edges.DECREASE),
        (99.9, ">", censored_edges.INCREASE),
        (0.05, ">", censored_edges.INCREASE),
        (99.95, "<", censored_edges.DECREASE),
    ):
        record = _percent_record(
            [("A", value, None), ("B", value, relation)], tmp_path
        )
        pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
        exact = censored_edges._exact_by_compound(record, PERCENT_PROPERTY)
        bounds = censored_edges._bounds(record, PERCENT_PROPERTY)
        assert censored_edges.pair_directions(
            pairs, exact, *bounds, "identity"
        ).iloc[0] == raw_direction
        assert censored_edges.pair_directions(
            pairs, exact, *bounds, "logit"
        ).iloc[0] == censored_edges.NO_DIRECTION


def test_a_censored_row_cannot_move_the_property_off_its_scale(tmp_path):
    """A row the build never indexes must not decide which scale it indexes on.

    ``choose_transform`` reads the values to decide whether a column reported as
    a percentage behaves like one, so a single censored ``>105`` result was
    enough to move a genuine percentage property from ``logit`` to ``log10`` in
    the record while the writer, which resolves on the rows it keeps, held it on
    ``logit``. The two then disagreed about the scale the relationship is on,
    and the 0.08 against ``<0.05`` pair was reported as a fall on ``__log`` and
    ``__z`` although both endpoints clip to the same indexed value.
    """
    rows = [("A", 0.08, None), ("B", 0.05, "<"), ("C", 50.0, None)]
    excluded = ("D", 105.0, ">")

    def directions(record):
        """The direction on each written scale, as the export would read it."""
        pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
        exact = censored_edges._exact_by_compound(record, PERCENT_PROPERTY)
        bounds = censored_edges._bounds(record, PERCENT_PROPERTY)
        return {
            scale: censored_edges.pair_directions(
                pairs, exact, *bounds,
                censored_edges.transform_for(record, f"{PERCENT_PROPERTY}{suffix}"),
            ).iloc[0]
            for scale, suffix in (("raw", ""), ("log", "__log"), ("z", "__z"))
        }

    without = _percent_record(rows, tmp_path)
    with_excluded = _percent_record([*rows, excluded], tmp_path)

    # The transform the build will index on, resolved the way the writer
    # resolves it -- the expression in ``write_properties_file``.
    for record, frame in (
        (without, _percent_frame(rows)),
        (with_excluded, _percent_frame([*rows, excluded])),
    ):
        settings = Settings(temp_dir=tmp_path)
        writer = property_scaling.resolve_transforms(
            mmpdb_utils.prepared_properties(
                mmpdb_utils.drop_censored_measurements(frame.copy(), settings)
            ),
            settings.property_transforms,
        )
        assert record.transforms == writer == {PERCENT_PROPERTY: "logit"}

    # The raw scale proves the fall; the clipped scales cannot. Adding the
    # excluded row must leave all three exactly as they were.
    assert directions(without) == {
        "raw": censored_edges.DECREASE,
        "log": censored_edges.NO_DIRECTION,
        "z": censored_edges.NO_DIRECTION,
    }
    assert directions(with_excluded) == directions(without)


def test_labels_that_sanitise_alike_resolve_as_the_one_property(tmp_path):
    """The writer pivots them into one column, so they are one property here.

    Resolving before sanitising grouped them apart and then collapsed the two
    answers into one key, keeping whichever came last. Resolving after it, as
    the writer does, decides once from both groups' values together.
    """
    frame = pd.DataFrame([
        {
            "molregno": molregno, "canonical_smiles": "CCO",
            "standard_value": value, "standard_relation": None,
            "standard_units": None, "standard_type": "PPB", "assay_id": 1,
            "assay_organism": None, "assay_concat": label,
        }
        # Both sanitise to PERCENT_PROPERTY; the second holds a value that is no
        # percentage, so merging the groups has to move the pair off ``logit``.
        for molregno, label, value in (
            ("A", "1 PPB  Homo sapiens", 40.0),
            ("B", "1 PPB Homo sapiens", 4000.0),
        )
    ])
    record = censoring.CensoredMeasurements.from_assay_data(
        frame, Settings(temp_dir=tmp_path)
    )
    assert record.transforms == {PERCENT_PROPERTY: "log10"}


def test_a_value_with_no_logarithm_proves_nothing_on_the_log_scale():
    """``log10`` sends a non-positive value to NaN, so there is nothing to compare.

    A fall from 5.0 to 0.0 is a fall in the raw data. The ``log`` and ``z``
    relationships hold no value for the second compound at all -- the build
    drops a non-positive value rather than substituting one -- so no delta
    exists there to have a sign.
    """
    pairs = pd.DataFrame({"compound1": ["F"], "compound2": ["T"]})
    exact = {"F": 5.0, "T": 0.0}
    assert censored_edges.pair_directions(
        pairs, exact, {}, {}, "identity"
    ).iloc[0] == censored_edges.DECREASE
    assert censored_edges.pair_directions(
        pairs, exact, {}, {}, "log10"
    ).iloc[0] == censored_edges.NO_DIRECTION


def test_the_transform_follows_the_property_names_scale(tmp_path):
    """``raw`` is the identity; ``log`` and ``z`` share the resolved transform."""
    record = _percent_record([("A", 0.08, None), ("B", 0.05, "<")], tmp_path)
    assert censored_edges.transform_for(record, PERCENT_PROPERTY) == "identity"
    assert censored_edges.transform_for(record, PERCENT_PROPERTY + "__log") == "logit"
    assert censored_edges.transform_for(record, PERCENT_PROPERTY + "__z") == "logit"
    # A property the record knows no transform for falls back to the identity.
    assert censored_edges.transform_for(record, "9_other_none_none__log") == "identity"


def test_the_scales_can_disagree_about_direction_in_the_frame(
    delta_mmpdb, tmp_path
):
    """End to end: the same blocked pair, counted differently per scale.

    The pair is blocked on every scale -- a missing value is missing whatever
    the units -- so ``censored_pairs`` is 1 on both. Only the direction differs.
    """
    record = _percent_record([("A", 0.08, None), ("B", 0.05, "<")], tmp_path)
    database = delta_mmpdb(
        ["A", "B"], [(1, 1, 2, 1)],
        [PERCENT_PROPERTY, PERCENT_PROPERTY + "__log"],
        [(1, 1, 0.08), (1, 2, -3.0)],
    )
    censored = _attach(database, record)[censored_edges.CENSORED_EDGE_QUERY]
    by_scale = censored.set_index("property_name")
    assert by_scale.loc[PERCENT_PROPERTY, censored_edges.CENSORED_PAIRS] == 1
    assert by_scale.loc[PERCENT_PROPERTY, censored_edges.DECREASE] == 1
    assert by_scale.loc[PERCENT_PROPERTY + "__log", censored_edges.CENSORED_PAIRS] == 1
    assert by_scale.loc[PERCENT_PROPERTY + "__log", censored_edges.DECREASE] == 0
    assert by_scale.loc[
        PERCENT_PROPERTY + "__log", censored_edges.NO_DIRECTION] == 1


def test_a_spec_without_the_statistics_frame_writes_no_count_zero_row(
    delta_mmpdb, tmp_path
):
    """A transformation with a statistic must never get a ``count = 0`` row.

    Which keys have a statistic is read from the database, not from the
    export's own frames: a caller may select a spec omitting
    ``get_fragment_fragment_edges``, and inferring it from the frames would
    then make every measured transformation look unmeasured and write it a
    ``count = 0`` relationship, whose load would overwrite its real ``count``
    with nought.
    """
    record = _record([
        ("A", FLOOR, 7.0, None),
        ("B", FLOOR, 4.0, None),
        ("C", FLOOR, 3.0, "<"),
    ], tmp_path)
    database = delta_mmpdb(
        ["A", "B", "C"],
        [(1, 1, 2, 1), (1, 1, 3, 1)],
        [FLOOR_PROPERTY],
        [(1, 1, 7.0), (2, 1, 4.0)],
        statistics=[(1, 1, 1, -3.0)],
    )
    mmpdb = get_dbase("mmpdb", db_path=database)
    frames: dict[str, pd.DataFrame] = {}  # the statistics frame was not exported
    mmpdb_utils.attach_censored_edges(mmpdb, frames, record)
    assert frames[censored_edges.CENSORED_EDGE_QUERY].empty


def test_a_compound_bounded_both_ways_proves_nothing(tmp_path):
    """Reading both of its bounds as evidence would claim more than was measured."""
    record = _record([
        ("A", FLOOR, 7.0, None),
        ("B", FLOOR, 3.0, "<"),
        ("B", FLOOR, 150.0, ">"),
    ], tmp_path)
    upper, lower = censored_edges._bounds(record, FLOOR_PROPERTY)
    assert "B" not in upper and "B" not in lower
    pairs = pd.DataFrame({"compound1": ["A"], "compound2": ["B"]})
    assert censored_edges.pair_directions(
        pairs, {"A": 7.0}, upper, lower
    ).iloc[0] == censored_edges.NO_DIRECTION


# ------------------------------------- the counts reach both kinds of row
def test_a_measured_relationship_carries_what_censoring_cost_it(
    delta_mmpdb, tmp_path
):
    """The brief's first requirement: ``censored_pairs`` beside ``count``.

    One rule environment, one property, three compounds: A and B measured --
    so the statistic exists -- and C censored, blocking the pair it makes with
    A. The statistic is not touched; the cost is recorded beside it.
    """
    record = _record([
        ("A", FLOOR, 7.0, None),
        ("B", FLOOR, 4.0, None),
        ("C", FLOOR, 3.0, "<"),
    ], tmp_path)
    database = delta_mmpdb(
        ["A", "B", "C"],
        [(1, 1, 2, 1), (1, 1, 3, 1)],
        [FLOOR_PROPERTY],
        [(1, 1, 7.0), (2, 1, 4.0)],
        statistics=[(1, 1, 1, -3.0)],
    )
    frames = _attach(database, record)
    measured = frames["get_fragment_fragment_edges"]
    censored = frames[censored_edges.CENSORED_EDGE_QUERY]

    assert len(measured) == 1
    row = measured.iloc[0]
    assert row["count"] == 1 and row["avg"] == -3.0
    assert row[censored_edges.CENSORED_PAIRS] == 1
    assert row[censored_edges.DECREASE] == 1
    # The rule environment already has its relationship, so it gets no second.
    assert censored.empty


def test_a_transformation_with_no_usable_pair_becomes_a_relationship(
    delta_mmpdb, tmp_path
):
    """The 97.5% case: without this the graph does not mention it at all."""
    record = _record([
        ("A", FLOOR, 7.0, None),
        ("C", FLOOR, 3.0, "<"),
    ], tmp_path)
    database = delta_mmpdb(
        ["A", "C"], [(1, 1, 2, 1)], [FLOOR_PROPERTY], [(1, 1, 7.0)],
    )
    frames = _attach(database, record)
    assert frames["get_fragment_fragment_edges"].empty

    censored = frames[censored_edges.CENSORED_EDGE_QUERY]
    assert len(censored) == 1
    row = censored.iloc[0]
    assert row["count"] == censored_edges.NO_USABLE_PAIRS == 0
    assert row[censored_edges.CENSORED_PAIRS] == 1
    assert row[censored_edges.DECREASE] == 1
    assert row["property_name"] == FLOOR_PROPERTY
    assert row["start_id"] == "[*:1]from1" and row["end_id"] == "[*:1]to1"
    assert row["radius"] == 1


def test_a_censored_relationship_carries_every_statistic_as_an_explicit_null(
    delta_mmpdb, tmp_path
):
    """``count = 0`` and a live ``avg`` must never appear on one relationship.

    A missing cell is written as ``SET r.<p> = null``, which removes whatever
    the relationship held -- and here that removal is wanted. Within one build
    the two frames share no key (:func:`attach` asks the database, not the
    frames), so the only relationship a censored row can land on is one an
    earlier build wrote, whose statistics describe pairs this build finds
    censored. Leaving them would publish a row absent from the documented
    ``r.count > 0`` queries yet still measured to anything reading ``avg``.
    """
    record = _record([("A", FLOOR, 7.0, None), ("C", FLOOR, 3.0, "<")], tmp_path)
    database = delta_mmpdb(
        ["A", "C"], [(1, 1, 2, 1)], [FLOOR_PROPERTY], [(1, 1, 7.0)],
    )
    censored = _attach(database, record)[censored_edges.CENSORED_EDGE_QUERY]
    for statistic in censored_edges.SUPERSEDED_STATISTICS:
        assert statistic in censored.columns, statistic
        assert censored[statistic].isna().all(), statistic
    # Every statistic the measured frame writes is accounted for: either
    # superseded as a null, or `count`, which is set to nought.
    from mmp_kg.connectors.mmpdb_sql import QUERIES

    selected = {
        line.split(" AS ")[-1].strip().rstrip(",")
        for line in QUERIES["get_fragment_fragment_edges"].splitlines()
        if " AS " in line and "res." in line
    }
    assert selected == {*censored_edges.SUPERSEDED_STATISTICS, "count"}
    # Nothing this module computes is null. ``num_pairs`` is excluded: it is
    # carried through from ``rule_environment`` exactly as the measured frame
    # carries it, nulls included, so the two cannot disagree -- and this
    # fixture leaves it unset.
    computed = [
        "start_id", "end_id", "rule_key", "property_name", "count",
        censored_edges.CENSORED_PAIRS, *censored_edges.DIRECTION_COLUMNS,
    ]
    assert not censored[computed].isna().to_numpy().any()


def test_every_measured_relationship_carries_the_columns_including_nought(
    delta_mmpdb, tmp_path
):
    """Nought and "nobody counted" must not read the same."""
    record = _record([("A", FLOOR, 7.0, None), ("B", FLOOR, 4.0, None)], tmp_path)
    database = delta_mmpdb(
        ["A", "B"], [(1, 1, 2, 1)], [FLOOR_PROPERTY],
        [(1, 1, 7.0), (2, 1, 4.0)], statistics=[(1, 1, 1, -3.0)],
    )
    measured = _attach(database, record)["get_fragment_fragment_edges"]
    for column in (censored_edges.CENSORED_PAIRS, *censored_edges.DIRECTION_COLUMNS):
        assert column in measured.columns
        assert measured[column].tolist() == [0]
        assert measured[column].dtype == "int64"


def test_the_directions_partition_the_total(delta_mmpdb, tmp_path):
    """A pair is counted once, under exactly one direction."""
    record = _record([
        ("A", FLOOR, 7.0, None),      # measured
        ("C", FLOOR, 3.0, "<"),       # below the floor: A -> C proves a fall
        ("D", FLOOR, 150.0, ">"),     # above the ceiling: A -> D proves a rise
        ("E", FLOOR, 3.0, "<"),       # C -> E proves nothing, both at the floor
    ], tmp_path)
    database = delta_mmpdb(
        ["A", "C", "D", "E"],
        [(1, 1, 2, 1), (1, 1, 3, 1), (1, 2, 4, 1)],
        [FLOOR_PROPERTY], [(1, 1, 7.0)],
    )
    censored = _attach(database, record)[censored_edges.CENSORED_EDGE_QUERY]
    row = censored.iloc[0]
    assert row[censored_edges.DECREASE] == 1
    assert row[censored_edges.INCREASE] == 1
    assert row[censored_edges.NO_DIRECTION] == 1
    assert row[censored_edges.CENSORED_PAIRS] == 3
    assert (
        censored[censored_edges.DECREASE]
        + censored[censored_edges.INCREASE]
        + censored[censored_edges.NO_DIRECTION]
        == censored[censored_edges.CENSORED_PAIRS]
    ).all()


def test_pairs_are_counted_as_rows_not_as_distinct_pairs(delta_mmpdb, tmp_path):
    """``count`` counts ``pair`` rows, so ``censored_pairs`` must as well.

    Verified on the CHEMBL3301361 build, where
    ``rule_environment_statistics.count`` equals the number of ``pair`` rows
    with a value on both sides for all 674,873 statistics, and the number of
    distinct unordered pairs in all but 819. Counting distinct pairs here would
    put two different units side by side on one relationship.
    """
    record = _record([("A", FLOOR, 7.0, None), ("C", FLOOR, 3.0, "<")], tmp_path)
    # The same unordered pair twice, under two constants, as a rule environment
    # holding one pair of compounds across two contexts does.
    database = delta_mmpdb(
        ["A", "C"], [(1, 1, 2, 1), (1, 1, 2, 2)], [FLOOR_PROPERTY], [(1, 1, 7.0)],
    )
    censored = _attach(database, record)[censored_edges.CENSORED_EDGE_QUERY]
    assert censored.iloc[0][censored_edges.CENSORED_PAIRS] == 2


def test_a_pair_whose_partner_was_never_measured_is_not_counted(
    delta_mmpdb, tmp_path
):
    """Only the pairs censoring *alone* blocked, which is the owner's choice.

    D was never measured for the property, so the pair it makes with the
    censored C would be unusable whatever the instrument reported. The wider
    reading is in the per-property report; the relationship carries the narrow
    one.
    """
    record = _record([("C", FLOOR, 3.0, "<")], tmp_path)
    database = delta_mmpdb(
        ["C", "D"], [(1, 1, 2, 1)], [FLOOR_PROPERTY], [],
    )
    censored = _attach(database, record)[censored_edges.CENSORED_EDGE_QUERY]
    assert censored.empty


# ------------------------------------------------------------- identity
def test_the_python_rule_key_matches_the_one_the_sql_builds(delta_mmpdb):
    """The two must agree or a censored row is a parallel relationship.

    The censored relationship has to land on the relationship a later measured
    build would write for the same transformation and property, and they are
    the same relationship only if the keys match character for character.
    """
    database = delta_mmpdb(
        ["A", "B", "C"], [(1, 1, 2, 1), (1, 1, 3, 1)], [FLOOR_PROPERTY],
        [(1, 1, 7.0), (2, 1, 4.0)], statistics=[(1, 1, 1, -3.0)],
    )
    mmpdb = get_dbase("mmpdb", db_path=database)
    from_sql = mmpdb.make_query("get_fragment_fragment_edges")["rule_key"].iloc[0]
    contexts = mmpdb.make_query(censored_edges.CONTEXT_QUERY)
    from_python = censored_edges.rule_key(
        contexts["start_id"], contexts["end_id"], contexts["environment_smarts"],
        contexts["radius"], FLOOR_PROPERTY,
    ).iloc[0]
    assert from_python == from_sql


def test_the_censored_relationships_take_the_builds_document_key(
    delta_mmpdb, tmp_path
):
    """Without a key the one row merges into every attributed copy at once."""
    record = _record([("A", FLOOR, 7.0, None), ("C", FLOOR, 3.0, "<")], tmp_path)
    database = delta_mmpdb(
        ["A", "C"], [(1, 1, 2, 1)], [FLOOR_PROPERTY], [(1, 1, 7.0)],
    )
    frames = _attach(database, record)
    documents = provenance.BuildDocuments(ids=("CHEMBL1",))
    provenance.attach(frames, documents)
    censored = frames[censored_edges.CENSORED_EDGE_QUERY]
    assert censored[provenance.DOCUMENT_KEY].tolist() == [documents.key]
    assert censored[provenance.DOCUMENTS].tolist() == [["CHEMBL1"]]


# ----------------------------------------------------------- the export
def test_an_export_with_no_record_writes_the_frame_empty(delta_mmpdb, tmp_path):
    """An earlier export's censored relationships must not stand for this one."""
    database = delta_mmpdb(
        ["A", "B"], [(1, 1, 2, 1)], [FLOOR_PROPERTY],
        [(1, 1, 7.0), (2, 1, 4.0)], statistics=[(1, 1, 1, -3.0)],
    )
    # The default spec, as ``create_graph`` passes it: the censored frame is
    # attached to the export rather than queried from mmpdb, as the document
    # provenance frames are, so it is in the graph spec but not the query spec.
    frames = mmpdb_utils.export_graph_elements(
        database, Settings(temp_dir=tmp_path), censored=None,
    )
    assert censored_edges.CENSORED_EDGE_QUERY in frames
    frame = frames[censored_edges.CENSORED_EDGE_QUERY]
    assert frame.empty
    assert list(frame.columns)[:len(censored_edges.EDGE_COLUMNS)] == list(
        censored_edges.EDGE_COLUMNS
    )


def test_the_spec_writes_both_frames_as_one_relationship_type():
    """Two frames, one type, one merge key: the whole reason this works."""
    from mmp_kg.utils import neo4j_loader

    types = {item["type"] for item in mmpdb_utils.CENSORED_SPEC}
    assert types == {"MMP_RULE_ENVIRONMENT", "PROPERTY_DELTA_BOUND"}
    assert mmpdb_utils.CENSORED_SPEC[0]["type"] == "MMP_RULE_ENVIRONMENT"
    assert "MMP_RULE_ENVIRONMENT" in neo4j_loader.TYPE_MERGE_KEYS
    # Declared in the graph spec, so its CSV path is validated up front.
    assert mmpdb_utils.CENSORED_SPEC[0] in mmpdb_utils.GRAPH_SPEC


@pytest.mark.parametrize("name", [censored_edges.CENSORED_EDGE_QUERY])
def test_the_censored_frame_is_attributed_like_the_statistics(name):
    assert name in provenance.RULE_FRAMES
    assert "get_fragment_fragment_edges" in provenance.RULE_FRAMES


def test_bound_orientation_and_absence(tmp_path):
    record = _record([
        (1, FLOOR, 7, "="), (2, FLOOR, 3, "<"), (3, FLOOR, 150, ">"),
        (4, FLOOR, 2, "<"), (5, FLOOR, 160, ">"), (6, FLOOR, 7, "="),
    ], tmp_path)
    pairs = pd.DataFrame([
        ("2", "1"), ("1", "2"), ("3", "2"), ("2", "6"),
        ("2", "4"), ("3", "5"), ("1", "6"), ("1", "7"),
    ], columns=["compound1", "compound2"])
    values = pd.DataFrame({"start_id": ["1", "6"], "value": 7, "property_name": FLOOR_PROPERTY})
    result = censored_edges.delta_bounds(record, pairs, values, [FLOOR_PROPERTY])
    assert list(zip(result.start_id, result.end_id, result.direction, strict=True)) == [
        ("1", "2", "upper"), ("2", "3", "lower"), ("2", "6", "lower"),
    ]
    assert result.bound.tolist() == pytest.approx([-4, 147, 4], rel=1e-9)


def test_bound_scales_and_domains(tmp_path):
    from dataclasses import replace
    from math import log10

    record = _record([(1, FLOOR, 50, "="), (2, FLOOR, 10, "<"),
                      (3, FLOOR, 0, ">"), (4, FLOOR, 0.01, ">")], tmp_path)
    pairs = pd.DataFrame({"compound1": "1", "compound2": ["2", "3", "4"]})
    name = FLOOR_PROPERTY + "__log"
    z = FLOOR_PROPERTY + "__z"
    for transform, exact, expected in [
        (property_scaling.LOG10, log10(50), [log10(10 / 50), log10(0.01 / 50)]),
        (property_scaling.LOGIT, 0, [log10(1 / 9), log10(1 / 999), log10(1 / 999)]),
    ]:
        values = pd.DataFrame({"start_id": "1", "value": exact, "property_name": [name, z]})
        result = censored_edges.delta_bounds(
            replace(record, transforms={FLOOR_PROPERTY: transform}), pairs, values, [name, z]
        )
        assert set(result.scale) == {"log"}
        assert result.direction.tolist() == ["upper"] + ["lower"] * (len(expected) - 1)
        assert result.bound.tolist() == pytest.approx(expected, rel=1e-9)


def test_rule_batches_preserve_annotations_and_csv(delta_mmpdb, tmp_path, monkeypatch):
    from mmp_kg.connectors import mmpdb_sql
    from mmp_kg.utils import endpoints
    from mmp_kg.utils.rule_batches import RuleBatches

    rows = [("A", FLOOR, 7.0, None), ("B", FLOOR, 4.0, None), ("C", FLOOR, 3.0, "<")]
    database = delta_mmpdb(
        ["A", "B", "C"],
        [(1, 1, 2, 1), (2, 1, 2, 1), (2, 1, 3, 1), (3, 1, 3, 1)],
        [FLOOR_PROPERTY], [(1, 1, 7.0), (2, 1, 4.0)],
        statistics=[(1, 1, 1, -3.0), (2, 1, 1, -3.0)],
    )
    settings = Settings(temp_dir=tmp_path)
    build = endpoints.BuildEndpoints.from_assay_data(_assay_data(rows))
    options = {
        "settings": settings, "documents": provenance.BuildDocuments(("A", "B")),
        "build_endpoints": build, "censored": _record(rows, tmp_path), "write_csv": True,
    }
    mmpdb_utils.export_graph_elements(database, **options)
    expected = {p.name: p.read_bytes() for p in tmp_path.glob("*.csv")}
    monkeypatch.setattr(mmpdb_sql, "QUERY_ROWS", 1)
    frames = mmpdb_utils.export_graph_elements(database, **options)
    rules = frames[mmpdb_utils.RULE_QUERY]
    assert isinstance(rules, RuleBatches)
    assert len(rules) == 2
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.csv")} == expected
    assert len(frames[censored_edges.CENSORED_EDGE_QUERY]) == 1
    assert len(frames["get_endpoint_nodes"]) == len(frames["get_property_endpoint_edges"]) == 1
    assert len(frames["get_document_nodes"]) == 2
    measured = pd.concat(rules.batches()).sort_values("radius")
    assert measured["censored_pairs"].tolist() == [0, 1]
    assert measured[censored_edges.DECREASE].tolist() == [0, 1]
    assert measured["documents"].tolist() == [["A", "B"]] * 2
    assert measured[endpoints.ENDPOINT_KEY].tolist() == [build.columns[FLOOR_PROPERTY].endpoint] * 2

    plain = mmpdb_utils.export_graph_elements(database, settings)[mmpdb_utils.RULE_QUERY]
    for batch in plain.batches():
        assert batch[["censored_pairs", *censored_edges.DIRECTION_COLUMNS]].isna().all().all()
