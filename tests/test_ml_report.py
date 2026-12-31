"""Per-endpoint reporting, and the censoring the labels carry.

Two claims are pinned here. That a baseline which declines to answer is counted
as declining rather than scored as having answered nought -- the opposite would
flatter it on exactly the pairs it knows least about. And that the censored
share is summed at one radius, because every pair has an environment at each
radius it was indexed at and summing over all six would inflate the counts
about sixfold while leaving the ratio looking the same.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmp_kg.ml import report


def test_metrics_drop_an_unanswered_row_and_count_it():
    actual = pd.Series([1.0, 2.0, 3.0])
    predicted = pd.Series([1.0, 2.0, np.nan])
    scored = report.metrics(actual, predicted)
    assert scored["n"] == 2
    assert scored["n_unanswered"] == 1
    assert scored["mae"] == pytest.approx(0.0)


def test_metrics_are_mae_and_rmse_and_not_each_other():
    """RMSE exceeds MAE whenever the errors differ in size, so a run that
    reports the two as equal has computed one of them twice."""
    actual = pd.Series([0.0, 0.0])
    predicted = pd.Series([1.0, 3.0])
    scored = report.metrics(actual, predicted)
    assert scored["mae"] == pytest.approx(2.0)
    assert scored["rmse"] == pytest.approx(np.sqrt(5.0))


def test_metrics_of_nothing_are_not_nought():
    scored = report.metrics(pd.Series([1.0]), pd.Series([np.nan]))
    assert scored["n"] == 0
    assert np.isnan(scored["mae"])


def test_per_endpoint_reports_one_row_per_endpoint_and_arm():
    frame = pd.DataFrame(
        [
            {"endpoint_key": "LogD", "delta": 1.0, "pred_a": 1.0, "pred_b": 2.0},
            {"endpoint_key": "CL", "delta": 2.0, "pred_a": 0.0, "pred_b": 2.0},
        ]
    )
    scored = report.per_endpoint(frame, {"a": "pred_a", "b": "pred_b"})
    assert len(scored) == 4
    assert set(scored["endpoint_key"]) == {"LogD", "CL"}
    assert set(scored["baseline"]) == {"a", "b"}
    # Every row carries its own test-set size, which is the point of reporting
    # per endpoint at all.
    assert set(scored["n"]) == {1}


def test_the_censored_share_is_summed_at_one_radius_only():
    statistics = pd.DataFrame(
        [
            {"rule_key": "r|e|0|p_log", "rule_environment_key": "r|e|0",
             "property_name": "p_log", "radius": 0, "count": 3,
             "censored_pairs": 1},
            {"rule_key": "r|e|1|p_log", "rule_environment_key": "r|e|1",
             "property_name": "p_log", "radius": 1, "count": 3,
             "censored_pairs": 1},
        ]
    )
    endpoint_of = pd.Series({"p_log": "LogD"})
    shared = report.censored_share(statistics, endpoint_of)
    assert len(shared) == 1
    assert shared["measured_pairs"].iloc[0] == 3
    assert shared["censored_pairs"].iloc[0] == 1
    assert shared["censored_share"].iloc[0] == pytest.approx(0.25)
    assert shared["scope"].iloc[0] == "build"


def test_a_null_censoring_record_is_not_read_as_nought_lost():
    """``censored_pairs`` is null where the build did not count, which is not a
    claim that nothing was blocked.

    ``censored_edges.clear_counts`` gives the column three readings on purpose:
    nought is counted and nothing was blocked, a positive number is counted,
    and null is *not counted by the build that wrote these statistics*. Summing
    a null as nought collapses the third into the first, and it does so in the
    one column whose job is to warn the reader that the labels are a biased
    sample -- so an endpoint with no counted row reports an unknown share, not
    a clean one.
    """
    statistics = pd.DataFrame(
        [
            {"rule_key": "r|e|0|p_log", "rule_environment_key": "r|e|0",
             "property_name": "p_log", "radius": 0, "count": 4,
             "censored_pairs": None},
        ]
    )
    shared = report.censored_share(statistics, pd.Series({"p_log": "LogD"}))
    assert pd.isna(shared["censored_share"].iloc[0])
    assert shared["rule_environments_counted"].iloc[0] == 0
    assert shared["rule_environments_uncounted"].iloc[0] == 1
    assert shared["censoring_coverage"].iloc[0] == pytest.approx(0.0)


def test_a_partly_counted_endpoint_is_scored_on_what_was_counted_and_flagged():
    """Where some of an endpoint's rule environments were counted and some were
    not, the share is what the counted ones say and the coverage says how much
    of the endpoint that is. The uncounted rows are neither summed as nought
    nor allowed to make the whole endpoint unknown."""
    statistics = pd.DataFrame(
        [
            {"rule_key": "r|e|0|p_log", "rule_environment_key": "r|e|0",
             "property_name": "p_log", "radius": 0, "count": 6,
             "censored_pairs": 2},
            {"rule_key": "s|e|0|p_log", "rule_environment_key": "s|e|0",
             "property_name": "p_log", "radius": 0, "count": 90,
             "censored_pairs": None},
        ]
    )
    shared = report.censored_share(statistics, pd.Series({"p_log": "LogD"}))
    assert shared["censored_share"].iloc[0] == pytest.approx(2 / 8)
    assert shared["censoring_coverage"].iloc[0] == pytest.approx(0.5)
    # The 90 measured pairs of the uncounted rule are not in the denominator:
    # a share of 2/98 would read as a well-measured endpoint on the strength of
    # rows that say nothing about censoring either way.
    assert shared["measured_pairs"].iloc[0] == 6


def test_the_censored_share_can_be_restricted_to_the_training_rules():
    statistics = pd.DataFrame(
        [
            {"rule_key": "r|e|0|p_log", "rule_environment_key": "r|e|0",
             "property_name": "p_log", "radius": 0, "count": 2,
             "censored_pairs": 8},
            {"rule_key": "s|e|0|p_log", "rule_environment_key": "s|e|0",
             "property_name": "p_log", "radius": 0, "count": 10,
             "censored_pairs": 0},
        ]
    )
    pair_rules = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "rule_environment_key": "r|e|0",
          "radius": 0}]
    )
    train = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 1.0}]
    )
    shared = report.censored_share(
        statistics, pd.Series({"p_log": "LogD"}),
        pair_rules=pair_rules, train_pairs=train,
    )
    assert shared["scope"].iloc[0] == "training rules"
    assert shared["censored_share"].iloc[0] == pytest.approx(0.8)


def test_the_baseline_table_carries_the_censored_share_beside_the_metric():
    scores = pd.DataFrame(
        [{"endpoint_key": "LogD", "baseline": "a", "n": 10, "n_unanswered": 0,
          "mae": 0.5, "rmse": 0.7}]
    )
    censoring = pd.DataFrame(
        [{"endpoint_key": "LogD", "censored_share": 0.2, "censored_pairs": 4,
          "censoring_coverage": 1.0, "scope": "training rules"}]
    )
    table = report.baseline_table(scores, censoring, split="scaffold")
    assert table["split"].iloc[0] == "scaffold"
    assert table["censored_share"].iloc[0] == pytest.approx(0.2)


def test_the_rst_table_rules_match_the_widest_cell():
    """A malformed table is a docs warning, and the docs build treats warnings
    as errors, so the underline cannot be allowed to come up short."""
    table = pd.DataFrame(
        [{"endpoint_key": "a_very_long_endpoint_key_indeed", "mae": 0.123456}]
    )
    rendered = report.as_rst(table)
    lines = rendered.splitlines()
    assert lines[0] == lines[2] == lines[-1]
    assert len(lines[0]) >= len("a_very_long_endpoint_key_indeed")
    assert "0.1235" in rendered


def test_a_pipe_in_a_cell_is_escaped():
    """An endpoint key is ``type|units|organism``, so every row of a table of
    this graph's endpoints carries two pipes; unescaped they split the row into
    the wrong number of cells and the table renders as rubble."""
    table = pd.DataFrame([{"endpoint_key": "logd7.4|(unknown)|(unknown)", "mae": 0.5}])
    rendered = report.as_markdown(table)
    assert r"logd7.4\|(unknown)\|(unknown)" in rendered
    row = rendered.splitlines()[-1]
    assert row.replace(r"\|", "").count("|") == 3  # two columns, three cell walls


def test_the_markdown_table_has_a_header_rule_per_column():
    table = pd.DataFrame([{"a": 1, "b": 2.0}])
    lines = report.as_markdown(table).splitlines()
    assert lines[1].count("---") == 2


def test_a_rule_is_matched_whichever_way_its_pair_is_stored():
    """``MEASURED_PAIR`` keeps mmpdb's direction and ``PROPERTY_DELTA`` the
    string ordering of the two ids, and on the five-document build the two
    disagree for 50.1% of the pair-rule rows. Matching them directed drops
    about half the training pairs' rule environments while still labelling the
    result ``training rules``, so the share describes a set it does not name."""
    statistics = pd.DataFrame([
        {"rule_key": "r1", "rule_environment_key": "e1", "property_name": "p",
         "radius": 0, "count": 8, "censored_pairs": 2},
        {"rule_key": "r2", "rule_environment_key": "e2", "property_name": "p",
         "radius": 0, "count": 90, "censored_pairs": 0},
    ])
    # The delta is canonical: A1 < A2. The pair rule runs the other way, which
    # is what mmpdb's own direction does half the time.
    train_pairs = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "property_name": "p"}]
    )
    pair_rules = pd.DataFrame(
        [{"from_id": "A2", "to_id": "A1", "rule_environment_key": "e1",
          "radius": 0}]
    )
    shares = report.censored_share(
        statistics, pd.Series({"p": "end|unit|org"}),
        pair_rules=pair_rules, train_pairs=train_pairs,
    )
    assert list(shares["scope"]) == ["training rules"]
    # Only e1's rule environment is the training pair's, so the share is 2/10
    # and not the whole build's 2/100.
    assert shares["censored_share"].iloc[0] == pytest.approx(0.2)


def test_an_endpoint_table_keeps_its_schema_when_no_arm_answers():
    """A split where nothing can be predicted is an outcome, not an error: on a
    single-document graph every fold of a document split is empty. A frame with
    no columns would turn that into a KeyError in ``baseline_table`` and take
    the other split's finished results down with it."""
    scored = pd.DataFrame({"endpoint_key": ["a|b|c"], "delta": [0.5]})
    scores = report.per_endpoint(scored, {})
    assert list(scores.columns) == [
        "endpoint_key", "baseline", "n", "n_unanswered", "mae", "rmse",
    ]
    assert scores.empty

    censoring = report.censored_share(
        pd.DataFrame(
            columns=["rule_key", "rule_environment_key", "property_name",
                     "radius", "count", "censored_pairs"]
        ).astype({"censored_pairs": "float64"}),
        pd.Series(dtype="object"),
    )
    table = report.baseline_table(scores, censoring, split="document")
    assert table.empty
    assert "censored_share" in table.columns


def test_an_endpoint_nothing_counted_survives_pooling_as_unknown():
    """An all-null censoring column must reach the output as unknown.

    A column of nothing but nulls arrives as ``object``, a grouped sum turns it
    into nought, and dividing by the nought total raised ``ZeroDivisionError``
    and took the whole run with it. Masking the denominator before the division
    rather than after it is what fixes that: a vectorised ``where`` evaluates
    both branches, so the division happens even for the rows the mask discards.
    """
    statistics = pd.DataFrame(
        [
            {"rule_key": "r|e|0|p_log", "rule_environment_key": "r|e|0",
             "property_name": "p_log", "radius": 0, "count": 4,
             "censored_pairs": None},
        ]
    )
    per_fold = report.censored_share(statistics, pd.Series({"p_log": "LogD"}))
    pooled = report.pooled_censored_share([per_fold, per_fold])

    assert pd.isna(pooled["censored_share"].iloc[0])
    # Missing, not nought: nought would say the folds counted and found nothing
    # blocked, which is the claim this column exists to avoid making.
    assert pd.isna(pooled["censored_pairs"].iloc[0])
    assert pd.isna(pooled["measured_pairs"].iloc[0])
    assert pooled["censoring_coverage"].iloc[0] == pytest.approx(0.0)
    assert int(pooled["rule_environments_uncounted"].iloc[0]) == 2


def test_a_fold_whose_pairs_reach_no_rule_reports_nothing_not_the_build():
    """Skipping the join on an empty key set reports the build as the fold.

    A fold can have training pairs and still reach no rule environment at
    radius 0. Leaving the statistics unfiltered there, and then pooling, labels
    the whole build's censoring "training rules, pooled over folds" -- the
    figure is eleven times out on a real split and nothing in the output says
    so. An empty answer is the honest one: this fold saw no rule environment.
    """
    statistics = pd.DataFrame(
        [
            {"rule_key": "r|e|0|p_log", "rule_environment_key": "r|e|0",
             "property_name": "p_log", "radius": 0, "count": 2,
             "censored_pairs": 8},
        ]
    )
    train = pd.DataFrame([{"from_id": "Z1", "to_id": "Z2", "property_name": "p_log"}])
    unrelated = pd.DataFrame(
        [{"from_id": "Q1", "to_id": "Q2", "rule_environment_key": "r|e|0",
          "radius": 0}]
    )
    shares = report.censored_share(
        statistics, pd.Series({"p_log": "LogD"}),
        pair_rules=unrelated, train_pairs=train,
    )
    assert shares.empty

    # And the scope a fold reports is carried through pooling rather than
    # overwritten: a build-wide fallback stays a build-wide figure.
    build_wide = report.censored_share(statistics, pd.Series({"p_log": "LogD"}))
    assert list(build_wide["scope"]) == ["build"]
    pooled = report.pooled_censored_share([build_wide])
    assert list(pooled["scope"]) == ["build, pooled over folds"]


def test_a_share_of_nothing_is_missing_rather_than_infinite():
    """``_share``'s own contract, pinned where the reasoning is.

    The denominator is masked before the division, not after it. Dividing first
    and masking second still divides: a float column gives infinity, and an
    object column -- which is what a censoring count of nothing but nulls
    arrives as -- raises ``ZeroDivisionError`` and takes the run with it. The
    callers coerce and keep missing counts missing, so this guard is the second
    line rather than the first; it is tested here directly because an
    end-to-end test of it now passes either way, which is exactly the kind of
    guard that quietly stops being load-bearing.
    """
    share = report._share(pd.Series([1.0, 2.0, 0.0]), pd.Series([0.0, 4.0, 0.0]))
    assert pd.isna(share.iloc[0])
    assert share.iloc[1] == pytest.approx(0.5)
    assert pd.isna(share.iloc[2])

    # An object column is the shape that raised, and the numerator has to be
    # present for the division to reach the zero: with a missing numerator the
    # answer is NaN whether the mask is there or not, so that case alone would
    # pass against a regression that divides first and masks afterwards.
    present = pd.Series([1.0], dtype="object")
    zero = pd.Series([0], dtype="object")
    with pytest.raises(ZeroDivisionError):
        present / zero
    assert pd.isna(report._share(present, zero).iloc[0])
    missing = pd.Series([None], dtype="object")
    assert pd.isna(report._share(missing, zero).iloc[0])

    # ``counted`` overrides the arithmetic: unknown is not nought.
    counted = report._share(
        pd.Series([0.0]), pd.Series([10.0]), pd.Series([0])
    )
    assert pd.isna(counted.iloc[0])
