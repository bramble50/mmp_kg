"""The paired comparison, which is what keeps "lower" from reading as "better".

Loaded by path, because ``tools/`` is a scripts directory rather than a
package, and with the bytecode cache bypassed: a mutation run reloads the same
path within the same second, and a stale ``.pyc`` would score a mutation
against the previous bytes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def compare_arms():
    path = ROOT / "tools" / "compare_arms.py"
    spec = importlib.util.spec_from_file_location("_tools_compare_arms", path)
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module


def _frame(delta, left, right, endpoint="e1", *, shared=False):
    """Rows of one endpoint, each pair on its own two compounds by default.

    ``shared=True`` instead puts every row on one compound, which makes the
    whole endpoint a single component of the compound-sharing graph.
    """
    count = len(delta)
    return pd.DataFrame(
        {
            "endpoint_key": endpoint,
            "from_id": ["C0"] * count if shared else [f"A{i}" for i in range(count)],
            "to_id": ["C1"] * count if shared else [f"B{i}" for i in range(count)],
            "delta": delta,
            "pred_gnn_endpoint": left,
            "pred_fragment_pair_mean": right,
        }
    )


def test_the_difference_is_paired_row_by_row(compare_arms):
    """Not a difference of two means over two sets of rows.

    The rows differ enormously among themselves -- a LogD delta and an IC50
    delta are not comparable quantities -- so an unpaired comparison measures
    mostly which rows each arm happened to answer. Pairing removes that and
    leaves the difference between the arms. Here one arm is wrong by 1.0 on
    every row and the other by 0.5, whatever the row's own size.
    """
    delta = np.array([0.0, 10.0, -40.0, 100.0])
    # Both arms' errors vary from row to row, and vary together: each is wrong
    # by half as much again as the row before. Only a comparison that subtracts
    # row by row sees the constant half-unit between them; one that subtracts
    # the other arm's *mean* error sees the spread of the rows instead.
    size = np.array([1.0, 3.0, 5.0, 7.0])
    result = compare_arms.paired_difference(
        _frame(delta, delta + size, delta + size - 0.5),
        "gnn (endpoint)",
        "fragment_pair_mean",
        resamples=200,
        seed=0,
    )
    assert result["n"] == 4
    assert result["difference"] == pytest.approx(0.5)
    # Every row carries the same difference, so no resample can disagree.
    assert result["low"] == pytest.approx(0.5)
    assert result["high"] == pytest.approx(0.5)


def test_a_row_only_one_arm_answered_is_not_compared(compare_arms):
    """Comparing an arm's answer against a blank is not a comparison.

    An arm that declines a row has not been beaten on it, and scoring the other
    arm's error there against nothing would make declining look like losing.
    """
    delta = np.array([1.0, 2.0, 3.0])
    frame = _frame(delta, np.array([1.5, 2.5, 3.5]), np.array([1.1, np.nan, np.nan]))
    result = compare_arms.paired_difference(
        frame, "gnn (endpoint)", "fragment_pair_mean", resamples=200, seed=0
    )
    assert result["n"] == 1
    assert result["difference"] == pytest.approx(0.4)


def test_an_interval_holding_nought_is_reported_as_one(compare_arms):
    """The point of the tool: a lower mean that the rows do not distinguish.

    One arm is better on half the rows by the same amount it is worse on the
    other half, with a hair's width of mean difference, so the interval must
    span nought rather than reporting a winner.
    """
    even = np.arange(200) % 2 == 0
    delta = np.zeros(200)
    left = np.where(even, 0.5, 1.5)
    right = np.where(even, 1.5, 0.5)
    result = compare_arms.paired_difference(
        _frame(delta, left, right), "gnn (endpoint)", "fragment_pair_mean",
        resamples=2000, seed=0,
    )
    assert result["difference"] == pytest.approx(0.0, abs=1e-9)
    assert result["low"] < 0 < result["high"]
    # And a genuine, consistent advantage is not reported as a draw.
    clear = compare_arms.paired_difference(
        _frame(delta, np.full(200, 0.5), np.full(200, 1.5)),
        "gnn (endpoint)", "fragment_pair_mean", resamples=2000, seed=0,
    )
    assert clear["high"] < 0


def test_an_arms_column_is_the_one_the_runner_wrote(compare_arms):
    """An arm read from the wrong column compares nothing, silently."""
    assert compare_arms.column_of("gnn (endpoint + assay)") == "pred_gnn_endpoint_with_assay"
    assert compare_arms.column_of("gnn (assay)") == "pred_gnn_assay"
    assert compare_arms.column_of("fragment_pair_mean") == "pred_fragment_pair_mean"
    assert (
        compare_arms.column_of("fragment_pair_mean (endpoint)")
        == "pred_fragment_pair_mean_endpoint"
    )


def test_every_endpoint_is_compared_on_its_own_rows(compare_arms):
    """One table row per (endpoint, arm), and no endpoint pooled into another.

    Supervision is spread unevenly enough here that a figure over the pooled
    rows would be the largest endpoint's figure wearing a hat.
    """
    frame = pd.concat(
        [
            _frame(np.array([1.0, 2.0]), np.array([1.5, 2.5]), np.array([1.1, 2.1]), "big"),
            _frame(np.array([5.0]), np.array([5.1]), np.array([5.9]), "small"),
        ],
        ignore_index=True,
    )
    table = compare_arms.compare(
        frame, ["gnn (endpoint)"], "fragment_pair_mean", resamples=200, seed=0
    )
    assert list(table["endpoint_key"]) == ["big", "small"]
    assert list(table["n"]) == [2, 1]
    assert table.loc[table["endpoint_key"] == "small", "difference"].iloc[0] < 0


def test_an_endpoint_with_no_shared_rows_is_left_out_rather_than_scored(compare_arms):
    """Nought shared rows is not a difference of nought."""
    frame = _frame(np.array([1.0]), np.array([1.5]), np.array([np.nan]))
    result = compare_arms.paired_difference(
        frame, "gnn (endpoint)", "fragment_pair_mean", resamples=200, seed=0
    )
    assert result == {
        "n": 0, "groups": 0, "difference": None, "low": None, "high": None
    }
    assert compare_arms.compare(
        frame, ["gnn (endpoint)"], "fragment_pair_mean", resamples=200, seed=0
    ).empty


def test_rows_sharing_a_compound_are_one_group(compare_arms):
    """The dependence the interval has to respect.

    Pairs built from one compound carry that compound's measurement error and
    its fragments into their own error, so their errors move together. The
    grouping follows chains: A-B and B-C share B, so A-B, B-C and anything
    reached from them are one group however long the chain.
    """
    frame = pd.DataFrame(
        {
            "from_id": ["A", "B", "C", "X", "P"],
            "to_id": ["B", "C", "D", "Y", "Q"],
        }
    )
    groups = compare_arms.compound_components(frame)
    assert len(groups) == 5
    # A-B, B-C and C-D are one chain; X-Y and P-Q are separate.
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]
    assert groups[4] not in {groups[0], groups[3]}
    assert len(set(groups)) == 3


def test_a_dependent_endpoint_gets_a_wider_interval_than_an_independent_one(
    compare_arms,
):
    """The whole reason the unit is a group and not a row.

    The same 60 errors, with the same mean, resampled two ways: as 60
    independent pairs, and as 60 pairs that all share one compound. The second
    is one observation repeated, not sixty, and the interval has to say so.
    """
    generator = np.random.default_rng(0)
    delta = np.zeros(60)
    noise = generator.normal(0.0, 1.0, 60)
    left, right = np.abs(noise) + 0.1, np.abs(noise)

    independent = compare_arms.paired_difference(
        _frame(delta, left, right),
        "gnn (endpoint)", "fragment_pair_mean", resamples=4000, seed=0,
    )
    dependent = compare_arms.paired_difference(
        _frame(delta, left, right, shared=True),
        "gnn (endpoint)", "fragment_pair_mean", resamples=4000, seed=0,
    )

    assert independent["groups"] == 60
    assert dependent["groups"] == 1
    assert independent["difference"] == pytest.approx(dependent["difference"])
    # One group resampled with replacement is always the same group, so the
    # interval collapses onto the point estimate: nothing is being estimated.
    assert dependent["low"] == pytest.approx(dependent["high"])
    assert independent["low"] < independent["high"]


def test_resampling_rows_understates_the_uncertainty(compare_arms):
    """What ``--cluster rows`` is kept for, and what it costs.

    Forty rows in four groups of ten, each group carrying its own offset. Row
    resampling treats the forty as forty observations and gives an interval far
    tighter than the four groups support.
    """
    offsets = np.repeat([-1.0, -0.5, 0.5, 1.0], 10)
    frame = pd.DataFrame(
        {
            "endpoint_key": "e1",
            "from_id": np.repeat([f"G{i}" for i in range(4)], 10),
            "to_id": [f"T{i}" for i in range(40)],
            "delta": np.zeros(40),
            "pred_gnn_endpoint": np.abs(offsets),
            "pred_fragment_pair_mean": 0.0,
        }
    )
    by_row = compare_arms.paired_difference(
        frame, "gnn (endpoint)", "fragment_pair_mean",
        resamples=4000, seed=0, cluster="rows",
    )
    by_group = compare_arms.paired_difference(
        frame, "gnn (endpoint)", "fragment_pair_mean",
        resamples=4000, seed=0, cluster="compounds",
    )
    assert by_row["groups"] == 40
    assert by_group["groups"] == 4
    # Both are resamples, not point estimates: a "bootstrap" that draws the
    # same rows every time reports an interval of width nought and would pass
    # the comparison below for the wrong reason.
    assert by_row["high"] > by_row["low"]
    assert by_group["high"] > by_group["low"]
    assert (by_group["high"] - by_group["low"]) > 2 * (by_row["high"] - by_row["low"])


def test_a_big_component_counts_for_its_rows_and_not_for_one(compare_arms):
    """A resample's mean is over its rows, not over its components.

    Three components of a hundred rows at nought error, and one component of a
    single row at ten. Averaging the four components' own means would weigh
    that one row like a hundred.
    """
    big = 100
    frame = pd.DataFrame(
        {
            "endpoint_key": "e1",
            "from_id": np.concatenate([np.repeat(["P", "Q", "R"], big), ["S"]]),
            "to_id": [f"T{index}" for index in range(3 * big + 1)],
            "delta": np.zeros(3 * big + 1),
            "pred_gnn_endpoint": np.concatenate([np.zeros(3 * big), [10.0]]),
            "pred_fragment_pair_mean": 0.0,
        }
    )
    result = compare_arms.paired_difference(
        frame, "gnn (endpoint)", "fragment_pair_mean",
        resamples=20000, seed=0, cluster="compounds",
    )
    assert result["groups"] == 4
    assert result["difference"] == pytest.approx(10.0 / (3 * big + 1))
    assert result["low"] == pytest.approx(0.0, abs=1e-9)
    # Drawing four components with replacement, the draw at the top of the
    # interval holds the singleton three times and one big component: 30 over
    # 103 rows, which is 0.29. Averaging the components' own means instead
    # would report 7.5 there.
    assert result["high"] == pytest.approx(30.0 / (big + 3), abs=1e-6)


def test_an_endpoint_of_too_few_groups_is_set_aside(compare_arms):
    """A bootstrap over a handful of units is not evidence, and is not shown."""
    delta = np.zeros(30)
    frame = _frame(delta, np.full(30, 0.5), np.zeros(30), shared=True)
    assert compare_arms.compare(
        frame, ["gnn (endpoint)"], "fragment_pair_mean",
        resamples=200, seed=0, min_groups=20,
    ).empty
    kept = compare_arms.compare(
        frame, ["gnn (endpoint)"], "fragment_pair_mean",
        resamples=200, seed=0, min_groups=1,
    )
    assert list(kept["groups"]) == [1]


def test_an_unknown_cluster_unit_is_refused_rather_than_guessed(compare_arms):
    frame = _frame(np.zeros(4), np.full(4, 0.5), np.zeros(4))
    with pytest.raises(ValueError, match="cluster must be"):
        compare_arms.paired_difference(
            frame, "gnn (endpoint)", "fragment_pair_mean",
            resamples=10, seed=0, cluster="scaffolds",
        )
