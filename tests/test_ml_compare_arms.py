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


def _frame(delta, left, right, endpoint="e1"):
    return pd.DataFrame(
        {
            "endpoint_key": endpoint,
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
    assert result == {"n": 0, "difference": None, "low": None, "high": None}
    assert compare_arms.compare(
        frame, ["gnn (endpoint)"], "fragment_pair_mean", resamples=200, seed=0
    ).empty
