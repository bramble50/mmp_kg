"""Tests for ``tools/render_ml_table.py``.

The renderer is the last thing between a run's JSON and a figure quoted in a
report, so a silent fault here is a misreported result rather than a crash: a
column labelled with one arm and filled from another, or an arm's error shown
beside a row count that belongs to a different arm. Both are tested.

The script is loaded by path rather than imported, as the other ``tools``
tests in this repository do, because ``tools`` is not a package.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[1] / "tools" / "render_ml_table.py"


def _load():
    spec = importlib.util.spec_from_file_location("render_ml_table", _PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def renderer():
    return _load()


def _row(endpoint: str, baseline: str, n: int, mae: float, rmse: float) -> dict:
    return {
        "split": "scaffold",
        "endpoint_key": endpoint,
        "baseline": baseline,
        "n": n,
        "n_unanswered": 0,
        "mae": mae,
        "rmse": rmse,
        "censored_share": 0.25,
        "censored_pairs": 4,
        "scope": "training rules",
    }


def test_each_arms_error_lands_under_its_own_heading(renderer):
    table = pd.DataFrame([
        _row("logd7.4|(unknown)|(unknown)", "global_mean", 100, 0.8, 1.1),
        _row("logd7.4|(unknown)|(unknown)", "descriptor_gbm", 100, 0.6, 0.9),
    ])
    wide = renderer.wide(table, ["global_mean", "descriptor_gbm"])
    assert wide.loc[0, "MAE (a) mean"] == 0.8
    assert wide.loc[0, "MAE (c) GBM"] == 0.6
    assert wide.loc[0, "RMSE (a) mean"] == 1.1
    assert wide.loc[0, "RMSE (c) GBM"] == 0.9


def test_an_arm_scored_on_fewer_rows_carries_its_own_count(renderer):
    """``mmpdb predict`` runs on a capped sample and declines the pairs whose
    rule it never saw, so its MAE is over a subset. Shown beside a single ``n``
    taken from another arm it would read as the same comparison, which is the
    one way this table can mislead without being wrong anywhere."""
    table = pd.DataFrame([
        _row("ppb|%|homo sapiens", "global_mean", 819, 0.497, 0.667),
        _row("ppb|%|homo sapiens", "mmpdb_predict", 218, 0.384, 0.558),
    ])
    wide = renderer.wide(table, ["global_mean", "mmpdb_predict"])
    assert wide.loc[0, "n"] == 819
    assert wide.loc[0, "n (d) mmpdb"] == 218
    assert "n (a) mean" not in wide.columns


def test_the_arms_are_ordered_as_asked_and_absent_ones_dropped(renderer):
    table = pd.DataFrame([
        _row("a|b|c", "descriptor_gbm", 10, 0.1, 0.2),
        _row("a|b|c", "global_mean", 10, 0.3, 0.4),
    ])
    wide = renderer.wide(table, ["descriptor_gbm", "global_mean", "mmpdb_predict"])
    assert list(wide.columns) == [
        "endpoint_key", "n", "censored",
        "MAE (c) GBM", "RMSE (c) GBM",
        "MAE (a) mean", "RMSE (a) mean",
    ]


def test_endpoints_are_ordered_by_test_set_size(renderer):
    table = pd.DataFrame([
        _row("small|b|c", "global_mean", 10, 0.1, 0.2),
        _row("large|b|c", "global_mean", 900, 0.3, 0.4),
    ])
    wide = renderer.wide(table, ["global_mean"])
    assert list(wide["endpoint_key"]) == ["large|b|c", "small|b|c"]


def test_an_arm_whose_name_holds_a_comma_can_still_be_selected(
    renderer, tmp_path, capsys
):
    """``fragment_pair_mean (endpoint, covered)`` has a comma in its name. An
    arm the caller asked for and did not get is the one failure mode of this
    script that leaves no trace in its output: the column is simply absent and
    the table beneath the heading looks complete."""
    payload = {
        "splits": [
            {
                "split": "document",
                "rows_scored": 50,
                "table": [
                    _row("a|b|c", "global_mean (endpoint)", 50, 1.0, 1.0),
                    _row(
                        "a|b|c", "fragment_pair_mean (endpoint, covered)",
                        50, 2.0, 2.0,
                    ),
                ],
            }
        ]
    }
    results = tmp_path / "run.json"
    results.write_text(json.dumps(payload), encoding="utf-8")
    assert renderer.main([
        str(results),
        "--arms", "global_mean (endpoint);fragment_pair_mean (endpoint, covered)",
    ]) == 0
    printed = capsys.readouterr().out
    assert "MAE (b) rule, pooled, covered" in printed
    assert "| 50 | 0.25 | 1 | 1 | 2 | 2 |" in printed


@pytest.mark.parametrize(
    ("selection", "key"),
    [
        ("main", "table"),
        ("mmpdb", "mmpdb_subset_table"),
        ("covered", "covered_subset_table"),
        ("covered-pooled", "pooled_covered_subset_table"),
    ],
)
def test_each_table_selection_reads_its_own_records(
    renderer, tmp_path, capsys, selection, key
):
    """The three tables are scored on three different row sets. Rendering one
    under another's name would put a subset's figure where the whole held-out
    set's belongs, with nothing in the output to show it."""
    payload = {
        "splits": [
            {
                "split": "scaffold",
                "rows_scored": 100,
                "table": [_row("a|b|c", "global_mean", 100, 1.0, 1.0)],
                "mmpdb_subset_table": [_row("a|b|c", "global_mean", 20, 2.0, 2.0)],
                "covered_subset_table": [_row("a|b|c", "global_mean", 30, 3.0, 3.0)],
                "pooled_covered_subset_table": [
                    _row("a|b|c", "global_mean", 40, 4.0, 4.0)
                ],
            }
        ]
    }
    results = tmp_path / "run.json"
    results.write_text(json.dumps(payload), encoding="utf-8")
    rows, error = {
        "table": (100, 1), "mmpdb_subset_table": (20, 2),
        "covered_subset_table": (30, 3), "pooled_covered_subset_table": (40, 4),
    }[key]
    assert renderer.main([str(results), "--table", selection]) == 0
    printed = capsys.readouterr().out
    assert f"| {rows} | 0.25 | {error} | {error} |" in printed


def test_a_missing_subset_table_says_so_rather_than_rendering_nothing(
    renderer, tmp_path, capsys
):
    payload = {
        "splits": [
            {
                "split": "document",
                "rows_scored": 100,
                "table": [_row("a|b|c", "global_mean", 100, 1.0, 1.0)],
                "mmpdb_subset_table": None,
                "covered_subset_table": None,
            }
        ]
    }
    results = tmp_path / "run.json"
    results.write_text(json.dumps(payload), encoding="utf-8")
    assert renderer.main([str(results), "--table", "mmpdb"]) == 0
    assert "no mmpdb_subset_table" in capsys.readouterr().out


def test_an_arm_that_answered_no_row_of_a_subset_still_renders(renderer):
    """``pivot_table`` drops a column that is entirely NaN. An arm with
    ``n = 0`` and no error survives in the sizes pivot and vanishes from the
    error pivots, so looking it up raises instead of rendering an empty cell.
    It happens on the real run: on the document split's pooled-covered subset
    the per-assay arms answer nothing at all."""
    table = pd.DataFrame([
        {**_row("a|b|c", "global_mean", 0, float("nan"), float("nan")),
         "n_unanswered": 1419},
        {**_row("a|b|c", "global_mean (endpoint)", 1419, 0.39, 0.51),
         "n_unanswered": 0},
    ])
    wide = renderer.wide(table, ["global_mean", "global_mean (endpoint)"])
    assert pd.isna(wide.loc[0, "MAE (a) mean"])
    assert pd.isna(wide.loc[0, "RMSE (a) mean"])
    assert wide.loc[0, "n (a) mean"] == 0
    assert wide.loc[0, "MAE (a) mean, pooled"] == 0.39


def test_a_split_where_no_arm_answered_renders_nothing_rather_than_raising(
    renderer,
):
    empty = pd.DataFrame(
        columns=["endpoint_key", "baseline", "n", "mae", "rmse", "censored_share"]
    )
    wide = renderer.wide(empty, ["global_mean"])
    assert wide.empty
    assert list(wide.columns) == ["endpoint_key", "n", "censored"]


def test_the_row_count_is_the_subsets_own_not_the_first_arms(renderer):
    """``n`` is how many rows the subset holds, which is not the same as how
    many the first arm answered.

    Every arm's record carries what it answered and what it did not, and the two
    sum to the subset's membership, so the count does not depend on the order
    the arms were asked for. Taking it from the first arm made the document
    split's pooled-covered subset read "0 rows scored" under the default arm
    order -- 2,632 rows across four endpoints -- because the per-assay arms
    answer none of them, and any positive ``--min-n`` then emptied the table.
    """
    table = pd.DataFrame([
        {**_row("a|b|c", "global_mean", 0, float("nan"), float("nan")),
         "n_unanswered": 1419},
        {**_row("a|b|c", "global_mean (endpoint)", 1419, 0.39, 0.51),
         "n_unanswered": 0},
    ])
    wide = renderer.wide(table, ["global_mean", "global_mean (endpoint)"])
    assert wide.loc[0, "n"] == 1419
    assert wide.loc[0, "n (a) mean"] == 0
    assert pd.isna(wide.loc[0, "MAE (a) mean"])
    assert wide.loc[0, "MAE (a) mean, pooled"] == 0.39


def test_an_endpoint_no_selected_arm_answered_is_still_a_row(renderer):
    """A coverage failure must not be reported as an absence.

    ``pivot_table`` drops an all-NaN row as readily as an all-NaN column, so an
    endpoint none of the selected arms could answer disappears from the error
    pivots -- and an index taken from one of those drops it from the table.
    With ``--arms mmpdb_predict`` on the real run that removed the three
    endpoints mmpdb answered nothing for while keeping the ones it answered,
    from a table whose purpose is partly to show where it answered nothing.
    """
    table = pd.DataFrame([
        {**_row("answered|b|c", "mmpdb_predict", 190, 0.4, 0.57),
         "n_unanswered": 3678},
        {**_row("silent|b|c", "mmpdb_predict", 0, float("nan"), float("nan")),
         "n_unanswered": 2},
    ])
    wide = renderer.wide(table, ["mmpdb_predict"])
    assert list(wide["endpoint_key"]) == ["answered|b|c", "silent|b|c"]
    silent = wide[wide["endpoint_key"] == "silent|b|c"].iloc[0]
    assert silent["n"] == 2
    assert silent["n (d) mmpdb"] == 0
    assert pd.isna(silent["MAE (d) mmpdb"])

    # And the case where the one selected arm answered nothing anywhere, so
    # every error pivot is empty rather than merely missing a row. Assigning a
    # column to a frame built on an empty index restores the endpoints but
    # leaves ``n`` missing, which reads as a table with no rows to score when
    # the subset holds 1,419 of them.
    nowhere = pd.DataFrame([
        {**_row("big|b|c", "mmpdb_predict", 0, float("nan"), float("nan")),
         "n_unanswered": 1419},
        {**_row("small|b|c", "mmpdb_predict", 0, float("nan"), float("nan")),
         "n_unanswered": 7},
    ])
    rendered = renderer.wide(nowhere, ["mmpdb_predict"])
    assert list(rendered["n"]) == [1419, 7]
    assert list(renderer.wide(nowhere, ["mmpdb_predict"], min_n=10)["n"]) == [1419]
