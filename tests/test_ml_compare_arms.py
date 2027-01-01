"""The paired comparison, which is what keeps "lower" from reading as "better".

Loaded by path, because ``tools/`` is a scripts directory rather than a
package, and with the bytecode cache bypassed: a mutation run reloads the same
path within the same second, and a stale ``.pyc`` would score a mutation
against the previous bytes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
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
    # Exactly representable differences that genuinely vary: a constant
    # difference would make the interval collapse by arithmetic rather than by
    # the resampling, and the comparison below would pass on roundoff.
    delta = np.zeros(60)
    left = np.where(np.arange(60) % 2 == 0, 0.25, 0.75)
    right = np.zeros(60)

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
    assert independent["difference"] == pytest.approx(0.5)
    assert dependent["difference"] == pytest.approx(0.5)
    # One group resampled with replacement draws that group every time, so
    # there is no interval to report rather than an interval of width nought.
    assert dependent["low"] is None and dependent["high"] is None
    # The independent case is an interval of real width around the same point.
    assert independent["low"] < 0.5 < independent["high"]
    assert (independent["high"] - independent["low"]) > 0.05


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


def test_one_independent_observation_has_no_interval_to_report(compare_arms):
    """[-1, -1] from a single row reads as certainty and is the opposite.

    Resampling one unit with replacement draws that unit every time, so every
    percentile is the point estimate. The document split has an endpoint of
    exactly one shared row, which was reported with an interval of width
    nought and counted among the directional results.
    """
    single = _frame(np.array([0.0]), np.array([1.0]), np.array([0.0]))
    result = compare_arms.paired_difference(
        single, "gnn (endpoint)", "fragment_pair_mean", resamples=10000, seed=0
    )
    assert result["n"] == 1
    assert result["groups"] == 1
    assert result["difference"] == pytest.approx(1.0)
    assert result["low"] is None
    assert result["high"] is None

    # And it is not counted as clear in either direction.
    table = compare_arms.compare(
        single, ["gnn (endpoint)"], "fragment_pair_mean",
        resamples=200, seed=0, min_groups=1,
    )
    assert len(table) == 1
    assert table["low"].isna().all()
    assert table["high"].isna().all()


def test_the_resample_matrix_is_generated_in_batches(compare_arms, monkeypatch):
    """Memory, and the figures that must not change because of it.

    The whole ``(resamples, groups)`` index matrix and the two arrays indexed
    by it were held at once: at 9,210 rows and 10,000 resamples that is about
    1.5 GiB for one endpoint, on a machine with 15 GiB for everything. Batching
    bounds it, and the batch boundary must not change the answer -- including
    a last batch that is shorter than the rest.
    """
    totals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    sizes = np.array([1.0, 2.0, 1.0, 3.0, 1.0])
    whole = compare_arms._bootstrap_means(
        totals, sizes, resamples=997, seed=7, batch=10_000_000
    )
    # 5 groups per resample, so a batch of 35 index values takes 7 resamples at
    # a time: 997 is 142 batches of 7 and a last batch of 3.
    batched = compare_arms._bootstrap_means(
        totals, sizes, resamples=997, seed=7, batch=35
    )
    assert len(whole) == len(batched) == 997
    # The draws are one sequence from one seeded generator either way, so the
    # batched means are the unbatched means, in the same order.
    assert np.array_equal(whole, batched)

    # And the batch is a bound on what is allocated, not only a loop. Asserting
    # the two agree does not show that: a change making both calls unbatched
    # keeps them equal. So watch the sizes actually asked for.
    asked: list[int] = []

    class Recording:
        def __init__(self, inner):
            self._inner = inner

        def integers(self, *args, size=None, **kwargs):
            asked.append(int(np.prod(size)) if size is not None else 1)
            return self._inner.integers(*args, size=size, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    real = np.random.default_rng
    monkeypatch.setattr(
        compare_arms.np.random, "default_rng", lambda seed=None: Recording(real(seed))
    )
    again = compare_arms._bootstrap_means(
        totals, sizes, resamples=997, seed=7, batch=35
    )
    assert np.array_equal(again, batched)
    assert asked, "the generator was never asked for draws"
    assert max(asked) <= 35, f"one draw asked for {max(asked)} index values, over the batch"
    assert len(asked) == 143


def test_a_predictions_file_from_another_run_is_refused(compare_arms, tmp_path):
    """A stale CSV beside a JSON that never mentions that split.

    The JSON was parsed and discarded, so a run written to a path an earlier
    run had used was compared against the earlier run's predictions. Reusing
    one output path for a single split is the ordinary way to arrive there.
    """
    results = tmp_path / "experiment.json"
    results.write_text(
        '{"splits": [{"split": "document", "rows_scored": 4}]}', encoding="utf-8"
    )
    stale = tmp_path / "experiment.scaffold.predictions.csv.gz"
    pd.DataFrame({"endpoint_key": ["e1"], "delta": [0.0]}).to_csv(stale, index=False)

    with pytest.raises(SystemExit, match="no split named 'scaffold'"):
        compare_arms.predictions_of(
            {"splits": [{"split": "document", "rows_scored": 4}]}, results, "scaffold"
        )

    # And a split that is named, whose CSV holds a different number of rows.
    document = tmp_path / "experiment.document.predictions.csv.gz"
    pd.DataFrame({"endpoint_key": ["e1"], "delta": [0.0]}).to_csv(document, index=False)
    with pytest.raises(SystemExit, match="different runs"):
        compare_arms.predictions_of(
            {"splits": [{"split": "document", "rows_scored": 4}]}, results, "document"
        )

    # The matching case passes and returns the frame.
    frame = compare_arms.predictions_of(
        {"splits": [{"split": "document", "rows_scored": 1}]}, results, "document"
    )
    assert len(frame) == 1


def test_a_same_length_predictions_file_from_another_run_is_refused(
    compare_arms, tmp_path
):
    """The row count does not bind the numbers, and these runs share folds.

    The default run and the sensitivity run cover the same five folds of the
    same split, so their predictions files match row for row in length and
    differ only in the predictions. Swapping one for the other left every
    guard satisfied and every reported figure wrong -- the owner's case was a
    301-row file of MAE 0.0332 answering for a 301-row summary of MAE 99.
    """
    rows = 301
    frame = pd.DataFrame(
        {
            "endpoint_key": ["e1"] * rows,
            "delta": np.zeros(rows),
            "from_id": np.arange(rows),
            "to_id": np.arange(rows) + rows,
            "pred_gnn_endpoint": np.full(rows, 0.0332),
            "pred_fragment_pair_mean": np.zeros(rows),
        }
    )
    other = frame.assign(pred_gnn_endpoint=np.full(rows, 99.0))

    results = tmp_path / "experiment.json"
    predictions = tmp_path / "experiment.scaffold.predictions.csv.gz"
    frame.to_csv(predictions, index=True, compression="gzip")
    digest = hashlib.sha256(predictions.read_bytes()).hexdigest()
    summary = {
        "splits": [
            {
                "split": "scaffold",
                "rows_scored": rows,
                "predictions_sha256": digest,
            }
        ]
    }
    results.write_text(json.dumps(summary), encoding="utf-8")

    # The file the run wrote passes.
    kept = compare_arms.predictions_of(summary, results, "scaffold")
    assert len(kept) == rows

    # The other run's file, of exactly the same length, does not.
    other.to_csv(predictions, index=True, compression="gzip")
    assert len(pd.read_csv(predictions)) == rows
    with pytest.raises(SystemExit, match="not the ones this run wrote"):
        compare_arms.predictions_of(summary, results, "scaffold")


def test_a_run_records_the_digest_of_what_it_wrote(tmp_path):
    """The digest the runner records is the digest of the file on disk.

    Read in blocks, because a predictions file is tens of megabytes and the run
    already holds a graph export in memory. The ordering -- predictions first,
    then the summary that carries their digests -- is not asserted here: it
    could only be reached through ``main``, which starts a real run, so it is
    checked instead against the JSON and CSV of the reported run, where the
    recorded digest has to match the file beside it.
    """
    path = ROOT / "tools" / "run_ml_experiment.py"
    spec = importlib.util.spec_from_file_location("_tools_runner_digest", path)
    runner = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(runner)

    target = tmp_path / "x.csv.gz"
    pd.DataFrame({"a": range(3)}).to_csv(target, index=False, compression="gzip")
    assert runner._digest_of(target) == hashlib.sha256(target.read_bytes()).hexdigest()

    # Blocks, not the whole file: a short file and a long one both answer.
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * (3 << 20))
    assert runner._digest_of(big) == hashlib.sha256(big.read_bytes()).hexdigest()
