"""The experiment runner's own guards.

Loaded by path, because ``tools/`` is a scripts directory rather than a
package, and with the bytecode cache bypassed: a mutation run reloads the same
path within the same second, and a stale ``.pyc`` would score a mutation
against the previous bytes.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mmp_kg import ml
from mmp_kg.ml import export, features, splits

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_tools_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _load("run_ml_experiment")


@pytest.fixture
def split_and_rows():
    """Ten compounds in five scaffold folds, one delta row per pair."""
    scaffolds = pd.DataFrame(
        [
            {"public_id": f"C{index}", "constant": "C" * (index + 1)}
            for index in range(10)
        ]
    )
    split = splits.scaffold_split(scaffolds, seed=0, n_folds=5)
    rows = []
    for left in range(10):
        for right in range(left + 1, 10):
            rows.append(
                {
                    "from_id": f"C{left}", "to_id": f"C{right}",
                    "property_name": "p", "endpoint_key": "e", "delta": 1.0,
                }
            )
    return split, pd.DataFrame(rows)


def test_the_validation_slice_never_holds_a_held_out_row(runner, split_and_rows):
    """Early stopping is a hyperparameter, and this is where it is chosen.

    A validation slice taken from the test rows would mean the epoch count --
    and so every reported figure -- was chosen on the data being reported. The
    slice is a whole training fold, so the compound-level guarantee holds too:
    a compound is in one fold, hence in the inner training rows or the
    validation rows, never both.
    """
    split, rows = split_and_rows
    for fold in split.folds():
        train, test = split.split(rows, fold)
        if train.empty or test.empty:
            continue
        inner_train, validation = runner.inner_validation(split, train, fold)

        test_pairs = set(zip(test["from_id"], test["to_id"], strict=True))
        validation_pairs = set(zip(validation["from_id"], validation["to_id"], strict=True))
        assert not (validation_pairs & test_pairs)

        inner_compounds = set(inner_train["from_id"]) | set(inner_train["to_id"])
        validation_compounds = set(validation["from_id"]) | set(validation["to_id"])
        assert not (inner_compounds & validation_compounds)
        # The crossing rows of the inner boundary are dropped, exactly as the
        # outer splitter drops its own, so the two parts need not sum to the
        # training rows -- but nothing may be counted twice.
        assert len(inner_train) + len(validation) <= len(train)
        assert not (set(inner_train.index) & set(validation.index))


def test_the_validation_slice_comes_from_a_different_fold_each_time(
    runner, split_and_rows
):
    """It is fold ``(f + 1) % n``, not a fixed fold.

    A fixed validation fold would be absent from the training rows of every
    other fold, so one fifth of the data would never be trained on at all and
    every arm would be compared against baselines that had seen more.
    """
    split, rows = split_and_rows
    chosen = []
    for fold in split.folds():
        train, _ = split.split(rows, fold)
        if train.empty:
            continue
        _, validation = runner.inner_validation(split, train, fold)
        if validation.empty:
            continue
        held = splits.fold_of_pairs(split, validation)
        chosen.append(sorted(set(held.tolist())))
    assert len(chosen) >= 2
    assert chosen[0] != chosen[1]


def test_a_fold_with_nothing_held_out_elsewhere_stops_on_its_training_rows(runner):
    """A one-fold split has no other fold to validate on.

    Rather than fall back to the test rows -- which is the failure this whole
    file exists to make impossible -- the slice comes back empty and the arm
    stops on its epoch ceiling.
    """
    split = splits.Split(
        name="one", seed=0, n_folds=1,
        fold_of_compound=pd.Series({"A": 0}),
        group_of_compound=pd.Series({"A": "S"}),
    )
    rows = pd.DataFrame(
        [{"from_id": "A", "to_id": "A", "property_name": "p",
          "endpoint_key": "e", "delta": 1.0}]
    )
    inner_train, validation = runner.inner_validation(split, rows, 0)
    assert validation.empty
    assert len(inner_train) == len(rows)


def test_every_arm_the_runner_declares_has_a_column_and_a_label(runner):
    """A table reads its columns from these maps.

    An arm present in one map and missing from another renders as a column of
    blanks or vanishes from the table, which is the failure mode PR 5a's
    renderer findings were about. Cheap to assert, and it fails the moment an
    arm is added to one place only.
    """
    assert set(runner.GNN_ARMS) == set(runner.ARM_LABELS)
    columns = list(runner.GNN_ARMS.values()) + list(runner.BASELINE_ARMS.values())
    assert len(columns) == len(set(columns))
    # From ``features``, not ``gnn``: this file runs in the dev-only CI job,
    # where PyTorch is not installed, and importing ``gnn`` here fails the
    # whole module with ModuleNotFoundError.
    assert set(runner.GNN_ARMS) == set(features.ARM_SCOPES)


def test_an_unanswered_arm_is_written_as_null_rather_than_NaN(runner):
    """``NaN`` is not JSON, and an arm declining a row is ordinary here.

    An arm returns NaN for a row whose scope had no training spread, so the
    payload carries nonfinite floats by design; written as the bare token they
    make the whole results file unreadable to a strict parser.
    """
    payload = {"splits": [{"table": [{"mae": float("nan"), "n": np.int64(3)}]}]}
    safe = runner._json_safe(payload)
    assert safe["splits"][0]["table"][0]["mae"] is None
    assert safe["splits"][0]["table"][0]["n"] == 3
    assert isinstance(safe["splits"][0]["table"][0]["n"], int)


def test_a_row_no_arm_answered_still_counts_towards_its_endpoint(runner, monkeypatch):
    """A coverage failure must not be reported as an absence.

    Filtering the scored rows down to the ones some arm answered removes an
    endpoint every arm declined from the table altogether -- the same failure
    the renderer had in PR 5a, one stage earlier, and not a hypothetical: on
    the document split the per-assay arms answer nothing at all, and 28 of the
    34 endpoints disappeared from the first run this way.

    The model is stubbed to answer nothing, which is what the arms do on a
    held-out document and also keeps PyTorch out of a test about row
    selection.
    """
    stub = types.ModuleType("mmp_kg.ml.gnn")
    stub.ARM_SCOPES = features.ARM_SCOPES
    stub.DEFAULT_HYPERPARAMETERS = object()

    def train_arm(arm, train, inner_train, validation, test, pair_rules, scaffolds, **kwargs):
        answer = pd.Series(np.nan, index=test.index)
        return types.SimpleNamespace(name=arm, predicted=answer, notes={"arm": arm})

    stub.train_arm = train_arm
    monkeypatch.setitem(sys.modules, "mmp_kg.ml.gnn", stub)
    # ``from mmp_kg.ml import gnn`` reads the attribute off the package once
    # anything has imported the real module, so the entry in sys.modules alone
    # does not stand in for it.
    monkeypatch.setattr(ml, "gnn", stub, raising=False)

    compounds = pd.DataFrame(
        [{"public_id": f"C{index}", "smiles": "C" * (index + 1)} for index in range(4)]
    )
    # The two compounds of a pair share a scaffold, so each pair is held out
    # whole; seed 2 puts the two scaffolds in different folds, which is what
    # gives both folds something to train on and something to score.
    scaffolds = pd.DataFrame(
        [
            {"public_id": "C0", "constant": "CC"},
            {"public_id": "C1", "constant": "CC"},
            {"public_id": "C2", "constant": "CCC"},
            {"public_id": "C3", "constant": "CCC"},
        ]
    )
    # ``p`` is measured on both pairs, so whichever pair is held out the other
    # gives the global mean something to answer with. ``r`` and ``s`` are
    # measured on one pair each, so in the fold where that pair is held out no
    # arm can answer them at all -- which is the case this test is about.
    deltas = pd.DataFrame(
        [
            {"from_id": "C0", "to_id": "C1", "property_name": "p",
             "base_property": "p", "scale": "raw", "endpoint_key": "answered|b|c",
             "document_key": "D", "delta": 1.0},
            {"from_id": "C2", "to_id": "C3", "property_name": "p",
             "base_property": "p", "scale": "raw", "endpoint_key": "answered|b|c",
             "document_key": "D", "delta": 1.5},
            {"from_id": "C0", "to_id": "C1", "property_name": "r",
             "base_property": "r", "scale": "raw", "endpoint_key": "silent-one|b|c",
             "document_key": "D", "delta": 2.0},
            {"from_id": "C2", "to_id": "C3", "property_name": "s",
             "base_property": "s", "scale": "raw", "endpoint_key": "silent-two|b|c",
             "document_key": "D", "delta": 3.0},
            # A pair whose two compounds sit in different folds, so it is held
            # out in neither and belongs to the split's cost rather than to any
            # arm's coverage.
            {"from_id": "C0", "to_id": "C2", "property_name": "p",
             "base_property": "p", "scale": "raw", "endpoint_key": "answered|b|c",
             "document_key": "D", "delta": 1.2},
        ]
    )
    graph = export.GraphExport(
        compounds=compounds,
        deltas=deltas,
        pair_rules=pd.DataFrame(
            columns=["from_id", "to_id", "rule_environment_key", "radius"]
        ),
        rule_statistics=pd.DataFrame(
            columns=["rule_key", "property_name", "scale", "document_key", "radius",
                     "count", "censored_pairs", "rule_environment_key"]
        ),
        scaffolds=scaffolds,
        documents=pd.DataFrame([{"public_id": f"C{index}", "document_key": "D"}
                                for index in range(4)]),
        properties=pd.DataFrame(
            [{"name": "p", "base_property": "p", "endpoint_key": "answered|b|c"},
             {"name": "r", "base_property": "r", "endpoint_key": "silent-one|b|c"},
             {"name": "s", "base_property": "s", "endpoint_key": "silent-two|b|c"}]
        ),
        values=pd.DataFrame(columns=["public_id", "property_name", "value"]),
        counts={"Compound": 4},
    )
    split = splits.scaffold_split(scaffolds, seed=2, n_folds=2)
    assert set(split.fold_of_compound) == {0, 1}
    result = runner.run_split(
        "scaffold", split, deltas, graph, seed=0,
        hyperparameters=stub.DEFAULT_HYPERPARAMETERS,
    )

    endpoints = {row["endpoint_key"] for row in result["table"]}
    held_out = splits.fold_of_pairs(split, deltas) >= 0
    assert result["rows_scored"] == int(held_out.sum())
    # The crossing pair is counted as the split's cost and nowhere else. Each
    # fold drops it in turn, so the recorded figure is per fold summed, the
    # same way the reported runs record it.
    assert int((~held_out).sum()) == 1
    assert result["dropped_crossing_pairs"] == split.n_folds
    # Whatever the folds did with these two rows, no endpoint that was held out
    # may be missing from the table.
    assert endpoints == set(deltas["endpoint_key"][held_out])
    assert set(result["arms_that_answered_nothing"]) == set(runner.ARM_LABELS.values())


def test_no_arm_answering_is_not_every_arm_answering(runner, monkeypatch):
    """An empty set of columns satisfies every test of every column.

    ``frame[[]].notna().all(axis=1)`` is true of every row, so a split where no
    arm answered anything reports every scored row as answered by every arm --
    a perfect coverage figure for a run that produced nothing, beside an empty
    table. The intersection is therefore taken over every arm the runner
    declares rather than over the arms that happened to answer.
    """
    stub = types.ModuleType("mmp_kg.ml.gnn")
    stub.ARM_SCOPES = features.ARM_SCOPES
    stub.DEFAULT_HYPERPARAMETERS = object()

    def train_arm(arm, train, inner_train, validation, test, pair_rules, scaffolds, **kwargs):
        answer = pd.Series(np.nan, index=test.index)
        return types.SimpleNamespace(name=arm, predicted=answer, notes={"arm": arm})

    stub.train_arm = train_arm
    monkeypatch.setitem(sys.modules, "mmp_kg.ml.gnn", stub)
    monkeypatch.setattr(ml, "gnn", stub, raising=False)

    # Every baseline declines as well: one property, measured on one pair, so
    # whichever fold holds that pair out has no training row for it.
    compounds = pd.DataFrame(
        [{"public_id": f"C{index}", "smiles": "C" * (index + 1)} for index in range(4)]
    )
    scaffolds = pd.DataFrame(
        [
            {"public_id": "C0", "constant": "CC"},
            {"public_id": "C1", "constant": "CC"},
            {"public_id": "C2", "constant": "CCC"},
            {"public_id": "C3", "constant": "CCC"},
        ]
    )
    deltas = pd.DataFrame(
        [
            {"from_id": "C0", "to_id": "C1", "property_name": "p",
             "base_property": "p", "scale": "raw", "endpoint_key": "one|b|c",
             "document_key": "D", "delta": 1.0},
            {"from_id": "C2", "to_id": "C3", "property_name": "q",
             "base_property": "q", "scale": "raw", "endpoint_key": "two|b|c",
             "document_key": "D", "delta": 2.0},
        ]
    )
    graph = export.GraphExport(
        compounds=compounds,
        deltas=deltas,
        pair_rules=pd.DataFrame(
            columns=["from_id", "to_id", "rule_environment_key", "radius"]
        ),
        rule_statistics=pd.DataFrame(
            columns=["rule_key", "property_name", "scale", "document_key", "radius",
                     "count", "censored_pairs", "rule_environment_key"]
        ),
        scaffolds=scaffolds,
        documents=pd.DataFrame([{"public_id": f"C{index}", "document_key": "D"}
                                for index in range(4)]),
        properties=pd.DataFrame(
            [{"name": "p", "base_property": "p", "endpoint_key": "one|b|c"},
             {"name": "q", "base_property": "q", "endpoint_key": "two|b|c"}]
        ),
        values=pd.DataFrame(columns=["public_id", "property_name", "value"]),
        counts={"Compound": 4},
    )
    split = splits.scaffold_split(scaffolds, seed=2, n_folds=2)
    result = runner.run_split(
        "scaffold", split, deltas, graph, seed=0,
        hyperparameters=stub.DEFAULT_HYPERPARAMETERS,
    )

    held_out = splits.fold_of_pairs(split, deltas) >= 0
    assert int(held_out.sum()) == 2
    assert result["rows_scored"] == 2
    # Nothing answered anything, so nothing was answered by everything.
    assert result["rows_every_arm_answered"] == 0
    assert result["table_rows_every_arm_answered"] is None
    assert set(result["arms_that_answered_nothing"]) == set(
        result["arms_every_row_counts_for"]
    )
    # And both rows are still accounted for, at their own endpoints.
    endpoints = {row["endpoint_key"] for row in result["table"]}
    assert endpoints == {"one|b|c", "two|b|c"}


def test_an_epoch_ceiling_of_nought_is_refused_at_the_command_line(runner):
    """Before a run rather than after it, and with a reason.

    Asserted against the parser rather than ``main``: with the check removed,
    ``main`` would go on to export the graph and train, so the test would take
    an hour to fail instead of a moment.
    """
    parser = runner.build_parser()
    for value in ("0", "-1"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--epochs", value, "-o", "/dev/null"])
    assert parser.parse_args(["--epochs", "3", "-o", "/dev/null"]).epochs == 3
    assert runner._positive("3") == 3


def test_the_runner_loads_where_pytorch_is_not_installed(monkeypatch):
    """The dev-only CI job has no PyTorch, and runs this file.

    ``mmp_kg.ml.gnn`` imports torch at module level, so anything that reads the
    arms' metadata at import time takes the whole module down with
    ``ModuleNotFoundError`` in that job -- which is how this test file broke
    ``test (3.11)`` and ``test (3.13)`` once already. The metadata therefore
    lives in ``mmp_kg.ml.features``, which imports no torch, and the import is
    exercised here with torch blocked rather than trusted to CI.
    """

    class Blocker:
        def find_spec(self, name, path=None, target=None):
            if name == "torch" or name.startswith("torch."):
                raise ImportError(f"No module named {name!r} (blocked for this test)")
            # Anything else: fall through to the finders after this one.

    for name in [name for name in sys.modules if name.startswith("torch")]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    for name in [name for name in sys.modules if name.startswith("mmp_kg.ml.gnn")]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    # Removed rather than set to None: ``from mmp_kg.ml import gnn`` reads the
    # attribute off the package first and would find None there without
    # importing anything, which is a test that cannot fail.
    monkeypatch.delattr(ml, "gnn", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Blocker(), *sys.meta_path])

    with pytest.raises(ImportError):
        importlib.import_module("torch")

    loaded = _load("run_ml_experiment")
    assert set(loaded.GNN_ARMS) == set(features.ARM_SCOPES)
    assert loaded.ARM_LABELS and loaded.BASELINE_ARMS


def test_a_nonpositive_learning_rate_is_refused_at_the_command_line():
    """A learning rate of nought trains nothing and reports a figure anyway.

    ``--batch-size`` goes through the same positive-integer type as
    ``--epochs``; the learning rate is a float and needs its own check.
    """
    parser = _load("run_ml_experiment").build_parser()
    # nan fails every comparison with nought and inf passes this one, so
    # neither is caught by a bare ``<= 0``; 1e999 parses as inf.
    for value in ("0", "-0.001", "nan", "inf", "-inf", "1e999"):
        with pytest.raises(SystemExit) as raised:
            parser.parse_args(["-o", "unused.json", "--learning-rate", value])
        assert raised.value.code == 2
    assert parser.parse_args(
        ["-o", "unused.json", "--learning-rate", "6e-3"]
    ).learning_rate == pytest.approx(6e-3)
