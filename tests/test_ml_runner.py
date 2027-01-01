"""The runner's own guards: the JSON it writes and the files it writes it with.

Loaded by path, because ``tools/`` is a scripts directory rather than a
package. Stale bytecode from a previous load is a real hazard when a mutation
run reloads the same path, so the cache is bypassed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
    return _load("run_ml_baselines")


def test_an_unanswered_arm_is_written_as_null_rather_than_NaN(runner):
    """``NaN`` is not JSON. Python writes the bare token and a strict reader
    rejects the whole file, so a run whose mmpdb arm declined a fold -- which is
    the ordinary case, 2,316 answers out of 8,068 -- would produce a results
    file that another tool cannot open. Null is also the honest value: the arm
    did not answer, it did not answer nought."""
    payload = {
        "splits": [
            {
                "table": [
                    {"baseline": "answered", "mae": 0.5, "rmse": 0.7},
                    {"baseline": "unanswered", "mae": float("nan"),
                     "rmse": np.float64("nan")},
                ],
                "notes": {"mmpdb_predict": [{"fold": 0, "mean": np.float64("inf")}]},
            }
        ],
        "counts": {"compounds": np.int64(5294)},
    }
    text = json.dumps(runner._json_safe(payload), allow_nan=False)
    # Would raise ValueError: Out of range float values are not JSON compliant
    # without the walk, and json.dumps(default=...) cannot help: default is
    # called only for objects json cannot encode, and a float is one it can.
    restored = json.loads(text)
    rows = restored["splits"][0]["table"]
    assert rows[0]["mae"] == 0.5
    assert rows[1]["mae"] is None
    assert rows[1]["rmse"] is None
    assert restored["splits"][0]["notes"]["mmpdb_predict"][0]["mean"] is None
    assert restored["counts"]["compounds"] == 5294
    assert "NaN" not in text and "Infinity" not in text


def test_the_payload_keeps_the_numbers_it_can_write(runner):
    payload = {"a": 0.0, "b": -1.5, "c": True, "d": "text", "e": None}
    assert runner._json_safe(payload) == payload


def test_each_run_gets_its_own_directory(runner, tmp_path):
    """Two runs must not share the mmpdb scratch files.

    They are named after the split and the fold, so a second run in the same
    directory writes ``scaffold-fold0.properties`` over the first one's while it
    is still predicting from it -- a training set holding the held-out
    compounds, with nothing in either output to show it.
    """
    first = runner.run_directory(tmp_path / "work")
    second = runner.run_directory(tmp_path / "work")
    assert first != second
    assert first.is_dir() and second.is_dir()
    assert not list(first.iterdir())
    assert first.parent == second.parent == (tmp_path / "work").resolve()


def _tiny_graph():
    """Four compounds, two scaffolds, one property, two rule environments.

    Small enough to work out the right answer by hand, which is what makes the
    scope of the censored share checkable: ``e1`` is reachable only from the
    A-pair and ``e2`` only from the B-pair, so a fold that trains on one can
    only ever see that one's censoring.
    """
    from mmp_kg.ml import export

    deltas = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2", "property_name": "p_log",
             "base_property": "p", "document_key": "d", "scale": "log",
             "delta": 1.0, "endpoint_key": "p|unit|org"},
            {"from_id": "B1", "to_id": "B2", "property_name": "p_log",
             "base_property": "p", "document_key": "d", "scale": "log",
             "delta": -1.0, "endpoint_key": "p|unit|org"},
            # Crosses the scaffold boundary, so it belongs to no fold and is in
            # no training set -- but it is in the build, and its rule
            # environment is heavily censored. This is the row that separates
            # "what the folds trained on" from "what the build holds".
            {"from_id": "A1", "to_id": "B1", "property_name": "p_log",
             "base_property": "p", "document_key": "d", "scale": "log",
             "delta": 0.5, "endpoint_key": "p|unit|org"},
        ]
    )
    graph = export.GraphExport(
        compounds=pd.DataFrame(
            [{"public_id": name, "smiles": smiles} for name, smiles in
             [("A1", "CCO"), ("A2", "CCCO"), ("B1", "c1ccccc1"),
              ("B2", "Cc1ccccc1")]]
        ),
        deltas=deltas,
        pair_rules=pd.DataFrame(
            [{"from_id": "A1", "to_id": "A2", "rule_environment_key": "e1",
              "radius": 0, "constant": "[*:1]"},
             {"from_id": "B2", "to_id": "B1", "rule_environment_key": "e2",
              "radius": 0, "constant": "[*:1]"},
             {"from_id": "A1", "to_id": "B1", "rule_environment_key": "e3",
              "radius": 0, "constant": "[*:1]"}]
        ),
        rule_statistics=pd.DataFrame(
            [{"rule_key": "e1|p_log", "rule_environment_key": "e1",
              "property_name": "p_log", "radius": 0, "count": 1,
              "censored_pairs": 9.0},
             {"rule_key": "e2|p_log", "rule_environment_key": "e2",
              "property_name": "p_log", "radius": 0, "count": 99,
              "censored_pairs": 1.0},
             {"rule_key": "e3|p_log", "rule_environment_key": "e3",
              "property_name": "p_log", "radius": 0, "count": 1,
              "censored_pairs": 999.0}]
        ),
        scaffolds=pd.DataFrame(
            [{"public_id": "A1", "constant": "sA"}, {"public_id": "A2", "constant": "sA"},
             {"public_id": "B1", "constant": "sB"}, {"public_id": "B2", "constant": "sB"}]
        ),
        documents=pd.DataFrame(
            [{"public_id": name, "document_key": "d"} for name in
             ("A1", "A2", "B1", "B2")]
        ),
        properties=pd.DataFrame(
            [{"name": "p_log", "base_property": "p", "scale": "log",
              "endpoint_key": "p|unit|org"}]
        ),
        values=pd.DataFrame(
            [{"public_id": name, "property_name": "p_log", "scale": "log",
              "base_property": "p", "value": value}
             for name, value in [("A1", 1.0), ("A2", 2.0), ("B1", 3.0), ("B2", 2.0)]]
        ),
        counts={},
    )
    return deltas, graph


def test_the_run_reports_the_censoring_of_the_folds_it_trained_on(
    runner, tmp_path, monkeypatch
):
    """The scope of the censored share, at the call site rather than in a
    docstring.

    Each fold trains on one pair here, so each fold sees exactly one rule
    environment's censoring: 9/10 in the fold that trains on the A-pair and
    1/100 in the fold that trains on the B-pair, which pools to 10/110. The
    third pair crosses the scaffold boundary, so it is in no fold's training
    set, and its rule environment is 999/1000 censored: passing every delta
    instead -- the whole build -- would report 1009/1110, eleven times the
    figure, under the same words. That is the shape of the real case, where the
    build-wide figure includes every rule environment the held-out pairs reach.
    """
    from mmp_kg.ml import baselines, splits

    # The gradient-boosted arm is stubbed, not exercised: it imports sklearn,
    # which is in the optional ``ml`` extra and is deliberately absent from CI
    # -- the test is about which pairs the censored share is computed over, and
    # requiring the extra for that would make a leakage test skip on the only
    # machine that runs every commit.
    monkeypatch.setattr(
        baselines, "descriptor_gbm",
        lambda train, test, table, **kwargs: baselines.Prediction(
            name="descriptor_gbm",
            predicted=pd.Series(float("nan"), index=test.index),
            notes={"stubbed": True},
        ),
    )

    deltas, graph = _tiny_graph()
    split = splits.scaffold_split(graph.scaffolds, seed=0, n_folds=2)
    smiles = pd.Series(
        graph.compounds["smiles"].to_numpy(),
        index=graph.compounds["public_id"].to_numpy(),
    )
    result = runner.run_split(
        "scaffold", split, deltas, graph, baselines.descriptors(smiles),
        seed=0, mmpdb_sample=0, fragdb=None, work_dir=tmp_path,
    )
    censoring = result["_censoring"]
    assert set(censoring["scope"]) == {"training rules, pooled over folds"}
    assert int(censoring["folds"].iloc[0]) == 2
    assert censoring["censored_share"].iloc[0] == pytest.approx(10 / 110)
    # Every rule environment carried a count, so the figure speaks for the whole
    # endpoint; an uncounted one would show here.
    assert censoring["censoring_coverage"].iloc[0] == pytest.approx(1.0)
