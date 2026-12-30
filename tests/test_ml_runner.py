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
