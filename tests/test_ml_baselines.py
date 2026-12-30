"""The four baselines, and the properties that make them honest.

Each test here pins one claim the baseline table rests on: that a baseline
predicts in the direction the label is signed in, that it declines rather than
guesses where it has no evidence, and -- for ``mmpdb predict`` -- that the
database it is asked against was indexed over the training compounds only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmp_kg.ml import baselines


@pytest.fixture
def deltas() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 1.0},
            {"from_id": "A3", "to_id": "A4", "property_name": "p_log", "delta": 3.0},
            {"from_id": "A5", "to_id": "A6", "property_name": "p_log", "delta": 5.0},
            {"from_id": "B1", "to_id": "B2", "property_name": "q_log", "delta": -2.0},
        ]
    )


def test_the_global_mean_is_the_training_mean_of_that_column(deltas):
    train = deltas.iloc[:2]
    test = deltas.iloc[2:]
    predicted = baselines.global_mean(train, test)
    # p_log's training mean is 2.0; q_log has no training row at all.
    assert predicted.predicted.iloc[0] == pytest.approx(2.0)
    assert np.isnan(predicted.predicted.iloc[1])
    assert predicted.notes["test_rows_without_a_trained_column"] == 1


def test_a_column_with_no_training_row_is_not_given_another_column_s_mean(deltas):
    """Otherwise a document split would score a held-out campaign against the
    mean of a different assay and call the result a baseline."""
    train = deltas[deltas["property_name"] == "p_log"]
    test = deltas[deltas["property_name"] == "q_log"]
    assert baselines.global_mean(train, test).predicted.isna().all()


def test_the_fragment_pair_mean_uses_the_rule_and_says_when_it_cannot(deltas):
    pair_rules = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2", "rule_environment_key": "r|e|0",
             "radius": 0},
            {"from_id": "A3", "to_id": "A4", "rule_environment_key": "r|e|0",
             "radius": 0},
            {"from_id": "A5", "to_id": "A6", "rule_environment_key": "r|e|0",
             "radius": 0},
            {"from_id": "B1", "to_id": "B2", "rule_environment_key": "s|e|0",
             "radius": 0},
        ]
    )
    train = deltas.iloc[:2]
    test = deltas.iloc[2:]
    prediction = baselines.fragment_pair_mean(
        train, test, pair_rules, fall_back_to_global=False
    )
    # The rule's two training pairs average 2.0; the q_log pair's rule has none.
    assert prediction.predicted.iloc[0] == pytest.approx(2.0)
    assert np.isnan(prediction.predicted.iloc[1])
    assert prediction.notes["test_rows_without_a_training_rule"] == 1

    with_fallback = baselines.fragment_pair_mean(train, test, pair_rules)
    assert with_fallback.notes["fell_back_to_global_mean"] == 1


def test_descriptors_survive_an_unparseable_smiles():
    table = baselines.descriptors(
        pd.Series({"A1": "CCO", "A2": "not a molecule at all"})
    )
    assert table.loc["A1", "MolWt"] > 0
    assert table.loc["A2"].isna().all()
    assert list(table.columns) == list(baselines.DESCRIPTOR_NAMES)


def test_the_descriptor_model_falls_back_rather_than_fitting_noise(deltas):
    """Three training rows is not a model, and is reported as a fallback."""
    pytest.importorskip("sklearn", reason="the 'ml' extra; CI installs 'dev' only")
    table = baselines.descriptors(
        pd.Series({name: "CCO" for name in
                   ["A1", "A2", "A3", "A4", "A5", "A6", "B1", "B2"]})
    )
    prediction = baselines.descriptor_gbm(deltas.iloc[:2], deltas.iloc[2:], table)
    assert prediction.notes["columns_fitted"] == 0
    assert prediction.notes["columns_below_min_rows"] == 2


def test_the_descriptor_model_is_reproducible_from_its_seed():
    pytest.importorskip("sklearn", reason="the 'ml' extra; CI installs 'dev' only")
    rows = []
    for index in range(60):
        rows.append(
            {
                "from_id": f"X{index}",
                "to_id": f"Y{index}",
                "property_name": "p_log",
                "delta": float(index % 7),
            }
        )
    frame = pd.DataFrame(rows)
    smiles = {}
    for index in range(60):
        smiles[f"X{index}"] = "C" * (1 + index % 5) + "O"
        smiles[f"Y{index}"] = "C" * (1 + index % 3) + "N"
    table = baselines.descriptors(pd.Series(smiles))
    train, test = frame.iloc[:50], frame.iloc[50:]
    first = baselines.descriptor_gbm(train, test, table, seed=11).predicted
    second = baselines.descriptor_gbm(train, test, table, seed=11).predicted
    pd.testing.assert_series_equal(first, second)


def test_the_descriptor_matrix_carries_both_compounds_and_their_difference():
    table = pd.DataFrame(
        {"MolWt": [10.0, 30.0]}, index=pd.Index(["A1", "A2"], name="public_id")
    )
    frame = pd.DataFrame([{"from_id": "A1", "to_id": "A2"}])
    matrix = baselines._descriptor_matrix(frame, table)
    assert matrix.tolist() == [[10.0, 30.0, 20.0]]


def test_the_training_properties_file_holds_the_training_compounds_only(tmp_path):
    """What makes (d) honest: mmpdb's statistics then see no held-out pair.

    ``mmpdb index --properties`` computes a rule environment's statistics over
    the pairs whose two compounds both have a value, so withholding the test
    compounds' values withholds their deltas from every statistic -- without
    removing the compounds, which would change which pairs exist.
    """
    values = pd.DataFrame(
        [
            {"public_id": "T1", "property_name": "p_log", "value": 1.0},
            {"public_id": "T2", "property_name": "p_log", "value": 2.0},
            {"public_id": "H1", "property_name": "p_log", "value": 9.0},
        ]
    )
    path = tmp_path / "training.properties"
    written = baselines.write_training_properties(values, {"T1", "T2"}, path)
    text = path.read_text(encoding="utf-8")
    assert written == {"compounds": 2, "columns": 1, "values": 2}
    assert "H1" not in text
    assert "9.0" not in text
    assert text.splitlines()[0] == "ID\tp_log"


def test_a_missing_value_is_written_as_mmpdb_s_own_placeholder(tmp_path):
    """``*`` is what mmpdb reads as "no value"; a blank cell is a parse error."""
    values = pd.DataFrame(
        [
            {"public_id": "T1", "property_name": "p_log", "value": 1.0},
            {"public_id": "T2", "property_name": "q_log", "value": 2.0},
        ]
    )
    path = tmp_path / "training.properties"
    baselines.write_training_properties(values, {"T1", "T2"}, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ID\tp_log\tq_log"
    assert lines[1] == "T1\t1.0\t*"
    assert lines[2] == "T2\t*\t2.0"


def test_mmpdb_predict_reports_a_pair_it_cannot_answer(tmp_path):
    """A silent NaN would be scored as a missing row; a counted one is evidence."""
    pairs = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 1.0}]
    )
    prediction = baselines.mmpdb_predict(
        pairs, pd.Series({"A1": "CCO"}), tmp_path / "missing.mmpdb"
    )
    assert prediction.notes["attempted"] == 1
    assert prediction.notes["answered"] == 0
    assert prediction.notes["failures"] == {"missing_smiles": 1}


def test_indexing_a_training_mmpdb_raises_rather_than_returning_nothing(tmp_path):
    with pytest.raises(RuntimeError, match="mmpdb index failed"):
        baselines.index_training_mmpdb(
            tmp_path / "absent.fragdb",
            tmp_path / "absent.properties",
            tmp_path / "out.mmpdb",
        )


def test_indexing_refuses_to_replace_a_database_it_does_not_own(tmp_path):
    """A database already at the output path holds a different training set.

    Removing it silently either destroys whatever put it there -- another fold,
    another run, a build someone keeps in that directory -- or, worse, lets a
    prediction be read from whichever properties file won the race, which is a
    training set with the held-out compounds in it.
    """
    existing = tmp_path / "out.mmpdb"
    existing.write_bytes(b"not really a database")
    with pytest.raises(FileExistsError, match="another training set"):
        baselines.index_training_mmpdb(
            tmp_path / "absent.fragdb", tmp_path / "absent.properties", existing
        )
    # Still there, untouched.
    assert existing.read_bytes() == b"not really a database"

    # With overwrite the call proceeds to mmpdb, which then fails on the absent
    # fragdb -- the point being that the refusal is the guard, not the failure.
    with pytest.raises(RuntimeError, match="mmpdb index failed"):
        baselines.index_training_mmpdb(
            tmp_path / "absent.fragdb",
            tmp_path / "absent.properties",
            existing,
            overwrite=True,
        )


def test_mmpdb_is_resolved_the_way_the_build_pipeline_resolves_it(
    tmp_path, monkeypatch
):
    """Both subprocess calls go through ``mmpdb_utils._require_mmpdb``.

    It prefers a console script on PATH, then one beside ``sys.executable``, and
    falls back to ``python -m mmpdblib``. A hard-coded ``"mmpdb"`` works only
    when the virtual environment holding it is activated, so a graph this
    environment built successfully could not be evaluated in it -- the mmpdb arm
    would abort at its first indexing call with ``FileNotFoundError`` while
    mmpdb sat next to the interpreter that was running the script.
    """
    resolved = ["/opt/venv/bin/mmpdb"]
    monkeypatch.setattr(baselines, "_require_mmpdb", lambda: resolved)
    seen = []

    class _Completed:
        returncode = 1
        stdout = ""
        stderr = "nope"

    monkeypatch.setattr(
        baselines.subprocess, "run",
        lambda command, **kwargs: seen.append(command) or _Completed(),
    )

    with pytest.raises(RuntimeError, match="mmpdb index failed"):
        baselines.index_training_mmpdb(
            tmp_path / "f.fragdb", tmp_path / "p.properties", tmp_path / "o.mmpdb"
        )
    assert seen[0][:2] == [*resolved, "index"]

    pairs = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 1.0}]
    )
    baselines.mmpdb_predict(
        pairs, pd.Series({"A1": "CCO", "A2": "CCCO"}), tmp_path / "o.mmpdb",
        workers=1,
    )
    assert seen[1][:2] == [*resolved, "predict"]
