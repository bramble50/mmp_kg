"""Ranking candidate documents, and testing whether their assays may be pooled.

The ranking runs against the full ChEMBL dump, which no test can hold, so these
tests build small databases of the same *shape* and check the arithmetic and
the schema handling. Two things in particular have to hold: the censoring count
must use the repository's own definition rather than a second one, and an assay
pair with no shared compounds must still produce a row, because those rows are
what says whether pooling-on-evidence is possible at all.
"""

from __future__ import annotations

import builtins
import importlib.util
import os
import sqlite3
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "rank_candidate_documents.py"


@pytest.fixture(scope="module")
def ranker():
    """Load the ranking script, which is a tool rather than a package module."""
    spec = importlib.util.spec_from_file_location("rank_candidate_documents", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(path: Path, doc_id_column: str = "chembl_id", with_source: bool = True):
    """A ChEMBL-shaped database with whichever identifier column is asked for."""
    con = sqlite3.connect(path)
    src_column = "src_id INTEGER," if with_source else ""
    con.executescript(
        f"""
        CREATE TABLE docs (
            doc_id INTEGER PRIMARY KEY,
            {doc_id_column} VARCHAR(20),
            doc_type VARCHAR(50)
        );
        CREATE TABLE assays (
            assay_id INTEGER PRIMARY KEY,
            chembl_id VARCHAR(20),
            doc_id INTEGER,
            {src_column}
            description VARCHAR(4000),
            assay_type VARCHAR(1),
            assay_organism VARCHAR(250)
        );
        CREATE TABLE activities (
            activity_id INTEGER PRIMARY KEY,
            assay_id INTEGER,
            molregno INTEGER,
            standard_relation VARCHAR(50),
            standard_value REAL,
            standard_units VARCHAR(100),
            standard_type VARCHAR(250)
        );
        CREATE TABLE compound_structures (
            molregno INTEGER PRIMARY KEY,
            canonical_smiles VARCHAR(4000)
        );
        """
    )
    if with_source:
        con.executescript(
            """
            CREATE TABLE source (
                src_id INTEGER PRIMARY KEY,
                src_description VARCHAR(500),
                src_short_name VARCHAR(20)
            );
            """
        )
        con.execute("INSERT INTO source VALUES (27, 'AstraZeneca DMPK', 'ASTRAZENECA')")
    return con


def _insert_document(
    con, doc_id, chembl_id, assays, doc_type="DATASET", doc_id_column="chembl_id",
    src_id=27, with_source=True,
):
    con.execute(
        f"INSERT INTO docs (doc_id, {doc_id_column}, doc_type) VALUES (?,?,?)",
        (doc_id, chembl_id, doc_type),
    )
    for assay in assays:
        columns = ["assay_id", "chembl_id", "doc_id", "description", "assay_type",
                   "assay_organism"]
        values = [assay["assay_id"], assay.get("chembl_id", f"A{assay['assay_id']}"),
                  doc_id, assay.get("description", "d"), assay["assay_type"],
                  assay.get("assay_organism")]
        if with_source:
            columns.insert(3, "src_id")
            values.insert(3, src_id)
        con.execute(
            f"INSERT INTO assays ({','.join(columns)}) "
            f"VALUES ({','.join('?' * len(values))})",
            values,
        )
        for row in assay["activities"]:
            con.execute(
                "INSERT INTO activities (assay_id, molregno, standard_relation,"
                " standard_value, standard_units, standard_type)"
                " VALUES (?,?,?,?,?,?)",
                (assay["assay_id"], row["molregno"], row.get("standard_relation", "="),
                 row.get("standard_value", 1.0),
                 row.get("standard_units", assay.get("standard_units")),
                 row.get("standard_type", assay.get("standard_type", "LogD7.4"))),
            )
    con.commit()


def _simple(tmp_path, **kwargs) -> Path:
    path = tmp_path / "chembl.db"
    con = _build(path, **kwargs)
    _insert_document(
        con, 1, "CHEMBL3301361",
        [
            {"assay_id": 10, "assay_type": "P", "standard_type": "LogD7.4",
             "activities": [{"molregno": m} for m in range(1, 6)]},
            {"assay_id": 11, "assay_type": "A", "standard_type": "CL",
             "standard_units": "mL.min-1.g-1", "assay_organism": "Homo sapiens",
             "activities": [{"molregno": m} for m in range(1, 4)]},
        ],
        doc_id_column=kwargs.get("doc_id_column", "chembl_id"),
        with_source=kwargs.get("with_source", True),
    )
    con.close()
    return path


# ------------------------------------------------------------------- schema
@pytest.mark.parametrize("column", ["chembl_id", "document_chembl_id"])
def test_either_document_identifier_column_is_read(ranker, tmp_path, column):
    """The dump and the REST-built fixture name this column differently.

    The published ChEMBL 37 schema documentation calls it ``chembl_id``;
    ``tools/build_test_fixture.py`` writes ``document_chembl_id``. A tool that
    hard-codes either one runs against only one of them.
    """
    path = _simple(tmp_path, doc_id_column=column)
    con = ranker.connect(path)
    try:
        schema = ranker.Schema(con)
        assert schema.doc_id == column
        frame = ranker.rank_documents(schema, ("A", "P"), 1, ())
        assert frame["document"].tolist() == ["CHEMBL3301361"]
    finally:
        con.close()


def test_a_missing_source_table_degrades_rather_than_fails(ranker, tmp_path):
    path = _simple(tmp_path, with_source=False)
    con = ranker.connect(path)
    try:
        schema = ranker.Schema(con)
        assert not schema.has_source
        frame = ranker.rank_documents(schema, ("A", "P"), 1, ())
        assert frame["src_short_name"].isna().all()
    finally:
        con.close()


def test_a_database_without_the_core_tables_is_refused(ranker, tmp_path):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    con = ranker.connect(path)
    try:
        with pytest.raises(ranker.SchemaMismatch, match="docs"):
            ranker.Schema(con)
    finally:
        con.close()


# ------------------------------------------------------------------ ranking
def test_compounds_are_counted_distinctly_across_assays(ranker, tmp_path):
    """Five compounds measured in two assays are five compounds, not eight.

    The two coverage numbers differ here and have to be kept apart: one assay
    measures five compounds and the other three, so an assay in this document
    covers four on average, while the document's five distinct compounds over
    two assays gives 2.5 -- which is a statement about overlap, not coverage.
    """
    path = _simple(tmp_path)
    con = ranker.connect(path)
    try:
        frame = ranker.rank_documents(ranker.Schema(con), ("A", "P"), 1, ())
        row = frame.iloc[0]
        assert row["compounds"] == 5
        assert row["activities"] == 8
        assert row["assays"] == 2
        assert row["compounds_per_assay"] == pytest.approx(4.0)
        assert row["compounds_per_document_assay_ratio"] == pytest.approx(2.5)
        assert row["property_types"] == 2
    finally:
        con.close()


def test_documents_below_the_compound_floor_are_dropped(ranker, tmp_path):
    path = _simple(tmp_path)
    con = ranker.connect(path)
    try:
        frame = ranker.rank_documents(ranker.Schema(con), ("A", "P"), 6, ())
        assert frame.empty
    finally:
        con.close()


def test_censoring_uses_the_repository_definition(ranker, tmp_path):
    """``<<`` and ``>>`` are bounds; ``~`` and ``!=`` are not.

    ``mmp_kg.utils.censoring`` draws that line, and a ranking that drew its own
    would report a censoring rate the build does not recognise.
    """
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(
        con, 1, "CHEMBL1",
        [{"assay_id": 10, "assay_type": "A", "standard_type": "CL", "activities": [
            {"molregno": 1, "standard_relation": "<"},
            {"molregno": 2, "standard_relation": ">"},
            {"molregno": 3, "standard_relation": "<="},
            {"molregno": 4, "standard_relation": ">="},
            {"molregno": 5, "standard_relation": "<<"},
            {"molregno": 6, "standard_relation": ">>"},
            {"molregno": 7, "standard_relation": "~"},
            {"molregno": 8, "standard_relation": "!="},
            {"molregno": 9, "standard_relation": "="},
            {"molregno": 10, "standard_relation": None},
        ]}],
    )
    con.close()
    con = ranker.connect(path)
    try:
        frame = ranker.rank_documents(ranker.Schema(con), ("A",), 1, ())
        assert frame.iloc[0]["censored"] == 6
        assert frame.iloc[0]["censored_pct"] == pytest.approx(60.0)
    finally:
        con.close()


def test_overlap_counts_compounds_shared_with_the_reference(ranker, tmp_path):
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL_REF", [
        {"assay_id": 10, "assay_type": "P", "standard_type": "LogD7.4",
         "activities": [{"molregno": m} for m in (1, 2, 3)]}])
    _insert_document(con, 2, "CHEMBL_CAND", [
        {"assay_id": 20, "assay_type": "P", "standard_type": "LogD7.4",
         "activities": [{"molregno": m} for m in (3, 4, 5, 6)]}],
        doc_type="PUBLICATION")
    con.close()
    con = ranker.connect(path)
    try:
        frame = ranker.rank_documents(
            ranker.Schema(con), ("A", "P"), 1, ("CHEMBL_REF",)
        ).set_index("document")
        assert frame.loc["CHEMBL_CAND", "shared_compounds"] == 1
        assert frame.loc["CHEMBL_CAND", "shared_pct"] == pytest.approx(25.0)
        assert frame.loc["CHEMBL_REF", "shared_compounds"] == 3
    finally:
        con.close()


def test_assay_types_outside_the_request_are_excluded(ranker, tmp_path):
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL1", [
        {"assay_id": 10, "assay_type": "B", "standard_type": "IC50",
         "activities": [{"molregno": m} for m in range(1, 6)]}])
    con.close()
    con = ranker.connect(path)
    try:
        schema = ranker.Schema(con)
        assert ranker.rank_documents(schema, ("A", "P"), 1, ()).empty
        assert not ranker.rank_documents(schema, ("B",), 1, ()).empty
    finally:
        con.close()


# ------------------------------------------------------------ comparability
def _two_documents_sharing_an_assay_key(tmp_path, shared=(1, 2, 3, 4, 5)):
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL_A", [
        {"assay_id": 10, "assay_type": "A", "standard_type": "CL",
         "standard_units": "mL.min-1.g-1", "assay_organism": "Homo sapiens",
         "activities": [{"molregno": m, "standard_value": float(m)}
                        for m in shared]}])
    _insert_document(con, 2, "CHEMBL_B", [
        {"assay_id": 20, "assay_type": "A", "standard_type": "CL",
         "standard_units": "mL.min-1.g-1", "assay_organism": "Homo sapiens",
         "activities": [{"molregno": m, "standard_value": float(m) + 2.0}
                        for m in shared]}])
    con.close()
    return path


def test_two_assays_sharing_type_units_and_organism_are_compared(ranker, tmp_path):
    path = _two_documents_sharing_an_assay_key(tmp_path)
    con = ranker.connect(path)
    try:
        schema = ranker.Schema(con)
        frame = ranker.comparability(
            ranker.measurement_frame(schema, ("A", "P"), None)
        )
        assert len(frame) == 1
        row = frame.iloc[0]
        assert row["n_shared"] == 5
        assert row["verdict"] == "measured"
        # B reads 2.0 higher than A on every compound, so the correlation is
        # perfect and the whole disagreement is a bias.
        assert row["pearson_r"] == pytest.approx(1.0)
        assert row["mean_difference"] == pytest.approx(-2.0)
        assert row["sd_difference"] == pytest.approx(0.0)
        assert not row["same_document"]
    finally:
        con.close()


def test_an_assay_pair_with_no_shared_compounds_still_gets_a_row(ranker, tmp_path):
    """Those rows are the answer to "is option (c) viable at all?".

    Dropping them would make a thin overlap look like no candidate pairs,
    which is a different -- and far more encouraging -- statement.
    """
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL_A", [
        {"assay_id": 10, "assay_type": "A", "standard_type": "CL",
         "standard_units": "mL.min-1.g-1", "assay_organism": "Homo sapiens",
         "activities": [{"molregno": m} for m in (1, 2, 3)]}])
    _insert_document(con, 2, "CHEMBL_B", [
        {"assay_id": 20, "assay_type": "A", "standard_type": "CL",
         "standard_units": "mL.min-1.g-1", "assay_organism": "Homo sapiens",
         "activities": [{"molregno": m} for m in (4, 5, 6)]}])
    con.close()
    con = ranker.connect(path)
    try:
        frame = ranker.comparability(
            ranker.measurement_frame(ranker.Schema(con), ("A", "P"), None)
        )
        assert len(frame) == 1
        assert frame.iloc[0]["n_shared"] == 0
        assert frame.iloc[0]["verdict"] == "no_overlap"
        assert frame.iloc[0]["pearson_r"] is None
    finally:
        con.close()


def test_assays_differing_in_organism_are_not_candidates_for_pooling(ranker, tmp_path):
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL_A", [
        {"assay_id": 10, "assay_type": "A", "standard_type": "PPB",
         "standard_units": "%", "assay_organism": "Homo sapiens",
         "activities": [{"molregno": m} for m in (1, 2, 3)]},
        {"assay_id": 11, "assay_type": "A", "standard_type": "PPB",
         "standard_units": "%", "assay_organism": "Rattus norvegicus",
         "activities": [{"molregno": m} for m in (1, 2, 3)]}])
    con.close()
    con = ranker.connect(path)
    try:
        frame = ranker.comparability(
            ranker.measurement_frame(ranker.Schema(con), ("A", "P"), None)
        )
        assert frame.empty
    finally:
        con.close()


def test_a_null_unit_or_organism_does_not_drop_the_pair(ranker, tmp_path):
    """logD has no units and a physicochemical assay no organism.

    Both are NULL for six of ``CHEMBL3301361``'s fifteen assays, so a grouping
    that drops NULL keys would silently exclude most of the reference document.
    """
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL_A", [
        {"assay_id": 10, "assay_type": "P", "standard_type": "LogD7.4",
         "activities": [{"molregno": m, "standard_value": float(m)}
                        for m in (1, 2, 3, 4, 5)]}])
    _insert_document(con, 2, "CHEMBL_B", [
        {"assay_id": 20, "assay_type": "P", "standard_type": "LogD7.4",
         "activities": [{"molregno": m, "standard_value": float(m)}
                        for m in (1, 2, 3, 4, 5)]}])
    con.close()
    con = ranker.connect(path)
    try:
        frame = ranker.comparability(
            ranker.measurement_frame(ranker.Schema(con), ("A", "P"), None)
        )
        assert len(frame) == 1
        assert frame.iloc[0]["standard_units"] is None
        assert frame.iloc[0]["assay_organism"] is None
        assert frame.iloc[0]["n_shared"] == 5
    finally:
        con.close()


def test_bounded_measurements_are_left_out_of_the_comparison(ranker, tmp_path):
    """A ``<3`` is not a measurement that can be compared with a ``3``.

    Treating the limit as the value is the imputation this repository refuses,
    and it would bias the agreement statistics towards the bound.
    """
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL_A", [
        {"assay_id": 10, "assay_type": "A", "standard_type": "CL",
         "standard_units": "mL.min-1.g-1", "assay_organism": "Homo sapiens",
         "activities": [
             {"molregno": 1, "standard_value": 1.0},
             {"molregno": 2, "standard_value": 2.0},
             {"molregno": 3, "standard_value": 300.0, "standard_relation": "<"},
         ]}])
    con.close()
    con = ranker.connect(path)
    try:
        schema = ranker.Schema(con)
        exact = ranker.measurement_frame(schema, ("A",), None, exact_only=True)
        assert sorted(exact["molregno"]) == [1, 2]
        everything = ranker.measurement_frame(schema, ("A",), None, exact_only=False)
        assert sorted(everything["molregno"]) == [1, 2, 3]
    finally:
        con.close()


def test_replicates_are_averaged_before_the_comparison(ranker, tmp_path):
    """A compound measured twice in one assay must not weigh twice."""
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL_A", [
        {"assay_id": 10, "assay_type": "A", "standard_type": "CL",
         "standard_units": "u", "assay_organism": "Homo sapiens",
         "activities": [
             {"molregno": 1, "standard_value": 1.0},
             {"molregno": 1, "standard_value": 3.0},
             {"molregno": 2, "standard_value": 4.0},
         ]}])
    _insert_document(con, 2, "CHEMBL_B", [
        {"assay_id": 20, "assay_type": "A", "standard_type": "CL",
         "standard_units": "u", "assay_organism": "Homo sapiens",
         "activities": [
             {"molregno": 1, "standard_value": 2.0},
             {"molregno": 2, "standard_value": 4.0},
         ]}])
    con.close()
    con = ranker.connect(path)
    try:
        frame = ranker.comparability(
            ranker.measurement_frame(ranker.Schema(con), ("A",), None), min_overlap=2
        )
        row = frame.iloc[0]
        assert row["n_a"] == 2
        assert row["n_shared"] == 2
        # Compound 1 averages to 2.0 against B's 2.0, and compound 2 agrees, so
        # there is no difference at all. Counting the replicate separately
        # would have produced one.
        assert row["mean_difference"] == pytest.approx(0.0)
    finally:
        con.close()


def test_too_few_shared_compounds_yields_no_statistics(ranker, tmp_path):
    path = _two_documents_sharing_an_assay_key(tmp_path, shared=(1, 2))
    con = ranker.connect(path)
    try:
        frame = ranker.comparability(
            ranker.measurement_frame(ranker.Schema(con), ("A",), None), min_overlap=5
        )
        assert frame.iloc[0]["n_shared"] == 2
        assert frame.iloc[0]["verdict"] == "too_few_shared"
        assert frame.iloc[0]["pearson_r"] is None
    finally:
        con.close()


def test_comparability_of_an_empty_frame_is_an_empty_table(ranker):
    import pandas as pd

    frame = ranker.comparability(pd.DataFrame())
    assert frame.empty
    assert "n_shared" in frame.columns


# -------------------------------------------------------------- pair yield
def test_pair_yield_counts_the_pairs_that_actually_form(ranker, tmp_path, sample_smiles):
    """Criterion 4 measured, not assumed.

    Compound count says nothing about matched-pair yield: these seven share a
    scaffold and so produce pairs, where seven unrelated structures would
    produce none.
    """
    path = tmp_path / "chembl.db"
    con = _build(path)
    _insert_document(con, 1, "CHEMBL_A", [
        {"assay_id": 10, "assay_type": "P", "standard_type": "LogD7.4",
         "activities": [{"molregno": i} for i in range(1, len(sample_smiles) + 1)]}])
    for i, (smiles, _name) in enumerate(sample_smiles, start=1):
        con.execute(
            "INSERT INTO compound_structures (molregno, canonical_smiles) VALUES (?,?)",
            (i, smiles),
        )
    con.commit()
    con.close()
    con = ranker.connect(path)
    try:
        schema = ranker.Schema(con)
        smiles = ranker._document_smiles(schema, ("A", "P"), "CHEMBL_A")
        assert len(smiles) == len(sample_smiles)
        frame = ranker.pair_yield(schema, ("A", "P"), ("CHEMBL_A",), tmp_path)
        row = frame.iloc[0]
        assert row["compounds"] == len(sample_smiles)
        assert row["pairs"] > 0
        assert row["pairs_per_compound"] > 0
    finally:
        con.close()


def test_a_document_with_no_structures_yields_no_pairs(ranker, tmp_path):
    path = _simple(tmp_path)
    con = ranker.connect(path)
    try:
        frame = ranker.pair_yield(
            ranker.Schema(con), ("A", "P"), ("CHEMBL3301361",), tmp_path
        )
        assert frame.iloc[0]["pairs"] == 0
        assert frame.iloc[0]["compounds"] == 0
    finally:
        con.close()


# --------------------------------------------------------------------------
# What the ranking and the comparability test must not get wrong. Each of
# these was a defect found in review; each fails against the first version of
# this tool.
# --------------------------------------------------------------------------


def test_an_inexact_relation_is_not_an_exact_measurement(ranker, tmp_path):
    """``~`` and ``!=`` are not bounds, and they are not measurements either.

    The censoring *rate* counts bounds only, and rightly so. But a value the
    build will not index must not feed a correlation that claims to say
    whether the build's own measurements agree. ``split_censored_measurements``
    keeps ``=``, NULL and empty and fails closed on everything else; this has
    to do the same or the two answer different questions.
    """
    path = tmp_path / "relations.db"
    con = _build(path)
    _insert_document(
        con, 1, "CHEMBL1",
        [{"assay_id": 10, "assay_type": "A", "standard_type": "CL",
          "activities": [
              {"molregno": 1, "standard_relation": "="},
              {"molregno": 2, "standard_relation": None},
              {"molregno": 3, "standard_relation": ""},
              {"molregno": 4, "standard_relation": "~"},
              {"molregno": 5, "standard_relation": "!="},
              {"molregno": 6, "standard_relation": "<"},
              {"molregno": 7, "standard_relation": ">="},
              {"molregno": 8, "standard_relation": "??"},
          ]}],
    )
    con.close()
    con = sqlite3.connect(path)
    exact = ranker.measurement_frame(ranker.Schema(con), ("A",), None,
                                     exact_only=True)
    con.close()
    assert sorted(exact["molregno"]) == [1, 2, 3]
    assert set(exact["standard_relation"].dropna()) <= {"=", ""}


@pytest.mark.filterwarnings("ignore:An input array is constant:")
@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:")
def test_two_endpoints_in_one_assay_are_two_columns(ranker, tmp_path):
    """An assay measuring two quantities makes two property columns.

    The build keys a column on assay *and* endpoint, so averaging an assay's
    rows together would mix millilitres with log units under whichever label
    happened to come first.
    """
    path = tmp_path / "two_types.db"
    con = _build(path)
    # One assay, two standard_types, the same compounds in both.
    _insert_document(
        con, 1, "CHEMBL1",
        [{"assay_id": 10, "assay_type": "A",
          "activities": [
              {"molregno": m, "standard_type": "CL", "standard_units": "mL.min-1.g-1",
               "standard_value": 10.0} for m in range(1, 7)
          ] + [
              {"molregno": m, "standard_type": "LogD7.4", "standard_units": None,
               "standard_value": 2.0} for m in range(1, 7)
          ]}],
    )
    # A second document measuring CL on the same compounds, so there is a pair.
    _insert_document(
        con, 2, "CHEMBL2",
        [{"assay_id": 20, "assay_type": "A", "standard_type": "CL",
          "standard_units": "mL.min-1.g-1",
          "activities": [{"molregno": m, "standard_value": 10.0}
                         for m in range(1, 7)]}],
    )
    con.close()
    con = sqlite3.connect(path)
    frame = ranker.comparability(
        ranker.measurement_frame(ranker.Schema(con), ("A",), None,
                                 exact_only=False)
    )
    con.close()
    # The CL pair compares 10.0 against 10.0, not the mean of 10.0 and 2.0.
    cl = frame[frame["standard_type"] == "CL"]
    assert len(cl) == 1
    assert cl.iloc[0]["n_shared"] == 6
    assert cl.iloc[0]["mean_difference"] == 0.0
    # And the LogD column of assay 10 is a column in its own right, with no
    # partner, so it produces no row rather than being folded into the CL one.
    assert "LogD7.4" not in set(frame["standard_type"])


def test_a_wholly_censored_column_is_still_a_candidate(ranker, tmp_path):
    """Filtering before enumerating would hide the pairs that cannot be tested.

    Those pairs are the finding. Dropping them raises the share of candidate
    pairs that look testable, which is the one number this table exists to
    report honestly.
    """
    path = tmp_path / "censored.db"
    con = _build(path)
    _insert_document(
        con, 1, "CHEMBL1",
        [{"assay_id": 10, "assay_type": "A", "standard_type": "LogD7.4",
          "activities": [{"molregno": m, "standard_value": float(m)}
                         for m in range(1, 8)]},
         {"assay_id": 11, "assay_type": "A", "standard_type": "LogD7.4",
          "activities": [{"molregno": m, "standard_value": float(m)}
                         for m in range(1, 8)]}],
    )
    _insert_document(
        con, 2, "CHEMBL2",
        [{"assay_id": 20, "assay_type": "A", "standard_type": "LogD7.4",
          "activities": [{"molregno": m, "standard_relation": "<",
                          "standard_value": 1.0} for m in range(1, 8)]}],
    )
    con.close()
    con = sqlite3.connect(path)
    frame = ranker.comparability(
        ranker.measurement_frame(ranker.Schema(con), ("A",), None,
                                 exact_only=False)
    )
    con.close()
    # Three columns on one endpoint: three unordered pairs, two of them
    # against the all-censored column.
    assert len(frame) == 3
    assert sum(frame["same_document"]) == 1
    cross = frame[~frame["same_document"]]
    assert len(cross) == 2
    assert set(cross["n_shared"]) == {0}
    assert set(cross["verdict"]) == {"no_overlap"}
    assert cross["pearson_r"].isna().all()
    # The within-document pair is testable and agrees perfectly.
    within = frame[frame["same_document"]].iloc[0]
    assert within["n_shared"] == 7
    assert within["pearson_r"] == 1.0


def test_compounds_per_assay_is_coverage_not_the_overlap_ratio(ranker, tmp_path):
    """Two assays measuring the same 100 compounds cover 100, not 50.

    Criterion 1 asks how many compounds an assay measures. Dividing the
    document's distinct compounds by its assay count answers a different
    question -- how much the assays overlap -- and penalises exactly the dense
    panels the expansion wants.
    """
    path = tmp_path / "coverage.db"
    con = _build(path)
    _insert_document(
        con, 1, "CHEMBL1",
        [{"assay_id": 10, "assay_type": "A", "standard_type": "CL",
          "activities": [{"molregno": m} for m in range(1, 101)]},
         {"assay_id": 11, "assay_type": "A", "standard_type": "LogD7.4",
          "activities": [{"molregno": m} for m in range(1, 101)]}],
    )
    con.close()
    con = sqlite3.connect(path)
    frame = ranker.rank_documents(ranker.Schema(con), ("A",), 0, ("CHEMBL9",))
    con.close()
    row = frame.iloc[0]
    assert row["compounds"] == 100
    assert row["assays"] == 2
    assert row["compounds_per_assay"] == 100.0
    # The ratio is still reported, and still says the panel overlaps fully.
    assert row["compounds_per_document_assay_ratio"] == 50.0


def test_the_documented_argument_order_parses(ranker, tmp_path):
    """The usage examples put the options after the subcommand.

    They were rejected with "unrecognized arguments", because the options were
    declared on the root parser only.
    """
    path = _simple(tmp_path)
    out = tmp_path / "ranking.csv"
    assert ranker.main(
        ["rank", "--chembl-db", str(path), "-o", str(out), "--min-compounds", "0"]
    ) == 0
    assert out.exists()

    # Every subcommand takes them, not just this one. A parse failure exits
    # with argparse's code 2; getting as far as the database check means the
    # options were accepted where the documentation puts them.
    for stage, extra in (("rank", []),
                         ("compare", []),
                         ("pairs", ["--document", "CHEMBL1"])):
        with pytest.raises(SystemExit) as exit_info:
            ranker.main([stage, "--chembl-db", str(tmp_path / "absent.db"),
                         "-o", str(tmp_path / f"{stage}.csv"), *extra])
        assert exit_info.value.code != 2, f"{stage} rejected the documented order"
        assert "No database at" in str(exit_info.value)


@pytest.mark.parametrize("spelling", ["same", "symlink", "hardlink"])
def test_a_report_may_not_be_written_over_the_input_database(
    ranker, tmp_path, spelling
):
    """``--output`` naming the ChEMBL database would replace it with CSV.

    Read-only on the connection does not protect the file from a second write
    to the same name, and the identity has to be the filesystem's: a symlink or
    a hard link is the same file under another name.
    """
    path = _simple(tmp_path)
    before = path.read_bytes()
    target = {"same": path,
              "symlink": tmp_path / "link.db",
              "hardlink": tmp_path / "hard.db"}[spelling]
    if spelling == "symlink":
        target.symlink_to(path)
    elif spelling == "hardlink":
        os.link(path, target)

    with pytest.raises(SystemExit, match="Refusing to write the report"):
        ranker.main(["rank", "--chembl-db", str(path), "-o", str(target),
                     "--min-compounds", "0"])
    assert path.read_bytes() == before
    assert path.read_bytes()[:15] == b"SQLite format 3"


def test_the_uninstalled_fallback_is_as_strict_as_the_installed_guard(
    ranker, tmp_path, monkeypatch
):
    """The tool must not be laxer about destroying its input when uninstalled.

    ``path_identity`` is imported from the package, with a fallback for running
    the tool from a checkout. The fallback compared resolved path strings,
    which is not an identity: hard links to one file resolve to different
    names, so the guard accepted a report path that *was* the input database
    and the write truncated it.
    """
    # Load a second copy of the tool with the package import forced to fail,
    # which is the only way to reach the fallback definition.
    real_import = builtins.__import__

    def refuse_mmp_kg(name, *args, **kwargs):
        if name.startswith("mmp_kg"):
            raise ImportError("forced for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse_mmp_kg)
    spec = importlib.util.spec_from_file_location("ranker_uninstalled", TOOL)
    uninstalled = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(uninstalled)
    monkeypatch.undo()

    path = _simple(tmp_path)
    link = tmp_path / "another_name.db"
    os.link(path, link)
    assert path.samefile(link)
    # The fallback really is in use in this copy.
    assert uninstalled.EXACT_RELATIONS == frozenset({"="})

    before = path.read_bytes()
    with pytest.raises(SystemExit, match="Refusing to write the report"):
        uninstalled.main(["rank", "--chembl-db", str(path), "-o", str(link),
                          "--min-compounds", "0"])
    assert path.read_bytes() == before
    assert path.read_bytes()[:15] == b"SQLite format 3"


def test_a_padded_relation_is_classified_as_the_build_classifies_it(
    ranker, tmp_path
):
    """``" = "`` is exact, and a padded bound is still a bound.

    ``split_censored_measurements`` strips before classifying, so a tool that
    compared the raw string would report a different dataset from the one the
    build indexes -- and silently: a padded equals simply vanished from the
    comparison, taking its compounds with it.
    """
    path = tmp_path / "padded.db"
    con = _build(path)
    _insert_document(
        con, 1, "CHEMBL1",
        [{"assay_id": 10, "assay_type": "A", "standard_type": "CL",
          "activities": [
              {"molregno": m, "standard_relation": " = ",
               "standard_value": float(m)} for m in range(1, 8)
          ] + [
              # A nonbreaking space is whitespace to str.strip, and so to the
              # build; SQLite's TRIM does not strip it unless told to.
              {"molregno": m, "standard_relation": "\u00a0=\u00a0",
               "standard_value": float(m)} for m in range(8, 12)
          ] + [{"molregno": 99, "standard_relation": "\t<\n",
                "standard_value": 1.0},
               {"molregno": 97, "standard_relation": "\u00a0<\u00a0",
                "standard_value": 1.0},
               {"molregno": 96, "standard_relation": "\u3000>\u3000",
                "standard_value": 1.0},
               {"molregno": 98, "standard_relation": "   ",
                "standard_value": 2.0}]}],
    )
    _insert_document(
        con, 2, "CHEMBL2",
        [{"assay_id": 20, "assay_type": "A", "standard_type": "CL",
          "activities": [{"molregno": m, "standard_value": float(m)}
                         for m in range(1, 12)]}],
    )
    con.close()

    con = sqlite3.connect(path)
    schema = ranker.Schema(con)
    # The padded equals and the whitespace-only relation are exact; the padded
    # bound is not.
    exact = ranker.measurement_frame(schema, ("A",), None, exact_only=True)
    assert {99, 97, 96}.isdisjoint(set(exact["molregno"]))
    assert 98 in set(exact["molregno"])
    assert sorted(exact[exact["assay_id"] == 10]["molregno"]) == [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 98
    ]
    # And the censoring rate counts all three padded bounds, whatever the
    # padding: an ASCII control, a nonbreaking space, an ideographic space.
    ranking = ranker.rank_documents(schema, ("A",), 0, ())
    assert ranking.set_index("document").loc["CHEMBL1", "censored"] == 3
    # The comparison sees every shared compound, not none of them, and the two
    # paths agree on how many -- which is the point of one shared set.
    frame = ranker.comparability(
        ranker.measurement_frame(schema, ("A",), None, exact_only=False)
    )
    con.close()
    assert len(frame) == 1
    assert frame.iloc[0]["n_shared"] == 11
    assert frame.iloc[0]["pearson_r"] == 1.0


def test_the_whitespace_set_is_exactly_what_str_strip_strips(ranker):
    """Derived from the Unicode tables, not guessed, and kept in step with them.

    SQLite's ``TRIM`` has to be handed the characters to strip, so the set is
    written out rather than implied. If a future Python treats another
    character as whitespace, the build's ``.str.strip()`` would strip it and
    this constant would not, and the two paths would quietly disagree again --
    which is the defect this set replaced.
    """
    derived = "".join(c for c in map(chr, range(0x110000)) if c.isspace())
    assert ranker.WHITESPACE == derived
    # Embedded in the SQL as a literal, so it must not contain a quote.
    assert "'" not in ranker.WHITESPACE
    assert '"' not in ranker.WHITESPACE
