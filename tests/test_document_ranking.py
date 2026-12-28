"""Ranking candidate documents, and testing whether their assays may be pooled.

The ranking runs against the full ChEMBL dump, which no test can hold, so these
tests build small databases of the same *shape* and check the arithmetic and
the schema handling. Two things in particular have to hold: the censoring count
must use the repository's own definition rather than a second one, and an assay
pair with no shared compounds must still produce a row, because those rows are
what says whether pooling-on-evidence is possible at all.
"""

from __future__ import annotations

import importlib.util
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
                 row.get("standard_value", 1.0), assay.get("standard_units"),
                 assay.get("standard_type", "LogD7.4")),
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
    """Five compounds measured in two assays are five compounds, not eight."""
    path = _simple(tmp_path)
    con = ranker.connect(path)
    try:
        frame = ranker.rank_documents(ranker.Schema(con), ("A", "P"), 1, ())
        row = frame.iloc[0]
        assert row["compounds"] == 5
        assert row["activities"] == 8
        assert row["assays"] == 2
        assert row["compounds_per_assay"] == pytest.approx(2.5)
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
