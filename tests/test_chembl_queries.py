# -*- coding: utf-8 -*-
"""The ChEMBL SQL layer, exercised against real ChEMBL rows."""

from __future__ import annotations

import pytest

from mmp_kg.connectors import get_available_dbases, get_dbase
from mmp_kg.connectors.chembl_sql import ChemSqlDb


def test_sources_registered():
    assert get_available_dbases() == ["chembl", "mmpdb"]


def test_templates_listed():
    templates = ChemSqlDb.get_available_query_templates()
    assert "assays_for_docid" in templates
    assert "assay_compounds_for_assay_ids" in templates


def test_resolve_chembl_document_id(chembl_db):
    db = get_dbase("chembl", db_path=chembl_db)
    assert db.resolve_doc_ids(["CHEMBL3301361"]) == [1]


def test_resolve_rejects_unknown_document(chembl_db):
    db = get_dbase("chembl", db_path=chembl_db)
    with pytest.raises(ValueError, match="not present"):
        db.resolve_doc_ids(["CHEMBL0000000"])


def test_assay_type_filter_is_applied(chembl_db):
    """'A' alone is ADME; the AstraZeneca set also carries physchem as 'P'."""
    db = get_dbase("chembl", db_path=chembl_db)
    adme = db.make_query("assays_for_docid", doc_ids=[1], assay_types=["A"])
    both = db.make_query("assays_for_docid", doc_ids=[1], assay_types=["A", "P"])
    assert set(adme["assay_type"]) == {"A"}
    assert len(both) > len(adme)


def test_assay_compounds_have_structures(chembl_db):
    db = get_dbase("chembl", db_path=chembl_db)
    assays = db.make_query("assays_for_docid", doc_ids=[1], assay_types=["A", "P"])
    data = db.make_query(
        "assay_compounds_for_assay_ids", assay_ids=assays["assay_id"].tolist()
    )
    assert not data.empty
    assert data["canonical_smiles"].notna().all()
    assert data["standard_value"].notna().all()
    # assay_concat is the per-assay property label used by the mmpdb properties file
    assert data["assay_concat"].str.contains(" ").all()


def test_empty_parameter_is_rejected(chembl_db):
    db = get_dbase("chembl", db_path=chembl_db)
    with pytest.raises(ValueError, match="empty"):
        db.make_query("assays_for_docid", doc_ids=[], assay_types=["A"])


def test_unknown_template_is_rejected(chembl_db):
    db = get_dbase("chembl", db_path=chembl_db)
    with pytest.raises(KeyError):
        db.make_query("no_such_template")


def test_missing_database_reports_clearly(tmp_path):
    db = get_dbase("chembl", db_path=tmp_path / "absent.db")
    with pytest.raises(FileNotFoundError, match="MMPKG_CHEMBL_SQLITE_DB"):
        db.get_connection()


def test_doc_id_is_bound_not_interpolated(chembl_db):
    """A doc id that looks like SQL must not be executed as SQL."""
    db = get_dbase("chembl", db_path=chembl_db)
    with pytest.raises(ValueError, match="not present"):
        db.resolve_doc_ids(["CHEMBL1'; DROP TABLE assays; --"])
    # the table is still there
    assert not db.make_query(
        "assays_for_docid", doc_ids=[1], assay_types=["A"]
    ).empty
