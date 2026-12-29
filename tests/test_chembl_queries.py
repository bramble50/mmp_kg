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


# --- The assay's target ----------------------------------------------------


def test_assay_queries_carry_the_canonical_target_id(chembl_db):
    """The CHEMBL id travels, not only the dump's integer key.

    A ``tid`` is local to one dump, for the reason
    ``canonical_document_ids`` gives for ``doc_id``, so the id is what lets a
    graph built from two dumps agree about a target.
    """
    db = get_dbase("chembl", db_path=chembl_db)
    assays = db.make_query("assays_for_docid", doc_ids=[1],
                           assay_types=["A", "P"])
    assert {"tid", "target_chembl_id"} <= set(assays.columns)
    named = assays[assays["target_chembl_id"].notna()]
    assert not named.empty, "the fixture's assays should name a target"
    for tid, chembl_id in zip(named["tid"], named["target_chembl_id"]):
        assert chembl_id.startswith("CHEMBL")
        assert str(int(tid)) in chembl_id


def test_an_assay_naming_no_target_keeps_its_measurements(chembl_db, tmp_path):
    """The target join must be a LEFT JOIN.

    Most ADME and physicochemical assays name no target. An inner join would
    drop every one of their measurements -- silently, and they are the bulk of
    this dataset.
    """
    import shutil
    import sqlite3

    copy = tmp_path / "no_target.db"
    shutil.copy(chembl_db, copy)
    con = sqlite3.connect(copy)
    assay_id, = con.execute(
        "SELECT assay_id FROM assays WHERE tid IS NOT NULL LIMIT 1"
    ).fetchone()
    con.close()

    # The same query either side of removing the target, so the comparison is
    # against what this query returns rather than against a second count of
    # the table that does not share its filters.
    db = get_dbase("chembl", db_path=copy)
    before = db.make_query("assay_compounds_for_assay_ids", assay_ids=[assay_id])
    assert not before.empty
    assert before["target_chembl_id"].notna().all()

    con = sqlite3.connect(copy)
    con.execute("UPDATE assays SET tid = NULL WHERE assay_id = ?", (assay_id,))
    con.commit()
    con.close()

    after = db.make_query("assay_compounds_for_assay_ids", assay_ids=[assay_id])
    assert len(after) == len(before)
    assert after["target_chembl_id"].isna().all()
