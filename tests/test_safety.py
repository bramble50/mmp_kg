# -*- coding: utf-8 -*-
"""Regression tests for the data-integrity problems found in review."""

from __future__ import annotations

import shutil
import sqlite3

import pandas as pd
import pytest

from mmp_kg.settings import Settings
from mmp_kg.utils import mmpdb_utils


# ------------------------------------------------- output path must be safe
def test_output_path_may_not_alias_the_chembl_input(tmp_path, chembl_db):
    """Writing the mmpdb database over the ChEMBL dump destroyed it."""
    victim = tmp_path / "chembl.db"
    shutil.copy(chembl_db, victim)
    settings = Settings(chembl_sqlite_db=victim, temp_dir=tmp_path / "work")

    with pytest.raises(ValueError, match="the ChEMBL database"):
        mmpdb_utils.guard_output_path(victim, settings)

    # Untouched: the ChEMBL tables are still there.
    tables = {
        r[0] for r in sqlite3.connect(victim).execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    assert "activities" in tables


def test_output_path_may_not_alias_through_a_symlink(tmp_path, chembl_db):
    victim = tmp_path / "chembl.db"
    shutil.copy(chembl_db, victim)
    link = tmp_path / "link.db"
    link.symlink_to(victim)
    settings = Settings(chembl_sqlite_db=victim, temp_dir=tmp_path / "work")

    with pytest.raises(ValueError, match="the ChEMBL database"):
        mmpdb_utils.guard_output_path(link, settings)


def test_output_path_may_not_alias_the_intermediates(tmp_path):
    settings = Settings(temp_dir=tmp_path / "work")
    for name, label in (
        (mmpdb_utils.FRAGDB_FILENAME, "the fragment database"),
        (mmpdb_utils.PROPERTIES_FILENAME, "the properties file"),
        (mmpdb_utils.SMILES_FILENAME, "the SMILES file"),
    ):
        with pytest.raises(ValueError, match=label):
            mmpdb_utils.guard_output_path(settings.temp_dir / name, settings)


def test_a_distinct_output_path_is_allowed(tmp_path, chembl_db):
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path / "work")
    target = tmp_path / "out.mmpdb"
    assert mmpdb_utils.guard_output_path(target, settings) == target.resolve()


def test_failed_index_leaves_the_previous_output_intact(tmp_path, sample_smiles):
    """A failed rebuild must not destroy a previously valid database."""
    settings = Settings(temp_dir=tmp_path / "work", cpu_cores=1)
    settings.ensure_temp_dir()
    destination = tmp_path / "existing.mmpdb"
    destination.write_bytes(b"previous-database")

    frame = pd.DataFrame([{
        "molregno": name, "canonical_smiles": smiles, "standard_value": 1.0,
        "standard_relation": "=", "standard_units": "none", "standard_type": "logD",
        "assay_id": 1, "assay_organism": None, "assay_concat": "1 logD none none",
    } for smiles, name in sample_smiles])

    # No fragdb has been built, so indexing cannot run.
    with pytest.raises(FileNotFoundError):
        mmpdb_utils.run_mmpdb_index(frame, settings, mmpdb_file=destination)
    assert destination.read_bytes() == b"previous-database"


# ------------------------------------------------------- censored values
def _censored_frame() -> pd.DataFrame:
    """One exact measurement and one bound, for the same compound and assay."""
    return pd.DataFrame([
        {"molregno": "M1", "canonical_smiles": "CCO", "standard_value": 1.0,
         "standard_relation": "=", "assay_concat": "1 logD none none"},
        {"molregno": "M1", "canonical_smiles": "CCO", "standard_value": 11.0,
         "standard_relation": ">", "assay_concat": "1 logD none none"},
        {"molregno": "M2", "canonical_smiles": "CCC", "standard_value": 3.0,
         "standard_relation": None, "assay_concat": "1 logD none none"},
    ])


def test_bounds_are_excluded_from_exact_statistics(tmp_path):
    """'>11' must not be averaged in as an exact 11."""
    settings = Settings(temp_dir=tmp_path)
    kept = mmpdb_utils.drop_censored_measurements(_censored_frame(), settings)
    assert len(kept) == 2
    assert 11.0 not in set(kept["standard_value"])

    path = mmpdb_utils.write_properties_file(_censored_frame(), settings)
    rows = dict(
        line.split("\t") for line in path.read_text().splitlines()[1:]
    )
    # The mean would have been 6.0 had the bound been included.
    assert float(rows["M1"]) == pytest.approx(1.0)


def test_missing_relation_is_kept_by_default(tmp_path):
    settings = Settings(temp_dir=tmp_path)
    kept = mmpdb_utils.drop_censored_measurements(_censored_frame(), settings)
    assert "M2" in set(kept["molregno"])


def test_require_exact_relation_drops_unknown_relations(tmp_path):
    settings = Settings(temp_dir=tmp_path, require_exact_relation=True)
    kept = mmpdb_utils.drop_censored_measurements(_censored_frame(), settings)
    assert set(kept["molregno"]) == {"M1"}


def test_real_fixture_has_censored_rows_that_are_now_excluded(chembl_db, tmp_path):
    """The review counted 732 bounded rows in CHEMBL3301361; they are real."""
    from mmp_kg.connectors import get_dbase

    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    db = get_dbase("chembl", db_path=chembl_db)
    assays = db.make_query("assays_for_docid", doc_ids=[1], assay_types=["A", "P"])
    data = db.make_query(
        "assay_compounds_for_assay_ids", assay_ids=assays["assay_id"].tolist()
    )
    bounded = data["standard_relation"].isin(mmpdb_utils.CENSORED_RELATIONS).sum()
    assert bounded > 0
    kept = mmpdb_utils.drop_censored_measurements(data, settings)
    assert len(kept) == len(data) - bounded


# --------------------------------------------------------- reuse provenance
def test_title_round_trip():
    title = mmpdb_utils.build_title([2, 1], ["P", "A"])
    assert mmpdb_utils.parse_title(title) == {
        "docs": ["2", "1"], "assay_types": ["A", "P"]
    }


def test_title_fits_mmpdb_column():
    title = mmpdb_utils.build_title(list(range(500)), ["A", "P"])
    assert len(title) <= 255
