"""Regression tests for the data-integrity problems found in review."""

from __future__ import annotations

import hashlib
import os
import pathlib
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


@pytest.mark.parametrize("name", [
    mmpdb_utils.FRAGDB_FILENAME,
    mmpdb_utils.PROPERTIES_FILENAME,
    mmpdb_utils.SMILES_FILENAME,
])
def test_mmpdb_output_may_not_alias_an_intermediate(tmp_path, chembl_db, name):
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path / "work")
    with pytest.raises(ValueError, match="same file"):
        mmpdb_utils.validate_paths(settings, mmpdb_file=settings.temp_dir / name)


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
    # Read the raw column by name: the file also carries the scaled columns
    # (see mmp_kg.utils.property_scaling), and it is the raw value that says
    # whether the bound was averaged in.
    lines = [line.split("\t") for line in path.read_text().splitlines()]
    raw = lines[0].index("1_logD_none_none")
    rows = {line[0]: line[raw] for line in lines[1:]}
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
def test_title_round_trip(tmp_path, chembl_db):
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    title = mmpdb_utils.build_title(["CHEMBL2", "CHEMBL1"], settings)
    parsed = mmpdb_utils.parse_title(title)
    assert parsed["docs"] == "CHEMBL1,CHEMBL2"      # canonical order
    assert parsed["assay_types"] == "A,P"
    assert parsed["digest"] == mmpdb_utils.provenance_digest(
        mmpdb_utils.provenance_record(["CHEMBL1", "CHEMBL2"], settings))


# ============================================================ re-review cases

def _sha(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def test_intermediate_may_not_alias_the_input(tmp_path, chembl_db):
    """An allowance for a working file must not waive protection of a source.

    Setting the ChEMBL path to the fragdb path previously waived the input
    protection for that path, and the fragment step then unlinked the source.
    """
    work = tmp_path / "work"
    work.mkdir()
    victim = work / mmpdb_utils.FRAGDB_FILENAME
    shutil.copy(chembl_db, victim)
    digest = _sha(victim)
    settings = Settings(chembl_sqlite_db=victim, temp_dir=work)

    with pytest.raises(ValueError):
        mmpdb_utils.validate_paths(settings)
    with pytest.raises(ValueError):
        mmpdb_utils.guard_output_path(victim, settings)
    assert victim.exists()
    assert _sha(victim) == digest, "the source was modified"


@pytest.mark.parametrize("filename", [
    "smiles.smi", "properties.tsv", "fragments.fragdb", "mmp.mmpdb",
])
def test_working_file_symlinked_to_the_input_is_refused(tmp_path, chembl_db, filename):
    """Writing through a symlink writes to its target and truncated the source."""
    work = tmp_path / "work"
    work.mkdir()
    source = tmp_path / "source.db"
    shutil.copy(chembl_db, source)
    digest = _sha(source)
    (work / filename).symlink_to(source)
    settings = Settings(chembl_sqlite_db=source, temp_dir=work)

    with pytest.raises(ValueError):
        mmpdb_utils.validate_paths(settings)
    assert _sha(source) == digest, "the source was modified"


def test_csv_exports_are_validated_too(tmp_path, chembl_db):
    work = tmp_path / "work"
    work.mkdir()
    source = tmp_path / "source.db"
    shutil.copy(chembl_db, source)
    digest = _sha(source)
    (work / "get_compound_nodes.csv").symlink_to(source)
    settings = Settings(chembl_sqlite_db=source, temp_dir=work)

    # Only a problem when CSVs are actually requested.
    mmpdb_utils.validate_paths(settings, write_csv=False)
    with pytest.raises(ValueError, match="CSV"):
        mmpdb_utils.validate_paths(settings, write_csv=True)
    assert _sha(source) == digest


def test_two_outputs_may_not_be_the_same_file(tmp_path, chembl_db):
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path / "work")
    with pytest.raises(ValueError, match="same file"):
        mmpdb_utils.validate_paths(
            settings, mmpdb_file=settings.temp_dir / mmpdb_utils.FRAGDB_FILENAME
        )


def test_end_to_end_run_leaves_the_source_byte_for_byte_intact(tmp_path, chembl_db):
    """The reported data loss, end to end through the CLI."""
    from click.testing import CliRunner

    from mmp_kg.create_graph import cli

    source = tmp_path / "source.db"
    shutil.copy(chembl_db, source)
    digest = _sha(source)

    result = CliRunner().invoke(cli, [
        "--doc-id", "1", "--chembl-db", str(source), "--mmpdb-file", str(source),
        "--temp-dir", str(tmp_path / "work"), "--no-load",
    ])
    assert result.exit_code != 0
    assert _sha(source) == digest, "the ChEMBL source was modified"
    tables = {r[0] for r in sqlite3.connect(source).execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "activities" in tables


# -------------------------------------------------------- strict relations
def _mixed_relations() -> pd.DataFrame:
    return pd.DataFrame([
        {"molregno": "EQ", "standard_value": 1.0, "standard_relation": "=",
         "assay_concat": "a"},
        {"molregno": "APPROX", "standard_value": 2.0, "standard_relation": "~",
         "assay_concat": "a"},
        {"molregno": "NEQ", "standard_value": 3.0, "standard_relation": "!=",
         "assay_concat": "a"},
        {"molregno": "BOUND", "standard_value": 4.0, "standard_relation": ">",
         "assay_concat": "a"},
        {"molregno": "NULL", "standard_value": 5.0, "standard_relation": None,
         "assay_concat": "a"},
    ])


def test_strict_mode_keeps_only_equality(tmp_path):
    """'~' and '!=' are not exact values and were previously retained."""
    settings = Settings(temp_dir=tmp_path, require_exact_relation=True)
    kept = mmpdb_utils.drop_censored_measurements(_mixed_relations(), settings)
    assert sorted(kept["molregno"]) == ["EQ"]


def test_default_mode_keeps_equality_and_nulls_only(tmp_path):
    settings = Settings(temp_dir=tmp_path)
    kept = mmpdb_utils.drop_censored_measurements(_mixed_relations(), settings)
    assert sorted(kept["molregno"]) == ["EQ", "NULL"]


def test_strict_mode_rejects_a_missing_relation_column(tmp_path):
    settings = Settings(temp_dir=tmp_path, require_exact_relation=True)
    with pytest.raises(ValueError, match="no .*standard_relation"):
        mmpdb_utils.drop_censored_measurements(
            _mixed_relations().drop(columns=["standard_relation"]), settings
        )


def test_default_mode_tolerates_a_missing_relation_column(tmp_path):
    settings = Settings(temp_dir=tmp_path)
    frame = _mixed_relations().drop(columns=["standard_relation"])
    assert len(mmpdb_utils.drop_censored_measurements(frame, settings)) == len(frame)


# ------------------------------------------------------------- provenance
def test_digest_covers_the_exact_relation_setting(tmp_path, chembl_db):
    """Reuse across a changed measurement policy was previously accepted."""
    lax = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path,
                   require_exact_relation=False)
    strict = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path,
                      require_exact_relation=True)
    a = mmpdb_utils.provenance_digest(mmpdb_utils.provenance_record(["CHEMBL1"], lax))
    b = mmpdb_utils.provenance_digest(mmpdb_utils.provenance_record(["CHEMBL1"], strict))
    assert a != b


def test_digest_uses_canonical_document_ids(tmp_path, chembl_db):
    """Two sources both numbering a document doc_id=1 must not match."""
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    a = mmpdb_utils.provenance_digest(
        mmpdb_utils.provenance_record(["CHEMBL3301361"], settings))
    b = mmpdb_utils.provenance_digest(
        mmpdb_utils.provenance_record(["CHEMBL1134459"], settings))
    assert a != b


def test_digest_survives_title_truncation(tmp_path, chembl_db):
    """A long document list must not push the digest out of the title."""
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    documents = [f"CHEMBL{i}" for i in range(400)]
    title = mmpdb_utils.build_title(documents, settings)
    assert len(title) <= 255
    parsed = mmpdb_utils.parse_title(title)
    expected = mmpdb_utils.provenance_digest(
        mmpdb_utils.provenance_record(documents, settings))
    assert parsed["digest"] == expected


def test_canonical_document_ids_from_the_fixture(chembl_db):
    from mmp_kg.connectors import get_dbase

    db = get_dbase("chembl", db_path=chembl_db)
    assert db.canonical_document_ids([1]) == ["CHEMBL3301361"]


# ======================================================== third-review cases

def _case_insensitive(directory: pathlib.Path) -> bool:
    probe = directory / "CaseProbe.tmp"
    probe.write_text("x")
    try:
        return (directory / "caseprobe.tmp").exists()
    finally:
        probe.unlink()


@pytest.mark.parametrize("filename", [
    "smiles.smi", "properties.tsv", "fragments.fragdb", "mmp.mmpdb",
])
def test_working_file_hardlinked_to_the_input_is_refused(
    tmp_path, chembl_db, filename
):
    """Resolving a path does not detect a hard link: same inode, different name."""
    work = tmp_path / "work"
    work.mkdir()
    source = tmp_path / "source.db"
    shutil.copy(chembl_db, source)
    digest = _sha(source)
    os.link(source, work / filename)
    settings = Settings(chembl_sqlite_db=source, temp_dir=work)

    # The precondition that makes this case distinct from the symlink one.
    assert (work / filename).samefile(source)
    assert mmpdb_utils._resolve(work / filename) != mmpdb_utils._resolve(source)

    with pytest.raises(ValueError):
        mmpdb_utils.validate_paths(settings)
    with pytest.raises(ValueError):
        mmpdb_utils.guard_output_path(work / filename, settings)
    assert _sha(source) == digest, "the source was modified"


def test_path_identity_detects_a_hard_link(tmp_path):
    a = tmp_path / "a"
    a.write_text("x")
    b = tmp_path / "b"
    os.link(a, b)
    assert mmpdb_utils.path_identity(a) == mmpdb_utils.path_identity(b)
    assert mmpdb_utils.path_identity(a) != mmpdb_utils.path_identity(tmp_path / "c")


def test_case_differing_name_of_the_input_is_refused(tmp_path, chembl_db):
    """On a case-insensitive volume, SMILES.SMI and smiles.smi are one file."""
    work = tmp_path / "work"
    work.mkdir()
    if not _case_insensitive(work):
        pytest.skip("filesystem is case-sensitive; the two names are two files")

    source = work / "SMILES.SMI"
    shutil.copy(chembl_db, source)
    digest = _sha(source)
    settings = Settings(chembl_sqlite_db=source, temp_dir=work)

    with pytest.raises(ValueError):
        mmpdb_utils.validate_paths(settings)
    assert _sha(source) == digest, "the source was modified"


# -------------------------------------------- staged output must be an mmpdb
def test_staged_non_database_does_not_replace_the_destination(
    tmp_path, chembl_db, monkeypatch
):
    """A successful subprocess that wrote text must not destroy a good database.

    mmpdb picks its output format from the suffix unless told otherwise, so a
    destination named `.csv` previously yielded text that replaced a valid
    database.
    """
    work = tmp_path / "work"
    work.mkdir()
    destination = tmp_path / "previous.csv"
    destination.write_bytes(b"a-valid-previous-database")
    digest = _sha(destination)

    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=work)
    settings.ensure_temp_dir()
    (work / mmpdb_utils.FRAGDB_FILENAME).write_bytes(b"fragdb")

    frame = pd.DataFrame([{
        "molregno": "M1", "canonical_smiles": "CCO", "standard_value": 1.0,
        "standard_relation": "=", "assay_concat": "a",
    }])

    def fake_run(command):
        # Succeed, writing a text file where a database was expected.
        pathlib.Path(command[command.index("-o") + 1]).write_text("smiles\tid\n")
        return 0

    monkeypatch.setattr(mmpdb_utils, "run_and_log_process", fake_run)
    with pytest.raises(RuntimeError, match="not a SQLite database"):
        mmpdb_utils.run_mmpdb_index(frame, settings, mmpdb_file=destination)
    assert _sha(destination) == digest, "the previous database was replaced"


def test_index_requests_the_mmpdb_output_format(tmp_path, chembl_db, monkeypatch):
    """The format must be explicit, not guessed from the destination suffix."""
    work = tmp_path / "work"
    work.mkdir()
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=work)
    settings.ensure_temp_dir()
    (work / mmpdb_utils.FRAGDB_FILENAME).write_bytes(b"fragdb")
    seen = {}

    def fake_run(command):
        seen["command"] = command
        return 1          # fail before any replacement

    monkeypatch.setattr(mmpdb_utils, "run_and_log_process", fake_run)
    frame = pd.DataFrame([{
        "molregno": "M1", "canonical_smiles": "CCO", "standard_value": 1.0,
        "standard_relation": "=", "assay_concat": "a",
    }])
    with pytest.raises(RuntimeError):
        mmpdb_utils.run_mmpdb_index(frame, settings, mmpdb_file=tmp_path / "out.csv")
    command = seen["command"]
    assert command[command.index("--out") + 1] == "mmpdb"


def test_validate_mmpdb_file_accepts_a_real_database(tmp_path, sample_smiles):
    settings = Settings(temp_dir=tmp_path / "work", cpu_cores=1)
    frame = pd.DataFrame([{
        "molregno": name, "canonical_smiles": smiles,
        "standard_value": float(i), "standard_relation": "=",
        "assay_concat": "1 logD none none",
    } for i, (smiles, name) in enumerate(sample_smiles, start=1)])
    fragdb = mmpdb_utils.run_smiles_fragment(frame, settings)
    built = mmpdb_utils.run_mmpdb_index(frame, settings, fragdb_file=fragdb)
    mmpdb_utils.validate_mmpdb_file(built)      # must not raise


def test_validate_mmpdb_file_rejects_a_foreign_database(tmp_path, chembl_db):
    with pytest.raises(RuntimeError, match="not an mmpdb one"):
        mmpdb_utils.validate_mmpdb_file(chembl_db)


# ------------------------------------------------- data digest for reuse
def _rows(values) -> pd.DataFrame:
    return pd.DataFrame([{
        "molregno": f"M{i}", "canonical_smiles": "CCO", "assay_concat": "a",
        "standard_relation": "=", "standard_value": v,
    } for i, v in enumerate(values, start=1)])


def test_data_digest_changes_when_a_measurement_changes():
    """Ids alone do not pin a build: a dataset can be revised in place."""
    assert mmpdb_utils.data_digest(_rows([1.0, 2.0, 2.8])) != \
        mmpdb_utils.data_digest(_rows([7.0, 7.0, 7.0]))


def test_data_digest_ignores_row_order():
    frame = _rows([1.0, 2.0, 2.8])
    shuffled = frame.iloc[::-1].reset_index(drop=True)
    assert mmpdb_utils.data_digest(frame) == mmpdb_utils.data_digest(shuffled)


def test_data_digest_distinguishes_relations():
    a = _rows([1.0])
    b = a.copy()
    b.loc[0, "standard_relation"] = ">"
    assert mmpdb_utils.data_digest(a) != mmpdb_utils.data_digest(b)


def test_data_digest_distinguishes_structures():
    a = _rows([1.0])
    b = a.copy()
    b.loc[0, "canonical_smiles"] = "CCC"
    assert mmpdb_utils.data_digest(a) != mmpdb_utils.data_digest(b)


def test_provenance_digest_covers_the_measurements(tmp_path, chembl_db):
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    a = mmpdb_utils.provenance_digest(mmpdb_utils.provenance_record(
        ["CHEMBL1"], settings, _rows([1.0, 2.0])))
    b = mmpdb_utils.provenance_digest(mmpdb_utils.provenance_record(
        ["CHEMBL1"], settings, _rows([7.0, 7.0])))
    assert a != b


# ======================================================== fourth-review cases

@pytest.mark.parametrize("spelling", ["tilde", "missing-intermediate"])
def test_unexpanded_output_spelling_cannot_alias_the_input(
    tmp_path, chembl_db, monkeypatch, spelling
):
    """os.stat() does not expand '~', and fails on a missing intermediate.

    Statting the path as written therefore produced a path key while the file
    it actually names produced a device/inode key, and the two compared
    unequal even though they were one file.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))

    source = home / "source.db"
    shutil.copy(chembl_db, source)
    digest = _sha(source)
    settings = Settings(chembl_sqlite_db=source, temp_dir=home / "work")

    output = (
        pathlib.Path("~/source.db") if spelling == "tilde"
        else home / "missing" / ".." / "source.db"
    )

    with pytest.raises(ValueError):
        mmpdb_utils.guard_output_path(output, settings)
    with pytest.raises(ValueError):
        mmpdb_utils.validate_paths(settings, mmpdb_file=output)
    assert _sha(source) == digest, "the source was modified"


def test_path_identity_expands_and_resolves(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))
    target = home / "f.db"
    target.write_text("x")

    assert mmpdb_utils.path_identity("~/f.db") == mmpdb_utils.path_identity(target)
    assert mmpdb_utils.path_identity(home / "missing" / ".." / "f.db") == \
        mmpdb_utils.path_identity(target)
    # An existing file is keyed by the filesystem, not by its spelling.
    assert mmpdb_utils.path_identity(target)[0] == "file"


def test_end_to_end_home_relative_output_leaves_the_input_intact(
    tmp_path, chembl_db, monkeypatch
):
    from click.testing import CliRunner

    from mmp_kg.create_graph import cli

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    source = home / "source.db"
    shutil.copy(chembl_db, source)
    digest = _sha(source)

    result = CliRunner().invoke(cli, [
        "--doc-id", "1", "--chembl-db", str(source),
        "--mmpdb-file", "~/source.db",
        "--temp-dir", str(home / "work"), "--no-load",
    ])
    assert result.exit_code != 0
    assert _sha(source) == digest, "the ChEMBL source was modified"
    tables = {r[0] for r in sqlite3.connect(source).execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "activities" in tables


# ------------------------------------------- staged validation completeness
def test_required_tables_cover_every_table_the_export_reads():
    """The hand-written list omitted rule_environment_statistics.

    A name the query binds in its own ``WITH`` clause is not a table and is
    excluded on both sides: counted as one, it is a table no mmpdb database
    has, so every build fails validation as "not an mmpdb one".
    """
    import re

    from mmp_kg.connectors.mmpdb_sql import QUERIES

    referenced, defined = set(), set()
    for query in QUERIES.values():
        referenced.update(re.findall(r"(?:FROM|JOIN)\s+([a-z_]+)", query))
        defined.update(re.findall(r"(?:WITH|,)\s+([a-z_]+)\s+AS\s*\(", query))
    assert referenced - defined <= mmpdb_utils.MMPDB_TABLES
    assert "rule_environment_statistics" in mmpdb_utils.MMPDB_TABLES
    # The queries do define at least one, so the exclusion is exercised here
    # rather than only in principle.
    assert defined
    assert not defined & mmpdb_utils.MMPDB_TABLES


def test_staged_database_missing_a_queried_table_is_rejected(
    tmp_path, chembl_db, sample_smiles, monkeypatch
):
    """A database missing only rule_environment_statistics validated, then
    replaced a good destination and failed at export."""
    work = tmp_path / "work"
    work.mkdir()
    build_settings = Settings(temp_dir=work, cpu_cores=1)
    frame = pd.DataFrame([{
        "molregno": name, "canonical_smiles": smiles,
        "standard_value": float(i), "standard_relation": "=",
        "assay_concat": "1 logD none none",
    } for i, (smiles, name) in enumerate(sample_smiles, start=1)])
    fragdb = mmpdb_utils.run_smiles_fragment(frame, build_settings)
    good = mmpdb_utils.run_mmpdb_index(frame, build_settings, fragdb_file=fragdb)

    crippled = tmp_path / "crippled.mmpdb"
    shutil.copy(good, crippled)
    with sqlite3.connect(crippled) as connection:
        connection.execute("DROP TABLE rule_environment_statistics")

    with pytest.raises(RuntimeError, match="rule_environment_statistics"):
        mmpdb_utils.validate_mmpdb_file(crippled)

    # And it must not replace a valid destination.
    destination = tmp_path / "previous.mmpdb"
    shutil.copy(good, destination)
    digest = _sha(destination)
    second = tmp_path / "work2"
    second.mkdir()
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=second)
    settings.ensure_temp_dir()
    (second / mmpdb_utils.FRAGDB_FILENAME).write_bytes(b"fragdb")

    def fake_run(command):
        shutil.copy(crippled, command[command.index("-o") + 1])
        return 0

    monkeypatch.setattr(mmpdb_utils, "run_and_log_process", fake_run)
    with pytest.raises(RuntimeError, match="rule_environment_statistics"):
        mmpdb_utils.run_mmpdb_index(frame, settings, mmpdb_file=destination)
    assert _sha(destination) == digest, "the previous database was replaced"


# ========================================================= fifth-review cases

def test_failed_fragment_run_keeps_a_symlinked_targets_file(tmp_path, monkeypatch):
    """A regression: the guard's resolved path was unlinked, deleting the target.

    Writes must act on the directory entry, not on what a symlink there points
    at, or a failed rebuild destroys an unrelated file and leaves a dangling
    link.
    """
    external = tmp_path / "external" / "real.fragdb"
    external.parent.mkdir()
    external.write_bytes(b"an important external fragment database")
    digest = _sha(external)

    work = tmp_path / "work"
    work.mkdir()
    (work / mmpdb_utils.FRAGDB_FILENAME).symlink_to(external)

    settings = Settings(chembl_sqlite_db=tmp_path / "absent.db", temp_dir=work)
    settings.ensure_temp_dir()
    frame = pd.DataFrame([{
        "molregno": "M1", "canonical_smiles": "CCO", "standard_value": 1.0,
        "standard_relation": "=", "assay_concat": "a",
    }])

    monkeypatch.setattr(mmpdb_utils, "run_and_log_process", lambda command: 1)
    with pytest.raises(RuntimeError, match="unchanged"):
        mmpdb_utils.run_smiles_fragment(frame, settings)

    assert external.exists(), "the symlink target was deleted"
    assert _sha(external) == digest, "the symlink target was modified"


def test_successful_fragment_run_replaces_the_entry_not_the_target(
    tmp_path, monkeypatch
):
    """On success the symlink entry is replaced; the target keeps its content."""
    external = tmp_path / "external" / "real.fragdb"
    external.parent.mkdir()
    external.write_bytes(b"external content")
    digest = _sha(external)

    work = tmp_path / "work"
    work.mkdir()
    entry = work / mmpdb_utils.FRAGDB_FILENAME
    entry.symlink_to(external)

    settings = Settings(chembl_sqlite_db=tmp_path / "absent.db", temp_dir=work)
    settings.ensure_temp_dir()
    frame = pd.DataFrame([{
        "molregno": "M1", "canonical_smiles": "CCO", "standard_value": 1.0,
        "standard_relation": "=", "assay_concat": "a",
    }])

    def fake_run(command):
        pathlib.Path(command[command.index("-o") + 1]).write_bytes(b"new fragdb")
        return 0

    monkeypatch.setattr(mmpdb_utils, "run_and_log_process", fake_run)
    mmpdb_utils.run_smiles_fragment(frame, settings)

    assert _sha(external) == digest, "the symlink target was overwritten"
    assert not entry.is_symlink(), "the entry should now be a real file"
    assert entry.read_bytes() == b"new fragdb"


def test_write_path_does_not_follow_the_final_symlink(tmp_path):
    target = tmp_path / "target"
    target.write_text("x")
    link = tmp_path / "link"
    link.symlink_to(target)

    assert mmpdb_utils.write_path(link) == link           # the entry
    assert mmpdb_utils._resolve(link) == target.resolve()  # the target
    # Identity still sees through the link, so collisions are still caught.
    assert mmpdb_utils.path_identity(link) == mmpdb_utils.path_identity(target)


# ------------------------------------------- CSV exports vs the source mmpdb
def test_csv_export_cannot_overwrite_the_database_it_reads(
    tmp_path, sample_smiles, monkeypatch
):
    """An up-front check cannot catch this while neither file exists yet."""
    work = tmp_path / "work"
    work.mkdir()
    settings = Settings(temp_dir=work, cpu_cores=1)
    frame = pd.DataFrame([{
        "molregno": name, "canonical_smiles": smiles,
        "standard_value": float(i), "standard_relation": "=",
        "assay_concat": "1 logD none none",
    } for i, (smiles, name) in enumerate(sample_smiles, start=1)])
    fragdb = mmpdb_utils.run_smiles_fragment(frame, settings)
    built = mmpdb_utils.run_mmpdb_index(frame, settings, fragdb_file=fragdb)

    # A CSV target that is another name for the database being read.
    alias = work / "get_compound_nodes.csv"
    os.link(built, alias)
    digest = _sha(built)

    with pytest.raises(ValueError):
        mmpdb_utils.export_graph_elements(built, settings, write_csv=True)
    assert _sha(built) == digest, "the database was overwritten by a CSV write"
    mmpdb_utils.validate_mmpdb_file(built)      # still readable
    assert alias.exists()


def test_csv_export_case_only_alias(tmp_path, sample_smiles):
    """The macOS spelling: work/get_compound_nodes.CSV as the database."""
    work = tmp_path / "work"
    work.mkdir()
    if not _case_insensitive(work):
        pytest.skip("filesystem is case-sensitive; the two names are two files")

    settings = Settings(temp_dir=work, cpu_cores=1)
    frame = pd.DataFrame([{
        "molregno": name, "canonical_smiles": smiles,
        "standard_value": float(i), "standard_relation": "=",
        "assay_concat": "1 logD none none",
    } for i, (smiles, name) in enumerate(sample_smiles, start=1)])
    fragdb = mmpdb_utils.run_smiles_fragment(frame, settings)
    built = mmpdb_utils.run_mmpdb_index(
        frame, settings, fragdb_file=fragdb,
        mmpdb_file=work / "get_compound_nodes.CSV",
    )
    digest = _sha(built)

    with pytest.raises(ValueError):
        mmpdb_utils.export_graph_elements(built, settings, write_csv=True)
    assert _sha(built) == digest
    mmpdb_utils.validate_mmpdb_file(built)


# ------------------------------------- a home-relative path builds and reuses
def test_home_relative_output_builds_then_reuses(tmp_path, chembl_db, monkeypatch):
    """Building with '~/out.mmpdb' then reusing it must agree on the path."""
    from click.testing import CliRunner

    from mmp_kg.create_graph import cli

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))

    common = [
        "--doc-id", "1", "--chembl-db", str(chembl_db),
        "--mmpdb-file", "~/out.mmpdb",
        "--temp-dir", str(home / "work"), "--no-load",
    ]
    runner = CliRunner()
    build = runner.invoke(cli, common)
    assert build.exit_code == 0, build.output
    assert (home / "out.mmpdb").exists()

    reuse = runner.invoke(cli, [*common, "--skip-mmpdb"])
    assert reuse.exit_code == 0, reuse.output

    def counts(output):
        return [line.split()[-1] for line in output.splitlines()
                if line.strip().startswith("get_")]

    assert counts(reuse.output) == counts(build.output)


# ========================================================= sixth-review cases

def test_parent_symlink_before_dotdot_agrees_with_identity(tmp_path, chembl_db):
    """abspath collapses '..' lexically; resolve follows the link first.

    The two then name different directories, so a check against one does not
    protect a write to the other.
    """
    (tmp_path / "external" / "folder").mkdir(parents=True)
    (tmp_path / "external" / "work").mkdir()
    (tmp_path / "project" / "work").mkdir(parents=True)
    (tmp_path / "project" / "link").symlink_to(tmp_path / "external" / "folder")

    source = tmp_path / "chembl.db"
    shutil.copy(chembl_db, source)
    digest = _sha(source)
    (tmp_path / "project" / "work" / "smiles.smi").symlink_to(source)

    awkward = tmp_path / "project" / "link" / ".." / "work"
    written = mmpdb_utils.write_path(awkward / mmpdb_utils.SMILES_FILENAME)
    identity = mmpdb_utils.path_identity(awkward / mmpdb_utils.SMILES_FILENAME)

    # Both must land in external/work, the directory the link's target holds.
    assert written.parent == (tmp_path / "external" / "work").resolve()
    assert identity == ("path", written)

    # And the real run must leave the ChEMBL source alone.
    settings = Settings(chembl_sqlite_db=source, temp_dir=awkward)
    frame = pd.DataFrame([{
        "molregno": "M1", "canonical_smiles": "CCO", "standard_value": 1.0,
        "standard_relation": "=", "assay_concat": "a",
    }])
    mmpdb_utils.write_smiles_file(frame, settings)
    assert _sha(source) == digest, "the ChEMBL source was overwritten"


@pytest.mark.parametrize(
    "writer",
    ["smiles", "properties", "csv"],
)
def test_text_writers_do_not_follow_a_final_symlink(
    tmp_path, sample_smiles, writer
):
    """to_csv opens the path and follows the link, whatever path we hand it."""
    external = tmp_path / "external" / "keepme"
    external.parent.mkdir()
    external.write_text("important external content")
    digest = _sha(external)

    work = tmp_path / "work"
    work.mkdir()
    settings = Settings(temp_dir=work, cpu_cores=1)
    frame = pd.DataFrame([{
        "molregno": name, "canonical_smiles": smiles,
        "standard_value": float(i), "standard_relation": "=",
        "assay_concat": "1 logD none none",
    } for i, (smiles, name) in enumerate(sample_smiles, start=1)])

    if writer == "smiles":
        entry = work / mmpdb_utils.SMILES_FILENAME
        entry.symlink_to(external)
        produced = mmpdb_utils.write_smiles_file(frame, settings)
    elif writer == "properties":
        entry = work / mmpdb_utils.PROPERTIES_FILENAME
        entry.symlink_to(external)
        produced = mmpdb_utils.write_properties_file(frame, settings)
    else:
        entry = work / "get_compound_nodes.csv"
        entry.symlink_to(external)
        fragdb = mmpdb_utils.run_smiles_fragment(frame, settings)
        built = mmpdb_utils.run_mmpdb_index(frame, settings, fragdb_file=fragdb)
        mmpdb_utils.export_graph_elements(built, settings, write_csv=True)
        produced = entry

    assert _sha(external) == digest, "the external target was overwritten"
    assert not entry.is_symlink(), "the entry should have been replaced"
    assert produced.exists()


def test_quoted_home_relative_temp_dir(tmp_path, monkeypatch):
    """A quoted '~/work' reaches us verbatim; the shell expands only unquoted."""
    home = tmp_path / "home"
    home.mkdir()
    working = tmp_path / "cwd"
    working.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(working)

    settings = Settings(temp_dir=pathlib.Path("~/new-work"), cpu_cores=1)
    created = settings.ensure_temp_dir()

    assert created == (home / "new-work").resolve()
    assert not (working / "~").exists(), "a literal '~' directory was created"

    frame = pd.DataFrame([{
        "molregno": "M1", "canonical_smiles": "CCO", "standard_value": 1.0,
        "standard_relation": "=", "assay_concat": "a",
    }])
    out = mmpdb_utils.write_smiles_file(frame, settings)
    assert out == home / "new-work" / mmpdb_utils.SMILES_FILENAME
    assert out.exists()
    assert not (working / "~").exists()


# ================================================== second follow-up review

def test_reuse_rejects_a_database_built_by_an_older_provenance_version(
    tmp_path_factory, sample_smiles
):
    """The recorded inputs can match while the properties built from them do not.

    Version 4 left a concentration column holding a zero unscaled and
    standardised the raw numbers; this version drops the zero and takes the
    logarithm of the rest. Nothing in the record changes, so only the version
    stops ``--skip-mmpdb`` reusing the older database.
    """
    import click

    from mmp_kg.create_graph import check_reuse_provenance

    temp_dir = tmp_path_factory.mktemp("provenance")
    settings = Settings(temp_dir=temp_dir, cpu_cores=1)
    frame = pd.DataFrame([
        {"molregno": name, "canonical_smiles": smiles,
         "standard_value": 10.0 ** i, "standard_relation": "=",
         "standard_type": "Solubility", "standard_units": "nM",
         "assay_concat": "1 Solubility nM none"}
        for i, (smiles, name) in enumerate(sample_smiles, start=1)
    ])
    fragdb = mmpdb_utils.run_smiles_fragment(frame, settings)
    database = mmpdb_utils.run_mmpdb_index(frame, settings, fragdb_file=fragdb)

    # As built, by this version: accepted.
    check_reuse_provenance(database, [], settings, frame)

    # The same database as version 4 would have titled it: the digest is the
    # one that version computed, which differs only in the version field.
    record = mmpdb_utils.provenance_record([], settings, frame)
    older = dict(record, version=4)
    title = (
        f"mmp_kg v4 digest={mmpdb_utils.provenance_digest(older)} version=4 "
        f"assay_types={','.join(record['assay_types'])}"
    )
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE dataset SET title = ?", (title,))

    assert mmpdb_utils.read_provenance(database)["version"] == "4"
    with pytest.raises(click.ClickException, match="provenance version 4"):
        check_reuse_provenance(database, [], settings, frame)

    # --force-reuse still overrides, as it does for any other mismatch.
    check_reuse_provenance(database, [], settings, frame, force=True)
