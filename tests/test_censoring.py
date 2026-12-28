"""What censoring cost, as counted and reported.

Every test here fails against ``master``: the censored rows were discarded at
``return frame.loc[keep]``, there was one aggregate log line for all fifteen
assays, and no report was written at all.
"""

from __future__ import annotations

import json
import logging

import pandas as pd
import pytest

from mmp_kg.connectors import get_dbase
from mmp_kg.settings import Settings
from mmp_kg.utils import censoring, mmpdb_utils

#: One assay with a floor, one without, and a compound measured both ways.
#:
#: ``FLOOR`` stands in for ChEMBL assay 3301370 -- human liver microsome
#: clearance, which reads from 3 to 150 and reports ``<3.0`` below that.
FLOOR = "1 CL mL.min-1.g-1 Homo sapiens"
CLEAN = "2 logD none none"


def _measurements() -> pd.DataFrame:
    """A frame shaped like the ChEMBL query's, with censoring in one assay."""
    rows = [
        # Measured exactly for the censored assay.
        ("A", FLOOR, 72.0, None),
        ("B", FLOOR, 54.5, None),
        # Only ever reported as a bound, in both directions.
        ("C", FLOOR, 3.0, "<"),
        ("D", FLOOR, 150.0, ">"),
        # Measured both ways, so it loses nothing.
        ("E", FLOOR, 21.4, None),
        ("E", FLOOR, 3.0, "<"),
        # A second assay that censors nothing.
        ("A", CLEAN, 1.1, None),
        ("C", CLEAN, 2.2, None),
    ]
    return pd.DataFrame([
        {
            "molregno": molregno,
            "canonical_smiles": "CCO",
            "standard_value": value,
            "standard_relation": relation,
            "standard_units": "none",
            "standard_type": "CL",
            "assay_id": 1,
            "assay_organism": None,
            "assay_concat": assay,
        }
        for molregno, assay, value, relation in rows
    ])


# ------------------------------------------------- the rows are retained
def test_the_split_hands_back_the_rows_it_removes(tmp_path):
    """``master`` returned the kept half alone and dropped the rest."""
    settings = Settings(temp_dir=tmp_path)
    kept, removed = mmpdb_utils.split_censored_measurements(
        _measurements(), settings
    )
    assert len(kept) == 5
    assert len(removed) == 3
    assert sorted(removed["standard_relation"]) == ["<", "<", ">"]
    # Disjoint, and together the whole frame.
    assert len(kept) + len(removed) == len(_measurements())
    assert not set(kept.index) & set(removed.index)


def test_dropping_still_returns_the_kept_half_alone(tmp_path):
    """The old entry point keeps its contract, the tests of it included."""
    settings = Settings(temp_dir=tmp_path)
    kept, _ = mmpdb_utils.split_censored_measurements(_measurements(), settings)
    assert mmpdb_utils.drop_censored_measurements(
        _measurements(), settings
    ).equals(kept)


def test_a_frame_with_no_relation_column_splits_into_everything_and_nothing(tmp_path):
    settings = Settings(temp_dir=tmp_path)
    frame = _measurements().drop(columns=["standard_relation"])
    kept, removed = mmpdb_utils.split_censored_measurements(frame, settings)
    assert len(kept) == len(frame)
    assert removed.empty
    assert list(removed.columns) == list(frame.columns)


# ------------------------------------------------------------ the record
def test_the_record_holds_the_compound_property_relation_triples(tmp_path):
    settings = Settings(temp_dir=tmp_path)
    record = censoring.CensoredMeasurements.from_assay_data(
        _measurements(), settings
    )
    triples = {
        (row.public_id, row.base_property, row.relation)
        for row in record.frame.itertuples()
    }
    assert triples == {
        ("C", "1_CL_mL.min-1.g-1_Homo_sapiens", "<"),
        ("D", "1_CL_mL.min-1.g-1_Homo_sapiens", ">"),
        ("E", "1_CL_mL.min-1.g-1_Homo_sapiens", "<"),
    }


def test_a_compound_measured_both_ways_has_lost_nothing(tmp_path):
    """E was bounded once and measured once, so its pairs are unaffected."""
    settings = Settings(temp_dir=tmp_path)
    record = censoring.CensoredMeasurements.from_assay_data(
        _measurements(), settings
    )
    assert record.censored_only("1_CL_mL.min-1.g-1_Homo_sapiens") == {"C", "D"}
    assert record.censored_only("2_logD_none_none") == frozenset()


def test_the_record_counts_the_directions_separately(tmp_path):
    """A floor truncates the good tail of a clearance assay, a ceiling the bad."""
    settings = Settings(temp_dir=tmp_path)
    record = censoring.CensoredMeasurements.from_assay_data(
        _measurements(), settings
    )
    assert record.directions("1_CL_mL.min-1.g-1_Homo_sapiens") == {
        "below": 2, "above": 1, "other": 0,
    }
    assert record.totals() == {
        "measurements_seen": 8, "censored": 3,
        "below": 2, "above": 1, "excluded_other": 0,
    }


def test_the_record_is_empty_when_nothing_was_censored(tmp_path):
    settings = Settings(temp_dir=tmp_path)
    clean = _measurements()
    clean = clean.loc[clean["standard_relation"].isna()]
    record = censoring.CensoredMeasurements.from_assay_data(clean, settings)
    assert record.frame.empty
    assert record.base_properties == ()
    assert record.totals()["censored"] == 0


def test_the_strict_policy_is_recorded_with_the_figures(tmp_path):
    """The two policies censor different rows, so a report names which ran."""
    strict = Settings(temp_dir=tmp_path, require_exact_relation=True)
    record = censoring.CensoredMeasurements.from_assay_data(
        _measurements(), strict
    )
    assert record.strict is True
    payload = censoring.report_payload(record, {})
    assert payload["policy"] == "strict"
    assert censoring.report_payload(
        censoring.CensoredMeasurements.from_assay_data(
            _measurements(), Settings(temp_dir=tmp_path)
        ),
        {},
    )["policy"] == "default"


# ------------------------------------------------------- the log per assay
def test_the_log_names_every_assay_that_lost_measurements(tmp_path, caplog):
    """``master`` logged one line for every assay at once."""
    settings = Settings(temp_dir=tmp_path)
    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.mmpdb_utils"):
        mmpdb_utils.split_censored_measurements(_measurements(), settings)

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        f"{FLOOR}: excluding 3 of 6 measurement(s)" in message
        for message in messages
    ), messages
    assert any("<: 2" in message and ">: 1" in message for message in messages)
    # The assay that lost nothing is not named.
    assert not any(CLEAN in message for message in messages)
    # The total survives, and says how many assays carry the loss.
    assert any(
        "Excluding 3 of 8 measurements" in message
        and "falling on 1 of 2 assay(s)" in message
        for message in messages
    ), messages


# ------------------------------------------------------- the pair counting
@pytest.fixture
def censored_pairs_mmpdb(delta_mmpdb):
    """Five compounds, one property, and every kind of pair at once.

    ``A`` and ``B`` are measured; ``C`` and ``E``'s only result was censored;
    ``D`` was never measured for the property at all.
    """
    return delta_mmpdb(
        ["A", "B", "C", "D", "E"],
        [
            (1, 1, 2, 1),   # A-B  both measured          -> usable
            (1, 1, 3, 1),   # A-C  one censored member    -> censoring alone
            (1, 3, 5, 1),   # C-E  both censored          -> censoring alone
            (1, 3, 4, 1),   # C-D  censored + unmeasured  -> wider count only
            (1, 1, 4, 1),   # A-D  measured + unmeasured  -> neither
        ],
        ["p"],
        [(1, 1, 1.0), (2, 1, 2.0)],
    )


def _record_for(censored, measured=()):
    """A record naming ``censored`` compounds for property ``p``."""
    rows = [
        {"molregno": name, "standard_relation": "<", "assay_concat": "p"}
        for name in censored
    ]
    kept = pd.DataFrame([
        {"molregno": name, "standard_relation": None, "assay_concat": "p"}
        for name in measured
    ], columns=["molregno", "standard_relation", "assay_concat"])
    return censoring.CensoredMeasurements.from_split(kept, pd.DataFrame(rows))


def test_a_pair_is_blocked_by_censoring_only_when_censoring_is_the_whole_gap(
    censored_pairs_mmpdb,
):
    """The two readings of "censoring cost us this pair", kept apart.

    ``C-D`` would be unusable whatever the assay had reported, D having never
    been measured, so it is counted in the wider figure alone.
    """
    mmpdb = get_dbase("mmpdb", db_path=censored_pairs_mmpdb)
    record = _record_for(["C", "E"], measured=["A", "B"])
    summary, unindexed = mmpdb_utils.censoring_summary(mmpdb, record)
    assert unindexed == {}

    assert summary["p"]["pairs"] == {
        "usable": 1,
        "blocked_by_censoring": 2,
        "blocked_with_a_censored_member": 3,
    }
    assert summary["p"]["compounds_censored_only"] == 2
    assert summary["p"]["compounds_measured"] == 2


def test_pair_rows_and_distinct_pairs_are_counted_separately(delta_mmpdb):
    """One unordered pair reached through three contexts is one pair, three rows."""
    database = delta_mmpdb(
        ["A", "C"],
        [(1, 1, 2, 1), (2, 1, 2, 2), (3, 2, 1, 3)],
        ["p"],
        [(1, 1, 1.0)],
    )
    mmpdb = get_dbase("mmpdb", db_path=database)
    summary, _ = mmpdb_utils.censoring_summary(
        mmpdb, _record_for(["C"], measured=["A"])
    )
    assert summary["p"]["pairs"]["blocked_by_censoring"] == 1
    assert summary["p"]["pair_rows"]["blocked_by_censoring"] == 3


def test_every_property_is_reported_even_where_nothing_was_censored(
    censored_pairs_mmpdb,
):
    """A property with no censoring reports zero rather than being left out.

    An absent entry is indistinguishable from a property the report never
    considered -- and, once a count reaches the graph, an absent value is a
    null, which deletes whatever the relationship held.
    """
    mmpdb = get_dbase("mmpdb", db_path=censored_pairs_mmpdb)
    summary, _ = mmpdb_utils.censoring_summary(
        mmpdb, censoring.CensoredMeasurements.empty()
    )
    assert set(summary) == {"p"}
    entry = summary["p"]
    assert entry["censored"] == 0
    assert entry["compounds_censored_only"] == 0
    assert entry["pairs"]["blocked_by_censoring"] == 0
    assert entry["pairs"]["blocked_with_a_censored_member"] == 0
    assert entry["pairs"]["usable"] == 1


# ------------------------------------------------------------- the report
def test_the_report_is_written_beside_the_scaling_report(
    censored_pairs_mmpdb, tmp_path
):
    """``master`` took no censoring record and wrote no report."""
    settings = Settings(temp_dir=tmp_path / "work")
    mmpdb_utils.export_graph_elements(
        censored_pairs_mmpdb, settings, spec=(),
        censored=_record_for(["C", "E"], measured=["A", "B"]),
    )
    out = settings.ensure_temp_dir() / mmpdb_utils.CENSORING_FILENAME
    assert out.exists()
    assert out.parent == (settings.ensure_temp_dir() / mmpdb_utils.SCALING_FILENAME).parent

    payload = json.loads(out.read_text())
    assert payload["policy"] == "default"
    assert payload["totals"]["censored"] == 2
    assert payload["properties"]["p"]["pairs"]["blocked_by_censoring"] == 2
    assert "imputed" in payload["note"]


def test_no_report_is_written_without_the_record(censored_pairs_mmpdb, tmp_path):
    """Silence and "nothing was censored" are different statements."""
    settings = Settings(temp_dir=tmp_path / "work")
    mmpdb_utils.export_graph_elements(censored_pairs_mmpdb, settings, spec=())
    assert not (settings.ensure_temp_dir() / mmpdb_utils.CENSORING_FILENAME).exists()


def test_an_earlier_report_is_not_left_to_stand_for_this_export(
    censored_pairs_mmpdb, tmp_path
):
    """An export with no record removes the report it finds.

    Reachable through ``--skip-mmpdb --force-reuse`` after a provenance
    mismatch, which exports without a censoring record: the previous build's
    figures would otherwise sit beside this export's CSVs, describing a dataset
    the reader has no way to identify. The same case
    ``provenance.empty_document_frames`` exists for.
    """
    settings = Settings(temp_dir=tmp_path / "work")
    report = settings.ensure_temp_dir() / mmpdb_utils.CENSORING_FILENAME
    mmpdb_utils.export_graph_elements(
        censored_pairs_mmpdb, settings, spec=(),
        censored=_record_for(["C", "E"], measured=["A", "B"]),
    )
    assert json.loads(report.read_text())["totals"]["censored"] == 2

    mmpdb_utils.export_graph_elements(censored_pairs_mmpdb, settings, spec=())
    assert not report.exists()


def test_the_report_does_not_overwrite_the_database_it_describes(
    censored_pairs_mmpdb, tmp_path
):
    """A database sitting at the report's own path is an input, not a target.

    ``build_graph`` catches the collision up front, but a direct export never
    runs that check, and the writer guarded only the ChEMBL database.
    """
    work = tmp_path / "work"
    work.mkdir()
    database = work / mmpdb_utils.CENSORING_FILENAME
    database.write_bytes(censored_pairs_mmpdb.read_bytes())
    settings = Settings(temp_dir=work)

    with pytest.raises(ValueError, match="an input file"):
        mmpdb_utils.export_graph_elements(
            database, settings, spec=(),
            censored=_record_for(["C", "E"], measured=["A", "B"]),
        )
    assert database.read_bytes() == censored_pairs_mmpdb.read_bytes()

    # And the discard path is guarded too, or the database would be unlinked.
    with pytest.raises(ValueError, match="an input file"):
        mmpdb_utils.export_graph_elements(database, settings, spec=())
    assert database.exists()


def test_the_policy_recorded_is_the_policy_applied(tmp_path):
    """Leaving ``settings`` out must not label strict counts "default".

    The split resolves the process-wide settings for itself, so it filtered
    strictly while the record read ``require_exact_relation`` off the ``None``
    it was handed and reported the loose policy.
    """
    from mmp_kg.settings import set_settings

    strict = Settings(temp_dir=tmp_path, require_exact_relation=True)
    set_settings(strict)
    try:
        record = censoring.CensoredMeasurements.from_assay_data(_measurements())
    finally:
        set_settings(Settings(temp_dir=tmp_path))

    # Strict mode keeps only '=', and this frame holds none.
    assert len(record.frame) == len(_measurements())
    assert record.strict is True
    assert censoring.report_payload(record, {})["policy"] == "strict"


def test_an_empty_frame_still_records_the_policy(tmp_path):
    settings = Settings(temp_dir=tmp_path, require_exact_relation=True)
    record = censoring.CensoredMeasurements.from_assay_data(
        pd.DataFrame(), settings
    )
    assert record.frame.empty
    assert censoring.report_payload(record, {})["policy"] == "strict"


def test_the_report_path_is_validated_before_anything_is_written(tmp_path):
    """It is an output like any other, so it cannot be an input or a twin."""
    settings = Settings(temp_dir=tmp_path, chembl_sqlite_db=tmp_path / "chembl.db")
    planned = mmpdb_utils.planned_output_paths(settings)
    assert planned["the censoring report"] == tmp_path / mmpdb_utils.CENSORING_FILENAME

    clash = Settings(
        temp_dir=tmp_path,
        chembl_sqlite_db=tmp_path / mmpdb_utils.CENSORING_FILENAME,
    )
    with pytest.raises(ValueError, match="the censoring report"):
        mmpdb_utils.validate_paths(clash)


# --------------------------------------------------- against the real data
def test_the_fixture_censoring_falls_on_the_clearance_assays(chembl_db, tmp_path):
    """Censoring is concentrated, which is why a per-assay report was needed.

    Six of the fifteen assays carry all 732 censored measurements, and 358 of
    them -- 32.5% of that assay's rows -- are human liver microsome clearance
    (ChEMBL assay 3301370), against 6.3% of the build.
    """
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    db = get_dbase("chembl", db_path=chembl_db)
    assays = db.make_query("assays_for_docid", doc_ids=[1], assay_types=["A", "P"])
    data = db.make_query(
        "assay_compounds_for_assay_ids", assay_ids=assays["assay_id"].tolist()
    )
    record = censoring.CensoredMeasurements.from_assay_data(data, settings)

    assert record.totals() == {
        "measurements_seen": 11649, "censored": 732,
        "below": 504, "above": 228, "excluded_other": 0,
    }
    assert len(record.base_properties) == 6
    clearance = "3301370_CL_mL.min-1.g-1_Homo_sapiens"
    assert record.directions(clearance) == {"below": 274, "above": 84, "other": 0}
    assert record.seen_by_property[clearance] == 1102
    # Every censored measurement in this assay is the compound's only result.
    assert len(record.censored_only(clearance)) == 358


# ------------------------- censoring against other exclusions
def _relation_frame(relation, assay="1 CL none none") -> pd.DataFrame:
    """Two compounds on one assay, the second carrying ``relation``."""
    return pd.DataFrame([
        {"molregno": "A", "standard_relation": "=", "standard_value": 1.0,
         "assay_concat": assay},
        {"molregno": "B", "standard_relation": relation, "standard_value": 2.0,
         "assay_concat": assay},
    ])


def test_a_null_relation_dropped_by_strict_mode_is_not_censoring(tmp_path):
    """Strict mode removes most of ChEMBL, and none of it for being bounded.

    An exact measurement carries a null relation in this dataset; strict mode
    excludes it, which is documented behaviour. It is not evidence of a
    detection limit, and counting it as one attributed blocked pairs to an
    assay window that was never reached.
    """
    settings = Settings(temp_dir=tmp_path, require_exact_relation=True)
    record = censoring.CensoredMeasurements.from_assay_data(
        _relation_frame(None), settings
    )
    assert record.directions("1_CL_none_none") == {
        "below": 0, "above": 0, "other": 1,
    }
    assert record.censored_only("1_CL_none_none") == frozenset()
    assert record.excluded_other_only("1_CL_none_none") == {"B"}
    assert record.totals()["censored"] == 0
    assert record.totals()["excluded_other"] == 1


def test_an_approximate_relation_is_not_censoring_either(tmp_path):
    """The default policy drops '~' and '!=' as inexact, not as bounded."""
    settings = Settings(temp_dir=tmp_path)
    for relation in ("~", "!="):
        record = censoring.CensoredMeasurements.from_assay_data(
            _relation_frame(relation), settings
        )
        assert record.censored_only("1_CL_none_none") == frozenset(), relation
        assert record.totals()["censored"] == 0, relation
        assert record.totals()["excluded_other"] == 1, relation


def test_an_inexact_relation_blocks_no_pair_by_censoring(delta_mmpdb, tmp_path):
    """The pair counts must not move for an exclusion that is not a bound."""
    database = delta_mmpdb(["A", "B"], [(1, 1, 2, 1)], ["1_CL_none_none"],
                           [(1, 1, 1.0)])
    mmpdb = get_dbase("mmpdb", db_path=database)
    for settings, relation in (
        (Settings(temp_dir=tmp_path, require_exact_relation=True), None),
        (Settings(temp_dir=tmp_path), "~"),
    ):
        record = censoring.CensoredMeasurements.from_assay_data(
            _relation_frame(relation), settings
        )
        properties, _ = mmpdb_utils.censoring_summary(mmpdb, record)
        entry = properties["1_CL_none_none"]
        assert entry["pairs"]["blocked_by_censoring"] == 0, relation
        assert entry["pairs"]["blocked_with_a_censored_member"] == 0, relation
        assert entry["excluded_other"] == 1, relation
        assert entry["compounds_excluded_other_only"] == 1, relation

    # And a real bound on the same pair does block it.
    record = censoring.CensoredMeasurements.from_assay_data(
        _relation_frame("<"), Settings(temp_dir=tmp_path)
    )
    properties, _ = mmpdb_utils.censoring_summary(mmpdb, record)
    assert properties["1_CL_none_none"]["pairs"]["blocked_by_censoring"] == 1


# ----------------------------- assays that lost every measurement
def test_an_assay_that_lost_everything_is_still_reported(delta_mmpdb, tmp_path):
    """The worst case was the one case the per-property section omitted.

    An assay whose every measurement was censored has no column in the
    properties file, so ``mmpdb index`` never sees it and there is no
    ``property_name`` row to key a report entry on. The totals counted its rows
    while the per-property section passed over it in silence.
    """
    # Assay A is measured exactly for both compounds; assay B has only bounds.
    assay_data = pd.DataFrame([
        {"molregno": "A", "standard_relation": None, "standard_value": 1.0,
         "assay_concat": "1 A none none"},
        {"molregno": "B", "standard_relation": None, "standard_value": 2.0,
         "assay_concat": "1 A none none"},
        {"molregno": "A", "standard_relation": "<", "standard_value": 3.0,
         "assay_concat": "2 B none none"},
        {"molregno": "B", "standard_relation": ">", "standard_value": 150.0,
         "assay_concat": "2 B none none"},
    ])
    settings = Settings(temp_dir=tmp_path)
    record = censoring.CensoredMeasurements.from_assay_data(assay_data, settings)

    # The built database holds assay A only, exactly as mmpdb index would.
    database = delta_mmpdb(["A", "B"], [(1, 1, 2, 1)], ["1_A_none_none"],
                           [(1, 1, 1.0), (2, 1, 2.0)])
    mmpdb = get_dbase("mmpdb", db_path=database)
    properties, unindexed = mmpdb_utils.censoring_summary(mmpdb, record)

    assert set(properties) == {"1_A_none_none"}
    assert set(unindexed) == {"2_B_none_none"}
    entry = unindexed["2_B_none_none"]
    assert entry["censored"] == 2
    assert entry["censored_below"] == 1 and entry["censored_above"] == 1
    assert entry["compounds_censored_only"] == 2
    assert entry["pairs"]["usable"] == 0
    assert entry["pairs"]["blocked_by_censoring"] == 1
    # No graph node or scale is invented for an assay the build does not hold.
    assert entry["indexed"] is False
    assert entry["scale"] is None
    assert properties["1_A_none_none"]["indexed"] is True

    payload = censoring.report_payload(record, properties, unindexed)
    assert payload["totals"]["censored"] == 2
    assert "2_B_none_none" in payload["unindexed_properties"]
    assert "2_B_none_none" not in payload["properties"]


def test_the_log_names_an_assay_the_build_holds_no_property_for(
    tmp_path, caplog
):
    settings = Settings(temp_dir=tmp_path)
    record = censoring.CensoredMeasurements.from_assay_data(
        pd.DataFrame([
            {"molregno": "A", "standard_relation": "<", "standard_value": 3.0,
             "assay_concat": "2 B none none"},
        ]),
        settings,
    )
    unindexed = censoring.summarise_unindexed(
        record, [], pd.DataFrame({"compound1": [], "compound2": [], "pair_key": []})
    )
    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.censoring"):
        censoring.log_property_losses(record, {}, unindexed)
    assert any(
        "2_B_none_none: NOT INDEXED" in r.getMessage() for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


def test_the_unindexed_section_is_present_and_empty_when_every_assay_survived(
    censored_pairs_mmpdb,
):
    mmpdb = get_dbase("mmpdb", db_path=censored_pairs_mmpdb)
    record = _record_for(["C", "E"], measured=["A", "B"])
    properties, unindexed = mmpdb_utils.censoring_summary(mmpdb, record)
    assert unindexed == {}
    assert censoring.report_payload(record, properties, unindexed)[
        "unindexed_properties"
    ] == {}


def test_an_assay_with_no_z_column_is_not_reported_as_losing_everything(
    tmp_path, caplog
):
    """An absent column is not proof that every measurement was excluded.

    A ``z`` column needs spread to standardise, so under
    ``--property-scale z`` an assay measured exactly on one compound and
    censored on the other is written on no scale at all -- while its exact
    endpoint is still in ``record.measured``. Asserting an empty measured set
    for every unindexed assay reported that compound as not measured, dropped
    the pair it blocks, and had the log claim all of the rows were excluded.
    """
    assay_data = pd.DataFrame([
        # Assay A varies, so it keeps a z column and the build succeeds.
        {"molregno": "P", "standard_relation": None, "standard_value": 1.0,
         "assay_concat": "1 A none none"},
        {"molregno": "Q", "standard_relation": None, "standard_value": 5.0,
         "assay_concat": "1 A none none"},
        # Assay D has one exact value and one bound, so it has no spread.
        {"molregno": "P", "standard_relation": None, "standard_value": 7.0,
         "assay_concat": "2 D none none"},
        {"molregno": "Q", "standard_relation": "<", "standard_value": 3.0,
         "assay_concat": "2 D none none"},
    ])
    settings = Settings(temp_dir=tmp_path, property_scales=("z",))

    # The premise, through the real writer rather than assumed: only A is
    # written, so D reaches mmpdb as no property at all.
    written = mmpdb_utils.write_properties_file(assay_data, settings)
    columns = written.read_text().splitlines()[0].split()[1:]
    assert columns == ["1_A_none_none__z"]

    record = censoring.CensoredMeasurements.from_assay_data(assay_data, settings)
    pairs = pd.DataFrame({"compound1": ["P"], "compound2": ["Q"]})
    pairs["pair_key"] = censoring.unordered_pair_key(pairs)
    unindexed = censoring.summarise_unindexed(record, columns, pairs)

    assert set(unindexed) == {"2_D_none_none"}
    entry = unindexed["2_D_none_none"]
    assert entry["unindexed_reason"] == censoring.NO_COLUMN_DESPITE_EXACT_MEASUREMENTS
    assert entry["measurements_seen"] == 2
    assert entry["censored"] == 1 and entry["excluded_other"] == 0
    # P kept an exact 7.0, so it is measured and the pair it makes with the
    # censored-only Q is blocked by censoring alone.
    assert entry["compounds_measured"] == 1
    assert entry["pairs"]["blocked_by_censoring"] == 1
    assert entry["pairs"]["usable"] == 0

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.censoring"):
        censoring.log_property_losses(record, {}, unindexed)
    line = next(
        r.getMessage() for r in caplog.records
        if r.name == "mmp_kg.utils.censoring" and "2_D_none_none" in r.getMessage()
    )
    assert "1 of 2 measurement(s) excluded" in line, line
    assert "all 2 measurement(s)" not in line, line


def test_an_assay_that_lost_everything_says_so(delta_mmpdb, tmp_path):
    """The other branch of the same field, so the two are never conflated."""
    assay_data = pd.DataFrame([
        {"molregno": "A", "standard_relation": None, "standard_value": 1.0,
         "assay_concat": "1 A none none"},
        {"molregno": "B", "standard_relation": None, "standard_value": 2.0,
         "assay_concat": "1 A none none"},
        {"molregno": "A", "standard_relation": "<", "standard_value": 3.0,
         "assay_concat": "2 B none none"},
        {"molregno": "B", "standard_relation": ">", "standard_value": 150.0,
         "assay_concat": "2 B none none"},
    ])
    record = censoring.CensoredMeasurements.from_assay_data(
        assay_data, Settings(temp_dir=tmp_path)
    )
    database = delta_mmpdb(["A", "B"], [(1, 1, 2, 1)], ["1_A_none_none"],
                           [(1, 1, 1.0), (2, 1, 2.0)])
    mmpdb = get_dbase("mmpdb", db_path=database)
    _, unindexed = mmpdb_utils.censoring_summary(mmpdb, record)
    entry = unindexed["2_B_none_none"]
    assert entry["unindexed_reason"] == censoring.ALL_MEASUREMENTS_EXCLUDED
    assert entry["compounds_measured"] == 0
