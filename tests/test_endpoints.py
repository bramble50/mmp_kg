"""What each property column measures, and the evidence for pooling two of them.

The behaviour against a live Neo4j is at the end of this module; the rest
covers the derivation itself, and that the export carries it without changing
what anything is keyed on.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from mmp_kg.settings import Settings
from mmp_kg.utils import endpoints, mmpdb_utils, property_scaling

CLEARANCE = ("CL", "mL.min-1.g-1", "Homo sapiens")
LOGD = ("LogD7.4", None, None)


def _row(assay_id, standard_type, units, organism, molregno=1, value=1.0,
         relation="="):
    concat = f"{assay_id} {standard_type} {units or 'none'} {organism or 'none'}"
    return {
        "assay_concat": concat,
        "assay_id": assay_id,
        "standard_type": standard_type,
        "standard_units": units,
        "assay_organism": organism,
        "molregno": molregno,
        "standard_value": value,
        "standard_relation": relation,
    }


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


# ----------------------------------------------------------- the key itself
def test_the_key_leaves_the_assay_out():
    """That is the whole difference from a property column name."""
    key = endpoints.endpoint_key(*CLEARANCE)
    assert "3301370" not in key
    assert endpoints.endpoint_key(*CLEARANCE) == key


def test_the_key_folds_case_and_whitespace():
    """ChEMBL spells one organism several ways across depositions."""
    assert endpoints.endpoint_key("CL", "mL.min-1.g-1", "Homo sapiens") == \
        endpoints.endpoint_key("cl", "mL.min-1.g-1", " Homo   sapiens ")


def test_the_key_keeps_unit_spellings_apart(caplog):
    """Deciding two spellings mean one unit is a chemistry judgement.

    ``Papp`` is in ChEMBL 37 as ``10^-6 cm/s``, ``10'-6 cm/s``, ``10-6 cm/s``
    and ``nm/s``. Guessing they are one unit would pool assays on a typo; one
    of them is not even the same unit.
    """
    keys = {
        endpoints.endpoint_key("Papp", unit, "Homo sapiens")
        for unit in ("10^-6 cm/s", "10'-6 cm/s", "10-6 cm/s", "nm/s")
    }
    assert len(keys) == 4


def test_a_missing_field_is_a_sentinel_not_a_null():
    """A null cell in an export frame removes a stored property.

    So an unknown organism has to be a value that says "not known", not an
    absence that deletes whatever an earlier build wrote.
    """
    key = endpoints.endpoint_key(*LOGD)
    assert key.count(endpoints.UNKNOWN) == 2
    assert endpoints.normalise_field(None) == endpoints.UNKNOWN
    assert endpoints.normalise_field("   ") == endpoints.UNKNOWN
    assert endpoints.normalise_field(float("nan")) == endpoints.UNKNOWN


def test_a_field_cannot_smuggle_in_the_separator():
    """Otherwise two different endpoints could produce one key."""
    assert endpoints.KEY_SEPARATOR not in endpoints.normalise_field("a|b")
    first = endpoints.endpoint_key("a|b", "c", "d")
    second = endpoints.endpoint_key("a", "b|c", "d")
    assert first != second


# ------------------------------------------------------------ decomposition
def test_a_column_is_decomposed_under_the_name_the_export_uses():
    """The join is the sanitised name, which is what the header carries."""
    build = endpoints.BuildEndpoints.from_assay_data(
        _frame([_row("3301370", *CLEARANCE)])
    )
    name = property_scaling.sanitise_property_name(
        "3301370 CL mL.min-1.g-1 Homo sapiens"
    )
    assert name in build.columns
    assert build.columns[name].standard_type == "cl"
    assert build.columns[name].assay_id == "3301370"


def test_two_assays_measuring_one_endpoint_share_its_key():
    build = endpoints.BuildEndpoints.from_assay_data(
        _frame([_row("1", *CLEARANCE), _row("2", *CLEARANCE)])
    )
    assert len(build.columns) == 2
    assert len(build.by_endpoint()) == 1
    assert len(build.shared_endpoints()) == 1


def test_assays_differing_only_in_organism_are_not_one_endpoint():
    """Rat clearance is not human clearance, however alike the columns look."""
    build = endpoints.BuildEndpoints.from_assay_data(_frame([
        _row("1", "CL", "mL.min-1.g-1", "Homo sapiens"),
        _row("2", "CL", "mL.min-1.g-1", "Rattus norvegicus"),
    ]))
    assert len(build.by_endpoint()) == 2
    assert build.shared_endpoints() == {}


def test_an_endpoint_measured_once_is_still_an_endpoint():
    """Otherwise the graph's endpoint set would depend on how many assays
    happened to be loaded."""
    build = endpoints.BuildEndpoints.from_assay_data(
        _frame([_row("1", *CLEARANCE)])
    )
    assert len(build.by_endpoint()) == 1
    assert build.shared_endpoints() == {}


def test_the_assay_type_is_carried_so_potency_can_be_left_out(caplog):
    """The key does not separate potency assays by target.

    An ``IC50`` in nM against human is one endpoint whatever protein it was
    measured against, and potency is target-specific in a way logD is not. A
    query grouping by endpoint needs to exclude ``B`` and ``F`` without parsing
    names, so the assay type is a field.
    """
    rows = [_row("1", "IC50", "nM", "Homo sapiens"),
            _row("2", "IC50", "nM", "Homo sapiens")]
    rows[0]["assay_type"] = "B"
    rows[1]["assay_type"] = "B"
    build = endpoints.BuildEndpoints.from_assay_data(_frame(rows))
    assert {c.assay_type for c in build.columns.values()} == {"b"}
    # And both still land on one endpoint, which is the point being made.
    assert len(build.shared_endpoints()) == 1


def test_a_frame_without_an_assay_type_still_decomposes():
    """A caller that built the frame itself should get what it can have."""
    build = endpoints.BuildEndpoints.from_assay_data(
        _frame([_row("1", *CLEARANCE)])
    )
    column = next(iter(build.columns.values()))
    assert column.assay_type == endpoints.UNKNOWN
    assert column.standard_type == "cl"


def test_assay_data_without_the_fields_degrades_rather_than_failing(caplog):
    """A caller that built the frame itself, as several tests do."""
    with caplog.at_level("WARNING"):
        build = endpoints.BuildEndpoints.from_assay_data(
            pd.DataFrame([{"molregno": "1", "document_chembl_id": "CHEMBL1"}])
        )
    assert build.columns == {}
    assert "endpoints" in caplog.text


def test_an_empty_frame_decomposes_to_nothing():
    assert endpoints.BuildEndpoints.from_assay_data(pd.DataFrame()).columns == {}
    assert endpoints.BuildEndpoints.from_assay_data(None).columns == {}


# ------------------------------------------------------------- the evidence
def test_a_pair_sharing_no_compounds_is_reported_not_dropped():
    """Across ChEMBL most pairs sharing an endpoint share no compounds.

    A report of only the comparable pairs would read as though pooling were
    generally supported, which is the opposite of what the data says.
    """
    data = _frame([
        _row("1", *CLEARANCE, molregno=1, value=10.0),
        _row("2", *CLEARANCE, molregno=2, value=11.0),
    ])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    evidence = endpoints.comparability(data, build)
    assert len(evidence) == 1
    assert evidence.iloc[0]["verdict"] == "no_overlap"
    assert evidence.iloc[0]["n_shared"] == 0


def test_two_assays_that_agree_are_measured_as_agreeing():
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    row = endpoints.comparability(data, build).iloc[0]
    assert row["verdict"] == "measured"
    assert row["n_shared"] == 8
    assert row["pearson_r"] == pytest.approx(1.0)
    assert row["median_abs_difference"] == pytest.approx(0.0)


def test_two_assays_that_disagree_are_measured_as_disagreeing():
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(9 - m))
           for m in range(1, 9)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    row = endpoints.comparability(data, build).iloc[0]
    assert row["pearson_r"] == pytest.approx(-1.0)
    assert row["mean_difference"] == pytest.approx(0.0)
    assert row["median_abs_difference"] > 0


def test_too_few_shared_compounds_gets_no_correlation():
    """Four points show r = 1.0 by chance often enough to mislead."""
    shared = endpoints.MIN_SHARED_FOR_STATISTICS - 1
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m))
         for m in range(1, shared + 1)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m))
           for m in range(1, shared + 1)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    row = endpoints.comparability(data, build).iloc[0]
    assert row["verdict"] == "too_few_shared"
    assert row["pearson_r"] == endpoints.UNKNOWN


def test_a_bounded_measurement_is_not_a_number_and_does_not_count():
    """It is a threshold, so it cannot enter a correlation."""
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 7)]
        + [_row("2", *CLEARANCE, molregno=m, value=99.0, relation="<")
           for m in (7, 8)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    row = endpoints.comparability(data, build).iloc[0]
    assert row["n_shared"] == 6
    assert row["pearson_r"] == pytest.approx(1.0)


def test_replicates_are_averaged_as_the_build_averages_them():
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m) - 1.0)
           for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m) + 1.0)
           for m in range(1, 9)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    row = endpoints.comparability(data, build).iloc[0]
    assert row["n_shared"] == 8
    assert row["median_abs_difference"] == pytest.approx(0.0)


def test_nothing_to_pool_produces_no_rows_rather_than_a_guess():
    data = _frame([_row("1", *CLEARANCE), _row("2", "LogD7.4", None, None)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    evidence = endpoints.comparability(data, build)
    assert evidence.empty
    assert list(evidence.columns)[:4] == [
        "start_id", "end_id", endpoints.ENDPOINT_KEY, "n_shared",
    ]


def test_the_evidence_never_holds_a_null_cell():
    """A null cell removes a stored Neo4j property rather than leaving it.

    The dangerous frame is a *mixed* one: a pair that could be compared puts
    the statistic columns in the frame, and a pair that could not then holds
    nothing in them. A rerun whose pairs stopped overlapping would otherwise
    strip the figures off relationships an earlier run wrote.
    """
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("3", *CLEARANCE, molregno=99, value=1.0)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    evidence = endpoints.comparability(data, build)
    assert len(evidence) == 3
    assert set(evidence["verdict"]) == {"measured", "no_overlap"}
    assert not evidence.isna().to_numpy().any()
    uncomparable = evidence.loc[evidence["verdict"] == "no_overlap"]
    assert set(uncomparable["pearson_r"]) == {endpoints.UNKNOWN}
    assert set(uncomparable["mean_difference"]) == {endpoints.UNKNOWN}


@pytest.mark.filterwarnings("ignore:.*constant.*")
@pytest.mark.filterwarnings("ignore:invalid value encountered in divide")
def test_a_correlation_that_does_not_exist_is_the_sentinel_at_the_source():
    """Measured where it is computed, not only where the frame is filled.

    A column with no spread has no correlation with anything and pandas says
    NaN. The frame is swept for nulls afterwards as well, but that sweep is
    there for the cells a verdict leaves empty; this one has to be right where
    the figure is produced, or ``_statistics`` is unusable on its own.
    """
    constant = pd.Series([5.0] * 8, index=[str(i) for i in range(8)])
    varying = pd.Series([float(i) for i in range(8)], index=constant.index)
    out = endpoints._statistics(constant, varying)
    assert out["pearson_r"] == endpoints.UNKNOWN
    assert out["spearman_rho"] == endpoints.UNKNOWN
    assert isinstance(out["mean_difference"], float)
    assert isinstance(out["sd_difference"], float)


@pytest.mark.filterwarnings("ignore:.*constant.*")
@pytest.mark.filterwarnings("ignore:invalid value encountered in divide")
def test_a_column_with_no_spread_records_the_sentinel_not_a_null():
    """Pandas says NaN for the correlation; NaN would delete the property."""
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=5.0) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m))
           for m in range(1, 9)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    row = endpoints.comparability(data, build).iloc[0]
    assert row["verdict"] == "measured"
    assert row["pearson_r"] == endpoints.UNKNOWN
    assert row["sd_difference"] == pytest.approx(row["sd_difference"])


# ------------------------------------------------------------- attaching it
def _export(rows) -> tuple[dict[str, pd.DataFrame], endpoints.BuildEndpoints]:
    """A minimal export shaped like the real one, after scale annotation."""
    data = _frame(rows)
    build = endpoints.BuildEndpoints.from_assay_data(data)
    names = sorted(build.columns)
    properties = pd.DataFrame({"name": [f"{n}__z" for n in names] + names})
    properties = property_scaling.annotate_property_scale(properties, "name")
    frames = {
        "get_property_nodes": properties,
        "get_compound_property_edges": property_scaling.annotate_property_scale(
            pd.DataFrame({"start_id": ["1"] * len(names), "end_id": names,
                          "property_name": names})
        ),
        # ``rule_key`` is the statistic's identity and the loader refuses a
        # frame without it, rightly: merged on the endpoints alone, two
        # properties' statistics for one transformation would collapse into one
        # relationship and the load would still report itself complete.
        "get_fragment_fragment_edges": property_scaling.annotate_property_scale(
            pd.DataFrame({"start_id": ["a"] * len(names), "end_id": ["b"] * len(names),
                          "property_name": names, "count": [3] * len(names),
                          "rule_key": [f"a>>b|[*:1]C|1|{n}" for n in names]})
        ),
    }
    evidence = endpoints.comparability(data, build)
    return endpoints.attach(frames, build, evidence), build


def test_the_property_node_carries_the_decomposition():
    frames, _ = _export([_row("3301370", *CLEARANCE)])
    row = frames["get_property_nodes"].iloc[0]
    assert row[endpoints.STANDARD_TYPE] == "cl"
    assert row[endpoints.STANDARD_UNITS] == "ml.min-1.g-1"
    assert row[endpoints.ASSAY_ORGANISM] == "homo sapiens"
    assert row[endpoints.ASSAY_ID] == "3301370"


def test_both_scales_of_one_column_point_at_one_endpoint():
    """The scale suffix is not part of what a column measures."""
    frames, _ = _export([_row("3301370", *CLEARANCE)])
    keys = set(frames["get_property_nodes"][endpoints.ENDPOINT_KEY])
    assert len(keys) == 1
    edges = frames["get_property_endpoint_edges"]
    assert len(edges) == 2
    assert set(edges["end_id"]) == keys


def test_the_endpoint_node_is_keyed_the_way_the_relationships_name_it():
    """Otherwise the join from a measurement to its endpoint does not close."""
    frames, _ = _export([_row("1", *CLEARANCE), _row("2", *CLEARANCE)])
    node_keys = set(frames["get_endpoint_nodes"][endpoints.ENDPOINT_KEY])
    assert set(frames["get_compound_property_edges"][endpoints.ENDPOINT_KEY]) \
        == node_keys
    assert set(frames["get_fragment_fragment_edges"][endpoints.ENDPOINT_KEY]) \
        == node_keys


def test_the_endpoint_node_counts_the_assays_measuring_it():
    frames, _ = _export([_row("1", *CLEARANCE), _row("2", *CLEARANCE)])
    assert frames["get_endpoint_nodes"].iloc[0]["assays"] == 2


def test_a_column_the_assay_data_does_not_describe_gets_the_sentinel(caplog):
    """A --skip-mmpdb reuse can export columns this run knows nothing about."""
    data = _frame([_row("1", *CLEARANCE)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    properties = property_scaling.annotate_property_scale(
        pd.DataFrame({"name": ["something_else_entirely"]}), "name"
    )
    with caplog.at_level("WARNING"):
        frames = endpoints.attach({"get_property_nodes": properties}, build)
    assert frames["get_property_nodes"].iloc[0][endpoints.ENDPOINT_KEY] == \
        endpoints.UNKNOWN
    assert "not in this build's assay data" in caplog.text


def test_the_comparability_relationship_records_every_pair():
    frames, _ = _export([
        _row("1", *CLEARANCE, molregno=1), _row("2", *CLEARANCE, molregno=2),
    ])
    edges = frames["get_property_comparability_edges"]
    assert len(edges) == 1
    assert edges.iloc[0]["verdict"] == "no_overlap"


def test_attaching_nothing_leaves_the_export_alone(caplog):
    frames = {"get_property_nodes": pd.DataFrame({"name": ["x"]})}
    with caplog.at_level("WARNING"):
        out = endpoints.attach(frames, endpoints.BuildEndpoints(columns={}))
    assert set(out) == {"get_property_nodes"}
    assert endpoints.ENDPOINT_KEY not in out["get_property_nodes"].columns


# --------------------------------------------- the promise this must not break
def test_no_element_is_keyed_on_the_endpoint():
    """The central promise: the endpoint rides beside the per-assay key.

    If ``endpoint_key`` ever enters a merge key, two assays' statistics fold
    into one relationship and the per-assay calibration document provenance
    exists to preserve is gone -- silently, ``MERGE`` having nothing to object
    to.
    """
    assert endpoints.merge_keys_unchanged(mmpdb_utils.GRAPH_SPEC)
    for item in mmpdb_utils.ENDPOINT_SPEC:
        assert "merge_keys" not in item


def test_two_assays_on_one_endpoint_stay_two_columns_and_two_statistics():
    frames, build = _export([_row("1", *CLEARANCE), _row("2", *CLEARANCE)])
    assert len(build.columns) == 2
    # Two Property nodes per column, one per scale, and a statistics row each.
    assert len(frames["get_property_nodes"]) == 4
    assert len(frames["get_fragment_fragment_edges"]) == 2
    assert frames["get_fragment_fragment_edges"]["property_name"].nunique() == 2


# ------------------------------------------------------------------ the spec
def test_the_endpoint_elements_are_in_the_graph_spec():
    queries = {item["query"] for item in mmpdb_utils.GRAPH_SPEC}
    assert set(endpoints.ENDPOINT_FRAME_COLUMNS) <= queries


def test_the_empty_frames_carry_their_columns():
    """Written instead of skipped, so a stale CSV cannot stand for this run."""
    empty = endpoints.empty_endpoint_frames()
    assert set(empty) == set(endpoints.ENDPOINT_FRAME_COLUMNS)
    for name, frame in empty.items():
        assert frame.empty
        assert list(frame.columns) == list(endpoints.ENDPOINT_FRAME_COLUMNS[name])


# ---------------------------------------------------------------- the report
def test_the_report_states_a_build_with_nothing_to_pool():
    """An absent report cannot be told from a question never asked."""
    data = _frame([_row("1", *CLEARANCE), _row("2", "LogD7.4", None, None)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    payload = endpoints.report_payload(
        build, endpoints.comparability(data, build)
    )
    assert payload["endpoints_with_several_assays"] == {}
    assert payload["candidate_pairs"] == 0
    assert len(payload["columns"]) == 2
    assert "nothing here pools anything" in payload["note"]


def test_the_report_carries_every_verdict():
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("3", *CLEARANCE, molregno=99, value=1.0)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    payload = endpoints.report_payload(
        build, endpoints.comparability(data, build)
    )
    assert payload["candidate_pairs"] == 3
    assert payload["verdicts"]["measured"] == 1
    assert payload["verdicts"]["no_overlap"] == 2


def test_the_report_is_written_beside_the_others(tmp_path):
    data = _frame([_row("1", *CLEARANCE)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    settings = Settings(temp_dir=tmp_path)
    out = mmpdb_utils.write_endpoint_report(
        build, endpoints.comparability(data, build), settings
    )
    assert out.name == mmpdb_utils.ENDPOINT_FILENAME
    assert out.parent == tmp_path
    assert '"columns"' in out.read_text()


def test_a_stale_report_is_removed_rather_than_left_to_stand(tmp_path):
    settings = Settings(temp_dir=tmp_path)
    stale = tmp_path / mmpdb_utils.ENDPOINT_FILENAME
    stale.write_text('{"columns": {"from an earlier export": {}}}')
    assert mmpdb_utils.discard_endpoint_report(settings) == stale
    assert not stale.exists()
    assert mmpdb_utils.discard_endpoint_report(settings) is None


# --------------------------------------------------------- against a server
@pytest.fixture
def live_driver():
    from mmp_kg.utils import neo4j_loader

    settings = Settings()
    try:
        driver = neo4j_loader.connect(settings)
    except Exception as exc:  # noqa: BLE001 - any connectivity failure means skip
        message = f"No Neo4j available ({type(exc).__name__}: {exc})."
        if os.environ.get("MMPKG_REQUIRE_NEO4J"):
            pytest.fail(f"{message} MMPKG_REQUIRE_NEO4J is set, so this is a failure.")
        pytest.skip(f"{message} Set MMPKG_NEO4J_* to run it.")
    yield driver, settings
    driver.close()


def test_two_assays_reach_one_endpoint_without_merging(live_driver):
    """The load has to keep the columns apart and still join them.

    Two assays measuring human liver microsome clearance must stay two
    ``Property`` nodes with two statistics, and both must reach one
    ``Endpoint``. Merging them is the failure this whole design is shaped to
    avoid, and only a server can show that ``MERGE`` did not do it.
    """
    from mmp_kg.utils import neo4j_loader

    driver, settings = live_driver
    # Distinct compounds, so the pair is the case the real data mostly shows:
    # two assays measuring one endpoint with nothing in common to compare.
    frames, _ = _export([
        _row("1", *CLEARANCE, molregno=1), _row("2", *CLEARANCE, molregno=2),
    ])
    # Only the Property nodes and what this module attaches to them: the
    # measurements and statistics in the synthetic export have no compounds or
    # fragments to hang from, and the loader is right to refuse an edge whose
    # endpoints are not in the graph.
    spec = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] == "get_property_nodes"
    ) + mmpdb_utils.ENDPOINT_SPEC
    with driver.session(database=settings.neo4j_database) as session:
        session.run("MATCH (n:Endpoint) DETACH DELETE n")
        session.run("MATCH (n:Property) WHERE n.assay_id IN ['1', '2'] "
                    "DETACH DELETE n")
    neo4j_loader.load_frames(frames, settings, driver=driver, spec=spec)
    with driver.session(database=settings.neo4j_database) as session:
        joined = session.run(
            "MATCH (p:Property)-[:MEASURES]->(e:Endpoint) "
            "WHERE p.assay_id IN ['1', '2'] "
            "RETURN e.endpoint_key AS endpoint, count(DISTINCT p) AS properties, "
            "count(DISTINCT p.assay_id) AS assays"
        ).single()
        assert joined["assays"] == 2
        assert joined["properties"] == 4          # two columns, two scales
        compared = session.run(
            "MATCH (:Property)-[r:COMPARABLE_WITH]->(:Property) "
            "RETURN r.verdict AS verdict, r.n_shared AS n_shared"
        ).single()
        assert compared["verdict"] == "no_overlap"
        assert compared["n_shared"] == 0
        session.run("MATCH (n:Endpoint) DETACH DELETE n")
        session.run("MATCH (n:Property) WHERE n.assay_id IN ['1', '2'] "
                    "DETACH DELETE n")
