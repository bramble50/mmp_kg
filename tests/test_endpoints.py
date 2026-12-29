"""What each property column measures, and the evidence for pooling two of them.

The behaviour against a live Neo4j is at the end of this module; the rest
covers the derivation itself, and that the export carries it without changing
what anything is keyed on.
"""

from __future__ import annotations

import os
import pathlib

import pandas as pd
import pytest

from mmp_kg.settings import Settings
from mmp_kg.utils import censoring, endpoints, mmpdb_utils, property_scaling

CLEARANCE = ("CL", "mL.min-1.g-1", "Homo sapiens")
LOGD = ("LogD7.4", None, None)


def _row(assay_id, standard_type, units, organism, molregno=1, value=1.0,
         relation="=", target=None):
    concat = f"{assay_id} {standard_type} {units or 'none'} {organism or 'none'}"
    return {
        "assay_concat": concat,
        "assay_id": assay_id,
        "standard_type": standard_type,
        "standard_units": units,
        "assay_organism": organism,
        "target_chembl_id": target,
        "molregno": molregno,
        "standard_value": value,
        "standard_relation": relation,
    }


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _retained(data: pd.DataFrame, settings: Settings | None = None):
    """The measurements the build's own exact-value policy keeps.

    ``comparability`` is given these rather than the raw assay data, so the
    tests go through the same policy the build does instead of a second copy
    of it that can drift from it.
    """
    record = censoring.CensoredMeasurements.from_assay_data(
        data, settings or Settings()
    )
    return record.exact


def _compared(data: pd.DataFrame, build, settings: Settings | None = None):
    return endpoints.comparability(_retained(data, settings), build)


def _scaled_names(build, scales):
    """The ``Property`` node names an export of ``scales`` would write."""
    out = []
    for base in sorted(build.columns):
        out += [base if scale == "raw" else f"{base}__{scale}" for scale in scales]
    return out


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
    evidence = _compared(data, build)
    assert len(evidence) == 1
    assert evidence.iloc[0]["verdict"] == "no_overlap"
    assert evidence.iloc[0]["n_shared"] == 0


def test_two_assays_that_agree_are_measured_as_agreeing():
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    row = _compared(data, build).iloc[0]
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
    row = _compared(data, build).iloc[0]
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
    row = _compared(data, build).iloc[0]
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
    row = _compared(data, build).iloc[0]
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
    row = _compared(data, build).iloc[0]
    assert row["n_shared"] == 8
    assert row["median_abs_difference"] == pytest.approx(0.0)


def test_nothing_to_pool_produces_no_rows_rather_than_a_guess():
    data = _frame([_row("1", *CLEARANCE), _row("2", "LogD7.4", None, None)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    evidence = _compared(data, build)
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
    evidence = _compared(data, build)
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
    row = _compared(data, build).iloc[0]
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
    evidence = _compared(data, build)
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


def test_the_endpoint_node_stores_no_count_of_its_assays():
    """A count of this build's assays would be wrong in an accumulating graph.

    An ``Endpoint`` is shared by key across every build, and ``node_query``
    assigns each incoming node property unconditionally, so a stored count
    would be overwritten by whichever document was loaded last -- two assays
    then one document holding one would leave ``assays = 1`` with three
    reaching the endpoint. The ``MEASURES`` relationships are the record, and
    ``count(DISTINCT p.assay_id)`` over them is right whatever the load order.
    """
    frames, _ = _export([_row("1", *CLEARANCE), _row("2", *CLEARANCE)])
    nodes = frames["get_endpoint_nodes"]
    assert len(nodes) == 1
    assert "assays" not in nodes.columns
    # The per-build figure is still answered, in the report, which describes
    # one build and is not overwritten by the next.
    report = endpoints.report_payload(
        endpoints.BuildEndpoints.from_assay_data(
            _frame([_row("1", *CLEARANCE), _row("2", *CLEARANCE)])
        ),
        None,
    )
    assert report["endpoints_with_several_assays"]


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
        build, _compared(data, build)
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
        build, _compared(data, build)
    )
    assert payload["candidate_pairs"] == 3
    assert payload["verdicts"]["measured"] == 1
    assert payload["verdicts"]["no_overlap"] == 2


def test_the_report_is_written_beside_the_others(tmp_path):
    data = _frame([_row("1", *CLEARANCE)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    settings = Settings(temp_dir=tmp_path)
    out = mmpdb_utils.write_endpoint_report(
        build, _compared(data, build), settings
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


# ------------------------------------- resolving against exported nodes
def test_a_comparison_points_at_a_node_this_export_wrote():
    """The evidence names base columns; the graph holds a node per scale."""
    frames, _ = _export([_row("1", *CLEARANCE, molregno=1),
                         _row("2", *CLEARANCE, molregno=2)])
    edges = frames["get_property_comparability_edges"]
    exported = set(frames["get_property_nodes"]["name"])
    assert len(edges) == 1
    assert set(edges["start_id"]) <= exported
    assert set(edges["end_id"]) <= exported


def test_a_z_only_export_does_not_name_the_unsuffixed_column():
    """``property_scales=('z',)`` writes no unsuffixed node.

    The evidence is keyed on the base column either way, so attaching it
    unchanged would point both ends of every ``COMPARABLE_WITH`` at a node that
    does not exist -- and the loader raises ``RowsNotWritten`` only after
    earlier elements have been committed.
    """
    data = _frame([_row("1", *CLEARANCE, molregno=1),
                   _row("2", *CLEARANCE, molregno=2)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    names = sorted(build.columns)
    properties = property_scaling.annotate_property_scale(
        pd.DataFrame({"name": [f"{n}__z" for n in names]}), "name"
    )
    frames = endpoints.attach(
        {"get_property_nodes": properties}, build, _compared(data, build)
    )
    edges = frames["get_property_comparability_edges"]
    assert len(edges) == 1
    assert set(edges["start_id"]) | set(edges["end_id"]) == {
        f"{n}__z" for n in names
    }


def test_a_column_with_no_exported_node_stays_in_the_report_only(caplog):
    """A column whose every measurement was censored never becomes a property.

    ``write_properties_file`` drops it before the pivot, so there is no node to
    attach to. Keeping the comparison in the report is right -- it is a true
    statement about the build -- but putting it in the graph would either fail
    the load or, worse, attach it to a stale node of the same name left by an
    earlier build and state a comparison this build did not make.
    """
    data = _frame([_row("1", *CLEARANCE, molregno=1),
                   _row("2", *CLEARANCE, molregno=2)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    kept = min(build.columns)
    properties = property_scaling.annotate_property_scale(
        pd.DataFrame({"name": [kept]}), "name"
    )
    evidence = _compared(data, build)
    with caplog.at_level("WARNING"):
        frames = endpoints.attach(
            {"get_property_nodes": properties}, build, evidence
        )
    assert frames["get_property_comparability_edges"].empty
    assert "not in the graph" in caplog.text
    # Still in the evidence the report is written from.
    assert len(evidence) == 1


# ------------------------------------------ the build's own exact policy
@pytest.mark.parametrize("relation", ["~", "!=", " < ", "<=", ">>"])
def test_a_relation_the_build_excludes_is_not_compared(relation):
    """Whatever the build leaves out of the properties file is not evidence.

    ``~`` and ``!=`` are not bounds but they are not exact either, and
    ``write_properties_file`` excludes them; a padded ``" < "`` is a bound that
    a comparison on the unstripped string would keep. Either way the number
    never reaches the graph, so a correlation drawn through it describes
    measurements the graph does not hold.
    """
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m), relation=relation)
           for m in range(1, 9)]
    )
    row = _compared(data, endpoints.BuildEndpoints.from_assay_data(data)).iloc[0]
    assert row["n_shared"] == 0
    assert row["verdict"] == "no_overlap"


def test_an_inexact_fifth_compound_does_not_make_a_pair_comparable():
    """Four shared compounds is too few, and an excluded fifth is not a fifth.

    The off-by-one that matters: counting an excluded measurement would carry
    the pair over ``MIN_SHARED_FOR_STATISTICS`` and publish a correlation over
    four points as though it were five.
    """
    exact = [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 6)]
    partner = [_row("2", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 5)]
    partner.append(_row("2", *CLEARANCE, molregno=5, value=5.0, relation="~"))
    row = _compared(
        _frame(exact + partner),
        endpoints.BuildEndpoints.from_assay_data(_frame(exact + partner)),
    ).iloc[0]
    assert row["n_shared"] == 4
    assert row["verdict"] == "too_few_shared"
    assert row["pearson_r"] == endpoints.UNKNOWN


def test_raw_assay_data_is_refused_rather_than_filtered_again():
    """The wiring fault that produced the wrong evidence, made loud.

    Passing the raw frame is the mistake: a second copy of the exact-value
    policy here is what kept ``~``, ``!=`` and a padded ``" < "`` as exact
    values. Returning empty evidence would hide it; raising names it.
    """
    data = _frame([_row("1", *CLEARANCE, molregno=1),
                   _row("2", *CLEARANCE, molregno=2)])
    build = endpoints.BuildEndpoints.from_assay_data(data)
    with pytest.raises(ValueError, match="raw assay data"):
        endpoints.comparability(data, build)


def test_the_evidence_a_build_produces_comes_from_its_retained_rows():
    """The wiring, tested where the decision is made.

    ``evidence_for`` is what the build calls, and it has to reach for the
    censoring record's retained measurements rather than the assay data the
    record was derived from.
    """
    data = _frame(
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m), relation="~")
           for m in range(1, 9)]
    )
    build = endpoints.BuildEndpoints.from_assay_data(data)
    record = censoring.CensoredMeasurements.from_assay_data(data, Settings())
    row = endpoints.evidence_for(record, build).iloc[0]
    assert row["n_shared"] == 0
    assert row["verdict"] == "no_overlap"


def test_require_exact_relation_narrows_the_comparison_too():
    """The setting governs the properties file, so it governs the evidence."""
    rows = (
        [_row("1", *CLEARANCE, molregno=m, value=float(m)) for m in range(1, 9)]
        + [_row("2", *CLEARANCE, molregno=m, value=float(m), relation=None)
           for m in range(1, 9)]
    )
    data = _frame(rows)
    build = endpoints.BuildEndpoints.from_assay_data(data)
    # A null relation normally means an exact value, so it is kept by default.
    assert _compared(data, build).iloc[0]["verdict"] == "measured"
    strict = Settings(require_exact_relation=True)
    assert _compared(data, build, strict).iloc[0]["verdict"] == "no_overlap"


# ------------------------------------- the write and the fold as one unit
class _FakeResult:
    def __init__(self, record):
        self._record = record

    def single(self):
        return self._record

    def consume(self):
        return None


class _FakeTransaction:
    """Records which statements were issued, and on what."""

    def __init__(self, written):
        self.written = written
        self.queries = []

    def run(self, query, **parameters):
        self.queries.append((query, parameters))
        if "DELETE r" in query:
            return _FakeResult({"folded": 0})
        return _FakeResult({"written": self.written})


def test_the_fold_is_issued_on_the_transaction_that_wrote_the_rows():
    """What makes the two roll back together is sharing one transaction."""
    from mmp_kg.utils import neo4j_loader

    tx = _FakeTransaction(written=2)
    batch = [
        {"start_id": "a__z", "end_id": "b__z", "base_start": "a", "base_end": "b"},
        {"start_id": "a__z", "end_id": "c__z", "base_start": "a", "base_end": "c"},
    ]
    assert neo4j_loader._write_then_fold(tx, "WRITE", batch, "COMPARABLE_WITH",
                                         "get_property_comparability_edges") == 2
    issued = [query for query, _ in tx.queries]
    assert issued[0] == "WRITE"
    assert "DELETE r" in issued[1]
    assert len(issued) == 2
    # Both on this one transaction, and the fold scoped to this batch's pairs.
    assert tx.queries[1][1]["pairs"] == [
        {"start_id": "a__z", "end_id": "b__z", "base_start": "a", "base_end": "b"},
        {"start_id": "a__z", "end_id": "c__z", "base_start": "a", "base_end": "c"},
    ]


def test_the_pooling_report_is_in_the_preflight_with_the_other_reports():
    """A path collision has to be refused before the expensive build.

    ``--mmpdb-file <temp_dir>/endpoint_pooling.json`` was accepted by
    ``validate_paths`` and only refused later, by the report's own guard --
    after fragmenting and indexing. The scaling and censoring reports were
    already in the planned outputs; this one was not.
    """
    settings = Settings(temp_dir=pathlib.Path("/nonexistent-for-this-test"))
    planned = mmpdb_utils.planned_output_paths(settings)
    assert planned["the endpoint pooling report"].name == \
        mmpdb_utils.ENDPOINT_FILENAME
    for name in (mmpdb_utils.ENDPOINT_FILENAME, mmpdb_utils.CENSORING_FILENAME,
                 mmpdb_utils.SCALING_FILENAME):
        with pytest.raises(ValueError, match="overwrite each other"):
            mmpdb_utils.validate_paths(
                settings, mmpdb_file=settings.temp_dir / name
            )


def test_a_rolled_back_batch_says_so_rather_than_the_opposite():
    """What an operator retries differs between the two write paths."""
    from mmp_kg.utils import neo4j_loader

    batch = [{"start_id": "a", "end_id": "b"}]
    ordinary = neo4j_loader.RowsNotWritten("X", "q", 1, 0, batch)
    assert "Nothing is rolled back" in str(ordinary)
    assert not ordinary.rolled_back

    folded = neo4j_loader.RowsNotWritten("X", "q", 1, 0, batch, rolled_back=True)
    assert "Nothing is rolled back" not in str(folded)
    assert "rolled back" in str(folded)
    assert "retry from this one" in str(folded)
    assert folded.rolled_back


def test_a_short_write_raises_before_anything_is_removed():
    """The shortfall is raised inside the transaction, before the fold runs."""
    from mmp_kg.utils import neo4j_loader

    tx = _FakeTransaction(written=1)
    batch = [
        {"start_id": "a__z", "end_id": "b__z", "base_start": "a", "base_end": "b"},
        {"start_id": "a__z", "end_id": "c__z", "base_start": "a", "base_end": "c"},
    ]
    with pytest.raises(neo4j_loader.RowsNotWritten) as raised:
        neo4j_loader._write_then_fold(tx, "WRITE", batch, "COMPARABLE_WITH",
                                      "get_property_comparability_edges")
    assert [query for query, _ in tx.queries] == ["WRITE"]
    # And it says so, because this batch really is rolled back: the message an
    # operator reads decides what they retry.
    assert raised.value.rolled_back
    assert "retry from this one" in str(raised.value)


# --------------------------------------------------------- against a server
# Every value here is prefixed so that nothing this module writes, reads or
# deletes can match a real build's data. The configured database is whatever
# MMPKG_NEO4J_* points at, which may be a populated graph: an unscoped
# ``MATCH (n:Endpoint) DETACH DELETE n`` would take every endpoint in it, and
# the MEASURES relationships of every property reaching them, with it.
LIVE_PREFIX = "mmpkg-test-endpoint-"
LIVE_ASSAYS = (f"{LIVE_PREFIX}1", f"{LIVE_PREFIX}2")
LIVE_CLEARANCE = (f"{LIVE_PREFIX}CL", f"{LIVE_PREFIX}mL.min-1.g-1",
                  f"{LIVE_PREFIX}organism")
LIVE_KEY = endpoints.endpoint_key(*LIVE_CLEARANCE)
SENTINEL_ENDPOINT = f"{LIVE_PREFIX}sentinel-endpoint"
SENTINEL_PROPERTY = f"{LIVE_PREFIX}sentinel-property"


def _delete_test_records(session, names) -> None:
    """Remove only what this module wrote.

    Scoped to the exact property names of the export under test and the one
    endpoint key built from the prefixed fields, so an endpoint belonging to
    any other build -- or to the developer's own graph -- is not matched.
    """
    session.run("MATCH (p:Property) WHERE p.name IN $names DETACH DELETE p",
                names=list(names))
    session.run("MATCH (e:Endpoint {endpoint_key: $key}) DETACH DELETE e",
                key=LIVE_KEY)


@pytest.fixture
def live_graph():
    """A live driver, a seeded unrelated endpoint, and a scoped teardown.

    The sentinel endpoint and its ``MEASURES`` relationship stand in for a
    populated graph. The teardown runs whether the test passed or failed, which
    is the point: a cleanup written at the end of a test body is skipped by the
    assertion that fails, leaving its nodes behind for the next run to find.
    """
    from mmp_kg.utils import neo4j_loader

    settings = Settings()
    try:
        driver = neo4j_loader.connect(settings)
    except Exception as exc:  # noqa: BLE001 - any connectivity failure means skip
        message = f"No Neo4j available ({type(exc).__name__}: {exc})."
        if os.environ.get("MMPKG_REQUIRE_NEO4J"):
            pytest.fail(f"{message} MMPKG_REQUIRE_NEO4J is set, so this is a failure.")
        pytest.skip(f"{message} Set MMPKG_NEO4J_* to run it.")

    written: list[str] = []
    with driver.session(database=settings.neo4j_database) as session:
        _delete_test_records(session, [SENTINEL_PROPERTY])
        session.run(
            "MERGE (e:Endpoint {endpoint_key: $endpoint}) "
            "MERGE (p:Property {name: $property}) "
            "MERGE (p)-[:MEASURES]->(e)",
            endpoint=SENTINEL_ENDPOINT, property=SENTINEL_PROPERTY,
        )
    try:
        yield driver, settings, written
    finally:
        with driver.session(database=settings.neo4j_database) as session:
            _delete_test_records(session, written)
            surviving = session.run(
                "MATCH (p:Property {name: $property})-[r:MEASURES]->"
                "(e:Endpoint {endpoint_key: $endpoint}) RETURN count(r) AS n",
                endpoint=SENTINEL_ENDPOINT, property=SENTINEL_PROPERTY,
            ).single()["n"]
            session.run("MATCH (e:Endpoint {endpoint_key: $endpoint}) "
                        "DETACH DELETE e", endpoint=SENTINEL_ENDPOINT)
            session.run("MATCH (p:Property {name: $property}) DETACH DELETE p",
                        property=SENTINEL_PROPERTY)
        driver.close()
        assert surviving == 1, (
            "the cleanup removed an endpoint this module did not write, or its "
            "MEASURES relationship"
        )


def test_the_cleanup_leaves_an_unrelated_endpoint_alone(live_graph):
    """The safety property on its own, so a failure names the cause.

    The fixture's teardown asserts the same thing after every live test,
    including one that failed part-way; this one shows it directly.
    """
    driver, settings, written = live_graph
    frames, _ = _export([
        _row(LIVE_ASSAYS[0], *LIVE_CLEARANCE, molregno=1),
        _row(LIVE_ASSAYS[1], *LIVE_CLEARANCE, molregno=2),
    ])
    names = sorted(frames["get_property_nodes"]["name"])
    written.extend(names)
    with driver.session(database=settings.neo4j_database) as session:
        session.run(
            "UNWIND $names AS name MERGE (p:Property {name: name}) "
            "MERGE (e:Endpoint {endpoint_key: $key}) MERGE (p)-[:MEASURES]->(e)",
            names=names, key=LIVE_KEY,
        )
        _delete_test_records(session, names)
        assert session.run(
            "MATCH (p:Property) WHERE p.name IN $names RETURN count(p) AS n",
            names=names,
        ).single()["n"] == 0
        assert session.run(
            "MATCH (:Property {name: $property})-[r:MEASURES]->"
            "(:Endpoint {endpoint_key: $endpoint}) RETURN count(r) AS n",
            endpoint=SENTINEL_ENDPOINT, property=SENTINEL_PROPERTY,
        ).single()["n"] == 1


def test_two_assays_reach_one_endpoint_without_merging(live_graph):
    """The load has to keep the columns apart and still join them.

    Two assays measuring one endpoint must stay two ``Property`` nodes with
    two statistics, and both must reach one ``Endpoint``. Merging them is the
    failure this whole design is shaped to avoid, and only a server can show
    that ``MERGE`` did not do it.
    """
    from mmp_kg.utils import neo4j_loader

    driver, settings, written = live_graph
    # Distinct compounds, so the pair is the case the real data mostly shows:
    # two assays measuring one endpoint with nothing in common to compare.
    frames, _ = _export([
        _row(LIVE_ASSAYS[0], *LIVE_CLEARANCE, molregno=1),
        _row(LIVE_ASSAYS[1], *LIVE_CLEARANCE, molregno=2),
    ])
    written.extend(sorted(frames["get_property_nodes"]["name"]))
    # Only the Property nodes and what this module attaches to them: the
    # measurements and statistics in the synthetic export have no compounds or
    # fragments to hang from, and the loader is right to refuse an edge whose
    # endpoints are not in the graph.
    spec = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] == "get_property_nodes"
    ) + mmpdb_utils.ENDPOINT_SPEC
    neo4j_loader.load_frames(frames, settings, driver=driver, spec=spec)
    with driver.session(database=settings.neo4j_database) as session:
        joined = session.run(
            "MATCH (p:Property)-[:MEASURES]->(e:Endpoint {endpoint_key: $key}) "
            "RETURN e.endpoint_key AS endpoint, count(DISTINCT p) AS properties, "
            "count(DISTINCT p.assay_id) AS assays",
            key=LIVE_KEY,
        ).single()
        assert joined["assays"] == 2
        assert joined["properties"] == 4          # two columns, two scales
        compared = session.run(
            "MATCH (a:Property)-[r:COMPARABLE_WITH]->(b:Property) "
            "WHERE r.endpoint_key = $key "
            "RETURN count(r) AS pairs, collect(DISTINCT r.verdict) AS verdicts, "
            "collect(DISTINCT r.n_shared) AS shared",
            key=LIVE_KEY,
        ).single()
        assert compared["pairs"] == 1
        assert compared["verdicts"] == ["no_overlap"]
        assert compared["shared"] == [0]


def test_one_comparison_survives_a_build_that_wrote_other_scales(live_graph):
    """Two builds, two sets of scales, one comparison of one pair of columns.

    A default build resolves the comparison onto the unsuffixed ``Property``
    nodes; a ``--property-scale z`` build of the same columns resolves it onto
    the ``__z`` nodes. ``MERGE`` matches between *named* nodes, so without the
    fold the second load writes a second relationship and a query counting
    comparisons double-counts the pair -- with two verdicts that can disagree
    once the data or the exact-value policy has moved on.
    """
    from mmp_kg.utils import neo4j_loader

    driver, settings, written = live_graph
    rows = [_row(LIVE_ASSAYS[0], *LIVE_CLEARANCE, molregno=1),
            _row(LIVE_ASSAYS[1], *LIVE_CLEARANCE, molregno=2)]
    data = _frame(rows)
    build = endpoints.BuildEndpoints.from_assay_data(data)
    evidence = _compared(data, build)
    spec = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] == "get_property_nodes"
    ) + mmpdb_utils.ENDPOINT_SPEC

    def load(scales, verdict):
        names = _scaled_names(build, scales)
        written.extend(names)
        properties = property_scaling.annotate_property_scale(
            pd.DataFrame({"name": names}), "name"
        )
        marked = evidence.copy()
        marked["verdict"] = verdict
        frames = endpoints.attach(
            {"get_property_nodes": properties}, build, marked
        )
        neo4j_loader.load_frames(frames, settings, driver=driver, spec=spec)

    load(("raw", "log", "z"), "no_overlap")
    load(("z",), "too_few_shared")

    with driver.session(database=settings.neo4j_database) as session:
        found = session.run(
            "MATCH (a:Property)-[r:COMPARABLE_WITH]->(b:Property) "
            "WHERE r.endpoint_key = $key "
            "RETURN count(r) AS comparisons, "
            "collect(DISTINCT r.verdict) AS verdicts, "
            "collect(DISTINCT [a.name, b.name]) AS between",
            key=LIVE_KEY,
        ).single()
        assert found["comparisons"] == 1
        # The latest evidence, not the first load's.
        assert found["verdicts"] == ["too_few_shared"]
        # And it is the one the second load attached, between the __z nodes.
        assert found["between"] == [sorted(_scaled_names(build, ("z",)))]
        # Every scale's node is still there; only a relationship was removed.
        surviving = session.run(
            "MATCH (p:Property)-[:MEASURES]->(:Endpoint {endpoint_key: $key}) "
            "RETURN count(p) AS properties", key=LIVE_KEY,
        ).single()["properties"]
        assert surviving == 6          # two columns, three scales


def test_folding_a_comparison_leaves_another_pair_alone(live_graph):
    """Scoped to the base pairs in the rows, like the pair-direction fix."""
    from mmp_kg.utils import neo4j_loader

    driver, settings, written = live_graph
    other = f"{LIVE_PREFIX}other"
    with driver.session(database=settings.neo4j_database) as session:
        session.run(
            "MERGE (a:Property {name: $a}) MERGE (b:Property {name: $b}) "
            "MERGE (a)-[r:COMPARABLE_WITH]->(b) "
            "SET r.base_start = $a, r.base_end = $b, r.endpoint_key = $key",
            a=f"{other}-1", b=f"{other}-2", key=LIVE_KEY,
        )
    written.extend([f"{other}-1", f"{other}-2"])
    frames, _ = _export([
        _row(LIVE_ASSAYS[0], *LIVE_CLEARANCE, molregno=1),
        _row(LIVE_ASSAYS[1], *LIVE_CLEARANCE, molregno=2),
    ])
    written.extend(sorted(frames["get_property_nodes"]["name"]))
    rows = frames["get_property_comparability_edges"].to_dict("records")
    with driver.session(database=settings.neo4j_database) as session:
        folded = session.execute_write(
            lambda tx: neo4j_loader.fold_comparison_scales(tx, rows)
        )
        assert folded == 0
        assert session.run(
            "MATCH (:Property {name: $a})-[r:COMPARABLE_WITH]->(:Property) "
            "RETURN count(r) AS n", a=f"{other}-1",
        ).single()["n"] == 1


def test_a_failed_replacement_leaves_the_previous_comparisons_standing(live_graph):
    """Nothing is removed until what replaces it has landed.

    The fold used to consume its deletes up front, in their own auto-commit
    transactions, before the first replacement batch ran: a write that failed
    -- a missing endpoint, a server error, a batch never reached -- then left
    the graph with neither the old comparisons nor the new ones. The write and
    the fold now share one transaction per batch, and the shortfall is raised
    inside it.
    """
    from mmp_kg.utils import neo4j_loader

    driver, settings, written = live_graph
    three = (LIVE_ASSAYS[0], LIVE_ASSAYS[1], f"{LIVE_PREFIX}3")
    rows = [_row(assay, *LIVE_CLEARANCE, molregno=i + 1)
            for i, assay in enumerate(three)]
    data = _frame(rows)
    build = endpoints.BuildEndpoints.from_assay_data(data)
    evidence = _compared(data, build)
    assert len(evidence) == 3          # three columns, three unordered pairs

    def frames_for(scales):
        names = _scaled_names(build, scales)
        written.extend(names)
        return endpoints.attach(
            {"get_property_nodes": property_scaling.annotate_property_scale(
                pd.DataFrame({"name": names}), "name")},
            build, evidence.copy(),
        )

    node_spec = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] == "get_property_nodes"
    )
    neo4j_loader.load_frames(
        frames_for(("raw",)), settings, driver=driver,
        spec=node_spec + mmpdb_utils.ENDPOINT_SPEC,
    )
    with driver.session(database=settings.neo4j_database) as session:
        assert session.run(
            "MATCH ()-[r:COMPARABLE_WITH]->() WHERE r.endpoint_key = $key "
            "RETURN count(r) AS n", key=LIVE_KEY,
        ).single()["n"] == 3

    # The z-only comparisons, loaded without their Property nodes, so every
    # batch's MERGE finds no endpoints and lands nothing. One row per batch, so
    # the first batch fails with two never attempted.
    comparisons_only = tuple(
        item for item in mmpdb_utils.ENDPOINT_SPEC
        if item["query"] == "get_property_comparability_edges"
    )
    with pytest.raises(neo4j_loader.RowsNotWritten):
        neo4j_loader.load_frames(
            frames_for(("z",)),
            Settings(batch_size=1), driver=driver, spec=comparisons_only,
        )

    with driver.session(database=settings.neo4j_database) as session:
        survived = session.run(
            "MATCH (a:Property)-[r:COMPARABLE_WITH]->(b:Property) "
            "WHERE r.endpoint_key = $key "
            "RETURN count(r) AS n, collect(DISTINCT a.name) AS starts",
            key=LIVE_KEY,
        ).single()
        assert survived["n"] == 3
        assert all(not name.endswith("__z") for name in survived["starts"])


def test_the_assay_count_is_read_from_the_relationships_not_the_node(live_graph):
    """An incremental load must not reduce an endpoint's apparent assays.

    Loading two assays and then a build holding one of them would overwrite a
    stored count with the smaller figure. Nothing is stored, so the figure
    comes from the ``MEASURES`` relationships and is right either way.
    """
    from mmp_kg.utils import neo4j_loader

    driver, settings, written = live_graph
    both, _ = _export([
        _row(LIVE_ASSAYS[0], *LIVE_CLEARANCE, molregno=1),
        _row(LIVE_ASSAYS[1], *LIVE_CLEARANCE, molregno=2),
    ])
    one, _ = _export([_row(LIVE_ASSAYS[0], *LIVE_CLEARANCE, molregno=1)])
    written.extend(sorted(set(both["get_property_nodes"]["name"])
                          | set(one["get_property_nodes"]["name"])))
    spec = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] == "get_property_nodes"
    ) + mmpdb_utils.ENDPOINT_SPEC
    neo4j_loader.load_frames(both, settings, driver=driver, spec=spec)
    neo4j_loader.load_frames(one, settings, driver=driver, spec=spec)
    with driver.session(database=settings.neo4j_database) as session:
        record = session.run(
            "MATCH (e:Endpoint {endpoint_key: $key}) "
            "RETURN count { (e)<-[:MEASURES]-(:Property) } AS edges, "
            "keys(e) AS stored",
            key=LIVE_KEY,
        ).single()
        assert "assays" not in record["stored"]
        assert session.run(
            "MATCH (p:Property)-[:MEASURES]->(:Endpoint {endpoint_key: $key}) "
            "RETURN count(DISTINCT p.assay_id) AS assays", key=LIVE_KEY,
        ).single()["assays"] == 2


# --- The target an endpoint's assays were measured against -----------------
#
# The three fields of an endpoint key can be read off any one of its columns,
# because every column under the key agrees on them by construction. The target
# cannot: an endpoint is a pool of assays and they need not have been measured
# against the same thing. Measured on the 23 candidate documents of ChEMBL 37,
# 24 of 193 endpoints pool assays naming more than one target, and
# ``ic50|nm|homo sapiens`` alone spans 44 of them.


def _endpoint_row(frames, key):
    """The one ``Endpoint`` row for ``key``."""
    frame = frames["get_endpoint_nodes"]
    match = frame[frame[endpoints.ENDPOINT_KEY] == key]
    assert len(match) == 1, f"{key} is in the frame {len(match)} times"
    return match.iloc[0]


def _two_assay_endpoint(first_target, second_target):
    """One endpoint measured by two assays, each naming its own target."""
    build = endpoints.BuildEndpoints.from_assay_data(_frame([
        _row("1", *CLEARANCE, molregno=1, target=first_target),
        _row("2", *CLEARANCE, molregno=2, target=second_target),
    ]))
    frames = endpoints.attach({"get_property_nodes": pd.DataFrame()}, build)
    return build, frames


def test_an_endpoint_whose_assays_agree_carries_that_target():
    build, frames = _two_assay_endpoint("CHEMBL203", "CHEMBL203")
    assert len(build.shared_endpoints()) == 1
    row = _endpoint_row(frames, endpoints.endpoint_key(*CLEARANCE))
    assert row[endpoints.TARGET_CHEMBL_IDS] == ["CHEMBL203"]


def test_an_endpoint_whose_assays_disagree_carries_both_not_one_of_them():
    """The regression this field exists for.

    Taking the first column's target would put ``CHEMBL203`` on an endpoint
    half of whose measurements were made against something else, and the graph
    could not tell that from an endpoint whose assays agree.
    """
    _, frames = _two_assay_endpoint("CHEMBL203", "CHEMBL204")
    row = _endpoint_row(frames, endpoints.endpoint_key(*CLEARANCE))
    assert row[endpoints.TARGET_CHEMBL_IDS] == ["CHEMBL203", "CHEMBL204"]


def test_naming_no_target_gives_an_empty_list_not_a_sentinel():
    """Empty says "no assay named one"; a null would delete what is stored.

    Most ADME and physicochemical endpoints are this case.
    """
    _, frames = _two_assay_endpoint(None, None)
    row = _endpoint_row(frames, endpoints.endpoint_key(*CLEARANCE))
    assert row[endpoints.TARGET_CHEMBL_IDS] == []


def test_one_assay_naming_a_target_beside_one_naming_none_names_one():
    """A silent assay is not a second target."""
    _, frames = _two_assay_endpoint("CHEMBL203", None)
    row = _endpoint_row(frames, endpoints.endpoint_key(*CLEARANCE))
    assert row[endpoints.TARGET_CHEMBL_IDS] == ["CHEMBL203"]


def test_the_endpoint_frame_never_carries_a_null_target():
    """A null cell would delete the stored property, not leave it alone.

    See :data:`mmp_kg.utils.endpoints.UNKNOWN`, and the note in
    ``neo4j_loader`` on what ``SET n.p = row.p`` does with a null.
    """
    for first, second in (("CHEMBL203", "CHEMBL204"), (None, None),
                          ("CHEMBL203", None)):
        _, frames = _two_assay_endpoint(first, second)
        column = frames["get_endpoint_nodes"][endpoints.TARGET_CHEMBL_IDS]
        assert not column.isna().any()
        assert all(isinstance(v, list) for v in column)


def test_each_property_node_carries_its_own_assays_target():
    """The per-assay field stays per-assay.

    An assay names at most one target, so this is where the target is never
    ambiguous -- the endpoint's own list is the derived one.
    """
    build = endpoints.BuildEndpoints.from_assay_data(_frame([
        _row("1", *CLEARANCE, target="CHEMBL203"),
        _row("2", *CLEARANCE, target="CHEMBL204"),
    ]))
    properties = pd.DataFrame({
        "name": ["1_cl", "2_cl"], "base_property": sorted(build.columns),
    })
    endpoints.attach({"get_property_nodes": properties}, build)
    targets = dict(zip(properties["base_property"],
                       properties[endpoints.TARGET_CHEMBL_ID]))
    assert set(targets.values()) == {"CHEMBL203", "CHEMBL204"}


def test_a_target_identifier_keeps_the_case_chembl_gives_it():
    """Unlike the key's fields, which are folded. See ``TARGET_CHEMBL_ID``."""
    build = endpoints.BuildEndpoints.from_assay_data(_frame([
        _row("1", *CLEARANCE, target="CHEMBL203"),
    ]))
    assert build.columns[min(build.columns)].target == "CHEMBL203"


def test_the_target_is_resolved_over_every_column_not_just_the_first():
    """Order must not decide the answer."""
    build = endpoints.BuildEndpoints.from_assay_data(_frame([
        _row("1", *CLEARANCE, target="CHEMBL204"),
        _row("2", *CLEARANCE, target="CHEMBL203"),
    ]))
    columns = [build.columns[name] for name in sorted(build.columns)]
    assert endpoints.endpoint_targets(columns) == ["CHEMBL203", "CHEMBL204"]
    assert endpoints.endpoint_targets(columns[::-1]) == ["CHEMBL203", "CHEMBL204"]


def test_the_endpoints_targets_accumulate_rather_than_being_replaced():
    """The defect that made this a list.

    An ``Endpoint`` is keyed on its endpoint key alone, so every build
    measuring it writes the same node, and ``node_query`` assigns each incoming
    property unconditionally. Verified against a live server before the list
    existed -- an endpoint written with two targets and then with one read back
    as having one, so the graph claimed a single-target endpoint where three
    assays across two documents named two.
    """
    from mmp_kg.utils import neo4j_loader

    query = neo4j_loader.node_query(
        endpoints.ENDPOINT_LABEL, endpoints.ENDPOINT_KEY,
        [endpoints.ENDPOINT_KEY, endpoints.TARGET_CHEMBL_IDS],
    )
    assert f"SET n.{endpoints.TARGET_CHEMBL_IDS} = row." not in query
    assert "coalesce" in query
    assert endpoints.TARGET_CHEMBL_IDS in neo4j_loader.ACCUMULATING_NODE_PROPERTIES


def test_a_second_build_adds_to_an_endpoints_targets_rather_than_replacing(
    live_graph
):
    """The defect that made ``target_chembl_ids`` a list, against a server.

    Before this, an ``Endpoint`` written by a build whose assays named two
    targets and then by one naming a single target read back as having that one
    target: ``node_query`` assigns each incoming property unconditionally, and
    the node is keyed on the endpoint key alone, so every build measuring the
    endpoint writes the same node. The graph then claimed a single-target
    endpoint where three assays across two documents named two.

    The last two rows are the null and empty cases, which must leave the list
    alone rather than empty it -- see
    :func:`mmp_kg.utils.neo4j_loader._accumulate`.
    """
    from mmp_kg.utils import neo4j_loader

    driver, settings, _written = live_graph
    query = neo4j_loader.node_query(
        endpoints.ENDPOINT_LABEL, endpoints.ENDPOINT_KEY,
        [endpoints.ENDPOINT_KEY, endpoints.TARGET_CHEMBL_IDS],
    )
    key = LIVE_KEY

    def targets(session):
        return session.run(
            "MATCH (e:Endpoint {endpoint_key: $key}) "
            "RETURN e.target_chembl_ids AS t", key=key,
        ).single()["t"]

    with driver.session(database=settings.neo4j_database) as session:
        session.run(query, rows=[{endpoints.ENDPOINT_KEY: key,
                                  endpoints.TARGET_CHEMBL_IDS:
                                      ["CHEMBL203", "CHEMBL204"]}])
        assert targets(session) == ["CHEMBL203", "CHEMBL204"]

        # A build seeing one of them must not drop the other.
        session.run(query, rows=[{endpoints.ENDPOINT_KEY: key,
                                  endpoints.TARGET_CHEMBL_IDS: ["CHEMBL203"]}])
        assert targets(session) == ["CHEMBL203", "CHEMBL204"]

        # A build seeing a new one adds it, and adds it once.
        for _ in range(2):
            session.run(query, rows=[{endpoints.ENDPOINT_KEY: key,
                                      endpoints.TARGET_CHEMBL_IDS: ["CHEMBL999"]}])
        assert targets(session) == ["CHEMBL203", "CHEMBL204", "CHEMBL999"]

        # An ADME build, naming none, leaves them alone rather than emptying.
        session.run(query, rows=[{endpoints.ENDPOINT_KEY: key,
                                  endpoints.TARGET_CHEMBL_IDS: []}])
        assert targets(session) == ["CHEMBL203", "CHEMBL204", "CHEMBL999"]

        # And a null cell is an absence, not a deletion.
        session.run(query, rows=[{endpoints.ENDPOINT_KEY: key,
                                  endpoints.TARGET_CHEMBL_IDS: None}])
        assert targets(session) == ["CHEMBL203", "CHEMBL204", "CHEMBL999"]


def test_the_report_names_the_endpoints_whose_assays_differ_on_target():
    """The per-build statement the graph cannot make.

    The endpoint's own list accumulates across builds, so "these assays, in
    this build, were measured against different things" is only recordable in a
    report describing one build -- and it is what says whether a disagreement
    between two columns is about calibration at all.
    """
    build = endpoints.BuildEndpoints.from_assay_data(_frame([
        _row("1", *CLEARANCE, molregno=1, target="CHEMBL203"),
        _row("2", *CLEARANCE, molregno=2, target="CHEMBL204"),
        _row("3", *LOGD, molregno=3, target="CHEMBL203"),
    ]))
    payload = endpoints.report_payload(build, None)
    differing = payload["endpoints_with_several_targets"]
    assert differing == {
        endpoints.endpoint_key(*CLEARANCE): ["CHEMBL203", "CHEMBL204"]
    }
    # The endpoint whose single assay names one target is not in there.
    assert endpoints.endpoint_key(*LOGD) not in differing


def test_the_report_omits_the_section_when_every_endpoint_agrees():
    build = endpoints.BuildEndpoints.from_assay_data(_frame([
        _row("1", *CLEARANCE, molregno=1, target="CHEMBL203"),
        _row("2", *CLEARANCE, molregno=2, target="CHEMBL203"),
    ]))
    payload = endpoints.report_payload(build, None)
    assert payload["endpoints_with_several_targets"] == {}
