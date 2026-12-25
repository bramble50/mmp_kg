"""The mmpdb fragment/index pipeline and the graph export queries."""

from __future__ import annotations

import pandas as pd
import pytest

from mmp_kg.connectors import get_dbase
from mmp_kg.connectors.mmpdb_sql import MmpSqlDb
from mmp_kg.utils import mmpdb_utils


@pytest.fixture(scope="session")
def small_assay_data(sample_smiles) -> pd.DataFrame:
    """A tiny ChEMBL-shaped frame with two properties."""
    rows = []
    for i, (smiles, name) in enumerate(sample_smiles, start=1):
        for assay_id, prop, value in ((1, "logD", 2.0 + i * 0.3), (2, "SOL", 100.0 - i * 5)):
            rows.append({
                "molregno": name,
                "canonical_smiles": smiles,
                "standard_value": value,
                "standard_relation": "=",
                "standard_units": "none",
                "standard_type": prop,
                "assay_id": assay_id,
                "assay_organism": None,
                "assay_concat": f"{assay_id} {prop} none none",
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def built_mmpdb(tmp_path_factory, small_assay_data):
    """Build a real mmpdb database once for the module."""
    from mmp_kg.settings import Settings

    settings = Settings(temp_dir=tmp_path_factory.mktemp("mmpdb"), cpu_cores=1)
    fragdb = mmpdb_utils.run_smiles_fragment(small_assay_data, settings)
    assert fragdb.exists() and fragdb.suffix == ".fragdb"
    return mmpdb_utils.run_mmpdb_index(small_assay_data, settings, fragdb_file=fragdb)


def test_sanitise_property_name():
    assert mmpdb_utils.sanitise_property_name("4 PPB % Homo sapiens") == "4_PPB__Homo_sapiens"
    assert mmpdb_utils.sanitise_property_name(" logD  7.4 ") == "logD_7.4"


def test_properties_file_marks_missing_with_star(tmp_path, small_assay_data):
    from mmp_kg.settings import Settings

    settings = Settings(temp_dir=tmp_path)
    data = small_assay_data.copy()
    # Drop one measurement so the pivot has a hole.
    data = data.drop(data.index[0])
    path = mmpdb_utils.write_properties_file(data, settings)
    text = path.read_text()
    header = text.splitlines()[0].split("\t")
    assert header[0] == "ID"           # mmpdb requires id/ID/name/Name
    assert "\t" in text                 # tab-delimited, so spaces in names are safe
    assert "*" in text                  # missing values use mmpdb's sentinel


def test_smiles_file_is_deduplicated(tmp_path, small_assay_data, sample_smiles):
    from mmp_kg.settings import Settings

    settings = Settings(temp_dir=tmp_path)
    path = mmpdb_utils.write_smiles_file(small_assay_data, settings)
    lines = path.read_text().strip().splitlines()
    assert len(lines) == len(sample_smiles)   # two assays per compound, one row each


def test_mmpdb_templates_cover_the_graph():
    templates = MmpSqlDb.get_available_query_templates()
    for item in mmpdb_utils.NODE_EDGE_SPEC:
        assert item["query"] in templates


def test_environment_query_uses_pseudosmiles_not_fingerprint():
    """mmpdb 3.x removed environment_fingerprint.fingerprint."""
    from mmp_kg.connectors.mmpdb_sql import QUERIES

    joined = " ".join(QUERIES.values())
    assert "pseudosmiles" in joined
    assert ".fingerprint" not in joined


def test_export_produces_every_element(built_mmpdb):
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    assert set(frames) == {item["query"] for item in mmpdb_utils.NODE_EDGE_SPEC}
    assert not frames["get_compound_nodes"].empty
    assert not frames["get_fragment_nodes"].empty
    assert not frames["get_compound_compound_edges"].empty


def test_export_carries_no_mmpdb_row_ids(built_mmpdb):
    """mmpdb's integer keys are build-local and must not reach the graph."""
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    forbidden = {"compound_id", "fragment_id", "environment_id", "stat_id"}
    for name, frame in frames.items():
        if name == "get_dataset":
            continue
        assert not forbidden & set(frame.columns), f"{name} exports a build-local id"


def test_exported_columns_match_loader_expectations(built_mmpdb):
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    for item in mmpdb_utils.NODE_EDGE_SPEC:
        cols = set(frames[item["query"]].columns)
        if item["kind"] == "nodes":
            assert item["key"] in cols
        else:
            assert {"start_id", "end_id"} <= cols


def test_rule_statistics_are_present(built_mmpdb):
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    edges = frames["get_fragment_fragment_edges"]
    assert not edges.empty
    for column in ("avg", "median", "count", "property_name", "radius", "rule_key"):
        assert column in edges.columns
    # One property per assay per scale; ``base_property`` is the assay itself.
    assert set(edges["base_property"]) <= {"1_logD_none_none", "2_SOL_none_none"}
    assert set(edges["scale"]) == {"raw", "log", "z"}


def test_dataset_metadata(built_mmpdb):
    db = get_dbase("mmpdb", db_path=built_mmpdb)
    info = db.make_query("get_dataset")
    assert len(info) == 1
    assert info.iloc[0]["num_compounds"] > 0
