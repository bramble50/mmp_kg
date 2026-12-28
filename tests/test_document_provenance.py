"""Attributing graph elements to the ChEMBL document(s) they came from.

The behaviour against a live Neo4j is in ``test_neo4j_loader.py``; this module
covers the derivation itself, and that the export carries it.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mmp_kg.connectors import get_dbase
from mmp_kg.create_graph import build_graph, fetch_assay_data
from mmp_kg.settings import Settings, set_settings
from mmp_kg.utils import mmpdb_utils, provenance

DOC_A = "CHEMBL3301361"
DOC_B = "CHEMBL1156824"


def _assay_data(*pairs: tuple[str, str]) -> pd.DataFrame:
    """A minimal assay frame: (molregno, document_chembl_id) rows."""
    return pd.DataFrame(
        [{"molregno": m, "document_chembl_id": d} for m, d in pairs]
    )


# ------------------------------------------------------------ document key
def test_document_key_is_order_independent():
    assert provenance.document_key([DOC_B, DOC_A]) == provenance.document_key(
        [DOC_A, DOC_B]
    )


def test_document_key_of_one_document_is_that_document():
    assert provenance.document_key([DOC_A]) == DOC_A


def test_document_key_separates_the_ids():
    key = provenance.document_key([DOC_A, DOC_B])
    assert key == f"{DOC_B}+{DOC_A}"       # sorted, so B comes first
    assert key.split(provenance.KEY_SEPARATOR) == sorted([DOC_A, DOC_B])


def test_document_key_ignores_repeats():
    assert provenance.document_key([DOC_A, DOC_A]) == DOC_A


# -------------------------------------------------------- compound mapping
def test_a_compound_is_attributed_to_the_documents_it_was_measured_in():
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B],
        _assay_data(("1", DOC_A), ("2", DOC_B), ("3", DOC_A), ("3", DOC_B)),
    )
    assert documents.for_compound("1") == (DOC_A,)
    assert documents.for_compound("2") == (DOC_B,)
    assert documents.for_compound("3") == (DOC_B, DOC_A)   # sorted


def test_a_numeric_molregno_matches_the_string_public_id():
    """mmpdb stores public_id as text; the assay frame holds an integer."""
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A], pd.DataFrame([{"molregno": 42, "document_chembl_id": DOC_A}])
    )
    assert documents.for_compound("42") == (DOC_A,)


def test_an_unknown_compound_falls_back_to_the_build_set():
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A))
    )
    assert documents.for_compound("999") == (DOC_B, DOC_A)


def test_a_frame_without_the_column_attributes_everything_to_the_build():
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A], pd.DataFrame([{"molregno": "1"}])
    )
    assert documents.by_compound == {}
    assert documents.for_compound("1") == (DOC_A,)


# ------------------------------------------------- derived element mapping
def _export(compound_fragment, fragment_environment) -> dict[str, pd.DataFrame]:
    return {
        "get_compound_nodes": pd.DataFrame(
            {"public_id": sorted({c for c, _ in compound_fragment})}),
        "get_compound_fragment_edges": pd.DataFrame(
            [{"start_id": c, "end_id": f} for c, f in compound_fragment]),
        "get_fragment_environment_edges": pd.DataFrame(
            [{"start_id": f, "end_id": e} for f, e in fragment_environment]),
    }


def test_a_fragment_takes_the_documents_of_its_compounds():
    """Not the whole build's set: a fragment seen only in one document's
    compounds belongs to that document alone."""
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    frames = _export([("1", "F1"), ("2", "F2"), ("1", "F3"), ("2", "F3")], [])
    per_compound = provenance.compound_documents(frames, documents)
    per_fragment = provenance.fragment_documents(frames, per_compound)

    assert per_fragment["F1"] == (DOC_A,)
    assert per_fragment["F2"] == (DOC_B,)
    assert per_fragment["F3"] == (DOC_B, DOC_A)


def test_an_environment_takes_the_documents_of_its_fragments():
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    frames = _export(
        [("1", "F1"), ("2", "F2")], [("F1", "E1"), ("F2", "E2"), ("F1", "E3")]
    )
    per_compound = provenance.compound_documents(frames, documents)
    per_fragment = provenance.fragment_documents(frames, per_compound)
    per_environment = provenance.environment_documents(frames, per_fragment)

    assert per_environment["E1"] == (DOC_A,)
    assert per_environment["E2"] == (DOC_B,)
    assert per_environment["E3"] == (DOC_A,)


# --------------------------------------------------------------- attaching
def _full_export() -> dict[str, pd.DataFrame]:
    frames = _export([("1", "F1"), ("2", "F2")], [("F1", "E1"), ("F2", "E2")])
    frames["get_compound_compound_edges"] = pd.DataFrame(
        [{"start_id": "1", "end_id": "2"}])
    frames["get_fragment_fragment_edges"] = pd.DataFrame(
        [{"start_id": "F1", "end_id": "F2", "rule_key": "r1", "avg": 1.0}])
    return frames


def test_attach_adds_the_document_nodes_and_their_relationships():
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    frames = provenance.attach(_full_export(), documents)

    assert sorted(frames["get_document_nodes"]["chembl_id"]) == sorted([DOC_A, DOC_B])
    compound_edges = frames["get_compound_document_edges"]
    assert set(zip(compound_edges["start_id"], compound_edges["end_id"])) == {
        ("1", DOC_A), ("2", DOC_B)
    }
    assert not frames["get_fragment_document_edges"].empty
    assert not frames["get_environment_document_edges"].empty


def test_attach_gives_the_rule_statistics_the_builds_document_set():
    """A statistic is computed over every pair in the build, so it belongs to
    the document set as a whole, not to one of its documents."""
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    rules = provenance.attach(_full_export(), documents)["get_fragment_fragment_edges"]

    assert rules["document_key"].tolist() == [provenance.document_key([DOC_A, DOC_B])]
    assert rules["documents"].tolist() == [[DOC_B, DOC_A]]


def _shared_target_export() -> dict[str, pd.DataFrame]:
    """Compound 1 is in A only, compound 2 in B only, and they share fragment
    F; fragment G is B-only and shares environment E with F."""
    return {
        "get_compound_nodes": pd.DataFrame({"public_id": ["1", "2"]}),
        "get_compound_fragment_edges": pd.DataFrame([
            {"start_id": "1", "end_id": "F"},
            {"start_id": "2", "end_id": "F"},
            {"start_id": "2", "end_id": "G"},
        ]),
        "get_fragment_environment_edges": pd.DataFrame([
            {"start_id": "F", "end_id": "E"},
            {"start_id": "G", "end_id": "E"},
        ]),
        "get_compound_compound_edges": pd.DataFrame(
            [{"start_id": "1", "end_id": "2"}]),
    }


def test_a_shared_fragment_does_not_spread_documents_to_its_edges():
    """A derived element carries the documents of everything it came from, so
    unioning it into an edge would claim documents the compound at the other
    end was never measured in."""
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    frames = provenance.attach(_shared_target_export(), documents)

    edges = frames["get_compound_fragment_edges"]
    by_pair = {
        (row.start_id, row.end_id): row.documents
        for row in edges.itertuples(index=False)
    }
    # Fragment F is reached from both documents, but each edge came from one.
    assert by_pair[("1", "F")] == [DOC_A]
    assert by_pair[("2", "F")] == [DOC_B]
    assert by_pair[("2", "G")] == [DOC_B]
    # The fragment node itself is still attributed to both, correctly.
    frag_docs = frames["get_fragment_document_edges"]
    assert set(frag_docs[frag_docs["start_id"] == "F"]["end_id"]) == {DOC_A, DOC_B}


def test_a_shared_environment_does_not_spread_documents_to_its_edges():
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    frames = provenance.attach(_shared_target_export(), documents)

    edges = frames["get_fragment_environment_edges"]
    by_pair = {
        (row.start_id, row.end_id): row.documents
        for row in edges.itertuples(index=False)
    }
    # G is a B-only fragment; sharing environment E with F must not give it A.
    assert by_pair[("G", "E")] == [DOC_B]
    assert by_pair[("F", "E")] == [DOC_B, DOC_A]      # F genuinely is in both
    # The environment node is reached from both, correctly.
    env_docs = frames["get_environment_document_edges"]
    assert set(env_docs["end_id"]) == {DOC_A, DOC_B}


def test_a_compound_edge_never_claims_a_document_the_compound_lacks():
    """The invariant behind both tests above, stated directly: an edge may
    never name a document that its start compound's own MEASURED_IN does not."""
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    frames = provenance.attach(_shared_target_export(), documents)

    measured = {}
    for row in frames["get_compound_document_edges"].itertuples(index=False):
        measured.setdefault(row.start_id, set()).add(row.end_id)

    for row in frames["get_compound_fragment_edges"].itertuples(index=False):
        assert set(row.documents) <= measured[row.start_id], (
            f"{row.start_id} -> {row.end_id} claims {row.documents}, "
            f"but the compound is only in {sorted(measured[row.start_id])}"
        )


def test_attach_gives_a_cross_document_pair_both_documents():
    """An IS_MMP_OF edge between a compound from each document came from both."""
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    pairs = provenance.attach(_full_export(), documents)["get_compound_compound_edges"]
    assert pairs["documents"].tolist() == [sorted([DOC_A, DOC_B])]


def test_canonicalising_a_pair_keeps_its_documents():
    """Collapsing the two stored directions loses no provenance.

    ``IS_MMP_OF`` is attributed from the union of its endpoints' documents, and
    a union is symmetric, so whichever way round the surviving row is stored it
    carries what both of the former rows carried.
    """
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    forwards = _full_export()
    backwards = _full_export()
    backwards["get_compound_compound_edges"] = pd.DataFrame(
        [{"start_id": "2", "end_id": "1"}])

    assert (
        provenance.attach(forwards, documents)["get_compound_compound_edges"]
        ["documents"].tolist()
        == provenance.attach(backwards, documents)["get_compound_compound_edges"]
        ["documents"].tolist()
        == [sorted([DOC_A, DOC_B])]
    )


def test_attach_without_documents_changes_nothing():
    before = _full_export()
    after = provenance.attach(dict(before), provenance.BuildDocuments(ids=()))
    assert "get_document_nodes" not in after
    assert "documents" not in after["get_fragment_fragment_edges"].columns


def test_the_document_elements_are_in_the_loaders_spec():
    queries = {item["query"] for item in mmpdb_utils.GRAPH_SPEC}
    assert {
        "get_document_nodes", "get_compound_document_edges",
        "get_fragment_document_edges", "get_environment_document_edges",
    } <= queries
    # NODE_EDGE_SPEC stays what mmpdb itself exports.
    assert "get_document_nodes" not in {
        item["query"] for item in mmpdb_utils.NODE_EDGE_SPEC
    }


# ------------------------------------------------------ against real data
def test_the_assay_data_carries_the_document_each_measurement_came_from(
    chembl_db, tmp_path
):
    """Verified against the fixture: this is where provenance enters the
    pipeline, and before this change it was never read back out of ChEMBL."""
    settings = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    data = fetch_assay_data([DOC_A], settings)
    assert "document_chembl_id" in data.columns
    assert set(data["document_chembl_id"]) == {DOC_A}


def test_the_chembl_query_returns_the_document_id(chembl_db):
    db = get_dbase("chembl", db_path=chembl_db)
    assays = db.make_query("assays_for_docid", doc_ids=[1], assay_types=["A", "P"])
    data = db.make_query(
        "assay_compounds_for_assay_ids", assay_ids=assays["assay_id"].tolist()
    )
    assert "doc_id" in data.columns
    assert set(data["doc_id"]) == {1}


@pytest.fixture(scope="module")
def built_mmpdb(tmp_path_factory, sample_smiles):
    """A real mmpdb database, so the export is exercised for real."""
    rows = [
        {
            "molregno": name, "canonical_smiles": smiles,
            "standard_value": 2.0 + i * 0.3, "standard_relation": "=",
            "standard_units": "none", "standard_type": "logD", "assay_id": 1,
            "assay_organism": None, "assay_concat": "1 logD none none",
        }
        for i, (smiles, name) in enumerate(sample_smiles, start=1)
    ]
    assay_data = pd.DataFrame(rows)
    settings = Settings(temp_dir=tmp_path_factory.mktemp("prov"), cpu_cores=1)
    fragdb = mmpdb_utils.run_smiles_fragment(assay_data, settings)
    database = mmpdb_utils.run_mmpdb_index(
        assay_data, settings, fragdb_file=fragdb
    )
    return database, settings, assay_data


def test_the_export_carries_provenance_into_every_element(built_mmpdb):
    database, settings, assay_data = built_mmpdb
    documents = provenance.BuildDocuments.from_assay_data([DOC_A], assay_data)
    frames = mmpdb_utils.export_graph_elements(
        database, settings, documents=documents
    )

    assert set(frames["get_document_nodes"]["chembl_id"]) == {DOC_A}
    for name in ("get_compound_document_edges", "get_fragment_document_edges",
                 "get_environment_document_edges"):
        assert not frames[name].empty, name
        assert set(frames[name]["end_id"]) == {DOC_A}

    rules = frames["get_fragment_fragment_edges"]
    assert set(rules["document_key"]) == {DOC_A}
    assert rules["documents"].map(tuple).unique().tolist() == [(DOC_A,)]


def test_the_export_without_provenance_is_unchanged(built_mmpdb):
    """Omitting the documents must leave the export exactly as mmpdb holds it."""
    database, settings, _ = built_mmpdb
    frames = mmpdb_utils.export_graph_elements(database, settings)
    assert "get_document_nodes" not in frames
    for frame in frames.values():
        assert "documents" not in frame.columns
        assert "document_key" not in frame.columns


def test_an_unattributed_csv_export_clears_the_previous_runs_provenance(
    built_mmpdb, tmp_path
):
    """Two exports in one directory: the second must not inherit the first's
    documents.

    ``write_csv`` writes one CSV per export query. The provenance queries only
    exist when something was attributed, so skipping them left the previous
    attributed run's files beside the new graph CSVs, and a reader of that
    directory would tie this graph to documents it was never attributed to.
    """
    database, _, assay_data = built_mmpdb
    settings = Settings(temp_dir=tmp_path, cpu_cores=1)
    documents = provenance.BuildDocuments.from_assay_data([DOC_A], assay_data)
    # Literal, as the exported frames carry them, so this runs against any
    # version of the exporter rather than only one that defines them.
    expected_columns = {
        "get_document_nodes": ("chembl_id",),
        "get_compound_document_edges": ("start_id", "end_id"),
        "get_fragment_document_edges": ("start_id", "end_id"),
        "get_environment_document_edges": ("start_id", "end_id"),
    }
    names = tuple(expected_columns)

    mmpdb_utils.export_graph_elements(
        database, settings, write_csv=True, documents=documents
    )
    attributed = {
        name: pd.read_csv(tmp_path / f"{name}.csv") for name in names
    }
    # The first run really did write provenance, or the second proves nothing.
    assert all(not frame.empty for frame in attributed.values())
    assert set(attributed["get_document_nodes"]["chembl_id"]) == {DOC_A}

    mmpdb_utils.export_graph_elements(
        database, settings, write_csv=True, documents=None
    )
    for name, columns in expected_columns.items():
        path = tmp_path / f"{name}.csv"
        assert path.exists(), name
        frame = pd.read_csv(path)
        assert frame.empty, f"{name} still holds the previous run's rows"
        assert tuple(frame.columns) == columns, name
    # The graph CSVs are still a complete export, not collateral damage.
    compounds = pd.read_csv(tmp_path / "get_compound_nodes.csv")
    assert not compounds.empty
    assert DOC_A not in set(compounds.columns)


def test_an_export_of_no_documents_also_clears_the_provenance_csvs(
    built_mmpdb, tmp_path
):
    """The other way to attribute nothing: a ``BuildDocuments`` with no ids.

    ``attach`` returns early in that case, so the provenance frames are as
    absent as they are without ``documents`` at all.
    """
    database, _, assay_data = built_mmpdb
    settings = Settings(temp_dir=tmp_path, cpu_cores=1)
    mmpdb_utils.export_graph_elements(
        database, settings, write_csv=True,
        documents=provenance.BuildDocuments.from_assay_data([DOC_A], assay_data),
    )
    assert not pd.read_csv(tmp_path / "get_document_nodes.csv").empty

    empty = provenance.BuildDocuments.from_assay_data([], assay_data)
    assert empty.ids == ()
    mmpdb_utils.export_graph_elements(
        database, settings, write_csv=True, documents=empty
    )
    for name in ("get_document_nodes", "get_compound_document_edges",
                 "get_fragment_document_edges", "get_environment_document_edges"):
        assert pd.read_csv(tmp_path / f"{name}.csv").empty, name


def test_raw_statistics_are_untouched_by_provenance(built_mmpdb):
    """Provenance adds columns; it must not alter a single statistic."""
    database, settings, assay_data = built_mmpdb
    plain = mmpdb_utils.export_graph_elements(database, settings)
    documents = provenance.BuildDocuments.from_assay_data([DOC_A], assay_data)
    annotated = mmpdb_utils.export_graph_elements(
        database, settings, documents=documents
    )

    columns = [
        c for c in plain["get_fragment_fragment_edges"].columns
    ]
    left = plain["get_fragment_fragment_edges"][columns]
    right = annotated["get_fragment_fragment_edges"][columns]
    pd.testing.assert_frame_equal(left, right)


def test_a_forced_mismatched_reuse_is_exported_unattributed(
    built_mmpdb, chembl_db, tmp_path
):
    """--force-reuse downgrades a digest mismatch to a warning, so the database
    exported is not the one the requested documents describe. Attributing its
    contents to them would assert a provenance the data does not have."""
    database, _, _ = built_mmpdb
    settings = Settings(
        chembl_sqlite_db=chembl_db, temp_dir=tmp_path / "work", cpu_cores=1
    )
    set_settings(settings)

    summary = build_graph(
        [DOC_A], settings, mmpdb_file=database,
        skip_mmpdb=True, force_reuse=True, load=False,
    )

    assert summary["provenance_verified"] is False
    assert summary["documents"] == []
    assert summary["document_key"] is None
    assert summary["requested_documents"] == [DOC_A]
    # Nothing attributed was exported at all.
    for name in ("get_document_nodes", "get_compound_document_edges",
                 "get_fragment_document_edges", "get_environment_document_edges"):
        assert name not in summary["exported"], name


def test_the_forced_mismatch_really_is_a_disjoint_database(
    built_mmpdb, chembl_db, tmp_path
):
    """The point of the test above: the reused database holds other compounds
    entirely, so every attribution would have been false."""
    database, settings, _ = built_mmpdb
    reused = mmpdb_utils.export_graph_elements(database, settings)
    reused_compounds = set(reused["get_compound_nodes"]["public_id"].astype(str))

    requested = Settings(
        chembl_sqlite_db=chembl_db, temp_dir=tmp_path / "work2", cpu_cores=1
    )
    asked_for = set(
        fetch_assay_data([DOC_A], requested)["molregno"].astype(str)
    )
    assert reused_compounds and asked_for
    assert not (reused_compounds & asked_for)


def test_a_matching_reuse_is_still_attributed(chembl_db, tmp_path):
    """The guard must not cost a legitimate --skip-mmpdb its provenance."""
    settings = Settings(
        chembl_sqlite_db=chembl_db, temp_dir=tmp_path / "work", cpu_cores=2
    )
    set_settings(settings)
    first = build_graph([DOC_A], settings, load=False)
    assert first["provenance_verified"] is True

    again = build_graph([DOC_A], settings, skip_mmpdb=True, load=False)
    assert again["provenance_verified"] is True
    assert again["document_key"] == DOC_A
    assert again["exported"]["get_document_nodes"] == 1


def test_radii_are_still_stored_per_radius(built_mmpdb):
    """Out of scope to aggregate, and provenance must not collapse them."""
    database, settings, assay_data = built_mmpdb
    documents = provenance.BuildDocuments.from_assay_data([DOC_A], assay_data)
    rules = mmpdb_utils.export_graph_elements(
        database, settings, documents=documents
    )["get_fragment_fragment_edges"]

    per_rule = rules.groupby(
        ["start_id", "end_id", "environment_smarts", "property_name"]
    )["radius"].nunique()
    assert per_rule.max() > 1, "radii have been aggregated away"


def test_a_delta_carries_both_compounds_documents_and_the_build():
    """``documents`` is the union of the two compounds', the delta being
    computed from a value of each; ``document_key`` is the build's whole set,
    because those values are a function of the build."""
    frames = _full_export()
    frames["get_compound_property_delta_edges"] = pd.DataFrame([
        {"start_id": "1", "end_id": "2", "property_name": "P", "delta": -1.0},
    ])
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    deltas = provenance.attach(frames, documents)["get_compound_property_delta_edges"]

    assert sorted(deltas["documents"].iloc[0]) == sorted([DOC_A, DOC_B])
    assert set(deltas["document_key"]) == {
        provenance.document_key([DOC_A, DOC_B])
    }


def test_a_shared_scaffold_does_not_spread_documents_to_its_links():
    """A scaffold is shared by every compound that holds it -- 104 compounds
    for the most shared one in the CHEMBL3301361 build -- so unioning its
    documents into each link would give a compound's link the documents of
    compounds it has nothing to do with."""
    frames = _shared_target_export()
    frames["get_compound_constant_edges"] = pd.DataFrame([
        {"start_id": "1", "end_id": "[*:1]K"},
        {"start_id": "2", "end_id": "[*:1]K"},
    ])
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    links = provenance.attach(frames, documents)["get_compound_constant_edges"]

    by_pair = {
        (row.start_id, row.end_id): row.documents
        for row in links.itertuples(index=False)
    }
    assert by_pair[("1", "[*:1]K")] == [DOC_A]
    assert by_pair[("2", "[*:1]K")] == [DOC_B]


def test_the_scaffold_export_carries_provenance(built_mmpdb):
    database, settings, assay_data = built_mmpdb
    documents = provenance.BuildDocuments.from_assay_data([DOC_A], assay_data)
    frames = mmpdb_utils.export_graph_elements(
        database, settings, documents=documents
    )

    links = frames["get_compound_constant_edges"]
    assert not links.empty
    assert links["documents"].map(tuple).unique().tolist() == [(DOC_A,)]
    # The Constant node itself takes no provenance of its own; see the module
    # docstring of mmp_kg.utils.provenance.
    assert "get_constant_document_edges" not in frames


def test_a_measurement_carries_both_the_compound_and_the_build(built_mmpdb):
    """``documents`` is the compound's; ``document_key`` is the build's.

    They answer different questions, and for a measurement both are needed: the
    list says which documents the compound was measured in, and the key says
    which build's numbers these are -- the raw value being the mean over the
    build's documents and the ``z`` value standardised over the whole build.
    """
    database, settings, assay_data = built_mmpdb
    documents = provenance.BuildDocuments.from_assay_data([DOC_A], assay_data)
    frames = mmpdb_utils.export_graph_elements(
        database, settings, documents=documents
    )

    measurements = frames["get_compound_property_edges"]
    assert not measurements.empty
    assert set(measurements["document_key"]) == {DOC_A}
    assert measurements["documents"].map(tuple).unique().tolist() == [(DOC_A,)]


def test_a_measurement_claims_no_document_its_compound_lacks():
    """The Property node is a label, not a measured element, so there is
    nothing at the far end of the edge to union in. Compound 1 is in A only, so
    its measurement is in A only, whatever else the build covers."""
    frames = _full_export()
    frames["get_compound_property_edges"] = pd.DataFrame([
        {"start_id": "1", "end_id": "P", "property_name": "P", "value": 1.0},
        {"start_id": "2", "end_id": "P", "property_name": "P", "value": 2.0},
    ])
    documents = provenance.BuildDocuments.from_assay_data(
        [DOC_A, DOC_B], _assay_data(("1", DOC_A), ("2", DOC_B))
    )
    measurements = provenance.attach(frames, documents)["get_compound_property_edges"]

    assert measurements["documents"].tolist() == [[DOC_A], [DOC_B]]
    # The identity is still the build's whole set: both rows are values this
    # build produced, and another build's are different numbers.
    assert set(measurements["document_key"]) == {
        provenance.document_key([DOC_A, DOC_B])
    }


def test_the_delta_export_carries_provenance(built_mmpdb):
    database, settings, assay_data = built_mmpdb
    documents = provenance.BuildDocuments.from_assay_data([DOC_A], assay_data)
    frames = mmpdb_utils.export_graph_elements(
        database, settings, documents=documents
    )

    deltas = frames[mmpdb_utils.PAIR_DELTA_QUERY]
    assert not deltas.empty
    assert set(deltas["document_key"]) == {DOC_A}
    assert deltas["documents"].map(tuple).unique().tolist() == [(DOC_A,)]
