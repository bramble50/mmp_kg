# -*- coding: utf-8 -*-
"""The Neo4j loader: generated Cypher, and a round trip against a live server.

The integration tests use negative identifiers, which mmpdb never produces, so
they cannot collide with real data; they remove their own nodes afterwards.
Set MMPKG_NEO4J_URI / MMPKG_NEO4J_PASSWORD to point them at a server, otherwise
they skip.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mmp_kg.settings import Settings
from mmp_kg.utils import neo4j_loader

TEST_IDS = (-101, -102, -103)


# --------------------------------------------------------------- unit tests
def test_node_query_merges_on_key():
    q = neo4j_loader.node_query("Compound", "compound_id", ["compound_id", "smiles"])
    assert "MERGE (n:Compound {compound_id: row.compound_id})" in q
    assert "SET n.smiles = row.smiles" in q
    # the key itself is never re-set
    assert "SET n.compound_id" not in q


def test_edge_query_matches_both_endpoints():
    q = neo4j_loader.edge_query(
        "IS_FRAGMENT_OF", "Compound", "Fragment", ["start_id", "end_id"], None
    )
    assert "MATCH (a:Compound {compound_id: row.start_id})" in q
    assert "MATCH (b:Fragment {fragment_id: row.end_id})" in q
    assert "MERGE (a)-[r:IS_FRAGMENT_OF]->(b)" in q


def test_edge_query_keys_parallel_relationships():
    """One MMP_RULE_ENVIRONMENT per statistic row, as under the old bulk importer."""
    q = neo4j_loader.edge_query(
        "MMP_RULE_ENVIRONMENT", "Fragment", "Fragment",
        ["start_id", "end_id", "stat_id", "avg"], "stat_id",
    )
    assert "MERGE (a)-[r:MMP_RULE_ENVIRONMENT {stat_id: row.stat_id}]->(b)" in q
    assert "SET r.avg = row.avg" in q
    assert "SET r.stat_id" not in q


def test_batches_split_and_nan_becomes_null():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, None, 3.0]})
    batches = list(neo4j_loader._batches(frame, 2))
    assert [len(b) for b in batches] == [2, 1]
    assert batches[0][1]["b"] is None


# -------------------------------------------------------- integration tests
@pytest.fixture
def driver():
    settings = Settings()
    try:
        drv = neo4j_loader.connect(settings)
    except Exception as exc:  # noqa: BLE001 - any connectivity failure means skip
        pytest.skip(f"No Neo4j available ({type(exc).__name__}); set MMPKG_NEO4J_*.")
    yield drv, settings
    with drv.session(database=settings.neo4j_database) as s:
        s.run(
            "MATCH (n) WHERE n.compound_id IN $ids OR n.fragment_id IN $ids "
            "OR n.environment_id IN $ids DETACH DELETE n",
            ids=list(TEST_IDS),
        )
    drv.close()


@pytest.fixture
def tiny_frames() -> dict[str, pd.DataFrame]:
    return {
        "get_compound_nodes": pd.DataFrame(
            [{"compound_id": -101, "public_id": "T1", "smiles": "CCO", "num_heavies": 3},
             {"compound_id": -102, "public_id": "T2", "smiles": "CCC", "num_heavies": 3}]),
        "get_fragment_nodes": pd.DataFrame(
            [{"fragment_id": -103, "smiles": "[*:1]O", "num_heavies": 1}]),
        "get_environment_nodes": pd.DataFrame(
            [{"environment_id": -101, "pseudosmiles": "[*:1]", "smarts": "[#6]",
              "parent_smarts": "", "radius": 0}]),
        "get_compound_compound_edges": pd.DataFrame(
            [{"start_id": -101, "end_id": -102}]),
        "get_compound_fragment_edges": pd.DataFrame(
            [{"start_id": -101, "end_id": -103}]),
        "get_fragment_environment_edges": pd.DataFrame(
            [{"start_id": -103, "end_id": -101}]),
        "get_fragment_fragment_edges": pd.DataFrame(
            [{"start_id": -103, "end_id": -103, "stat_id": -101,
              "property_name": "logD", "count": 2, "avg": 0.5, "median": 0.5,
              "radius": 0}]),
    }


def test_round_trip_and_idempotency(driver, tiny_frames):
    drv, settings = driver

    first = neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    assert first["get_compound_nodes"] == 2
    assert first["get_fragment_fragment_edges"] == 1

    with drv.session(database=settings.neo4j_database) as s:
        before = s.run(
            "MATCH (c:Compound)-[r:IS_MMP_OF]->(d:Compound) "
            "WHERE c.compound_id = -101 RETURN count(r) AS c"
        ).single()["c"]
        smiles = s.run(
            "MATCH (c:Compound {compound_id: -101}) RETURN c.smiles AS s"
        ).single()["s"]
    assert before == 1
    assert smiles == "CCO"

    # Loading the same data again must not duplicate anything.
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    with drv.session(database=settings.neo4j_database) as s:
        after = s.run(
            "MATCH (c:Compound)-[r:IS_MMP_OF]->(d:Compound) "
            "WHERE c.compound_id = -101 RETURN count(r) AS c"
        ).single()["c"]
        nodes = s.run(
            "MATCH (c:Compound) WHERE c.compound_id IN $ids RETURN count(c) AS c",
            ids=list(TEST_IDS),
        ).single()["c"]
    assert after == 1
    assert nodes == 2


def test_constraints_exist(driver, tiny_frames):
    drv, settings = driver
    neo4j_loader.create_constraints(drv, settings)
    with drv.session(database=settings.neo4j_database) as s:
        names = {r["name"] for r in s.run("SHOW CONSTRAINTS YIELD name RETURN name")}
    for expected, _, _ in neo4j_loader.CONSTRAINTS:
        assert expected in names


def test_graph_summary_shape(driver):
    drv, settings = driver
    summary = neo4j_loader.graph_summary(drv, settings)
    assert {"Compound", "Fragment", "Environment", "IS_MMP_OF"} <= set(summary)
    assert all(isinstance(v, int) for v in summary.values())
