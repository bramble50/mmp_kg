"""The Neo4j loader: generated Cypher, and a round trip against a live server.

The integration tests use identifiers prefixed with ``mmpkg-test-``, which
mmpdb never produces, so they cannot collide with real data; they remove their
own nodes afterwards. Set MMPKG_NEO4J_URI / MMPKG_NEO4J_PASSWORD to point them
at a server, otherwise they skip.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from mmp_kg.settings import Settings
from mmp_kg.utils import neo4j_loader

PREFIX = "mmpkg-test-"
TEST_COMPOUNDS = (f"{PREFIX}c1", f"{PREFIX}c2")
TEST_FRAGMENTS = (f"{PREFIX}[*:1]O", f"{PREFIX}[*:1]N")
TEST_ENVIRONMENTS = (f"{PREFIX}env",)


# --------------------------------------------------------------- unit tests
def test_node_query_merges_on_key():
    q = neo4j_loader.node_query("Compound", "public_id", ["public_id", "smiles"])
    assert "MERGE (n:Compound {public_id: row.public_id})" in q
    assert "SET n.smiles = row.smiles" in q
    # the key itself is never re-set
    assert "SET n.public_id" not in q


def test_keys_are_stable_values_not_mmpdb_row_ids():
    """Keying on mmpdb's integer ids would conflate independent builds."""
    assert neo4j_loader._KEY_PROPERTY == {
        "Compound": "public_id",
        "Fragment": "smiles",
        "Environment": "smarts",
    }
    keyed = {prop for _, _, prop in neo4j_loader.CONSTRAINTS}
    assert keyed == {"public_id", "smiles", "smarts"}


def test_edge_query_matches_both_endpoints():
    q = neo4j_loader.edge_query(
        "IS_FRAGMENT_OF", "Compound", "Fragment", ["start_id", "end_id"], None
    )
    assert "MATCH (a:Compound {public_id: row.start_id})" in q
    assert "MATCH (b:Fragment {smiles: row.end_id})" in q
    assert "MERGE (a)-[r:IS_FRAGMENT_OF]->(b)" in q


def test_edge_query_keys_parallel_relationships():
    """One MMP_RULE_ENVIRONMENT per statistic, as under the old bulk importer."""
    q = neo4j_loader.edge_query(
        "MMP_RULE_ENVIRONMENT", "Fragment", "Fragment",
        ["start_id", "end_id", "rule_key", "avg"], "rule_key",
    )
    assert "MERGE (a)-[r:MMP_RULE_ENVIRONMENT {rule_key: row.rule_key}]->(b)" in q
    assert "SET r.avg = row.avg" in q
    assert "SET r.rule_key" not in q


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
        # Skipping keeps the suite usable without a server, but it would also
        # let a broken server pass CI silently, so CI sets MMPKG_REQUIRE_NEO4J
        # to turn the skip into a failure.
        message = f"No Neo4j available ({type(exc).__name__}: {exc})."
        if os.environ.get("MMPKG_REQUIRE_NEO4J"):
            pytest.fail(f"{message} MMPKG_REQUIRE_NEO4J is set, so this is a failure.")
        pytest.skip(f"{message} Set MMPKG_NEO4J_* to run it.")
    yield drv, settings
    with drv.session(database=settings.neo4j_database) as s:
        s.run(
            "MATCH (n) WHERE n.public_id STARTS WITH $p OR n.smiles STARTS WITH $p "
            "OR n.smarts STARTS WITH $p DETACH DELETE n",
            p=PREFIX,
        ).consume()
    drv.close()


def _frames(compound, fragment, environment, smiles, avg, rule_key):
    """One tiny graph's worth of exported frames."""
    return {
        "get_compound_nodes": pd.DataFrame(
            [{"public_id": compound, "smiles": smiles, "input_smiles": smiles,
              "num_heavies": 3}]),
        "get_fragment_nodes": pd.DataFrame(
            [{"smiles": fragment, "num_heavies": 1}]),
        "get_environment_nodes": pd.DataFrame(
            [{"smarts": environment, "pseudosmiles": "[*:1]", "parent_smarts": ""}]),
        "get_compound_compound_edges": pd.DataFrame(
            [{"start_id": compound, "end_id": compound}]),
        "get_compound_fragment_edges": pd.DataFrame(
            [{"start_id": compound, "end_id": fragment}]),
        "get_fragment_environment_edges": pd.DataFrame(
            [{"start_id": fragment, "end_id": environment}]),
        "get_fragment_fragment_edges": pd.DataFrame(
            [{"start_id": fragment, "end_id": fragment, "rule_key": rule_key,
              "property_name": "logD", "count": 2, "avg": avg, "median": avg,
              "radius": 0}]),
    }


@pytest.fixture
def tiny_frames() -> dict[str, pd.DataFrame]:
    return _frames(TEST_COMPOUNDS[0], TEST_FRAGMENTS[0], TEST_ENVIRONMENTS[0],
                   "CCO", 0.5, f"{PREFIX}rule-a")


def test_round_trip_and_idempotency(driver, tiny_frames):
    drv, settings = driver

    first = neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    assert first["get_compound_nodes"] == 1
    assert first["get_fragment_fragment_edges"] == 1

    with drv.session(database=settings.neo4j_database) as s:
        before = s.run(
            "MATCH (c:Compound {public_id: $id})-[r:IS_MMP_OF]->() RETURN count(r) AS c",
            id=TEST_COMPOUNDS[0],
        ).single()["c"]
        smiles = s.run(
            "MATCH (c:Compound {public_id: $id}) RETURN c.smiles AS s",
            id=TEST_COMPOUNDS[0],
        ).single()["s"]
    assert before == 1
    assert smiles == "CCO"

    # Loading the same data again must not duplicate anything.
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    with drv.session(database=settings.neo4j_database) as s:
        after = s.run(
            "MATCH (c:Compound {public_id: $id})-[r:IS_MMP_OF]->() RETURN count(r) AS c",
            id=TEST_COMPOUNDS[0],
        ).single()["c"]
        nodes = s.run(
            "MATCH (c:Compound) WHERE c.public_id STARTS WITH $p RETURN count(c) AS c",
            p=PREFIX,
        ).single()["c"]
    assert after == 1
    assert nodes == 1


def test_two_independent_builds_coexist(driver, tiny_frames):
    """The regression the review asked for: two builds, then reload the first.

    Independently built mmpdb files reuse the same integer row ids for
    different entities. Keyed on stable values, both datasets must survive,
    and reloading the first must not disturb the second.
    """
    drv, settings = driver
    other = _frames(TEST_COMPOUNDS[1], TEST_FRAGMENTS[1], TEST_ENVIRONMENTS[0],
                    "CCC", 9.5, f"{PREFIX}rule-b")

    neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    neo4j_loader.load_frames(other, settings, driver=drv)
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv)   # replay the first

    with drv.session(database=settings.neo4j_database) as s:
        rows = {
            r["public_id"]: r["smiles"]
            for r in s.run(
                "MATCH (c:Compound) WHERE c.public_id STARTS WITH $p "
                "RETURN c.public_id AS public_id, c.smiles AS smiles", p=PREFIX
            )
        }
        frags = {
            r["smiles"]
            for r in s.run(
                "MATCH (f:Fragment) WHERE f.smiles STARTS WITH $p RETURN f.smiles AS smiles",
                p=PREFIX,
            )
        }
        stats = {
            r["rule_key"]: r["avg"]
            for r in s.run(
                "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() WHERE r.rule_key STARTS WITH $p "
                "RETURN r.rule_key AS rule_key, r.avg AS avg", p=PREFIX
            )
        }

    # Neither build has overwritten the other.
    assert rows == {TEST_COMPOUNDS[0]: "CCO", TEST_COMPOUNDS[1]: "CCC"}
    assert frags == set(TEST_FRAGMENTS)
    assert stats == {f"{PREFIX}rule-a": 0.5, f"{PREFIX}rule-b": 9.5}


def test_failed_commit_is_not_reported_as_loaded(driver, tiny_frames, monkeypatch):
    """A failure on the final batch must fail the load, not return a summary."""
    drv, settings = driver

    class Boom(Exception):
        pass

    real_session = drv.session

    def failing_session(*args, **kwargs):
        session = real_session(*args, **kwargs)
        real_run = session.run

        def run(query, *a, **kw):
            result = real_run(query, *a, **kw)
            if "MERGE (n:Compound" in query:
                raise Boom("commit failed")
            return result

        session.run = run
        return session

    monkeypatch.setattr(drv, "session", failing_session)
    with pytest.raises(Boom):
        neo4j_loader.load_frames(tiny_frames, settings, driver=drv)


def test_writes_are_consumed(driver, tiny_frames, monkeypatch):
    """consume() must be called before a batch counts as loaded."""
    drv, settings = driver
    consumed: list[str] = []
    real_session = drv.session

    def tracking_session(*args, **kwargs):
        session = real_session(*args, **kwargs)
        real_run = session.run

        def run(query, *a, **kw):
            result = real_run(query, *a, **kw)
            real_consume = result.consume

            def consume():
                consumed.append(query)
                return real_consume()

            result.consume = consume
            return result

        session.run = run
        return session

    monkeypatch.setattr(drv, "session", tracking_session)
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    assert any("MERGE (n:Compound" in q for q in consumed)
    assert any("MERGE (a)-[r:MMP_RULE_ENVIRONMENT" in q for q in consumed)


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
