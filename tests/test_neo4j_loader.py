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
        "Document": "chembl_id",
    }
    keyed = {prop for _, _, prop in neo4j_loader.CONSTRAINTS}
    assert keyed == {"public_id", "smiles", "smarts", "chembl_id"}


def test_edge_query_matches_both_endpoints():
    q = neo4j_loader.edge_query(
        "IS_FRAGMENT_OF", "Compound", "Fragment", ["start_id", "end_id"], ()
    )
    assert "MATCH (a:Compound {public_id: row.start_id})" in q
    assert "MATCH (b:Fragment {smiles: row.end_id})" in q
    assert "MERGE (a)-[r:IS_FRAGMENT_OF]->(b)" in q


def test_edge_query_keys_parallel_relationships():
    """One MMP_RULE_ENVIRONMENT per statistic, as under the old bulk importer."""
    q = neo4j_loader.edge_query(
        "MMP_RULE_ENVIRONMENT", "Fragment", "Fragment",
        ["start_id", "end_id", "rule_key", "avg"], ("rule_key",),
    )
    assert "MERGE (a)-[r:MMP_RULE_ENVIRONMENT {rule_key: row.rule_key}]->(b)" in q
    assert "SET r.avg = row.avg" in q
    assert "SET r.rule_key" not in q


def test_batches_split_and_nan_becomes_null():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, None, 3.0]})
    batches = list(neo4j_loader._batches(frame, 2))
    assert [len(b) for b in batches] == [2, 1]
    assert batches[0][1]["b"] is None


def test_a_list_property_survives_batching():
    """pd.isna() of a list is element-wise, so a multi-document list used to
    raise rather than being passed through to the driver."""
    frame = pd.DataFrame({"documents": [["a", "b"], ["c"], []], "v": [1, 2, 3]})
    rows = next(iter(neo4j_loader._batches(frame, 10)))
    assert [r["documents"] for r in rows] == [["a", "b"], ["c"], []]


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
            "OR n.smarts STARTS WITH $p OR n.chembl_id STARTS WITH $p DETACH DELETE n",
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


# -------------------------------------------------- document provenance
# Written with literal column names, as the exported frames carry them, so
# these run against any version of the loader.
DOC_A = f"{PREFIX}CHEMBL-doc-a"
DOC_B = f"{PREFIX}CHEMBL-doc-b"


def _document_frames(documents, avg, *, rule_key=f"{PREFIX}rule-a",
                     document_key=None):
    """One build's frames, carrying the document provenance the loader reads.

    ``documents`` is the build's document set; ``document_key`` defaults to the
    scalar form of it, which is what the pipeline writes.
    """
    compound, fragment, environment = (
        TEST_COMPOUNDS[0], TEST_FRAGMENTS[0], TEST_ENVIRONMENTS[0]
    )
    key = document_key if document_key is not None else "+".join(sorted(documents))
    frames = _frames(compound, fragment, environment, "CCO", avg, rule_key)
    for name in ("get_compound_compound_edges", "get_compound_fragment_edges",
                 "get_fragment_environment_edges"):
        frames[name]["documents"] = [list(documents)] * len(frames[name])
    rules = frames["get_fragment_fragment_edges"]
    rules["documents"] = [list(documents)] * len(rules)
    rules["document_key"] = key
    frames["get_document_nodes"] = pd.DataFrame({"chembl_id": list(documents)})
    frames["get_compound_document_edges"] = pd.DataFrame(
        [{"start_id": compound, "end_id": d} for d in documents])
    frames["get_fragment_document_edges"] = pd.DataFrame(
        [{"start_id": fragment, "end_id": d} for d in documents])
    frames["get_environment_document_edges"] = pd.DataFrame(
        [{"start_id": environment, "end_id": d} for d in documents])
    return frames


def _rule_rows(drv, settings):
    """Every test rule statistic as a sorted ``(document_key, avg)`` list.

    A list, not a dict keyed on ``document_key``: a duplicate relationship
    under the same key would be collapsed by a dict and an assertion about
    idempotence would pass without checking anything.
    """
    with drv.session(database=settings.neo4j_database) as s:
        return sorted(
            (r["document_key"], r["avg"])
            for r in s.run(
                "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() "
                "WHERE r.rule_key STARTS WITH $p "
                "RETURN r.document_key AS document_key, r.avg AS avg", p=PREFIX,
            )
        )


def test_every_node_type_is_traceable_to_its_document(driver):
    """The acceptance criterion: Compound, Fragment and Environment all reach
    the document they came from, in one traversal."""
    drv, settings = driver
    neo4j_loader.load_frames(_document_frames([DOC_A], 0.5), settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        reached = {
            r["label"]: r["docs"]
            for r in s.run(
                "MATCH (n)-[:MEASURED_IN|DERIVED_FROM]->(d:Document) "
                "WHERE d.chembl_id = $doc "
                "RETURN head(labels(n)) AS label, "
                "       collect(DISTINCT d.chembl_id) AS docs",
                doc=DOC_A,
            )
        }
    assert reached == {
        "Compound": [DOC_A], "Fragment": [DOC_A], "Environment": [DOC_A]
    }


def test_a_shared_node_keeps_both_documents(driver):
    """Hazard 1. The same compound in two documents is one node, so a second
    load must add its document rather than replace the first."""
    drv, settings = driver
    neo4j_loader.load_frames(_document_frames([DOC_A], 0.5), settings, driver=drv)
    neo4j_loader.load_frames(_document_frames([DOC_B], 9.5), settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        docs = s.run(
            "MATCH (c:Compound {public_id: $id})-[:MEASURED_IN]->(d:Document) "
            "RETURN collect(DISTINCT d.chembl_id) AS docs",
            id=TEST_COMPOUNDS[0],
        ).single()["docs"]
        nodes = s.run(
            "MATCH (c:Compound) WHERE c.public_id STARTS WITH $p RETURN count(c) AS c",
            p=PREFIX,
        ).single()["c"]
    assert sorted(docs) == sorted([DOC_A, DOC_B])
    assert nodes == 1          # still one node, not one per document


def test_relationship_documents_accumulate_rather_than_replace(driver):
    """A structural relationship carries no per-document statistic, so its
    document list is appended to instead of being overwritten."""
    drv, settings = driver
    neo4j_loader.load_frames(_document_frames([DOC_A], 0.5), settings, driver=drv)
    neo4j_loader.load_frames(_document_frames([DOC_B], 9.5), settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH (:Compound {public_id: $id})-[r:IS_MMP_OF]->() "
            "RETURN r.documents AS documents, count(r) AS n",
            id=TEST_COMPOUNDS[0],
        ).single()
    assert row["n"] == 1
    assert sorted(row["documents"]) == sorted([DOC_A, DOC_B])


def test_statistics_of_two_document_sets_coexist(driver):
    """Hazard 2. The same rule, computed over two different document sets, is
    two statistics; neither may overwrite the other."""
    drv, settings = driver
    neo4j_loader.load_frames(_document_frames([DOC_A], 0.5), settings, driver=drv)
    neo4j_loader.load_frames(
        _document_frames([DOC_A, DOC_B], 7.25), settings, driver=drv
    )

    assert _rule_rows(drv, settings) == [
        (DOC_A, 0.5), (f"{DOC_A}+{DOC_B}", 7.25),
    ]


def test_reloading_one_document_set_stays_idempotent(driver):
    """The document key is part of the identity, so a replay still merges."""
    drv, settings = driver
    frames = _document_frames([DOC_A], 0.5)
    neo4j_loader.load_frames(frames, settings, driver=drv)
    neo4j_loader.load_frames(_document_frames([DOC_A], 0.5), settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        counts = s.run(
            "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() "
            "WHERE r.rule_key STARTS WITH $p "
            "RETURN count(r) AS rules, collect(DISTINCT r.documents)[0] AS documents",
            p=PREFIX,
        ).single()
        docs = s.run(
            "MATCH (d:Document) WHERE d.chembl_id STARTS WITH $p RETURN count(d) AS c",
            p=PREFIX,
        ).single()["c"]
    assert counts["rules"] == 1
    assert counts["documents"] == [DOC_A]
    assert docs == 1


def test_an_export_without_provenance_still_loads(driver, tiny_frames):
    """Frames from an older export carry no document columns. They load, and
    are marked as unattributed rather than left with no identity at all."""
    drv, settings = driver
    written = neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    assert written["get_fragment_fragment_edges"] == 1
    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() WHERE r.rule_key STARTS WITH $p "
            "RETURN count(r) AS n, collect(r.document_key)[0] AS key", p=PREFIX,
        ).single()
    assert row["n"] == 1
    assert row["key"] == "(unattributed)"


def test_an_unattributed_load_cannot_overwrite_attributed_statistics(driver):
    """Merged on rule_key alone, one unattributed row matches every attributed
    copy of that rule at once and a single SET replaces all their statistics,
    leaving the document labels in place to claim a provenance the numbers no
    longer have. It must be its own relationship instead."""
    drv, settings = driver
    neo4j_loader.load_frames(_document_frames([DOC_A], 0.5), settings, driver=drv)
    neo4j_loader.load_frames(
        _document_frames([DOC_A, DOC_B], 7.25), settings, driver=drv
    )

    # An export made without provenance, for the very same rule.
    legacy = _frames(TEST_COMPOUNDS[0], TEST_FRAGMENTS[0], TEST_ENVIRONMENTS[0],
                     "CCO", 99.0, f"{PREFIX}rule-a")
    neo4j_loader.load_frames(legacy, settings, driver=drv)

    expected = [
        ("(unattributed)", 99.0),
        (DOC_A, 0.5),
        (f"{DOC_A}+{DOC_B}", 7.25),
    ]
    assert _rule_rows(drv, settings) == expected

    # Reloading the unattributed row must stay idempotent, and still not touch
    # the attributed copies. Asserted on the rows themselves, so a second
    # ``(unattributed)`` relationship carrying the same average would fail here
    # rather than being folded into the one the first load wrote.
    neo4j_loader.load_frames(legacy, settings, driver=drv)
    assert _rule_rows(drv, settings) == expected


def test_an_attributed_load_does_not_disturb_an_unattributed_one(driver):
    """The other load order: the unattributed row goes in first."""
    drv, settings = driver
    legacy = _frames(TEST_COMPOUNDS[0], TEST_FRAGMENTS[0], TEST_ENVIRONMENTS[0],
                     "CCO", 99.0, f"{PREFIX}rule-a")
    neo4j_loader.load_frames(legacy, settings, driver=drv)
    neo4j_loader.load_frames(_document_frames([DOC_A], 0.5), settings, driver=drv)

    assert _rule_rows(drv, settings) == [
        ("(unattributed)", 99.0), (DOC_A, 0.5),
    ]


def test_edge_query_keys_on_the_rule_and_the_document_set():
    q = neo4j_loader.edge_query(
        "MMP_RULE_ENVIRONMENT", "Fragment", "Fragment",
        ["start_id", "end_id", "rule_key", "document_key", "avg"],
        ("rule_key", "document_key"),
    )
    assert (
        "MERGE (a)-[r:MMP_RULE_ENVIRONMENT "
        "{rule_key: row.rule_key, document_key: row.document_key}]->(b)"
    ) in q
    # Neither key is re-set as a property; both are identity.
    assert "SET r.rule_key" not in q
    assert "SET r.document_key" not in q


def test_edge_query_appends_to_the_document_list():
    q = neo4j_loader.edge_query(
        "IS_MMP_OF", "Compound", "Compound", ["start_id", "end_id", "documents"], ()
    )
    assert "SET r.documents = coalesce(r.documents, []) +" in q
    # A plain assignment would discard the documents already recorded.
    assert "SET r.documents = row.documents" not in q


def test_the_document_key_is_part_of_the_merge_key():
    assert "document_key" in neo4j_loader.MERGE_KEY_PROPERTIES


def test_graph_summary_counts_documents(driver):
    drv, settings = driver
    summary = neo4j_loader.graph_summary(drv, settings)
    assert {"Document", "MEASURED_IN", "DERIVED_FROM"} <= set(summary)


# --------------------------------------------- the environment hierarchy
# Three environments in one chain: the leaf sits inside the middle one, which
# sits inside the root. The root's parent is '' in mmpdb, so it has no edge.
HIERARCHY = (f"{PREFIX}env-root", f"{PREFIX}env-mid", f"{PREFIX}env-leaf")


def _hierarchy_frames(extra_parent_rows=()):
    """Environment nodes and their parent edges, as the export writes them."""
    root, mid, leaf = HIERARCHY
    return {
        "get_environment_nodes": pd.DataFrame([
            {"smarts": root, "pseudosmiles": "[*:1]", "parent_smarts": ""},
            {"smarts": mid, "pseudosmiles": "[*:1]C", "parent_smarts": root},
            {"smarts": leaf, "pseudosmiles": "[*:1]CC", "parent_smarts": mid},
        ]),
        "get_environment_parent_edges": pd.DataFrame(
            [{"start_id": leaf, "end_id": mid},
             {"start_id": mid, "end_id": root},
             *extra_parent_rows]
        ),
    }


def test_parent_edges_are_written_child_to_parent(driver):
    """Child -> parent, one per non-root environment, verified in the graph."""
    drv, settings = driver
    root, mid, leaf = HIERARCHY

    sent = neo4j_loader.load_frames(_hierarchy_frames(), settings, driver=drv)
    assert sent["get_environment_parent_edges"] == 2

    with drv.session(database=settings.neo4j_database) as s:
        # Counted in Neo4j, not taken from the loader's report: the loader
        # counts rows sent, and edge_query drops a row whose endpoint is
        # missing without raising.
        written = s.run(
            "MATCH (a:Environment)-[r:HAS_PARENT_ENVIRONMENT]->(b:Environment) "
            "WHERE a.smarts STARTS WITH $p RETURN count(r) AS c", p=PREFIX
        ).single()["c"]
        # Outwards, towards the general context.
        outwards = [
            r["smarts"] for r in s.run(
                "MATCH (:Environment {smarts: $leaf})"
                "-[:HAS_PARENT_ENVIRONMENT*]->(e:Environment) "
                "RETURN e.smarts AS smarts", leaf=leaf
            )
        ]
        # Inwards, towards the specific ones, by reversing the arrow.
        inwards = [
            r["smarts"] for r in s.run(
                "MATCH (:Environment {smarts: $root})"
                "<-[:HAS_PARENT_ENVIRONMENT*]-(e:Environment) "
                "RETURN e.smarts AS smarts", root=root
            )
        ]
        root_edges = s.run(
            "MATCH (:Environment {smarts: $root})-[r:HAS_PARENT_ENVIRONMENT]->() "
            "RETURN count(r) AS c", root=root
        ).single()["c"]

    assert written == 2
    assert sorted(outwards) == sorted([mid, root])
    assert sorted(inwards) == sorted([mid, leaf])
    assert root_edges == 0          # a root has no parent to point at


def test_parent_edges_are_idempotent(driver):
    """Re-running a document must not duplicate the hierarchy."""
    drv, settings = driver
    neo4j_loader.load_frames(_hierarchy_frames(), settings, driver=drv)
    neo4j_loader.load_frames(_hierarchy_frames(), settings, driver=drv)
    with drv.session(database=settings.neo4j_database) as s:
        written = s.run(
            "MATCH (a:Environment)-[r:HAS_PARENT_ENVIRONMENT]->() "
            "WHERE a.smarts STARTS WITH $p RETURN count(r) AS c", p=PREFIX
        ).single()["c"]
    assert written == 2


def test_a_parent_row_with_a_missing_endpoint_is_dropped_silently(driver):
    """Why the export filters roots and unused parents itself.

    ``edge_query`` MATCHes both endpoints before the MERGE, so a row naming an
    environment that is not a node writes nothing, raises nothing and is still
    counted as sent. The loader's own number is therefore not evidence that the
    hierarchy is complete.
    """
    drv, settings = driver
    _, _, leaf = HIERARCHY
    absent = f"{PREFIX}env-not-a-node"

    frames = _hierarchy_frames(
        extra_parent_rows=[{"start_id": leaf, "end_id": absent}]
    )
    sent = neo4j_loader.load_frames(frames, settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        written = s.run(
            "MATCH (a:Environment)-[r:HAS_PARENT_ENVIRONMENT]->() "
            "WHERE a.smarts STARTS WITH $p RETURN count(r) AS c", p=PREFIX
        ).single()["c"]
        created = s.run(
            "MATCH (e:Environment {smarts: $s}) RETURN count(e) AS c", s=absent
        ).single()["c"]

    assert sent["get_environment_parent_edges"] == 3   # rows sent
    assert written == 2                                 # rows written
    assert created == 0                                 # no node was invented


def test_graph_summary_counts_the_hierarchy(driver):
    drv, settings = driver
    neo4j_loader.load_frames(_hierarchy_frames(), settings, driver=drv)
    summary = neo4j_loader.graph_summary(drv, settings)
    assert summary["HAS_PARENT_ENVIRONMENT"] >= 2


def test_a_missing_parent_is_not_a_root(driver):
    """"No outgoing parent edge" is not the same question as "is a root".

    An environment whose parent is not in the graph has no outgoing
    relationship either, and so does every environment in a graph loaded before
    the hierarchy existed. Only ``parent_smarts = ''`` makes one a root, which
    is what the README's queries test on.
    """
    drv, settings = driver
    root, mid, leaf = HIERARCHY
    orphan = f"{PREFIX}env-orphan"
    absent = f"{PREFIX}env-not-a-node"

    frames = _hierarchy_frames()
    # The orphan names a parent that is not a node, as a fingerprint no rule
    # environment uses would, so no edge can be written for it.
    frames["get_environment_nodes"] = pd.concat([
        frames["get_environment_nodes"],
        pd.DataFrame([{"smarts": orphan, "pseudosmiles": "[*:1]CCC",
                       "parent_smarts": absent}]),
    ], ignore_index=True)
    neo4j_loader.load_frames(frames, settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        no_edge = {
            r["smarts"] for r in s.run(
                "MATCH (e:Environment) WHERE e.smarts STARTS WITH $p "
                "AND NOT (e)-[:HAS_PARENT_ENVIRONMENT]->() "
                "RETURN e.smarts AS smarts", p=PREFIX)
        }
        roots = {
            r["smarts"] for r in s.run(
                "MATCH (e:Environment) WHERE e.smarts STARTS WITH $p "
                "AND e.parent_smarts = '' RETURN e.smarts AS smarts", p=PREFIX)
        }
        stranded = {
            r["smarts"] for r in s.run(
                "MATCH (e:Environment) WHERE e.smarts STARTS WITH $p "
                "AND e.parent_smarts <> '' "
                "AND NOT (e)-[:HAS_PARENT_ENVIRONMENT]->() "
                "RETURN e.smarts AS smarts", p=PREFIX)
        }

    assert no_edge == {root, orphan}    # the naive test conflates the two
    assert roots == {root}              # only the empty parent is a root
    assert stranded == {orphan}         # and the other one is reported as a gap
    assert mid not in no_edge and leaf not in no_edge


# ------------------------------------------------------------ matched pairs
#: ``(rule_environment_id, compound1_id, compound2_id, constant_id)`` over three
#: compounds whose ids are their 1-based positions in ``_PAIR_COMPOUNDS``.
#: ``p1`` is a pair with ``p2`` in both stored directions and with ``p3`` in one,
#: so it has two partners across three stored directions. The ids sort
#: ``p1 < p2 < p3``, so mmpdb stores the ``p1``/``p3`` pair against the ordering
#: convention and the ``p1``/``p2`` pair both ways: between them both of the
#: stored orders the export has to collapse.
_PAIR_COMPOUNDS = (f"{PREFIX}p1", f"{PREFIX}p2", f"{PREFIX}p3")
_PAIR_ROWS = (
    (1, 1, 2, 1),    # p1 -> p2
    (2, 2, 1, 1),    # p2 -> p1, the reciprocal
    (3, 3, 1, 1),    # p3 -> p1, one direction only, and the wrong way round
)


def test_a_compounds_pairs_are_one_relationship_each(driver, pair_mmpdb):
    """An undirected match returns every partner, and each of them once.

    The export query is run for real here rather than hand-written, because
    this is the defect it exists to fix: mmpdb's stored order gave ``p1`` two
    relationships to ``p2`` and one to ``p3``, so an undirected match counted
    three relationships for two partners and a directed one returned a subset.
    """
    drv, settings = driver
    _load_pair_export(drv, settings, pair_mmpdb(_PAIR_COMPOUNDS, _PAIR_ROWS))

    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH (c:Compound {public_id: $id})-[r:IS_MMP_OF]-(x:Compound) "
            "RETURN count(r) AS relationships, "
            "collect(DISTINCT x.public_id) AS partners",
            id=_PAIR_COMPOUNDS[0],
        ).single()
        doubled = s.run(
            "MATCH (a:Compound)-[r:IS_MMP_OF]-(b:Compound) "
            "WHERE a.public_id STARTS WITH $p AND a.public_id < b.public_id "
            "WITH a, b, count(r) AS n WHERE n > 1 RETURN count(*) AS c", p=PREFIX,
        ).single()["c"]

    assert sorted(row["partners"]) == sorted(_PAIR_COMPOUNDS[1:])
    # Two partners, two relationships: the reciprocal is not a second edge.
    assert row["relationships"] == 2
    assert doubled == 0


def _load_pair_export(drv, settings, mmpdb_path):
    """Load the real pair export from ``mmpdb_path`` through the real loader.

    The export query is run for real rather than hand-written: the collapse it
    performs is what these tests are about.
    """
    from mmp_kg.connectors import get_dbase
    from mmp_kg.utils.mmpdb_utils import NODE_EDGE_SPEC

    db = get_dbase("mmpdb", db_path=mmpdb_path)
    queries = ("get_compound_nodes", "get_compound_compound_edges")
    frames = {query: db.make_query(query) for query in queries}
    spec = tuple(item for item in NODE_EDGE_SPEC if item["query"] in queries)
    return neo4j_loader.load_frames(frames, settings, driver=drv, spec=spec)





def test_context_count_reaches_the_graph(driver, pair_mmpdb):
    """The collapse is visible on the edge rather than hidden by it."""
    drv, settings = driver
    _load_pair_export(drv, settings, pair_mmpdb(_PAIR_COMPOUNDS, _PAIR_ROWS))

    with drv.session(database=settings.neo4j_database) as s:
        counts = {
            tuple(sorted((r["a"], r["b"]))): r["context_count"]
            for r in s.run(
                "MATCH (a:Compound)-[r:IS_MMP_OF]->(b:Compound) "
                "WHERE a.public_id STARTS WITH $p "
                "RETURN a.public_id AS a, b.public_id AS b, "
                "r.context_count AS context_count", p=PREFIX)
        }

    p1, p2, p3 = _PAIR_COMPOUNDS
    assert counts == {tuple(sorted((p1, p2))): 2, tuple(sorted((p1, p3))): 1}
    assert sum(counts.values()) == len(_PAIR_ROWS)
def test_a_missing_documents_cell_does_not_clear_stored_provenance(driver):
    """``[d IN null WHERE ...]`` is null and ``[] + null`` is null, so the
    accumulation ``SET`` removed the list the relationship already held.

    Reachable whenever an attributed frame is concatenated with an unattributed
    one -- ``load_frames`` has a branch for exports without provenance -- and it
    applies to every accumulating property on every relationship type.
    """
    drv, settings = driver
    a, b = f"{PREFIX}acc1", f"{PREFIX}acc2"

    with drv.session(database=settings.neo4j_database) as s:
        s.run(
            "MERGE (x:Compound {public_id: $a}) MERGE (y:Compound {public_id: $b}) "
            "MERGE (x)-[r:IS_MMP_OF]->(y) SET r.documents = ['A']",
            a=a, b=b,
        ).consume()

    query = neo4j_loader.edge_query(
        "IS_MMP_OF", "Compound", "Compound",
        ["start_id", "end_id", "documents"], [],
    )
    with drv.session(database=settings.neo4j_database) as s:
        s.run(query, rows=[{"start_id": a, "end_id": b, "documents": None}]).consume()
        documents = s.run(
            "MATCH (x:Compound {public_id: $a})-[r:IS_MMP_OF]->() "
            "RETURN r.documents AS d", a=a,
        ).single()["d"]

    assert documents == ["A"], "a missing cell cleared the stored documents"
