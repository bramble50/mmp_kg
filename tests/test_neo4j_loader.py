"""The Neo4j loader: generated Cypher, and a round trip against a live server.

The integration tests use identifiers prefixed with ``mmpkg-test-``, which
mmpdb never produces, so they cannot collide with real data; they remove their
own nodes afterwards. Set MMPKG_NEO4J_URI / MMPKG_NEO4J_PASSWORD to point them
at a server, otherwise they skip.
"""

from __future__ import annotations

import ast
import os
import uuid

import pandas as pd
import pytest

from mmp_kg.settings import Settings
from mmp_kg.utils import censored_edges, mmpdb_utils, neo4j_loader, provenance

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
        "Constant": "smiles",
        "Property": "name",
        "Document": "chembl_id",
        # Composed from the assay's standardised type, units and organism, so
        # it is a stable value like the rest and not a per-database row id.
        "Endpoint": "endpoint_key",
    }
    keyed = {prop for _, _, prop in neo4j_loader.CONSTRAINTS}
    assert keyed == {"public_id", "smiles", "smarts", "name", "chembl_id",
                     "endpoint_key"}
    # A Fragment and a Constant are both keyed on a SMILES and are different
    # kinds of thing, so they are separate labels with separate constraints.
    labels = {label for _, label, _ in neo4j_loader.CONSTRAINTS}
    assert {"Fragment", "Constant"} <= labels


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
        # ``n.name`` is the Property node's key; without it the measurements
        # these tests write would accumulate in the graph between runs.
        s.run(
            "MATCH (n) WHERE n.public_id STARTS WITH $p OR n.smiles STARTS WITH $p "
            "OR n.smarts STARTS WITH $p OR n.chembl_id STARTS WITH $p "
            "OR n.name STARTS WITH $p DETACH DELETE n",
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


def test_writes_are_processed_before_a_batch_counts(driver, tiny_frames, monkeypatch):
    """A batch must not count as loaded until its result has been processed.

    ``session.run()`` can return before the implicit transaction has committed,
    and a failure on an unprocessed result is suppressed when the session
    closes, which would report a load that never happened. The loader reads the
    count the query returns, which processes the result and is what this
    tracks; before that it called ``consume()`` for the same reason.
    """
    drv, settings = driver
    processed: list[str] = []
    real_session = drv.session

    def tracking_session(*args, **kwargs):
        session = real_session(*args, **kwargs)
        real_run = session.run

        def run(query, *a, **kw):
            result = real_run(query, *a, **kw)
            real_single = result.single

            def single(*sa, **skw):
                processed.append(query)
                return real_single(*sa, **skw)

            result.single = single
            return result

        session.run = run
        return session

    monkeypatch.setattr(drv, "session", tracking_session)
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    assert any("MERGE (n:Compound" in q for q in processed)
    assert any("MERGE (a)-[r:MMP_RULE_ENVIRONMENT" in q for q in processed)
    # and every write it processed asked the server for its own count
    assert all("RETURN count(" in q for q in processed)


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


def test_a_parent_row_with_a_missing_endpoint_is_refused_not_dropped(driver):
    """Why the export filters roots and unused parents itself.

    ``edge_query`` MATCHes both endpoints before the MERGE, so a row naming an
    environment that is not a node writes nothing. It used to raise nothing
    either and still be counted as sent, which is why the loader's own number
    was not evidence that the hierarchy was complete. It now raises, so the
    number is evidence: this is the behaviour that changed, and the scenario is
    the one this test has always covered.

    No node is invented for the absent endpoint either way, and the rows that
    did land stay -- the refusal is not a rollback.
    """
    drv, settings = driver
    _, _, leaf = HIERARCHY
    absent = f"{PREFIX}env-not-a-node"

    frames = _hierarchy_frames(
        extra_parent_rows=[{"start_id": leaf, "end_id": absent}]
    )
    with pytest.raises(neo4j_loader.RowsNotWritten) as excinfo:
        neo4j_loader.load_frames(frames, settings, driver=drv)

    assert excinfo.value.expected == 3
    assert excinfo.value.written == 2
    assert "HAS_PARENT_ENVIRONMENT" in str(excinfo.value)

    with drv.session(database=settings.neo4j_database) as s:
        written = s.run(
            "MATCH (a:Environment)-[r:HAS_PARENT_ENVIRONMENT]->() "
            "WHERE a.smarts STARTS WITH $p RETURN count(r) AS c", p=PREFIX
        ).single()["c"]
        created = s.run(
            "MATCH (e:Environment {smarts: $s}) RETURN count(e) AS c", s=absent
        ).single()["c"]

    assert written == 2                                 # the rows that matched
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


#: The graph as the loader left it before the ordering convention existed: one
#: relationship per *ordered* pair, in mmpdb's own order, with no
#: ``context_count``. ``p2 -> p1`` and ``p3 -> p1`` are both stored against the
#: convention, the first as one half of a reciprocal pair and the second on its
#: own, and the two compounds of the reciprocal pair were measured in different
#: documents so that the union can be checked.
_SEED_A_LEGACY_GRAPH = """
MERGE (a:Compound {public_id: $p1})
MERGE (b:Compound {public_id: $p2})
MERGE (c:Compound {public_id: $p3})
MERGE (a)-[r1:IS_MMP_OF]->(b) SET r1.documents = [$doc_a]
MERGE (b)-[r2:IS_MMP_OF]->(a) SET r2.documents = [$doc_b]
MERGE (c)-[r3:IS_MMP_OF]->(a) SET r3.documents = [$doc_a]
"""


def test_reloading_a_graph_from_before_the_convention_adds_no_second_edge(
    driver, pair_mmpdb
):
    """The upgrade path. ``MERGE`` matches a directed pattern, so a pair the
    graph already holds the other way round is not found and a second
    relationship is created beside it: four relationships for two partners, the
    stale ones with no ``context_count``, and the documented undirected lookup
    returning each partner twice. The load normalises the direction first.

    Loaded twice, because the second load is the one that would find the
    relationships the first left behind.
    """
    drv, settings = driver
    p1, p2, p3 = _PAIR_COMPOUNDS

    with drv.session(database=settings.neo4j_database) as s:
        s.run(_SEED_A_LEGACY_GRAPH, p1=p1, p2=p2, p3=p3,
              doc_a=DOC_A, doc_b=DOC_B).consume()
        seeded = s.run(
            "MATCH (c:Compound {public_id: $id})-[r:IS_MMP_OF]-(x) "
            "RETURN count(r) AS n", id=p1,
        ).single()["n"]
    assert seeded == 3, "the legacy graph has to hold three ordered pairs"

    built = pair_mmpdb(_PAIR_COMPOUNDS, _PAIR_ROWS)
    _load_pair_export(drv, settings, built)
    _load_pair_export(drv, settings, built)

    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH (c:Compound {public_id: $id})-[r:IS_MMP_OF]-(x:Compound) "
            "RETURN count(r) AS relationships, "
            "count(DISTINCT x) AS partners", id=p1,
        ).single()
        edges = {
            tuple(sorted((r["a"], r["b"]))): (r["context_count"], sorted(r["documents"]))
            for r in s.run(
                "MATCH (a:Compound)-[r:IS_MMP_OF]->(b:Compound) "
                "WHERE a.public_id STARTS WITH $p "
                "RETURN a.public_id AS a, b.public_id AS b, "
                # coalesce so that a stale relationship, which carries neither
                # property, still reads and the assertions below are what
                # reports the failure rather than a TypeError here.
                "r.context_count AS context_count, "
                "coalesce(r.documents, []) AS documents",
                p=PREFIX)
        }

    # Multiplicity: two partners, one relationship each, not four.
    assert row["relationships"] == 2
    assert row["partners"] == 2
    # Counts: the stale relationships were folded in, not left beside the new
    # ones, so each pair carries the count its pair rows give it.
    assert edges == {
        tuple(sorted((p1, p2))): (2, sorted([DOC_A, DOC_B])),
        tuple(sorted((p1, p3))): (1, [DOC_A]),
    }



def test_normalise_pair_direction_is_idempotent(driver):
    """A graph already on the convention is not rewritten."""
    drv, settings = driver
    p1, p2, p3 = _PAIR_COMPOUNDS

    with drv.session(database=settings.neo4j_database) as s:
        s.run(_SEED_A_LEGACY_GRAPH, p1=p1, p2=p2, p3=p3,
              doc_a=DOC_A, doc_b=DOC_B).consume()

    pairs = pd.DataFrame([{"start_id": p1, "end_id": p2},
                          {"start_id": p1, "end_id": p3}])
    assert neo4j_loader.normalise_pair_direction(drv, pairs, settings) == 2
    assert neo4j_loader.normalise_pair_direction(drv, pairs, settings) == 0

    with drv.session(database=settings.neo4j_database) as s:
        wrong_way = s.run(
            "MATCH (a:Compound)-[r:IS_MMP_OF]->(b:Compound) "
            "WHERE a.public_id STARTS WITH $p AND a.public_id > b.public_id "
            "RETURN count(r) AS c", p=PREFIX,
        ).single()["c"]
    assert wrong_way == 0



def test_normalising_keeps_properties_it_does_not_know_about(driver):
    """Nothing anyone added to a relationship is lost when it is moved."""
    drv, settings = driver
    p1, p2 = _PAIR_COMPOUNDS[:2]

    with drv.session(database=settings.neo4j_database) as s:
        s.run(
            "MERGE (a:Compound {public_id: $p1}) MERGE (b:Compound {public_id: $p2}) "
            "MERGE (b)-[r:IS_MMP_OF]->(a) SET r.documents = [$doc], r.annotation = 'keep'",
            p1=p1, p2=p2, doc=DOC_A,
        ).consume()

    neo4j_loader.normalise_pair_direction(
        drv, pd.DataFrame([{"start_id": p1, "end_id": p2}]), settings
    )

    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH (a:Compound {public_id: $p1})-[r:IS_MMP_OF]->(b:Compound {public_id: $p2}) "
            "RETURN r.annotation AS annotation, r.documents AS documents",
            p1=p1, p2=p2,
        ).single()
    assert row["annotation"] == "keep"
    assert row["documents"] == [DOC_A]



def test_an_unrelated_reverse_pair_is_left_alone(driver, pair_mmpdb):
    """The migration touches no pair the load does not write.

    It used to ``MATCH`` every reversed pair in the database, which meant that
    running the suite -- or any load at all -- rewrote and deleted
    relationships belonging to data it had nothing to do with, and the fixture's
    prefix-scoped teardown could not put them back.
    """
    drv, settings = driver
    outsider_a, outsider_b = f"{PREFIX}zz-outsider-b", f"{PREFIX}zz-outsider-a"

    with drv.session(database=settings.neo4j_database) as s:
        # Stored the wrong way round (…-b -> …-a) and in no incoming frame.
        s.run(
            "MERGE (a:Compound {public_id: $a}) MERGE (b:Compound {public_id: $b}) "
            "MERGE (a)-[r:IS_MMP_OF]->(b) SET r.documents = [$doc], r.annotation = 'untouched'",
            a=outsider_a, b=outsider_b, doc=DOC_A,
        ).consume()

    _load_pair_export(drv, settings, pair_mmpdb(_PAIR_COMPOUNDS, _PAIR_ROWS))

    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH (a:Compound {public_id: $a})-[r:IS_MMP_OF]->(b:Compound {public_id: $b}) "
            "RETURN r.annotation AS annotation, r.documents AS documents",
            a=outsider_a, b=outsider_b,
        ).single()
        total = s.run(
            "MATCH (a:Compound {public_id: $a})-[r:IS_MMP_OF]-(:Compound) "
            "RETURN count(r) AS c", a=outsider_a,
        ).single()["c"]

    assert row is not None, "the unrelated relationship was rewritten or deleted"
    assert row["annotation"] == "untouched"
    assert row["documents"] == [DOC_A]
    assert total == 1



def test_a_load_with_no_pair_rows_touches_no_pair(driver, pair_mmpdb):
    """The guard used to read the spec, which names the pair relationship
    whatever the export holds, so a load with no pair rows still rewrote the
    graph's pairs. It now reads the frame."""
    drv, settings = driver
    p1, p2, p3 = _PAIR_COMPOUNDS

    with drv.session(database=settings.neo4j_database) as s:
        s.run(_SEED_A_LEGACY_GRAPH, p1=p1, p2=p2, p3=p3,
              doc_a=DOC_A, doc_b=DOC_B).consume()

    # The default spec, which names IS_MMP_OF, but nothing to load for it:
    # once with the frame absent, once with it present and empty.
    for frames in ({}, {"get_compound_compound_edges": pd.DataFrame()}):
        written = neo4j_loader.load_frames(frames, settings, driver=drv)
        assert written["get_compound_compound_edges"] == 0

    with drv.session(database=settings.neo4j_database) as s:
        stored = sorted(
            (r["a"], r["b"]) for r in s.run(
                "MATCH (a:Compound)-[r:IS_MMP_OF]->(b:Compound) "
                "WHERE a.public_id STARTS WITH $p "
                "RETURN a.public_id AS a, b.public_id AS b", p=PREFIX)
        )
    # Exactly as seeded: three ordered pairs, mmpdb's order, untouched.
    assert stored == sorted([(p1, p2), (p2, p1), (p3, p1)])



def test_replaying_a_legacy_export_creates_no_duplicate(driver):
    """A frame from an export older than this release holds mmpdb's order.

    Passed to the directed ``MERGE`` unchanged those rows recreate the very
    pair of relationships this release collapses -- on the second load even for
    a reverse-only row, the first load having written it the stale way round.
    The loader canonicalises what it is given, so it cannot.
    """
    drv, settings = driver
    p1, p2, p3 = _PAIR_COMPOUNDS
    spec = tuple(
        item for item in neo4j_loader.GRAPH_SPEC
        if item["query"] in ("get_compound_nodes", "get_compound_compound_edges")
    )
    legacy = {
        "get_compound_nodes": pd.DataFrame(
            [{"public_id": c} for c in _PAIR_COMPOUNDS]),
        # What the previous query emitted for _PAIR_ROWS: both directions of
        # the p1/p2 pair, and the p3/p1 pair the wrong way round.
        "get_compound_compound_edges": pd.DataFrame([
            {"start_id": p1, "end_id": p2, "documents": [DOC_A]},
            {"start_id": p2, "end_id": p1, "documents": [DOC_B]},
            {"start_id": p3, "end_id": p1, "documents": [DOC_A]},
        ]),
    }

    neo4j_loader.load_frames(legacy, settings, driver=drv, spec=spec)
    neo4j_loader.load_frames(legacy, settings, driver=drv, spec=spec)

    with drv.session(database=settings.neo4j_database) as s:
        edges = {
            tuple(sorted((r["a"], r["b"]))): sorted(r["documents"])
            for r in s.run(
                "MATCH (a:Compound)-[r:IS_MMP_OF]->(b:Compound) "
                "WHERE a.public_id STARTS WITH $p "
                "RETURN a.public_id AS a, b.public_id AS b, "
                "coalesce(r.documents, []) AS documents", p=PREFIX)
        }
        relationships = s.run(
            "MATCH (:Compound)-[r:IS_MMP_OF]->(:Compound) "
            "WHERE startNode(r).public_id STARTS WITH $p RETURN count(r) AS c", p=PREFIX,
        ).single()["c"]

    assert relationships == 2
    assert edges == {
        tuple(sorted((p1, p2))): sorted([DOC_A, DOC_B]),
        tuple(sorted((p1, p3))): [DOC_A],
    }



def test_a_reciprocal_property_conflict_is_refused_not_resolved(driver):
    """Folding two relationships into one cannot keep two values of a property.

    ``SET c += properties(r)`` would overwrite the surviving value and
    ``DELETE`` would then destroy the evidence, so the load stops instead, with
    nothing written and both values still in the graph.
    """
    drv, settings = driver
    p1, p2 = _PAIR_COMPOUNDS[:2]

    with drv.session(database=settings.neo4j_database) as s:
        s.run(
            "MERGE (a:Compound {public_id: $p1}) MERGE (b:Compound {public_id: $p2}) "
            "MERGE (a)-[live:IS_MMP_OF]->(b) SET live.annotation = 'reviewed' "
            "MERGE (b)-[stale:IS_MMP_OF]->(a) SET stale.annotation = 'pending'",
            p1=p1, p2=p2,
        ).consume()

    frame = pd.DataFrame([{"start_id": p1, "end_id": p2, "context_count": 2}])
    with pytest.raises(neo4j_loader.ConflictingPairProperties) as excinfo:
        neo4j_loader.normalise_pair_direction(drv, frame, settings)

    message = str(excinfo.value)
    assert "annotation" in message
    assert "reviewed" in message and "pending" in message
    # Called directly, so this cannot promise the whole graph is untouched:
    # only load_frames, which checks before its own first write, says that.
    assert "No IS_MMP_OF has been migrated" in message

    with drv.session(database=settings.neo4j_database) as s:
        annotations = sorted(
            r["annotation"] for r in s.run(
                "MATCH (a:Compound)-[r:IS_MMP_OF]->(b:Compound) "
                "WHERE a.public_id STARTS WITH $p AND r.annotation IS NOT NULL "
                "RETURN r.annotation AS annotation", p=PREFIX)
        )
    # Both relationships, both values, nothing merged and nothing deleted.
    assert annotations == ["pending", "reviewed"]



# ------------------------------------------- canonicalising an input frame
def test_canonical_pair_frame_orders_and_groups():
    """A legacy frame's two directions become one row, documents unioned."""
    frame = pd.DataFrame([
        {"start_id": "9", "end_id": "10", "documents": ["A"]},
        {"start_id": "10", "end_id": "9", "documents": ["B"]},
        {"start_id": "9", "end_id": "100", "documents": ["A"]},
    ])
    out = neo4j_loader.canonical_pair_frame(frame)
    rows = {
        (r.start_id, r.end_id): sorted(r.documents)
        for r in out.itertuples(index=False)
    }
    assert rows == {("10", "9"): ["A", "B"], ("100", "9"): ["A"]}



def test_canonical_pair_frame_leaves_a_canonical_frame_alone():
    frame = pd.DataFrame([
        {"start_id": "10", "end_id": "9", "context_count": 3},
        {"start_id": "100", "end_id": "9", "context_count": 2},
    ])
    out = neo4j_loader.canonical_pair_frame(frame)
    assert out.equals(frame)



def test_canonical_pair_frame_does_not_invent_a_missing_count():
    """Summing a group where only some rows have a count would read the rest
    as zero, which is a count the graph never recorded."""
    frame = pd.DataFrame([
        {"start_id": "9", "end_id": "10", "context_count": 3.0},
        {"start_id": "10", "end_id": "9", "context_count": None},
    ])
    out = neo4j_loader.canonical_pair_frame(frame)
    assert len(out) == 1
    assert pd.isna(out.iloc[0]["context_count"])

    both = pd.DataFrame([
        {"start_id": "9", "end_id": "10", "context_count": 3.0},
        {"start_id": "10", "end_id": "9", "context_count": 2.0},
    ])
    assert neo4j_loader.canonical_pair_frame(both).iloc[0]["context_count"] == 5.0



# ------------------------------- nothing is written before a refusal (round 3)
def test_a_conflict_in_a_later_batch_leaves_the_earlier_ones_where_they_were(
    driver,
):
    """Checking a batch and then migrating it committed the batches before a
    conflict, because each ``session.run`` is its own auto-commit transaction.

    One reversible pair and one conflicting pair, a batch size of one, so the
    first pair is migrated before the second is checked unless every batch is
    read first.
    """
    drv, settings = driver
    settings = settings.model_copy(update={"batch_size": 1})
    p1, p2, p3 = _PAIR_COMPOUNDS
    p4 = f"{PREFIX}p4"

    with drv.session(database=settings.neo4j_database) as s:
        s.run(
            "MERGE (a:Compound {public_id: $p1}) MERGE (b:Compound {public_id: $p2}) "
            "MERGE (c:Compound {public_id: $p3}) MERGE (d:Compound {public_id: $p4}) "
            # reversible, no conflict: the one that used to be committed early
            "MERGE (b)-[first:IS_MMP_OF]->(a) SET first.annotation = 'first-pair' "
            # reciprocal, conflicting
            "MERGE (c)-[live:IS_MMP_OF]->(d) SET live.annotation = 'reviewed' "
            "MERGE (d)-[stale:IS_MMP_OF]->(c) SET stale.annotation = 'pending'",
            p1=p1, p2=p2, p3=p3, p4=p4,
        ).consume()

    def stored():
        with drv.session(database=settings.neo4j_database) as s:
            return sorted(
                (r["s"], r["e"], r["a"]) for r in s.run(
                    "MATCH (x:Compound)-[r:IS_MMP_OF]->(y:Compound) "
                    "WHERE x.public_id STARTS WITH $p "
                    "RETURN x.public_id AS s, y.public_id AS e, "
                    "r.annotation AS a", p=PREFIX)
            )

    before = stored()
    frame = pd.DataFrame([
        {"start_id": p1, "end_id": p2, "context_count": 1},
        {"start_id": p3, "end_id": p4, "context_count": 1},
    ])
    with pytest.raises(neo4j_loader.ConflictingPairProperties):
        neo4j_loader.normalise_pair_direction(drv, frame, settings)

    # Not merely "the conflicting pair survived": the reversible pair is still
    # the way round it was stored, so the refusal wrote nothing at all.
    assert stored() == before
    assert (p2, p1, "first-pair") in before



def test_a_refused_load_writes_no_nodes(driver):
    """``load_frames`` wrote nodes before it reached the pair check, so a load
    that was going to be refused had already changed the graph."""
    drv, settings = driver
    p1, p2 = _PAIR_COMPOUNDS[:2]

    with drv.session(database=settings.neo4j_database) as s:
        s.run(
            "MERGE (a:Compound {public_id: $p1}) SET a.smiles = 'before' "
            "MERGE (b:Compound {public_id: $p2}) SET b.smiles = 'before' "
            "MERGE (a)-[live:IS_MMP_OF]->(b) SET live.annotation = 'reviewed' "
            "MERGE (b)-[stale:IS_MMP_OF]->(a) SET stale.annotation = 'pending'",
            p1=p1, p2=p2,
        ).consume()

    frames = {
        "get_compound_nodes": pd.DataFrame([
            {"public_id": p1, "smiles": "after"},
            {"public_id": p2, "smiles": "after"},
        ]),
        "get_compound_compound_edges": pd.DataFrame([
            {"start_id": p1, "end_id": p2, "context_count": 2},
        ]),
    }
    with pytest.raises(neo4j_loader.ConflictingPairProperties):
        neo4j_loader.load_frames(frames, settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        smiles = sorted(
            r["s"] for r in s.run(
                "MATCH (n:Compound) WHERE n.public_id STARTS WITH $p "
                "AND n.smiles IS NOT NULL RETURN n.smiles AS s", p=PREFIX)
        )
    assert smiles == ["before", "before"], (
        "the load updated nodes before refusing the pair frame"
    )



def test_conflicting_incoming_rows_are_refused_not_turned_into_a_deletion(driver):
    """Two rows for one pair that disagree used to fold to ``None``, which the
    write that follows turns into ``SET r.annotation = null`` -- a deletion of
    whatever the graph held, with no reciprocal relationship in the graph for
    the other check to find."""
    drv, settings = driver
    p1, p2 = _PAIR_COMPOUNDS[:2]

    with drv.session(database=settings.neo4j_database) as s:
        s.run(
            "MERGE (a:Compound {public_id: $p1}) MERGE (b:Compound {public_id: $p2}) "
            "MERGE (a)-[r:IS_MMP_OF]->(b) SET r.annotation = 'reviewed'",
            p1=p1, p2=p2,
        ).consume()

    frames = {
        "get_compound_compound_edges": pd.DataFrame([
            {"start_id": p1, "end_id": p2, "annotation": "pending"},
            {"start_id": p2, "end_id": p1, "annotation": "superseded"},
        ]),
    }
    with pytest.raises(neo4j_loader.ConflictingPairProperties) as excinfo:
        neo4j_loader.load_frames(frames, settings, driver=drv)

    message = str(excinfo.value)
    assert "annotation" in message
    assert "pending" in message and "superseded" in message
    assert f"{p1}/{p2}" in message

    with drv.session(database=settings.neo4j_database) as s:
        annotations = [
            r["a"] for r in s.run(
                "MATCH (a:Compound)-[r:IS_MMP_OF]->(b:Compound) "
                "WHERE a.public_id STARTS WITH $p "
                "RETURN r.annotation AS a", p=PREFIX)
        ]
    assert annotations == ["reviewed"], "the stored annotation was removed"



def test_a_csv_round_trip_is_refused_rather_than_emptying_documents(tmp_path):
    """``to_csv`` writes a list's repr and ``read_csv`` gives back the text, so
    the union saw no documents and wrote an empty list over the provenance."""
    path = tmp_path / "pairs.csv"
    pd.DataFrame([
        {"start_id": "9", "end_id": "10", "documents": ["A"]},
        {"start_id": "10", "end_id": "9", "documents": ["B"]},
        {"start_id": "9", "end_id": "100", "documents": ["C"]},
    ]).to_csv(path, index=False)
    frame = pd.read_csv(path, dtype=str)
    assert frame.iloc[0]["documents"] == "['A']"

    with pytest.raises(neo4j_loader.UnreadableListProperty) as excinfo:
        neo4j_loader.canonical_pair_frame(frame)
    message = str(excinfo.value)
    assert "documents" in message
    assert "literal_eval" in message

    # Converted, it loads, and the documents are unioned rather than emptied.
    import ast
    frame["documents"] = frame["documents"].map(ast.literal_eval)
    out = neo4j_loader.canonical_pair_frame(frame)
    rows = {
        (r.start_id, r.end_id): sorted(r.documents)
        for r in out.itertuples(index=False)
    }
    assert rows == {("10", "9"): ["A", "B"], ("100", "9"): ["C"]}



def test_a_single_row_csv_is_refused_too(tmp_path):
    """The early return for a frame with no duplicate pairs skipped the fold
    entirely, so the string reached Cypher untouched."""
    path = tmp_path / "one.csv"
    pd.DataFrame([{"start_id": "9", "end_id": "10", "documents": ["A"]}]).to_csv(
        path, index=False
    )
    with pytest.raises(neo4j_loader.UnreadableListProperty):
        neo4j_loader.canonical_pair_frame(pd.read_csv(path, dtype=str))



# ---------------------------- values a CSV replay mistypes or drops (round 4)
def test_a_csv_context_count_is_summed_and_not_concatenated(tmp_path):
    """Read with ``dtype=str`` the counts are text, and ``sum()`` on text
    concatenates: 2 and 3 gave ``'23'`` rather than 5."""
    path = tmp_path / "counts.csv"
    pd.DataFrame([
        {"start_id": "9", "end_id": "10", "documents": ["A"], "context_count": 2},
        {"start_id": "10", "end_id": "9", "documents": ["B"], "context_count": 3},
        {"start_id": "9", "end_id": "100", "documents": ["C"], "context_count": 7},
    ]).to_csv(path, index=False)
    frame = pd.read_csv(path, dtype=str)
    frame["documents"] = frame["documents"].map(ast.literal_eval)

    out = neo4j_loader.canonical_pair_frame(frame)
    counts = {
        (r.start_id, r.end_id): r.context_count
        for r in out.itertuples(index=False)
    }
    assert counts == {("10", "9"): 5, ("100", "9"): 7}
    # Numeric, not text: every documented query compares and aggregates on it.
    assert pd.api.types.is_integer_dtype(out["context_count"])



def test_a_single_csv_row_does_not_reach_the_graph_as_text(tmp_path):
    """One row skips the fold, so the string went to Neo4j untouched and the
    property was stored as text."""
    path = tmp_path / "one.csv"
    pd.DataFrame([
        {"start_id": "9", "end_id": "10", "context_count": 2},
    ]).to_csv(path, index=False)

    out = neo4j_loader.canonical_pair_frame(pd.read_csv(path, dtype=str))
    assert pd.api.types.is_integer_dtype(out["context_count"])
    batch = next(iter(neo4j_loader._batches(out, 10)))
    assert batch[0]["context_count"] == 2



def test_a_count_that_is_not_a_number_is_refused(tmp_path):
    frame = pd.DataFrame([{"start_id": "9", "end_id": "10", "context_count": "many"}])
    with pytest.raises(neo4j_loader.UnreadableContextCount) as excinfo:
        neo4j_loader.canonical_pair_frame(frame)
    assert "context_count" in str(excinfo.value)
    assert "many" in str(excinfo.value)



def test_a_native_frame_keeps_its_counts_untouched():
    """The conversion must not disturb the frame the export actually produces."""
    frame = pd.DataFrame([
        {"start_id": "10", "end_id": "9", "context_count": 3},
        {"start_id": "100", "end_id": "9", "context_count": 2},
    ])
    assert neo4j_loader.canonical_pair_frame(frame).equals(frame)



@pytest.mark.parametrize(
    ("value", "because"),
    [
        (1.5, "not a whole number"),
        (-1.0, "negative"),
        (float("inf"), "not a finite number"),
        (True, "true or false"),
        ("1.5", "not a whole number"),
        ("many", "not a number"),
    ],
)
def test_a_count_that_cannot_be_a_count_is_refused(value, because):
    """The numeric path accepted anything numeric, so 1.5 and 2.0 summed to 3.5
    and -1.0 went through unchanged; a bool converted to 1; and the string
    '1.5' reached astype('Int64') and raised a bare TypeError about casting
    rather than saying what was wrong with the data."""
    frame = pd.DataFrame([{"start_id": "9", "end_id": "10", "context_count": value}])
    with pytest.raises(neo4j_loader.UnreadableContextCount) as excinfo:
        neo4j_loader.canonical_pair_frame(frame)
    assert because in str(excinfo.value)



def test_fractional_counts_are_refused_before_they_are_summed():
    """1.5 and 2.0 on a reciprocal pair gave 3.5 in the write batch."""
    frame = pd.DataFrame([
        {"start_id": "9", "end_id": "10", "context_count": 1.5},
        {"start_id": "10", "end_id": "9", "context_count": 2.0},
    ])
    with pytest.raises(neo4j_loader.UnreadableContextCount):
        neo4j_loader.canonical_pair_frame(frame)



def test_whole_counts_given_as_floats_are_accepted():
    """Refusing a fraction must not refuse a count that is merely float-typed:
    a frame with any missing count is float64, not int64."""
    frame = pd.DataFrame([
        {"start_id": "9", "end_id": "10", "context_count": 2.0},
        {"start_id": "10", "end_id": "9", "context_count": 3.0},
    ])
    out = neo4j_loader.canonical_pair_frame(frame)
    assert out.iloc[0]["context_count"] == 5
    assert pd.api.types.is_integer_dtype(out["context_count"])



def test_an_empty_count_cell_is_an_absence_not_a_bad_value():
    """A CSV writes a missing count as an empty cell, which is not invalid."""
    frame = pd.DataFrame([{"start_id": "9", "end_id": "10", "context_count": ""}])
    batch = next(iter(neo4j_loader._batches(
        neo4j_loader.canonical_pair_frame(frame), 10)))
    assert batch[0]["context_count"] is None



def test_the_offending_cell_is_found_by_position_not_by_label():
    """``idxmax`` returns the index label: on a frame indexed ['x','y','z'] it
    gave 'z', and ``int('z')`` raised ValueError instead of the real error."""
    frame = pd.DataFrame(
        [
            {"start_id": "9", "end_id": "10", "context_count": 1},
            {"start_id": "9", "end_id": "11", "context_count": 2},
            {"start_id": "9", "end_id": "12", "context_count": "many"},
        ],
        index=["x", "y", "z"],
    )
    with pytest.raises(neo4j_loader.UnreadableContextCount) as excinfo:
        neo4j_loader.canonical_pair_frame(frame)
    assert "at row 2" in str(excinfo.value)



def test_a_repeated_index_names_one_cell_not_several():
    """Looking a label up on the repeated index ``concat`` produces returned
    every matching cell and printed them all as "the" value."""
    frame = pd.concat([
        pd.DataFrame([{"start_id": "9", "end_id": "10", "context_count": "many"}]),
        pd.DataFrame([{"start_id": "9", "end_id": "11", "context_count": "nope"}]),
    ])
    with pytest.raises(neo4j_loader.UnreadableContextCount) as excinfo:
        neo4j_loader.canonical_pair_frame(frame)
    message = str(excinfo.value)
    assert "'many'" in message
    assert "nope" not in message
    assert "of 2 such" in message


#: A per-run numeric id namespace for the CSV-replay test below. That test needs
#: integer ``Compound`` keys -- which a default ``pd.read_csv`` of an export
#: produces, and which this change exists to keep working -- so it must not
#: assume that an integer-keyed compound belongs to it. Ten digits put these well
#: above any ChEMBL molregno and the random component keeps concurrent runs
#: apart, but the test still checks before it writes and refuses to touch
#: anything that is already there.
_NUMERIC_BASE = 9_000_000_000 + (uuid.uuid4().int % 1_000_000) * 1_000


def test_a_numeric_csv_replay_keeps_the_node_and_pair_keys_in_step(driver, tmp_path):
    """Replaying both exports with a default ``pd.read_csv`` gives integer ids in
    the node frame *and* the pair frame. Ordering the pair endpoints by casting
    them to text retyped only those two columns, so the directed MATCH looked up
    ``'10'`` against a node stored as ``10`` and found nothing: no relationship
    was written, and the load still reported every row as sent, because
    ``load_frames`` counts the rows it submits.

    Every node this test writes carries a marker property unique to the run, and
    nothing is removed unless it carries that marker, so a graph that already
    holds integer-keyed compounds -- the very state this test reproduces -- keeps
    them. The bystander below is the check on that.
    """
    drv, settings = driver
    marker = f"{PREFIX}{uuid.uuid4().hex}"
    a, b, c = _NUMERIC_BASE + 9, _NUMERIC_BASE + 10, _NUMERIC_BASE + 100
    near, far = _NUMERIC_BASE + 500, _NUMERIC_BASE + 501
    mine = [a, b, c, near, far]

    def session():
        return drv.session(database=settings.neo4j_database)

    with session() as s:
        taken = s.run(
            "MATCH (n:Compound) WHERE n.public_id IN $ids RETURN count(n) AS n", ids=mine,
        ).single()["n"]
    assert taken == 0, (
        f"{taken} of this run's numeric ids are already in the graph; refusing to "
        "touch them. Re-run to draw a different namespace."
    )

    try:
        # A bystander: an integer-keyed compound with a relationship of its own,
        # of exactly the kind a previous default CSV replay would have left.
        # CREATE, not MERGE, so the uniqueness constraint aborts on a collision
        # rather than adopting someone else's node.
        with session() as s:
            s.run(
                "CREATE (x:Compound {public_id: $near, marker: $m}) "
                "CREATE (y:Compound {public_id: $far, marker: $m}) "
                "CREATE (x)-[:IS_MMP_OF {marker: $m}]->(y)",
                near=near, far=far, m=marker,
            ).consume()

        pd.DataFrame([{"public_id": a, "smiles": "C", "marker": marker},
                      {"public_id": b, "smiles": "CC", "marker": marker},
                      {"public_id": c, "smiles": "CCC", "marker": marker}]).to_csv(
                          tmp_path / "n.csv", index=False)
        pd.DataFrame([{"start_id": b, "end_id": a, "context_count": 3},
                      {"start_id": c, "end_id": a, "context_count": 2}]).to_csv(
                          tmp_path / "p.csv", index=False)

        nodes = pd.read_csv(tmp_path / "n.csv")
        pairs = pd.read_csv(tmp_path / "p.csv")
        assert nodes["public_id"].dtype == "int64"      # the premise of the test
        assert pairs["start_id"].dtype == "int64"

        spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                     if i["query"] in ("get_compound_nodes",
                                       "get_compound_compound_edges"))
        neo4j_loader.load_frames(
            {"get_compound_nodes": nodes, "get_compound_compound_edges": pairs},
            settings, driver=drv, spec=spec,
        )

        with session() as s:
            written = s.run(
                "MATCH (x:Compound)-[r:IS_MMP_OF]->(y:Compound) "
                "WHERE x.public_id IN $ids AND y.public_id IN $ids "
                "RETURN count(r) AS n", ids=[a, b, c],
            ).single()["n"]
            survived = s.run(
                "MATCH (x:Compound {public_id: $near})-[r:IS_MMP_OF]->"
                "(y:Compound {public_id: $far}) RETURN count(r) AS n",
                near=near, far=far,
            ).single()["n"]

        assert written == len(pairs), (
            f"{written} of {len(pairs)} pairs reached the graph; the node keys and "
            "the pair endpoints are not the same type"
        )
        assert survived == 1, "the load disturbed an unrelated integer-keyed compound"
    finally:
        with session() as s:
            # Only what this run marked. An integer-keyed compound that was
            # already here carries no marker and is left alone.
            s.run(
                "MATCH (n:Compound) WHERE n.public_id IN $ids AND n.marker = $m "
                "DETACH DELETE n", ids=mine, m=marker,
            ).consume()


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


def test_the_counting_query_counts_input_positions():
    """The generated query carries its own ``RETURN``, so the loader never has
    to assume that a row it sent became a row the server wrote -- and it counts
    input positions, not bindings, so a duplicate cannot stand in for a row that
    did not land."""
    for query, variable in (
        (neo4j_loader.edge_query(
            "IS_MMP_OF", "Compound", "Compound", ["start_id", "end_id"], []), "r"),
        (neo4j_loader.node_query(
            "Compound", "public_id", ["public_id", "smiles"]), "n"),
    ):
        counting = neo4j_loader._counting_query(query, variable)
        assert counting.startswith(
            "UNWIND range(0, size($rows) - 1) AS input_index\n"
            "WITH input_index, $rows[input_index] AS row\n"
        )
        assert counting.endswith("RETURN count(DISTINCT input_index) AS written")
        # the body is the query itself, only its opening clause replaced
        assert query.split("\n", 1)[1] in counting
        # the bound variable is not what gets counted
        assert f"count({variable})" not in counting


def test_a_load_whose_endpoints_are_missing_is_not_reported_as_written(driver):
    """``load_frames`` counted the rows it submitted, so a batch whose MATCH
    found no endpoint was reported as a complete load: the defect behind "do not
    trust the loader's report". It now raises with the shortfall named.
    """
    drv, settings = driver
    frame = pd.DataFrame([
        {"start_id": f"{PREFIX}absent-1", "end_id": f"{PREFIX}absent-2",
         "context_count": 3},
    ])
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                 if i["query"] == "get_compound_compound_edges")

    with pytest.raises(neo4j_loader.RowsNotWritten) as excinfo:
        neo4j_loader.load_frames(
            {"get_compound_compound_edges": frame}, settings, driver=drv, spec=spec,
        )

    message = str(excinfo.value)
    assert "0 of 1 rows reached the graph" in message
    assert "IS_MMP_OF" in message
    assert excinfo.value.written == 0
    assert excinfo.value.expected == 1
    # The message points at the likely cause rather than only stating the count.
    assert "endpoint is missing" in message
    assert "start_id=" in message and "str" in message


def test_a_load_that_lands_reports_the_server_s_count(driver):
    """The happy path still reports every row, and reports it because the
    server said so rather than because the loader sent it."""
    drv, settings = driver
    a, b = f"{PREFIX}count-a", f"{PREFIX}count-b"
    nodes = pd.DataFrame([{"public_id": a, "smiles": "C", "input_smiles": "C",
                           "num_heavies": 1},
                          {"public_id": b, "smiles": "CC", "input_smiles": "CC",
                           "num_heavies": 2}])
    pairs = pd.DataFrame([{"start_id": a, "end_id": b, "context_count": 3}])
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                 if i["query"] in ("get_compound_nodes",
                                   "get_compound_compound_edges"))
    try:
        written = neo4j_loader.load_frames(
            {"get_compound_nodes": nodes, "get_compound_compound_edges": pairs},
            settings, driver=drv, spec=spec,
        )
        assert written["get_compound_nodes"] == 2
        assert written["get_compound_compound_edges"] == 1
        # Idempotent: a reload merges onto what is there and still counts it.
        again = neo4j_loader.load_frames(
            {"get_compound_nodes": nodes, "get_compound_compound_edges": pairs},
            settings, driver=drv, spec=spec,
        )
        assert again == written
    finally:
        with drv.session(database=settings.neo4j_database) as s:
            s.run("MATCH (n:Compound) WHERE n.public_id IN $ids DETACH DELETE n",
                  ids=[a, b]).consume()


def _clean_marked_compounds(drv, settings, marker):
    """Delete only the Compound nodes this run wrote, found by its marker."""
    with drv.session(database=settings.neo4j_database) as s:
        s.run("MATCH (n:Compound) WHERE n.marker = $m DETACH DELETE n",
              m=marker).consume()


def test_a_duplicate_relationship_cannot_mask_a_missing_endpoint(driver):
    """Counting bindings is not counting rows, and the difference hides a loss.

    ``MERGE`` binds an existing match the way ``MATCH`` does, so if the graph
    already holds two parallel relationships satisfying the merge key, one input
    row comes back twice. A batch of (A, B) and (A, missing) then returns 2 for
    2 inputs and the missing endpoint is invisible. Counting distinct input
    positions is what makes it visible.

    ``HAS_PARENT_ENVIRONMENT`` is the case to pin: its merge key is empty, so
    any second relationship between the same pair qualifies. Nothing in this
    loader creates one -- MERGE never does -- but ``edge_query``'s docstring
    contemplates parallel relationships, mmp_kg 0.1 loaded with the bulk
    importer, which does not de-duplicate, and a graph may predate all of it.
    """
    drv, settings = driver
    marker = f"{PREFIX}{uuid.uuid4().hex}"
    a, b = f"{marker}-parent-a", f"{marker}-parent-b"
    absent = f"{marker}-not-a-node"

    with drv.session(database=settings.neo4j_database) as s:
        s.run("MERGE (x:Environment {smarts: $a}) SET x.marker = $m "
              "MERGE (y:Environment {smarts: $b}) SET y.marker = $m",
              a=a, b=b, m=marker).consume()
        # Two parallel relationships, as the bulk importer would leave. CREATE,
        # not MERGE, because MERGE is exactly what cannot make the second.
        s.run("MATCH (x:Environment {smarts: $a}), (y:Environment {smarts: $b}) "
              "CREATE (x)-[:HAS_PARENT_ENVIRONMENT]->(y) "
              "CREATE (x)-[:HAS_PARENT_ENVIRONMENT]->(y)", a=a, b=b).consume()
        planted = s.run(
            "MATCH (:Environment {smarts: $a})-[r:HAS_PARENT_ENVIRONMENT]->"
            "(:Environment {smarts: $b}) RETURN count(r) AS c", a=a, b=b,
        ).single()["c"]
    assert planted == 2, "the premise of this test is two parallel relationships"

    frame = pd.DataFrame([
        {"start_id": a, "end_id": b},        # matches twice
        {"start_id": a, "end_id": absent},   # matches not at all
    ])
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                 if i["query"] == "get_environment_parent_edges")
    try:
        with pytest.raises(neo4j_loader.RowsNotWritten) as excinfo:
            neo4j_loader.load_frames(
                {"get_environment_parent_edges": frame}, settings, driver=drv,
                spec=spec,
            )
        # 1, not 2: the duplicate counts once and the missing row not at all.
        assert excinfo.value.written == 1
        assert excinfo.value.expected == 2
        assert "1 of 2 rows reached the graph" in str(excinfo.value)
    finally:
        with drv.session(database=settings.neo4j_database) as s:
            s.run("MATCH (n:Environment) WHERE n.marker = $m DETACH DELETE n",
                  m=marker).consume()


def test_two_identical_input_rows_each_count(driver):
    """Counting input positions, not bindings, keeps identical rows distinct.

    A batch holding the same row twice is two rows that reached the graph; the
    binding count says one, and the batch is then reported short. Shown on
    ``HAS_PARENT_ENVIRONMENT`` rather than ``IS_MMP_OF`` because the pair frame
    is deliberately folded before the write -- ``canonical_pair_frame`` groups
    duplicate rows and sums their ``context_count``, so two identical pair rows
    never reach the loader as two.
    """
    drv, settings = driver
    marker = f"{PREFIX}{uuid.uuid4().hex}"
    a, b = f"{marker}-dup-a", f"{marker}-dup-b"
    with drv.session(database=settings.neo4j_database) as s:
        s.run("MERGE (x:Environment {smarts: $a}) SET x.marker = $m "
              "MERGE (y:Environment {smarts: $b}) SET y.marker = $m",
              a=a, b=b, m=marker).consume()

    row = {"start_id": a, "end_id": b}
    frame = pd.DataFrame([row, dict(row)])
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                 if i["query"] == "get_environment_parent_edges")
    try:
        written = neo4j_loader.load_frames(
            {"get_environment_parent_edges": frame}, settings, driver=drv,
            spec=spec,
        )
        assert written["get_environment_parent_edges"] == 2
        with drv.session(database=settings.neo4j_database) as s:
            # One relationship in the graph: MERGE is idempotent. The count is
            # of input rows that reached it, not of relationships created.
            assert s.run(
                "MATCH (:Environment {smarts: $a})-[r:HAS_PARENT_ENVIRONMENT]->"
                "(:Environment {smarts: $b}) RETURN count(r) AS c", a=a, b=b,
            ).single()["c"] == 1
    finally:
        with drv.session(database=settings.neo4j_database) as s:
            s.run("MATCH (n:Environment) WHERE n.marker = $m DETACH DELETE n",
                  m=marker).consume()


def test_a_query_that_cannot_be_counted_is_refused():
    """The rewrite depends on the generated opening clause, so it checks."""
    with pytest.raises(ValueError, match="must start with"):
        neo4j_loader._counting_query("MATCH (n) RETURN n", "n")


def _measured_pair_frames(marker):
    """A Compound node frame and a MEASURED_PAIR frame sharing their keys.

    Two rows are the same compound pair in the same rule environment over
    different constants -- the collision the merge key exists to survive -- and
    one is the reverse direction of another, which MEASURED_PAIR keeps.
    """
    a, b = f"{PREFIX}mp-a", f"{PREFIX}mp-b"
    nodes = pd.DataFrame([
        {"public_id": a, "smiles": "C", "input_smiles": "C", "num_heavies": 1,
         "marker": marker},
        {"public_id": b, "smiles": "CC", "input_smiles": "CC", "num_heavies": 2,
         "marker": marker},
    ])
    def row(start, end, env, constant, radius):
        return {
            "start_id": start, "end_id": end,
            "rule_environment_key": f"[*:1]from{env}>>[*:1]to{env}|[#0;env{env}]|{radius}",
            "constant": constant,
            "rule_smiles": f"[*:1]from{env}>>[*:1]to{env}",
            "environment_smarts": f"[#0;env{env}]",
            "environment_pseudosmiles": f"[*:1](~env{env})",
            "radius": radius,
        }
    pairs = pd.DataFrame([
        row(a, b, 1, "[*:1]const1", 0),
        row(a, b, 1, "[*:1]const2", 0),   # same environment, other constant
        row(a, b, 2, "[*:1]const1", 3),   # a different radius
        row(b, a, 1, "[*:1]const1", 0),   # the reverse direction
    ])
    return a, b, nodes, pairs


def _load_measured_pairs(drv, settings, nodes, pairs):
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                 if i["query"] in ("get_compound_nodes",
                                   "get_compound_measured_pair_edges"))
    return neo4j_loader.load_frames(
        {"get_compound_nodes": nodes,
         "get_compound_measured_pair_edges": pairs},
        settings, driver=drv, spec=spec,
    )


def test_measured_pair_index_lookup_preserves_document_sets_and_replay(driver):
    """Structural facts accumulate documents, deltas remain per document set."""
    drv, settings = driver
    a, b = TEST_COMPOUNDS
    _, _, _, pairs = _measured_pair_frames(PREFIX)
    for doc, delta in [(DOC_A, -1.0), (DOC_B, 0.5), (DOC_A, -1.0)]:
        frames = _delta_frames([doc], [(DELTA_PROPERTY, delta)])
        frames[mmpdb_utils.MEASURED_PAIR_QUERY] = pairs.iloc[:1].assign(
            start_id=a, end_id=b, documents=[[doc]]
        )
        neo4j_loader.load_frames(frames, settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as session:
        rows = session.run(
            "MATCH (:Compound {public_id: $a})-[r:MEASURED_PAIR]->"
            "(:Compound {public_id: $b}) RETURN r.documents AS docs", a=a, b=b,
        )
        assert [row["docs"] for row in rows] == [[DOC_A, DOC_B]]
    assert _delta_rows(drv, settings) == [
        (DOC_A, DELTA_PROPERTY, -1.0), (DOC_B, DELTA_PROPERTY, 0.5),
    ]


def test_measured_pair_seeks_the_index_only_for_unique_rows(driver, monkeypatch):
    """Check the actual loader choice and the Neo4j plan for that query."""
    drv, settings = driver
    _, _, nodes, pairs = _measured_pair_frames(PREFIX)
    queries = []
    original = neo4j_loader.edge_query

    def capture(*args, **kwargs):
        query = original(*args, **kwargs)
        queries.append(query)
        return query

    monkeypatch.setattr(neo4j_loader, "edge_query", capture)
    _load_measured_pairs(drv, settings, nodes, pairs)
    # The cost planner can pick the index even for a bare MERGE on a tiny
    # store. Check that the loader requests it as the store grows too.
    assert "USING INDEX old:MEASURED_PAIR(rule_environment_key)" in queries[-1]
    with drv.session(database=settings.neo4j_database) as session:
        plan = session.run(
            "EXPLAIN " + neo4j_loader._counting_query(queries[-1], "r"),
            rows=pairs.to_dict("records"),
        ).consume().plan
    assert "DirectedRelationshipIndexSeek" in str(plan)
    assert "Expand(Into)" not in str(plan)

    _load_measured_pairs(drv, settings, nodes, pd.concat([pairs, pairs]))
    assert "MERGE (a)-[r:MEASURED_PAIR" in queries[-1]


def test_measured_pair_keeps_both_constants_of_one_rule_environment(driver):
    """The merge key includes the constant, so neither row is lost.

    Keyed on (compound pair, rule environment) the first two rows merge into one
    relationship and the second is lost with nothing raised -- MERGE has nothing
    to object to. Counted in the graph, not taken from the loader's report.
    """
    drv, settings = driver
    marker = f"{PREFIX}{uuid.uuid4().hex}"
    a, b, nodes, pairs = _measured_pair_frames(marker)
    try:
        _load_measured_pairs(drv, settings, nodes, pairs)
        with drv.session(database=settings.neo4j_database) as s:
            written = s.run(
                "MATCH (x:Compound)-[r:MEASURED_PAIR]-(y:Compound) "
                "WHERE x.marker = $m RETURN count(DISTINCT r) AS c", m=marker,
            ).single()["c"]
            constants = s.run(
                "MATCH (x:Compound {public_id: $a})-[r:MEASURED_PAIR]->"
                "(:Compound {public_id: $b}) "
                "WHERE r.radius = 0 RETURN collect(DISTINCT r.constant) AS c",
                a=a, b=b,
            ).single()["c"]
        assert written == len(pairs) == 4
        assert sorted(constants) == ["[*:1]const1", "[*:1]const2"]
    finally:
        _clean_marked_compounds(drv, settings, marker)


def test_measured_pair_keeps_mmpdbs_direction(driver):
    """Unlike IS_MMP_OF, the direction is kept rather than canonicalised.

    ``pair.compound1_id`` holds the rule's from-fragment, so the arrow is the
    direction the transformation applies in. The reverse row is therefore its
    own relationship, not a duplicate to be folded away.
    """
    drv, settings = driver
    marker = f"{PREFIX}{uuid.uuid4().hex}"
    a, b, nodes, pairs = _measured_pair_frames(marker)
    try:
        _load_measured_pairs(drv, settings, nodes, pairs)
        with drv.session(database=settings.neo4j_database) as s:
            forward = s.run(
                "MATCH (:Compound {public_id: $a})-[r:MEASURED_PAIR]->"
                "(:Compound {public_id: $b}) RETURN count(r) AS c", a=a, b=b,
            ).single()["c"]
            back = s.run(
                "MATCH (:Compound {public_id: $b})-[r:MEASURED_PAIR]->"
                "(:Compound {public_id: $a}) RETURN count(r) AS c", a=a, b=b,
            ).single()["c"]
        assert (forward, back) == (3, 1)
    finally:
        _clean_marked_compounds(drv, settings, marker)


def test_measured_pair_keeps_every_radius_as_its_own_relationship(driver):
    """Radii are deliberate and must not be collapsed."""
    drv, settings = driver
    marker = f"{PREFIX}{uuid.uuid4().hex}"
    *_, nodes, pairs = _measured_pair_frames(marker)
    try:
        _load_measured_pairs(drv, settings, nodes, pairs)
        with drv.session(database=settings.neo4j_database) as s:
            radii = s.run(
                "MATCH (x:Compound)-[r:MEASURED_PAIR]->(:Compound) "
                "WHERE x.marker = $m RETURN collect(r.radius) AS r", m=marker,
            ).single()["r"]
        assert sorted(radii) == [0, 0, 0, 3]
    finally:
        _clean_marked_compounds(drv, settings, marker)


def test_measured_pair_reloads_without_adding_a_second_relationship(driver):
    """Idempotent: the merge key reaches the same relationship every time."""
    drv, settings = driver
    marker = f"{PREFIX}{uuid.uuid4().hex}"
    *_, nodes, pairs = _measured_pair_frames(marker)

    def count():
        with drv.session(database=settings.neo4j_database) as s:
            return s.run(
                "MATCH (x:Compound)-[r:MEASURED_PAIR]-(y:Compound) "
                "WHERE x.marker = $m RETURN count(DISTINCT r) AS c", m=marker,
            ).single()["c"]
    try:
        _load_measured_pairs(drv, settings, nodes, pairs)
        first = count()
        _load_measured_pairs(drv, settings, nodes, pairs)
        assert count() == first == 4
    finally:
        _clean_marked_compounds(drv, settings, marker)


def test_measured_pair_is_not_canonicalised_like_is_mmp_of(driver):
    """The pair machinery is scoped to IS_MMP_OF and must not touch this.

    ``canonical_pair_frame`` and ``normalise_pair_direction`` would fold the
    reverse row into the forward one and destroy the transformation's direction.
    They are keyed on ``PAIR_RELATIONSHIP``, and this pins that.
    """
    assert neo4j_loader.PAIR_RELATIONSHIP == "IS_MMP_OF"
    measured = [i for i in mmpdb_utils.GRAPH_SPEC
                if i.get("type") == "MEASURED_PAIR"]
    assert len(measured) == 1
    assert measured[0]["type"] != neo4j_loader.PAIR_RELATIONSHIP


# ---------------------------------------------------- scaffolds (constants)
#
# ``(:Compound)-[:HAS_CONSTANT]->(:Constant {smiles})`` is what makes
# "compounds linked through the scaffolds they share" true of the graph.

TEST_CONSTANT = f"{PREFIX}[*:1]c1ccccc1"


def _scaffold_frames(compound, constant=TEST_CONSTANT, documents=(DOC_A,)):
    """One compound holding one scaffold, with the nodes both ends need."""
    frames = _frames(compound, TEST_FRAGMENTS[0], TEST_ENVIRONMENTS[0],
                     "CCO", 0.5, f"{PREFIX}rule-a")
    frames["get_constant_nodes"] = pd.DataFrame([{"smiles": constant}])
    frames["get_compound_constant_edges"] = pd.DataFrame(
        [{"start_id": compound, "end_id": constant,
          "documents": list(documents)}])
    return frames


def test_edge_query_matches_the_constant_node_on_its_smiles():
    q = neo4j_loader.edge_query(
        "HAS_CONSTANT", "Compound", "Constant", ["start_id", "end_id"], ()
    )
    assert "MATCH (a:Compound {public_id: row.start_id})" in q
    assert "MATCH (b:Constant {smiles: row.end_id})" in q
    assert "MERGE (a)-[r:HAS_CONSTANT]->(b)" in q


def test_a_scaffold_link_round_trips(driver):
    drv, settings = driver
    written = neo4j_loader.load_frames(
        _scaffold_frames(TEST_COMPOUNDS[0]), settings, driver=drv)
    assert written["get_constant_nodes"] == 1
    assert written["get_compound_constant_edges"] == 1

    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH (c:Compound {public_id: $id})-[r:HAS_CONSTANT]->(k:Constant) "
            "RETURN k.smiles AS smiles, r.documents AS documents, count(r) AS n",
            id=TEST_COMPOUNDS[0],
        ).single()
    assert row["smiles"] == TEST_CONSTANT
    assert row["documents"] == [DOC_A]
    assert row["n"] == 1


def test_compounds_are_linked_through_the_scaffolds_they_share(driver):
    """The query the README claims: given a compound, the others sharing a
    scaffold with it. It is two hops, and it exists only because the scaffold
    is a node -- the same SMILES as a string property on MEASURED_PAIR cannot
    join two compounds."""
    drv, settings = driver
    neo4j_loader.load_frames(_scaffold_frames(TEST_COMPOUNDS[0]), settings, driver=drv)
    neo4j_loader.load_frames(_scaffold_frames(TEST_COMPOUNDS[1]), settings, driver=drv)
    # A third compound on a different scaffold, which must not come back.
    other = f"{PREFIX}c3"
    neo4j_loader.load_frames(
        _scaffold_frames(other, constant=f"{PREFIX}[*:1]CC"), settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        shared = [
            r["other"] for r in s.run(
                "MATCH (c:Compound {public_id: $id})-[:HAS_CONSTANT]->"
                "(k:Constant)<-[:HAS_CONSTANT]-(o:Compound) "
                "WHERE o <> c RETURN DISTINCT o.public_id AS other",
                id=TEST_COMPOUNDS[0],
            )
        ]
        constants = s.run(
            "MATCH (k:Constant) WHERE k.smiles STARTS WITH $p RETURN count(k) AS n",
            p=PREFIX,
        ).single()["n"]
    assert shared == [TEST_COMPOUNDS[1]]
    assert constants == 2


def test_a_shared_scaffold_does_not_imply_a_recorded_pair_across_builds(driver):
    """Two hops over one scaffold are *not* the recorded pairs, once the graph
    accumulates.

    Within a single build they coincide, because ``mmpdb index`` enumerates
    every pair inside a constant group. Across builds it breaks: A-B recorded on
    scaffold K in one build and C-D on the same K in another leave the shared
    node holding four compounds, so the two-hop offers all six unordered
    combinations while only two pairs were ever measured. A reader who needs an
    observed pair on this scaffold has to say so -- an undirected
    ``MEASURED_PAIR`` carrying ``constant = k.smiles``, because ``IS_MMP_OF``
    alone could have been recorded on a different scaffold entirely.
    """
    drv, settings = driver
    marker = f"{PREFIX}{uuid.uuid4().hex}"
    constant = f"{marker}[*:1]shared"
    builds = (
        (f"{marker}a", f"{marker}b", DOC_A),
        (f"{marker}c", f"{marker}d", DOC_B),
    )
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC if i["query"] in (
        "get_compound_nodes", "get_constant_nodes",
        mmpdb_utils.CONSTANT_EDGE_QUERY, "get_compound_compound_edges",
        "get_compound_measured_pair_edges",
    ))
    for first, second, document in builds:
        nodes = pd.DataFrame([
            {"public_id": c, "smiles": "CCO", "input_smiles": "CCO",
             "num_heavies": 3} for c in (first, second)
        ])
        neo4j_loader.load_frames({
            "get_compound_nodes": nodes,
            "get_constant_nodes": pd.DataFrame([{"smiles": constant}]),
            mmpdb_utils.CONSTANT_EDGE_QUERY: pd.DataFrame([
                {"start_id": c, "end_id": constant, "documents": [document]}
                for c in (first, second)
            ]),
            "get_compound_compound_edges": pd.DataFrame(
                [{"start_id": first, "end_id": second, "documents": [document]}]),
            "get_compound_measured_pair_edges": pd.DataFrame([{
                "start_id": first, "end_id": second,
                "rule_environment_key": f"{marker}|[#0]|0",
                "constant": constant, "rule_smiles": f"{marker}>>{marker}",
                "environment_smarts": "[#0]",
                "environment_pseudosmiles": "[*:1]", "radius": 0,
                "documents": [document],
            }]),
        }, settings, driver=drv, spec=spec)

    with drv.session(database=settings.neo4j_database) as s:
        two_hop = s.run(
            "MATCH (c:Compound)-[:HAS_CONSTANT]->(k:Constant {smiles: $k})"
            "<-[:HAS_CONSTANT]-(o:Compound) WHERE c.public_id < o.public_id "
            "RETURN count(*) AS n", k=constant,
        ).single()["n"]
        recorded = s.run(
            "MATCH (c:Compound)-[:IS_MMP_OF]-(o:Compound) "
            "WHERE c.public_id STARTS WITH $m AND c.public_id < o.public_id "
            "RETURN count(*) AS n", m=marker,
        ).single()["n"]
        on_this_scaffold = sorted(
            (r["a"], r["b"]) for r in s.run(
                "MATCH (a:Compound)-[m:MEASURED_PAIR]-(b:Compound) "
                "WHERE m.constant = $k AND a.public_id < b.public_id "
                "RETURN DISTINCT a.public_id AS a, b.public_id AS b", k=constant,
            )
        )

    assert two_hop == 6
    assert recorded == 2
    assert on_this_scaffold == [
        (f"{marker}a", f"{marker}b"), (f"{marker}c", f"{marker}d"),
    ]


def test_a_shared_scaffold_is_one_node_however_many_compounds_hold_it(driver):
    """The hub case. ``[*:1]c1ccccc1`` is held by 104 compounds in the build
    from CHEMBL3301361, so the node is keyed and merged, never duplicated."""
    drv, settings = driver
    for compound in (TEST_COMPOUNDS[0], TEST_COMPOUNDS[1], f"{PREFIX}c3"):
        neo4j_loader.load_frames(_scaffold_frames(compound), settings, driver=drv)
    # And a replay, which must not add a second relationship either.
    neo4j_loader.load_frames(_scaffold_frames(TEST_COMPOUNDS[0]), settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH (k:Constant {smiles: $smiles}) "
            "OPTIONAL MATCH (c:Compound)-[r:HAS_CONSTANT]->(k) "
            "RETURN count(DISTINCT k) AS nodes, count(r) AS links",
            smiles=TEST_CONSTANT,
        ).single()
    assert row["nodes"] == 1
    assert row["links"] == 3
# ------------------------------------------------- compound property values
#
# The measurements mmpdb was given, as
# ``(:Compound)-[:HAS_PROPERTY {value, base_property, scale}]->(:Property)``.
# The value is a function of the build -- see
# ``provenance.DOCUMENT_KEYED_QUERIES`` -- so the document set is part of the
# relationship's identity, as it is for a rule statistic.

TEST_PROPERTY = f"{PREFIX}1_logD_none_none"
TEST_PROPERTY_Z = f"{PREFIX}1_logD_none_none__z"


def _measurement_frames(documents, raw, z, *, document_key=None):
    """``_document_frames`` plus the two property frames."""
    frames = _document_frames(documents, 0.5, document_key=document_key)
    key = (document_key if document_key is not None
           else "+".join(sorted(documents)))
    frames["get_property_nodes"] = pd.DataFrame([
        {"name": TEST_PROPERTY, "base_property": TEST_PROPERTY, "scale": "raw"},
        {"name": TEST_PROPERTY_Z, "base_property": TEST_PROPERTY, "scale": "z"},
    ])
    frames["get_compound_property_edges"] = pd.DataFrame([
        {"start_id": TEST_COMPOUNDS[0], "end_id": TEST_PROPERTY,
         "property_name": TEST_PROPERTY, "value": raw,
         "base_property": TEST_PROPERTY, "scale": "raw",
         "documents": list(documents), "document_key": key},
        {"start_id": TEST_COMPOUNDS[0], "end_id": TEST_PROPERTY_Z,
         "property_name": TEST_PROPERTY_Z, "value": z,
         "base_property": TEST_PROPERTY, "scale": "z",
         "documents": list(documents), "document_key": key},
    ])
    return frames


def _measurement_rows(drv, settings):
    """Every test measurement as a sorted ``(document_key, scale, value)`` list.

    A list rather than a dict, for the reason ``_rule_rows`` gives: a duplicate
    relationship would be collapsed by a dict and an idempotence assertion
    would pass without checking anything.
    """
    with drv.session(database=settings.neo4j_database) as s:
        return sorted(
            (r["document_key"], r["scale"], r["value"])
            for r in s.run(
                "MATCH (:Compound)-[r:HAS_PROPERTY]->(p:Property) "
                "WHERE p.name STARTS WITH $p "
                "RETURN r.document_key AS document_key, r.scale AS scale, "
                "       r.value AS value", p=PREFIX,
            )
        )


def test_measurements_are_declared_document_keyed():
    """Declared, not inferred from a ``rule_key`` column: by query name for the
    export's own provenance, and by relationship type for the loader's
    ``UNATTRIBUTED`` fallback, which must also hold for an aliased frame."""
    assert "get_compound_property_edges" in provenance.DOCUMENT_KEYED_QUERIES
    assert "get_fragment_fragment_edges" in provenance.DOCUMENT_KEYED_QUERIES
    assert provenance.DOCUMENT_KEYED_TYPES == {
        "HAS_PROPERTY", "MMP_RULE_ENVIRONMENT", "PROPERTY_DELTA", "PROPERTY_DELTA_BOUND",
    }


def test_property_nodes_are_keyed_on_their_name():
    assert neo4j_loader._KEY_PROPERTY["Property"] == "name"
    assert ("property_name_unique", "Property", "name") in neo4j_loader.CONSTRAINTS


def test_edge_query_matches_the_property_node_on_its_name():
    q = neo4j_loader.edge_query(
        "HAS_PROPERTY", "Compound", "Property",
        ["start_id", "end_id", "value", "scale", "document_key"],
        ("document_key",),
    )
    assert "MATCH (a:Compound {public_id: row.start_id})" in q
    assert "MATCH (b:Property {name: row.end_id})" in q
    assert "MERGE (a)-[r:HAS_PROPERTY {document_key: row.document_key}]->(b)" in q
    assert "SET r.value = row.value" in q
    assert "SET r.scale = row.scale" in q


def test_a_measurement_round_trips_with_its_raw_value(driver):
    """The acceptance criterion: the value is readable back out of the graph,
    with its base property and scale queryable without matching suffixes."""
    drv, settings = driver
    written = neo4j_loader.load_frames(
        _measurement_frames([DOC_A], 3.34, 0.9587), settings, driver=drv
    )
    assert written["get_property_nodes"] == 2
    assert written["get_compound_property_edges"] == 2

    with drv.session(database=settings.neo4j_database) as s:
        rows = {
            r["scale"]: (r["value"], r["name"], r["base_property"], r["documents"])
            for r in s.run(
                "MATCH (c:Compound {public_id: $id})-[r:HAS_PROPERTY]->(p:Property) "
                "RETURN r.scale AS scale, r.value AS value, p.name AS name, "
                "       r.base_property AS base_property, "
                "       r.documents AS documents",
                id=TEST_COMPOUNDS[0],
            )
        }
    assert rows["raw"] == (3.34, TEST_PROPERTY, TEST_PROPERTY, [DOC_A])
    assert rows["z"] == (0.9587, TEST_PROPERTY_Z, TEST_PROPERTY, [DOC_A])

    # Asking for one scale is a property lookup, not a string match.
    with drv.session(database=settings.neo4j_database) as s:
        raw_only = s.run(
            "MATCH (c:Compound {public_id: $id})-[r:HAS_PROPERTY]->() "
            "WHERE r.scale = 'raw' AND r.base_property = $base "
            "RETURN r.value AS value", id=TEST_COMPOUNDS[0], base=TEST_PROPERTY,
        ).single()["value"]
    assert raw_only == 3.34


def test_a_reloaded_measurement_is_not_duplicated(driver):
    drv, settings = driver
    neo4j_loader.load_frames(
        _measurement_frames([DOC_A], 3.34, 0.9587), settings, driver=drv)
    neo4j_loader.load_frames(
        _measurement_frames([DOC_A], 3.34, 0.9587), settings, driver=drv)

    assert _measurement_rows(drv, settings) == [
        (DOC_A, "raw", 3.34), (DOC_A, "z", 0.9587),
    ]


def test_two_document_sets_keep_both_measurements(driver):
    """The schema decision this relationship exists for.

    A scalar on the ``Compound`` node is overwritten by the second build that
    measures the same property. Here the two coexist, because the value is a
    function of the build: the raw value is the mean of that compound's
    measurements across the build's documents, and the ``z`` value is
    standardised over the whole build.
    """
    drv, settings = driver
    neo4j_loader.load_frames(
        _measurement_frames([DOC_A], 3.34, 0.9587), settings, driver=drv)
    neo4j_loader.load_frames(
        _measurement_frames([DOC_A, DOC_B], 2.50, -0.25), settings, driver=drv)

    assert _measurement_rows(drv, settings) == [
        (DOC_A, "raw", 3.34),
        (DOC_A, "z", 0.9587),
        (f"{DOC_A}+{DOC_B}", "raw", 2.50),
        (f"{DOC_A}+{DOC_B}", "z", -0.25),
    ]


def test_an_unattributed_measurement_cannot_overwrite_an_attributed_one(driver):
    """An export made without provenance carries no ``document_key``.

    Merged on the two endpoints alone it would match the attributed
    relationship and replace its value, leaving the ``documents`` list in place
    to claim a provenance the number no longer has -- the hazard the rule
    statistics already guard against. It must be its own relationship instead.
    """
    drv, settings = driver
    neo4j_loader.load_frames(
        _measurement_frames([DOC_A], 3.34, 0.9587), settings, driver=drv)

    legacy = _measurement_frames([DOC_A], 99.0, 99.0)
    for name in ("get_compound_property_edges",):
        legacy[name] = legacy[name].drop(columns=["document_key", "documents"])
    neo4j_loader.load_frames(legacy, settings, driver=drv)

    assert _measurement_rows(drv, settings) == [
        ("(unattributed)", "raw", 99.0),
        ("(unattributed)", "z", 99.0),
        (DOC_A, "raw", 3.34),
        (DOC_A, "z", 0.9587),
    ]


def test_an_aliased_unattributed_measurement_cannot_overwrite_either_build(driver):
    """``load_frames(spec=...)`` takes a frame under any name the caller likes.

    The fallback is keyed on the relationship *type* rather than the query name
    for exactly this case: an aliased frame writing ``HAS_PROPERTY`` is the same
    relationship in the graph, so merged on its endpoints alone it would match
    every attributed copy at once and one ``SET`` would replace both builds'
    values. Two attributed builds first, so the test fails if the aliased load
    reaches either of them.
    """
    drv, settings = driver
    neo4j_loader.load_frames(
        _measurement_frames([DOC_A], 3.34, 0.9587), settings, driver=drv)
    neo4j_loader.load_frames(
        _measurement_frames([DOC_A, DOC_B], 7.25, 1.5), settings, driver=drv)

    aliased = _measurement_frames([DOC_A], 99.0, 99.0)
    frame = aliased["get_compound_property_edges"].drop(
        columns=["document_key", "documents"])
    spec = (
        {"kind": "edges", "type": "HAS_PROPERTY", "query": "custom_measurements",
         "start": "Compound", "end": "Property"},
    )
    neo4j_loader.load_frames(
        {"custom_measurements": frame}, settings, driver=drv, spec=spec)

    assert _measurement_rows(drv, settings) == [
        ("(unattributed)", "raw", 99.0),
        ("(unattributed)", "z", 99.0),
        (DOC_A, "raw", 3.34),
        (DOC_A, "z", 0.9587),
        (f"{DOC_A}+{DOC_B}", "raw", 7.25),
        (f"{DOC_A}+{DOC_B}", "z", 1.5),
    ]


def test_an_aliased_unattributed_rule_cannot_overwrite_either_build(driver):
    """The same for the statistics, which is what the ``rule_key`` test guarded.

    A frame carrying ``rule_key`` under a name of the caller's choosing is
    covered twice over now -- by its type and by the column -- and either alone
    is enough to keep it off the attributed relationships.
    """
    drv, settings = driver
    neo4j_loader.load_frames(_document_frames([DOC_A], 0.5), settings, driver=drv)
    neo4j_loader.load_frames(
        _document_frames([DOC_A, DOC_B], 7.25), settings, driver=drv)

    frame = _document_frames([DOC_A], 99.0)["get_fragment_fragment_edges"].drop(
        columns=["document_key", "documents"])
    spec = (
        {"kind": "edges", "type": "MMP_RULE_ENVIRONMENT", "query": "custom_rules",
         "start": "Fragment", "end": "Fragment"},
    )
    neo4j_loader.load_frames(
        {"custom_rules": frame}, settings, driver=drv, spec=spec)

    assert _rule_rows(drv, settings) == [
        ("(unattributed)", 99.0), (DOC_A, 0.5), (f"{DOC_A}+{DOC_B}", 7.25),
    ]


def test_the_measurement_index_and_constraint_are_created(driver):
    """The composite index is what turns the selection a reader makes --
    "which compounds measure above x for this property, on this scale" -- from
    a scan of every ``HAS_PROPERTY`` relationship into a seek. Measured on the
    CHEMBL3301361 build: 47,947 dbHits against 864."""
    drv, settings = driver
    neo4j_loader.create_constraints(drv, settings)

    with drv.session(database=settings.neo4j_database) as s:
        indexes = {
            r["name"]: (r["entityType"], r["labelsOrTypes"], r["properties"])
            for r in s.run("SHOW INDEXES")
        }
    assert indexes["has_property_base_scale_value"] == (
        "RELATIONSHIP", ["HAS_PROPERTY"], ["base_property", "scale", "value"]
    )
    assert indexes["property_name_unique"][:2] == ("NODE", ["Property"])


# ------------------------------------------------------- per-pair deltas
#
# ``(:Compound)-[:PROPERTY_DELTA {property_name, base_property, scale, delta}]
# ->(:Compound)``, one per (unordered pair, shared property), running the way
# the IS_MMP_OF ordering convention says and signed end minus start.

DELTA_PROPERTY = f"{PREFIX}1_logD_none_none"
DELTA_PROPERTY_Z = f"{PREFIX}1_logD_none_none__z"


def _delta_frames(documents, deltas, *, document_key=None):
    """``_document_frames`` plus one PROPERTY_DELTA row per entry of *deltas*.

    Each entry is ``(property_name, delta)``; the pair is always
    ``TEST_COMPOUNDS[0] -> TEST_COMPOUNDS[1]``, which is already in
    lexicographic order.
    """
    frames = _document_frames(documents, 0.5, document_key=document_key)
    key = (document_key if document_key is not None
           else "+".join(sorted(documents)))
    frames["get_compound_nodes"] = pd.DataFrame([
        {"public_id": compound, "smiles": "CCO", "input_smiles": "CCO",
         "num_heavies": 3} for compound in TEST_COMPOUNDS
    ])
    frames[mmpdb_utils.PAIR_DELTA_QUERY] = pd.DataFrame([
        {"start_id": TEST_COMPOUNDS[0], "end_id": TEST_COMPOUNDS[1],
         "property_name": name, "base_property": DELTA_PROPERTY,
         "scale": "z" if name.endswith("__z") else "raw", "delta": delta,
         "documents": list(documents), "document_key": key}
        for name, delta in deltas
    ])
    return frames


def _delta_rows(drv, settings):
    """Every test delta as a sorted ``(document_key, property, delta)`` list."""
    with drv.session(database=settings.neo4j_database) as s:
        return sorted(
            (r["document_key"], r["property_name"], r["delta"])
            for r in s.run(
                "MATCH (:Compound)-[r:PROPERTY_DELTA]->(:Compound) "
                "WHERE r.property_name STARTS WITH $p "
                "RETURN r.document_key AS document_key, "
                "       r.property_name AS property_name, r.delta AS delta",
                p=PREFIX,
            )
        )


def test_a_delta_is_keyed_on_the_property_and_the_document_set():
    """Its identity is (pair, property, build). ``property_name`` is not in the
    default key list, so the spec entry names its own keys."""
    spec = {item["query"]: item for item in mmpdb_utils.NODE_EDGE_SPEC}
    assert spec[mmpdb_utils.PAIR_DELTA_QUERY]["merge_keys"] == (
        "property_name", "document_key",
    )
    q = neo4j_loader.edge_query(
        "PROPERTY_DELTA", "Compound", "Compound",
        ["start_id", "end_id", "property_name", "delta", "document_key"],
        ("property_name", "document_key"),
    )
    assert ("MERGE (a)-[r:PROPERTY_DELTA {property_name: row.property_name, "
            "document_key: row.document_key}]->(b)") in q
    assert "SET r.delta = row.delta" in q
    assert "SET r.property_name" not in q


def test_two_properties_for_one_pair_are_two_relationships(driver):
    """The hazard the merge key exists for.

    Keyed on the two endpoints alone, every property's delta for one pair merges
    into a single relationship and each load overwrites the last. The loader
    counts the input rows whose endpoints matched, not the relationships
    written, so it would report both rows as loaded and the graph would hold
    one.
    """
    drv, settings = driver
    frames = _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0), (DELTA_PROPERTY_Z, -0.8)])
    written = neo4j_loader.load_frames(frames, settings, driver=drv)
    assert written[mmpdb_utils.PAIR_DELTA_QUERY] == 2

    assert _delta_rows(drv, settings) == [
        (DOC_A, DELTA_PROPERTY, -1.0),
        (DOC_A, DELTA_PROPERTY_Z, -0.8),
    ]


def test_a_delta_round_trips_with_its_sign(driver):
    """Read back from the graph: the arrow runs from the first public_id and
    the delta is the second compound's value minus the first's."""
    drv, settings = driver
    neo4j_loader.load_frames(
        _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0)]), settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        row = s.run(
            "MATCH (a:Compound)-[r:PROPERTY_DELTA]->(b:Compound) "
            "WHERE r.property_name = $name "
            "RETURN a.public_id AS from_compound, b.public_id AS to_compound, "
            "       r.delta AS delta, r.base_property AS base_property, "
            "       r.scale AS scale, r.documents AS documents",
            name=DELTA_PROPERTY,
        ).single()
    assert row["from_compound"] == TEST_COMPOUNDS[0]
    assert row["to_compound"] == TEST_COMPOUNDS[1]
    assert row["from_compound"] <= row["to_compound"]
    assert row["delta"] == -1.0
    assert row["base_property"] == DELTA_PROPERTY
    assert row["scale"] == "raw"
    assert row["documents"] == [DOC_A]


def test_a_reloaded_delta_is_not_duplicated(driver):
    drv, settings = driver
    for _ in range(2):
        neo4j_loader.load_frames(
            _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0)]), settings, driver=drv)

    assert _delta_rows(drv, settings) == [(DOC_A, DELTA_PROPERTY, -1.0)]


def test_two_document_sets_keep_both_deltas(driver):
    """A delta is the difference of two values mmpdb was given, and those are
    means over the build's documents, standardised over the build on the scaled
    properties. A second build produces a different delta, not a correction."""
    drv, settings = driver
    neo4j_loader.load_frames(
        _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0)]), settings, driver=drv)
    neo4j_loader.load_frames(
        _delta_frames([DOC_A, DOC_B], [(DELTA_PROPERTY, -0.4)]), settings, driver=drv)

    assert _delta_rows(drv, settings) == [
        (DOC_A, DELTA_PROPERTY, -1.0),
        (f"{DOC_A}+{DOC_B}", DELTA_PROPERTY, -0.4),
    ]


def test_an_unattributed_delta_cannot_overwrite_an_attributed_one(driver):
    drv, settings = driver
    neo4j_loader.load_frames(
        _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0)]), settings, driver=drv)

    legacy = _delta_frames([DOC_A], [(DELTA_PROPERTY, 99.0)])
    legacy[mmpdb_utils.PAIR_DELTA_QUERY] = legacy[
        mmpdb_utils.PAIR_DELTA_QUERY
    ].drop(columns=["document_key", "documents"])
    neo4j_loader.load_frames(legacy, settings, driver=drv)

    assert _delta_rows(drv, settings) == [
        ("(unattributed)", DELTA_PROPERTY, 99.0),
        (DOC_A, DELTA_PROPERTY, -1.0),
    ]


def test_an_aliased_unattributed_delta_cannot_overwrite_either_build(driver):
    """``load_frames(spec=...)`` takes a frame under any name the caller likes.

    The fallback is keyed on the relationship *type* rather than the query name
    for exactly this case: an aliased frame writing ``PROPERTY_DELTA`` is the
    same relationship in the graph, so merged on its endpoints alone it would
    match every attributed copy at once and one ``SET`` would replace both
    builds' deltas. Two attributed builds first, so the test fails if the
    aliased load reaches either.
    """
    drv, settings = driver
    neo4j_loader.load_frames(
        _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0)]), settings, driver=drv)
    neo4j_loader.load_frames(
        _delta_frames([DOC_A, DOC_B], [(DELTA_PROPERTY, 2.5)]), settings, driver=drv)

    frame = _delta_frames([DOC_A], [(DELTA_PROPERTY, 99.0)])[
        mmpdb_utils.PAIR_DELTA_QUERY
    ].drop(columns=["document_key", "documents"])
    spec = (
        {"kind": "edges", "type": "PROPERTY_DELTA", "query": "custom_deltas",
         "start": "Compound", "end": "Compound",
         "merge_keys": ("property_name", provenance.DOCUMENT_KEY)},
    )
    neo4j_loader.load_frames(
        {"custom_deltas": frame}, settings, driver=drv, spec=spec)

    assert _delta_rows(drv, settings) == [
        ("(unattributed)", DELTA_PROPERTY, 99.0),
        (DOC_A, DELTA_PROPERTY, -1.0),
        (f"{DOC_A}+{DOC_B}", DELTA_PROPERTY, 2.5),
    ]


def test_a_spec_that_omits_merge_keys_still_gets_the_full_delta_identity(driver):
    """A caller's spec cannot write a ``PROPERTY_DELTA`` on a narrower key.

    Distinct from the missing-column case: the frame here is complete, two
    properties for the same pair, and only the spec entry's optional
    ``merge_keys`` is left out. The keys then fell back to the filtered default,
    which for a delta frame is ``document_key`` alone, so the second property
    replaced the first -- both counted as written, their endpoints having
    matched. The required keys are resolved from the relationship type, which is
    what the graph sees, so both properties survive.
    """
    drv, settings = driver
    frames = _delta_frames(
        [DOC_A], [(DELTA_PROPERTY, -1.0), (DELTA_PROPERTY_Z, -0.8)]
    )
    compound_nodes = next(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["kind"] == "nodes" and item["label"] == "Compound"
    )
    spec = (
        compound_nodes,                                # so the endpoints exist
        {"kind": "edges", "type": "PROPERTY_DELTA", "query": "custom_deltas",
         "start": "Compound", "end": "Compound"},      # no merge_keys at all
    )
    written = neo4j_loader.load_frames(
        {"get_compound_nodes": frames["get_compound_nodes"],
         "custom_deltas": frames[mmpdb_utils.PAIR_DELTA_QUERY]},
        settings, driver=drv, spec=spec)

    assert written["custom_deltas"] == 2
    assert _delta_rows(drv, settings) == [
        (DOC_A, DELTA_PROPERTY, -1.0),
        (DOC_A, DELTA_PROPERTY_Z, -0.8),
    ]


def test_a_delta_frame_without_its_property_name_is_refused(driver):
    """A declared merge key is required, not filtered out when it is absent.

    The keys used to be narrowed to whatever the frame held, so a delta frame
    with no ``property_name`` merged on ``document_key`` and the endpoints
    alone: every property of one pair collapsed into a single relationship, and
    every input row still matched its endpoints, so the load reported itself
    complete. Refused before anything is written, the graph unchanged.
    """
    drv, settings = driver
    frames = _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0), (DELTA_PROPERTY_Z, -0.8)])
    frames[mmpdb_utils.PAIR_DELTA_QUERY] = frames[
        mmpdb_utils.PAIR_DELTA_QUERY
    ].drop(columns=["property_name"])

    with pytest.raises(neo4j_loader.MissingMergeKey) as excinfo:
        neo4j_loader.load_frames(frames, settings, driver=drv)
    assert "property_name" in str(excinfo.value)

    # Nothing was written, not even the nodes the frames also hold.
    assert _delta_rows(drv, settings) == []
    with drv.session(database=settings.neo4j_database) as s:
        compounds = s.run(
            "MATCH (c:Compound) WHERE c.public_id STARTS WITH $p "
            "RETURN count(c) AS n", p=PREFIX,
        ).single()["n"]
    assert compounds == 0


def test_a_delta_frame_whose_property_name_is_null_is_refused(driver):
    """A column of nulls keys every row on ``null``, which merges them as
    surely as a missing column narrows the pattern."""
    drv, settings = driver
    frames = _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0)])
    frames[mmpdb_utils.PAIR_DELTA_QUERY] = frames[
        mmpdb_utils.PAIR_DELTA_QUERY
    ].assign(property_name=None)

    with pytest.raises(neo4j_loader.MissingMergeKey, match="null values"):
        neo4j_loader.load_frames(frames, settings, driver=drv)
    assert _delta_rows(drv, settings) == []


def test_a_declared_merge_key_adds_to_the_identity_rather_than_replacing_it(driver):
    """A partial spec must not narrow what the graph already holds.

    A caller declaring ``merge_keys=("property_name",)`` for ``HAS_PROPERTY``
    means "the property is part of the identity too", not "the identity is the
    property". Written as a replacement, ``document_key`` left the ``MERGE``
    pattern for the following ``SET``, so each load matched the one
    relationship already there and replaced both its key and its value: three
    loads, one relationship, the last value. Two attributed builds first and an
    unattributed row last, so the test fails if any of the three reaches
    another.
    """
    drv, settings = driver
    spec = (
        {"kind": "edges", "type": "HAS_PROPERTY", "query": "partial_measurements",
         "start": "Compound", "end": "Property",
         "merge_keys": ("property_name",)},
    )
    for documents, raw, z in (([DOC_A], 3.34, 0.9587),
                              ([DOC_A, DOC_B], 7.25, 1.5)):
        frames = _measurement_frames(documents, raw, z)
        neo4j_loader.load_frames(frames, settings, driver=drv)
        neo4j_loader.load_frames(
            {"partial_measurements": frames["get_compound_property_edges"]},
            settings, driver=drv, spec=spec)
    unattributed = _measurement_frames([DOC_A], 99.0, 99.0)[
        "get_compound_property_edges"
    ].drop(columns=["document_key", "documents"])
    neo4j_loader.load_frames(
        {"partial_measurements": unattributed}, settings, driver=drv, spec=spec)

    assert _measurement_rows(drv, settings) == [
        ("(unattributed)", "raw", 99.0),
        ("(unattributed)", "z", 99.0),
        (DOC_A, "raw", 3.34),
        (DOC_A, "z", 0.9587),
        (f"{DOC_A}+{DOC_B}", "raw", 7.25),
        (f"{DOC_A}+{DOC_B}", "z", 1.5),
    ]


def test_a_partial_spec_keeps_a_statistics_document_key_too(driver):
    """The same for ``MMP_RULE_ENVIRONMENT`` declared as ``("rule_key",)``.

    ``rule_key`` is in the default list, so this one declares a key it would
    have been given anyway and still lost ``document_key`` by declaring it.
    """
    drv, settings = driver
    spec = (
        {"kind": "edges", "type": "MMP_RULE_ENVIRONMENT", "query": "partial_rules",
         "start": "Fragment", "end": "Fragment", "merge_keys": ("rule_key",)},
    )
    for documents, avg in (([DOC_A], 0.5), ([DOC_A, DOC_B], 1.25)):
        frames = _document_frames(documents, avg)
        neo4j_loader.load_frames(frames, settings, driver=drv)
        neo4j_loader.load_frames(
            {"partial_rules": frames["get_fragment_fragment_edges"]},
            settings, driver=drv, spec=spec)
    unattributed = _document_frames([DOC_A], 99.0)[
        "get_fragment_fragment_edges"
    ].drop(columns=["document_key", "documents"])
    neo4j_loader.load_frames(
        {"partial_rules": unattributed}, settings, driver=drv, spec=spec)

    assert _rule_rows(drv, settings) == [
        ("(unattributed)", 99.0),
        (DOC_A, 0.5),
        (f"{DOC_A}+{DOC_B}", 1.25),
    ]


def test_the_declared_keys_are_added_to_the_defaults_the_frame_carries(driver):
    """The resolution itself, without a graph: what a spec declares and what
    the type requires, and then every default the frame holds."""
    item = {"kind": "edges", "type": "MEASURED_PAIR", "query": "q",
            "start": "Compound", "end": "Compound",
            "merge_keys": ("property_name",)}
    keys = neo4j_loader._merge_keys_for(
        item, ["start_id", "end_id", "property_name", "constant",
               "rule_environment_key", provenance.DOCUMENT_KEY, "value"])

    assert sorted(keys) == sorted([
        "property_name", "constant", "rule_environment_key",
        provenance.DOCUMENT_KEY,
    ])
    # A default the frame does not carry is still dropped, as before.
    assert neo4j_loader._merge_keys_for(item, ["start_id", "end_id"]) == [
        "property_name"
    ]


def test_a_frame_with_none_of_the_default_merge_keys_still_loads(driver, tiny_frames):
    """Only *declared* keys are required. ``MERGE_KEY_PROPERTIES`` is a list
    for every relationship type at once, so a frame carrying none of them --
    IS_FRAGMENT_OF, say -- is keyed on its endpoints by design and must not be
    caught by the same check."""
    drv, settings = driver
    written = neo4j_loader.load_frames(tiny_frames, settings, driver=drv)

    assert written["get_compound_fragment_edges"] == 1


def test_deltas_are_declared_document_keyed():
    """Declared, not inferred from a ``rule_key`` column: by query name for the
    export's own provenance, and by relationship type for the loader's
    ``UNATTRIBUTED`` fallback, which must also hold for an aliased frame."""
    assert mmpdb_utils.PAIR_DELTA_QUERY in provenance.DOCUMENT_KEYED_QUERIES
    assert "get_fragment_fragment_edges" in provenance.DOCUMENT_KEYED_QUERIES
    assert provenance.DOCUMENT_KEYED_TYPES == {
        "HAS_PROPERTY", "MMP_RULE_ENVIRONMENT", "PROPERTY_DELTA", "PROPERTY_DELTA_BOUND",
    }


def test_the_delta_is_not_written_to_measured_pair(driver):
    """Where it must not go, checked on the graph itself."""
    drv, settings = driver
    neo4j_loader.load_frames(
        _delta_frames([DOC_A], [(DELTA_PROPERTY, -1.0)]), settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        carriers = [
            r["type"] for r in s.run(
                "MATCH ()-[r]->() WHERE r.delta IS NOT NULL "
                "RETURN DISTINCT type(r) AS type"
            )
        ]
    assert carriers == ["PROPERTY_DELTA"]


def test_the_delta_index_is_created(driver):
    """The unanchored delta query is served by an index, not a type scan."""
    drv, settings = driver
    neo4j_loader.create_constraints(drv, settings)

    with drv.session(database=settings.neo4j_database) as s:
        index = s.run(
            "SHOW INDEXES YIELD name, entityType, labelsOrTypes, properties "
            "WHERE name = 'property_delta_base_scale_value' "
            "RETURN entityType, labelsOrTypes, properties"
        ).single()
    assert index is not None
    assert index["entityType"] == "RELATIONSHIP"
    assert index["labelsOrTypes"] == ["PROPERTY_DELTA"]
    assert index["properties"] == ["base_property", "scale", "delta"]


# ---------------------------------- the censored rule relationships
#
# Two export frames write MMP_RULE_ENVIRONMENT: the statistics mmpdb computed,
# and the relationships :mod:`mmp_kg.utils.censored_edges` adds where censoring
# left no pair to compute one from. These check on the graph itself that the
# two coexist, that a reader can tell them apart, and that the second cannot
# erase the first.
def _censored_frame(rule_key, censored_pairs=4, **extra):
    """One censored rule relationship, as the export writes it."""
    row = {
        "start_id": TEST_FRAGMENTS[0], "end_id": TEST_FRAGMENTS[1],
        "rule_key": rule_key, "property_name": "logD",
        "environment_smarts": TEST_ENVIRONMENTS[0],
        "environment_pseudosmiles": "[*:1]", "radius": 0, "num_pairs": 9,
        "count": 0, "censored_pairs": censored_pairs,
        "censored_pairs_decrease": 1, "censored_pairs_increase": 1,
        "censored_pairs_no_direction": censored_pairs - 2,
        # Every statistic as an explicit null: a censored row supersedes the
        # statistics it lands on rather than leaving them beside count = 0.
        **dict.fromkeys(censored_edges.SUPERSEDED_STATISTICS),
    }
    row.update(extra)
    # Tied to the real frame's columns, so that a statistics column added to it
    # breaks these graph tests too and not only the frame's own.
    assert set(row) == set(censored_edges.EDGE_COLUMNS)
    return pd.DataFrame([row])


def test_a_censored_rule_relationship_is_told_apart_by_its_count(driver, tiny_frames):
    """``count > 0`` means measured; the censored one has no ``avg`` at all."""
    drv, settings = driver
    frames = dict(tiny_frames)
    frames["get_fragment_nodes"] = pd.DataFrame(
        [{"smiles": f, "num_heavies": 1} for f in TEST_FRAGMENTS])
    frames[mmpdb_utils.CENSORED_SPEC[0]["query"]] = _censored_frame(
        f"{PREFIX}rule-censored")
    neo4j_loader.load_frames(frames, settings, driver=drv, spec=mmpdb_utils.GRAPH_SPEC)

    with drv.session(database=settings.neo4j_database) as s:
        rows = {
            r["key"]: r for r in s.run(
                "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() "
                "WHERE r.rule_key STARTS WITH $p "
                "RETURN r.rule_key AS key, r.count AS count, r.avg AS avg, "
                "r.censored_pairs AS censored, "
                "r.censored_pairs_decrease AS decrease", p=PREFIX)
        }
    assert set(rows) == {f"{PREFIX}rule-a", f"{PREFIX}rule-censored"}
    measured, censored = rows[f"{PREFIX}rule-a"], rows[f"{PREFIX}rule-censored"]
    assert measured["count"] == 2 and measured["avg"] == 0.5
    # No statistic was computed, so none is stored -- not a nought, not a null.
    assert censored["count"] == 0 and censored["avg"] is None
    assert censored["censored"] == 4 and censored["decrease"] == 1


def _censored_only(key):
    """Just the censored frame, for a load of its own."""
    return {mmpdb_utils.CENSORED_SPEC[0]["query"]: _censored_frame(
        key, start_id=TEST_FRAGMENTS[0], end_id=TEST_FRAGMENTS[0])}


def _rule_row(session, key, document_key=None):
    where = " AND r.document_key = $d" if document_key is not None else ""
    return session.run(
        f"MATCH ()-[r:MMP_RULE_ENVIRONMENT {{rule_key: $k}}]->() WHERE true{where} "
        "RETURN r.count AS count, r.avg AS avg, r.median AS median, "
        "r.p_value AS p_value, r.censored_pairs AS censored, count(r) AS n",
        k=key, d=document_key,
    ).single()


def test_a_censored_row_supersedes_the_statistic_it_merges_onto(driver, tiny_frames):
    """The cross-build case: the same key measured once, censored later.

    Within one export the censored frame holds no key the statistics frame
    holds -- :func:`censored_edges.attach` asks the database, not the frames --
    so this arises only across builds, when the source data changed. The
    incoming build is authoritative for its document set, so its ``count = 0``
    must not be published beside the previous build's ``avg``: that row is
    absent from the documented ``r.count > 0`` queries while still looking
    measured to anything reading ``avg``. The statistics go with the count.
    """
    drv, settings = driver
    key = f"{PREFIX}rule-a"
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    with drv.session(database=settings.neo4j_database) as s:
        before = _rule_row(s, key)
    assert before["count"] == 2 and before["avg"] == 0.5

    neo4j_loader.load_frames(
        _censored_only(key), settings, driver=drv, spec=mmpdb_utils.CENSORED_SPEC)

    with drv.session(database=settings.neo4j_database) as s:
        row = _rule_row(s, key)
    assert row["n"] == 1, "one relationship, merged, not a parallel second"
    # The whole combination, not avg alone: count and statistics agree.
    assert row["count"] == 0
    assert row["avg"] is None and row["median"] is None and row["p_value"] is None
    assert row["censored"] == 4


def test_the_measured_statistic_wins_when_it_lands_second(driver, tiny_frames):
    """The other load order: a later measured build restores the statistics."""
    drv, settings = driver
    key = f"{PREFIX}rule-a"
    # The endpoints first: a relationship frame MATCHes both before merging, so
    # a censored load with no Fragment nodes in the graph would write nothing.
    nodes = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] == "get_fragment_nodes"
    )
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv, spec=nodes)
    neo4j_loader.load_frames(
        _censored_only(key), settings, driver=drv, spec=mmpdb_utils.CENSORED_SPEC)

    # The statistics frame as an export with no censoring record emits it: the
    # four columns present and null. A frame without the columns at all is not
    # something the pipeline writes, and the loader, which knows nothing of
    # these columns, would leave the earlier values in place.
    replacement = dict(tiny_frames)
    replacement["get_fragment_fragment_edges"] = censored_edges.clear_counts(
        tiny_frames["get_fragment_fragment_edges"].copy())
    neo4j_loader.load_frames(replacement, settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        row = _rule_row(s, key)
    assert row["n"] == 1
    assert row["count"] == 2 and row["avg"] == 0.5 and row["median"] == 0.5
    # And the earlier build's censored counts do NOT stay. ``tiny_frames`` is a
    # statistics frame with no censoring columns, standing for an export that
    # carried no record; it cannot substantiate the 4 the censored load wrote,
    # whose pairs this count and avg may already include. A test asserting the
    # 4 survived was the first version of this, and asserted the wrong thing.
    assert row["censored"] is None


def test_a_counted_build_writes_its_own_counts_including_nought(driver, tiny_frames):
    """A measured export *with* a record publishes its figures, nought and all.

    The counterpart to the test above: null means "this build counted
    nothing", and nought means "this build counted, and nothing was blocked".
    A replacement build that counted must say so rather than inherit.
    """
    drv, settings = driver
    key = f"{PREFIX}rule-a"
    nodes = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] == "get_fragment_nodes"
    )
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv, spec=nodes)
    neo4j_loader.load_frames(
        _censored_only(key), settings, driver=drv, spec=mmpdb_utils.CENSORED_SPEC)

    counted = dict(tiny_frames)
    counted["get_fragment_fragment_edges"] = tiny_frames[
        "get_fragment_fragment_edges"].copy()
    censored_edges.annotate_measured(
        counted["get_fragment_fragment_edges"], censored_edges._empty_counts())
    neo4j_loader.load_frames(counted, settings, driver=drv)

    with drv.session(database=settings.neo4j_database) as s:
        row = _rule_row(s, key)
    assert row["count"] == 2 and row["avg"] == 0.5
    # Nought, written by this build -- not the 4 the censored load left.
    assert row["censored"] == 0


def test_an_export_with_no_record_clears_the_counts_it_cannot_substantiate(
    delta_mmpdb, tmp_path
):
    """``censored=None`` writes the columns as nulls, not as noughts."""
    database = delta_mmpdb(
        ["A", "B"], [(1, 1, 2, 1)], ["1_CL_mL.min-1.g-1_Homo_sapiens"],
        [(1, 1, 7.0), (2, 1, 4.0)], statistics=[(1, 1, 1, -3.0)],
    )
    frames = mmpdb_utils.export_graph_elements(
        database, Settings(temp_dir=tmp_path), censored=None,
    )
    measured = frames["get_fragment_fragment_edges"]
    assert not measured.empty
    for column in (censored_edges.CENSORED_PAIRS,
                   *censored_edges.DIRECTION_COLUMNS):
        assert column in measured.columns
        assert measured[column].isna().all(), column


def test_a_different_document_key_is_a_different_relationship(driver, tiny_frames):
    """A censored build must not supersede another document set's statistics."""
    drv, settings = driver
    key = f"{PREFIX}rule-a"
    measured = {
        name: frame.copy() for name, frame in tiny_frames.items()
    }
    documents = provenance.BuildDocuments(ids=(f"{PREFIX}doc-measured",))
    provenance.attach(measured, documents)
    neo4j_loader.load_frames(measured, settings, driver=drv)

    censored = _censored_only(key)
    other = provenance.BuildDocuments(ids=(f"{PREFIX}doc-censored",))
    provenance.attach(censored, other)
    assert other.key != documents.key
    neo4j_loader.load_frames(
        censored, settings, driver=drv, spec=mmpdb_utils.CENSORED_SPEC)

    with drv.session(database=settings.neo4j_database) as s:
        kept = _rule_row(s, key, documents.key)
        added = _rule_row(s, key, other.key)
    # Untouched: a different document set is a different relationship.
    assert kept["count"] == 2 and kept["avg"] == 0.5
    assert added["count"] == 0 and added["avg"] is None


def test_bound_round_trip(driver):
    drv, settings = driver
    frames = _delta_frames([DOC_A], [(DELTA_PROPERTY, -4.0)])
    bounds = frames.pop(mmpdb_utils.PAIR_DELTA_QUERY).rename(columns={"delta": "bound"})
    frames[censored_edges.BOUND_QUERY] = bounds.assign(direction="upper")
    for _ in range(2):
        neo4j_loader.load_frames(frames, settings, driver=drv)
    with drv.session(database=settings.neo4j_database) as session:
        rows = session.run(
            "MATCH (:Compound {public_id:$a})-[r:PROPERTY_DELTA_BOUND]->"
            "(:Compound {public_id:$b}) WHERE r.document_key = $doc "
            "RETURN r.property_name, r.direction, r.bound, r.delta",
            a=TEST_COMPOUNDS[0], b=TEST_COMPOUNDS[1], doc=DOC_A,
        ).values()
    assert rows == [[DELTA_PROPERTY, "upper", pytest.approx(-4), None]]


def test_rule_batches_preflight_then_load_every_key(driver, tiny_frames, tmp_path):
    from mmp_kg.utils.rule_batches import RuleBatches

    drv, settings = driver
    query = mmpdb_utils.RULE_QUERY
    first = tiny_frames[query]
    last = first.assign(rule_key=None)
    tiny_frames[query] = RuleBatches(iter([first, last]), tmp_path)
    with pytest.raises(neo4j_loader.MissingMergeKey):
        neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    with drv.session(database=settings.neo4j_database) as session:
        assert session.run(
            "MATCH (f:Fragment {smiles: $s}) RETURN count(f) AS n",
            s=TEST_FRAGMENTS[0],
        ).single()["n"] == 0

    last = first.assign(rule_key=f"{PREFIX}rule-b")
    tiny_frames[query] = RuleBatches(iter([first, last]), tmp_path)
    neo4j_loader.load_frames(tiny_frames, settings, driver=drv)
    with drv.session(database=settings.neo4j_database) as session:
        result = session.run(
            "MATCH (:Fragment {smiles: $s})-[r:MMP_RULE_ENVIRONMENT]->() "
            "RETURN r.rule_key AS key, r.document_key AS doc ORDER BY key",
            s=TEST_FRAGMENTS[0],
        )
        assert [(row["key"], row["doc"]) for row in result] == [
            (f"{PREFIX}rule-{key}", provenance.UNATTRIBUTED) for key in ("a", "b")
        ]
