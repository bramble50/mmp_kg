"""Measuring what a build costs, before committing to a larger one.

Every count the tool reports is read from Neo4j rather than from the loader,
because ``edge_query()`` silently drops a row whose endpoint is missing and
only the graph can settle the difference. These tests check the arithmetic and
the failure handling against a fake session, and one of them checks the totals
against a live server.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "measure_build_scale.py"


@pytest.fixture(scope="module")
def measurer():
    """Load the measurement script, which is a tool rather than a package module."""
    spec = importlib.util.spec_from_file_location("measure_build_scale", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeSession:
    """Answers the tool's queries from a table keyed on a fragment of the text."""

    def __init__(self, answers: dict[str, list[dict]], fail: str | None = None):
        self.answers = answers
        self.fail = fail
        self.queries: list[str] = []

    def run(self, query, **params):
        self.queries.append(query)
        if self.fail and self.fail in query:
            raise RuntimeError("the memory pool limit was exceeded")
        for fragment, rows in self.answers.items():
            if fragment in query:
                return [_Record(row) for row in rows]
        return []


class _Record(dict):
    def __iter__(self):
        return iter(self.keys())


def _answers(**overrides) -> dict[str, list[dict]]:
    base = {
        "SHOW SETTINGS": [
            {"name": "server.memory.heap.max_size", "value": "2.00GiB"},
            {"name": "server.memory.pagecache.size", "value": "1.00GiB"},
        ],
        "db.labels()": [
            {"label": "Compound", "n": 4190},
            {"label": "Fragment", "n": 8696},
        ],
        "db.relationshipTypes()": [
            {"type": "IS_MMP_OF", "n": 21481},
            {"type": "MMP_RULE_ENVIRONMENT", "n": 674873},
        ],
        "MATCH (d:Document)": [{"document": "CHEMBL3301361", "degree": 23894}],
        "MATCH (p:Property)": [
            {"name": "x_raw", "base_property": "x", "scale": "raw"},
            {"name": "x__z", "base_property": "x", "scale": "z"},
        ],
        "java.lang:type=Memory": [
            {"heap": {"used": 304087040, "committed": 2147483648,
                      "max": 2147483648, "init": 2147483648}}
        ],
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------- aggregation
def test_counts_come_from_the_graph_not_the_loader(measurer):
    session = FakeSession(_answers())
    out = measurer.graph_measurement(session, "one-document")

    assert out["label"] == "one-document"
    assert out["nodes"] == {"Compound": 4190, "Fragment": 8696}
    assert out["relationships"]["MMP_RULE_ENVIRONMENT"] == 674873
    assert out["total_nodes"] == 12886
    assert out["total_relationships"] == 696354
    # Every query the tool asked was Cypher against the server.
    assert any("db.relationshipTypes()" in q for q in session.queries)


def test_the_highest_document_degree_is_reported(measurer):
    """A high-degree node is what makes deleting the graph fail.

    One document already carries 23,894 relationships, so the figure has to be
    visible before a build that multiplies it.
    """
    session = FakeSession(_answers(**{
        "MATCH (d:Document)": [
            {"document": "CHEMBL_A", "degree": 23894},
            {"document": "CHEMBL_B", "degree": 311},
        ],
    }))
    out = measurer.graph_measurement(session, None)
    assert out["max_document_degree"] == 23894
    assert len(out["documents"]) == 2


def test_an_empty_graph_measures_as_empty_rather_than_failing(measurer):
    session = FakeSession({"java.lang:type=Memory": [], "SHOW SETTINGS": []})
    out = measurer.graph_measurement(session, "empty")
    assert out["total_nodes"] == 0
    assert out["total_relationships"] == 0
    assert out["max_document_degree"] == 0
    assert out["heap"] is None


def test_property_columns_are_counted(measurer):
    """The column count is what expansion multiplies, so it is the headline."""
    session = FakeSession(_answers())
    out = measurer.graph_measurement(session, None)
    assert out["property_columns"] == 2
    assert out["properties"] == ["x_raw", "x__z"]


# --------------------------------------------------------------- store size
def test_store_size_separates_the_store_from_the_transaction_logs(
    measurer, tmp_path
):
    """Transaction logs are not the store and must not inflate it.

    A run leaves hundreds of megabytes of logs behind, which would otherwise
    read as graph growth.
    """
    (tmp_path / "databases" / "neo4j").mkdir(parents=True)
    (tmp_path / "databases" / "neo4j" / "store.db").write_bytes(b"x" * 1000)
    (tmp_path / "transactions" / "neo4j").mkdir(parents=True)
    (tmp_path / "transactions" / "neo4j" / "tx.0").write_bytes(b"y" * 5000)

    out = measurer.store_size({"server.directories.data": str(tmp_path)})
    assert out["databases"] == 1000
    assert out["transactions"] == 5000
    assert out["total"] == 6000


def test_the_store_is_broken_down_per_database(measurer, tmp_path):
    """The ``system`` database's own logs are not the measured graph's.

    They live under the same two directories and are not small, so a single
    total reads as graph growth that never happened.
    """
    for db, store, log in (("neo4j", 4000, 9000), ("system", 1200, 7000)):
        (tmp_path / "databases" / db).mkdir(parents=True)
        (tmp_path / "databases" / db / "s").write_bytes(b"x" * store)
        (tmp_path / "transactions" / db).mkdir(parents=True)
        (tmp_path / "transactions" / db / "tx.0").write_bytes(b"y" * log)

    out = measurer.store_size({"server.directories.data": str(tmp_path)})
    assert out["databases_by_database"] == {"neo4j": 4000, "system": 1200}
    assert out["transactions_by_database"] == {"neo4j": 9000, "system": 7000}
    assert out["databases"] == 5200
    assert out["total"] == 21200


def test_a_relative_data_directory_is_resolved_against_neo4j_home(
    measurer, tmp_path
):
    (tmp_path / "data" / "databases").mkdir(parents=True)
    (tmp_path / "data" / "databases" / "s").write_bytes(b"z" * 7)
    out = measurer.store_size({
        "server.directories.data": "data",
        "server.directories.neo4j_home": str(tmp_path),
    })
    assert out["databases"] == 7
    assert out["path"] == str(tmp_path / "data")


def test_a_store_that_is_not_on_this_machine_reports_nothing(measurer, tmp_path):
    """Better no figure than a figure for the wrong machine's disk."""
    assert measurer.store_size({}) is None
    assert measurer.store_size(
        {"server.directories.data": str(tmp_path / "absent")}
    ) is None
    assert measurer.store_size({"server.directories.data": "data"}) is None


# ---------------------------------------------------------------- projection
def test_a_projection_that_does_not_fit_is_recorded_not_raised(measurer):
    """Whether it fits *is* the measurement.

    A projection too large for the heap is the answer to the question being
    asked, so it has to end up in the report rather than ending the run.
    """
    session = FakeSession(
        _answers(**{
            "gds.graph.project.cypher.estimate": [
                {"requiredMemory": "3500 MiB", "bytesMin": 3_600_000_000,
                 "bytesMax": 3_700_000_000, "nodeCount": 8696,
                 "relationshipCount": 674873},
            ],
        }),
        fail="CALL gds.graph.project.cypher($name",
    )
    out = measurer.projection_measurement(session, "t")

    assert out["estimate"]["requiredMemory"] == "3500 MiB"
    assert out["projected"] is None
    assert "memory pool limit" in out["error"]
    # Nothing was created, so there is nothing to drop. The tool used to drop
    # the name twice -- once before projecting, which destroyed whatever
    # already held it, and once after.
    assert sum("gds.graph.drop" in q for q in session.queries) == 0


def test_the_estimate_can_be_taken_without_projecting(measurer):
    session = FakeSession(_answers(**{
        "gds.graph.project.cypher.estimate": [
            {"requiredMemory": "40 MiB", "bytesMin": 1, "bytesMax": 2,
             "nodeCount": 3, "relationshipCount": 4},
        ],
    }))
    out = measurer.projection_measurement(session, "t", estimate_only=True)
    assert out["estimate"]["requiredMemory"] == "40 MiB"
    assert out["projected"] is None
    assert not any("gds.graph.project.cypher($name" in q for q in session.queries)


def test_the_projection_excludes_relationships_with_no_statistics(measurer):
    """``count = 0`` relationships carry no ``avg`` at all.

    A transformation that lost every pair to censoring is written as a
    relationship with no statistics property whatsoever, so a projection
    weighted on ``r.avg`` has to say ``r.count > 0`` or it weights on null.
    """
    assert "r.count > 0" in measurer.PROJECTION_RELATIONSHIPS
    assert "r.avg IS NOT NULL" in measurer.PROJECTION_RELATIONSHIPS


# --------------------------------------------------------------------- watch
def test_the_heap_sampler_writes_as_it_goes(measurer, tmp_path, monkeypatch):
    """The caller stops this when the load finishes, which it cannot predict.

    A sampler that only wrote at the end would be killed with nothing to show.
    """
    used = iter([100 * 1024 * 1024, 900 * 1024 * 1024, 500 * 1024 * 1024])

    class Heaps(FakeSession):
        def run(self, query, **params):
            if "java.lang:type=Memory" in query:
                return [_Record({"heap": {"used": next(used),
                                          "committed": 2147483648}})]
            return []

    monkeypatch.setattr(measurer.time, "sleep", lambda _s: None)
    clock = iter([0.0, 1.0, 2.0, 3.0, 99.0, 99.0, 99.0])
    monkeypatch.setattr(measurer.time, "time", lambda: next(clock))

    output = tmp_path / "heap.json"
    out = measurer.watch_heap(Heaps({}), seconds=10, interval=0, output=output)
    assert out["samples"] == 3
    assert out["peak_used_mib"] == pytest.approx(900.0)
    # And the file written mid-run holds the peak seen so far.
    assert json.loads(output.read_text())["peak_used_mib"] == pytest.approx(900.0)


def test_a_sampler_that_saw_nothing_reports_nothing(measurer, monkeypatch):
    monkeypatch.setattr(measurer.time, "sleep", lambda _s: None)
    clock = iter([0.0, 5.0, 5.0])
    monkeypatch.setattr(measurer.time, "time", lambda: next(clock))
    out = measurer.watch_heap(FakeSession({}), seconds=1, interval=0)
    assert out == {"samples": 0, "peak_used_bytes": None,
                   "peak_used_mib": None, "mean_used_mib": None}


# ------------------------------------------------------------------- session
def test_a_driver_without_notification_filtering_still_works(measurer):
    """Filtering the notifications is cosmetic and must not be a hard dependency."""
    class OldDriver:
        def __init__(self):
            self.calls = []

        def session(self, **kwargs):
            self.calls.append(kwargs)
            if "notifications_disabled_classifications" in kwargs:
                raise TypeError("unexpected keyword argument")
            return "session"

    from mmp_kg.settings import Settings

    driver = OldDriver()
    assert measurer._session(driver, Settings()) == "session"
    assert len(driver.calls) == 2


# ---------------------------------------------------------- integration test
@pytest.fixture
def live_session():
    from mmp_kg.settings import Settings
    from mmp_kg.utils import neo4j_loader

    settings = Settings()
    try:
        driver = neo4j_loader.connect(settings)
    except Exception as exc:  # noqa: BLE001 - any connectivity failure means skip
        message = f"No Neo4j available ({type(exc).__name__}: {exc})."
        if os.environ.get("MMPKG_REQUIRE_NEO4J"):
            pytest.fail(f"{message} MMPKG_REQUIRE_NEO4J is set, so this is a failure.")
        pytest.skip(f"{message} Set MMPKG_NEO4J_* to run it.")
    with driver.session(database=settings.neo4j_database) as session:
        yield session
    driver.close()


def test_the_totals_match_a_direct_count_on_a_live_server(measurer, live_session):
    """The per-label sum has to equal the whole graph, or a label was missed."""
    out = measurer.graph_measurement(live_session, "live")
    direct = live_session.run("MATCH (n) RETURN count(n) AS n").single()["n"]
    assert out["total_nodes"] == direct
    direct_rels = live_session.run(
        "MATCH ()-[r]->() RETURN count(r) AS n"
    ).single()["n"]
    assert out["total_relationships"] == direct_rels
    assert out["settings"]["server.memory.heap.max_size"]


# ------------------------------------------- the projection's own lifecycle
def test_a_graph_this_run_did_not_create_is_left_alone(measurer):
    """A measurement tool must not delete someone else's projection.

    The name was dropped before projecting, so an existing graph of that name
    disappeared -- including on a successful run, and including a concurrent
    run's, because the default name was a constant shared by every invocation.
    """
    session = FakeSession(_answers(**{
        "gds.graph.project.cypher.estimate": [
            {"requiredMemory": "40 MiB", "bytesMin": 1, "bytesMax": 2,
             "nodeCount": 3, "relationshipCount": 4},
        ],
        "gds.graph.exists": [{"exists": True}],
    }))
    out = measurer.projection_measurement(session, "someone-elses-graph")

    assert "already exists" in out["error"]
    assert out["projected"] is None
    assert not any("gds.graph.drop" in q for q in session.queries)
    assert not any("gds.graph.project.cypher(" in q for q in session.queries)


def test_a_failure_reading_the_heap_still_drops_this_run_s_projection(measurer):
    """Cleanup cannot depend on a telemetry call succeeding.

    ``heap_use`` is a JMX call and can fail by itself. It ran in the same
    ``finally`` as the drop and before it, so its failure left the projection
    behind -- which the next run would then have refused, or, before this
    change, silently destroyed.
    """
    session = FakeSession(
        _answers(**{
            "gds.graph.project.cypher.estimate": [
                {"requiredMemory": "40 MiB", "bytesMin": 1, "bytesMax": 2,
                 "nodeCount": 3, "relationshipCount": 4},
            ],
            "gds.graph.exists": [{"exists": False}],
            "gds.graph.project.cypher(": [
                {"nodeCount": 3, "relationshipCount": 4, "projectMillis": 10},
            ],
            "gds.graph.list": [
                {"graphName": "t", "memoryUsage": "25 MiB", "sizeInBytes": 1},
            ],
        }),
        fail="java.lang:type=Memory",
    )
    with pytest.raises(RuntimeError):
        measurer.projection_measurement(session, "t")

    assert sum("gds.graph.drop" in q for q in session.queries) == 1


def test_the_default_projection_name_is_unique_to_the_invocation(
    measurer, monkeypatch
):
    """Two names must differ even with the clock and the process id fixed.

    A name built from the process id and the second collided whenever two
    calls fell in the same second, and containers sharing a GDS server can
    share a process id. The collision was then caught by the existence check
    rather than destroying anything, but it failed a measurement for no
    reason. So the test holds both of those constant: whatever remains has to
    be what makes the name unique.
    """
    monkeypatch.setattr(measurer.os, "getpid", lambda: 4242)
    monkeypatch.setattr(measurer.time, "time", lambda: 1_700_000_000.0)
    names = {measurer._unique_name() for _ in range(50)}

    assert len(names) == 50
    for name in names:
        assert name.startswith("mmpkg-scale-test-4242-1700000000-")
