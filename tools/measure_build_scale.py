#!/usr/bin/env python3
"""Measure what a build costs, so the next one can be sized before it is run.

Loading more documents into this graph grows it faster than the compound count
suggests -- a single-document build of ``CHEMBL3301361`` already produces
674,873 ``MMP_RULE_ENVIRONMENT`` relationships -- and the figures that decide
whether a larger build is possible are not in the loader's report. Two of them
are not reported anywhere: the store's size on disk, and whether a GDS
projection still fits in the configured heap.

Every count here is read **from Neo4j by Cypher**, never from the loader. Not
because the loader cannot be trusted -- it counts the input rows its query
matched and raises on a shortfall -- but because the two count different
things: several input rows can merge into one relationship, so the rows written
and the relationships standing differ legitimately, and sizing needs the latter.

Three stages:

``graph``
    Node counts by label and relationship counts by type, the degree of each
    ``Document`` node, the store's size on disk, and the heap and page cache
    the server is configured with.

``projection``
    Whether a GDS projection of the matched-pair graph fits. Reports the
    estimate and, unless ``--estimate-only``, builds it and reports what it
    actually took, then drops it.

``watch``
    Samples heap use at an interval and reports the peak, for running
    alongside a load.

Usage::

    python tools/measure_build_scale.py graph --label one-document -o one.json
    python tools/measure_build_scale.py watch --seconds 600 -o heap.json &
    python tools/measure_build_scale.py projection -o projection.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

from mmp_kg.settings import Settings
from mmp_kg.utils import neo4j_loader

#: Settings worth recording beside a measurement, because a figure measured
#: under one heap says nothing about another.
_SETTINGS_OF_INTEREST = (
    "server.memory.heap.max_size",
    "server.memory.pagecache.size",
    "server.directories.data",
    "server.directories.neo4j_home",
)

#: The projection a matched-pair analysis actually runs on -- fragments joined
#: by rule-environment relationships. Weighted on ``avg``, which is why
#: ``count = 0`` rows have to be filtered out: a relationship written for a
#: transformation that lost every pair to censoring carries no statistics at
#: all, so ``r.avg`` is null on it.
PROJECTION_NODES = "MATCH (n:Fragment) RETURN id(n) AS id"
PROJECTION_RELATIONSHIPS = (
    "MATCH (a:Fragment)-[r:MMP_RULE_ENVIRONMENT]->(b:Fragment) "
    "WHERE r.count > 0 AND r.avg IS NOT NULL "
    "RETURN id(a) AS source, id(b) AS target, r.avg AS weight"
)


def connect(settings: Settings):
    return neo4j_loader.connect(settings)


def _session(driver, settings: Settings):
    """A session that does not warn about labels an empty graph lacks.

    Measuring an empty store is the first half of a before-and-after, and
    asking it for ``:Document`` raises an UNRECOGNIZED notification per query.
    They are correct and useless here, and they bury the measurement.
    """
    try:
        return driver.session(
            database=settings.neo4j_database,
            notifications_disabled_classifications=["UNRECOGNIZED"],
        )
    except (TypeError, ValueError):
        # An older driver without notification filtering; the warnings are
        # noise, not a reason to fail.
        return driver.session(database=settings.neo4j_database)


def _rows(session, query: str, **params) -> list[dict]:
    return [dict(record) for record in session.run(query, **params)]


def graph_measurement(session, label: str | None) -> dict:
    """Everything about the graph as it now stands, read with Cypher."""
    settings_seen = {
        row["name"]: row["value"] for row in _rows(
            session,
            "SHOW SETTINGS YIELD name, value WHERE name IN $names RETURN name, value",
            names=list(_SETTINGS_OF_INTEREST),
        )
    }
    nodes = {
        row["label"]: row["n"] for row in _rows(
            session,
            "CALL db.labels() YIELD label "
            "CALL (label) { WITH label MATCH (n) WHERE label IN labels(n) "
            "RETURN count(n) AS n } RETURN label, n ORDER BY label",
        )
    }
    relationships = {
        row["type"]: row["n"] for row in _rows(
            session,
            "CALL db.relationshipTypes() YIELD relationshipType AS type "
            "CALL (type) { WITH type MATCH ()-[r]->() WHERE type(r) = type "
            "RETURN count(r) AS n } RETURN type, n ORDER BY type",
        )
    }
    documents = _rows(
        session,
        "MATCH (d:Document) RETURN d.chembl_id AS document, "
        "COUNT { (d)--() } AS degree ORDER BY degree DESC",
    )
    properties = _rows(
        session,
        "MATCH (p:Property) RETURN p.name AS name, p.base_property AS base_property, "
        "p.scale AS scale ORDER BY name",
    )
    return {
        "label": label,
        "nodes": nodes,
        "relationships": relationships,
        "total_nodes": sum(nodes.values()),
        "total_relationships": sum(relationships.values()),
        "documents": documents,
        "max_document_degree": max((d["degree"] for d in documents), default=0),
        "property_columns": len(properties),
        "properties": [p["name"] for p in properties],
        "heap": heap_use(session),
        "settings": settings_seen,
        "store_bytes": store_size(settings_seen),
    }


def heap_use(session) -> dict | None:
    """Heap as the JVM reports it, in bytes."""
    rows = _rows(
        session,
        "CALL dbms.queryJmx('java.lang:type=Memory') YIELD attributes "
        "RETURN attributes.HeapMemoryUsage.value.properties AS heap",
    )
    return rows[0]["heap"] if rows else None


def store_size(settings_seen: dict) -> dict | None:
    """Bytes on disk under the data directory, where it is locally visible.

    Neo4j does not return store space on delete, so a before-and-after
    comparison needs the store recreated rather than the graph emptied -- stop
    the server, remove ``data/databases/<db>`` and ``data/transactions/<db>``,
    and start it again.
    """
    data = settings_seen.get("server.directories.data")
    if not data:
        return None
    root = Path(data)
    if not root.is_absolute():
        home = settings_seen.get("server.directories.neo4j_home")
        if not home:
            return None
        root = Path(home) / data
    if not root.exists():
        # The server is not on this machine, or the path is not readable here.
        return None
    out: dict = {}
    for name in ("databases", "transactions"):
        target = root / name
        out[name] = _tree_bytes(target)
        # Broken down per database, because the figure that matters is the one
        # for the database being measured: the ``system`` database keeps its
        # own store and its own transaction logs under the same two
        # directories, and its logs are not small -- 258 MiB at the end of one
        # measured sequence here. A single total silently folds them in.
        out[f"{name}_by_database"] = {
            child.name: _tree_bytes(child)
            for child in sorted(target.iterdir())
            if child.is_dir()
        } if target.is_dir() else {}
    out["total"] = out["databases"] + out["transactions"]
    out["path"] = str(root)
    return out


def _tree_bytes(target: Path) -> int:
    if not target.exists():
        return 0
    return sum(f.stat().st_size for f in target.rglob("*") if f.is_file())


def _unique_name() -> str:
    """A projection name no concurrent run will be using.

    The default used to be a constant, so two runs of this tool shared one name
    and the second destroyed the first's graph. Neither the clock nor the
    process id fixes that on its own: two calls in the same second produce one
    name, and containers sharing a GDS server can share a process id. The
    uniqueness therefore comes from the random part. The process id and the
    date stay in the name because a leftover graph should say which run made
    it, not because they make it unique.
    """
    return (
        f"mmpkg-scale-test-{os.getpid()}-{int(time.time())}"
        f"-{uuid.uuid4().hex[:12]}"
    )


def _graph_exists(session, name: str) -> bool:
    """Whether the GDS catalog already holds a graph of this name."""
    rows = _rows(session, "CALL gds.graph.exists($name) YIELD exists "
                          "RETURN exists", name=name)
    return bool(rows and rows[0].get("exists"))


def projection_measurement(
    session, name: str, estimate_only: bool = False
) -> dict:
    """Whether the matched-pair projection fits in the configured heap."""
    estimate = _rows(
        session,
        "CALL gds.graph.project.cypher.estimate($nodes, $rels) "
        "YIELD requiredMemory, bytesMin, bytesMax, nodeCount, relationshipCount "
        "RETURN requiredMemory, bytesMin, bytesMax, nodeCount, relationshipCount",
        nodes=PROJECTION_NODES, rels=PROJECTION_RELATIONSHIPS,
    )
    out = {"estimate": estimate[0] if estimate else None, "projected": None,
           "error": None}
    if estimate_only:
        return out

    # The name must not already be taken. Dropping it first, as this did,
    # destroys whatever owns it -- a real projection someone is working with,
    # or a concurrent run's, since the default name used to be shared. A
    # measurement tool has no business deleting a graph it did not make, so a
    # collision is reported and nothing is touched.
    if _graph_exists(session, name):
        out["error"] = (
            f"A projection named {name!r} already exists. This tool will not "
            f"replace a graph it did not create; drop it yourself or pass a "
            f"different --name."
        )
        out["wall_seconds"] = 0.0
        return out

    started = time.time()
    created = False
    try:
        projected = _rows(
            session,
            "CALL gds.graph.project.cypher($name, $nodes, $rels) "
            "YIELD nodeCount, relationshipCount, projectMillis "
            "RETURN nodeCount, relationshipCount, projectMillis",
            name=name, nodes=PROJECTION_NODES, rels=PROJECTION_RELATIONSHIPS,
        )
        created = True
        out["projected"] = projected[0] if projected else None
        out["projected_memory"] = _rows(
            session,
            "CALL gds.graph.list($name) YIELD graphName, memoryUsage, sizeInBytes "
            "RETURN graphName, memoryUsage, sizeInBytes",
            name=name,
        )
    except Exception as exc:  # noqa: BLE001 - the failure is the measurement
        # A projection that does not fit is a result, not a crash. Recording
        # the exception is the point of running this.
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        out["wall_seconds"] = round(time.time() - started, 1)
        # Nested, so that a failure reading the heap -- a JMX call, which can
        # fail on its own -- cannot skip the cleanup and leave this run's
        # projection behind. Only a graph this invocation created is dropped.
        try:
            out["heap_after"] = heap_use(session)
        finally:
            if created:
                _rows(
                    session,
                    "CALL gds.graph.drop($name, false) YIELD graphName",
                    name=name,
                )
    return out


def watch_heap(
    session, seconds: float, interval: float, output: Path | None = None
) -> dict:
    """Sample heap for a while and report the peak, for use during a load.

    The running total is written after every sample rather than at the end,
    because the caller normally stops this when the load it is watching
    finishes -- which is not a time it can know in advance. A sampler that only
    wrote at the end would be killed with nothing to show for it.
    """
    samples: list[int] = []
    deadline = time.time() + seconds
    while time.time() < deadline:
        heap = heap_use(session)
        if heap:
            samples.append(heap["used"])
            if output is not None:
                _emit(_heap_summary(samples), output, quiet=True)
        time.sleep(interval)
    return _heap_summary(samples)


def _heap_summary(used: list[int]) -> dict:
    return {
        "samples": len(used),
        "peak_used_bytes": max(used, default=None),
        "peak_used_mib": round(max(used) / 1024 / 1024, 1) if used else None,
        "mean_used_mib": round(sum(used) / len(used) / 1024 / 1024, 1) if used else None,
    }


def _emit(payload: dict, output: Path | None, quiet: bool = False) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True)
    if output is None:
        print(text)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    if not quiet:
        print(f"-> {output}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    def with_output(subparser):
        # On the subparser rather than the parent, so that ``-o`` may follow
        # the stage name. Declaring it on both would have the subparser's
        # default overwrite a value given before the stage, which reads as the
        # option being ignored.
        subparser.add_argument("-o", "--output", type=Path, default=None,
                               help="Write JSON here instead of printing it.")
        return subparser

    graph = with_output(sub.add_parser(
        "graph", help="Counts, degrees, store size, heap."))
    graph.add_argument("--label", default=None,
                       help="A name for this measurement, carried into the JSON.")

    projection = with_output(sub.add_parser(
        "projection", help="Whether the GDS projection fits in the heap."))
    projection.add_argument("--name", default=None,
                            help="Name for the projected graph; dropped "
                                 "afterwards. Default: a name unique to this "
                                 "invocation, so concurrent runs cannot "
                                 "collide.")
    projection.add_argument("--estimate-only", action="store_true",
                            help="Report the estimate without projecting.")

    watch = with_output(sub.add_parser(
        "watch", help="Sample heap use and report the peak."))
    watch.add_argument("--seconds", type=float, default=300.0)
    watch.add_argument("--interval", type=float, default=2.0)

    args = parser.parse_args(argv)
    settings = Settings()
    driver = connect(settings)
    try:
        with _session(driver, settings) as session:
            if args.stage == "graph":
                payload = graph_measurement(session, args.label)
            elif args.stage == "projection":
                payload = projection_measurement(
                    session, args.name or _unique_name(), args.estimate_only
                )
            else:
                payload = watch_heap(
                    session, args.seconds, args.interval, args.output
                )
    finally:
        driver.close()
    _emit(payload, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
