"""Reading the graph out as frames a model can be built from.

The live tests here open the *configured* database, which may hold a real
build, so they assert that what they wrote is present rather than asserting a
count over the whole graph, and they clean up in a fixture finalizer scoped to
the exact keys they wrote.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from mmp_kg.ml import export, splits
from mmp_kg.settings import Settings
from mmp_kg.utils import neo4j_loader

PREFIX = "mmpkg-test-mlexport-"


# --------------------------------------------------------------- unit tests
def test_the_rule_environment_key_is_the_rule_key_without_the_property():
    """The join between ``MMP_RULE_ENVIRONMENT`` and ``MEASURED_PAIR``.

    ``rule_key`` is ``from>>to|smarts|radius|property_name`` and
    ``rule_environment_key`` is the same string without the property, so the
    two join once the last field is removed. Splitting from the right is safe
    because a property column name is sanitised to ``[A-Za-z0-9_.+-]``.
    """
    frame = pd.DataFrame(
        {"rule_key": ["[*:1]F>>[*:1]Cl|[#6]|3|3301363_LogD7.4_none_none_log"]}
    )
    keyed = export._add_rule_environment_key(frame)
    assert keyed["rule_environment_key"].iloc[0] == "[*:1]F>>[*:1]Cl|[#6]|3"


def test_an_empty_statistics_frame_still_gains_the_key_column():
    keyed = export._add_rule_environment_key(pd.DataFrame(columns=["rule_key"]))
    assert "rule_environment_key" in keyed.columns
    assert keyed.empty


def test_a_property_with_no_endpoint_falls_back_to_its_assay():
    """A graph loaded before the endpoint decomposition existed carries no
    endpoint key. Grouping those by assay keeps them separate, where mapping
    them all to one missing value would pool every such column into one."""
    graph = export.GraphExport(
        compounds=pd.DataFrame(),
        deltas=pd.DataFrame(
            [{"from_id": "A1", "to_id": "A2", "property_name": "old_log",
              "base_property": "old", "document_key": "d", "delta": 1.0}]
        ),
        pair_rules=pd.DataFrame(),
        rule_statistics=pd.DataFrame(),
        scaffolds=pd.DataFrame(),
        documents=pd.DataFrame(),
        properties=pd.DataFrame(
            [{"name": "old_log", "base_property": "old", "scale": "log",
              "endpoint_key": None}]
        ),
        values=pd.DataFrame(),
        counts={},
    )
    assert graph.endpoint_of()["old_log"] == "old"
    assert graph.with_endpoints()["endpoint_key"].iloc[0] == "old"


def test_the_endpoint_join_is_on_the_scaled_column_name():
    """Both scales of one column point at one endpoint, so a ``log`` delta and
    the same delta on ``raw`` must resolve to the same endpoint."""
    graph = export.GraphExport(
        compounds=pd.DataFrame(),
        deltas=pd.DataFrame(
            [{"from_id": "A1", "to_id": "A2", "property_name": "cl_log",
              "base_property": "cl", "document_key": "d", "delta": 1.0},
             {"from_id": "A1", "to_id": "A2", "property_name": "cl",
              "base_property": "cl", "document_key": "d", "delta": 2.0}]
        ),
        pair_rules=pd.DataFrame(),
        rule_statistics=pd.DataFrame(),
        scaffolds=pd.DataFrame(),
        documents=pd.DataFrame(),
        properties=pd.DataFrame(
            [{"name": "cl_log", "base_property": "cl", "scale": "log",
              "endpoint_key": "CL|mL.min-1.g-1|Homo sapiens"},
             {"name": "cl", "base_property": "cl", "scale": "raw",
              "endpoint_key": "CL|mL.min-1.g-1|Homo sapiens"}]
        ),
        values=pd.DataFrame(),
        counts={},
    )
    assert graph.with_endpoints()["endpoint_key"].nunique() == 1


def test_the_label_derived_statistics_name_every_statistic_of_the_deltas():
    """``count`` and ``censored_pairs`` are counts of pairs, not functions of
    their values, so they are deliberately absent from the list."""
    assert "avg" in export.LABEL_DERIVED_STATISTICS
    assert "count" not in export.LABEL_DERIVED_STATISTICS
    assert "censored_pairs" not in export.LABEL_DERIVED_STATISTICS


# -------------------------------------------------------- integration tests
@pytest.fixture
def live_driver():
    settings = Settings()
    try:
        driver = neo4j_loader.connect(settings)
    except Exception as exc:  # noqa: BLE001 - any connectivity failure means skip
        message = f"No Neo4j available ({type(exc).__name__}: {exc})."
        if os.environ.get("MMPKG_REQUIRE_NEO4J"):
            pytest.fail(f"{message} MMPKG_REQUIRE_NEO4J is set, so this is a failure.")
        pytest.skip(f"{message} Set MMPKG_NEO4J_* to run it.")
    try:
        yield driver, settings
    finally:
        with driver.session(database=settings.neo4j_database) as session:
            session.run(
                "MATCH (a)-[r]-(b) WHERE r.property_name STARTS WITH $p DELETE r",
                p=PREFIX,
            ).consume()
            session.run(
                "MATCH (n) WHERE n.smiles STARTS WITH $p OR n.name STARTS WITH $p "
                "OR n.public_id STARTS WITH $p OR n.chembl_id STARTS WITH $p "
                "OR n.endpoint_key STARTS WITH $p "
                "DETACH DELETE n",
                p=PREFIX,
            ).consume()
        driver.close()


def test_the_statistics_read_is_deterministic_and_filtered(live_driver):
    """Two reads of one graph agree row for row, and the filter is honoured.

    Determinism is asserted because the figures in a report are tied to the
    export they came from: a query whose row order depended on the server would
    make two runs of the same experiment incomparable for no visible reason.
    """
    driver, settings = live_driver
    property_name = f"{PREFIX}p_log"
    other = f"{PREFIX}other_log"

    with driver.session(database=settings.neo4j_database) as session:
        for index, name in enumerate([property_name, property_name, other]):
            session.run(
                """
                MERGE (a:Fragment {smiles: $from_fragment})
                MERGE (b:Fragment {smiles: $to_fragment})
                MERGE (a)-[r:MMP_RULE_ENVIRONMENT {rule_key: $rule_key}]->(b)
                SET r.property_name = $property_name, r.scale = 'log',
                    r.radius = $radius, r.count = 2, r.censored_pairs = 0
                """,
                from_fragment=f"{PREFIX}from{index}",
                to_fragment=f"{PREFIX}to{index}",
                rule_key=f"{PREFIX}from{index}>>{PREFIX}to{index}|{PREFIX}e|{index}|{name}",
                property_name=name,
                radius=index,
            ).consume()

        first = export.read_rule_statistics(
            session, scale="log", properties=[property_name]
        )
        second = export.read_rule_statistics(
            session, scale="log", properties=[property_name]
        )
        both = export.read_rule_statistics(
            session, scale="log", properties=[property_name, other]
        )

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 2
    assert set(first["property_name"]) == {property_name}
    assert len(both) == 3


def test_a_scale_the_graph_does_not_hold_reads_as_no_rows(live_driver):
    """The control for the filter: it selects rather than merely returning
    whatever the graph has."""
    driver, settings = live_driver
    with driver.session(database=settings.neo4j_database) as session:
        session.run(
            """
            MERGE (a:Fragment {smiles: $from_fragment})
            MERGE (b:Fragment {smiles: $to_fragment})
            MERGE (a)-[r:MMP_RULE_ENVIRONMENT {rule_key: $rule_key}]->(b)
            SET r.property_name = $property_name, r.scale = 'log',
                r.radius = 0, r.count = 1, r.censored_pairs = 0
            """,
            from_fragment=f"{PREFIX}sfrom",
            to_fragment=f"{PREFIX}sto",
            rule_key=f"{PREFIX}sfrom>>{PREFIX}sto|{PREFIX}e|0|{PREFIX}s_log",
            property_name=f"{PREFIX}s_log",
        ).consume()
        on_log = export.read_rule_statistics(
            session, scale="log", properties=[f"{PREFIX}s_log"]
        )
        on_raw = export.read_rule_statistics(
            session, scale="raw", properties=[f"{PREFIX}s_log"]
        )
    assert len(on_log) == 1
    assert on_raw.empty


def test_the_export_refuses_a_database_holding_two_builds(live_driver):
    """One database can hold a document indexed on its own and again inside a
    larger set. ``PROPERTY_DELTA``, ``HAS_PROPERTY`` and
    ``MMP_RULE_ENVIRONMENT`` are merged on ``document_key`` as well as their own
    identity, so both copies are stored, and reading them together counts the
    same measurement twice: a rule's training count doubles, a back-off cutoff
    it has not earned is satisfied, and two copies of a compound's value are
    averaged into the properties file. None of that is visible in a metric.
    """
    driver, settings = live_driver
    property_name = f"{PREFIX}twobuilds_log"

    with driver.session(database=settings.neo4j_database) as session:
        for key in (f"{PREFIX}BUILD-A", f"{PREFIX}BUILD-B"):
            session.run(
                """
                MERGE (a:Compound {public_id: $left})
                MERGE (b:Compound {public_id: $right})
                MERGE (a)-[r:PROPERTY_DELTA {property_name: $property_name,
                                             document_key: $document_key}]->(b)
                SET r.scale = 'log', r.base_property = $base, r.delta = 1.0
                """,
                left=f"{PREFIX}L", right=f"{PREFIX}R",
                property_name=property_name,
                base=f"{PREFIX}twobuilds",
                document_key=key,
            ).consume()

    with pytest.raises(ValueError, match="more than one build"):
        export.export_graph(settings, scale="log", driver=driver)

    # Naming one build reads that build. The guard is a refusal to *guess*,
    # not a refusal to read a database that holds more than one.
    chosen = export.export_graph(
        settings, scale="log", driver=driver, document_key=f"{PREFIX}BUILD-A"
    )
    mine = chosen.deltas[chosen.deltas["property_name"] == property_name]
    assert len(mine) == 1
    assert set(mine["document_key"]) == {f"{PREFIX}BUILD-A"}
    assert chosen.provenance["builds_read"] == [f"{PREFIX}BUILD-A"]


def test_the_stored_standardised_scale_is_refused_for_modelling():
    """Trap 2, at the boundary rather than in a comment.

    The stored ``__z`` columns were standardised over every value in the build,
    so a delta on that scale is a function of the held-out values: changing one
    held-out value changes a training label. ``export_graph`` therefore refuses
    the scale outright, and the refusal says what to do instead, because a
    command-line option is no safer than an import.
    """
    assert "z" not in export.MODELLING_SCALES
    assert "z" in export.STORED_STANDARDISED_SCALES
    with pytest.raises(ValueError, match="not a scale a model may be trained on"):
        export.assert_scale_is_safe_for_modelling("z")
    for scale in export.MODELLING_SCALES:
        export.assert_scale_is_safe_for_modelling(scale)


def test_a_held_out_value_moves_a_stored_z_delta_but_not_a_raw_one():
    """Why the scale is refused, measured rather than asserted.

    Four values, one pair, and the only thing that changes between the two
    builds is a value the model would be holding out. The raw delta between the
    training pair is unmoved; the standardised one is a different number.
    """
    import numpy as np

    def z_delta(held_out: float) -> float:
        values = np.array([1.0, 2.0, 5.0, held_out])
        standardised = (values - values.mean()) / values.std(ddof=1)
        return float(standardised[1] - standardised[0])

    # ddof=1, as utils/property_scaling.py:427 computes the stored spread.
    assert z_delta(3.0) == pytest.approx(0.58554004376912, rel=1e-9)
    assert z_delta(300.0) == pytest.approx(0.006726017839817522, rel=1e-9)
    # Nearly a hundredfold, from a value the model never sees. The same
    # training pair on the property's own scale is 1.0 both times.
    assert z_delta(3.0) / z_delta(300.0) == pytest.approx(87.1, rel=1e-2)


def test_another_builds_log_column_does_not_empty_a_raw_build(live_driver):
    """The modelling scale is this build's decision, not the database's.

    ``Property`` nodes are not keyed by a document, so a second build's ``log``
    column for the same base property used to decide the scale for a build
    written with ``--property-scale raw``: its raw rows were dropped in favour
    of log rows it does not have, and the assay lost every label it had. Read
    from the selected build's own measured values instead.
    """
    driver, settings = live_driver
    base = f"{PREFIX}scales"
    raw_column, log_column = base, f"{base}__log"
    mine = f"{PREFIX}RAW-BUILD"
    theirs = f"{PREFIX}LOG-BUILD"
    both = f"{PREFIX}BOTH-BUILD"

    with driver.session(database=settings.neo4j_database) as session:
        session.run(
            """
            MERGE (p:Property {name: $raw_column})
            SET p.base_property = $base, p.scale = 'raw'
            MERGE (q:Property {name: $log_column})
            SET q.base_property = $base, q.scale = 'log'
            """,
            raw_column=raw_column, log_column=log_column, base=base,
        ).consume()
        # ``HAS_PROPERTY`` goes to the ``Property`` node, which is what
        # ``_VALUES`` in src/mmp_kg/ml/export.py matches. Pointed at an
        # ``Endpoint`` instead, every build's value frame comes back empty, the
        # log lookup has nothing to find, and the raw assertion below passes
        # whatever the lookup does -- a test that cannot fail.
        for column, scale, key in (
            (raw_column, "raw", mine),
            (log_column, "log", theirs),
            (raw_column, "raw", both),
            (log_column, "log", both),
        ):
            session.run(
                """
                MERGE (a:Compound {public_id: $left})
                MERGE (b:Compound {public_id: $right})
                MERGE (p:Property {name: $column})
                MERGE (a)-[r:PROPERTY_DELTA {property_name: $column,
                                             document_key: $key}]->(b)
                SET r.scale = $scale, r.base_property = $base, r.delta = 1.0
                MERGE (a)-[v:HAS_PROPERTY {property_name: $column,
                                           document_key: $key}]->(p)
                SET v.scale = $scale, v.base_property = $base, v.value = 1.0
                """,
                left=f"{PREFIX}SL", right=f"{PREFIX}SR",
                column=column, scale=scale, base=base, key=key,
            ).consume()

    # The raw-only build keeps its raw rows, and its values are really there:
    # an empty value frame would satisfy the property assertions by accident.
    chosen = export.export_graph(settings, driver=driver, document_key=mine)
    mine_deltas = chosen.deltas[chosen.deltas["base_property"] == base]
    assert list(mine_deltas["property_name"]) == [raw_column]
    assert list(mine_deltas["scale"]) == ["raw"]
    mine_values = chosen.values[chosen.values["base_property"] == base]
    assert list(mine_values["property_name"]) == [raw_column]
    assert list(mine_values["value"]) == [1.0]

    # A build holding both scales for the same assay still prefers the log
    # column, so the fix narrows where the decision is read, not what it is.
    mixed = export.export_graph(settings, driver=driver, document_key=both)
    mixed_deltas = mixed.deltas[mixed.deltas["base_property"] == base]
    assert list(mixed_deltas["property_name"]) == [log_column]
    assert list(mixed_deltas["scale"]) == ["log"]
    mixed_values = mixed.values[mixed.values["base_property"] == base]
    assert list(mixed_values["property_name"]) == [log_column]


def test_another_builds_document_does_not_move_a_compound_out_of_its_fold(
    live_driver,
):
    """The document split is over the campaigns in the data being modelled.

    A compound measured both in the selected build and somewhere else used to
    take whichever document sorted first by ChEMBL id as its primary. Half the
    time that is the other build's, which puts the compound in a fold of its own
    and makes every pair it belongs to cross the boundary -- so those pairs
    leave the evaluation, and nothing in the output says they went.
    """
    driver, settings = live_driver
    # A build's document_key is its documents' ChEMBL ids joined with "+", as
    # the loader writes it, so a one-document build's key is that document.
    inside, outside = f"{PREFIX}MMM-DOC", f"{PREFIX}AAA-OTHER-DOC"
    key = inside
    compound = f"{PREFIX}DC"

    with driver.session(database=settings.neo4j_database) as session:
        session.run(
            """
            MERGE (c:Compound {public_id: $compound})
            MERGE (d:Document {chembl_id: $inside})
            MERGE (e:Document {chembl_id: $outside})
            MERGE (c)-[:MEASURED_IN]->(d)
            MERGE (c)-[:MEASURED_IN]->(e)
            MERGE (c)-[r:PROPERTY_DELTA {property_name: $column,
                                         document_key: $key}]->(c)
            SET r.scale = 'raw', r.base_property = $column, r.delta = 0.0
            """,
            compound=compound, inside=inside, outside=outside,
            column=f"{PREFIX}docs", key=key,
        ).consume()

    chosen = export.export_graph(settings, driver=driver, document_key=key)
    mine = chosen.documents[chosen.documents["public_id"] == compound]
    assert list(mine["document"]) == [inside]
    assert splits.primary_document(chosen.documents)[compound] == inside
