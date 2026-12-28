"""The mmpdb fragment/index pipeline and the graph export queries."""

from __future__ import annotations

import sqlite3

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
    # CENSORED_SPEC too: the censored rule relationships are written whether or
    # not this export carried a censoring record -- empty where it did not, so
    # an earlier export's cannot be left to stand for this one.
    assert set(frames) == {
        item["query"]
        for item in mmpdb_utils.NODE_EDGE_SPEC + mmpdb_utils.CENSORED_SPEC
    }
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


# ------------------------------------------------------------ matched pairs
#
# "is a matched pair of" is symmetric, and the graph holds one relationship per
# unordered pair. mmpdb's ``pair`` table stores the relation asymmetrically --
# one row per (compound pair, rule environment, constant), ordered by its
# canonicalisation of the rule -- so these check the collapse the export query
# performs, not mmpdb's ordering.

#: public_ids whose lexicographic and numeric orders disagree, so a test that
#: names the expected ``start_id`` pins the documented convention. Real
#: ChEMBL-derived ids are all numeric strings, which is exactly why the
#: distinction would otherwise go unnoticed.
_PAIR_IDS = ("9", "10", "100")

#: ``(rule_environment_id, compound1_id, compound2_id, constant_id)``; the
#: compound ids are 1-based positions in :data:`_PAIR_IDS`.
#:
#: '9' and '10' are a pair in both stored directions and in three contexts
#: between them; '9' and '100' are a pair in one direction only, twice, over
#: two different constants in the same rule environment.
_PAIR_ROWS = (
    (1, 1, 2, 1),    # '9'  -> '10'
    (2, 2, 1, 1),    # '10' -> '9'   -- the reciprocal of the row above
    (3, 1, 2, 1),    # '9'  -> '10'  again, a second context
    (4, 1, 3, 1),    # '9'  -> '100'
    (4, 1, 3, 2),    # '9'  -> '100' again, same environment, other constant
)


def test_matched_pairs_collapse_to_one_edge_per_unordered_pair(pair_mmpdb):
    """Three stored directions over five rows become two undirected edges.

    Exporting mmpdb's own order gave three edges -- '9'->'10', '10'->'9' and
    '9'->'100' -- so the same two compounds carried two relationships and a
    directed query over either returned a subset of the pairs.
    """
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    edges = db.make_query("get_compound_compound_edges")

    pairs = sorted(zip(edges["start_id"], edges["end_id"], strict=True))
    assert pairs == [("10", "9"), ("100", "9")]

    # One row per unordered pair, so no two compounds have two edges.
    assert len(edges) == len({frozenset(p) for p in pairs})


def test_matched_pair_order_is_lexicographic_not_numeric(pair_mmpdb):
    """The documented convention, checked where the two orders disagree.

    ``public_id`` is ``VARCHAR(255)``; a numeric sort would need a CAST that
    collapses every non-numeric id to 0. Which id lands at ``start_id`` has no
    chemical meaning -- the point is that the order is total and stable, so the
    loader's MERGE reproduces it on every re-run.
    """
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    edges = db.make_query("get_compound_compound_edges")

    for start, end in zip(edges["start_id"], edges["end_id"], strict=True):
        assert start <= end                  # lexicographic
        assert int(start) > int(end)         # and deliberately not numeric


def test_matched_pair_context_count_covers_both_directions(pair_mmpdb):
    """``context_count`` is the number of ``pair`` rows the edge stands for."""
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    edges = db.make_query("get_compound_compound_edges")

    counts = dict(zip(
        zip(edges["start_id"], edges["end_id"], strict=True),
        edges["context_count"], strict=True,
    ))
    # '9'/'10': two rows one way and one the other.
    assert counts[("10", "9")] == 3
    # '9'/'100': one rule environment, two constants.
    assert counts[("100", "9")] == 2
    assert sum(counts.values()) == len(_PAIR_ROWS)


def test_matched_pairs_are_undirected_in_the_real_build(built_mmpdb):
    """The same two properties against a database mmpdb built for itself."""
    import sqlite3

    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    edges = frames["get_compound_compound_edges"]
    assert not edges.empty

    pairs = list(zip(edges["start_id"], edges["end_id"], strict=True))
    assert len(pairs) == len({frozenset(p) for p in pairs})
    assert all(start <= end for start, end in pairs)

    with sqlite3.connect(f"file:{built_mmpdb}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT COUNT(*) FROM pair").fetchone()[0]
        unordered = db.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT "
            "MIN(c1.public_id, c2.public_id), MAX(c1.public_id, c2.public_id) "
            "FROM pair p "
            "JOIN compound c1 ON c1.id = p.compound1_id "
            "JOIN compound c2 ON c2.id = p.compound2_id)"
        ).fetchone()[0]

    assert len(edges) == unordered
    # Nothing is dropped by the collapse: every pair row is still accounted for.
    assert int(edges["context_count"].sum()) == rows


# ------------------------------------------------- the environment hierarchy
def _environment_hierarchy(mmpdb_file):
    """The node set and each node's parent, straight from the mmpdb file.

    Read with sqlite3 rather than through the export queries, so the tests
    below check the queries against the database instead of against
    themselves.
    """
    import sqlite3

    with sqlite3.connect(f"file:{mmpdb_file}?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT ef.smarts, ef.parent_smarts FROM environment_fingerprint ef "
            "WHERE ef.id IN (SELECT environment_fingerprint_id FROM rule_environment)"
        ).fetchall()
    return {smarts: parent for smarts, parent in rows}


def test_environment_parent_edges_run_from_child_to_parent(built_mmpdb):
    """The arrow points at the more general context, not away from it."""
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    edges = frames["get_environment_parent_edges"]
    assert not edges.empty

    parent_of = _environment_hierarchy(built_mmpdb)
    for start, end in zip(edges["start_id"], edges["end_id"], strict=True):
        # start_id is the child, so its own parent_smarts names end_id.
        assert parent_of[start] == end
        # The reverse does not hold, which is what makes the direction a
        # convention worth documenting rather than an accident.
        assert parent_of[end] != start


def test_environment_parent_edges_exclude_the_roots(built_mmpdb):
    """mmpdb stores a root's parent as '', which is no environment at all.

    Exported, those rows would be dropped by the loader without an error --
    ``edge_query`` MATCHes both endpoints -- so they are filtered in the query.
    """
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    edges = frames["get_environment_parent_edges"]
    parent_of = _environment_hierarchy(built_mmpdb)
    roots = [s for s, parent in parent_of.items() if parent == ""]

    assert roots, "the hierarchy has to have at least one root to test this"
    assert "" not in set(edges["end_id"])
    assert not set(edges["start_id"]) & set(roots)
    assert len(edges) == len(parent_of) - len(roots)


def test_environment_parent_edges_name_only_environment_nodes(built_mmpdb):
    """Every endpoint exists as a node, so no row can be silently discarded."""
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    nodes = set(frames["get_environment_nodes"]["smarts"])
    edges = frames["get_environment_parent_edges"]
    assert set(edges["start_id"]) <= nodes
    assert set(edges["end_id"]) <= nodes


def test_environment_hierarchy_is_a_forest(built_mmpdb):
    """One parent each, no cycles, and every chain ends at a root.

    Depth in the parent chain is the invariant, not a step in radius: a
    fingerprint can be used at several radii, so a parent is one step out in
    containment and not necessarily one radius smaller.
    """
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    edges = frames["get_environment_parent_edges"]

    parents = {}
    for start, end in zip(edges["start_id"], edges["end_id"], strict=True):
        assert start not in parents, f"{start!r} has more than one parent"
        parents[start] = end

    depths = []
    for child in parents:
        seen, node = set(), child
        while node in parents:
            assert node not in seen, f"cycle through {node!r}"
            seen.add(node)
            node = parents[node]
        # node is now outside the edge set: a root, which has no parent edge.
        assert node not in parents
        depths.append(len(seen))
    assert depths and min(depths) >= 1


def test_environment_node_keeps_parent_smarts_and_gains_no_radius(built_mmpdb):
    """The edge is additional; the string stays, and radius stays off the node.

    A fingerprint is reachable at several radii, so radius is not a function
    of the environment and belongs on ``MMP_RULE_ENVIRONMENT``.
    """
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    nodes = frames["get_environment_nodes"]
    assert "parent_smarts" in nodes.columns
    assert "radius" not in nodes.columns
    assert "radius" in frames["get_fragment_fragment_edges"].columns


def test_a_fingerprint_is_used_at_more_than_one_radius(built_mmpdb):
    """Why radius cannot move onto the node, checked rather than asserted."""
    import sqlite3

    with sqlite3.connect(f"file:{built_mmpdb}?mode=ro", uri=True) as db:
        shared = db.execute(
            "SELECT count(*) FROM (SELECT environment_fingerprint_id "
            "FROM rule_environment GROUP BY environment_fingerprint_id "
            "HAVING count(DISTINCT radius) > 1)"
        ).fetchone()[0]
    assert shared > 0


# A parent that no rule environment uses is not an Environment node, so an
# edge naming it would be dropped by the loader without an error. mmpdb's own
# builds have not produced one, so the case is made here: the two tables the
# hierarchy queries read, and nothing else.
_GAP_SCHEMA = """
CREATE TABLE environment_fingerprint (
    id INTEGER PRIMARY KEY,
    smarts VARCHAR(1024) NOT NULL,
    pseudosmiles VARCHAR(400) NOT NULL,
    parent_smarts VARCHAR(1024) NOT NULL
);
CREATE TABLE rule_environment (
    id INTEGER PRIMARY KEY,
    rule_id INTEGER,
    environment_fingerprint_id INTEGER,
    radius INTEGER,
    num_pairs INTEGER
);
INSERT INTO environment_fingerprint VALUES
    (1, 'root',   '[*:1]',   ''),
    (2, 'child',  '[*:1]C',  'root'),
    (3, 'orphan', '[*:1]CC', 'unused'),
    (4, 'unused', '[*:1]N',  'root'),
    -- The same two pairs again. mmpdb puts no UNIQUE constraint on smarts, and
    -- the graph keys an Environment by it, so these are the same two nodes and
    -- must not export an edge twice or count as two gaps.
    (5, 'child',  '[*:1]C',  'root'),
    (6, 'orphan', '[*:1]CC', 'unused');
-- Every fingerprint but 'unused' is used by a rule environment, so 'unused'
-- is not a node and 'orphan' has a parent the graph does not hold.
INSERT INTO rule_environment VALUES
    (1, 1, 1, 0, 1),
    (2, 1, 2, 1, 1),
    (3, 1, 3, 2, 1),
    (4, 1, 5, 1, 1),
    (5, 1, 6, 2, 1);
"""


@pytest.fixture
def mmpdb_with_an_unused_parent(tmp_path):
    import sqlite3

    path = tmp_path / "gap.mmpdb"
    with sqlite3.connect(path) as db:
        db.executescript(_GAP_SCHEMA)
    return path


def test_an_unused_parent_is_left_out_rather_than_dropped(mmpdb_with_an_unused_parent):
    """The query omits the edge, and the gap query says how many it omitted.

    Each is counted once per *edge*, not once per fingerprint row: the fixture
    records both pairs twice, which the graph would merge into the same two
    nodes.
    """
    db = get_dbase("mmpdb", db_path=mmpdb_with_an_unused_parent)

    nodes = set(db.make_query("get_environment_nodes")["smarts"])
    assert nodes == {"root", "child", "orphan"}      # 'unused' is not a node

    edges = db.make_query("get_environment_parent_edges")
    assert list(zip(edges["start_id"], edges["end_id"], strict=True)) == [
        ("child", "root")
    ]
    assert set(edges["end_id"]) <= nodes

    gaps = db.make_query("get_environment_parent_gaps")
    assert list(zip(gaps["smarts"], gaps["parent_smarts"], strict=True)) == [
        ("orphan", "unused")
    ]


def test_the_gap_is_reported_when_the_export_runs(
    mmpdb_with_an_unused_parent, caplog, tmp_path
):
    """The loader counts rows sent, so a silent omission has to be logged."""
    import logging

    from mmp_kg.settings import Settings

    settings = Settings(temp_dir=tmp_path / "work")
    spec = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] in {"get_environment_nodes", "get_environment_parent_edges"}
    )
    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.mmpdb_utils"):
        mmpdb_utils.export_graph_elements(
            mmpdb_with_an_unused_parent, settings, spec=spec
        )
    assert "1 environment(s) name a parent" in caplog.text


def test_measured_pair_exports_one_row_per_pair_row(pair_mmpdb):
    """``MEASURED_PAIR`` is per ``pair`` row, where ``IS_MMP_OF`` is per pair.

    The same five rows that collapse to two ``IS_MMP_OF`` edges give five
    ``MEASURED_PAIR`` rows, because each is a different transformation context.
    """
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    edges = db.make_query("get_compound_measured_pair_edges")

    assert len(edges) == len(_PAIR_ROWS) == 5
    # mmpdb's own direction is kept, not canonicalised: '10' -> '9' stays that
    # way round, where IS_MMP_OF would store it as ('10', '9') by the ordering
    # convention and nothing else.
    assert sorted(zip(edges["start_id"], edges["end_id"], strict=True)) == [
        ("10", "9"), ("9", "10"), ("9", "10"), ("9", "100"), ("9", "100"),
    ]


def test_measured_pair_is_unique_only_once_the_constant_is_included(pair_mmpdb):
    """The collision the merge key has to avoid.

    Rows 4 and 5 of :data:`_PAIR_ROWS` are the same compound pair in the same
    rule environment over two different constants. Keyed on (pair, rule
    environment) they are one relationship and one row is lost; the constant is
    what separates them. In the database built from CHEMBL3301361 this is 197
    groups and 383 rows.
    """
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    edges = db.make_query("get_compound_measured_pair_edges")

    without = {
        (s, e, k) for s, e, k in zip(
            edges["start_id"], edges["end_id"], edges["rule_environment_key"],
            strict=True,
        )
    }
    with_constant = {
        (s, e, k, c) for s, e, k, c in zip(
            edges["start_id"], edges["end_id"], edges["rule_environment_key"],
            edges["constant"], strict=True,
        )
    }
    assert len(without) == 4           # two rows collide
    assert len(with_constant) == 5     # the constant separates them
    assert len(with_constant) == len(edges)


def test_measured_pair_carries_the_transformation(pair_mmpdb):
    """Each row names what changed, where, and against which constant part."""
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    edges = db.make_query("get_compound_measured_pair_edges")

    for column in ("rule_environment_key", "constant", "rule_smiles",
                   "environment_smarts", "environment_pseudosmiles", "radius"):
        assert column in edges.columns, column
        assert edges[column].notna().all(), column

    # The two rows of rule environment 4 differ in the constant and in nothing
    # else, which is the whole point of including it in the key.
    env4 = edges[edges["rule_environment_key"].str.contains("from4>>")]
    assert len(env4) == 2
    assert set(env4["constant"]) == {"[*:1]constant1", "[*:1]constant2"}
    assert set(env4["rule_smiles"]) == {"[*:1]from4>>[*:1]to4"}
    assert set(env4["environment_smarts"]) == {"[#0;env4]"}

    # The key is the rule, the environment and the radius -- not the property
    # name, which only a rule *statistic* is per.
    row = edges.iloc[0]
    assert row["rule_environment_key"] == (
        f"{row['rule_smiles']}|{row['environment_smarts']}|{row['radius']}"
    )


def test_measured_pair_keeps_every_radius(pair_mmpdb):
    """Radii are stored per radius and never aggregated.

    Two rule environments over the same rule at different radii are two
    relationships, because an analysis weighting across radii needs both.
    """
    rows = ((1, 1, 2, 1), (2, 1, 2, 1))
    db = get_dbase("mmpdb", db_path=pair_mmpdb(
        _PAIR_IDS, rows, radii={1: 0, 2: 3}))
    edges = db.make_query("get_compound_measured_pair_edges")

    assert len(edges) == 2
    assert sorted(edges["radius"]) == [0, 3]
    assert len(set(edges["rule_environment_key"])) == 2


def test_a_pair_with_no_constant_is_refused_not_dropped(pair_mmpdb, tmp_path):
    """A row the inner join would drop is named, not lost.

    ``pair.constant_id`` is the one of the four columns mmpdb leaves nullable --
    ``constant_id INTEGER REFERENCES constant_smiles(id)``, against NOT NULL on
    the other three -- so a row can name no constant, or a constant the database
    does not hold. ``MEASURED_PAIR`` is keyed on the constant, so such a row can
    be neither exported nor written: the join drops it with nothing raised, and
    a LEFT JOIN would write a null merge key.

    Nothing downstream would show the loss. ``IS_MMP_OF``'s ``context_count``
    comes from ``pair`` alone and still counts the missing context, so the graph
    claims more contexts than it holds, and the loader cannot catch it either --
    the row is gone before any batch is sent.
    """
    path = pair_mmpdb(("A", "B"), [(1, 1, 2, None)])
    db = get_dbase("mmpdb", db_path=path)

    # The export itself drops it, which is the whole problem.
    assert len(db.make_query("get_compound_measured_pair_edges")) == 0
    # while IS_MMP_OF still counts the context
    assert list(db.make_query("get_compound_compound_edges")["context_count"]) == [1]

    with pytest.raises(mmpdb_utils.UnresolvableConstant) as excinfo:
        mmpdb_utils.require_resolvable_constants(db)

    message = str(excinfo.value)
    assert "pair id 1" in message            # the offending row is named
    assert "A -> B" in message
    assert "IS_MMP_OF would still count" in message


def test_the_export_refuses_a_pair_with_no_constant(pair_mmpdb, settings):
    """The check runs as part of the export, not only when called directly."""
    path = pair_mmpdb(("A", "B"), [(1, 1, 2, 1), (2, 1, 2, None)])
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                 if i["query"] == mmpdb_utils.MEASURED_PAIR_QUERY)

    with pytest.raises(mmpdb_utils.UnresolvableConstant, match="pair id 2"):
        mmpdb_utils.export_graph_elements(path, settings, spec=spec)


def test_a_complete_export_passes_the_constant_check(pair_mmpdb):
    """The guard does not fire on rows that do resolve."""
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    mmpdb_utils.require_resolvable_constants(db)   # must not raise
    assert len(db.make_query("get_compound_measured_pair_edges")) == len(_PAIR_ROWS)


def test_a_pair_whose_constant_was_deleted_is_refused_too(pair_mmpdb):
    """A dangling constant id is caught as well as a null one.

    The two are different faults -- a null means mmpdb recorded no constant, a
    dangling id means the ``constant_smiles`` row is gone -- but both make the
    export's inner join drop the row, so both must be refused. The guard catches
    them together because it LEFT JOINs and asks for ``cs.id IS NULL``, which is
    true in either case. Pinned here so that narrowing the check to
    ``p.constant_id IS NULL`` would fail rather than quietly stop catching this
    one.
    """
    path = pair_mmpdb(("A", "B"), [(1, 1, 2, 1), (2, 1, 2, 2)])
    with sqlite3.connect(path) as conn:          # leave pair 2 pointing at nothing
        conn.execute("DELETE FROM constant_smiles WHERE id = 2")
    db = get_dbase("mmpdb", db_path=path)

    assert list(db.make_query("get_pairs_with_unresolvable_constants")["pair_id"]) == [2]
    assert len(db.make_query("get_compound_measured_pair_edges")) == 1   # dropped

    with pytest.raises(mmpdb_utils.UnresolvableConstant, match="pair id 2"):
        mmpdb_utils.require_resolvable_constants(db)


# --------------------------------------------------- scaffolds (constants)
#
# mmpdb's ``constant_smiles`` table holds the part of each matched pair that
# does *not* change -- the scaffold the two compounds share. The graph reached
# it only as a string property on MEASURED_PAIR, which two compounds cannot be
# joined on, so "compounds linked through the scaffolds they share" was not
# true of the graph.


def test_constant_nodes_are_the_constants_some_pair_uses(pair_mmpdb):
    """One node per constant a pair holds, keyed on the SMILES."""
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    nodes = db.make_query("get_constant_nodes")

    assert sorted(nodes["smiles"]) == ["[*:1]constant1", "[*:1]constant2"]
    assert nodes["smiles"].is_unique


def test_a_constant_no_pair_uses_is_not_a_node(pair_mmpdb):
    """mmpdb writes ``constant_smiles`` during fragmentation, before indexing
    decides which fragmentations become pairs, so the table can hold a constant
    no pair uses. It would be a node with no compound attached to it."""
    path = pair_mmpdb(_PAIR_IDS, _PAIR_ROWS)
    with sqlite3.connect(path) as conn:
        conn.execute("INSERT INTO constant_smiles VALUES (99, '[*:1]unused')")
    db = get_dbase("mmpdb", db_path=path)

    assert "[*:1]unused" not in set(db.make_query("get_constant_nodes")["smiles"])


def test_both_compounds_of_a_pair_hold_its_constant(pair_mmpdb):
    """That is what a matched pair is, so a ``pair`` row gives two links.

    The export is a UNION of the two endpoints rather than a join on one; a
    join on ``compound1_id`` alone would silently halve the links and leave
    every compound that is only ever a ``compound2`` with none.
    """
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    links = sorted(zip(
        db.make_query("get_compound_constant_edges")["start_id"],
        db.make_query("get_compound_constant_edges")["end_id"],
        strict=True,
    ))

    # '9' and '10' are paired over constant 1; '9' and '100' over constants 1
    # and 2. Five pair rows, six distinct (compound, scaffold) links.
    assert links == [
        ("10", "[*:1]constant1"),
        ("100", "[*:1]constant1"),
        ("100", "[*:1]constant2"),
        ("9", "[*:1]constant1"),
        ("9", "[*:1]constant2"),
    ]


def test_holding_a_scaffold_is_recorded_once_per_compound(pair_mmpdb):
    """A compound holds one scaffold across however many pairs, environments
    and partners, and "holds this scaffold" is one fact however many rows
    record it. The per-context detail is MEASURED_PAIR's."""
    db = get_dbase("mmpdb", db_path=pair_mmpdb(_PAIR_IDS, _PAIR_ROWS))
    links = db.make_query("get_compound_constant_edges")

    assert len(links) == len(links.drop_duplicates(["start_id", "end_id"]))
    # Constant 1 is held in four of the five pair rows, by three compounds.
    held = links[links["end_id"] == "[*:1]constant1"]
    assert sorted(held["start_id"]) == ["10", "100", "9"]


def test_a_pair_whose_constant_has_no_smiles_is_refused(pair_mmpdb):
    """The third case the guard has to catch now the constant is a node.

    ``constant_smiles.smiles`` is nullable in mmpdb's schema -- "smiles
    VARCHAR(255)", with no NOT NULL -- so a row can resolve and still give no
    SMILES. ``MEASURED_PAIR`` would carry a null in its merge key and
    ``get_constant_nodes`` would be asked for a node keyed on nothing, which
    Neo4j's uniqueness constraint does not constrain.
    """
    path = pair_mmpdb(("A", "B"), [(1, 1, 2, 1), (2, 1, 2, 2)])
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE constant_smiles SET smiles = NULL WHERE id = 2")
    db = get_dbase("mmpdb", db_path=path)

    gaps = db.make_query("get_pairs_with_unresolvable_constants")
    assert list(gaps["pair_id"]) == [2]
    # It resolves -- the row is there -- which is what distinguishes this case
    # from a dangling id, and the refusal says so.
    assert list(gaps["resolves"]) == [1]

    with pytest.raises(mmpdb_utils.UnresolvableConstant) as excinfo:
        mmpdb_utils.require_resolvable_constants(db)
    assert "whose smiles is NULL" in str(excinfo.value)

    # And the node and link exports leave it out rather than keying on nothing.
    assert list(db.make_query("get_constant_nodes")["smiles"]) == ["[*:1]constant1"]
    assert set(db.make_query("get_compound_constant_edges")["end_id"]) == {
        "[*:1]constant1"
    }


def test_the_constant_export_is_guarded_too(pair_mmpdb, settings):
    """The check runs for the scaffold export, not only for MEASURED_PAIR."""
    path = pair_mmpdb(("A", "B"), [(1, 1, 2, 1), (2, 1, 2, None)])
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                 if i["query"] == mmpdb_utils.CONSTANT_EDGE_QUERY)

    with pytest.raises(mmpdb_utils.UnresolvableConstant, match="pair id 2"):
        mmpdb_utils.export_graph_elements(path, settings, spec=spec)


def test_the_scaffold_node_export_alone_is_guarded_too(pair_mmpdb, settings):
    """A spec holding only the scaffold nodes is guarded as well.

    The node query filters a NULL ``smiles`` out before anything can see it, so
    a caller exporting just the scaffold list would otherwise get a list short
    by exactly the unkeyable rows, with nothing said -- where the same database
    exported as links raises. Both now raise.
    """
    path = pair_mmpdb(("A", "B"), [(1, 1, 2, 1), (2, 1, 2, 2)])
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE constant_smiles SET smiles = NULL WHERE id = 2")
    spec = tuple(i for i in mmpdb_utils.GRAPH_SPEC
                 if i["query"] == mmpdb_utils.CONSTANT_NODE_QUERY)
    assert len(spec) == 1

    with pytest.raises(mmpdb_utils.UnresolvableConstant, match="pair id 2"):
        mmpdb_utils.export_graph_elements(path, settings, spec=spec)


def test_the_scaffold_links_match_the_database(built_mmpdb):
    """Against a database mmpdb built for itself, checked against ``pair``."""
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    nodes = frames["get_constant_nodes"]
    links = frames["get_compound_constant_edges"]
    assert not nodes.empty and not links.empty

    with sqlite3.connect(f"file:{built_mmpdb}?mode=ro", uri=True) as db:
        used = {row[0] for row in db.execute(
            "SELECT DISTINCT cs.smiles FROM constant_smiles cs "
            "WHERE cs.id IN (SELECT constant_id FROM pair)")}
        expected = {tuple(row) for row in db.execute(
            "SELECT c.public_id, cs.smiles FROM pair p "
            "JOIN compound c ON c.id = p.compound1_id "
            "JOIN constant_smiles cs ON cs.id = p.constant_id "
            "UNION "
            "SELECT c.public_id, cs.smiles FROM pair p "
            "JOIN compound c ON c.id = p.compound2_id "
            "JOIN constant_smiles cs ON cs.id = p.constant_id")}

    assert set(nodes["smiles"]) == used
    assert set(zip(links["start_id"], links["end_id"], strict=True)) == {
        (str(pid), smiles) for pid, smiles in expected
    }
# -------------------------------------------------- compound property values
#
# mmpdb's ``compound_property`` table holds the values ``mmpdb index`` was
# given, one row per (compound, property). Until this export existed the graph
# held the rule statistics computed from those values and not the values
# themselves.

#: ``(public_ids, property_names, values)`` for :func:`property_mmpdb`.
#: ``acid_pKa_none_none`` is measured for neither compound, which is the case a
#: real build cannot be made to produce on demand.
_PROPERTY_IDS = ("9", "10")
_PROPERTY_NAMES = (
    "1_logD_none_none",
    "1_logD_none_none__z",
    "acid_pKa_none_none",
)
_PROPERTY_VALUES = (
    (1, 1, 2.5),      # '9'  logD raw
    (1, 2, -0.75),    # '9'  logD z
    (2, 1, 3.5),      # '10' logD raw
    (2, 2, 0.75),     # '10' logD z
)


def test_property_nodes_cover_every_property_name(property_mmpdb):
    """One node per ``property_name`` row, keyed on the name."""
    db = get_dbase("mmpdb", db_path=property_mmpdb(
        _PROPERTY_IDS, _PROPERTY_NAMES, _PROPERTY_VALUES))
    nodes = db.make_query("get_property_nodes")

    assert sorted(nodes["name"]) == sorted(_PROPERTY_NAMES)
    assert nodes["name"].is_unique


def test_a_property_with_no_measurement_is_still_a_node(property_mmpdb):
    """A name no compound has a value for is exported, not filtered out.

    In the database built from CHEMBL3301361 that is 2 of the 39 names. The
    alternative -- exporting only the names in ``compound_property`` -- makes
    the graph disagree with the database about how many properties the build
    defined, and says nothing about the two it dropped.
    """
    db = get_dbase("mmpdb", db_path=property_mmpdb(
        _PROPERTY_IDS, _PROPERTY_NAMES, _PROPERTY_VALUES))
    nodes = db.make_query("get_property_nodes")
    edges = db.make_query("get_compound_property_edges")

    assert "acid_pKa_none_none" in set(nodes["name"])
    assert "acid_pKa_none_none" not in set(edges["end_id"])


def test_property_nodes_carry_the_base_property_and_scale(property_mmpdb):
    """Split from the key, so a query can ask for one scale without matching
    suffixes in Cypher. The node's name is its key, where every other frame
    carries the property name as ``property_name``; the spec says which column
    to split."""
    from mmp_kg.utils import property_scaling

    db = get_dbase("mmpdb", db_path=property_mmpdb(
        _PROPERTY_IDS, _PROPERTY_NAMES, _PROPERTY_VALUES))
    nodes = property_scaling.annotate_property_scale(
        db.make_query("get_property_nodes"), "name"
    )
    by_name = dict(zip(nodes["name"], zip(
        nodes["base_property"], nodes["scale"], strict=True), strict=True))
    assert by_name["1_logD_none_none"] == ("1_logD_none_none", "raw")
    assert by_name["1_logD_none_none__z"] == ("1_logD_none_none", "z")

    spec = {item["query"]: item for item in mmpdb_utils.NODE_EDGE_SPEC}
    assert spec["get_property_nodes"]["scale_column"] == "name"


def test_measurements_are_one_relationship_per_value(property_mmpdb):
    """One row per ``compound_property`` row, carrying the value itself."""
    db = get_dbase("mmpdb", db_path=property_mmpdb(
        _PROPERTY_IDS, _PROPERTY_NAMES, _PROPERTY_VALUES))
    edges = db.make_query("get_compound_property_edges")

    assert len(edges) == len(_PROPERTY_VALUES) == 4
    measured = {
        (start, end): value for start, end, value in zip(
            edges["start_id"], edges["end_id"], edges["value"], strict=True)
    }
    assert measured == {
        ("9", "1_logD_none_none"): 2.5,
        ("9", "1_logD_none_none__z"): -0.75,
        ("10", "1_logD_none_none"): 3.5,
        ("10", "1_logD_none_none__z"): 0.75,
    }
    # (compound, property) is the identity, so the loader needs no merge key
    # beyond the two endpoints and the document set.
    assert len(measured) == len(edges)


def test_measurements_carry_the_raw_value_unchanged(built_mmpdb):
    """Against a database mmpdb built for itself.

    The raw scale must stay readable: it is the ChEMBL number, and the
    ``__log`` and ``__z`` names are transforms of it. Checked against
    ``compound_property`` rather than against the export's own other rows.
    """
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    edges = frames["get_compound_property_edges"]
    assert not edges.empty

    with sqlite3.connect(f"file:{built_mmpdb}?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT c.public_id, pn.name, cp.value FROM compound_property cp "
            "JOIN compound c ON c.id = cp.compound_id "
            "JOIN property_name pn ON pn.id = cp.property_name_id"
        ).fetchall()
        names = db.execute("SELECT COUNT(*) FROM property_name").fetchone()[0]

    assert len(edges) == len(rows)
    assert len(frames["get_property_nodes"]) == names
    exported = {
        (start, end): value for start, end, value in zip(
            edges["start_id"], edges["end_id"], edges["value"], strict=True)
    }
    assert exported == {(str(pid), name): value for pid, name, value in rows}

    raw = edges[edges["scale"] == "raw"]
    assert not raw.empty
    # The raw rows are the plain names, with no scale suffix on them.
    assert set(raw["property_name"]) == set(raw["base_property"])


def test_measurements_are_annotated_with_their_scale(built_mmpdb):
    """``base_property`` and ``scale`` reach the frame through the export."""
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    edges = frames["get_compound_property_edges"]

    assert {"base_property", "scale", "value"} <= set(edges.columns)
    assert set(edges["scale"]) == {"raw", "log", "z"}
    assert set(edges["base_property"]) <= {"1_logD_none_none", "2_SOL_none_none"}
    # Every measurement has a value; the column is NOT NULL in mmpdb's schema.
    assert edges["value"].notna().all()


def test_a_compound_measured_twice_for_one_property_is_refused(property_mmpdb):
    """mmpdb indexes ``(compound_id, property_name_id)`` but does not make it
    unique, so two rows for one key are possible in a database built by other
    means. Both would reach the same ``HAS_PROPERTY`` MERGE under the same
    ``document_key`` and the second value would replace the first, with the
    loader's own count -- input rows whose endpoints matched -- reporting a
    complete load either way. The export refuses instead of picking a winner.
    """
    duplicated = _PROPERTY_VALUES + ((1, 1, 4.0),)  # '9' logD raw, again
    path = property_mmpdb(_PROPERTY_IDS, _PROPERTY_NAMES, duplicated)
    db = get_dbase("mmpdb", db_path=path)

    found = db.make_query("get_duplicate_compound_properties")
    assert len(found) == 1
    assert found.iloc[0]["public_id"] == "9"
    assert found.iloc[0]["property_name"] == "1_logD_none_none"
    assert found.iloc[0]["rows_held"] == 2
    assert found.iloc[0]["lowest_value"] == 2.5
    assert found.iloc[0]["highest_value"] == 4.0

    with pytest.raises(mmpdb_utils.DuplicateMeasurement) as excinfo:
        mmpdb_utils.require_unique_measurements(db)
    message = str(excinfo.value)
    # The offending ids, so the database can be fixed without a second query.
    assert "9" in message and "1_logD_none_none" in message
    assert "2.5" in message and "4.0" in message


def test_the_export_refuses_a_duplicated_measurement(property_mmpdb, monkeypatch):
    """The guard is wired into the export, not merely available to call.

    The spec is cut down to the property elements so the fixture's tables are
    enough; the check fires because the measurement export is in the spec.
    """
    duplicated = _PROPERTY_VALUES + ((2, 2, -9.0),)  # '10' logD z, again
    path = property_mmpdb(_PROPERTY_IDS, _PROPERTY_NAMES, duplicated)
    spec = tuple(
        item for item in mmpdb_utils.NODE_EDGE_SPEC
        if item["query"] in {"get_property_nodes", "get_compound_property_edges"}
    )
    assert len(spec) == 2

    with pytest.raises(mmpdb_utils.DuplicateMeasurement):
        mmpdb_utils.export_graph_elements(path, spec=spec)


def test_the_built_database_holds_one_value_per_compound_and_property(built_mmpdb):
    """The guard passes on a database this pipeline built, as it must: the
    properties file is pivoted to one value per (compound, property) before
    ``mmpdb index`` ever sees it."""
    db = get_dbase("mmpdb", db_path=built_mmpdb)

    assert db.make_query("get_duplicate_compound_properties").empty
    mmpdb_utils.require_unique_measurements(db)  # does not raise


# ----------------------------------------------------- per-pair deltas
#
# One delta per (unordered compound pair, property both compounds have a value
# for). The sign and direction follow the IS_MMP_OF ordering convention: the
# two public_ids are ordered lexicographically and the delta is
# value(end_id) - value(start_id), i.e. measured *from* the compound at the
# tail of the arrow.

#: Two compounds whose lexicographic and numeric orders disagree, with their
#: values stated: '9' measures 2.5 and '10' measures 3.5 for ``1_logD``.
#: Lexicographically '10' < '9', so the relationship runs '10' -> '9' and the
#: delta is 2.5 - 3.5 = -1.0. Numeric order would give the opposite sign, which
#: is exactly what the convention has to pin down.
_DELTA_IDS = ("9", "10")
_DELTA_PAIRS = ((1, 1, 2, 1),)          # one pair row, '9' -> '10' in mmpdb's order
_DELTA_NAMES = ("1_logD_none_none", "2_SOL_none_none")
_DELTA_VALUES = (
    (1, 1, 2.5),      # '9'  logD
    (2, 1, 3.5),      # '10' logD
    (1, 2, 40.0),     # '9'  SOL -- '10' has none, so SOL yields no delta
)


def test_a_delta_runs_from_the_first_public_id_and_is_end_minus_start(delta_mmpdb):
    """The sign convention, pinned on two stated values.

    '9' measures 2.5 and '10' measures 3.5. Lexicographically '10' sorts before
    '9', so the relationship runs '10' -> '9' and the delta is
    value('9') - value('10') = -1.0. Under numeric ordering, or under
    start-minus-end, the sign is the other way round.
    """
    db = get_dbase("mmpdb", db_path=delta_mmpdb(
        _DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, _DELTA_VALUES))
    deltas = db.make_query("get_compound_property_delta_edges")

    assert len(deltas) == 1
    row = deltas.iloc[0]
    assert (row["start_id"], row["end_id"]) == ("10", "9")
    assert row["start_id"] <= row["end_id"]            # lexicographic
    assert int(row["start_id"]) > int(row["end_id"])   # and deliberately not numeric
    assert row["property_name"] == "1_logD_none_none"
    assert row["delta"] == pytest.approx(-1.0)


def test_the_delta_direction_matches_the_matched_pair_relationship(delta_mmpdb):
    """The same ordering IS_MMP_OF uses, so the two run the same way round."""
    path = delta_mmpdb(_DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, _DELTA_VALUES)
    db = get_dbase("mmpdb", db_path=path)

    pairs = db.make_query("get_compound_compound_edges")
    deltas = db.make_query("get_compound_property_delta_edges")
    assert set(zip(pairs["start_id"], pairs["end_id"], strict=True)) == set(
        zip(deltas["start_id"], deltas["end_id"], strict=True)
    )


def test_a_property_only_one_compound_has_yields_no_delta(delta_mmpdb):
    """A delta needs a value from each compound. '9' has a SOL value and '10'
    has none, so SOL contributes nothing -- not a delta of zero, and not a
    delta against a missing value treated as one."""
    db = get_dbase("mmpdb", db_path=delta_mmpdb(
        _DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, _DELTA_VALUES))
    deltas = db.make_query("get_compound_property_delta_edges")

    assert set(deltas["property_name"]) == {"1_logD_none_none"}


def test_a_pair_sharing_no_property_is_counted_not_dropped(delta_mmpdb, caplog):
    """The gap is reported, because a short export and missing rows look the
    same from the count alone."""
    import logging

    # '9' has logD, '10' has SOL: a matched pair with nothing in common.
    values = ((1, 1, 2.5), (2, 2, 40.0))
    path = delta_mmpdb(_DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, values)
    db = get_dbase("mmpdb", db_path=path)

    assert db.make_query("get_compound_property_delta_edges").empty
    gaps = db.make_query("get_pairs_without_shared_properties")
    assert list(zip(gaps["start_id"], gaps["end_id"], strict=True)) == [("10", "9")]

    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.mmpdb_utils"):
        assert mmpdb_utils.report_pairs_without_deltas(db) == 1
    assert "share no property at all" in caplog.text


def test_the_statistics_and_the_deltas_are_checked_against_each_other(delta_mmpdb):
    """For a statistic with ``count = n`` the mean of the corresponding deltas
    must equal its ``avg``. mmpdb's direction is compound1 -> compound2, which
    for this pair is '9' -> '10', so the delta it averaged is +1.0 where the
    exported relationship carries -1.0.
    """
    statistics = ((1, 1, 1, 1.0),)      # rule environment 1, logD, n=1, avg=+1.0
    db = get_dbase("mmpdb", db_path=delta_mmpdb(
        _DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, _DELTA_VALUES, statistics))

    result = mmpdb_utils.report_statistic_delta_agreement(db)
    assert result == {
        "statistics": 1, "disagreeing": 0, "count_mismatches": 0,
        "mean_mismatches": 0, "missing": 0, "max_difference": 0.0,
    }


def test_a_disagreeing_statistic_is_reported(delta_mmpdb, caplog):
    """The check is not vacuous: a statistic that does not match the deltas is
    named. Nothing is recomputed or corrected -- the disagreement is the
    finding."""
    import logging

    statistics = ((1, 1, 1, 0.25),)     # avg=0.25 where the delta is +1.0
    db = get_dbase("mmpdb", db_path=delta_mmpdb(
        _DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, _DELTA_VALUES, statistics))

    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.mmpdb_utils"):
        result = mmpdb_utils.report_statistic_delta_agreement(db)
    assert result["mean_mismatches"] == 1
    assert result["max_difference"] == pytest.approx(0.75)
    assert "do not agree with the deltas" in caplog.text


def test_a_statistic_with_no_deltas_at_all_is_reported(delta_mmpdb, caplog):
    """A statistic whose property no pair shares is a different fault from a
    mean that differs, and is counted separately."""
    import logging

    statistics = ((1, 2, 1, 0.5),)      # SOL, which only one compound measures
    db = get_dbase("mmpdb", db_path=delta_mmpdb(
        _DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, _DELTA_VALUES, statistics))

    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.mmpdb_utils"):
        result = mmpdb_utils.report_statistic_delta_agreement(db)
    assert result["missing"] == 1
    assert result["mean_mismatches"] == 0


def test_one_statistic_wrong_in_two_ways_is_counted_once(delta_mmpdb, caplog):
    """The headline counts statistics, not categories.

    A statistic can differ in both ``count`` and ``avg``, and adding the two
    category totals counted it twice -- "2 of 1 rule statistics do not agree"
    for a single row. The categories stay in the parenthetical, where
    overlapping is what they mean.
    """
    import logging

    # n=3 against the single delta, and avg=0.25 against +1.0: both wrong.
    statistics = ((1, 1, 3, 0.25),)
    db = get_dbase("mmpdb", db_path=delta_mmpdb(
        _DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, _DELTA_VALUES, statistics))

    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.mmpdb_utils"):
        result = mmpdb_utils.report_statistic_delta_agreement(db)

    assert result["statistics"] == 1
    assert result["count_mismatches"] == 1
    assert result["mean_mismatches"] == 1
    assert result["disagreeing"] == 1
    assert "1 of 1 rule statistics do not agree" in caplog.text
    assert "1 differ in count, 1 in mean" in caplog.text


def test_a_compound_measured_twice_yields_two_contradictory_deltas(delta_mmpdb):
    """Two values for one key give two deltas for one merge key.

    '9' measured at both 2.5 and 4.5 against '10' at 3.5 exports -1.0 *and*
    +1.0 for the same (pair, property, document set), and whichever lands last
    is what the graph keeps -- with both counted as written, since both rows
    match their endpoints. mmpdb only indexes (compound_id, property_name_id),
    so the export has to refuse it.
    """
    values = _DELTA_VALUES + ((1, 1, 4.5),)     # '9' logD, a second time
    path = delta_mmpdb(_DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, values)
    db = get_dbase("mmpdb", db_path=path)

    # The ambiguity, before the guard: both deltas, same pair and property.
    deltas = db.make_query("get_compound_property_delta_edges")
    assert sorted(round(d, 6) for d in deltas["delta"]) == [-1.0, 1.0]
    assert set(zip(deltas["start_id"], deltas["end_id"], strict=True)) == {
        ("10", "9")
    }

    found = db.make_query("get_duplicate_compound_properties")
    assert len(found) == 1
    assert found.iloc[0]["public_id"] == "9"
    assert found.iloc[0]["property_name"] == "1_logD_none_none"
    assert found.iloc[0]["rows_held"] == 2
    assert found.iloc[0]["lowest_value"] == 2.5
    assert found.iloc[0]["highest_value"] == 4.5

    with pytest.raises(mmpdb_utils.DuplicateMeasurement) as excinfo:
        mmpdb_utils.require_unique_measurements(db)
    message = str(excinfo.value)
    assert "9" in message and "1_logD_none_none" in message
    assert "2.5" in message and "4.5" in message


def test_a_delta_only_export_refuses_a_duplicated_measurement(
    delta_mmpdb, settings, tmp_path
):
    """Including a spec that holds the deltas alone, and before any CSV.

    ``write_csv=True`` so the refusal is shown to come first: nothing is written
    to the export directory, which is where a reader would otherwise find two
    contradictory deltas for one pair.
    """
    values = _DELTA_VALUES + ((1, 1, 4.5),)
    path = delta_mmpdb(_DELTA_IDS, _DELTA_PAIRS, _DELTA_NAMES, values)
    spec = tuple(item for item in mmpdb_utils.NODE_EDGE_SPEC
                 if item["query"] == mmpdb_utils.PAIR_DELTA_QUERY)
    assert len(spec) == 1

    with pytest.raises(mmpdb_utils.DuplicateMeasurement):
        mmpdb_utils.export_graph_elements(path, settings, spec=spec, write_csv=True)

    written = sorted(p.name for p in settings.temp_dir.glob("*.csv")) \
        if settings.temp_dir.exists() else []
    assert written == []


def test_the_deltas_are_not_on_measured_pair():
    """Where they must not go. A delta is a function of (compound pair,
    property) and has nothing to do with the rule environment or the radius, so
    MEASURED_PAIR would hold each value about twelve times over -- 264,432 rows
    against 21,481 unordered pairs."""
    from mmp_kg.connectors.mmpdb_sql import QUERIES

    assert "delta" not in QUERIES[mmpdb_utils.MEASURED_PAIR_QUERY]
    spec = {item["query"]: item for item in mmpdb_utils.NODE_EDGE_SPEC}
    assert spec[mmpdb_utils.PAIR_DELTA_QUERY]["type"] == "PROPERTY_DELTA"
    # And not on IS_MMP_OF either, whose columns are the pair and its count.
    assert "delta" not in QUERIES["get_compound_compound_edges"]


def test_the_deltas_match_the_database(built_mmpdb):
    """Against a database mmpdb built for itself, checked in SQL."""
    frames = mmpdb_utils.export_graph_elements(built_mmpdb)
    deltas = frames[mmpdb_utils.PAIR_DELTA_QUERY]
    assert not deltas.empty

    with sqlite3.connect(f"file:{built_mmpdb}?mode=ro", uri=True) as db:
        expected = db.execute("""
            WITH ordered AS (
                SELECT DISTINCT
                    MIN(c1.public_id, c2.public_id) AS a,
                    MAX(c1.public_id, c2.public_id) AS b
                FROM pair p
                JOIN compound c1 ON c1.id = p.compound1_id
                JOIN compound c2 ON c2.id = p.compound2_id
            )
            SELECT COUNT(*) FROM ordered
            JOIN compound ca ON ca.public_id = ordered.a
            JOIN compound cb ON cb.public_id = ordered.b
            JOIN compound_property va ON va.compound_id = ca.id
            JOIN compound_property vb ON vb.compound_id = cb.id
                 AND vb.property_name_id = va.property_name_id
        """).fetchone()[0]

    assert len(deltas) == expected
    # One per (pair, property), and every row carries a number.
    assert len(deltas.drop_duplicates(["start_id", "end_id", "property_name"])) == len(deltas)
    assert deltas["delta"].notna().all()
    assert {"base_property", "scale"} <= set(deltas.columns)


def test_the_statistics_agree_with_the_deltas_on_a_real_build(built_mmpdb):
    """The same check against a database mmpdb built and computed for itself.

    Neither side is derived from the other: mmpdb computed the statistics
    during indexing, and the deltas are read from ``compound_property``.
    """
    db = get_dbase("mmpdb", db_path=built_mmpdb)
    result = mmpdb_utils.report_statistic_delta_agreement(db)

    assert result["statistics"] > 0
    assert result["count_mismatches"] == 0
    assert result["mean_mismatches"] == 0
    assert result["missing"] == 0
