"""Trap 3: a rule's statistics contain the labels being predicted.

``MMP_RULE_ENVIRONMENT.avg`` is the mean of that rule environment's deltas for
that property, computed over every pair including the held-out ones. These
tests are the ones that decide whether any figure this package produces means
anything, so they are written to fail loudly rather than to pass quietly:
each constructs a rule whose statistics *would* betray a held-out delta and
asserts that nothing the model can see carries it.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from mmp_kg.ml import export, leakage
from mmp_kg.settings import Settings
from mmp_kg.utils import neo4j_loader

#: Prefix for everything these tests write into a live graph. The live
#: fixtures open the *configured* database, which may hold a real build, so
#: every key written here carries the prefix and the cleanup is scoped to it.
PREFIX = "mmpkg-test-ml-"


# --------------------------------------------------------------- unit tests
@pytest.fixture
def one_rule() -> dict:
    """Three pairs of one rule environment, one of which is held out.

    The held-out pair's delta is 9.0 against the others' 1.0, so a statistic
    that includes it is unmistakable: the mean over all three is 3.666..., the
    mean over the two training pairs is 1.0, and no arithmetic over the
    training pairs alone can produce a number near 9.
    """
    deltas = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2", "property_name": "logD_log",
             "delta": 1.0},
            {"from_id": "A3", "to_id": "A4", "property_name": "logD_log",
             "delta": 1.0},
            {"from_id": "A5", "to_id": "A6", "property_name": "logD_log",
             "delta": 9.0},
        ]
    )
    pair_rules = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2", "rule_environment_key": "r|e|0",
             "radius": 0},
            {"from_id": "A3", "to_id": "A4", "rule_environment_key": "r|e|0",
             "radius": 0},
            {"from_id": "A5", "to_id": "A6", "rule_environment_key": "r|e|0",
             "radius": 0},
        ]
    )
    return {"deltas": deltas, "pair_rules": pair_rules}


def test_a_held_out_delta_reaches_no_statistic_used_to_predict_it(one_rule):
    """The test this whole task turns on, in its smallest form."""
    deltas = one_rule["deltas"]
    train = deltas.iloc[:2]
    test = deltas.iloc[2:]

    statistics = leakage.training_rule_statistics(train, one_rule["pair_rules"])
    assert len(statistics) == 1
    assert statistics["train_count"].iloc[0] == 2
    assert statistics["train_mean"].iloc[0] == pytest.approx(1.0)

    features = leakage.rule_mean_features(
        test, statistics, one_rule["pair_rules"], cutoffs=(0,)
    )
    # The held-out delta is 9.0. Had it entered its own rule's statistics the
    # feature would be 3.666..., and at count = 1 it would be 9.0 exactly.
    assert features["rule_mean"].iloc[0] == pytest.approx(1.0)
    assert features["rule_train_count"].iloc[0] == 2


def test_a_rule_seen_only_in_the_test_split_yields_no_statistic():
    """Absence, not nought. Nought is a prediction; absence is the truth."""
    deltas = pd.DataFrame(
        [{"from_id": "B1", "to_id": "B2", "property_name": "logD_log",
          "delta": 4.0}]
    )
    pair_rules = pd.DataFrame(
        [{"from_id": "B1", "to_id": "B2", "rule_environment_key": "r|e|0",
          "radius": 0}]
    )
    statistics = leakage.training_rule_statistics(deltas.iloc[:0], pair_rules)
    assert statistics.empty

    features = leakage.rule_mean_features(deltas, statistics, pair_rules)
    assert features["rule_mean"].isna().all()


def test_the_rule_mean_is_signed_in_the_canonical_direction():
    """``MEASURED_PAIR`` keeps mmpdb's direction; the label is in the other.

    Getting this backwards produces a plausible, wrong and undetectable set of
    rule means, so it is pinned: a rule recorded as ``Z9 -> A1`` runs against
    the string ordering, and its statistic has to come back negated.
    """
    deltas = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "Z9", "property_name": "p_log", "delta": 2.0},
            {"from_id": "A2", "to_id": "Z8", "property_name": "p_log", "delta": 2.0},
        ]
    )
    # Both pairs are recorded against the canonical order: the rule turns the
    # high-id compound into the low-id one.
    pair_rules = pd.DataFrame(
        [
            {"from_id": "Z9", "to_id": "A1", "rule_environment_key": "r|e|0",
             "radius": 0},
            {"from_id": "Z8", "to_id": "A2", "rule_environment_key": "r|e|0",
             "radius": 0},
        ]
    )
    oriented = leakage.oriented_deltas(deltas, pair_rules)
    assert (oriented["sign"] == -1.0).all()
    assert (oriented["rule_delta"] == -2.0).all()

    statistics = leakage.training_rule_statistics(deltas.iloc[:1], pair_rules)
    assert statistics["train_mean"].iloc[0] == pytest.approx(-2.0)

    features = leakage.rule_mean_features(
        deltas.iloc[1:], statistics, pair_rules, cutoffs=(0,)
    )
    # The statistic is -2.0 in the rule's direction; the label is +2.0 in the
    # canonical one, and the feature has to be comparable with the label.
    assert features["rule_mean"].iloc[0] == pytest.approx(2.0)


def test_the_back_off_prefers_evidence_over_specificity():
    """mmpdb's own order: a cutoff is tried at every radius before the next.

    A radius-3 environment with 4 training pairs loses to a radius-0 one with
    12, because ten pairs of evidence anywhere beat four at the finest radius.
    """
    statistics = pd.DataFrame(
        [
            {"rule_environment_key": "r|e3|3", "property_name": "p_log",
             "radius": 3, "train_count": 4, "train_mean": 4.0},
            {"rule_environment_key": "r|e0|0", "property_name": "p_log",
             "radius": 0, "train_count": 12, "train_mean": 0.5},
        ]
    )
    pairs = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 0.0}]
    )
    pair_rules = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2", "rule_environment_key": "r|e3|3",
             "radius": 3},
            {"from_id": "A1", "to_id": "A2", "rule_environment_key": "r|e0|0",
             "radius": 0},
        ]
    )
    features = leakage.rule_mean_features(pairs, statistics, pair_rules)
    assert features["rule_mean"].iloc[0] == pytest.approx(0.5)
    assert features["rule_cutoff"].iloc[0] == 10.0

    # With the cutoffs removed, specificity decides and the radius-3
    # environment wins -- which is the comparison that shows the ordering above
    # came from the cutoffs and not from the sort.
    unfiltered = leakage.rule_mean_features(
        pairs, statistics, pair_rules, cutoffs=(0,)
    )
    assert unfiltered["rule_mean"].iloc[0] == pytest.approx(4.0)


def test_radii_are_not_aggregated():
    """Each radius is its own rule environment and stays one.

    The six radii are stored deliberately; collapsing them would discard the
    context the graph exists to make available.
    """
    deltas = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 1.0}]
    )
    pair_rules = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2",
             "rule_environment_key": f"r|e{radius}|{radius}", "radius": radius}
            for radius in range(6)
        ]
    )
    statistics = leakage.training_rule_statistics(deltas, pair_rules)
    assert sorted(statistics["radius"]) == [0, 1, 2, 3, 4, 5]
    assert len(statistics) == 6


@pytest.mark.parametrize(
    "column",
    ["avg", "median", "paired_t", "p_value", "rule_avg", "avg_r3", "std"],
)
def test_the_guard_refuses_a_frame_carrying_a_stored_statistic(column):
    """Renaming a leaked column does not unleak it, so suffixes are caught too."""
    frame = pd.DataFrame({"from_id": ["A1"], column: [1.0]})
    with pytest.raises(leakage.RuleStatisticLeak, match="computed from the deltas"):
        leakage.assert_no_stored_statistics(frame)


def test_the_guard_passes_a_frame_carrying_only_counts():
    """``count`` and ``censored_pairs`` are counts of pairs, not of their values.

    The control for the test above: a guard that refused everything would pass
    it without saying anything about leaks.
    """
    frame = pd.DataFrame(
        {"rule_key": ["r|e|0|p_log"], "count": [3], "censored_pairs": [11],
         "train_count": [2], "train_mean": [1.0]}
    )
    leakage.assert_no_stored_statistics(frame)


def test_the_export_itself_carries_no_stored_statistic(one_rule):
    """What :func:`mmp_kg.ml.export.export_graph` hands a model, checked."""
    frame = pd.DataFrame(
        {"rule_key": ["r|e|0|p_log"], "property_name": ["p_log"], "radius": [0],
         "count": [3], "censored_pairs": [0]}
    )
    leakage.assert_no_stored_statistics(frame, "rule_statistics export")
    assert not set(frame.columns) & set(export.LABEL_DERIVED_STATISTICS)


def test_audit_needs_the_stored_statistics_to_compare_against(one_rule):
    with pytest.raises(ValueError, match="include_stored_statistics=True"):
        leakage.audit_against_stored(
            one_rule["deltas"],
            one_rule["pair_rules"],
            pd.DataFrame(columns=["rule_environment_key", "property_name", "radius",
                                  "count"]),
        )


def test_the_audit_reproduces_a_stored_average():
    """The control that licenses the training-only recomputation.

    Recomputing a rule's mean from the training pairs is only meaningful if the
    same recomputation over *every* pair reproduces what mmpdb stored, because
    that is what shows the join and the sign convention are right rather than
    merely self-consistent.
    """
    deltas = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 0.5},
            {"from_id": "A3", "to_id": "A4", "property_name": "p_log", "delta": 1.5},
        ]
    )
    pair_rules = pd.DataFrame(
        [
            {"from_id": "A1", "to_id": "A2", "rule_environment_key": "r|e|0",
             "radius": 0},
            {"from_id": "A3", "to_id": "A4", "rule_environment_key": "r|e|0",
             "radius": 0},
        ]
    )
    stored = pd.DataFrame(
        [{"rule_environment_key": "r|e|0", "property_name": "p_log", "radius": 0,
          "count": 2, "avg": 1.0}]
    )
    audited = leakage.audit_against_stored(deltas, pair_rules, stored)
    assert audited["compared"] == 1
    assert audited["agree"] == 1
    assert audited["disagree"] == 0
    assert audited["max_relative_difference"] < 1e-9


def test_the_audit_reports_a_disagreement_rather_than_raising():
    """A wrong sign convention must show up as a number, not as an exception."""
    deltas = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 0.5}]
    )
    pair_rules = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "rule_environment_key": "r|e|0",
          "radius": 0}]
    )
    stored = pd.DataFrame(
        [{"rule_environment_key": "r|e|0", "property_name": "p_log", "radius": 0,
          "count": 1, "avg": -0.5}]
    )
    audited = leakage.audit_against_stored(deltas, pair_rules, stored)
    assert audited["disagree"] == 1
    assert audited["max_relative_difference"] == pytest.approx(1.0)
    # mmpdb counted the same pair this recomputation did, so nothing about the
    # weighting explains the difference: it is a fault, and the audit says
    # which of the two kinds it is rather than leaving it to be assumed.
    assert audited["disagree_with_an_equal_stored_count"] == 1
    assert audited["disagree_with_a_larger_stored_count"] == 0


def test_the_audit_separates_a_double_weighted_pair_from_a_fault():
    """The same unordered pair can sit under two constants, which mmpdb weights
    twice and this recomputation once. Such a row disagrees legitimately, and
    counting it with a genuine sign or join fault would hide the fault."""
    deltas = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "property_name": "p_log", "delta": 0.5}]
    )
    pair_rules = pd.DataFrame(
        [{"from_id": "A1", "to_id": "A2", "rule_environment_key": "r|e|0",
          "radius": 0}]
    )
    stored = pd.DataFrame(
        [{"rule_environment_key": "r|e|0", "property_name": "p_log", "radius": 0,
          "count": 2, "avg": 0.75}]
    )
    audited = leakage.audit_against_stored(deltas, pair_rules, stored)
    assert audited["disagree"] == 1
    assert audited["disagree_with_a_larger_stored_count"] == 1
    assert audited["disagree_with_an_equal_stored_count"] == 0


# -------------------------------------------------------- integration tests
@pytest.fixture
def live_driver():
    """A driver on the configured database, with prefix-scoped cleanup.

    The cleanup is a fixture finalizer rather than the end of a test body, so a
    failing assertion cannot leave rows behind, and it is scoped to the exact
    keys written here: these tests open whatever ``MMPKG_NEO4J_*`` points at,
    which may be a populated build.
    """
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
                "DETACH DELETE n",
                p=PREFIX,
            ).consume()
        driver.close()


def test_the_export_does_not_carry_a_rule_statistic_that_would_betray_a_delta(
    live_driver,
):
    """The single most valuable test in this task, against a live graph.

    A rule environment is written whose stored ``avg`` *is* a held-out pair's
    delta -- ``count = 1``, so the statistic is the label exactly -- and the
    export is then read for that property. If the export carried the
    statistics, that one number would arrive with it and a model offered the
    frame would be handed its own answer.

    The control is in the same test: read once with
    ``include_stored_statistics=True`` and the betraying value is there, so the
    absence in the default read is the guard working rather than an empty
    query.
    """
    driver, settings = live_driver
    property_name = f"{PREFIX}logD_log"
    betraying_delta = 7.25

    with driver.session(database=settings.neo4j_database) as session:
        session.run(
            """
            MERGE (a:Fragment {smiles: $from_fragment})
            MERGE (b:Fragment {smiles: $to_fragment})
            MERGE (a)-[r:MMP_RULE_ENVIRONMENT {rule_key: $rule_key}]->(b)
            SET r.property_name = $property_name,
                r.base_property = $property_name,
                r.scale = 'log',
                r.radius = 0,
                r.count = 1,
                r.censored_pairs = 0,
                r.avg = $delta,
                r.median = $delta,
                r.std = 0.0,
                r.paired_t = NULL,
                r.p_value = NULL
            """,
            from_fragment=f"{PREFIX}from",
            to_fragment=f"{PREFIX}to",
            rule_key=f"{PREFIX}from>>{PREFIX}to|{PREFIX}env|0|{property_name}",
            property_name=property_name,
            delta=betraying_delta,
        ).consume()

        guarded = export.read_rule_statistics(
            session, scale="log", properties=[property_name]
        )
        unguarded = export.read_rule_statistics(
            session, scale="log", properties=[property_name],
            include_stored_statistics=True,
        )

    # The control: the row exists and its stored average is the held-out delta.
    assert len(unguarded) == 1
    assert unguarded["avg"].iloc[0] == pytest.approx(betraying_delta)

    # The guard: the same row, read the way the modelling path reads it, has no
    # statistic at all -- and no cell of it holds the delta.
    assert len(guarded) == 1
    leakage.assert_no_stored_statistics(guarded, "rule_statistics export")
    numeric = guarded.select_dtypes(include=[np.number])
    assert not (numeric == betraying_delta).to_numpy().any()
    # Exactly the identifying columns, the two counts, and the two pieces of
    # provenance. ``count`` and ``censored_pairs`` are sizes rather than
    # summaries of the labels; ``scale`` says which units the delta is in and
    # ``document_key`` which build the row came from. None of the four can
    # betray a held-out value. Pinned as an equality rather than a subset so
    # that a statistic added to the query later has to be declared here, where
    # this reasoning is.
    assert set(guarded.columns) == {
        "rule_key", "property_name", "scale", "document_key", "radius", "count",
        "censored_pairs", "rule_environment_key",
    }
    assert guarded["rule_environment_key"].iloc[0] == (
        f"{PREFIX}from>>{PREFIX}to|{PREFIX}env|0"
    )
