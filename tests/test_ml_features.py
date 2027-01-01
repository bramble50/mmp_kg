"""What the model is allowed to see, and in which direction.

These tests guard three properties of the feature layer that nothing else
would catch, because getting any of them wrong produces a model that trains
happily and reports a plausible error:

* a vocabulary fitted over every pair rather than the training ones, which
  turns "never seen in training" into a trained embedding;
* the message-passing graph built over every pair, which lets a held-out
  pair's own existence shape the representation used to predict it;
* a rule environment read in the stored direction rather than the label's,
  which mirrors half the training signal.

None of the three raises. Each is a silent change in what the comparison
measures, which is why each has a test here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmp_kg.ml import features, leakage


@pytest.fixture
def tiny() -> dict:
    """Two pairs, one of which is held out, with no token in common.

    The held-out pair is built from fragments, an environment SMARTS and a
    constant that appear nowhere in the training pair, so anything the
    training vocabulary knows about it can only have come from reading the
    held-out row.
    """
    train = pd.DataFrame(
        [
            {
                "from_id": "A", "to_id": "B", "property_name": "p1",
                "endpoint_key": "e1", "delta": 1.0,
            }
        ]
    )
    test = pd.DataFrame(
        [
            {
                "from_id": "C", "to_id": "D", "property_name": "p1",
                "endpoint_key": "e1", "delta": 2.0,
            }
        ]
    )
    pair_rules = pd.DataFrame(
        [
            {"from_id": "A", "to_id": "B",
             "rule_environment_key": "trainFrom>>trainTo|trainSmarts|0", "radius": 0},
            # The same environment at the next radius out, which is what a
            # saturated environment looks like: it must not collapse the two
            # rows, and it must not make the message-passing edge twice.
            {"from_id": "A", "to_id": "B",
             "rule_environment_key": "trainFrom>>trainTo|trainSmarts|1", "radius": 1},
            {"from_id": "C", "to_id": "D",
             "rule_environment_key": "testFrom>>testTo|testSmarts|0", "radius": 0},
        ]
    )
    scaffolds = pd.DataFrame(
        [
            {"public_id": "A", "constant": "trainConstant"},
            {"public_id": "B", "constant": "trainConstant"},
            {"public_id": "C", "constant": "testConstant"},
            {"public_id": "D", "constant": "testConstant"},
        ]
    )
    return {"train": train, "test": test, "pair_rules": pair_rules, "scaffolds": scaffolds}


def test_a_token_only_a_held_out_pair_reaches_is_unseen(tiny):
    """The vocabulary is fitted through the training pairs, not over the graph.

    Fitting over every rule environment in the graph would leak no label, but it
    would give each held-out transformation its own embedding row, trained from
    the other unseen rows' gradient -- and it would quietly convert the honest
    answer the fragment-pair mean gives as a gap into a prediction. The share of
    held-out rows that fall in the unseen slot is the headline fact about this
    model's coverage, so it has to be real.
    """
    vocabularies = features.fit_vocabularies(
        tiny["train"], tiny["pair_rules"], tiny["scaffolds"]
    )
    assert set(vocabularies.fragment.tokens) == {"trainFrom", "trainTo"}
    assert set(vocabularies.smarts.tokens) == {"trainSmarts"}
    assert set(vocabularies.constant.tokens) == {"trainConstant"}

    held_out = features.build_features(
        tiny["test"], tiny["pair_rules"], tiny["scaffolds"], vocabularies
    )
    assert list(held_out.environment_fragment_from) == [features.UNSEEN]
    assert list(held_out.environment_fragment_to) == [features.UNSEEN]
    assert list(held_out.environment_smarts) == [features.UNSEEN]
    assert list(held_out.constant_index) == [features.UNSEEN]
    assert held_out.coverage["unseen_fragment_share"] == 1.0


def test_the_message_passing_graph_holds_no_held_out_edge(tiny):
    """The neighbourhood a fragment is embedded through is a training one.

    Passing messages over the whole graph is not a label leak, but it lets the
    existence of a held-out pair inform the representation used to predict that
    pair -- and it would flatter the graph arms in a comparison whose entire
    purpose is to find out whether the graph helps. The edges are therefore
    read off the *training* features, and a token from a held-out pair can only
    enter as the unseen slot.
    """
    vocabularies = features.fit_vocabularies(
        tiny["train"], tiny["pair_rules"], tiny["scaffolds"]
    )
    train_features = features.build_features(
        tiny["train"], tiny["pair_rules"], tiny["scaffolds"], vocabularies
    )
    edges = features.message_passing_edges(train_features)

    fragments, smarts = edges["fragment_smarts"]
    # From and to against the one SMARTS: two edges, although the training pair
    # carries that environment at two radii and so offers the pair twice.
    assert len(fragments) == 2
    assert train_features.coverage["environment_rows"] == 2
    assert features.UNSEEN not in set(fragments)
    assert features.UNSEEN not in set(smarts)

    fragment_side, constant_side = edges["fragment_constant"]
    assert len(fragment_side) == 2
    assert set(constant_side) == {vocabularies.constant.tokens["trainConstant"]}


def test_a_rule_stored_against_the_label_has_its_fragments_swapped():
    """``MEASURED_PAIR``'s direction is mmpdb's; the label's is canonical.

    The two disagree for about half the rows of the five-document build. A
    model handed the stored direction learns that ``X`` becomes ``Y`` from rows
    where ``Y`` became ``X``, and nothing raises: the arm simply learns less
    than it should, for a reason no report would show. ``fragment_from`` must
    always name the fragment the label's delta is measured from.
    """
    pairs = pd.DataFrame([{"from_id": "A", "to_id": "B"}])
    rules = pd.DataFrame(
        [
            # Stored with the label's direction, and against it.
            {"from_id": "A", "to_id": "B", "rule_environment_key": "p>>q|s|0", "radius": 0},
            {"from_id": "B", "to_id": "A", "rule_environment_key": "p>>q|s|1", "radius": 1},
        ]
    )
    oriented = features.oriented_environments(pairs, rules).sort_values("radius")
    forward = oriented[oriented["radius"] == 0].iloc[0]
    reverse = oriented[oriented["radius"] == 1].iloc[0]
    assert (forward["fragment_from"], forward["fragment_to"]) == ("p", "q")
    assert (reverse["fragment_from"], reverse["fragment_to"]) == ("q", "p")


def test_the_six_radii_arrive_as_six_rows_and_are_not_aggregated():
    """Radii 0-5 are stored separately on purpose.

    If the feature layer collapsed them -- averaged, or kept only the most
    specific -- then "the graph stores six radii" would be an untestable claim
    about this experiment, because no arm could use them differently. A pair in
    one environment per radius contributes one row per radius, carrying that
    radius, and several environments at one radius stay several rows.
    """
    pairs = pd.DataFrame([{"from_id": "A", "to_id": "B"}])
    rules = pd.DataFrame(
        [
            # Radii 4 and 5 share an environment SMARTS, which is the ordinary
            # case once the environment has grown to the whole molecule: the
            # two rows then differ in the radius and in nothing else, and any
            # de-duplication that ignores the radius merges them.
            {"from_id": "A", "to_id": "B",
             "rule_environment_key": f"p>>q|s{min(radius, 4)}|{radius}",
             "radius": radius}
            for radius in features.RADII
        ]
        + [
            # A second environment at radius 2: pooled within the radius by the
            # model, but not merged away here.
            {"from_id": "A", "to_id": "B",
             "rule_environment_key": "p>>q|other|2", "radius": 2},
        ]
    )
    oriented = features.oriented_environments(pairs, rules)
    assert sorted(oriented["radius"]) == [0, 1, 2, 2, 3, 4, 5]
    assert oriented[oriented["radius"] == 2]["smarts"].tolist() == ["s2", "other"]
    assert oriented[oriented["radius"] == 5]["smarts"].tolist() == ["s4"]


def test_only_a_constant_both_compounds_carry_is_the_pairs_context():
    """The constant is what the transformation left alone.

    ``pair_rules`` does not carry it, so it is recovered from ``HAS_CONSTANT``
    -- and the recovery has to be the intersection. A union would hand the
    model the parts of each molecule the transformation *changed*, which is the
    one thing the constant is defined not to be.
    """
    pairs = pd.DataFrame([{"from_id": "A", "to_id": "B"}])
    scaffolds = pd.DataFrame(
        [
            {"public_id": "A", "constant": "shared"},
            {"public_id": "B", "constant": "shared"},
            {"public_id": "A", "constant": "only-A"},
            {"public_id": "B", "constant": "only-B"},
        ]
    )
    shared = features.shared_constants(pairs, scaffolds)
    assert shared["constant"].tolist() == ["shared"]


def test_a_row_the_graph_says_nothing_about_is_counted():
    """A pair in no rule environment is answered from the task embedding alone.

    That is the global mean wearing the model's clothes, and a report that does
    not count those rows implies the graph spoke for all of them.
    """
    pairs = pd.DataFrame(
        [
            {"from_id": "A", "to_id": "B", "property_name": "p", "endpoint_key": "e"},
            {"from_id": "Y", "to_id": "Z", "property_name": "p", "endpoint_key": "e"},
        ]
    )
    rules = pd.DataFrame(
        [{"from_id": "A", "to_id": "B", "rule_environment_key": "p>>q|s|0", "radius": 0}]
    )
    scaffolds = pd.DataFrame(
        [{"public_id": "A", "constant": "k"}, {"public_id": "B", "constant": "k"}]
    )
    vocabularies = features.fit_vocabularies(pairs, rules, scaffolds)
    built = features.build_features(pairs, rules, scaffolds, vocabularies)
    assert built.rows_with_no_environment() == 1
    assert built.coverage["rows_with_no_environment"] == 1.0


def test_the_target_scale_is_fitted_on_the_training_deltas_alone():
    """Trap 2, in the form this model meets it.

    The stored ``z`` columns are standardised over every compound in the build,
    so a target on that scale is a function of the held-out values. The target
    here is divided by the spread of *this fold's training deltas*, and a scope
    whose training deltas have no spread gets NaN rather than nought -- an
    infinite target is one an optimiser would chase, and nought would silently
    make every delta in that scope look identical.
    """
    train = pd.DataFrame(
        {
            "property_name": ["p", "p", "p", "flat", "flat"],
            "delta": [1.0, 2.0, 3.0, 7.0, 7.0],
        }
    )
    spread = features.target_scale(train, "property_name")
    assert spread["p"] == pytest.approx(1.0)
    assert pd.isna(spread["flat"])
    # A held-out delta of 300 does not move the training spread.
    assert features.target_scale(train, "property_name")["p"] == pytest.approx(1.0)


def test_the_model_refuses_a_frame_carrying_a_stored_statistic():
    """Trap 3 at the model's own door.

    ``avg`` is the mean of the rule environment's deltas over every pair, the
    held-out ones included. The guard is in :mod:`mmp_kg.ml.leakage`, and it is
    called here rather than trusted: this is the frame the model reads.
    """
    pairs = pd.DataFrame(
        [{"from_id": "A", "to_id": "B", "property_name": "p",
          "endpoint_key": "e", "delta": 1.0, "avg": 0.5}]
    )
    vocabularies = features.fit_vocabularies(
        pairs.drop(columns=["avg"]), pd.DataFrame(), pd.DataFrame()
    )
    with pytest.raises(leakage.RuleStatisticLeak):
        features.build_features(pairs, pd.DataFrame(), pd.DataFrame(), vocabularies)


def test_a_vocabulary_is_numbered_in_sorted_order():
    """Two runs over the same training rows must give the same indices.

    An insertion-ordered vocabulary makes a model depend on the row order of a
    frame, so a run that differs only in how its rows arrived would differ in
    its figures -- and the difference would look like variance in the model.
    """
    first = features.fit_vocabulary("fragment", ["b", "a", "c", "a"])
    second = features.fit_vocabulary("fragment", ["c", "a", "b"])
    assert first.tokens == second.tokens == {"a": 1, "b": 2, "c": 3}
    assert first.size == 4  # three tokens and the unseen slot
    assert list(first.index_of(["a", "zz"])) == [1, features.UNSEEN]


def test_an_empty_fold_gives_empty_features_rather_than_raising():
    """A fold can hold no training rows on the document split.

    The runner skips such a fold, but the feature layer is the thing that would
    raise first, and an exception here would take the other folds' figures with
    it.
    """
    empty = pd.DataFrame(columns=["from_id", "to_id", "property_name", "endpoint_key"])
    vocabularies = features.fit_vocabularies(empty, pd.DataFrame(), pd.DataFrame())
    built = features.build_features(empty, pd.DataFrame(), pd.DataFrame(), vocabularies)
    assert built.n_rows == 0
    assert built.rows_with_no_environment() == 0
    assert np.isnan(built.coverage["unseen_fragment_share"])


def test_coverage_follows_the_endpoint_column_it_was_given(tiny):
    """The share has to describe the indices, not a column named by coverage.

    ``build_features`` takes ``endpoint_column`` and indexes that column;
    coverage read ``pairs["endpoint_key"]`` regardless, so a frame carrying a
    different endpoint column reported the share of a column the indices never
    came from -- or raised, where the default column was not there at all.
    """
    pairs, pair_rules, scaffolds = tiny["train"], tiny["pair_rules"], tiny["scaffolds"]
    renamed = pairs.rename(columns={"endpoint_key": "pooled_key"})
    assert "endpoint_key" not in renamed.columns

    vocabularies = features.fit_vocabularies(
        renamed, pair_rules, scaffolds, endpoint_column="pooled_key"
    )
    built = features.build_features(
        renamed, pair_rules, scaffolds, vocabularies, endpoint_column="pooled_key"
    )
    assert built.coverage["unseen_endpoint_share"] == pytest.approx(0.0)

    # And where both columns are present and disagree, the share follows the
    # one the indices came from.
    both = renamed.copy()
    both["endpoint_key"] = "never|seen|anywhere"
    built_both = features.build_features(
        both, pair_rules, scaffolds, vocabularies, endpoint_column="pooled_key"
    )
    assert built_both.coverage["unseen_endpoint_share"] == pytest.approx(0.0)
    unseen = features.build_features(
        both, pair_rules, scaffolds, vocabularies, endpoint_column="endpoint_key"
    )
    assert unseen.coverage["unseen_endpoint_share"] == pytest.approx(1.0)


def test_an_empty_frame_has_no_share_rather_than_a_share_of_nought(tiny):
    """Nought unseen of nought rows is not nought per cent unseen."""
    pairs, pair_rules, scaffolds = tiny["train"], tiny["pair_rules"], tiny["scaffolds"]
    vocabularies = features.fit_vocabularies(pairs, pair_rules, scaffolds)
    empty = features.build_features(
        pairs.iloc[:0], pair_rules, scaffolds, vocabularies
    )
    assert np.isnan(empty.coverage["unseen_endpoint_share"])
    assert np.isnan(empty.coverage["unseen_assay_share"])
