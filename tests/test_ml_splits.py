"""The splitters, and the guarantee they exist for.

The assertion that matters is the same one in every test here: no compound
appears on both sides of a fold. A split over matched pairs that does not hold
it is not a weak split, it is a leak -- the two compounds of a pair differ by
one transformation, so a compound on both sides hands the model the answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmp_kg.ml import splits


@pytest.fixture
def scaffolds() -> pd.DataFrame:
    """Six compounds over three scaffolds, two of them sharing a compound.

    ``C3`` holds two scaffolds constant, which is the ordinary case on a real
    build and the one the primary-group rule has to resolve.
    """
    return pd.DataFrame(
        [
            {"public_id": "C1", "constant": "[*:1]c1ccccc1C(=O)N"},
            {"public_id": "C2", "constant": "[*:1]c1ccccc1C(=O)N"},
            {"public_id": "C3", "constant": "[*:1]c1ccccc1C(=O)N"},
            {"public_id": "C3", "constant": "[*:1]CC"},
            {"public_id": "C4", "constant": "[*:1]CC"},
            {"public_id": "C5", "constant": "[*:1]c1ccncc1S(=O)(=O)N"},
            {"public_id": "C6", "constant": "[*:1]c1ccncc1S(=O)(=O)N"},
        ]
    )


@pytest.fixture
def documents() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"public_id": "C1", "document": "CHEMBL1"},
            {"public_id": "C2", "document": "CHEMBL1"},
            {"public_id": "C3", "document": "CHEMBL1"},
            {"public_id": "C3", "document": "CHEMBL2"},
            {"public_id": "C4", "document": "CHEMBL2"},
            {"public_id": "C5", "document": "CHEMBL3"},
            {"public_id": "C6", "document": "CHEMBL3"},
        ]
    )


@pytest.fixture
def deltas() -> pd.DataFrame:
    """Every ordered-by-id pair of the six compounds, on one property."""
    ids = ["C1", "C2", "C3", "C4", "C5", "C6"]
    rows = [
        {"from_id": left, "to_id": right, "property_name": "logD_log", "delta": 0.1}
        for index, left in enumerate(ids)
        for right in ids[index + 1:]
    ]
    return pd.DataFrame(rows)


def test_no_compound_crosses_a_scaffold_fold(scaffolds, deltas):
    split = splits.scaffold_split(scaffolds, seed=0, n_folds=3)
    splits.assert_no_compound_crosses(split, deltas)


def test_no_compound_crosses_a_document_fold(documents, deltas):
    split = splits.document_split(documents, seed=0, n_folds=3)
    splits.assert_no_compound_crosses(split, deltas)


class _RandomPairSplit:
    """A pair-level random split, which is the leak this module refuses.

    Written here rather than in the package because nothing should be able to
    import it: it exists only to show that the guard catches the thing the
    guard is for. It offers the three members
    :func:`~mmp_kg.ml.splits.assert_no_compound_crosses` uses.
    """

    name = "random-pairs"

    def __init__(self, frame, n_folds=2, seed=0):
        rng = np.random.default_rng(seed)
        self._assignment = pd.Series(
            rng.integers(0, n_folds, size=len(frame)), index=frame.index
        )
        self._n_folds = n_folds

    def folds(self):
        return list(range(self._n_folds))

    def split(self, frame, fold):
        held = self._assignment.reindex(frame.index)
        return frame[held != fold], frame[held == fold]


def test_the_guard_catches_a_pair_level_random_split(deltas):
    """A random split over pairs puts a compound on both sides, and is caught.

    This is the whole reason the splitters assign compounds rather than pairs.
    With six compounds every pair shares a compound with some other pair, so a
    random split of the pairs cannot avoid it.
    """
    leaky = _RandomPairSplit(deltas, n_folds=2, seed=1)
    with pytest.raises(AssertionError, match="on both sides"):
        splits.assert_no_compound_crosses(leaky, deltas)


def test_a_compound_the_split_does_not_place_makes_its_rows_crossing(
    scaffolds, deltas
):
    """An unplaced compound is one the guarantee cannot cover, so it is dropped.

    Not an error: a build can hold a compound with no scaffold and no
    measurement, and its pairs simply belong to neither side.
    """
    split = splits.scaffold_split(scaffolds, seed=0, n_folds=3)
    unplaced = pd.concat(
        [deltas, pd.DataFrame([{"from_id": "C1", "to_id": "C7",
                                "property_name": "logD_log", "delta": 0.2}])],
        ignore_index=True,
    )
    labels = split.label(unplaced, int(split.fold_of_compound["C1"]))
    assert labels.iloc[-1] == "crossing"
    splits.assert_no_compound_crosses(split, unplaced)


def test_a_split_is_reproducible_from_its_seed(scaffolds):
    first = splits.scaffold_split(scaffolds, seed=7, n_folds=4)
    second = splits.scaffold_split(scaffolds, seed=7, n_folds=4)
    pd.testing.assert_series_equal(first.fold_of_compound, second.fold_of_compound)


def test_a_different_seed_moves_at_least_one_group(scaffolds):
    """Otherwise the seed is decoration and a second run is not a second look."""
    assignments = {
        seed: tuple(splits.scaffold_split(scaffolds, seed=seed, n_folds=3)
                    .fold_of_compound.to_numpy())
        for seed in range(6)
    }
    assert len(set(assignments.values())) > 1


def test_a_group_keeps_its_fold_when_another_group_is_added(scaffolds):
    """Folds are hashed from the group's own name, not dealt from a shuffle.

    Adding a document to a build must not move every other document's fold, or
    two builds' results cannot be compared at all.
    """
    before = splits.document_split(
        pd.DataFrame([{"public_id": "C1", "document": "CHEMBL1"},
                      {"public_id": "C2", "document": "CHEMBL2"}]),
        seed=3, n_folds=3,
    )
    after = splits.document_split(
        pd.DataFrame([{"public_id": "C1", "document": "CHEMBL1"},
                      {"public_id": "C2", "document": "CHEMBL2"},
                      {"public_id": "C9", "document": "CHEMBL9"}]),
        seed=3, n_folds=3,
    )
    assert before.fold_of_compound["C1"] == after.fold_of_compound["C1"]
    assert before.fold_of_compound["C2"] == after.fold_of_compound["C2"]


def test_the_primary_scaffold_is_the_largest(scaffolds):
    """``C3`` holds a benzamide and an ethyl constant; the framework wins."""
    primary = splits.primary_scaffold(scaffolds)
    assert primary["C3"] == "[*:1]c1ccccc1C(=O)N"
    assert primary["C4"] == "[*:1]CC"


def test_the_primary_document_is_the_first_by_id(documents):
    primary = splits.primary_document(documents)
    assert primary["C3"] == "CHEMBL1"


def test_crossing_rows_are_counted_not_hidden(scaffolds, deltas):
    """The dropped pairs are part of the result, so they are reported."""
    split = splits.scaffold_split(scaffolds, seed=0, n_folds=3)
    counted = splits.crossing_report(split, deltas)
    assert set(counted["fold"]) == {0, 1, 2}
    totals = counted[["train", "test", "crossing"]].sum(axis=1)
    assert (totals == len(deltas)).all()


def test_each_row_is_held_out_in_at_most_one_fold(scaffolds, deltas):
    split = splits.scaffold_split(scaffolds, seed=0, n_folds=3)
    held = splits.fold_of_pairs(split, deltas)
    for fold in split.folds():
        _, test = split.split(deltas, fold)
        assert set(deltas.index[held == fold]) == set(test.index)


def test_a_split_needs_at_least_two_folds(scaffolds):
    with pytest.raises(ValueError, match="at least two folds"):
        splits.scaffold_split(scaffolds, seed=0, n_folds=1)


def test_an_empty_graph_splits_into_nothing(deltas):
    split = splits.scaffold_split(
        pd.DataFrame(columns=["public_id", "constant"]), seed=0, n_folds=2
    )
    assert split.fold_of_compound.empty
    assert (split.label(deltas, 0) == "crossing").all()


def test_the_document_split_gives_each_document_its_own_fold(documents):
    """Leave one campaign out, which is the question the split is for.

    Hashing five documents into five folds instead leaves some folds with two
    documents and some with none; on the five-document build two of the five
    folds had no test rows at all.
    """
    split = splits.document_split(documents, seed=0)
    assert split.n_folds == 3
    assert sorted(split.group_counts.values()) == [1, 2, 3]
    assert {int(fold) for fold in split.fold_of_compound} == {0, 1, 2}


def test_the_seed_does_not_move_a_leave_one_document_out_split(documents):
    """With one document per fold there is nothing left to randomise, and the
    split says so by being identical under every seed."""
    first = splits.document_split(documents, seed=0)
    second = splits.document_split(documents, seed=99)
    pd.testing.assert_series_equal(first.fold_of_compound, second.fold_of_compound)
