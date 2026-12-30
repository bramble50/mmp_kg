"""Splits that a matched pair cannot straddle.

A random split over matched pairs leaks, and badly. The two compounds of a
matched pair differ by one transformation, so splitting the *pairs* at random
puts the same compound on both sides of the boundary: a model then scores well
by recognising compounds it has already been given the answer for, which is not
the question. There is deliberately no random splitter in this module.

Both splitters here assign every **compound** to exactly one fold, so a pair
whose two compounds land in different folds belongs to neither and is dropped.
That is what makes "no compound crosses the boundary" true by construction
rather than by audit, and it is why both splitters report how many pairs they
had to drop: the figure is part of the result, not a detail.

The two answer different questions
==================================

``scaffold``
    Compounds are grouped by the scaffold they hold constant in their matched
    pairs (``Constant`` nodes, ``HAS_CONSTANT``), and the groups are dealt into
    folds. A held-out fold is then chemistry the model has not seen, so this
    asks **can it generalise to a new series?**

``document``
    Compounds are grouped by the ChEMBL document they were measured in
    (``MEASURED_IN``). A held-out fold is then an assay campaign the model has
    not seen, so this asks **can it generalise to a new campaign?**, which is
    the harder question and the one a prospective user actually has.

Neither subsumes the other and both are reported.

A compound in more than one group
=================================

A compound holds several scaffolds constant -- one per matched pair it is in --
and may be measured in more than one document. Group membership is therefore
not a partition of the compounds, and something has to break the tie. These
splitters pick a **primary group** per compound and say which: the scaffold
with the most heavy atoms (the largest framework the compound shares with
anything, ties broken lexicographically), and the document whose ChEMBL id
sorts first. Both are deterministic, which is what the seed cannot supply: the
seed decides which group goes to which fold, not which group a compound is in.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

#: Folds a splitter deals its groups into. Five gives a 20% held-out fold,
#: small enough to leave the training side intact on the thinner endpoints and
#: large enough that a held-out fold of the smallest endpoint loaded is not a
#: handful of rows.
DEFAULT_FOLDS = 5


@dataclass(frozen=True)
class Split:
    """Which fold each compound is in, and what that cost.

    ``fold_of_compound`` is the whole of the split: every other method here is
    a consequence of it. ``dropped_pairs`` counts the delta rows lost because
    their two compounds landed in different folds -- unavoidable once compounds
    rather than pairs are assigned, and the price of the guarantee.
    """

    name: str
    seed: int
    n_folds: int
    fold_of_compound: pd.Series
    group_of_compound: pd.Series
    group_counts: dict[int, int] = field(default_factory=dict)

    def folds(self) -> list[int]:
        return list(range(self.n_folds))

    def label(self, frame: pd.DataFrame, fold: int) -> pd.Series:
        """Label each row of ``frame`` ``train``, ``test`` or ``crossing``.

        ``frame`` needs ``from_id`` and ``to_id``. A row is ``test`` when both
        its compounds are in ``fold``, ``train`` when both are outside it, and
        ``crossing`` otherwise -- never usable, in either part.
        """
        left = frame["from_id"].map(self.fold_of_compound)
        right = frame["to_id"].map(self.fold_of_compound)
        both_in = (left == fold) & (right == fold)
        both_out = (left != fold) & (right != fold) & left.notna() & right.notna()
        labels = pd.Series("crossing", index=frame.index, dtype="object")
        labels[both_out] = "train"
        labels[both_in] = "test"
        return labels

    def split(self, frame: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The training and test rows of ``frame`` for one fold."""
        labels = self.label(frame, fold)
        return frame[labels == "train"], frame[labels == "test"]

    def compounds_in(self, fold: int) -> set[str]:
        series = self.fold_of_compound
        return set(series.index[series == fold])


def _fold_of_group(groups: pd.Index | pd.Series, seed: int, n_folds: int) -> dict:
    """Deal groups into folds, reproducibly from the seed and the group name.

    A hash of ``seed`` and the group's own name rather than a shuffle, so that
    a group's fold does not depend on how many other groups there are: adding a
    document to the build leaves every other document's fold alone, which is
    what makes two builds' results comparable.
    """
    assignment: dict = {}
    for group in sorted({str(value) for value in groups}):
        digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
        assignment[group] = int.from_bytes(digest[:8], "big") % n_folds
    return assignment


def _heavy_atoms(smiles: str) -> int:
    """Heavy atoms in a constant's SMILES, attachment points excluded.

    Used only to pick the largest of a compound's scaffolds, so a SMILES RDKit
    refuses scores nought and loses the tie rather than stopping the split.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
    if mol is None:
        return 0
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 0)


def primary_scaffold(scaffolds: pd.DataFrame) -> pd.Series:
    """One scaffold per compound: the largest, ties broken lexicographically.

    ``scaffolds`` is the ``HAS_CONSTANT`` export -- ``public_id`` and
    ``constant`` -- which holds one row per (compound, scaffold) and so several
    rows per compound.
    """
    if scaffolds.empty:
        return pd.Series(dtype="object")
    sizes = {value: _heavy_atoms(value) for value in scaffolds["constant"].unique()}
    ranked = scaffolds.assign(_size=scaffolds["constant"].map(sizes))
    ranked = ranked.sort_values(
        ["public_id", "_size", "constant"], ascending=[True, False, True]
    )
    chosen = ranked.drop_duplicates("public_id")
    return pd.Series(
        chosen["constant"].to_numpy(), index=chosen["public_id"].to_numpy()
    )


def primary_document(documents: pd.DataFrame) -> pd.Series:
    """One document per compound: the first by ChEMBL id.

    ``documents`` is the ``MEASURED_IN`` export. A compound measured in two
    documents is a real occurrence -- it is what makes a multi-document build
    worth loading -- and it has to be resolved one way or another, because a
    compound in both folds would defeat the split it is meant to define.
    """
    if documents.empty:
        return pd.Series(dtype="object")
    ordered = documents.sort_values(["public_id", "document"])
    chosen = ordered.drop_duplicates("public_id")
    return pd.Series(
        chosen["document"].to_numpy(), index=chosen["public_id"].to_numpy()
    )


def _build(
    name: str, group_of_compound: pd.Series, seed: int, n_folds: int
) -> Split:
    if n_folds < 2:
        raise ValueError(f"A split needs at least two folds; got {n_folds}.")
    assignment = _fold_of_group(group_of_compound.to_numpy(), seed, n_folds)
    folds = pd.Series(
        [assignment[str(value)] for value in group_of_compound.to_numpy()],
        index=group_of_compound.index,
        dtype="int64",
    )
    counts = {fold: int((folds == fold).sum()) for fold in range(n_folds)}
    _logger.info(
        "%s split, seed %d: %d compounds over %d groups, fold sizes %s",
        name, seed, len(folds), len(assignment), counts,
    )
    return Split(
        name=name,
        seed=seed,
        n_folds=n_folds,
        fold_of_compound=folds,
        group_of_compound=group_of_compound,
        group_counts=counts,
    )


def scaffold_split(
    scaffolds: pd.DataFrame, *, seed: int = 0, n_folds: int = DEFAULT_FOLDS
) -> Split:
    """Split compounds by the scaffold they hold constant."""
    return _build("scaffold", primary_scaffold(scaffolds), seed, n_folds)


def document_split(
    documents: pd.DataFrame, *, seed: int = 0, n_folds: int | None = None
) -> Split:
    """Split compounds by the ChEMBL document they were measured in.

    ``n_folds`` defaults to **one fold per document**, which is leave one
    campaign out and the question the split is for. Dealing five documents
    into five hashed folds instead leaves some folds holding two documents and
    others none, which is not a worse split so much as a different and less
    legible one -- two of five folds with no test rows at all, measured on this
    build. With one document per fold the seed has nothing to randomise and has
    no effect, which is recorded on the split rather than implied.
    """
    group = primary_document(documents)
    if n_folds is None:
        documents_present = sorted({str(value) for value in group.to_numpy()})
        n_folds = max(len(documents_present), 2)
        assignment = {
            document: index for index, document in enumerate(documents_present)
        }
        folds = pd.Series(
            [assignment[str(value)] for value in group.to_numpy()],
            index=group.index,
            dtype="int64",
        )
        counts = {fold: int((folds == fold).sum()) for fold in range(n_folds)}
        _logger.info(
            "document split, one fold per document: %d compounds over %d "
            "document(s), fold sizes %s", len(folds), len(documents_present), counts,
        )
        return Split(
            name="document",
            seed=seed,
            n_folds=n_folds,
            fold_of_compound=folds,
            group_of_compound=group,
            group_counts=counts,
        )
    return _build("document", group, seed, n_folds)


def crossing_report(split: Split, frame: pd.DataFrame) -> pd.DataFrame:
    """Per fold, how many rows of ``frame`` are train, test and crossing.

    The crossing count is the cost of the guarantee and belongs beside any
    figure measured on this split: a split that drops most of the data has not
    answered the question even if what is left scores well.
    """
    rows = []
    for fold in split.folds():
        labels = split.label(frame, fold)
        counts = labels.value_counts()
        rows.append(
            {
                "split": split.name,
                "fold": fold,
                "train": int(counts.get("train", 0)),
                "test": int(counts.get("test", 0)),
                "crossing": int(counts.get("crossing", 0)),
            }
        )
    return pd.DataFrame(rows)


def assert_no_compound_crosses(split: Split, frame: pd.DataFrame) -> None:
    """Raise unless every compound of ``frame`` is on one side of every fold.

    The assertion the splitters exist for, written so it can be called on a
    real export as well as in a test: for each fold, the compounds of the
    training rows and the compounds of the test rows must be disjoint.
    """
    for fold in split.folds():
        train, test = split.split(frame, fold)
        train_ids = set(train["from_id"]) | set(train["to_id"])
        test_ids = set(test["from_id"]) | set(test["to_id"])
        shared = train_ids & test_ids
        if shared:
            raise AssertionError(
                f"{split.name} split, fold {fold}: {len(shared)} compound(s) on "
                f"both sides, e.g. {sorted(shared)[:3]}"
            )


def fold_of_pairs(split: Split, frame: pd.DataFrame) -> np.ndarray:
    """The fold each row is held out in, or -1 where it crosses.

    A row is held out in exactly one fold -- the fold both its compounds are in
    -- so one pass over the folds is enough to give every row its own test
    fold, which is what lets an evaluation visit each row once.
    """
    held = np.full(len(frame), -1, dtype="int64")
    for fold in split.folds():
        labels = split.label(frame, fold).to_numpy()
        held[labels == "test"] = fold
    return held
