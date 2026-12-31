"""Turn a fold's pairs into the indices a model can read.

This module is the join between the graph and the model, and it is where the
honesty of the experiment is mostly decided. Three rules hold throughout:

**Every vocabulary is fitted on the training pairs alone.** A fragment, an
environment SMARTS or a constant first seen in a held-out pair maps to index
nought, the *unseen* slot, whose embedding is learned from nothing but the
gradient of other unseen tokens. Fitting the vocabulary over every pair would
not leak a label, but it would let the model reserve capacity for tokens it
only meets at evaluation time, and it would quietly turn "the transformation
was never seen in training" -- the honest answer the fragment-pair mean gives
as a gap -- into a token with a trained embedding.

**The six radii stay separate.** A pair sits in one rule environment per
radius, and the pair's environments arrive here as one row each. Nothing in
this module averages radius 0 with radius 5; the model is handed the radius of
every row and keeps them apart. Where a pair has several environments at one
radius -- a mean of 1.74 of them on the five-document build, up to 39 -- those
are pooled *within* that radius, which is a different thing.

**The direction is the label's.** ``MEASURED_PAIR`` is stored in mmpdb's
direction and ``PROPERTY_DELTA`` in the canonical string ordering of the two
compound ids, and the two disagree for about half the rows. A rule environment
whose stored direction is the reverse of the label's therefore has its two
fragments swapped here, so that ``fragment_from`` always names the fragment
the label's delta is measured *from*. Getting this wrong would not raise: it
would hand the model the mirror image of half its training signal, and the
only symptom would be a model that learns less than it should.

No rule statistic is read here at all. ``avg``, ``median`` and ``paired_t``
contain the labels being predicted, and the feature frames this module builds
carry no column that could hold one -- :func:`mmp_kg.ml.leakage.assert_no_stored_statistics`
is called on the frame that leaves this module to keep that true by test
rather than by intention.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mmp_kg.ml import leakage

_logger = logging.getLogger(__name__)

#: The radii the graph stores, each kept as its own channel.
RADII: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

#: What each arm of the experiment standardises its target within, and keys its
#: task embedding on. Here rather than in :mod:`mmp_kg.ml.gnn` because it is
#: the only thing a caller needs to know about the arms before it has a model,
#: and that module imports PyTorch at import time: a runner or a test that
#: reads the map should not have to install PyTorch to read it.
ARM_SCOPES: dict[str, str] = {
    "assay": "property_name",
    "endpoint_with_assay": "endpoint_key",
    "endpoint": "endpoint_key",
}

#: The index every vocabulary reserves for a token training never saw.
UNSEEN = 0


@dataclass(frozen=True)
class Vocabulary:
    """The tokens training saw, numbered from one.

    Index nought is reserved for every token training did not see, so a model
    built on this vocabulary has one embedding standing for "unknown" rather
    than a separate embedding per unknown token. ``size`` therefore counts one
    more than the tokens.
    """

    name: str
    tokens: Mapping[str, int]

    @property
    def size(self) -> int:
        """How many embedding rows a table over this vocabulary needs."""
        return len(self.tokens) + 1

    def index_of(self, values: Iterable) -> np.ndarray:
        """Index each value, with nought for anything training did not see."""
        series = pd.Series(list(values), dtype="object").astype(str)
        return series.map(self.tokens).fillna(UNSEEN).to_numpy(dtype="int64")

    def unseen_share(self, values: Iterable) -> float:
        """The share of ``values`` that fall in the unseen slot.

        Reported rather than hidden: an arm whose test rows are mostly unseen
        tokens is not predicting from the graph, whatever its error looks like.
        """
        return unseen_share_of(self.index_of(values))


def unseen_share_of(indices: np.ndarray) -> float:
    """The share of already-indexed values that fall in the unseen slot.

    The counterpart of :meth:`Vocabulary.unseen_share` for indices that have
    been computed once already. Coverage took the values a second time and
    named the column itself, which meant a frame carrying a different endpoint
    column reported the share of a column the indices did not come from -- or
    raised, where only the configured column was there. An empty frame has no
    share rather than a share of nought.
    """
    if indices.size == 0:
        return float("nan")
    return float((indices == UNSEEN).mean())


def fit_vocabulary(name: str, values: Iterable) -> Vocabulary:
    """Number the distinct values, sorted, from one.

    Sorted so that two runs over the same training rows give the same indices
    and therefore the same model under the same seed; an insertion-ordered
    vocabulary would make a run depend on the row order of a frame.
    """
    present = pd.Series(list(values), dtype="object").dropna()
    distinct = sorted({str(value) for value in present})
    return Vocabulary(
        name=name,
        tokens={token: position + 1 for position, token in enumerate(distinct)},
    )


def split_environment_keys(keys: pd.Series) -> pd.DataFrame:
    """Decompose ``rule_environment_key`` into its parts.

    The key is ``from>>to|smarts|radius``. The decomposition is what lets the
    model generalise at all: there are 50,266 distinct transformations in the
    five-document build but only 9,638 distinct fragments, so a transformation
    seen nowhere in training is still made of fragments that may be known. A
    model embedding the whole key could only ever answer "unseen" where the
    fragment-pair mean answers "unseen", and the comparison would be empty.
    """
    frame = keys.astype(str).str.split("|", n=2, expand=True)
    if frame.shape[1] < 3:
        for missing in range(frame.shape[1], 3):
            frame[missing] = None
    transformation = frame[0].str.split(">>", n=1, expand=True)
    if transformation.shape[1] < 2:
        transformation[1] = None
    return pd.DataFrame(
        {
            "fragment_from": transformation[0],
            "fragment_to": transformation[1],
            "smarts": frame[1],
        },
        index=keys.index,
    )


def oriented_environments(pairs: pd.DataFrame, pair_rules: pd.DataFrame) -> pd.DataFrame:
    """One row per (pair, rule environment), in the label's direction.

    ``pairs`` needs ``from_id`` and ``to_id`` in the canonical ordering the
    labels use. The returned frame carries ``row`` -- the position in
    ``pairs``, not its index label, because the model reads positions --
    together with ``radius``, ``fragment_from``, ``fragment_to`` and
    ``smarts``, and the fragments are swapped wherever the stored rule runs
    against the label.
    """
    columns = ["row", "radius", "fragment_from", "fragment_to", "smarts"]
    if pairs.empty or pair_rules.empty:
        return pd.DataFrame({column: pd.Series(dtype="object") for column in columns})

    keyed = pairs[["from_id", "to_id"]].astype(str).reset_index(drop=True)
    keyed["row"] = np.arange(len(keyed), dtype="int64")

    rules = pair_rules.copy()
    rules["from_id"] = rules["from_id"].astype(str)
    rules["to_id"] = rules["to_id"].astype(str)
    forward = rules["from_id"].to_numpy() < rules["to_id"].to_numpy()
    rules["canonical_from"] = np.where(forward, rules["from_id"], rules["to_id"])
    rules["canonical_to"] = np.where(forward, rules["to_id"], rules["from_id"])

    parts = split_environment_keys(rules["rule_environment_key"])
    # Swapped where the stored rule runs against the label's direction, so that
    # fragment_from is always the fragment the delta is measured from.
    rules["fragment_from"] = np.where(forward, parts["fragment_from"], parts["fragment_to"])
    rules["fragment_to"] = np.where(forward, parts["fragment_to"], parts["fragment_from"])
    rules["smarts"] = parts["smarts"].to_numpy()

    joined = keyed.merge(
        rules[["canonical_from", "canonical_to", "radius", "fragment_from", "fragment_to", "smarts"]],
        left_on=["from_id", "to_id"],
        right_on=["canonical_from", "canonical_to"],
        how="inner",
    )
    return joined[columns].reset_index(drop=True)


def shared_constants(pairs: pd.DataFrame, scaffolds: pd.DataFrame) -> pd.DataFrame:
    """One row per (pair, constant the two compounds share).

    The constant is the part of the molecule the transformation left alone, so
    the constants both compounds of a pair carry are the contexts that pair was
    measured in. ``pair_rules`` does not carry the constant, so it is recovered
    here from ``HAS_CONSTANT``; a pair shares more than one often enough that
    they are pooled rather than picked between.
    """
    columns = ["row", "constant"]
    if pairs.empty or scaffolds.empty:
        return pd.DataFrame({column: pd.Series(dtype="object") for column in columns})

    keyed = pairs[["from_id", "to_id"]].astype(str).reset_index(drop=True)
    keyed["row"] = np.arange(len(keyed), dtype="int64")
    held = scaffolds.copy()
    held["public_id"] = held["public_id"].astype(str)

    left = keyed.merge(held, left_on="from_id", right_on="public_id", how="inner")
    right = keyed.merge(held, left_on="to_id", right_on="public_id", how="inner")
    both = left.merge(right[["row", "constant"]], on=["row", "constant"], how="inner")
    return both[columns].drop_duplicates().reset_index(drop=True)


@dataclass(frozen=True)
class Vocabularies:
    """Every vocabulary a fold needs, fitted on that fold's training rows."""

    fragment: Vocabulary
    smarts: Vocabulary
    constant: Vocabulary
    assay: Vocabulary
    endpoint: Vocabulary

    def sizes(self) -> dict[str, int]:
        """Embedding-table heights, for the record a run writes out."""
        return {
            "fragment": self.fragment.size,
            "smarts": self.smarts.size,
            "constant": self.constant.size,
            "assay": self.assay.size,
            "endpoint": self.endpoint.size,
        }


def fit_vocabularies(
    train_pairs: pd.DataFrame,
    pair_rules: pd.DataFrame,
    scaffolds: pd.DataFrame,
    *,
    endpoint_column: str = "endpoint_key",
) -> Vocabularies:
    """Fit every vocabulary on the training pairs alone.

    ``train_pairs`` is this fold's training rows and nothing else. The
    environments and constants are looked up *through* those pairs, so a
    fragment reachable only from a held-out pair never enters, which is what
    sends it to the unseen slot at prediction time.
    """
    environments = oriented_environments(train_pairs, pair_rules)
    constants = shared_constants(train_pairs, scaffolds)
    fragments = pd.concat(
        [environments["fragment_from"], environments["fragment_to"]], ignore_index=True
    )
    vocabularies = Vocabularies(
        fragment=fit_vocabulary("fragment", fragments),
        smarts=fit_vocabulary("smarts", environments["smarts"]),
        constant=fit_vocabulary("constant", constants["constant"]),
        assay=fit_vocabulary("assay", train_pairs.get("property_name", pd.Series(dtype="object"))),
        endpoint=fit_vocabulary(
            "endpoint", train_pairs.get(endpoint_column, pd.Series(dtype="object"))
        ),
    )
    _logger.info(
        "Fitted vocabularies on %d training pair rows: %s",
        len(train_pairs), vocabularies.sizes(),
    )
    return vocabularies


@dataclass(frozen=True)
class PairFeatures:
    """A fold's rows as flat index arrays, with no padding anywhere.

    The environment arrays are *ragged by design*: a pair contributes one entry
    per rule environment it belongs to, and ``environment_row`` says which pair
    each entry belongs to. The model pools them within a radius, so a pair with
    nine environments at radius 2 and none at radius 5 is represented exactly
    as that, rather than padded to a rectangle whose padding has to be masked
    and whose mask is one more thing to get wrong.
    """

    n_rows: int
    environment_row: np.ndarray
    environment_radius: np.ndarray
    environment_fragment_from: np.ndarray
    environment_fragment_to: np.ndarray
    environment_smarts: np.ndarray
    constant_row: np.ndarray
    constant_index: np.ndarray
    assay_index: np.ndarray
    endpoint_index: np.ndarray
    coverage: dict[str, float] = field(default_factory=dict)

    def rows_with_no_environment(self) -> int:
        """How many rows reach no rule environment at all.

        A row like this is one the graph says nothing about: the model answers
        from its task embedding alone, which is the global mean wearing the
        model's clothes. Counted so that a report can say how many of its rows
        are in that position rather than implying the graph spoke for all.
        """
        if self.n_rows == 0:
            return 0
        reached = np.zeros(self.n_rows, dtype=bool)
        reached[self.environment_row] = True
        return int((~reached).sum())


def build_features(
    pairs: pd.DataFrame,
    pair_rules: pd.DataFrame,
    scaffolds: pd.DataFrame,
    vocabularies: Vocabularies,
    *,
    endpoint_column: str = "endpoint_key",
) -> PairFeatures:
    """Index ``pairs`` against vocabularies fitted on the training rows.

    Called with the training rows and again with the held-out rows, always
    with the *same* vocabularies -- the training ones. The held-out call is
    where the unseen slot earns its place.
    """
    leakage.assert_no_stored_statistics(pairs, where="model feature frame")

    environments = oriented_environments(pairs, pair_rules)
    constants = shared_constants(pairs, scaffolds)
    assay = vocabularies.assay.index_of(pairs.get("property_name", pd.Series(dtype="object")))
    endpoint = vocabularies.endpoint.index_of(
        pairs.get(endpoint_column, pd.Series(dtype="object"))
    )

    features = PairFeatures(
        n_rows=len(pairs),
        environment_row=environments["row"].to_numpy(dtype="int64"),
        environment_radius=environments["radius"].to_numpy(dtype="int64"),
        environment_fragment_from=vocabularies.fragment.index_of(environments["fragment_from"]),
        environment_fragment_to=vocabularies.fragment.index_of(environments["fragment_to"]),
        environment_smarts=vocabularies.smarts.index_of(environments["smarts"]),
        constant_row=constants["row"].to_numpy(dtype="int64"),
        constant_index=vocabularies.constant.index_of(constants["constant"]),
        assay_index=assay,
        endpoint_index=endpoint,
        coverage={
            "unseen_fragment_share": vocabularies.fragment.unseen_share(
                pd.concat(
                    [environments["fragment_from"], environments["fragment_to"]],
                    ignore_index=True,
                )
            ),
            "unseen_smarts_share": vocabularies.smarts.unseen_share(environments["smarts"]),
            "unseen_constant_share": vocabularies.constant.unseen_share(constants["constant"]),
            # The assay and the endpoint matter as much as the fragments. On a
            # split by document every held-out assay is absent from training,
            # so the assay covariate lands in the unseen slot on every row and
            # cannot tell one campaign from another there. An arm's figures
            # cannot be read as evidence about assay identity unless this is
            # known, so it is recorded beside the rest rather than inferred.
            "unseen_assay_share": unseen_share_of(assay),
            "unseen_endpoint_share": unseen_share_of(endpoint),
            "environment_rows": float(len(environments)),
        },
    )
    features.coverage["rows_with_no_environment"] = float(features.rows_with_no_environment())
    return features


def message_passing_edges(
    train_features: PairFeatures,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The graph the model passes messages over, from training rows alone.

    Two undirected edge sets, both read off the training pairs:

    ``fragment_smarts``
        a fragment and an environment SMARTS that appeared together in a
        training rule environment.
    ``fragment_constant``
        a fragment and a constant the training pair it transformed was
        measured on.

    Built from ``train_features`` rather than from the graph at large so that
    the neighbourhood a test fragment is embedded through is a neighbourhood
    training established. Passing messages over the whole graph would let a
    held-out pair's own existence inform the representation used to predict it
    -- not a label leak, but a structural one, and one that would flatter the
    graph arms in a comparison whose whole point is whether the graph helps.
    """
    fragments = np.concatenate(
        [train_features.environment_fragment_from, train_features.environment_fragment_to]
    )
    smarts = np.concatenate(
        [train_features.environment_smarts, train_features.environment_smarts]
    )
    pairs_of = np.stack([fragments, smarts], axis=1)
    fragment_smarts = np.unique(pairs_of, axis=0) if len(pairs_of) else pairs_of.reshape(0, 2)

    constant_by_row: dict[int, list[int]] = {}
    for row, constant in zip(
        train_features.constant_row.tolist(), train_features.constant_index.tolist(), strict=True
    ):
        constant_by_row.setdefault(row, []).append(constant)
    edges: list[tuple[int, int]] = []
    for row, fragment_from, fragment_to in zip(
        train_features.environment_row.tolist(),
        train_features.environment_fragment_from.tolist(),
        train_features.environment_fragment_to.tolist(),
        strict=True,
    ):
        for constant in constant_by_row.get(row, ()):
            edges.append((fragment_from, constant))
            edges.append((fragment_to, constant))
    fragment_constant = (
        np.unique(np.array(edges, dtype="int64"), axis=0)
        if edges
        else np.zeros((0, 2), dtype="int64")
    )

    _logger.info(
        "Message-passing graph from %d training rows: %d fragment-smarts edges, "
        "%d fragment-constant edges",
        train_features.n_rows, len(fragment_smarts), len(fragment_constant),
    )
    return {
        "fragment_smarts": (
            fragment_smarts[:, 0].astype("int64"), fragment_smarts[:, 1].astype("int64")
        ),
        "fragment_constant": (
            fragment_constant[:, 0].astype("int64"), fragment_constant[:, 1].astype("int64")
        ),
    }


def target_scale(
    train_deltas: pd.DataFrame, scope_column: str, *, minimum: float = 1e-12
) -> pd.Series:
    """The spread of the training deltas within each scope, and nothing else.

    A delta is a difference, so its centre cancels and only the spread is
    needed to put several endpoints into one loss. Fitted on the training
    deltas of this fold alone: the stored ``z`` scale is fitted over every
    compound in the build, held-out rows included, which is the second of the
    four leaks this package exists to close.

    A scope whose training deltas have no spread -- one pair, or several
    identical ones -- gets NaN rather than nought, so that dividing by it
    yields a missing target the caller must notice instead of an infinite one
    the optimiser would chase.
    """
    if train_deltas.empty:
        return pd.Series(dtype="float64")
    spread = train_deltas.groupby(scope_column)["delta"].std(ddof=1)
    return spread.mask(spread.isna() | (spread.abs() <= minimum), np.nan)
