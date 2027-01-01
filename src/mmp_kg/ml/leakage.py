"""The rule-statistics leak, and the guard that closes it.

This is trap 3, and it is the one that invalidates an experiment silently.

``MMP_RULE_ENVIRONMENT.avg`` is the mean of the deltas of that rule
environment's pairs for that property. ``PROPERTY_DELTA`` is one row per
(matched pair, property). The two are loaded independently and agree to within
1e-9 relative on a real build -- which is exactly the problem. The pairs mmpdb
averaged **include the pairs in the evaluation set**, so offering ``avg`` as an
input feature while predicting a held-out pair's delta hands the model a
fraction of its own label: at ``count = 3``, a third of it; at ``count = 1``,
all of it. ``median``, ``std``, ``paired_t`` and ``p_value`` carry the same
label in different clothes.

Nothing about this looks wrong from outside. The leak raises every arm of a
comparison, so a model, its ablations and its baselines all improve together
and the ranking between them may even survive. What does not survive is the
claim that the figures say anything about an unseen pair.

Two defences, and this module provides both
===========================================

**Do not carry the statistics.** :func:`mmp_kg.ml.export.export_graph` leaves
them out by default, and :func:`assert_no_stored_statistics` refuses any frame
that has acquired one. A column named ``avg`` reaching a feature matrix is a
bug worth a stack trace rather than a footnote.

**Recompute from the training pairs alone.**
:func:`training_rule_statistics` rebuilds each rule environment's mean and
count from the deltas of the training split only, so a held-out pair
contributes to no statistic that is used to predict it. Where a rule
environment has no training pair at all, the recomputed statistic is **absent**
rather than nought: nought is a prediction, absence is the truth.

The sign convention, and why it is checked
==========================================

``PROPERTY_DELTA`` is directed in IS_MMP_OF's canonical order -- the two
``public_id`` values compared as strings, lower first -- while
``MEASURED_PAIR`` keeps mmpdb's own direction, the one the transformation
applies in and the one ``avg`` is signed in. Joining the two therefore needs
the delta negated wherever the rule's direction disagrees with the canonical
order, and getting that backwards would produce a plausible, wrong and
undetectable set of rule means.

So it is not assumed. :func:`audit_against_stored` recomputes every statistic
over *all* pairs, not only the training ones, and compares it with the stored
``avg``. Agreement there is what licenses the training-only recomputation that
the model actually uses; it is also the control that makes the leakage test
meaningful, since a guard that passes because the join is empty proves nothing.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from mmp_kg.ml.export import LABEL_DERIVED_STATISTICS

_logger = logging.getLogger(__name__)

#: Minimum training pairs a rule environment needs before its mean is offered,
#: tried in this order. mmpdb's ``predict`` uses the same back-off and the same
#: default (``--rule-selection-cutoffs 10,5,0``): take the most specific
#: environment that has enough pairs to say anything, and widen only when it
#: does not.
DEFAULT_CUTOFFS = (10, 5, 0)


class RuleStatisticLeak(AssertionError):
    """A frame on its way to a model carries a statistic computed from labels."""


def assert_no_stored_statistics(frame: pd.DataFrame, where: str = "feature frame") -> None:
    """Raise unless ``frame`` is free of label-derived rule statistics.

    Checked by column name against :data:`~mmp_kg.ml.export.LABEL_DERIVED_STATISTICS`, including
    a suffixed or prefixed form such as ``rule_avg`` or ``avg_r3``, because
    renaming a leaked column does not unleak it.
    """
    offending = [
        column
        for column in frame.columns
        for statistic in LABEL_DERIVED_STATISTICS
        if column == statistic or column.endswith(f"_{statistic}")
        or column.startswith(f"{statistic}_")
    ]
    if offending:
        raise RuleStatisticLeak(
            f"{where} carries rule statistic(s) computed from the deltas: "
            f"{sorted(set(offending))}. These are means of the very labels "
            "being predicted, held-out pairs included; recompute them from the "
            "training split with training_rule_statistics instead."
        )


def oriented_deltas(deltas: pd.DataFrame, pair_rules: pd.DataFrame) -> pd.DataFrame:
    """Join deltas to the rule environments of their pair, signed as the rule is.

    The result has one row per (pair, property, rule environment): a pair sits
    in one rule environment per radius, so a pair with six radii contributes
    six rows, which is deliberate. Radii 0-5 are stored separately on purpose
    and are not aggregated or de-duplicated here.
    """
    if deltas.empty or pair_rules.empty:
        return pd.DataFrame(
            columns=[
                "from_id", "to_id", "property_name", "rule_environment_key",
                "radius", "delta", "rule_delta",
            ]
        )

    rules = pair_rules.copy()
    # MEASURED_PAIR's direction is the rule's; PROPERTY_DELTA's is the string
    # ordering of the two ids. Where they disagree the stored delta describes
    # the opposite transformation, so its sign is flipped.
    forward = rules["from_id"].to_numpy().astype(str) < rules["to_id"].to_numpy().astype(str)
    rules["canonical_from"] = np.where(forward, rules["from_id"], rules["to_id"])
    rules["canonical_to"] = np.where(forward, rules["to_id"], rules["from_id"])
    rules["sign"] = np.where(forward, 1.0, -1.0)

    joined = deltas.merge(
        rules[["canonical_from", "canonical_to", "rule_environment_key", "radius", "sign"]],
        left_on=["from_id", "to_id"],
        right_on=["canonical_from", "canonical_to"],
        how="inner",
    )
    joined["rule_delta"] = joined["delta"] * joined["sign"]
    return joined.drop(columns=["canonical_from", "canonical_to"])


def training_rule_statistics(
    train_deltas: pd.DataFrame,
    pair_rules: pd.DataFrame,
    *,
    label_column: str = "property_name",
) -> pd.DataFrame:
    """Rule-environment mean and count from the training pairs alone.

    The returned frame is keyed on ``(rule_environment_key, label_column)``
    and carries ``train_count``, ``train_mean`` and ``radius``. Names chosen to
    be unmistakable: nothing downstream should be able to confuse a figure
    computed here with the stored ``count``/``avg``, which were computed over
    every pair.

    ``label_column`` is the identity the statistic is computed within, and it
    is where the (b)/(d) distinction enters at baseline level.
    ``property_name`` keeps each assay's rule statistics separate, which is
    what mmpdb does and what the graph stores. ``endpoint_key`` pools the
    assays measuring one endpoint into one statistic, which is the only way a
    held-out document can be predicted at all, every property column belonging
    to exactly one document.
    """
    joined = oriented_deltas(train_deltas, pair_rules)
    if joined.empty:
        return pd.DataFrame(
            columns=["rule_environment_key", label_column, "radius",
                     "train_count", "train_mean"]
        )
    grouped = joined.groupby(
        ["rule_environment_key", label_column, "radius"], sort=True
    )["rule_delta"]
    statistics = grouped.agg(train_count="size", train_mean="mean").reset_index()
    _logger.info(
        "Recomputed %d rule-environment statistic(s) from %d training delta rows",
        len(statistics), len(train_deltas),
    )
    return statistics


def rule_mean_features(
    pairs: pd.DataFrame,
    statistics: pd.DataFrame,
    pair_rules: pd.DataFrame,
    *,
    cutoffs: tuple[int, ...] = DEFAULT_CUTOFFS,
    label_column: str = "property_name",
) -> pd.DataFrame:
    """For each pair, the training-only rule mean, with mmpdb's back-off.

    For a pair and a property, the rule environments it belongs to are tried
    in mmpdb's own order: the first cutoff is applied at every radius before
    the next cutoff is considered, so a radius-5 environment with 4 training
    pairs loses to a radius-0 one with 12. Ten pairs of evidence at any
    specificity beat four at the highest.

    The returned frame is aligned to ``pairs`` and carries ``rule_mean``,
    ``rule_radius``, ``rule_train_count`` and ``rule_cutoff``, with NaN where
    no environment met even a cutoff of nought -- which means the
    transformation was never seen in training at all, and is a real answer
    rather than a gap to fill with a zero.

    ``rule_mean`` is returned in the **canonical** direction, the one
    ``PROPERTY_DELTA`` and therefore the label is signed in, so it can be
    compared with a label without further thought. The statistic itself is
    signed in the rule's direction, so the sign is applied here.
    """
    key_columns = ["from_id", "to_id", label_column]
    columns = ["rule_mean", "rule_radius", "rule_train_count", "rule_cutoff"]
    blank = pd.DataFrame(
        {column: np.full(len(pairs), np.nan) for column in columns}, index=pairs.index
    )
    if pairs.empty or statistics.empty or pair_rules.empty:
        return blank

    candidates = oriented_deltas(pairs[key_columns].assign(delta=0.0), pair_rules)
    if candidates.empty:
        return blank
    candidates = candidates.merge(
        statistics, on=["rule_environment_key", label_column, "radius"], how="inner"
    )
    if candidates.empty:
        return blank

    # Which cutoff each candidate first satisfies. Cutoffs are tried in the
    # order given, so a lower tier is a better candidate whatever its radius.
    tier = np.full(len(candidates), len(cutoffs), dtype="int64")
    counts = candidates["train_count"].to_numpy()
    for position, cutoff in reversed(list(enumerate(cutoffs))):
        tier = np.where(counts >= cutoff, position, tier)
    candidates = candidates.assign(_tier=tier)
    candidates = candidates[candidates["_tier"] < len(cutoffs)]
    if candidates.empty:
        return blank

    best = (
        candidates.sort_values(
            key_columns + ["_tier", "radius", "train_count", "rule_environment_key"],
            ascending=[True, True, True, True, False, False, True],
        )
        .drop_duplicates(key_columns)
        .assign(
            rule_mean=lambda frame: frame["train_mean"] * frame["sign"],
            rule_radius=lambda frame: frame["radius"].astype("float64"),
            rule_train_count=lambda frame: frame["train_count"].astype("float64"),
            rule_cutoff=lambda frame: [
                float(cutoffs[value]) for value in frame["_tier"]
            ],
        )
    )

    aligned = (
        pairs[key_columns]
        .merge(best[key_columns + columns], on=key_columns, how="left")
        .set_index(pairs.index)
    )
    return aligned[columns]


def audit_against_stored(
    deltas: pd.DataFrame,
    pair_rules: pd.DataFrame,
    stored: pd.DataFrame,
    *,
    tolerance: float = 1e-9,
) -> dict:
    """Check the recomputation against mmpdb's own ``avg``, over *all* pairs.

    This is the control for the leakage guard. Recomputing a rule's mean from
    the training pairs is only meaningful if the same recomputation over every
    pair reproduces what mmpdb stored, because that is what shows the join and
    the sign convention are right rather than merely consistent.

    ``stored`` is a ``rule_statistics`` frame exported with
    ``include_stored_statistics=True``. Returns the comparison as counts and
    the largest relative disagreement; the caller decides what to do with it.

    Bounded relatively, not exactly, and for the reason recorded in this
    repository already: mmpdb computes ``avg`` as ``sum(values) / n``, which
    can land one unit in the last place outside its own extremes, and the
    z-scaled values' last bits depend on the NumPy build, so an exact
    comparison passes on one interpreter and fails on another.
    """
    recomputed = training_rule_statistics(deltas, pair_rules)
    if "avg" not in stored.columns:
        raise ValueError(
            "audit_against_stored needs an export made with "
            "include_stored_statistics=True."
        )
    merged = recomputed.merge(
        stored[["rule_environment_key", "property_name", "radius", "count", "avg"]],
        on=["rule_environment_key", "property_name", "radius"],
        how="inner",
    )
    comparable = merged[merged["avg"].notna() & (merged["count"] > 0)]
    scale = comparable["avg"].abs().clip(lower=1.0)
    difference = (comparable["train_mean"] - comparable["avg"]).abs()
    relative = difference / scale
    agree = relative <= tolerance
    report = {
        "recomputed": len(recomputed),
        "stored": len(stored),
        "matched": len(merged),
        "compared": len(comparable),
        "agree": int(agree.sum()),
        "disagree": int((~agree).sum()),
        "max_relative_difference": float(relative.max()) if len(relative) else 0.0,
        "count_equal": int((comparable["train_count"] == comparable["count"]).sum()),
        # Of the rows that disagree, how many are rows where mmpdb counted more
        # pairs than there are distinct unordered pairs. The same pair recorded
        # under two constants is weighted twice by mmpdb and once here, so its
        # mean legitimately differs; a disagreement *without* that is a fault in
        # the join or the sign convention and is the one worth looking at.
        "disagree_with_a_larger_stored_count": int(
            (~agree & (comparable["count"] > comparable["train_count"])).sum()
        ),
        "disagree_with_an_equal_stored_count": int(
            (~agree & (comparable["count"] == comparable["train_count"])).sum()
        ),
        "tolerance": tolerance,
    }
    _logger.info("Rule-statistic audit: %s", report)
    return report
