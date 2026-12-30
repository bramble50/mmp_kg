"""Per-endpoint metrics, and the censoring that shaped the labels.

Every figure here is reported **per endpoint**, with the test-set size beside
it. That is not presentation, it is the result of a measurement: supervision on
this graph is spread very unevenly, so a metric averaged over all endpoints is
the largest endpoint's metric wearing a hat. There is no function in this
module that returns one number for a whole run, and that is deliberate.

The censored share
==================

``MMP_RULE_ENVIRONMENT.censored_pairs`` counts the pairs a rule environment
lost because a measurement was reported only as a bound. Those pairs are not in
the labels at all -- censored values are dropped before the properties file is
written -- so the share is not a correction to anything. It is the size of the
bias the labels carry:

A transformation that works well is what pushes a compound past an assay's
limit, so the discarded pairs are disproportionately the ones where the
chemistry mattered most. A model trained on what survives inherits that, and
its errors will be smallest where the effect was smallest. Nothing in this
package fixes that and nothing here imputes a censored value; the share is
reported so that a figure is read in its light.

Counted in mmpdb ``pair`` rows, the same unit as ``count``, and summed over the
**radius-0** rule environments alone. Every pair has an environment at each
radius it was indexed at, so summing over all radii would multiply both the
measured and the censored counts by roughly six and invite them to be read as
pair counts. Radius 0 is the one environment every pair has exactly once.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

#: The radius whose rule environments are summed for the censored share. Not a
#: choice about radii -- radii 0-5 all stay in the graph and in the model -- but
#: the one radius at which each pair is counted exactly once.
CENSORING_RADIUS = 0


def metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    """MAE, RMSE and the number of rows they were computed over.

    Rows where either side is missing are dropped and counted, never filled:
    a baseline that declines to answer has declined, and scoring its silence as
    nought would flatter it on exactly the pairs it knows least about.
    """
    frame = pd.DataFrame({"actual": actual, "predicted": predicted}).astype("float64")
    usable = frame.dropna()
    if usable.empty:
        return {"n": 0, "n_unanswered": len(frame), "mae": np.nan, "rmse": np.nan}
    error = usable["predicted"] - usable["actual"]
    return {
        "n": len(usable),
        "n_unanswered": int(len(frame) - len(usable)),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt((error**2).mean())),
    }


def per_endpoint(
    frame: pd.DataFrame,
    prediction_columns: dict[str, str],
    *,
    group: str = "endpoint_key",
) -> pd.DataFrame:
    """One row per (endpoint, baseline), with MAE, RMSE and the test-set size.

    ``prediction_columns`` maps a reported name to the column holding that
    baseline's predictions, so the caller names the arms rather than this
    module guessing them from column order.

    An empty result keeps the schema. A split where no arm answers anything is
    a real outcome rather than an error -- a single-document graph has no
    training document to leave in, so every fold of a document split is empty
    -- and a frame with no columns at all would turn that outcome into a
    ``KeyError`` further down, taking the other split's finished results with
    it.
    """
    rows = []
    for endpoint, group_rows in frame.groupby(group, sort=True):
        for name, column in prediction_columns.items():
            if column not in group_rows:
                continue
            scores = metrics(group_rows["delta"], group_rows[column])
            rows.append({group: endpoint, "baseline": name, **scores})
    if not rows:
        return pd.DataFrame(
            {
                group: pd.Series(dtype="object"),
                "baseline": pd.Series(dtype="object"),
                "n": pd.Series(dtype="int64"),
                "n_unanswered": pd.Series(dtype="int64"),
                "mae": pd.Series(dtype="float64"),
                "rmse": pd.Series(dtype="float64"),
            }
        )
    return pd.DataFrame(rows)


def _share(
    numerator: pd.Series,
    denominator: pd.Series,
    counted: pd.Series | None = None,
) -> pd.Series:
    """``numerator / denominator``, missing where the ratio would be a fiction.

    The denominator is masked before the division rather than after it: a
    vectorised ``where`` evaluates both branches, so dividing first and masking
    second still divides by nought, which pandas raises on for an object column
    and silently turns into infinity for a float one. Where ``counted`` is
    given, a row with nothing counted is missing however the arithmetic came
    out -- unknown is not nought.
    """
    safe = denominator.where(denominator > 0)
    share = numerator / safe
    if counted is not None:
        share = share.where(counted > 0)
    return share


def _canonical_pair_ids(pair_rules: pd.DataFrame) -> pd.DataFrame:
    """``pair_rules`` with the two compound ids in string order.

    The direction itself is not needed here -- a censored share asks which rule
    environments the training pairs occupy, not which way round each
    transformation runs -- so only the ordered pair is returned, beside the
    columns the caller matches on.
    """
    frame = pair_rules.copy()
    left = frame["from_id"].to_numpy().astype(str)
    right = frame["to_id"].to_numpy().astype(str)
    forward = left < right
    frame["canonical_from"] = np.where(forward, left, right)
    frame["canonical_to"] = np.where(forward, right, left)
    return frame


def censored_share(
    rule_statistics: pd.DataFrame,
    endpoint_of: pd.Series,
    *,
    pair_rules: pd.DataFrame | None = None,
    train_pairs: pd.DataFrame | None = None,
    radius: int = CENSORING_RADIUS,
) -> pd.DataFrame:
    """How censored each endpoint's training data was.

    With ``pair_rules`` and ``train_pairs``, the sum is restricted to the rule
    environments the training pairs actually occupy, which is the figure the
    phrase means: how much evidence was lost from the transformations the model
    was trained on. Without them it is the whole build's figure for that
    endpoint, which is the right fallback and is labelled as such by the
    ``scope`` column.
    """
    statistics = rule_statistics[rule_statistics["radius"] == radius].copy()
    scope = "build"
    if pair_rules is not None and train_pairs is not None:
        pairs = train_pairs[["from_id", "to_id", "property_name"]].drop_duplicates()
        reachable = pair_rules[pair_rules["radius"] == radius]
        # Both sides are put in the same order before they are matched.
        # ``MEASURED_PAIR`` keeps mmpdb's direction and ``PROPERTY_DELTA`` the
        # string ordering of the two ids, and on the five-document build 50.1%
        # of the 391,954 pair-rule rows disagree with that ordering. Matching
        # them directed therefore loses about half the training pairs' rule
        # environments, and the share is then reported as "training rules"
        # while describing a different set -- the quiet kind of wrong.
        # :func:`mmp_kg.ml.leakage.oriented_deltas` canonicalises the same join
        # for the same reason.
        keys = (
            pairs.merge(
                _canonical_pair_ids(reachable),
                left_on=["from_id", "to_id"],
                right_on=["canonical_from", "canonical_to"],
                how="inner",
            )[["rule_environment_key", "property_name"]]
            .drop_duplicates()
        )
        # Applied even when ``keys`` is empty. Skipping the join there leaves
        # the whole build's statistics in place under a label that says
        # "training rules": a fold whose training pairs reach no rule
        # environment at radius 0 would report the build's censoring as its
        # own. An empty join is the honest answer -- this fold saw no rule
        # environment, so it has nothing to say about censoring -- and an
        # endpoint that no fold could speak for then carries no row at all
        # rather than a figure borrowed from the build.
        statistics = statistics.merge(
            keys, on=["rule_environment_key", "property_name"], how="inner"
        )
        scope = "training rules"

    statistics["endpoint_key"] = statistics["property_name"].map(endpoint_of)
    # A null ``censored_pairs`` is the build saying it did not count, which
    # :func:`mmp_kg.utils.censored_edges.clear_counts` writes deliberately:
    # nought means counted and nothing was blocked, a positive number means
    # counted, and null means **not counted by the build that wrote these
    # statistics**. Filling it with nought collapses the third reading into the
    # first and asserts that nothing was blocked, which is the same mistake as
    # imputing a censored value -- quieter, because it lands in the column that
    # is meant to warn the reader. The share is therefore computed over the
    # counted rows only, and how many rows that was is reported beside it.
    # Coerced because a column of nothing but nulls arrives as ``object``,
    # which a sum turns into nought rather than leaving missing.
    statistics["censored_pairs"] = pd.to_numeric(
        statistics["censored_pairs"], errors="coerce"
    )
    statistics["count"] = pd.to_numeric(statistics["count"], errors="coerce")
    statistics["counted"] = statistics["censored_pairs"].notna()
    counted = statistics[statistics["counted"]]
    grouped = statistics.groupby("endpoint_key", sort=True).agg(
        rule_environments=("rule_key", "size"),
        rule_environments_counted=("counted", "sum"),
    )
    # ``min_count=1`` keeps "no counted row" as missing instead of nought: the
    # two mean different things here and the whole point of this column is the
    # difference.
    tallies = counted.groupby("endpoint_key", sort=True).agg(
        measured_pairs=("count", lambda values: values.sum(min_count=1)),
        censored_pairs=("censored_pairs", lambda values: values.sum(min_count=1)),
    )
    grouped = grouped.join(tallies)
    grouped["rule_environments_uncounted"] = (
        grouped["rule_environments"] - grouped["rule_environments_counted"]
    )
    grouped["censoring_coverage"] = (
        grouped["rule_environments_counted"] / grouped["rule_environments"]
    )
    # Divided by a denominator masked where it is not positive, rather than
    # divided and then masked: ``np.where`` evaluates both branches, so the
    # division happens even for the rows the mask discards, and an all-null
    # endpoint divides by nought.
    grouped["censored_share"] = _share(
        grouped["censored_pairs"],
        grouped["measured_pairs"] + grouped["censored_pairs"],
        grouped["rule_environments_counted"],
    )
    grouped["scope"] = scope
    grouped["radius"] = radius
    frame = grouped.reset_index()
    # An empty group-by leaves ``endpoint_key`` typed float64, which cannot be
    # merged against a frame whose keys are strings: pandas refuses the join
    # rather than returning nothing. The empty case is reachable -- a build with
    # no censored relationship at radius 0, or a split where no training pair
    # occupies one -- so the type is pinned here rather than at each caller.
    if frame.empty:
        frame["endpoint_key"] = frame["endpoint_key"].astype("object")
    return frame


def pooled_censored_share(per_fold: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """One censoring row per endpoint from a share computed fold by fold.

    A cross-validated run has no single training set: each fold has its own,
    and the rule environments its pairs occupy differ. Passing every delta as
    the training set instead -- which is the whole build -- gives a figure that
    is labelled "training rules" and is not one, and it cannot be the right
    figure for any fold, since it includes the rules only the held-out pairs
    reach.

    The counts are therefore summed across folds, which makes the share the
    mean of the folds' shares weighted by each fold's own evidence, and the
    scope says so. A rule environment two folds both train on is counted twice,
    which is what weighting by evidence means and is why this is a share and
    not a population.
    """
    frames = [frame for frame in per_fold if not frame.empty]
    if not frames:
        empty = censored_share(
            pd.DataFrame(
                columns=[
                    "rule_key", "rule_environment_key", "property_name",
                    "radius", "count", "censored_pairs",
                ]
            ).astype({"censored_pairs": "float64"}),
            pd.Series(dtype="object"),
        )
        return empty
    stacked = pd.concat(frames, ignore_index=True)
    # ``min_count=1`` again: a sum over nothing but missing counts is missing,
    # not nought. Nought would say the folds counted and found no blocked pair.
    def _sum(values: pd.Series) -> float:
        return values.sum(min_count=1)

    grouped = stacked.groupby("endpoint_key", sort=True).agg(
        measured_pairs=("measured_pairs", _sum),
        censored_pairs=("censored_pairs", _sum),
        rule_environments=("rule_environments", "sum"),
        rule_environments_counted=("rule_environments_counted", "sum"),
        rule_environments_uncounted=("rule_environments_uncounted", "sum"),
        folds=("endpoint_key", "size"),
    )
    grouped["censoring_coverage"] = _share(
        grouped["rule_environments_counted"], grouped["rule_environments"]
    )
    grouped["censored_share"] = _share(
        grouped["censored_pairs"],
        grouped["measured_pairs"] + grouped["censored_pairs"],
        grouped["rule_environments_counted"],
    )
    # Taken from the frames rather than asserted over them: a frame that fell
    # back to the whole build must not be relabelled as the training rules
    # merely because it was pooled.
    scopes = sorted({str(scope) for scope in stacked["scope"]})
    grouped["scope"] = (
        f"{scopes[0]}, pooled over folds" if len(scopes) == 1
        else "mixed (" + "; ".join(scopes) + "), pooled over folds"
    )
    grouped["radius"] = int(stacked["radius"].iloc[0])
    return grouped.reset_index()


def baseline_table(
    scores: pd.DataFrame, censoring: pd.DataFrame, *, split: str
) -> pd.DataFrame:
    """The table PR 5a ends with: per endpoint, per baseline, on one split."""
    table = scores.copy()
    table.insert(0, "split", split)
    merged = table.merge(
        censoring[
            [
                "endpoint_key", "censored_share", "censored_pairs",
                "censoring_coverage", "scope",
            ]
        ],
        on="endpoint_key",
        how="left",
    )
    return merged.sort_values(["endpoint_key", "baseline"]).reset_index(drop=True)


def as_rst(table: pd.DataFrame, columns: dict[str, str] | None = None) -> str:
    """Render a table as a reStructuredText simple table.

    Written out rather than taken from a library because the docs build is run
    with warnings as errors and a malformed table is a warning: the column
    widths here are computed from the content, so a long endpoint key cannot
    silently overflow its underline.
    """
    if columns:
        table = table[list(columns)].rename(columns=columns)
    rendered = table.copy()
    for column in rendered.columns:
        if pd.api.types.is_float_dtype(rendered[column]):
            rendered[column] = rendered[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.4g}"
            )
        else:
            rendered[column] = rendered[column].astype(str)
    headings = [str(column) for column in rendered.columns]
    widths = [
        max(len(heading), *(len(value) for value in rendered[column]))
        if len(rendered)
        else len(heading)
        for heading, column in zip(headings, rendered.columns, strict=True)
    ]
    rule = " ".join("=" * width for width in widths)
    lines = [rule, " ".join(h.ljust(w) for h, w in zip(headings, widths, strict=True)).rstrip()]
    lines.append(rule)
    for _, row in rendered.iterrows():
        lines.append(
            " ".join(
                str(value).ljust(width)
                for value, width in zip(row, widths, strict=True)
            ).rstrip()
        )
    lines.append(rule)
    return "\n".join(lines)


def as_markdown(table: pd.DataFrame, columns: dict[str, str] | None = None) -> str:
    """Render a table as GitHub-flavoured Markdown, for a pull request body.

    Pipes in the cells are escaped. An endpoint key is
    ``standard_type|standard_units|assay_organism``, so every row of a table of
    this graph's endpoints carries two of them, and unescaped they split the
    row into the wrong number of cells and the table renders as rubble.
    """
    if columns:
        table = table[list(columns)].rename(columns=columns)
    rendered = table.copy()
    for column in rendered.columns:
        if pd.api.types.is_float_dtype(rendered[column]):
            rendered[column] = rendered[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.4g}"
            )
    headings = [str(column) for column in rendered.columns]
    lines = ["| " + " | ".join(h.replace("|", "\\|") for h in headings) + " |"]
    lines.append("|" + "|".join("---" for _ in headings) + "|")
    for _, row in rendered.iterrows():
        lines.append(
            "| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
        )
    return "\n".join(lines)
