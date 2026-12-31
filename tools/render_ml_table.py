#!/usr/bin/env python3
"""Render a baseline run's JSON as one table per split, for a report.

Separate from ``tools/run_ml_baselines.py`` so that the table can be redrawn
without re-running the experiment -- which matters here, because the
``mmpdb predict`` arm takes half an hour of subprocesses and a table that has
to be regenerated to change a column heading invites someone to edit the
numbers by hand instead.

One row per endpoint, the arms as columns, MAE and RMSE side by side, and the
test-set size and censored share beside them. Never a row averaging the
endpoints together: supervision on this graph is spread unevenly enough that
such a row would be the largest endpoint's figure wearing a hat.

Usage::

    python tools/render_ml_table.py baselines.json --format rst
    python tools/render_ml_table.py baselines.json --arms 'global_mean;mmpdb_predict'
    python tools/render_ml_table.py baselines.json --table covered-pooled
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from mmp_kg.ml import report

#: Short column headings, so a table of eight arms still fits a terminal.
SHORT = {
    "global_mean": "(a) mean",
    "fragment_pair_mean": "(b) rule",
    "descriptor_gbm": "(c) GBM",
    "mmpdb_predict": "(d) mmpdb",
    "global_mean (endpoint)": "(a) mean, pooled",
    "fragment_pair_mean (endpoint)": "(b) rule, pooled",
    "descriptor_gbm (endpoint)": "(c) GBM, pooled",
    "fragment_pair_mean (covered)": "(b) rule, covered",
    "fragment_pair_mean (endpoint, covered)": "(b) rule, pooled, covered",
    "gnn (assay)": "(e) gnn, per assay",
    "gnn (endpoint + assay)": "(f) gnn, pooled + assay",
    "gnn (endpoint)": "(g) gnn, pooled",
}


#: What each table of a run holds, for the heading over it.
SUBSETS = {
    "mmpdb": "rows 'mmpdb predict' answered",
    "covered": "rows with a per-assay training rule",
    "covered-pooled": "rows with a training rule when the assays are pooled",
}


def subset_size(table: pd.DataFrame) -> pd.Series:
    """How many rows each endpoint contributes to this table.

    Every arm's record carries how many of the endpoint's rows it answered and
    how many it did not, and the two sum to the same membership for each arm,
    so the size does not depend on which arm is read. Taking it from whichever
    arm comes first makes the number mean something different depending on the
    order the arms were asked for: with the default order the document split's
    pooled-covered subset read "0 rows scored" for 2,632 rows across four
    endpoints, because the per-assay arms answer none of them, and any positive
    ``--min-n`` then emptied the table.
    """
    if table.empty:
        return pd.Series(dtype="int64")
    return (
        (table["n"].fillna(0) + table["n_unanswered"].fillna(0))
        .groupby(table["endpoint_key"])
        .max()
        .astype("int64")
    )


def wide(table: pd.DataFrame, arms: list[str], *, min_n: int = 0) -> pd.DataFrame:
    """One row per endpoint, MAE and RMSE per arm as columns.

    ``min_n`` drops the endpoints with fewer than that many rows *before* the
    columns are chosen, so that an arm earns its own ``n`` column by differing
    from the others on a row that is rendered. One endpoint of a single row
    that no arm answered would otherwise give every arm an ``n`` column in a
    table the endpoint itself is cut from.
    """
    present = [arm for arm in arms if arm in set(table["baseline"])]
    rows = table[table["baseline"].isin(present)]
    if min_n > 0 and not rows.empty:
        keep = subset_size(rows)
        rows = rows[rows["endpoint_key"].isin(keep[keep >= min_n].index)]
        present = [arm for arm in present if arm in set(rows["baseline"])]

    # Every endpoint in the table, whatever any arm made of it. ``pivot_table``
    # drops an all-NaN row as readily as an all-NaN column, so an endpoint none
    # of the selected arms could answer disappears from the error pivots, and an
    # index taken from one of those removes it from the output altogether. That
    # is the wrong way round: with ``--arms mmpdb_predict`` the three endpoints
    # mmpdb answered nothing for -- kd, pka_a2, pka_b2 on the scaffold split --
    # vanished from a table whose purpose is partly to show where it answered
    # nothing, while the endpoints it did answer stayed. A coverage failure must
    # not be reported as an absence.
    endpoints = subset_size(rows).index

    def pivot(values: str) -> pd.DataFrame:
        # Reindexed onto the arms asked for as well, because an arm that is in
        # the run but answered none of a subset's rows has ``n = 0`` and no
        # error: it survives in the sizes pivot and vanishes from the error
        # pivots, and looking it up then raises rather than rendering an empty
        # cell. That happens on the real run too -- the per-assay arms answer
        # nothing on the document split's pooled-covered subset.
        wide_frame = rows.pivot_table(
            index="endpoint_key", columns="baseline", values=values
        )
        return wide_frame.reindex(index=endpoints, columns=present)

    mae = pivot("mae")
    rmse = pivot("rmse")
    sizes = pivot("n").fillna(0)
    censored = (
        rows.groupby("endpoint_key")["censored_share"].first().rename("censored")
    )
    if not present:
        # A split where no arm answered anything. Rendering nothing is the
        # honest output; raising would take the other split's table with it.
        return pd.DataFrame(columns=["endpoint_key", "n", "censored"])

    frame = pd.DataFrame(index=endpoints)
    # The subset's own size, not the first arm's answered count. Every arm's
    # row carries how many of the subset's rows it answered and how many it did
    # not, so the two sum to the subset's membership and agree across the arms.
    # Taking ``n`` from whichever arm comes first makes the column mean
    # something different depending on the order they were asked for: with the
    # default order the document split's pooled-covered subset reads "0 rows
    # scored" for 2,632 rows across four endpoints, because the per-assay
    # global mean answers none of them, and any positive --min-n then empties
    # the table.
    membership = subset_size(rows).reindex(endpoints).fillna(0).astype("int64")
    reference = membership
    frame["n"] = membership
    frame["censored"] = censored
    for arm in present:
        label = SHORT.get(arm, arm)
        own = sizes[arm].fillna(0).astype("int64")
        # An arm scored on a different number of rows gets its own n beside its
        # error, because the two are not comparable without it: 'mmpdb predict'
        # is run on a capped sample and declines the pairs whose rule it never
        # saw, so its MAE is over a subset of the rows the others answered.
        if not own.equals(reference):
            frame[f"n {label}"] = own
        frame[f"MAE {label}"] = mae[arm]
        frame[f"RMSE {label}"] = rmse[arm]
    return frame.sort_values("n", ascending=False).reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--format", choices=("rst", "markdown"), default="markdown")
    parser.add_argument(
        # Semicolons, not commas: an arm's own name can contain a comma --
        # "fragment_pair_mean (endpoint, covered)" does -- and splitting on
        # commas drops it from the table without a word, which is the quiet
        # way for this script to misreport a run.
        "--arms", default=";".join(SHORT),
        help="Semicolon-separated arm names, in the order the columns should "
             "read. Semicolons because an arm's name can contain a comma.",
    )
    parser.add_argument(
        "--min-n", type=int, default=0,
        help="Drop endpoints with fewer than this many scored rows.",
    )
    parser.add_argument(
        "--table", choices=("main", "mmpdb", "covered", "covered-pooled"),
        default="main",
        help="Which table: the whole held-out set, the rows 'mmpdb predict' "
             "answered, or the rows where a per-assay training rule existed. "
             "The two subsets re-score every arm on those rows, so an arm's "
             "figure there is comparable with the others'.",
    )
    args = parser.parse_args(argv)

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    arms = [arm.strip() for arm in args.arms.split(";") if arm.strip()]
    render = report.as_rst if args.format == "rst" else report.as_markdown

    for split in payload["splits"]:
        key = {
            "main": "table",
            "mmpdb": "mmpdb_subset_table",
            "covered": "covered_subset_table",
            "covered-pooled": "pooled_covered_subset_table",
        }[args.table]
        records = split.get(key)
        if not records:
            print(f"\n{split['split']} split: no {key}")
            continue
        frame = pd.DataFrame(records)
        # Counted over every endpoint, before --min-n drops the thin ones, so
        # that the heading describes the table's row set rather than the rows
        # left on screen -- and from the subset's own membership rather than
        # from whichever arm happens to be first.
        rows_in_table = int(subset_size(frame).sum())
        table = wide(frame, arms, min_n=args.min_n)
        # The whole held-out set's size belongs over the whole held-out set's
        # table and nowhere else: over a subset it would overstate the rows the
        # figures beneath it were measured on by an order of magnitude.
        if args.table == "main":
            heading = f"{split['split']} split, {split['rows_scored']} rows scored"
        else:
            heading = (
                f"{split['split']} split, {SUBSETS[args.table]}, "
                f"{rows_in_table} rows scored"
            )
        print(f"\n{heading}\n")
        print(render(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
