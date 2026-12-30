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
}


#: What each table of a run holds, for the heading over it.
SUBSETS = {
    "mmpdb": "rows 'mmpdb predict' answered",
    "covered": "rows with a per-assay training rule",
    "covered-pooled": "rows with a training rule when the assays are pooled",
}


def wide(table: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    """One row per endpoint, MAE and RMSE per arm as columns."""
    present = [arm for arm in arms if arm in set(table["baseline"])]
    rows = table[table["baseline"].isin(present)]

    def pivot(values: str) -> pd.DataFrame:
        # Reindexed onto the arms asked for, because ``pivot_table`` drops a
        # column that is entirely NaN. An arm that is in the run but answered
        # none of a subset's rows has ``n = 0`` and no error, so it survives in
        # the sizes pivot and vanishes from the error pivots; looking it up
        # then raises rather than rendering an empty cell. This happens on the
        # real run: the per-assay arms answer nothing on the document split's
        # pooled-covered subset.
        wide_frame = rows.pivot_table(
            index="endpoint_key", columns="baseline", values=values
        )
        return wide_frame.reindex(columns=present)

    mae = pivot("mae")
    rmse = pivot("rmse")
    sizes = pivot("n")
    censored = (
        rows.groupby("endpoint_key")["censored_share"].first().rename("censored")
    )
    if not present:
        # A split where no arm answered anything. Rendering nothing is the
        # honest output; raising would take the other split's table with it.
        return pd.DataFrame(columns=["endpoint_key", "n", "censored"])

    frame = pd.DataFrame(index=mae.index)
    reference = sizes[present[0]].fillna(0).astype("int64")
    frame["n"] = reference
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
        table = wide(pd.DataFrame(records), arms)
        # Counted before --min-n drops the thin endpoints, so that the heading
        # describes the table's row set rather than the rows left on screen.
        rows_in_table = int(table["n"].sum())
        table = table[table["n"] >= args.min_n]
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
