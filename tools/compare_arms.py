#!/usr/bin/env python3
"""Compare two arms of a run on the rows they both answered, per endpoint.

A table of mean errors says which arm had the lower figure. It does not say
whether the difference is worth anything, and on this build the endpoints where
a graph arm wins are small: three of them hold 847 rows between them, with
margins from 0.003 to 0.018. A difference of that size on 113 rows is not a
result, and reporting it as one would be exactly the thing the experiment set
out not to do.

So: the paired difference in absolute error, row by row, over the rows both
arms answered, with a bootstrap interval for its mean. Paired because the two
arms answer the same rows and the rows differ enormously among themselves --
the pairing removes that variance and leaves the difference between the arms.

Usage::

    python tools/compare_arms.py experiment.json --split scaffold \\
        --against 'fragment_pair_mean' --arms 'gnn (endpoint)'
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def column_of(arm: str) -> str:
    """``gnn (endpoint + assay)`` is written as ``pred_gnn_endpoint_with_assay``."""
    name = (
        arm.replace(" + ", "_with_")
        .replace(" (", "_")
        .replace(")", "")
        .replace(" ", "_")
    )
    return f"pred_{name}"


def paired_difference(
    frame: pd.DataFrame,
    arm: str,
    against: str,
    *,
    resamples: int,
    seed: int,
) -> dict:
    """One endpoint's paired comparison of ``arm`` against ``against``.

    The returned ``difference`` is ``arm``'s mean absolute error minus the
    other's, so a negative figure favours ``arm``. ``low`` and ``high`` are the
    2.5th and 97.5th percentiles of that mean over bootstrap resamples of the
    rows; an interval holding nought means the rows do not distinguish the two
    arms.
    """
    left, right = column_of(arm), column_of(against)
    both = frame[frame[left].notna() & frame[right].notna()]
    if both.empty:
        return {"n": 0, "difference": None, "low": None, "high": None}

    error = (both[left] - both["delta"]).abs() - (both[right] - both["delta"]).abs()
    values = error.to_numpy(dtype="float64")
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, len(values), size=(resamples, len(values)))
    means = values[draws].mean(axis=1)
    return {
        "n": len(values),
        "difference": float(values.mean()),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
    }


def compare(
    frame: pd.DataFrame,
    arms: list[str],
    against: str,
    *,
    resamples: int = 10000,
    seed: int = 0,
    minimum: int = 1,
) -> pd.DataFrame:
    """One row per (endpoint, arm), largest endpoint first."""
    rows = []
    for endpoint, group in frame.groupby("endpoint_key", sort=False):
        for arm in arms:
            result = paired_difference(
                group, arm, against, resamples=resamples, seed=seed
            )
            if result["n"] < minimum:
                continue
            rows.append({"endpoint_key": endpoint, "arm": arm, "against": against, **result})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(["n", "endpoint_key"], ascending=[False, True]).reset_index(
        drop=True
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="The run's JSON.")
    parser.add_argument("--split", default="scaffold", help="Which split's predictions.")
    parser.add_argument(
        "--against", default="fragment_pair_mean", help="The arm being compared against."
    )
    parser.add_argument(
        "--arms", default="gnn (assay);gnn (endpoint + assay);gnn (endpoint)",
        help="Semicolon-separated arms to compare.",
    )
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-n", type=int, default=1, help="Skip endpoints with fewer shared rows."
    )
    args = parser.parse_args(argv)

    json.loads(args.results.read_text(encoding="utf-8"))
    path = args.results.with_suffix(f".{args.split}.predictions.csv.gz")
    frame = pd.read_csv(path)
    table = compare(
        frame,
        [arm.strip() for arm in args.arms.split(";") if arm.strip()],
        args.against,
        resamples=args.resamples,
        seed=args.seed,
        minimum=args.min_n,
    )
    if table.empty:
        print("no endpoint had rows both arms answered", file=sys.stderr)
        return 1
    print(table.to_string(index=False, float_format=lambda value: f"{value:+.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
