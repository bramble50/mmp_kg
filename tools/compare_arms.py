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

**The rows are not independent, and the resampling says so.** Matched pairs
share compounds: every pair built from one compound carries that compound's
measurement error and that compound's fragments into its own error, so the
errors of the pairs around a well-measured compound move together. Resampling
rows one at a time would count each of them as a fresh observation and make the
interval narrower than the evidence warrants -- which is the direction that
turns noise into a result. The unit resampled here is instead a **component of
the compound-sharing graph**: rows are joined when they share a compound, the
components are the groups that share no compound with each other, and whole
components are drawn with replacement. ``--cluster rows`` asks for the
row-level resampling, for comparison only.

**And a resample over very few components settles nothing.** On this build one
endpoint's 1,122 rows fall into 9 components, and a bootstrap over 9 units has
no resolution to speak of -- with components of wildly unequal size the
interval can even come out narrower than the row-level one, because whether the
few big components were drawn is most of the variation. So the component count
is reported for every comparison, and ``--min-groups`` (20 by default) leaves
out the endpoints where the interval would be an invitation to over-read it.

Usage::

    python tools/compare_arms.py experiment.json --split scaffold \\
        --against 'fragment_pair_mean' --arms 'gnn (endpoint)'
"""

from __future__ import annotations

import argparse
import hashlib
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


def compound_components(frame: pd.DataFrame) -> np.ndarray:
    """Group the rows into sets that share no compound with each other.

    Two rows are in the same group when they name a compound in common, or are
    joined through a chain of such rows -- the connected components of the graph
    whose vertices are compounds and whose edges are the pairs. Within a group
    the errors may move together; between groups they share no measurement and
    no fragment drawn from a shared compound.

    Union-find over ``from_id`` and ``to_id``, which is linear in the rows for
    every practical purpose and needs no graph library.
    """
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        root = node
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[node] != root:  # Path compression, so a chain stays cheap.
            parent[node], node = root, parent[node]
        return root

    left = frame["from_id"].astype("string").to_numpy()
    right = frame["to_id"].astype("string").to_numpy()
    for one, other in zip(left, right, strict=True):
        a, b = find(one), find(other)
        if a != b:
            parent[a] = b
    roots = [find(one) for one in left]
    numbering = {root: index for index, root in enumerate(dict.fromkeys(roots))}
    return np.array([numbering[root] for root in roots], dtype="int64")


def paired_difference(
    frame: pd.DataFrame,
    arm: str,
    against: str,
    *,
    resamples: int,
    seed: int,
    cluster: str = "compounds",
) -> dict:
    """One endpoint's paired comparison of ``arm`` against ``against``.

    The returned ``difference`` is ``arm``'s mean absolute error minus the
    other's, so a negative figure favours ``arm``. ``low`` and ``high`` are the
    2.5th and 97.5th percentiles of that mean over bootstrap resamples; an
    interval holding nought means the rows do not distinguish the two arms.

    ``cluster`` is what gets resampled: ``compounds`` draws whole components of
    the compound-sharing graph, which is the honest unit because rows built
    from one compound are not independent of each other, and ``rows`` draws
    rows, which understates the uncertainty by as much as that dependence is
    worth. ``groups`` reports how many components the rows fell into.
    """
    left, right = column_of(arm), column_of(against)
    both = frame[frame[left].notna() & frame[right].notna()]
    if both.empty:
        return {"n": 0, "groups": 0, "difference": None, "low": None, "high": None}

    error = (both[left] - both["delta"]).abs() - (both[right] - both["delta"]).abs()
    values = error.to_numpy(dtype="float64")
    if cluster == "rows":
        groups = len(values)
        totals, sizes = values, np.ones(len(values))
    elif cluster == "compounds":
        membership = compound_components(both)
        order = np.argsort(membership, kind="stable")
        sizes = np.bincount(membership).astype("float64")
        groups = len(sizes)
        # The rows of each component, laid end to end, so a drawn component is
        # a slice: its total error and its row count both come from one lookup.
        starts = np.concatenate([[0], np.cumsum(sizes)]).astype("int64")
        totals = np.add.reduceat(values[order], starts[:-1])
    else:
        raise ValueError(f"cluster must be 'compounds' or 'rows', not {cluster!r}")

    result = {
        "n": len(values),
        "groups": int(groups),
        "difference": float(values.mean()),
    }
    if groups < 2:
        # Resampling one unit with replacement draws that unit every time, so
        # every percentile is the point estimate and the interval comes out as
        # [d, d] -- a width of nought, which reads as certainty and is the
        # opposite of what one observation supports. The document split has an
        # endpoint of exactly one shared row.
        return {**result, "low": None, "high": None}
    means = _bootstrap_means(totals, sizes, resamples=resamples, seed=seed)
    return {
        **result,
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
    }


def _bootstrap_means(
    totals: np.ndarray,
    sizes: np.ndarray,
    *,
    resamples: int,
    seed: int,
    batch: int = 500_000,
) -> np.ndarray:
    """The resampled weighted means, generated in bounded batches.

    One ``(resamples, groups)`` matrix of indices and the two arrays indexed by
    it are held at once, and at the sizes this experiment reports -- 9,210 rows
    over 10,000 resamples -- that is about 1.5 GiB of int64 and float64 for a
    single endpoint, on a machine with 15 GiB for everything. The draws are
    made in batches of at most ``batch`` index values, one seeded generator
    across all of them, and only the means are kept.

    Each resample draws as many groups as there are, so a drawn group brings
    its own row count and the mean has to be weighted by it; with ``rows`` as
    the unit every size is one and this is the ordinary bootstrap mean.
    """
    groups = len(sizes)
    generator = np.random.default_rng(seed)
    per_batch = max(1, batch // max(groups, 1))
    means = np.empty(resamples, dtype="float64")
    done = 0
    while done < resamples:
        rows = min(per_batch, resamples - done)
        draws = generator.integers(0, groups, size=(rows, groups))
        means[done : done + rows] = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        done += rows
    return means


def compare(
    frame: pd.DataFrame,
    arms: list[str],
    against: str,
    *,
    resamples: int = 10000,
    seed: int = 0,
    minimum: int = 1,
    cluster: str = "compounds",
    min_groups: int = 1,
) -> pd.DataFrame:
    """One row per (endpoint, arm), largest endpoint first.

    An endpoint whose rows fall into fewer than ``min_groups`` independent
    components is left out: its interval would be a bootstrap over a handful of
    units, which says less than the count of units does.
    """
    rows = []
    for endpoint, group in frame.groupby("endpoint_key", sort=False):
        for arm in arms:
            result = paired_difference(
                group, arm, against, resamples=resamples, seed=seed, cluster=cluster
            )
            if result["n"] < minimum or result["groups"] < min_groups:
                continue
            rows.append({"endpoint_key": endpoint, "arm": arm, "against": against, **result})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(["n", "endpoint_key"], ascending=[False, True]).reset_index(
        drop=True
    )


def predictions_of(results: dict, path: Path, split: str) -> pd.DataFrame:
    """The predictions of ``split``, checked against the run that wrote them.

    The JSON was parsed and thrown away, so a run written to a path that an
    earlier run had used would be compared against the earlier run's
    predictions -- a stale CSV beside a JSON that never mentions that split,
    silently answering for it. Reusing one output path for a single split is
    the ordinary way to arrive there.

    So: the split must be in the JSON, the CSV must carry the digest that split
    recorded, and -- for a JSON from before digests were recorded -- it must at
    least hold the number of rows that split recorded as scored. A row count is
    the weaker check by a long way: the default and sensitivity runs cover the
    same folds, so their predictions files match row for row in length and
    differ only in the numbers, and one can stand in for the other unnoticed.
    """
    splits = {entry.get("split"): entry for entry in results.get("splits", [])}
    if split not in splits:
        raise SystemExit(
            f"{path} holds no split named {split!r}; it has "
            f"{sorted(name for name in splits if name)}. A predictions file "
            "beside it may be another run's."
        )
    predictions = path.with_suffix(f".{split}.predictions.csv.gz")
    if not predictions.exists():
        raise SystemExit(f"{predictions} is missing; the run wrote no predictions there.")
    recorded = splits[split].get("predictions_sha256")
    if recorded is not None:
        digest = hashlib.sha256(predictions.read_bytes()).hexdigest()
        if digest != recorded:
            raise SystemExit(
                f"{predictions} has digest {digest[:12]} where {path} records "
                f"{str(recorded)[:12]} for the {split} split. The predictions "
                "are not the ones this run wrote."
            )
    frame = pd.read_csv(predictions)
    scored = splits[split].get("rows_scored")
    if scored is not None and len(frame) != scored:
        raise SystemExit(
            f"{predictions} holds {len(frame)} rows where {path} records "
            f"{scored} scored for the {split} split. The two are from "
            "different runs."
        )
    if recorded is None:
        print(
            f"warning: {path} records no digest for the {split} split, so the "
            f"predictions are checked by row count alone ({len(frame)} rows). "
            "A file of the same length from another run would pass.",
            file=sys.stderr,
        )
    return frame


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
    parser.add_argument(
        "--min-groups", type=int, default=20,
        help="Skip endpoints whose rows fall into fewer independent components "
        "than this: a bootstrap over a handful of units resolves nothing.",
    )
    parser.add_argument(
        "--cluster", default="compounds", choices=("compounds", "rows"),
        help="What the bootstrap resamples: components of the compound-sharing "
        "graph (the default, and the honest unit) or rows.",
    )
    args = parser.parse_args(argv)

    results = json.loads(args.results.read_text(encoding="utf-8"))
    frame = predictions_of(results, args.results, args.split)
    table = compare(
        frame,
        [arm.strip() for arm in args.arms.split(";") if arm.strip()],
        args.against,
        resamples=args.resamples,
        seed=args.seed,
        minimum=args.min_n,
        cluster=args.cluster,
        min_groups=args.min_groups,
    )
    if table.empty:
        print("no endpoint had rows both arms answered", file=sys.stderr)
        return 1
    print(table.to_string(index=False, float_format=lambda value: f"{value:+.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
