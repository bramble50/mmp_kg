"""Analyse one attributed CSV export, with PROPERTY_DELTA_BOUND, outside the graph."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd
from scipy.stats import false_discovery_control

from mmp_kg.utils.interval_statistics import compare, normality, oriented


def read(root, name):
    with (root / f"get_{name}.csv").open(newline="") as stream:
        yield from csv.DictReader(stream)


def analyse(root, output):
    """Rebuild rule samples in mmpdb row order, retaining repeated contexts."""
    pairs = defaultdict(list)
    samples = defaultdict(list)
    builds = set()
    for file, column in [
        ("compound_property_delta_edges", "delta"),
        ("compound_property_delta_bounds", "bound"),
    ]:
        for row in read(root, file):
            if row["scale"] == "z":
                continue
            builds.add(row["document_key"])
            prop = row["property_name"]
            value = float(row[column])
            pairs[row["start_id"], row["end_id"]].append(
                (prop, row.get("direction", "point"), value)
            )
            if column == "delta":
                samples[prop].append(value)
    if len(builds) != 1:
        raise ValueError("Expected one attributed build")
    observations = defaultdict(lambda: {"point": [], "upper": [], "lower": []})
    for row in read(root, "compound_measured_pair_edges"):
        a, b = row["start_id"], row["end_id"]
        for prop, kind, value in pairs.get(tuple(sorted((a, b))), ()):
            side, signed = oriented(a, b, kind, value)
            observations[row["rule_environment_key"] + "|" + prop][side].append(signed)

    output.mkdir(parents=True, exist_ok=True)
    checks = defaultdict(list)
    with (output / "rules.csv").open("x", newline="") as stream:
        writer = None
        for file in ("fragment_fragment_edges", "censored_rule_environment_edges"):
            for row in read(root, file):
                if row["scale"] == "z":
                    continue
                key = row["rule_key"]
                prop = row["property_name"]
                obs = observations.pop(key, {"point": [], "upper": [], "lower": []})
                x, u, l = obs["point"], obs["upper"], obs["lower"]
                blocked = int(row["censored_pairs"])
                if (
                    row["document_key"] not in builds
                    or len(x) != int(row["count"])
                    or len(u) + len(l) > blocked
                ):
                    raise ValueError(f"Inconsistent export for {key}")
                if row["radius"] == "0" and len(x) >= 5:
                    _, p = normality(x)
                    if p is not None:
                        checks[prop].append(p)
                stored = {
                    k: float(row[k]) if row[k] else None for k in ("avg", "p_value", "paired_t")
                }
                if blocked:
                    result = compare(x, u, l, **stored)
                else:
                    # With points alone the location MLE is the stored mean.
                    result = {
                        "status": "exact only",
                        "estimate": stored["avg"],
                        "change": 0.0,
                        "magnitude_change": 0.0,
                    }
                data = {
                    k: row[k]
                    for k in (
                        "rule_key",
                        "property_name",
                        "scale",
                        "radius",
                        "document_key",
                        "count",
                        "censored_pairs",
                    )
                }
                data.update(upper=len(u), lower=len(l), **stored, **result)
                if writer is None:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=list(data)
                        + [
                            field
                            for field in ("sigma", "exact_lr_p", "interval_lr_p")
                            if field not in data
                        ],
                    )
                    writer.writeheader()
                writer.writerow(data)
    if observations:
        raise ValueError(f"Missing rule statistics for {len(observations)} groups")
    summarise(output)
    diagnostics = []
    for prop, x in sorted(samples.items()):
        w, p = normality(x)
        diagnostics.append(
            {
                "property_name": prop,
                "n": len(x),
                "w": w,
                "p": p,
                "tested": len(checks[prop]),
                "rejected": sum(v < 0.05 for v in checks[prop]),
            }
        )
    pd.DataFrame(diagnostics).to_csv(output / "normality.csv", index=False)


def summarise(output):
    """Compare like-for-like samples and correct within each scale."""
    frames = []
    for chunk in pd.read_csv(output / "rules.csv", chunksize=20000):
        frames.append(chunk.loc[chunk.status.eq("fitted") & chunk.avg.notna()])
    fitted = pd.concat(frames, ignore_index=True)
    comparable = fitted.dropna(subset=["interval_lr_p"]).copy()
    for column in ("p_value", "exact_lr_p", "interval_lr_p"):
        comparable[column + "_bh"] = comparable.groupby("scale")[column].transform(
            lambda series: false_discovery_control(series.to_numpy())
        )
    comparable.to_csv(output / "tests.csv", index=False)
    summary = []
    for prop, part in fitted.groupby("property_name"):
        tests = comparable[comparable.property_name == prop]
        row = {
            "property_name": prop,
            "fits": len(part),
            "tested": len(tests),
            "mean_avg": part.avg.mean(),
            "mean_estimate": part.estimate.mean(),
            "mean_change": part.change.mean(),
            "median_absolute_change": part.change.abs().median(),
            "mean_magnitude_change": part.magnitude_change.mean(),
            "larger": (part.magnitude_change > 1e-9).sum(),
            "smaller": (part.magnitude_change < -1e-9).sum(),
        }
        for column in ("p_value", "exact_lr_p"):
            before = tests[column] < 0.05
            after = tests.interval_lr_p < 0.05
            row[column + "_gained"] = (~before & after).sum()
            row[column + "_lost"] = (before & ~after).sum()
        summary.append(row)
    pd.DataFrame(summary).to_csv(output / "movement.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyse(args.export, args.output)
