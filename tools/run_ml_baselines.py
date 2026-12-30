#!/usr/bin/env python3
"""Run the four baselines over the graph, per endpoint, on both splits.

This is the stage that has to come before a model is built, because its answer
can make the model pointless. If a fragment-pair mean already predicts an
endpoint as well as anything could, that is worth knowing before a graph
network is trained for it -- and if the global mean is not beaten either, the
endpoint has no learnable signal at this sample size at all.

Nothing here is tuned. There is one configuration, it is run once per split,
and the figures it produces are the figures reported. Only the descriptor
baseline has a random seed, and it is recorded in the output.

Usage::

    python tools/run_ml_baselines.py -o baselines.json
    python tools/run_ml_baselines.py --split scaffold --mmpdb-sample 0 -o quick.json

``--mmpdb-sample`` caps how many test rows per endpoint and fold are sent to
``mmpdb predict``, which runs one subprocess per pair and is by far the slowest
part. 0 skips it. Whatever it is set to is recorded in the output and belongs
beside any figure read from it, because that baseline is then measured on a
subset and the other three are measured on the whole test set. The subset table
re-scores the other three on exactly the rows mmpdb answered, so the comparison
with mmpdb is like for like.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mmp_kg.ml import baselines, export, leakage, report, scaling, splits
from mmp_kg.settings import Settings

_logger = logging.getLogger("run_ml_baselines")

#: The arms the table reports, and the column each writes into.
ARMS = {
    "global_mean": "pred_global_mean",
    "fragment_pair_mean": "pred_fragment_pair_mean",
    "descriptor_gbm": "pred_descriptor_gbm",
    "mmpdb_predict": "pred_mmpdb_predict",
}

#: The same three arms fitted on the endpoint rather than on the assay column.
#: They exist because of a structural fact about this graph rather than as an
#: extra: a property column belongs to exactly one ChEMBL document, so on a
#: leave-one-document-out split every held-out column has **no training rows
#: at all** and a per-assay baseline cannot answer. Pooling on the endpoint is
#: the only way such a fold can be predicted, which is the (b)/(d) question
#: arriving a stage earlier than expected. ``mmpdb predict`` has no endpoint
#: form: its property is an mmpdb column, so it is per assay by construction.
POOLED_ARMS = {
    "global_mean (endpoint)": "pooled_global_mean",
    "fragment_pair_mean (endpoint)": "pooled_fragment_pair_mean",
    "descriptor_gbm (endpoint)": "pooled_descriptor_gbm",
}


def _sample_for_mmpdb(
    test: pd.DataFrame, cap: int, seed: int, fold: int
) -> pd.DataFrame:
    """Up to ``cap`` test rows per endpoint, drawn reproducibly.

    Drawn per endpoint rather than over the whole fold so that a thin endpoint
    is not crowded out by LogD7.4, which holds most of the deltas on this
    graph and would otherwise take nearly every slot.
    """
    if cap <= 0 or test.empty:
        return test.iloc[:0]
    rng = np.random.default_rng([seed, fold])
    chosen = []
    for _, rows in test.groupby("endpoint_key", sort=True):
        if len(rows) <= cap:
            chosen.append(rows)
            continue
        picks = rng.choice(len(rows), size=cap, replace=False)
        chosen.append(rows.iloc[np.sort(picks)])
    return pd.concat(chosen) if chosen else test.iloc[:0]


def run_split(
    name: str,
    split: splits.Split,
    deltas: pd.DataFrame,
    graph: export.GraphExport,
    descriptor_table: pd.DataFrame,
    *,
    seed: int,
    mmpdb_sample: int,
    fragdb: Path | None,
    work_dir: Path,
    workers: int = 1,
) -> dict:
    """Every baseline, every fold, one split."""
    splits.assert_no_compound_crosses(split, deltas)
    crossing = splits.crossing_report(split, deltas)
    _logger.info("%s split rows per fold:\n%s", name, crossing.to_string(index=False))

    columns = list(ARMS.values()) + list(POOLED_ARMS.values())
    predictions = pd.DataFrame(
        {column: np.nan for column in columns}, index=deltas.index
    )
    notes: dict[str, list] = {arm: [] for arm in list(ARMS) + list(POOLED_ARMS)}
    scaler_summary = []
    mmpdb_rows: list[pd.Index] = []

    for fold in split.folds():
        train, test = split.split(deltas, fold)
        if train.empty or test.empty:
            _logger.warning("%s split fold %d has no %s rows; skipped",
                            name, fold, "training" if train.empty else "test")
            continue
        train_compounds = set(train["from_id"]) | set(train["to_id"])

        # Trap 2: the stored z scale is fitted over the whole build. Refitting
        # here is what makes a standardised figure honest; the baselines below
        # are scored on the property's own scale, so the refit is recorded
        # rather than applied, and the arms in PR 5b use it.
        scaler = scaling.fit_train_only(graph.values, train_compounds)
        scaler_summary.append(
            {
                "fold": fold,
                "properties_fitted": len(scaler.centre),
                "properties_without_spread": len(scaler.unscalable),
                "train_compounds": len(train_compounds),
            }
        )

        for prediction in (
            baselines.global_mean(train, test),
            baselines.fragment_pair_mean(train, test, graph.pair_rules),
            baselines.descriptor_gbm(train, test, descriptor_table, seed=seed),
        ):
            predictions.loc[test.index, ARMS[prediction.name]] = prediction.predicted
            notes[prediction.name].append({"fold": fold, **prediction.notes})

        pooled = (
            baselines.global_mean(train, test, column="endpoint_key"),
            baselines.fragment_pair_mean(
                train, test, graph.pair_rules, label_column="endpoint_key"
            ),
            baselines.descriptor_gbm(
                train, test, descriptor_table, seed=seed,
                label_column="endpoint_key",
            ),
        )
        for arm, prediction in zip(POOLED_ARMS, pooled, strict=True):
            predictions.loc[test.index, POOLED_ARMS[arm]] = prediction.predicted
            notes[arm].append({"fold": fold, **prediction.notes})

        if mmpdb_sample > 0 and fragdb is not None:
            sample = _sample_for_mmpdb(test, mmpdb_sample, seed, fold)
            if not sample.empty:
                started = time.time()
                properties_file = work_dir / f"{name}-fold{fold}.properties"
                written = baselines.write_training_properties(
                    graph.values, train_compounds, properties_file
                )
                database = work_dir / f"{name}-fold{fold}.mmpdb"
                indexed = baselines.index_training_mmpdb(
                    fragdb, properties_file, database
                )
                smiles = pd.Series(
                    graph.compounds["smiles"].to_numpy(),
                    index=graph.compounds["public_id"].to_numpy(),
                )
                prediction = baselines.mmpdb_predict(
                    sample, smiles, database, workers=workers
                )
                _logger.info(
                    "%s split fold %d: mmpdb predict answered %d of %d in %.0f s",
                    name, fold, prediction.notes["answered"],
                    prediction.notes["attempted"], time.time() - started,
                )
                predictions.loc[sample.index, ARMS["mmpdb_predict"]] = (
                    prediction.predicted
                )
                mmpdb_rows.append(sample.index)
                notes["mmpdb_predict"].append(
                    {
                        "fold": fold,
                        "properties_file": written,
                        "index": indexed,
                        "seconds": round(time.time() - started, 1),
                        **prediction.notes,
                    }
                )
                database.unlink(missing_ok=True)

    # Only the rows a fold actually held out are scored. A crossing row was
    # never in any test set, so counting it as a row a baseline failed to
    # answer would read as a failure of the baseline rather than as the cost of
    # the split, which is reported separately above.
    held_out = splits.fold_of_pairs(split, deltas) >= 0
    scored = deltas.join(predictions)[held_out]
    endpoint_of = graph.endpoint_of()
    censoring = report.censored_share(
        graph.rule_statistics,
        endpoint_of,
        pair_rules=graph.pair_rules,
        train_pairs=deltas,
    )
    arms_present = {
        arm: column
        for arm, column in {**ARMS, **POOLED_ARMS}.items()
        if scored[column].notna().any()
    }
    scores = report.per_endpoint(scored, arms_present)
    table = report.baseline_table(scores, censoring, split=name)

    subset_table = None
    if mmpdb_rows:
        index = mmpdb_rows[0]
        for extra in mmpdb_rows[1:]:
            index = index.append(extra)
        subset = scored.loc[index]
        subset = subset[subset[ARMS["mmpdb_predict"]].notna()]
        if not subset.empty:
            subset_scores = report.per_endpoint(subset, arms_present)
            subset_table = report.baseline_table(
                subset_scores, censoring, split=f"{name} (mmpdb subset)"
            )

    return {
        "split": name,
        "seed": split.seed,
        "folds": split.n_folds,
        "groups": int(split.group_of_compound.nunique()),
        "compounds_assigned": len(split.fold_of_compound),
        "rows_per_fold": crossing.to_dict("records"),
        "rows_scored": int(held_out.sum()),
        "train_only_rescaling": scaler_summary,
        "notes": notes,
        "table": table.to_dict("records"),
        "mmpdb_subset_table": (
            subset_table.to_dict("records") if subset_table is not None else None
        ),
        "_table": table,
        "_subset_table": subset_table,
        "_scored": scored,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--scale", default=export.DEFAULT_SCALE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=splits.DEFAULT_FOLDS)
    parser.add_argument(
        "--split", choices=("scaffold", "document", "both"), default="both"
    )
    parser.add_argument(
        "--mmpdb-sample", type=int, default=0,
        help="Test rows per endpoint and fold sent to 'mmpdb predict'; 0 skips it.",
    )
    parser.add_argument(
        "--fragdb", type=Path, default=None,
        help="The build's .fragdb, needed to index a training-only mmpdb for "
             "the 'mmpdb predict' baseline.",
    )
    parser.add_argument(
        "--work-dir", type=Path, default=Path("./mmpkg_ml_work"),
        help="Where the training-only properties files and databases are written.",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Concurrent 'mmpdb predict' processes. Each prediction is "
             "independent and is written back under its own index, so this "
             "changes the wall clock and not the result.",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose > 1 else
        logging.INFO if args.verbose else logging.WARNING,
        format="[%(asctime)s] %(levelname)s:%(name)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    settings = Settings()
    started = time.time()
    graph = export.export_graph(settings, scale=args.scale, seed=args.seed)
    _logger.info("Counts read from Neo4j: %s", graph.counts)

    # Trap 3, asserted rather than assumed: nothing the baselines are given
    # carries a statistic computed from the deltas.
    leakage.assert_no_stored_statistics(graph.rule_statistics, "rule_statistics export")

    deltas = graph.with_endpoints()
    smiles = pd.Series(
        graph.compounds["smiles"].to_numpy(),
        index=graph.compounds["public_id"].to_numpy(),
    )
    descriptor_table = baselines.descriptors(smiles)

    work_dir = args.work_dir.expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    wanted = ("scaffold", "document") if args.split == "both" else (args.split,)
    results = []
    for name in wanted:
        split = (
            splits.scaffold_split(graph.scaffolds, seed=args.seed, n_folds=args.folds)
            if name == "scaffold"
            else splits.document_split(graph.documents, seed=args.seed)
        )
        results.append(
            run_split(
                name, split, deltas, graph, descriptor_table,
                seed=args.seed,
                mmpdb_sample=args.mmpdb_sample,
                fragdb=args.fragdb,
                work_dir=work_dir,
                workers=args.workers,
            )
        )

    payload = {
        "provenance": {
            **graph.provenance,
            "folds": args.folds,
            "mmpdb_sample": args.mmpdb_sample,
            "mmpdb_workers": args.workers,
            "seconds": round(time.time() - started, 1),
            "runs": 1,
        },
        "counts": graph.counts,
        "deltas_on_scale": len(deltas),
        "endpoints": int(deltas["endpoint_key"].nunique()),
        "property_columns": int(deltas["property_name"].nunique()),
        "stored_scale_note": scaling.stored_scale_is_a_leak(graph.counts),
        "splits": [
            {key: value for key, value in result.items() if not key.startswith("_")}
            for result in results
        ],
    }
    args.output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    for result in results:
        print(f"\n== {result['split']} split ==")
        print(report.as_markdown(result["_table"]))
        if result["_subset_table"] is not None:
            print(f"\n-- {result['split']} split, rows mmpdb predict answered --")
            print(report.as_markdown(result["_subset_table"]))
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
