#!/usr/bin/env python3
"""Run the three model arms against PR 5a's baselines, on identical folds.

The question is whether the graph structure -- the transformations, the
environments at six radii, the shared scaffolds -- predicts a property change
better than methods that ignore it, and whether pooling assays onto a shared
endpoint helps or hurts. Three arms answer the second question by construction:

``gnn (assay)``
    one task per assay, the target standardised within the assay;
``gnn (endpoint + assay)``
    the assays of one endpoint pooled, with the assay given as an input
    feature;
``gnn (endpoint)``
    the same pooling with no assay covariate.

The comparison is the point, so the two baselines that matter -- the global
mean and the per-assay fragment-pair mean -- are **re-run here**, on the same
folds, in the same process, and scored on exactly the rows the arms scored. A
figure copied across from the 5a run would be a figure from a different set of
rows: 5a scores every row of a fold, while an arm here can decline a row whose
scope had no training spread.

Nothing is tuned on a test split. The epoch count comes from early stopping on
an inner validation slice taken from the training folds -- fold ``(f + 1) % n``
of the training rows of fold ``f`` -- and every other hyperparameter is fixed
in :data:`mmp_kg.ml.gnn.DEFAULT_HYPERPARAMETERS`.

Usage::

    python tools/run_ml_experiment.py -o experiment.json
    python tools/run_ml_experiment.py --split scaffold --epochs 2 -o smoke.json

Beside the JSON the run writes one ``.predictions.csv.gz`` per split, holding
every arm's prediction for every scored row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mmp_kg.ml import baselines, export, leakage, report, scaling, splits
from mmp_kg.settings import Settings

_logger = logging.getLogger("run_ml_experiment")

#: The model arms, and the column each writes into.
GNN_ARMS = {
    "assay": "pred_gnn_assay",
    "endpoint_with_assay": "pred_gnn_endpoint_with_assay",
    "endpoint": "pred_gnn_endpoint",
}

#: The baselines re-run here for the comparison, on exactly the arms' rows.
BASELINE_ARMS = {
    "global_mean": "pred_global_mean",
    "fragment_pair_mean": "pred_fragment_pair_mean",
    "global_mean (endpoint)": "pred_global_mean_endpoint",
    "fragment_pair_mean (endpoint)": "pred_fragment_pair_mean_endpoint",
}

#: How a column is labelled in the rendered tables.
ARM_LABELS = {
    "assay": "gnn (assay)",
    "endpoint_with_assay": "gnn (endpoint + assay)",
    "endpoint": "gnn (endpoint)",
}


def inner_validation(
    split: splits.Split, train: pd.DataFrame, fold: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a validation slice out of the training rows of one fold.

    The slice is fold ``(f + 1) % n`` **of the training rows**, cut the way the
    outer split cuts: a row joins the validation slice when both its compounds
    are in that fold, joins the inner training rows when neither is, and is
    dropped when one is -- the same price in crossing pairs the outer splitter
    pays, for the same guarantee.

    Selecting instead by the fold a row is *held out* in looks equivalent and
    is not: a row whose two compounds sit in two different folds is held out in
    neither, so it stays in the inner training rows while one of its compounds
    appears in the validation slice. The model then stops on rows sharing
    compounds with the rows it trained on, which stops it later than it should
    and flatters it. The outer fold's **own** test rows are not
    involved either way, which is why nothing would have shown it;
    ``tests/test_ml_experiment.py`` asserts the compound guarantee rather than
    the fold arithmetic for that reason.

    What the slice *is*, though, is another outer fold's test rows: fold
    ``(f + 1) % n`` is held out when its own turn comes. Nothing a fold selects
    here touches the rows that fold is scored on, so no row is predicted by a
    model whose own selection saw it -- but a hyperparameter chosen **once** on
    one fold's slice and then used for every fold is a different matter. See
    :class:`mmp_kg.ml.gnn.Hyperparameters`, which records which two were.
    """
    if train.empty:
        return train, train
    chosen = (fold + 1) % split.n_folds
    labels = split.label(train, chosen)
    validation = train[labels == "test"]
    inner_train = train[labels == "train"]
    if validation.empty or inner_train.empty:
        # Nothing to validate on, or nothing left to train on. Stop on the
        # epoch ceiling rather than invent a validation set out of test rows.
        return train, train.iloc[:0]
    return inner_train, validation


def run_split(
    name: str,
    split: splits.Split,
    deltas: pd.DataFrame,
    graph: export.GraphExport,
    *,
    seed: int,
    hyperparameters,
) -> dict:
    """Every arm and both baselines, every fold, one split."""
    from mmp_kg.ml import gnn

    splits.assert_no_compound_crosses(split, deltas)
    crossing = splits.crossing_report(split, deltas)
    _logger.info("%s split rows per fold:\n%s", name, crossing.to_string(index=False))

    columns = list(GNN_ARMS.values()) + list(BASELINE_ARMS.values())
    predictions = pd.DataFrame(
        {column: np.nan for column in columns}, index=deltas.index
    )
    notes: dict[str, list] = {arm: [] for arm in list(GNN_ARMS) + list(BASELINE_ARMS)}
    fold_censoring: list[pd.DataFrame] = []
    endpoint_of = graph.endpoint_of()

    for fold in split.folds():
        train, test = split.split(deltas, fold)
        if train.empty or test.empty:
            _logger.warning(
                "%s split fold %d has no %s rows; skipped",
                name, fold, "training" if train.empty else "test",
            )
            continue
        inner_train, validation = inner_validation(split, train, fold)
        train_compounds = set(train["from_id"]) | set(train["to_id"])

        fold_censoring.append(
            report.censored_share(
                graph.rule_statistics,
                endpoint_of,
                pair_rules=graph.pair_rules,
                train_pairs=train,
            )
        )

        # Recorded, not applied: the arms standardise their own target on the
        # training deltas of this fold, and this is the compound-value scaler
        # 5a reports, kept here so the two refits can be compared.
        scaler = scaling.fit_train_only(graph.values, train_compounds)

        for arm, column in GNN_ARMS.items():
            started = time.time()
            prediction = gnn.train_arm(
                arm, train, inner_train, validation, test,
                graph.pair_rules, graph.scaffolds,
                seed=seed, hyperparameters=hyperparameters,
            )
            predictions.loc[test.index, column] = prediction.predicted
            notes[arm].append(
                {
                    "fold": fold,
                    "seconds": round(time.time() - started, 1),
                    "properties_fitted": len(scaler.centre),
                    # The rows lost at the inner boundary, counted for the same
                    # reason the outer split counts its crossing pairs: they are
                    # the price of the compound guarantee, and a price nobody
                    # quotes is a price nobody checks.
                    "inner_crossing_rows": (
                        len(train) - len(inner_train) - len(validation)
                    ),
                    **prediction.notes,
                }
            )

        for prediction, column in (
            (baselines.global_mean(train, test), BASELINE_ARMS["global_mean"]),
            (
                baselines.fragment_pair_mean(train, test, graph.pair_rules),
                BASELINE_ARMS["fragment_pair_mean"],
            ),
            (
                baselines.global_mean(train, test, column="endpoint_key"),
                BASELINE_ARMS["global_mean (endpoint)"],
            ),
            (
                baselines.fragment_pair_mean(
                    train, test, graph.pair_rules, label_column="endpoint_key"
                ),
                BASELINE_ARMS["fragment_pair_mean (endpoint)"],
            ),
        ):
            predictions.loc[test.index, column] = prediction.predicted

        notes["global_mean"].append({"fold": fold, "train_rows": len(train)})

    # Every row that was held out in some fold, whether an arm answered it or
    # not. Filtering to the answered rows instead would drop an endpoint no arm
    # could answer out of the table altogether, which reports a coverage
    # failure as an absence -- the one reading these tables must not have. A
    # row whose two compounds landed in different folds is never in any test
    # set and is counted as the split's cost above, not as an arm's failure.
    held_out = splits.fold_of_pairs(split, deltas) >= 0
    scored = deltas.join(predictions)[held_out]

    every_arm = {**{ARM_LABELS[arm]: GNN_ARMS[arm] for arm in GNN_ARMS}, **BASELINE_ARMS}
    # Every declared arm, including one that answered nothing anywhere: it
    # renders as a column of blanks with a nought count beside each endpoint,
    # which is what happened, where dropping it would lose the endpoints no arm
    # answered out of the table altogether. Which arms those were is recorded
    # below so that a blank column is not mistaken for a failed write.
    silent = sorted(
        label for label, column in every_arm.items() if not scored[column].notna().any()
    )
    table = report.per_endpoint(scored, every_arm)
    censoring = report.pooled_censored_share(fold_censoring)
    full = report.baseline_table(table, censoring, split=name)

    # The rows every arm answered. An arm that declines a row is not wrong, but
    # a mean error over a different set of rows is not a comparison, so the
    # table that decides the headline is this one.
    #
    # Over every *declared* arm, not every arm that answered something: with an
    # empty column list ``all(axis=1)`` is true of every row, so a split where
    # no arm answered anything would report every row as answered by every arm
    # -- a perfect score for a run that produced nothing. A single-document
    # split reaches that state.
    common = scored[scored[list(every_arm.values())].notna().all(axis=1)]
    common_table = (
        report.baseline_table(
            report.per_endpoint(common, every_arm), censoring, split=name
        )
        if not common.empty
        else None
    )

    return {
        "split": name,
        "folds": split.n_folds,
        "rows_scored": len(scored),
        "rows_every_arm_answered": len(common),
        "arms_every_row_counts_for": sorted(every_arm),
        "arms_that_answered_nothing": silent,
        "dropped_crossing_pairs": int(crossing["crossing"].sum()),
        "notes": {arm: entries for arm, entries in notes.items() if entries},
        "censoring": censoring.to_dict(orient="records"),
        "table": full.to_dict(orient="records"),
        "table_rows_every_arm_answered": (
            None if common_table is None else common_table.to_dict(orient="records")
        ),
        "_scored": scored,
        "_table": full,
        "_common_table": common_table,
    }


def _digest_of(path: Path) -> str:
    """The SHA-256 of a file, read in blocks rather than whole.

    A predictions file is tens of megabytes; this runs on four cores and 15 GiB
    with a graph export already in memory.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value):
    """Nonfinite floats as null, numpy scalars as Python ones.

    An unanswered arm is an ordinary outcome here, so the payload carries
    nonfinite floats by design; ``NaN`` is not JSON, and a strict reader
    rejects the bare token.
    """
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _positive(value: str) -> int:
    """An epoch ceiling of nought or less trains nothing and still predicts.

    The model would be exported and scored at its initialisation, which looks
    like a figure and is a random projection of the vocabulary. Rejected here
    rather than at the end of a run.
    """
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(
            f"must be at least 1 epoch, not {number}: a run of {number} epochs "
            "would score an untrained model"
        )
    return number


def _positive_rate(value: str) -> float:
    """A finite learning rate above nought.

    ``float`` accepts ``nan``, ``inf`` and ``1e999`` (which parses as infinity),
    and none of them is caught by a comparison with nought -- ``nan`` fails
    every comparison and ``inf`` passes this one. Each would start an export
    and a fold's training before the optimiser produced nonfinite predictions.
    """
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(
            f"a learning rate must be a finite number above nought, not {number}"
        )
    return number


def build_parser() -> argparse.ArgumentParser:
    """The command line, built apart from ``main`` so a test can reach it.

    A test that asserted a bad argument by calling ``main`` would, the moment
    the check it is testing was removed, start a real run: an export, five
    folds and three arms. It would still fail, an hour later. Parsing has to be
    reachable on its own for the check to be testable in the time a test has.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--scale", default=export.DEFAULT_SCALE, choices=export.MODELLING_SCALES,
        help="Which stored scale the labels come from. 'z' is not offered: "
             "those columns were standardised over the whole build, held-out "
             "rows included.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=splits.DEFAULT_FOLDS)
    parser.add_argument(
        "--split", choices=("scaffold", "document", "both"), default="both"
    )
    parser.add_argument(
        "--epochs", type=_positive, default=None,
        help="Ceiling on training epochs per fold; the default is the fixed "
             "hyperparameter. Lower it for a smoke run, and say so beside any "
             "figure it produces.",
    )
    parser.add_argument(
        "--batch-size", type=_positive, default=None,
        help="Override the fixed batch size. For a sensitivity run: the fixed "
             "value was chosen on one fold's inner validation, so a reader is "
             "entitled to ask what the conclusion looks like under another.",
    )
    parser.add_argument(
        "--learning-rate", type=_positive_rate, default=None,
        help="Override the fixed learning rate; see --batch-size.",
    )
    parser.add_argument(
        "--document-key", default=None,
        help="Which build to read, where the database holds more than one.",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose > 1 else
        logging.INFO if args.verbose else logging.WARNING,
        format="[%(asctime)s] %(levelname)s:%(name)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    from mmp_kg.ml import gnn

    overrides = {
        name: value
        for name, value in (
            ("epochs", args.epochs),
            ("batch_size", args.batch_size),
            ("learning_rate", args.learning_rate),
        )
        if value is not None
    }
    hyperparameters = (
        gnn.hyperparameters_from(**overrides) if overrides else gnn.DEFAULT_HYPERPARAMETERS
    )

    settings = Settings()
    started = time.time()
    graph = export.export_graph(
        settings, scale=args.scale, seed=args.seed, document_key=args.document_key
    )
    _logger.info("Counts read from Neo4j: %s", graph.counts)
    leakage.assert_no_stored_statistics(graph.rule_statistics, "rule_statistics export")

    deltas = graph.with_endpoints()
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
                name, split, deltas, graph,
                seed=args.seed, hyperparameters=hyperparameters,
            )
        )

    payload = {
        "provenance": {
            **graph.provenance,
            "folds": args.folds,
            "seconds": round(time.time() - started, 1),
            "runs": 1,
            "hyperparameters": vars(hyperparameters),
            "torch": __import__("torch").__version__,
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
    # The predictions are written before the summary that vouches for them, and
    # each one's digest goes into that summary. Writing the summary first left a
    # window -- an interruption, or a second run over the same output path -- in
    # which a complete-looking JSON sat beside another run's predictions. A row
    # count does not close it: the default and sensitivity runs share folds, so
    # their files match in length row for row and differ only in the numbers.
    digests: dict[str, str] = {}
    for result in results:
        path = args.output.with_suffix(f".{result['split']}.predictions.csv.gz")
        result["_scored"].to_csv(path, index=True, compression="gzip")
        digests[result["split"]] = _digest_of(path)
        _logger.info(
            "wrote %s (%d rows, sha256 %s)",
            path,
            len(result["_scored"]),
            digests[result["split"]][:12],
        )
    for entry in payload["splits"]:
        entry["predictions_sha256"] = digests.get(entry["split"])

    args.output.write_text(
        json.dumps(_json_safe(payload), indent=2, default=str, allow_nan=False),
        encoding="utf-8",
    )

    for result in results:
        print(f"\n== {result['split']} split ==")
        print(report.as_markdown(result["_table"]))
        if result["_common_table"] is not None:
            print(f"\n-- {result['split']} split, rows every arm answered --")
            print(report.as_markdown(result["_common_table"]))

    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
