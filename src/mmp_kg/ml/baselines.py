"""The four baselines a graph model has to beat to have earned its place.

Ordered by how much they know, and the second is the one that matters.

**(a) Global mean delta.** The mean training delta of the property column,
offered for every pair of it. The floor: anything that cannot beat this is
broken rather than weak. On a property whose transformations mostly do nothing,
this is also surprisingly hard to beat, which is itself worth knowing before a
model is built for that endpoint.

**(b) Fragment-pair mean.** The mean delta of the pair's own rule environment,
**computed on the training pairs alone** and chosen with mmpdb's radius
back-off. This is close to what mmpdb itself does and is the baseline that
matters: it uses the transformation and the environment, which is most of what
the graph knows, and it needs no model at all. A graph model that cannot beat
it has not shown that message passing adds anything over a lookup table.

**(c) Gradient-boosted regressor on RDKit descriptors.** Descriptors of both
compounds and their difference, and nothing from the graph -- no rule, no
environment, no scaffold. It says what structure alone buys, which is the other
half of the question: if (c) matches a graph model, the graph is not where the
signal is.

**(d) mmpdb predict.** mmpdb's own answer, through its own command line, so
that it is mmpdb's and not a reimplementation of it. Run against a database
indexed over the **training compounds only**, because mmpdb's rule statistics
have the same leak as the graph's and for the same reason.

What every baseline here has in common
======================================

Each is fitted per **property column**, not per endpoint. Pooling the columns
of one endpoint is a modelling choice with a result attached -- it is arm (d)
of the experiment this data layer exists for -- so no baseline makes it
quietly. The endpoint only appears when the figures are reported, where rows
are grouped by it.

A baseline predicts in the **canonical** direction, the one
``PROPERTY_DELTA``'s arrow and therefore the label is signed in. A baseline
that predicted in the rule's direction would be wrong on half the pairs and
would look merely noisy.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mmp_kg.ml import leakage
from mmp_kg.utils.mmpdb_utils import _require_mmpdb

_logger = logging.getLogger(__name__)

#: Training rows a property column needs before a descriptor model is fitted
#: for it. Below this the model would be fitting noise, so the column falls
#: back to its training mean -- which is baseline (a), stated as such in the
#: fallback count rather than hidden in the metric.
MIN_FIT_ROWS = 30

#: The RDKit descriptors computed for each compound. Deliberately a short,
#: fixed list of cheap, interpretable ones rather than the whole
#: ``Descriptors.descList``: this baseline exists to say what structure alone
#: buys, and 200 descriptors over 5,294 compounds would be answering a
#: different question about feature selection.
DESCRIPTOR_NAMES = (
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHAcceptors",
    "NumHDonors",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "FractionCSP3",
    "HeavyAtomCount",
    "NHOHCount",
    "NOCount",
    "NumHeteroatoms",
    "qed",
)

#: What ``mmpdb predict`` writes on success.
_PREDICTED_DELTA = re.compile(r"predicted delta:\s*([-+0-9.eE]+)")

#: What it writes instead when the training database holds no rule that turns
#: the reference into the target. It exits 0 and says so on stdout, so this is
#: a real answer -- "I cannot predict this pair" -- and not a failure to parse.
_NO_RULES = "No rules found."

#: What it writes when the property column is not in the database at all,
#: which under a leave-one-document-out split is every held-out column: the
#: training properties file holds no value for a column whose assay belongs to
#: the held-out document, so ``mmpdb index`` wrote no such property. It exits 1
#: and names the columns it does have, which is a different and more
#: informative answer than "no rule for this pair".
_NO_PROPERTY = "not available. Available properties"


@dataclass(frozen=True)
class Prediction:
    """One baseline's predictions for one fold, aligned to the test rows."""

    name: str
    predicted: pd.Series
    notes: dict


def global_mean(
    train: pd.DataFrame, test: pd.DataFrame, *, column: str = "property_name"
) -> Prediction:
    """(a) The training mean delta of each property column.

    A test row whose property column has no training row at all -- possible on
    a document split, where a column can belong to the held-out campaign
    entirely -- gets NaN rather than the mean of some other column.
    """
    means = train.groupby(column)["delta"].mean()
    predicted = test[column].map(means)
    return Prediction(
        name="global_mean",
        predicted=pd.Series(predicted.to_numpy(), index=test.index, dtype="float64"),
        notes={
            "columns_fitted": len(means),
            "test_rows_without_a_trained_column": int(predicted.isna().sum()),
            "level": column,
        },
    )


def fragment_pair_mean(
    train: pd.DataFrame,
    test: pd.DataFrame,
    pair_rules: pd.DataFrame,
    *,
    cutoffs: tuple[int, ...] = leakage.DEFAULT_CUTOFFS,
    fall_back_to_global: bool = True,
    label_column: str = "property_name",
) -> Prediction:
    """(b) The pair's own rule-environment mean, from training pairs only.

    The statistics are recomputed here, never read from the graph: a stored
    ``avg`` is a mean over every pair of that rule environment, the held-out
    one included. See :mod:`mmp_kg.ml.leakage`.

    Where the transformation was never seen in training, the prediction falls
    back to (a) if ``fall_back_to_global``, and the fallback share is reported.
    Without the fallback those rows are NaN and are excluded from the metric,
    which measures something different -- how good the rule mean is *where it
    exists* -- and is reported separately rather than instead.
    """
    statistics = leakage.training_rule_statistics(
        train, pair_rules, label_column=label_column
    )
    features = leakage.rule_mean_features(
        test, statistics, pair_rules, cutoffs=cutoffs, label_column=label_column
    )
    predicted = features["rule_mean"].astype("float64")
    covered = predicted.notna()
    notes = {
        "rule_environments_from_training": len(statistics),
        "test_rows_with_a_training_rule": int(covered.sum()),
        "test_rows_without_a_training_rule": int((~covered).sum()),
        "cutoffs": list(cutoffs),
        "median_rule_train_count": (
            float(features.loc[covered, "rule_train_count"].median())
            if covered.any()
            else float("nan")
        ),
    }
    notes["level"] = label_column
    if fall_back_to_global:
        fallback = global_mean(train, test, column=label_column).predicted
        predicted = predicted.where(covered, fallback)
        notes["fell_back_to_global_mean"] = int((~covered).sum())
    return Prediction(name="fragment_pair_mean", predicted=predicted, notes=notes)


def descriptors(smiles_by_id: pd.Series) -> pd.DataFrame:
    """RDKit descriptors for each compound, indexed by ``public_id``.

    A SMILES RDKit refuses yields a row of NaN rather than an exception: one
    unparseable structure should cost that compound's pairs, not the baseline.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    functions = {name: getattr(Descriptors, name) for name in DESCRIPTOR_NAMES}
    rows = {}
    for public_id, smiles in smiles_by_id.items():
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            rows[public_id] = {name: np.nan for name in DESCRIPTOR_NAMES}
            continue
        values = {}
        for name, function in functions.items():
            try:
                values[name] = float(function(mol))
            except (ValueError, ZeroDivisionError, RuntimeError):
                # A descriptor that will not compute for this molecule. One
                # structure should cost that compound's pairs, not the run.
                values[name] = np.nan
        rows[public_id] = values
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=list(DESCRIPTOR_NAMES))
    frame.index.name = "public_id"
    return frame


def _descriptor_matrix(frame: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Descriptors of both compounds and their difference, in canonical order.

    The difference is included explicitly because it is what a matched pair is
    about, and a tree model cannot form it: splitting on two correlated columns
    approximates a difference badly.
    """
    left = table.reindex(frame["from_id"]).to_numpy(dtype="float64")
    right = table.reindex(frame["to_id"]).to_numpy(dtype="float64")
    return np.hstack([left, right, right - left])


def descriptor_gbm(
    train: pd.DataFrame,
    test: pd.DataFrame,
    descriptor_table: pd.DataFrame,
    *,
    seed: int = 0,
    min_rows: int = MIN_FIT_ROWS,
    label_column: str = "property_name",
) -> Prediction:
    """(c) A gradient-boosted regressor per property column, on descriptors alone.

    One model per property column, which is what keeps this baseline free of
    the pooling question: a model fitted over an endpoint's columns together
    would already be arm (d) of the experiment, in descriptor space.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    predicted = pd.Series(np.nan, index=test.index, dtype="float64")
    fitted = 0
    fell_back = 0
    for column, test_rows in test.groupby(label_column, sort=True):
        train_rows = train[train[label_column] == column]
        if len(train_rows) < min_rows:
            fell_back += 1
            if len(train_rows):
                predicted.loc[test_rows.index] = float(train_rows["delta"].mean())
            continue
        model = HistGradientBoostingRegressor(
            random_state=seed, max_iter=200, early_stopping=False
        )
        model.fit(
            _descriptor_matrix(train_rows, descriptor_table),
            train_rows["delta"].to_numpy(dtype="float64"),
        )
        predicted.loc[test_rows.index] = model.predict(
            _descriptor_matrix(test_rows, descriptor_table)
        )
        fitted += 1
    return Prediction(
        name="descriptor_gbm",
        predicted=predicted,
        notes={
            "columns_fitted": fitted,
            "columns_below_min_rows": fell_back,
            "min_rows": min_rows,
            "seed": seed,
            "level": label_column,
        },
    )


def write_training_properties(
    values: pd.DataFrame, train_compounds: set[str], path: Path
) -> dict:
    """Write an mmpdb properties file holding the training compounds only.

    This is what makes (d) honest. ``mmpdb index --properties`` computes a rule
    environment's statistics over the pairs whose two compounds both have a
    value for the property, so a properties file restricted to the training
    compounds yields a database whose statistics saw no held-out pair --
    without removing the compounds themselves, which would change which pairs
    exist and so change the question.
    """
    held = values[values["public_id"].isin(train_compounds)]
    table = held.pivot_table(
        index="public_id", columns="property_name", values="value", aggfunc="mean"
    )
    table = table.sort_index(axis=0).sort_index(axis=1)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ID\t" + "\t".join(str(name) for name in table.columns) + "\n")
        for public_id, row in table.iterrows():
            cells = ["*" if pd.isna(value) else repr(float(value)) for value in row]
            handle.write(f"{public_id}\t" + "\t".join(cells) + "\n")
    return {
        "compounds": len(table),
        "columns": int(table.shape[1]),
        "values": int(table.notna().to_numpy().sum()),
    }


def index_training_mmpdb(
    fragdb: Path,
    properties: Path,
    output: Path,
    *,
    timeout: int = 3600,
    overwrite: bool = False,
) -> dict:
    """Run ``mmpdb index`` over a fragdb with a training-only properties file.

    Refuses an output path that already holds a file unless ``overwrite`` says
    to replace it. A database at that path belongs to something else -- another
    fold, another run, or a build someone keeps there -- and it holds a
    different training set, so silently removing it either destroys work or,
    worse, leaves a prediction to be read from whichever properties file won the
    race. The caller gives each run its own directory, which is what makes the
    refusal a guard rather than an obstacle.
    """
    if output.exists():
        if not overwrite:
            raise FileExistsError(
                f"{output} already exists and holds another training set; "
                "index into a path of this run's own, or pass overwrite=True."
            )
        output.unlink()
    command = [
        *_require_mmpdb(), "index", str(fragdb), "-o", str(output),
        "--properties", str(properties),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, check=False
    )
    if completed.returncode != 0 or not output.exists():
        raise RuntimeError(
            f"mmpdb index failed ({completed.returncode}): "
            f"{completed.stderr.strip()[-2000:]}"
        )
    return {
        "command": " ".join(command),
        "bytes": output.stat().st_size,
    }


def _predict_one(
    row: pd.Series,
    smiles_by_id: pd.Series,
    database: Path,
    cutoffs: tuple[int, ...],
    timeout: int,
    environment: dict,
) -> tuple[float, str | None]:
    """One ``mmpdb predict`` call, as a value or a named reason there is none."""
    reference = smiles_by_id.get(row["from_id"])
    target = smiles_by_id.get(row["to_id"])
    if not isinstance(reference, str) or not isinstance(target, str):
        return float("nan"), "missing_smiles"
    command = [
        *_require_mmpdb(), "predict", str(database),
        "--reference", reference,
        "--smiles", target,
        "--property", str(row["property_name"]),
        "--rule-selection-cutoffs", ",".join(str(value) for value in cutoffs),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout,
            check=False, env=environment,
        )
    except subprocess.TimeoutExpired:
        return float("nan"), "timeout"
    output = completed.stdout or ""
    match = _PREDICTED_DELTA.search(output)
    if match is not None:
        return float(match.group(1)), None
    if _NO_RULES in output:
        return float("nan"), "no_rule_in_the_training_database"
    if _NO_PROPERTY in (completed.stderr or ""):
        return float("nan"), "property_absent_from_the_training_database"
    if completed.returncode:
        return float("nan"), f"exit_{completed.returncode}"
    return float("nan"), "unparsed_output"


def mmpdb_predict(
    pairs: pd.DataFrame,
    smiles_by_id: pd.Series,
    database: Path,
    *,
    cutoffs: tuple[int, ...] = leakage.DEFAULT_CUTOFFS,
    timeout: int = 120,
    workers: int = 1,
) -> Prediction:
    """(d) mmpdb's own prediction, one subprocess per pair.

    ``--reference`` is the pair's ``from_id`` and ``--smiles`` its ``to_id``,
    so the predicted delta is signed in the canonical direction, the same one
    the label is in.

    One process per pair is slow, and deliberately so: the point of this
    baseline is that it is mmpdb's answer rather than this package's
    reconstruction of it, and the command line is mmpdb's only published
    interface for a single prediction. The caller decides how many pairs to
    spend on it and reports that number beside the metric.
    """
    environment = dict(os.environ)
    predicted = pd.Series(np.nan, index=pairs.index, dtype="float64")
    failures: dict[str, int] = {}
    rows = list(pairs.iterrows())

    def call(item):
        index, row = item
        value, reason = _predict_one(
            row, smiles_by_id, database, cutoffs, timeout, environment
        )
        return index, value, reason

    # One process per pair is slow, so several run at once. Each prediction is
    # independent of the others and is written back under its own index, so the
    # result does not depend on the order they finish in.
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            answers = list(pool.map(call, rows))
    else:
        answers = [call(item) for item in rows]

    for index, value, reason in answers:
        if reason is None:
            predicted.loc[index] = value
        else:
            failures[reason] = failures.get(reason, 0) + 1

    return Prediction(
        name="mmpdb_predict",
        predicted=predicted,
        notes={
            "attempted": len(pairs),
            "answered": int(predicted.notna().sum()),
            "failures": failures,
            "cutoffs": list(cutoffs),
            "workers": workers,
            "database": str(database),
        },
    )


def temporary_properties_file(suffix: str = ".properties") -> Path:
    """A path in a fresh temporary directory, for an mmpdb properties file."""
    directory = Path(tempfile.mkdtemp(prefix="mmpkg-ml-"))
    return directory / f"training{suffix}"
