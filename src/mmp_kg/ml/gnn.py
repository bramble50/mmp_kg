"""The model, in three arms, over the matched-pair graph.

What the model is given
=======================

A pair's representation is assembled from the graph and from nothing else:

* the two fragments of every rule environment the pair belongs to, in the
  label's direction, embedded in one table shared by both sides;
* the environment SMARTS of each of those rule environments, embedded in its
  own table;
* the constants the pair's two compounds share, which is the context the
  transformation was measured in;
* a task embedding, whose identity is what separates the three arms.

The six radii are kept apart to the end: each contributes its own pooled
vector and the head sees all six, so a model that only ever needs radius 0 can
learn to ignore the rest, while a model that needs radius 5 can reach it. The
alternative -- one vector averaged over the radii -- would make "the graph
stores six radii on purpose" untestable, because the arms would have no way to
use them differently.

Before any of that, the fragments, SMARTS and constants are refined by two
rounds of message passing over the graph :func:`mmp_kg.ml.features.message_passing_edges`
builds from the fold's **training pairs only**. That is the part that makes
this a graph model rather than an embedding lookup: a fragment is represented
partly by the environments and contexts it was seen in, so a transformation
that never occurred in training can still be placed by its parts. Whether that
helps is the question; the answer this build gives is in the docs, and it is
not the flattering one.

What the model is not given
===========================

No rule statistic -- ``avg``, ``median``, ``paired_t`` -- reaches the model.
Those are computed over every pair including the held-out ones, so feeding one
as a feature hands the model a share of its own label.
:func:`mmp_kg.ml.features.build_features` asserts their absence on the way in.

No stored ``z`` column is used as a target. The target is the delta on the
property's own scale, divided by a spread fitted on this fold's training deltas
alone (:func:`mmp_kg.ml.features.target_scale`), and every reported error is
multiplied back by that spread, so the figures are in the property's units and
can sit beside mmpdb's.

No descriptor, fingerprint or computed property of either compound. The
descriptor arm in :mod:`mmp_kg.ml.baselines` is the comparison for that, and
mixing the two would leave no way to say which part of an improvement came
from the graph.

The three arms
==============

``assay``
    One task per assay: the target is standardised within ``property_name``
    and the task embedding is the assay's. No two assays share a target scale,
    so nothing learned about one assay's deltas transfers to another's as a
    matter of scale -- the trunk is still shared, which is said plainly in the
    docs because it means this arm is a per-assay *task*, not a per-assay
    *model*.
``endpoint_with_assay``
    The assays measuring one endpoint are pooled: the target is standardised
    within ``endpoint_key`` and the task embedding is the endpoint's, with the
    assay supplied beside it as an input feature. This is the arm the prompt
    asks for as (d): pooled, but told which assay each row came from.
``endpoint``
    Pooled exactly as above, with no assay covariate at all. The difference
    between this arm and the one above is the whole value of knowing the
    assay; the difference between this arm and ``assay`` is the whole cost or
    benefit of pooling.

All three see identical folds, identical vocabularies, identical
hyperparameters and the same seed. Nothing is tuned on a test split: the
epoch count is chosen by early stopping on an inner validation slice taken
from the *training* folds, and every other hyperparameter is fixed in
:data:`mmp_kg.ml.gnn.DEFAULT_HYPERPARAMETERS` before any test figure was
computed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch
from torch import nn

from mmp_kg.ml import features

_logger = logging.getLogger(__name__)

#: The arms, and what each one's task identity and target scope is. Defined in
#: :mod:`mmp_kg.ml.features` so that it can be read without PyTorch installed,
#: and re-exported here because this is where it is used.
ARM_SCOPES = features.ARM_SCOPES


@dataclass(frozen=True)
class Hyperparameters:
    """Fixed before any test figure was computed, and the same for every arm.

    The values are deliberately modest: the five-document build holds 16,827
    scored rows on the scaffold split, so a larger model would be fitting the
    folds rather than the chemistry. ``epochs`` is a ceiling, not a count --
    training stops when the inner validation stops improving for ``patience``
    epochs and the best weights are restored.

    Two values were chosen rather than assumed, both on the **inner
    validation** of one training fold -- fold 0 of the scaffold split --
    because a model given too few optimiser steps would lose the comparison for
    a reason that has nothing to do with the graph.

    That slice is not fold 0's test rows, and it is not nothing either: it is
    **fold 1's** test rows -- 2,687 of the scaffold split's 16,827 scored rows,
    the same 2,687 the run logs as fold 0's ``validation_rows`` and fold 1's
    test count --
    which these two values were then used to predict. Per fold the selection is
    clean -- the epoch count for a fold is chosen on another fold's rows and
    never on its own, so no row is predicted by a model whose own selection saw
    it -- but these two were chosen once and applied to every fold, so for fold
    1 they were informed by the rows they went on to predict. The honest fix is
    to select them inside each outer training set; it costs a run per
    configuration per fold, and it is not what produced the figures reported
    here. What is reported instead is a sensitivity run at the other end of the
    probe's range (``--batch-size 4096 --learning-rate 6e-3``), so that a
    reader can see what the conclusion does when these two values change. Two probes were run, and the first one's figures are worthless:
    it predates the inner-validation fix, so its slice held rows whose two
    compounds sat in different folds. Under it 512 at 3e-3 and 4,096 at 1e-2
    were worse than the rest, 4,096 at 6e-3 reached 0.4465 in 44 epochs, and
    2,048 at 4e-3 reached 0.4026 in 42. Those numbers are recorded here only so
    that nobody re-derives them and believes them.

    The second probe, on the same fold cut properly, found six configurations
    that all bottom out at **epoch 1**, with inner-validation MSE between
    1.0372 and 1.0518 on a target whose variance is 1 by construction: 2,048 at
    4e-3 1.0518; 2,048 at 1e-3 1.0418; 512 at 1e-3 1.0460; 2,048 at 1e-3 with
    ``dimension`` 32 and one round 1.0439; 2,048 at 1e-3 with
    ``weight_decay`` 1e-3 and ``dropout`` 0.3 1.0408; 2,048 at 4e-4 with
    ``dimension`` 32 and ``weight_decay`` 1e-3 1.0372. That spread is noise
    rather than a ranking -- none of the six learned anything that transferred
    across scaffolds -- so there was nothing to choose between them and the
    values stayed as the first probe had left them. Shrinking the model does
    not rescue the result, which is the point worth keeping: four of the six
    configurations are smaller or more heavily regularised than this one.

    No hyperparameter was changed after a test figure was computed.
    """

    dimension: int = 64
    rounds: int = 2
    hidden: int = 128
    dropout: float = 0.1
    epochs: int = 60
    patience: int = 6
    batch_size: int = 2048
    learning_rate: float = 4e-3
    weight_decay: float = 1e-5


#: The configuration every arm of the reported run used, fixed before any test
#: figure was computed. See :class:`Hyperparameters` for how the two that were
#: chosen rather than assumed were chosen.
DEFAULT_HYPERPARAMETERS = Hyperparameters()


def _scatter_mean(
    values: torch.Tensor, index: torch.Tensor, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of ``values`` grouped by ``index``, and the count of each group.

    The count comes back because an empty group's mean is nought here, and
    nought is a value the model would otherwise read as a message. Every caller
    uses the count to put a learned vector in an empty group's place instead.
    """
    width = values.shape[-1]
    total = torch.zeros(size, width, dtype=values.dtype)
    count = torch.zeros(size, dtype=values.dtype)
    if index.numel():
        total.index_add_(0, index, values)
        count.index_add_(0, index, torch.ones(index.numel(), dtype=values.dtype))
    return total / count.clamp(min=1.0).unsqueeze(-1), count


def _mask_unseen(table: torch.Tensor) -> torch.Tensor:
    """Return ``table`` with the unseen row at nought, differentiably.

    Multiplied rather than assigned, so the rows around it keep their gradient
    and the masking itself contributes none.
    """
    keep = torch.ones(table.shape[0], 1, dtype=table.dtype, device=table.device)
    keep[features.UNSEEN] = 0.0
    return table * keep


class MatchedPairModel(nn.Module):
    """Message passing over the transformation graph, then a head per pair."""

    def __init__(
        self,
        sizes: dict[str, int],
        *,
        arm: str,
        hyperparameters: Hyperparameters = DEFAULT_HYPERPARAMETERS,
    ) -> None:
        super().__init__()
        if arm not in ARM_SCOPES:
            raise ValueError(
                f"{arm!r} is not an arm of this experiment; expected one of "
                f"{sorted(ARM_SCOPES)}."
            )
        self.arm = arm
        self.hyperparameters = hyperparameters
        dimension = hyperparameters.dimension

        self.fragment = nn.Embedding(sizes["fragment"], dimension)
        self.smarts = nn.Embedding(sizes["smarts"], dimension)
        self.constant = nn.Embedding(sizes["constant"], dimension)
        self.task = nn.Embedding(
            sizes["endpoint"] if ARM_SCOPES[arm] == "endpoint_key" else sizes["assay"],
            dimension,
        )
        self.assay = (
            nn.Embedding(sizes["assay"], dimension)
            if arm == "endpoint_with_assay"
            else None
        )

        # The unseen slot starts at nought, as ``missing_radius`` and
        # ``missing_constant`` do. No training row carries it -- every training
        # token is in the vocabulary at an index above nought, and the
        # message-passing edges hold only those indices -- so it receives no
        # gradient from any label and would otherwise keep its initialisation:
        # a random vector of the same magnitude as a trained one (norm 2.9
        # against a trained mean of 2.8 at ``dimension`` 8), pointing in an
        # arbitrary direction, contributed identically by every held-out token
        # that falls in it. On the document split that is every constant. At
        # nought an unknown token contributes nothing instead, which is the
        # honest encoding of knowing nothing, and leaves the head's learned
        # ``missing_*`` vectors as the only thing standing in for absence.
        # Training the slot itself -- masking a share of training tokens into
        # it -- would be a different experiment with a rate to choose.
        for table in (self.fragment, self.smarts, self.constant, self.task, self.assay):
            if table is not None:
                with torch.no_grad():
                    table.weight[features.UNSEEN].zero_()

        self.fragment_update = nn.ModuleList(
            nn.Linear(3 * dimension, dimension) for _ in range(hyperparameters.rounds)
        )
        self.smarts_update = nn.ModuleList(
            nn.Linear(2 * dimension, dimension) for _ in range(hyperparameters.rounds)
        )
        self.constant_update = nn.ModuleList(
            nn.Linear(2 * dimension, dimension) for _ in range(hyperparameters.rounds)
        )

        self.environment = nn.Linear(4 * dimension, dimension)
        # One learned vector per radius for a pair that reaches no environment
        # at that radius, and one for a pair whose compounds share no constant.
        # A zero vector would be a message the model could not tell from a
        # genuine neighbourhood that happens to average to nothing.
        self.missing_radius = nn.Parameter(torch.zeros(len(features.RADII), dimension))
        self.missing_constant = nn.Parameter(torch.zeros(dimension))

        head_inputs = (len(features.RADII) + 2) * dimension
        if arm == "endpoint_with_assay":
            head_inputs += dimension
        self.head = nn.Sequential(
            nn.Linear(head_inputs, hyperparameters.hidden),
            nn.ReLU(),
            nn.Dropout(hyperparameters.dropout),
            nn.Linear(hyperparameters.hidden, hyperparameters.hidden // 2),
            nn.ReLU(),
            nn.Linear(hyperparameters.hidden // 2, 1),
        )

    def propagate(self, edges: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> dict:
        """Refine the node tables over the training graph.

        Returns the three node tables after ``rounds`` rounds. Called once per
        forward pass rather than cached, so that the gradient reaches the
        embeddings through the message passing and not only through the head.
        """
        fragment = self.fragment.weight
        smarts = self.smarts.weight
        constant = self.constant.weight
        fragment_of_smarts, smarts_of_fragment = edges["fragment_smarts"]
        fragment_of_constant, constant_of_fragment = edges["fragment_constant"]

        for round_index in range(self.hyperparameters.rounds):
            from_smarts, _ = _scatter_mean(
                smarts[smarts_of_fragment], fragment_of_smarts, fragment.shape[0]
            )
            from_constant, _ = _scatter_mean(
                constant[constant_of_fragment], fragment_of_constant, fragment.shape[0]
            )
            to_smarts, _ = _scatter_mean(
                fragment[fragment_of_smarts], smarts_of_fragment, smarts.shape[0]
            )
            to_constant, _ = _scatter_mean(
                fragment[fragment_of_constant], constant_of_fragment, constant.shape[0]
            )
            fragment_next = torch.relu(
                self.fragment_update[round_index](
                    torch.cat([fragment, from_smarts, from_constant], dim=-1)
                )
            )
            smarts_next = torch.relu(
                self.smarts_update[round_index](torch.cat([smarts, to_smarts], dim=-1))
            )
            constant_next = torch.relu(
                self.constant_update[round_index](
                    torch.cat([constant, to_constant], dim=-1)
                )
            )
            # Back to nought for the unseen slot. Zeroing the embedding is not
            # enough: index nought has no incident edge, so its two pooled
            # neighbourhoods are nought too, and the update is a biased
            # ``nn.Linear``, which sends an all-nought input to ``relu(bias)``.
            # That is not nothing -- it is one arbitrary vector, the same for
            # every unknown token, growing through each further round, and on
            # the document split it would stand in for every constant. Masking
            # it here keeps "an unknown token contributes nothing" true of what
            # the head reads rather than only of the initialisation.
            fragment = _mask_unseen(fragment_next)
            smarts = _mask_unseen(smarts_next)
            constant = _mask_unseen(constant_next)

        return {"fragment": fragment, "smarts": smarts, "constant": constant}

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        edges: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Predict a standardised delta for each row of ``batch``."""
        tables = self.propagate(edges)
        n_rows = int(batch["n_rows"].item())
        dimension = self.hyperparameters.dimension
        radii = len(features.RADII)

        fragment_from = tables["fragment"][batch["environment_fragment_from"]]
        fragment_to = tables["fragment"][batch["environment_fragment_to"]]
        environment = torch.relu(
            self.environment(
                torch.cat(
                    [
                        fragment_from,
                        fragment_to,
                        fragment_to - fragment_from,
                        tables["smarts"][batch["environment_smarts"]],
                    ],
                    dim=-1,
                )
            )
        )
        slot = batch["environment_row"] * radii + batch["environment_radius"]
        pooled, counts = _scatter_mean(environment, slot, n_rows * radii)
        missing = self.missing_radius.repeat(n_rows, 1)
        pooled = torch.where((counts > 0).unsqueeze(-1), pooled, missing)
        per_radius = pooled.reshape(n_rows, radii * dimension)

        constant_pooled, constant_counts = _scatter_mean(
            tables["constant"][batch["constant_index"]], batch["constant_row"], n_rows
        )
        constant_pooled = torch.where(
            (constant_counts > 0).unsqueeze(-1),
            constant_pooled,
            self.missing_constant.expand(n_rows, dimension),
        )

        parts = [per_radius, constant_pooled, self.task(batch["task_index"])]
        if self.assay is not None:
            parts.append(self.assay(batch["assay_index"]))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


def _tensor(values, dtype: str) -> torch.Tensor:
    """A tensor over a copy of ``values``.

    The copy is not defensive tidiness: ``to_numpy`` on a pandas column can
    hand back a read-only view, and ``torch.from_numpy`` on one of those gives
    a tensor whose writes are undefined behaviour rather than an error.
    """
    return torch.from_numpy(np.array(values, dtype=dtype, copy=True))


def _edge_tensors(edges: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {
        name: (_tensor(left, "int64"), _tensor(right, "int64"))
        for name, (left, right) in edges.items()
    }


def _batch_of(
    pair_features: features.PairFeatures, arm: str, rows: np.ndarray | None = None
) -> dict[str, torch.Tensor]:
    """Tensors for a subset of rows, renumbered to the subset.

    ``rows`` are positions in ``pair_features``. The environment and constant
    entries of rows outside the subset are dropped rather than masked, and the
    ones that remain are renumbered, so a batch is exactly the same object as a
    whole fold with fewer rows in it.
    """
    if rows is None:
        rows = np.arange(pair_features.n_rows, dtype="int64")
    renumber = np.full(pair_features.n_rows, -1, dtype="int64")
    renumber[rows] = np.arange(len(rows), dtype="int64")

    keep_environment = renumber[pair_features.environment_row] >= 0
    keep_constant = renumber[pair_features.constant_row] >= 0
    task = (
        pair_features.endpoint_index
        if ARM_SCOPES[arm] == "endpoint_key"
        else pair_features.assay_index
    )
    return {
        "n_rows": torch.tensor(len(rows)),
        "environment_row": _tensor(renumber[pair_features.environment_row[keep_environment]], "int64"),
        "environment_radius": _tensor(pair_features.environment_radius[keep_environment], "int64"),
        "environment_fragment_from": _tensor(pair_features.environment_fragment_from[keep_environment], "int64"),
        "environment_fragment_to": _tensor(pair_features.environment_fragment_to[keep_environment], "int64"),
        "environment_smarts": _tensor(pair_features.environment_smarts[keep_environment], "int64"),
        "constant_row": _tensor(renumber[pair_features.constant_row[keep_constant]], "int64"),
        "constant_index": _tensor(pair_features.constant_index[keep_constant], "int64"),
        "task_index": _tensor(task[rows], "int64"),
        "assay_index": _tensor(pair_features.assay_index[rows], "int64"),
    }


@dataclass(frozen=True)
class ArmPrediction:
    """One arm's answer for one fold, on the property's own scale."""

    name: str
    predicted: pd.Series
    notes: dict


@dataclass(frozen=True)
class _Fit:
    """One fitted model and everything the caller needs to read off it."""

    model: MatchedPairModel
    vocabularies: features.Vocabularies
    spread: pd.Series
    edges: dict
    passing: dict
    scope: str
    rows: int
    rows_usable: int
    curve: list
    best_epoch: int
    best_validation_mse: float | None
    validation_rows: int
    validation_variance: float | None


def _fit_once(
    arm: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pair_rules: pd.DataFrame,
    scaffolds: pd.DataFrame,
    *,
    seed: int,
    hyperparameters: Hyperparameters,
) -> _Fit:
    """Fit one model on ``train``, stopping early on ``validation`` if given.

    Everything the model is fitted through -- the target scale, the
    vocabularies and the message-passing edges -- is built from ``train`` and
    from nothing else, so a caller that passes a different training frame gets
    a model that knows nothing of the rows it left out.

    With an empty ``validation`` the loop runs to ``hyperparameters.epochs``
    and keeps the last epoch's weights, which is how the refit on the full
    training rows runs for the epoch count the first fit chose.
    """
    torch.manual_seed(seed)
    scope = ARM_SCOPES[arm]
    spread = features.target_scale(train, scope)

    vocabularies = features.fit_vocabularies(train, pair_rules, scaffolds)
    train_features = features.build_features(train, pair_rules, scaffolds, vocabularies)
    validation_features = features.build_features(
        validation, pair_rules, scaffolds, vocabularies
    )
    passing = features.message_passing_edges(train_features)
    edges = _edge_tensors(passing)

    model = MatchedPairModel(vocabularies.sizes(), arm=arm, hyperparameters=hyperparameters)
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=hyperparameters.learning_rate,
        weight_decay=hyperparameters.weight_decay,
    )

    def standardised(frame: pd.DataFrame) -> np.ndarray:
        return (frame["delta"] / frame[scope].map(spread)).to_numpy(dtype="float64")

    train_target = _tensor(standardised(train), "float32")
    validation_standardised = standardised(validation)
    validation_target = _tensor(validation_standardised, "float32")
    train_usable = np.isfinite(standardised(train))
    validation_usable = np.isfinite(validation_standardised)

    usable_rows = np.flatnonzero(train_usable)
    generator = np.random.default_rng(seed)
    best_loss, best_state, best_epoch, waited = float("inf"), None, 0, 0

    validation_batch = _batch_of(validation_features, arm)
    validation_rows = np.flatnonzero(validation_usable)

    # The validation slice's own variance about its own mean, on the rows the
    # model is scored on. The target is divided by a spread fitted on the
    # training rows, so this is near 1 rather than 1, and an MSE is a fraction
    # of *this* rather than of 1 -- which is why it travels with the MSE.
    variance = (
        float(np.var(validation_standardised[validation_usable], ddof=1))
        if validation_rows.size > 1
        else None
    )

    training_curve: list[float] = []
    for epoch in range(1, hyperparameters.epochs + 1):
        model.train()
        order = generator.permutation(usable_rows)
        epoch_loss, epoch_rows = 0.0, 0
        for start in range(0, len(order), hyperparameters.batch_size):
            rows = np.sort(order[start : start + hyperparameters.batch_size])
            if rows.size == 0:
                continue
            optimiser.zero_grad()
            predicted = model(_batch_of(train_features, arm, rows), edges)
            loss = nn.functional.mse_loss(
                predicted, train_target[_tensor(rows, "int64")]
            )
            loss.backward()
            optimiser.step()
            epoch_loss += float(loss.item()) * rows.size
            epoch_rows += int(rows.size)
        # The training loss is kept because a validation loss that never moves
        # has two possible causes -- a model that cannot learn, and a signal
        # that does not generalise -- and only the training curve tells them
        # apart. Reporting the second without checking the first would be
        # reporting a bug as a finding.
        training_curve.append(epoch_loss / epoch_rows if epoch_rows else float("nan"))

        if validation_rows.size == 0:
            best_epoch = epoch
            continue
        model.eval()
        with torch.no_grad():
            predicted = model(validation_batch, edges)
            loss = nn.functional.mse_loss(
                predicted[_tensor(validation_rows, "int64")],
                validation_target[_tensor(validation_rows, "int64")],
            )
        current = float(loss.item())
        if current < best_loss - 1e-6:
            best_loss, best_epoch, waited = current, epoch, 0
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        else:
            waited += 1
            if waited >= hyperparameters.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return _Fit(
        model=model,
        vocabularies=vocabularies,
        spread=spread,
        edges=edges,
        passing=passing,
        scope=scope,
        rows=len(train),
        rows_usable=int(train_usable.sum()),
        curve=training_curve,
        best_epoch=int(best_epoch),
        best_validation_mse=None if best_loss == float("inf") else best_loss,
        validation_rows=len(validation),
        validation_variance=variance,
    )


def train_arm(
    arm: str,
    train: pd.DataFrame,
    inner_train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    pair_rules: pd.DataFrame,
    scaffolds: pd.DataFrame,
    *,
    seed: int,
    hyperparameters: Hyperparameters = DEFAULT_HYPERPARAMETERS,
) -> ArmPrediction:
    """Fit one arm on one fold and predict its held-out rows.

    Two fits, in this order, because the alternative is a comparison the model
    cannot win for a reason that has nothing to do with the graph:

    1. ``inner_train`` against ``validation``, with early stopping, to choose
       the number of epochs. ``validation`` must come from the training folds:
       when to stop is a hyperparameter, and a hyperparameter chosen on the
       test split is a figure reported about data the model has been fitted to.
    2. A refit from scratch on **all** of ``train`` for exactly that many
       epochs, rebuilding the target scales, the vocabularies and the
       message-passing edges from those rows. The second fit is what predicts.

    Without the refit the model would be fitted on ``inner_train`` while every
    baseline it is compared against is fitted on ``train`` -- on this build
    that is a third of the training rows, lost to the inner boundary's crossing
    pairs, and a handful of scopes the model would decline only because the
    inner cut left them with no spread.

    The prediction comes back on the property's own scale -- the standardised
    target is multiplied by the same training spread it was divided by -- so it
    can be scored against the baselines without further thought. A row whose
    scope had no spread in training, or whose scope training never saw, comes
    back as NaN: there is no scale to return it on, and a nought would be a
    confident answer nobody computed.
    """
    if hyperparameters.epochs < 1:
        raise ValueError(f"epochs must be at least 1, not {hyperparameters.epochs}")

    empty = validation.iloc[:0]
    if validation.empty:
        # Nothing to stop on, so there is nothing to choose and nothing to
        # refit: one fit on the training rows, to the ceiling.
        selection = None
        epochs = hyperparameters.epochs
    else:
        selection = _fit_once(
            arm, inner_train, validation, pair_rules, scaffolds,
            seed=seed, hyperparameters=hyperparameters,
        )
        epochs = max(selection.best_epoch, 1)

    final = _fit_once(
        arm, train, empty, pair_rules, scaffolds,
        seed=seed,
        hyperparameters=replace(hyperparameters, epochs=epochs, patience=epochs),
    )

    scope = final.scope
    test_features = features.build_features(
        test, pair_rules, scaffolds, final.vocabularies
    )
    final.model.eval()
    with torch.no_grad():
        predicted = (
            final.model(_batch_of(test_features, arm), final.edges)
            .numpy()
            .astype("float64")
        )
    returned = predicted * test[scope].map(final.spread).to_numpy(dtype="float64")

    notes = {
        "arm": arm,
        "scope": scope,
        "train_rows": len(train),
        "train_rows_usable": final.rows_usable,
        "inner_train_rows": len(inner_train),
        "validation_rows": len(validation),
        "epochs_selected": epochs,
        "epochs_chosen_on_inner_validation": selection is not None,
        "epochs_run": epochs,
        "best_validation_mse": None if selection is None else selection.best_validation_mse,
        "validation_variance": None if selection is None else selection.validation_variance,
        "selection_first_epoch_train_mse": (
            None if selection is None or not selection.curve else selection.curve[0]
        ),
        "selection_last_epoch_train_mse": (
            None if selection is None or not selection.curve else selection.curve[-1]
        ),
        "selection_epochs_trained": 0 if selection is None else len(selection.curve),
        "first_epoch_train_mse": final.curve[0] if final.curve else None,
        "last_epoch_train_mse": final.curve[-1] if final.curve else None,
        "epochs_trained": len(final.curve),
        "scopes_without_spread": int(final.spread.isna().sum()),
        "edges_fragment_smarts": len(final.passing["fragment_smarts"][0]),
        "edges_fragment_constant": len(final.passing["fragment_constant"][0]),
        "test_rows_without_a_scale": int(test[scope].map(final.spread).isna().sum()),
        "parameters": int(
            sum(parameter.numel() for parameter in final.model.parameters())
        ),
        **{f"vocabulary_{name}": size for name, size in final.vocabularies.sizes().items()},
        **{f"test_{name}": value for name, value in test_features.coverage.items()},
    }
    _logger.info("Arm %s: %s", arm, notes)
    return ArmPrediction(
        name=arm, predicted=pd.Series(returned, index=test.index), notes=notes
    )


def hyperparameters_from(**overrides) -> Hyperparameters:
    """``DEFAULT_HYPERPARAMETERS`` with the named fields changed.

    Used by the tests to shrink a model to something a second of CPU can fit,
    and by the runner's ``--epochs`` so that a smoke run is possible without
    editing the defaults the real run used.
    """
    return replace(DEFAULT_HYPERPARAMETERS, **overrides)
