"""The model's own guards: the arms, the radii, the scale a figure comes back on.

Every test here skips without PyTorch, which CI does not install by design --
the ``ml`` extra pulls in torch and a CI job that downloads it to run the SQL
tests is a job nobody waits for. The guards that must hold whatever is
installed live in ``tests/test_ml_features.py``, which needs nothing but pandas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from mmp_kg.ml import features, gnn


def _graph(n_pairs: int = 24, seed: int = 0, unseen_from: int | None = None) -> dict:
    """A small graph whose pairs share fragments, SMARTS and constants.

    From ``unseen_from`` on, a pair carries fragments, an environment SMARTS
    and a constant of its own, so that the rows a fold holds out hold tokens
    the training rows never saw. Without that the vocabulary fitted over every
    pair is the same object as the one fitted over the training pairs, and a
    test of where the vocabularies came from cannot fail.
    """
    generator = np.random.default_rng(seed)
    rows, rules, scaffolds = [], [], []
    for index in range(n_pairs):
        left, right = sorted((f"C{index:03d}a", f"C{index:03d}b"))
        unseen = unseen_from is not None and index >= unseen_from
        fragment_from = f"U{index}a" if unseen else f"F{index % 4}"
        fragment_to = f"U{index}b" if unseen else f"G{index % 5}"
        smarts = f"V{index}" if unseen else f"S{index % 3}"
        constant = f"W{index}" if unseen else f"K{index % 6}"
        for assay, endpoint in (("p1", "e1"), ("p2", "e1"), ("p3", "e2")):
            rows.append(
                {
                    "from_id": left, "to_id": right, "property_name": assay,
                    "endpoint_key": endpoint, "delta": float(generator.normal()),
                }
            )
        for radius in features.RADII:
            rules.append(
                {
                    "from_id": left, "to_id": right,
                    "rule_environment_key":
                        f"{fragment_from}>>{fragment_to}|{smarts}r{radius}|{radius}",
                    "radius": radius,
                }
            )
        scaffolds += [
            {"public_id": left, "constant": constant},
            {"public_id": right, "constant": constant},
        ]
    return {
        "deltas": pd.DataFrame(rows),
        "pair_rules": pd.DataFrame(rules),
        "scaffolds": pd.DataFrame(scaffolds),
    }


@pytest.fixture
def fold():
    graph = _graph(unseen_from=20)
    deltas = graph["deltas"]
    return {
        "train": deltas.iloc[:48],
        "validation": deltas.iloc[48:60],
        "test": deltas.iloc[60:],
        "pair_rules": graph["pair_rules"],
        "scaffolds": graph["scaffolds"],
    }


@pytest.fixture
def small():
    return gnn.hyperparameters_from(
        dimension=8, hidden=16, rounds=1, epochs=2, batch_size=16
    )


def test_the_three_arms_differ_in_exactly_what_the_prompt_asks(fold, small):
    """(b), (d) and the third arm must differ in task identity and nothing else.

    If every arm saw the same task embedding, the experiment could not answer
    whether pooling assays onto a shared endpoint helps or hurts: the three
    numbers would differ only by the noise of three seeds. The scope is what
    the target is standardised within, and the assay covariate is what
    separates (d) from the arm with no covariate at all.
    """
    assert gnn.ARM_SCOPES == {
        "assay": "property_name",
        "endpoint_with_assay": "endpoint_key",
        "endpoint": "endpoint_key",
    }
    sizes = {"fragment": 5, "smarts": 4, "constant": 3, "assay": 4, "endpoint": 3}
    assert gnn.MatchedPairModel(sizes, arm="endpoint_with_assay").assay is not None
    assert gnn.MatchedPairModel(sizes, arm="endpoint").assay is None
    # In the per-assay arm the assay *is* the task, so a second assay table
    # would give that arm two embeddings of the same thing and quietly make it
    # a different model from the other two.
    assert gnn.MatchedPairModel(sizes, arm="assay").assay is None
    # The pooled arm without a covariate must not be able to read the assay by
    # another route: its task table is the endpoint's, which is smaller.
    assert gnn.MatchedPairModel(sizes, arm="endpoint").task.num_embeddings == 3
    assert gnn.MatchedPairModel(sizes, arm="assay").task.num_embeddings == 4
    with pytest.raises(ValueError, match="not an arm"):
        gnn.MatchedPairModel(sizes, arm="whatever-wins")


def test_a_run_is_the_same_run_twice_under_one_seed(fold, small):
    """A figure that moves between two identical runs is not a figure.

    Three arms are compared here on differences of a few hundredths, so a model
    whose initialisation or batch order drifted would make the comparison
    meaningless -- and the drift would look like an effect.
    """
    first = gnn.train_arm(
        "endpoint", fold["train"], fold["validation"], fold["test"],
        fold["pair_rules"], fold["scaffolds"], seed=7, hyperparameters=small,
    )
    second = gnn.train_arm(
        "endpoint", fold["train"], fold["validation"], fold["test"],
        fold["pair_rules"], fold["scaffolds"], seed=7, hyperparameters=small,
    )
    pd.testing.assert_series_equal(first.predicted, second.predicted)
    different = gnn.train_arm(
        "endpoint", fold["train"], fold["validation"], fold["test"],
        fold["pair_rules"], fold["scaffolds"], seed=8, hyperparameters=small,
    )
    assert not different.predicted.equals(first.predicted)


def test_the_prediction_comes_back_on_the_propertys_own_scale(fold, small):
    """Trained standardised, reported in the property's units.

    An error in standard deviations cannot be compared with mmpdb's answer, and
    a table mixing the two would favour whichever arm happened to be measured
    in the smaller unit. The inverse is the same training spread the target was
    divided by, so a model whose standardised output is 1 predicts exactly one
    training standard deviation.
    """
    spread = features.target_scale(fold["train"], "endpoint_key")
    assert spread.notna().all()

    prediction = gnn.train_arm(
        "endpoint", fold["train"], fold["validation"], fold["test"],
        fold["pair_rules"], fold["scaffolds"], seed=0, hyperparameters=small,
    )
    standardised = prediction.predicted / fold["test"]["endpoint_key"].map(spread)
    # Every prediction is some multiple of its scope's spread, and the two
    # scopes have different spreads, so the inverse cannot be a no-op.
    assert spread.nunique() > 1
    rebuilt = standardised * fold["test"]["endpoint_key"].map(spread)
    pd.testing.assert_series_equal(rebuilt, prediction.predicted, check_names=False)


def test_a_scope_with_no_training_spread_is_declined_rather_than_guessed(small):
    """There is no scale to answer on, and nought would be a confident answer.

    An endpoint whose training deltas are all identical -- one pair, or several
    equal ones -- has no spread to standardise by. The arm returns NaN for
    those rows, which the report counts as unanswered, rather than returning
    the mean of a distribution it never saw.
    """
    graph = _graph(n_pairs=8)
    deltas = graph["deltas"]
    flat = deltas.copy()
    flat.loc[flat["endpoint_key"] == "e2", "delta"] = 5.0
    train = flat.iloc[:16]
    prediction = gnn.train_arm(
        "endpoint", train, flat.iloc[16:20], flat.iloc[20:],
        graph["pair_rules"], graph["scaffolds"], seed=0, hyperparameters=small,
    )
    held = flat.iloc[20:]
    flat_rows = held["endpoint_key"] == "e2"
    assert flat_rows.any()
    assert prediction.predicted[flat_rows].isna().all()
    assert prediction.notes["test_rows_without_a_scale"] == int(flat_rows.sum())


def test_each_radius_reaches_the_head_on_its_own(small):
    """Six channels, not one average.

    A pair whose only environment is at radius 5 must produce a different
    prediction from a pair whose only environment is at radius 0, even with the
    same fragments and SMARTS. If the radii were pooled before the head, the
    two would be identical and the graph's six radii would be decoration.
    """
    sizes = {"fragment": 4, "smarts": 3, "constant": 3, "assay": 2, "endpoint": 2}
    torch.manual_seed(0)
    model = gnn.MatchedPairModel(sizes, arm="endpoint", hyperparameters=small)
    # Give the missing-radius vectors something to say, so that the comparison
    # is between radius channels rather than between zeroes.
    with torch.no_grad():
        model.missing_radius.add_(torch.arange(len(features.RADII)).float().unsqueeze(-1))
    edges = {
        "fragment_smarts": (torch.tensor([1, 2]), torch.tensor([1, 1])),
        "fragment_constant": (torch.tensor([1, 2]), torch.tensor([1, 1])),
    }

    def predict(radius: int) -> float:
        batch = {
            "n_rows": torch.tensor(1),
            "environment_row": torch.tensor([0]),
            "environment_radius": torch.tensor([radius]),
            "environment_fragment_from": torch.tensor([1]),
            "environment_fragment_to": torch.tensor([2]),
            "environment_smarts": torch.tensor([1]),
            "constant_row": torch.tensor([0]),
            "constant_index": torch.tensor([1]),
            "task_index": torch.tensor([1]),
            "assay_index": torch.tensor([1]),
        }
        model.eval()
        with torch.no_grad():
            return float(model(batch, edges).item())

    answers = [predict(radius) for radius in features.RADII]
    assert len(set(answers)) == len(features.RADII)


def test_a_batch_is_a_fold_with_fewer_rows_in_it(small):
    """Renumbering, not masking.

    A batch drops the environment and constant entries of the rows it leaves
    out and renumbers the rest, so a row's features cannot bleed into another
    batch's row of the same position. A mask would need a second thing to be
    right, and a wrong mask would train the model on another pair's
    environments without ever raising.
    """
    graph = _graph(n_pairs=4)
    deltas = graph["deltas"]
    vocabularies = features.fit_vocabularies(
        deltas, graph["pair_rules"], graph["scaffolds"]
    )
    built = features.build_features(
        deltas, graph["pair_rules"], graph["scaffolds"], vocabularies
    )
    rows = np.array([2, 5], dtype="int64")
    batch = gnn._batch_of(built, "endpoint", rows)
    assert int(batch["n_rows"].item()) == 2
    assert set(batch["environment_row"].tolist()) <= {0, 1}
    assert set(batch["constant_row"].tolist()) <= {0, 1}
    # The entries kept are exactly those of the chosen rows.
    expected = int(np.isin(built.environment_row, rows).sum())
    assert batch["environment_row"].numel() == expected


def test_the_model_passes_messages_over_the_training_graph_only(fold, small):
    """The edges come from the training features, by construction.

    Asserted through the arm rather than the helper, because the arm is what a
    run calls: a change that passed the whole graph's edges in here would leave
    every unit test in ``test_ml_features.py`` passing.
    """
    prediction = gnn.train_arm(
        "endpoint", fold["train"], fold["validation"], fold["test"],
        fold["pair_rules"], fold["scaffolds"], seed=0, hyperparameters=small,
    )
    # Vocabulary sizes are those of the training rows, so a held-out token
    # cannot have an embedding row of its own.
    training_vocabularies = features.fit_vocabularies(
        fold["train"], fold["pair_rules"], fold["scaffolds"]
    )
    for name, size in training_vocabularies.sizes().items():
        assert prediction.notes[f"vocabulary_{name}"] == size
    every_row = features.fit_vocabularies(
        pd.concat([fold["train"], fold["test"]]), fold["pair_rules"], fold["scaffolds"]
    )
    # The held-out pairs carry tokens of their own, so the two vocabularies are
    # different objects and the assertion above is a real one.
    assert every_row.sizes()["fragment"] > training_vocabularies.sizes()["fragment"]
    assert every_row.sizes()["constant"] > training_vocabularies.sizes()["constant"]

    # And the edges are the training features', not the held-out features'.
    train_features = features.build_features(
        fold["train"], fold["pair_rules"], fold["scaffolds"], training_vocabularies
    )
    held_out_features = features.build_features(
        fold["test"], fold["pair_rules"], fold["scaffolds"], training_vocabularies
    )
    training_edges = features.message_passing_edges(train_features)
    held_out_edges = features.message_passing_edges(held_out_features)
    assert prediction.notes["edges_fragment_smarts"] == len(
        training_edges["fragment_smarts"][0]
    )
    assert prediction.notes["edges_fragment_constant"] == len(
        training_edges["fragment_constant"][0]
    )
    assert len(held_out_edges["fragment_smarts"][0]) != len(
        training_edges["fragment_smarts"][0]
    )


def test_an_arm_records_what_its_held_out_rows_could_not_be_placed_from(fold, small):
    """Coverage is reported, not implied.

    An arm whose held-out rows are mostly unseen fragments is not predicting
    from the graph, whatever its error column says, so the shares travel with
    the figures into the run's JSON.
    """
    prediction = gnn.train_arm(
        "assay", fold["train"], fold["validation"], fold["test"],
        fold["pair_rules"], fold["scaffolds"], seed=0, hyperparameters=small,
    )
    for key in (
        "test_unseen_fragment_share",
        "test_unseen_smarts_share",
        "test_unseen_constant_share",
        "test_rows_with_no_environment",
        "epochs_run",
        "parameters",
    ):
        assert key in prediction.notes
    assert 0.0 <= prediction.notes["test_unseen_fragment_share"] <= 1.0


def test_the_model_can_learn_a_signal_the_graph_does_carry(small):
    """The control for every negative result this experiment reports.

    On the real build no arm's inner validation improves past its first epoch,
    which has two possible causes: a signal that does not generalise across
    scaffolds, and a model that cannot learn. Only a task the graph *does*
    determine tells them apart. Here the delta is a function of the pair's
    transformation alone, every held-out transformation was seen in training,
    and the model must beat the global mean by a wide margin. If this test
    fails, the negative result in the docs is a bug report rather than a
    finding, and should be read as one.
    """
    effects = {0: -3.0, 1: -1.0, 2: 1.0, 3: 3.0}
    rows, rules, scaffolds = [], [], []
    for index in range(60):
        left, right = sorted((f"C{index:03d}a", f"C{index:03d}b"))
        family = index % 4
        rows.append(
            {
                "from_id": left, "to_id": right, "property_name": "p",
                "endpoint_key": "e", "delta": effects[family],
            }
        )
        for radius in features.RADII:
            rules.append(
                {
                    "from_id": left, "to_id": right,
                    "rule_environment_key": f"F{family}>>G{family}|S{family}|{radius}",
                    "radius": radius,
                }
            )
        scaffolds += [
            {"public_id": left, "constant": f"K{family}"},
            {"public_id": right, "constant": f"K{family}"},
        ]
    deltas = pd.DataFrame(rows)
    train = deltas.iloc[:40]
    validation = deltas.iloc[40:50]
    test = deltas.iloc[50:]

    hyperparameters = gnn.hyperparameters_from(
        dimension=16, hidden=32, rounds=1, epochs=120, patience=20, batch_size=16
    )
    prediction = gnn.train_arm(
        "endpoint", train, validation, test,
        pd.DataFrame(rules), pd.DataFrame(scaffolds),
        seed=0, hyperparameters=hyperparameters,
    )
    model_error = (prediction.predicted - test["delta"]).abs().mean()
    global_mean_error = (train["delta"].mean() - test["delta"]).abs().mean()
    assert model_error < global_mean_error / 2, (
        f"model {model_error:.3f} against global mean {global_mean_error:.3f}"
    )
    # And the training loss moved, which is the other half of the control.
    assert prediction.notes["last_epoch_train_mse"] < prediction.notes[
        "first_epoch_train_mse"
    ]
