"""Trap 2: the stored ``z`` scale is fitted over the whole build.

``centre`` and ``spread`` come from every compound in the build, test rows
included. The leak is quiet -- it lifts every arm of a comparison together, so
nothing looks wrong -- which is why these tests check the *difference* between
the training-only statistics and the whole-build ones rather than only that a
number came back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmp_kg.ml import scaling


@pytest.fixture
def values() -> pd.DataFrame:
    """Four training compounds near nought and two test compounds far from it.

    Chosen so that including the test rows changes both statistics
    unmistakably: the training mean is 0.5 and the whole-set mean is 2.0.
    """
    return pd.DataFrame(
        [
            {"public_id": "T1", "property_name": "p_log", "value": 0.0},
            {"public_id": "T2", "property_name": "p_log", "value": 1.0},
            {"public_id": "T3", "property_name": "p_log", "value": 0.0},
            {"public_id": "T4", "property_name": "p_log", "value": 1.0},
            {"public_id": "H1", "property_name": "p_log", "value": 5.0},
            {"public_id": "H2", "property_name": "p_log", "value": 5.0},
        ]
    )


def test_the_fit_sees_only_the_training_compounds(values):
    fitted = scaling.fit_train_only(values, ["T1", "T2", "T3", "T4"])
    assert fitted.centre["p_log"] == pytest.approx(0.5)
    assert fitted.n_compounds["p_log"] == 4

    whole_build = scaling.fit_train_only(values, values["public_id"])
    assert whole_build.centre["p_log"] == pytest.approx(2.0)

    # The point of the module: the two are different, so which one a model was
    # trained on is a real decision and not a formality.
    assert fitted.centre["p_log"] != pytest.approx(whole_build.centre["p_log"])
    assert fitted.spread["p_log"] != pytest.approx(whole_build.spread["p_log"])


def test_a_delta_is_scaled_by_the_spread_alone(values):
    """A delta is a difference of two values, so the centre cancels.

    Subtracting the centre from a delta would be wrong rather than merely
    unnecessary, and the error would be invisible on a property centred near
    nought -- which most log-scaled properties are.
    """
    fitted = scaling.fit_train_only(values, ["T1", "T2", "T3", "T4"])
    deltas = pd.DataFrame([{"property_name": "p_log", "delta": 1.0}])
    scaled = fitted.transform_deltas(deltas)
    assert scaled.iloc[0] == pytest.approx(1.0 / fitted.spread["p_log"])

    # And the round trip returns the number to the scale a report quotes.
    back = fitted.inverse_deltas(pd.DataFrame({"property_name": ["p_log"],
                                               "delta": scaled.to_numpy()}))
    assert back.iloc[0] == pytest.approx(1.0)


def test_a_value_is_centred_and_scaled(values):
    fitted = scaling.fit_train_only(values, ["T1", "T2", "T3", "T4"])
    frame = pd.DataFrame([{"property_name": "p_log", "value": 0.5}])
    assert fitted.transform_values(frame).iloc[0] == pytest.approx(0.0)


def test_a_property_without_spread_is_not_standardised():
    """NaN, not infinity and not the unscaled number.

    A column that cannot be standardised should disappear from a standardised
    comparison rather than appear in the wrong units.
    """
    values = pd.DataFrame(
        [
            {"public_id": "T1", "property_name": "flat_log", "value": 3.0},
            {"public_id": "T2", "property_name": "flat_log", "value": 3.0},
        ]
    )
    fitted = scaling.fit_train_only(values, ["T1", "T2"])
    assert fitted.unscalable == ("flat_log",)
    assert np.isnan(fitted.spread["flat_log"])
    scaled = fitted.transform_deltas(
        pd.DataFrame([{"property_name": "flat_log", "delta": 1.0}])
    )
    assert np.isnan(scaled.iloc[0])


def test_a_property_measured_on_one_training_compound_has_no_spread():
    values = pd.DataFrame(
        [
            {"public_id": "T1", "property_name": "p_log", "value": 1.0},
            {"public_id": "H1", "property_name": "p_log", "value": 9.0},
        ]
    )
    fitted = scaling.fit_train_only(values, ["T1"])
    assert fitted.unscalable == ("p_log",)


def test_an_empty_export_fits_nothing():
    fitted = scaling.fit_train_only(
        pd.DataFrame(columns=["public_id", "property_name", "value"]), ["T1"]
    )
    assert fitted.centre.empty
    assert fitted.unscalable == ()


def test_the_note_names_the_build_it_warns_about():
    note = scaling.stored_scale_is_a_leak({"Compound": 5294})
    assert "5294" in note
    assert "not used as labels" in note
