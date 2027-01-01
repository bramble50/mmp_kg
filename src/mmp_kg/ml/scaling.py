"""Rescaling fitted on the training split alone.

The graph stores three scales per property column, and the third of them
leaks. ``centre`` and ``spread`` for the ``z`` scale are the mean and sample
standard deviation of **every compound in the build**, test rows included;
:func:`mmp_kg.utils.property_scaling.scaling_report` says so in the note it
writes beside the properties file, and asks the reader to refit before
training. This module is that refit.

The leak is quiet, which is what makes it worth a module. It does not break
anything or look wrong: it inflates every arm of a comparison by about the
same amount, so a model, its baselines and its ablations all improve together
and nothing in the output says the figures are not transferable. The only
symptom is that the numbers do not hold up outside the build they were fitted
on.

What is fitted on what
======================

A ``z`` value is ``(value - centre) / spread`` over a property's *compound
values*, so the statistics are properties of the values and not of the deltas.
:class:`TrainOnlyScaler` is therefore fitted from the ``HAS_PROPERTY`` export
restricted to the training compounds, and offers two transforms:

``transform_values``
    ``(value - centre) / spread``, the stored ``z`` scale's own definition.

``transform_deltas``
    ``delta / spread``. A delta is a difference of two values on one property,
    so the centre cancels and only the spread applies. Subtracting the centre
    from a delta would be wrong, not merely unnecessary.

A property measured on fewer than two training compounds, or taking one value
across all of them, has no spread to divide by. Such a property is reported in
:attr:`TrainOnlyScaler.unscalable` and its rows come back as NaN rather than as
infinity or as the unscaled number: a column that cannot be standardised should
disappear from a standardised comparison, not silently appear in the wrong
units.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

#: A spread this small a fraction of the property's own centre is rounding
#: error rather than variation, the same test and the same reason as
#: ``_NEGLIGIBLE_SPREAD`` in :mod:`mmp_kg.utils.property_scaling`: the pivot
#: averages duplicate measurements, so two compounds reported at one value can
#: differ in their last bits.
NEGLIGIBLE_SPREAD = 1e-12


@dataclass(frozen=True)
class TrainOnlyScaler:
    """Per-property centre and spread, fitted on training compounds only.

    ``n_compounds`` records how many training compounds each property's
    statistics were fitted from, because a spread fitted on three compounds is
    a different object from one fitted on three thousand and a report that
    quotes the second without the first is making a claim it cannot support.
    """

    centre: pd.Series
    spread: pd.Series
    n_compounds: pd.Series
    unscalable: tuple[str, ...]
    train_compounds: frozenset

    def transform_values(self, frame: pd.DataFrame) -> pd.Series:
        """Standardise measured values, which is what ``z`` means."""
        centre = frame["property_name"].map(self.centre)
        spread = frame["property_name"].map(self.spread)
        return (frame["value"] - centre) / spread

    def transform_deltas(self, frame: pd.DataFrame) -> pd.Series:
        """Standardise deltas: the spread alone, because the centre cancels."""
        spread = frame["property_name"].map(self.spread)
        return frame["delta"] / spread

    def inverse_deltas(self, frame: pd.DataFrame, column: str = "delta") -> pd.Series:
        """Return standardised deltas to the scale they were fitted from.

        A model may train on standardised deltas, but an error reported in
        standard deviations cannot be compared with mmpdb's own answer, which
        is in the property's units. This is how a figure comes back.
        """
        spread = frame["property_name"].map(self.spread)
        return frame[column] * spread


def fit_train_only(
    values: pd.DataFrame, train_compounds: Iterable[str]
) -> TrainOnlyScaler:
    """Fit centre and spread per property over the training compounds alone.

    ``values`` is the ``HAS_PROPERTY`` export -- ``public_id``,
    ``property_name``, ``value``. Rows for compounds outside
    ``train_compounds`` are dropped **before** any statistic is computed, which
    is the whole point: filtering afterwards would leave the statistics fitted
    on the test rows as well.
    """
    train = frozenset(str(value) for value in train_compounds)
    if values.empty:
        empty = pd.Series(dtype="float64")
        return TrainOnlyScaler(empty, empty, pd.Series(dtype="int64"), (), train)

    held = values[values["public_id"].isin(train)]
    grouped = held.groupby("property_name")["value"]
    centre = grouped.mean()
    spread = grouped.std(ddof=1)
    n_compounds = held.groupby("property_name")["public_id"].nunique()

    too_small = spread.isna() | (
        spread.abs() <= NEGLIGIBLE_SPREAD * centre.abs().clip(lower=1.0)
    )
    unscalable = tuple(sorted(spread.index[too_small]))
    spread = spread.mask(too_small, np.nan)

    if unscalable:
        _logger.info(
            "%d propert(ies) have no spread over the training compounds and are "
            "not standardised: %s", len(unscalable), ", ".join(unscalable[:5])
        )
    _logger.info(
        "Fitted centre and spread for %d propert(ies) over %d training compounds",
        len(centre), len(train & set(values["public_id"])),
    )
    return TrainOnlyScaler(
        centre=centre,
        spread=spread,
        n_compounds=n_compounds,
        unscalable=unscalable,
        train_compounds=train,
    )


def stored_scale_is_a_leak(export_counts: dict) -> str:
    """The sentence a report should carry about the stored ``z`` columns.

    Kept here rather than written out at each call site so that the claim and
    the code that acts on it cannot drift apart.
    """
    return (
        "The stored z-scale columns are not used as labels anywhere in this "
        "package. Their centre and spread are fitted over every compound in the "
        f"build ({export_counts.get('Compound', 'unknown')} of them), evaluation "
        "rows included, so using them would inflate every arm of a comparison "
        "equally and leave nothing looking wrong."
    )
