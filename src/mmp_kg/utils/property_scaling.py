"""Per-property scales for MMP statistics.

ChEMBL ``standard_value`` is whatever the depositor reported: intrinsic
clearance in mL/min/g, solubility in nM, plasma binding as a percentage, logD
and pKa already on log scales. Feeding those straight to ``mmpdb index`` has
two consequences:

* **Within a property.** Concentration- and rate-like quantities are
  log-normal, so the arithmetic mean of a transformation's paired differences
  is set by the pairs at the high end, and the paired t-test's assumption of
  normal differences does not hold. A solubility change of "+273,225 nM" is
  not a usable summary of a transformation.
* **Across properties.** A mean change of 0.85 (logD) and one of 199,783
  (solubility in nM) cannot be compared or combined, so any query that ranks
  or weights by the change itself becomes a query about whichever property has
  the largest numeric scale.

This module therefore emits up to three columns per assay, which
``mmpdb index`` treats as independent properties:

``<assay>``
    The raw value, unchanged. Kept because it is what a human reads, and
    because it is what ChEMBL holds.
``<assay>__log``
    The value on the scale the quantity belongs on -- log10 for positive
    concentration/rate quantities, logit for bounded percentages, and nothing
    at all for quantities that are already logarithmic (logD, pKa), where the
    column would merely duplicate the raw one.
``<assay>__z``
    The ``__log`` scale (or the raw scale where that transform is the
    identity), standardised to zero mean and unit standard deviation across
    the compounds in this build. A rule's ``avg`` on this column is therefore
    a standardised effect size -- "this transformation moves the property by
    0.4 standard deviations" -- which is comparable between properties.

The statistics cannot be converted after the fact: ``log`` of a mean
difference is not the mean of the log differences, so the transform has to
happen before indexing, which is why the scales are columns rather than a
post-processing step.

.. warning::

   The ``__z`` columns are standardised over every compound in the build. For
   machine learning, refit the standardisation on the training split alone:
   the parameters of each transform are written to the file named by
   :data:`mmp_kg.utils.mmpdb_utils.SCALING_FILENAME` so that it can be redone.
   See :func:`scaling_report`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

#: Suffixes appended to an assay's property name, one per scale. ``raw`` adds
#: nothing, so a graph built with the default scales keeps the property names
#: that earlier versions used.
SCALE_SUFFIX: dict[str, str] = {"raw": "", "log": "__log", "z": "__z"}

#: Every scale this module can emit, in the order the columns are written.
SCALES: tuple[str, ...] = ("raw", "log", "z")

#: The transforms a property can be put through for the ``log`` scale.
IDENTITY = "identity"
LOG10 = "log10"
LOGIT = "logit"
TRANSFORMS: tuple[str, ...] = (IDENTITY, LOG10, LOGIT)

#: ``standard_type`` values that are already logarithmic, so that taking a
#: logarithm of them again would be wrong. Matched case-insensitively against
#: the start of the type, which covers ``LogD7.4``, ``logP``, ``pKa_B1`` and
#: the ``pIC50`` family.
_ALREADY_LOG_PREFIXES = ("log", "pka", "pic50", "pec50", "pkd", "pki", "pchembl")

#: ``standard_units`` that mark a bounded percentage, handled with a logit.
_PERCENT_UNITS = frozenset({"%", "percent", "pct"})

#: Fraction of the 0-1 interval a logit is clipped to, so that a reported 0%
#: or 100% yields a finite number instead of an infinity. 0.1% of the range.
_LOGIT_EPS = 1e-3


def _clean_numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def choose_transform(
    standard_type: str | None = None,
    standard_units: str | None = None,
    values: pd.Series | None = None,
) -> str:
    """Pick the ``log`` scale's transform for one assay.

    The decision is made from the reported type and units, which say what the
    quantity *is*, and falls back to the values only when those are absent.
    An unrecognised quantity gets :data:`IDENTITY`, so a property this
    function does not understand is passed through rather than mangled.
    """
    type_text = str(standard_type or "").strip().lower()
    unit_text = str(standard_units or "").strip().lower()

    if type_text.startswith(_ALREADY_LOG_PREFIXES):
        return IDENTITY

    numeric = _clean_numeric(values) if values is not None else None
    finite = numeric.dropna() if numeric is not None else None

    looks_bounded = (
        unit_text in _PERCENT_UNITS or "ppb" in type_text or "bound" in type_text
    )
    # A percentage is only a percentage if it behaves like one; a column
    # reported in '%' but holding values outside 0-100 is something else.
    within_bounds = finite is None or finite.empty or bool(finite.between(0, 100).all())
    if looks_bounded and within_bounds:
        return LOGIT

    if finite is not None and not finite.empty:
        return LOG10 if bool((finite > 0).all()) else IDENTITY

    # Nothing to judge by: units that name a concentration or a rate are the
    # common case for this pipeline.
    if any(token in unit_text for token in ("m", "min", "mol", "/l", "l-1")):
        return LOG10
    return IDENTITY


def resolve_transforms(
    frame: pd.DataFrame,
    overrides: dict[str, str] | None = None,
    property_column: str = "assay_concat",
) -> dict[str, str]:
    """The transform chosen for every property in ``frame``.

    Deterministic for a given frame, so a provenance check and a build agree.
    ``overrides`` maps a property name to a transform name and wins over the
    choice made here, for the case where the reported type and units do not
    describe the quantity.
    """
    overrides = {k: v for k, v in (overrides or {}).items()}
    unknown = sorted(set(overrides.values()) - set(TRANSFORMS))
    if unknown:
        raise ValueError(
            f"Unknown property transform(s) {unknown}; available: {list(TRANSFORMS)}."
        )

    chosen: dict[str, str] = {}
    for name, group in frame.groupby(property_column, sort=True):
        if name in overrides:
            chosen[str(name)] = overrides[name]
            continue
        types = group.get("standard_type")
        units = group.get("standard_units")
        chosen[str(name)] = choose_transform(
            standard_type=types.iloc[0] if types is not None and len(types) else None,
            standard_units=units.iloc[0] if units is not None and len(units) else None,
            values=group.get("standard_value"),
        )
    return chosen


def apply_transform(values: pd.Series, transform: str) -> pd.Series:
    """Put one property's values on its ``log`` scale.

    Values a transform cannot represent become NaN, which the properties file
    writes as mmpdb's ``*`` sentinel: a non-positive value has no logarithm,
    and dropping it is better than substituting a number nobody measured.
    """
    numeric = _clean_numeric(values)
    if transform == IDENTITY:
        return numeric
    if transform == LOG10:
        positive = numeric.where(numeric > 0)
        lost = int(numeric.notna().sum() - positive.notna().sum())
        if lost:
            _logger.warning(
                "Dropping %d non-positive value(s) that have no logarithm", lost
            )
        return np.log10(positive)
    if transform == LOGIT:
        fraction = numeric / 100.0
        clipped = fraction.clip(_LOGIT_EPS, 1.0 - _LOGIT_EPS)
        clipped = clipped.where(fraction.notna() & fraction.between(0, 1))
        return np.log10(clipped / (1.0 - clipped))
    raise ValueError(f"Unknown property transform {transform!r}.")


def standardise(values: pd.Series) -> tuple[pd.Series, float | None, float | None]:
    """Centre and scale one property, returning the values and the parameters.

    A property measured on fewer than two compounds, or with no spread, cannot
    be standardised; it returns all-NaN and ``None`` parameters so the caller
    can leave the column out rather than emit zeros that look like data.
    """
    numeric = _clean_numeric(values)
    present = numeric.dropna()
    if len(present) < 2:
        return pd.Series(np.nan, index=numeric.index), None, None
    centre = float(present.mean())
    spread = float(present.std(ddof=1))
    if not np.isfinite(spread) or spread == 0.0:
        return pd.Series(np.nan, index=numeric.index), centre, None
    return (numeric - centre) / spread, centre, spread


def scaled_columns(
    pivot: pd.DataFrame,
    transforms: dict[str, str],
    scales: Sequence[str] = SCALES,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Add the requested scales to a compound-by-property pivot table.

    ``pivot`` is indexed by compound with one column per property, holding raw
    values. Returns the widened frame and a report describing every column
    written, keyed by the written column name.

    The ``log`` column is skipped where the transform is the identity, because
    it would duplicate the raw column exactly; the ``z`` column is then
    standardised from the raw values instead, which is the same thing.
    """
    unknown = sorted(set(scales) - set(SCALES))
    if unknown:
        raise ValueError(f"Unknown property scale(s) {unknown}; available: {list(SCALES)}.")

    out = pd.DataFrame(index=pivot.index)
    report: dict[str, dict] = {}

    for name in pivot.columns:
        transform = transforms.get(str(name), IDENTITY)
        raw = _clean_numeric(pivot[name])
        transformed = apply_transform(raw, transform)

        if "raw" in scales:
            column = f"{name}{SCALE_SUFFIX['raw']}"
            out[column] = raw
            report[column] = {
                "property": str(name), "scale": "raw", "transform": IDENTITY,
                "n": int(raw.notna().sum()),
            }

        if "log" in scales and transform != IDENTITY:
            column = f"{name}{SCALE_SUFFIX['log']}"
            out[column] = transformed
            report[column] = {
                "property": str(name), "scale": "log", "transform": transform,
                "n": int(transformed.notna().sum()),
            }

        if "z" in scales:
            standardised, centre, spread = standardise(transformed)
            column = f"{name}{SCALE_SUFFIX['z']}"
            if spread is None:
                _logger.warning(
                    "Not writing %s: the property has no spread to standardise "
                    "(measured on %d compound(s))",
                    column, int(transformed.notna().sum()),
                )
                continue
            out[column] = standardised
            report[column] = {
                "property": str(name), "scale": "z", "transform": transform,
                "centre": centre, "spread": spread,
                "n": int(standardised.notna().sum()),
            }

    return out, report


def split_scale(property_name: str) -> tuple[str, str]:
    """Split a written property name into its base property and its scale.

    The inverse of the suffixing in :func:`scaled_columns`, used to annotate
    exported rule statistics so the graph can be filtered by scale without
    string matching in Cypher.
    """
    text = str(property_name)
    for scale, suffix in SCALE_SUFFIX.items():
        if suffix and text.endswith(suffix):
            return text[: -len(suffix)], scale
    return text, "raw"


def annotate_property_scale(frame: pd.DataFrame, column: str = "property_name") -> pd.DataFrame:
    """Add ``base_property`` and ``scale`` columns derived from ``column``."""
    if column not in frame.columns:
        return frame
    split = [split_scale(value) for value in frame[column]]
    annotated = frame.copy()
    annotated["base_property"] = [base for base, _ in split]
    annotated["scale"] = [scale for _, scale in split]
    return annotated


def scaling_report(report: dict[str, dict]) -> dict:
    """The report written beside the properties file, as JSON-ready data."""
    return {
        "scales": sorted({entry["scale"] for entry in report.values()}),
        "columns": {name: dict(entry) for name, entry in sorted(report.items())},
        "note": (
            "centre and spread are the mean and sample standard deviation used "
            "for the z scale, computed over every compound in this build. Refit "
            "them on the training split alone before using the z columns to "
            "train a model."
        ),
    }
