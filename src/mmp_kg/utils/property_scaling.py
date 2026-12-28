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
import re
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
#: the ``pIC50`` family. A type with ``log`` anywhere in it is treated the same
#: way, which additionally covers the calculated ``CLogP``/``ALogP`` family.
_ALREADY_LOG_PREFIXES = ("log", "pka", "pic50", "pec50", "pkd", "pki", "pchembl")

#: ``standard_units`` that mark a bounded percentage, handled with a logit.
_PERCENT_UNITS = frozenset({"%", "percent", "pct"})

#: Words in a ``standard_type`` that name a quantity which is positive by
#: definition and conventionally log-normal: concentrations, solubilities,
#: clearances, exposures, volumes of distribution, permeabilities and
#: half-lives. Matched against the type's words rather than as substrings, so
#: that "kinase" does not read as "Ki" nor "nuclear" as "CL".
_POSITIVE_TYPE_TERMS = frozenset({
    "auc", "cc50", "cl", "cl_int", "clint", "clearance", "cmax", "conc",
    "concentration", "ec50", "ec90", "ed50", "gi50", "ic50", "ic90", "kd",
    "ki", "km", "kinact", "ld50", "mbc", "mic", "papp", "permeability",
    "potency", "sol", "solubility", "t1/2", "thalf", "half-life", "halflife",
    "vd", "vdss", "vss",
})

#: Molar concentrations: ``M`` with an optional SI prefix.
_MOLAR_UNIT = re.compile(r"[fpnu\u00b5mk]?m")

#: Masses, volumes, amounts of substance and times, with an optional SI
#: prefix: the units of quantities that cannot be negative.
_SIMPLE_POSITIVE_UNIT = re.compile(
    r"[fpnu\u00b5mck]?(?:g|l|mol(?:es)?|s|sec|min|h|hr|hour|d|day)"
)

#: ChEMBL writes a rate or a specific quantity as ``<unit>.<unit>-1``, e.g.
#: ``mL.min-1.g-1``; a solidus is the other spelling of the same thing.
_RATE_UNIT = re.compile(r"-1(?:$|\.)|/")

#: Words of a ``standard_type``, for :data:`_POSITIVE_TYPE_TERMS`. Hyphens,
#: dots and solidi are kept inside a word so that ``T1/2`` and ``half-life``
#: survive tokenisation.
_TYPE_WORD = re.compile(r"[a-z0-9][a-z0-9./-]*")

#: Fraction of the 0-1 interval a logit is clipped to, so that a reported 0%
#: or 100% yields a finite number instead of an infinity. 0.1% of the range.
_LOGIT_EPS = 1e-3

#: A spread this small a fraction of a property's own magnitude is rounding
#: error, not variation: the pivot averages duplicate measurements, so two
#: compounds reported at the same value can come out differing in their last
#: bits. Relative rather than absolute, because the magnitude of a quantity is
#: arbitrary -- 1e-20, 2e-20, 3e-20 really does vary by a factor of three.
_NEGLIGIBLE_SPREAD = 1e-12


def _clean_numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def sanitise_property_name(name: str) -> str:
    """Make an assay label safe to use as a property column and graph value.

    Lives here, beside the scale suffixes, because every property name in the
    properties file passes through it: a transform override keyed on the label
    as it appears in ChEMBL has to be put through the same function before it
    can be compared with the names the writer actually emits.
    """
    cleaned = re.sub(r"\s+", "_", str(name).strip())
    return re.sub(r"[^A-Za-z0-9_.+-]", "", cleaned)


def _names_positive_quantity(type_text: str, unit_text: str) -> bool:
    """Whether the reported type or units name a positive-definite quantity.

    Concentrations, rates, clearances and the like cannot be negative, so they
    belong on a log scale whatever the particular values happen to look like.
    This is asked *before* the values are consulted, because a single reported
    zero -- a measurement below the limit of detection -- would otherwise
    decide the scale for every compound in the column.
    """
    words = set(_TYPE_WORD.findall(type_text))
    if words & _POSITIVE_TYPE_TERMS:
        return True

    unit = unit_text.replace(" ", "")
    if not unit or unit in _PERCENT_UNITS:
        return False
    if _RATE_UNIT.search(unit):
        return True
    return bool(
        _MOLAR_UNIT.fullmatch(unit) or _SIMPLE_POSITIVE_UNIT.fullmatch(unit)
    )


def choose_transform(
    standard_type: str | None = None,
    standard_units: str | None = None,
    values: pd.Series | None = None,
) -> str:
    """Pick the ``log`` scale's transform for one assay.

    The decision is made from the reported type and units, which say what the
    quantity *is*, and falls back to the values only for a quantity they do
    not describe. An unrecognised quantity gets :data:`IDENTITY`, so a
    property this function does not understand is passed through rather than
    mangled.
    """
    type_text = str(standard_type or "").strip().lower()
    unit_text = str(standard_units or "").strip().lower()

    if "log" in type_text or type_text.startswith(_ALREADY_LOG_PREFIXES):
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

    # A quantity the reported type or units identify as a concentration, a
    # rate or another positive-definite measurement is log-normal whatever its
    # values look like. Deciding this before looking at them is what keeps one
    # reported zero -- a result below the limit of detection -- from pulling
    # the whole column off its scale: apply_transform drops that single value
    # instead, and every real measurement keeps its logarithm.
    if _names_positive_quantity(type_text, unit_text):
        if finite is None or finite.empty or bool((finite > 0).any()):
            return LOG10
        _logger.warning(
            "%s in %s names a positive quantity but holds no positive value; "
            "leaving it unscaled",
            standard_type, standard_units,
        )
        return IDENTITY

    if finite is not None and not finite.empty:
        return LOG10 if bool((finite > 0).all()) else IDENTITY

    return IDENTITY


def _normalise_overrides(overrides: dict[str, str] | None) -> dict[str, str]:
    """Transform overrides keyed the way the properties file spells a property.

    Two keys differing only in characters the sanitiser rewrites name the same
    property, so asking for two different transforms through them is an error
    rather than a coin toss.
    """
    normalised: dict[str, str] = {}
    source: dict[str, str] = {}
    for key, transform in (overrides or {}).items():
        name = sanitise_property_name(key)
        if normalised.get(name, transform) != transform:
            raise ValueError(
                f"Property transform overrides {source[name]!r} and {key!r} both "
                f"name {name!r}, but ask for {normalised[name]!r} and "
                f"{transform!r}."
            )
        normalised[name] = transform
        source[name] = key
    return normalised


def normalised_transform_overrides(overrides: dict[str, str] | None) -> dict[str, str]:
    """The overrides as a build will apply them, for recording in provenance.

    Keyed by the sanitised property name, so that two spellings of the same
    override describe the same build.
    """
    return dict(sorted(_normalise_overrides(overrides).items()))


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

    Both sides of that match are put through :func:`sanitise_property_name`,
    because the frame's labels have been through it by the time the writer
    calls this: an override written the way the assay label reads in ChEMBL
    ("3301364 Solubility nM none") has to match the name the writer emits
    ("3301364_Solubility_nM_none"), and sanitising only the override would
    then fail to match a caller who passes the labels unsanitised. An override
    matching no property is reported, since a silently ignored one looks
    exactly like a transform this module chose itself.
    """
    unknown = sorted(set((overrides or {}).values()) - set(TRANSFORMS))
    if unknown:
        raise ValueError(
            f"Unknown property transform(s) {unknown}; available: {list(TRANSFORMS)}."
        )

    overrides = _normalise_overrides(overrides)
    properties = {str(name) for name in frame[property_column].unique()}
    unmatched = sorted(set(overrides) - {sanitise_property_name(p) for p in properties})
    if unmatched:
        _logger.warning(
            "Property transform override(s) %s match no property in this build; "
            "the properties present are %s",
            unmatched, sorted(properties),
        )

    chosen: dict[str, str] = {}
    for name, group in frame.groupby(property_column, sort=True):
        override = overrides.get(sanitise_property_name(str(name)))
        if override is not None:
            chosen[str(name)] = override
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


#: The logit's clipping endpoints in the units the values arrive in --
#: percentages -- rather than as fractions. ``100 - 100 * _LOGIT_EPS`` is
#: exactly ``99.9``, whereas ``99.9 / 100`` is ``0.9990000000000001``, one
#: representable step *above* ``1 - _LOGIT_EPS``. That step is an artefact of
#: the division, not a fact about the data: no percentage lies between the two,
#: so everything strictly below 99.9 still has a strictly smaller logit and a
#: ``<99.9%`` result does prove a fall. Comparing in fractions mistook the
#: artefact for a collapse and discarded that. See :func:`is_order_faithful`.
_LOGIT_FLOOR_PCT = 100.0 * _LOGIT_EPS
_LOGIT_CEILING_PCT = 100.0 - 100.0 * _LOGIT_EPS

#: A bound saying the true value lies strictly *above* the limit given -- a
#: ``>`` result. See :func:`is_order_faithful`.
ABOVE = "above"
#: A bound saying the true value lies strictly *below* the limit given -- a
#: ``<`` result. See :func:`is_order_faithful`.
BELOW = "below"


def is_order_faithful(
    values: pd.Series, transform: str, direction: str
) -> pd.Series:
    """Where ``transform`` keeps a strict inequality strict, in one direction.

    :func:`apply_transform` is non-decreasing, but it is not injective
    everywhere: ``log10`` sends every non-positive value to NaN, and ``logit``
    clips the fraction to 0.1% of the range either side, so two distinct
    percentages below 0.1% come out as one number. Two values that differ in
    the raw data can therefore be equal on the scale the property is indexed
    on, and a difference proved on one scale does not hold on the other.

    Faithfulness is **one-sided at the clipping endpoints**, which is why
    ``direction`` is required rather than defaulted. At the lower endpoint --
    0.1% -- every valid percentage above it still transforms to a strictly
    larger number, so a ``>0.1%`` result proves an increase; it is only the
    values *below* that collapse together. The upper endpoint, 99.9%, is the
    mirror: a ``<99.9%`` result proves a fall. Asking about both directions at
    once and excluding both endpoints is sound but discards provable evidence,
    which is what this did before.

    The comparison is made in **percentage units**, against 0.1% and 99.9% as
    this module computes them from its epsilon, and not on the fraction
    :func:`apply_transform` clips. Whether a value's own fraction is
    clipped is a different question from whether the values on one side of it
    collapse, and at 99.9% the two answers differ: its fraction rounds a
    representable step above the clip point, yet nothing lies between them, so
    every smaller percentage still maps strictly lower.

    ``direction`` is :data:`ABOVE` for a lower bound, whose strictness says the
    true value is above the limit, and :data:`BELOW` for an upper bound.

    ``log10`` is answered the same way in both directions, on whether the limit
    itself has a logarithm. A value below a positive limit may be non-positive
    and so have no indexed value at all, but then the relationship holds no
    value for that compound and there is no delta to sign; that case is the
    subject of :func:`apply_transform`'s dropping rather than of this.

    Used by :mod:`mmp_kg.utils.censored_edges` to decide whether a bound that
    proves a direction in the raw data still proves it for the ``log`` and
    ``z`` relationships.
    """
    if direction not in (ABOVE, BELOW):
        raise ValueError(
            f"direction must be {ABOVE!r} or {BELOW!r}, not {direction!r}."
        )
    numeric = _clean_numeric(values)
    if transform == IDENTITY:
        return numeric.notna()
    if transform == LOG10:
        return numeric > 0
    if transform == LOGIT:
        if direction == ABOVE:
            return (numeric >= _LOGIT_FLOOR_PCT) & (numeric < _LOGIT_CEILING_PCT)
        return (numeric > _LOGIT_FLOOR_PCT) & (numeric <= _LOGIT_CEILING_PCT)
    raise ValueError(f"Unknown property transform {transform!r}.")


def standardise(values: pd.Series) -> tuple[pd.Series, float | None, float | None]:
    """Centre and scale one property, returning the values and the parameters.

    A property measured on fewer than two compounds, or with no spread, cannot
    be standardised; it returns all-NaN and ``None`` parameters so the caller
    can leave the column out rather than emit zeros that look like data.

    "No spread" means two things. One compound's worth of distinct values is
    the plain case. The other is a column that is constant only to within
    floating-point error, where ``std`` returns a tiny non-zero number and
    dividing by it turns rounding error into an effect size: three
    measurements of 0.1 have a sample standard deviation of 1.7e-17, which
    this function used to divide by, writing three identical z scores of
    -0.82 that looked like real data.
    """
    numeric = _clean_numeric(values)
    present = numeric.dropna()
    if len(present) < 2:
        return pd.Series(np.nan, index=numeric.index), None, None
    centre = float(present.mean())
    spread = float(present.std(ddof=1))
    # abs(centre) * _NEGLIGIBLE_SPREAD is 0 for a property centred on zero,
    # so this still covers a spread of exactly zero.
    negligible = spread <= abs(centre) * _NEGLIGIBLE_SPREAD
    if present.nunique() < 2 or not np.isfinite(spread) or negligible:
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

    Raises :class:`ValueError` if the requested scales leave no column at all,
    rather than returning a frame that would be written out as a file of
    compound IDs and nothing else.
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

    if not len(out.columns):
        raise ValueError(_no_columns_message(pivot, scales))

    return out, report


def _no_columns_message(pivot: pd.DataFrame, scales: Sequence[str]) -> str:
    """Why the requested scales produced nothing, and what to do about it.

    Only reachable when ``raw`` was not requested, since a raw column is
    written for every property. Both remaining scales can come up empty: a
    dataset of nothing but already-logarithmic properties has no ``log``
    column to write, and one where no property varies has no ``z`` column.
    ``mmpdb index`` exits non-zero on a properties file with no properties, so
    this says what happened before the build gets that far.
    """
    reasons: list[str] = []
    if "log" in scales:
        reasons.append(
            "every property is already on a logarithmic scale, so a 'log' "
            "column would only duplicate 'raw'"
        )
    if "z" in scales:
        reasons.append(
            "no property has the spread needed to standardise it (each is "
            "measured on fewer than two compounds, or takes a single value)"
        )
    if not len(pivot.columns):
        reasons = ["no assay has a usable measurement to write"]

    return (
        f"Property scale(s) {sorted(scales)} produced no columns for the "
        f"{len(pivot.columns)} assay(s) in this build, so the properties file "
        f"would hold compound IDs and nothing else and 'mmpdb index' would "
        f"fail: " + "; ".join(reasons) + ". Include the raw scale "
        "(--property-scale raw, or MMPKG_PROPERTY_SCALES=[\"raw\"]) to index "
        "the ChEMBL values as they stand."
    )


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
