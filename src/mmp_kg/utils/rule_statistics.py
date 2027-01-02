"""Recompute mmpdb's rule-environment statistics from the deltas they describe.

``mmpdb index`` computes one ``rule_environment_statistics`` row per (rule
environment, property) from the paired differences of the measurements -- the
same differences :data:`mmp_kg.utils.mmpdb_utils.PAIR_DELTA_QUERY` exports as
``PROPERTY_DELTA`` relationships -- and
``mmp_kg.connectors.mmpdb_sql.QUERIES`` copies twelve of its columns onto
every ``MMP_RULE_ENVIRONMENT`` relationship. ``count`` and ``avg`` are checked
against those deltas by
:func:`mmp_kg.utils.mmpdb_utils.report_statistic_delta_agreement`. This module
checks the other ten, which are the ones an analyst filters and ranks on, and
it checks them the same way: neither side is derived from the other, so a
disagreement is a finding rather than something to reconcile.

Nothing here corrects or replaces a stored value. The recomputation exists to
be compared against, and :func:`report_statistic_distribution_agreement` logs
what it finds.

The definitions
===============

Read from ``mmpdblib.index_algorithm.compute_aggregate_values`` (mmpdb 3.1.6,
line 1537) and the helpers it calls. Each is restated here because a test has
to be able to pin it:

``std``
    The **sample** standard deviation: ``online_variance`` (line 1416) divides
    by ``n - 1``. Null where ``count`` is 1. A check written against the
    population form would be wrong and would look right on large ``count``.
``kurtosis``
    The **excess** form, ``(n * M4) / (M2 * M2) - 3`` (``online_kurtosis``,
    line 1433). Null where ``count`` is 2 or less, and null where the deltas
    have no spread at all, because ``online_kurtosis`` returns ``None`` when
    ``M2`` is nought.
``skewness``
    The sample skewness mmpdb's own comment names (line 1574):
    ``(sum((x - avg) ** 3) / n) / ((sum((x - avg) ** 2) / (n - 1)) ** 1.5)``,
    which mixes ``n`` in the numerator with ``n - 1`` in the denominator and so
    matches neither of scipy's two conventions. Null where ``count`` is 2 or
    less, and ``0.0`` where the third central moment is exactly nought --
    mmpdb's ``0/0 => 0.0`` branch. Where the deltas have no spread at all that
    branch is unreliable; see below.
``min``, ``q1``, ``median``, ``q3``, ``max``
    Taken from the **sorted** deltas. ``median`` is the middle value, or the
    mean of the two middle values at even ``count``. The quartiles follow
    "Method 3" of Wikipedia's *Quartile* article (``compute_quartiles``, line
    1478), which interpolates differently for each of the four parities of
    ``count`` modulo 4, so an off-by-one is plausible and invisible without a
    check at each parity.
``paired_t``
    ``(avg / std) * sqrt(n)`` for ``count > 1``, null below that. With a sample
    ``std`` that is the ordinary one-sample t statistic over the paired
    differences; the "paired" in the name refers to the matched pairs the
    deltas come from, there being no second sample.
``p_value``
    ``scipy.stats.t.sf(abs(paired_t), n - 1) * 2`` -- two-tailed, ``n - 1``
    degrees of freedom -- for ``count > 1``, null below that.

Two cases that are not measurements
===================================

**Perfect reproducibility.** Where ``count > 1`` and every pair moved by
exactly the same amount, ``std`` is nought, and mmpdb writes
``paired_t = 100000000`` -- :data:`SENTINEL_PAIRED_T`, a hard-coded ceiling its
source comments as a MySQL limitation -- and ``p_value = None``. The ceiling
**is not a measurement**: anything that ranks on ``paired_t``, or hands it to a
model as a feature, is corrupted by those rows, and ``WHERE p_value < 0.05``
excludes them.

It also stands for two different things. Where ``avg`` is non-nought the limit
of the t statistic is infinite and the row carries the most reproducible
evidence a transformation can give. Where ``avg`` is nought as well -- every
pair moved by exactly nothing -- ``avg / std`` is ``0 / 0``, undefined rather
than infinite, and the row is evidence of *no* change. mmpdb takes the branch
before dividing, so both get the same number. This module reproduces the
sentinel rather than smoothing it, so that the comparison is against what mmpdb
actually wrote.

**Skewness with no spread.** ``std`` and ``kurtosis`` come from mmpdb's
incremental ``online_variance`` and ``online_kurtosis``, whose running mean is
exact when every value is identical, so both report the no-spread case
faithfully -- nought and NULL. ``skewness`` does not: it is computed from
``avg = sum(values) / n``, which for a value such as ``-0.4`` is not the value
itself, so the third and second central moments are each a few parts in
``1e-16`` rather than nought and their ratio is whatever those round to.
Verified on mmpdb 3.1.6: three deltas of ``-0.4`` give ``skewness =
0.5443310539518174`` and three of ``0.1`` give ``-0.5443310539518174``, while
three of ``-0.5`` -- exactly representable -- give ``0.0``. The number is
noise, and which of the two a row carries depends only on whether the mean is
representable in binary. :func:`recompute` reports such a value as
unverifiable rather than pretending to predict it, and
:func:`compare` counts those rows separately.

It does so for **every** flat group of more than two deltas, not only those
where the recomputation itself produced a NaN. A recomputation over NumPy's
pairwise sum and mmpdb's over CPython's left-to-right sum round the mean
independently; the comparison must not depend on the two agreeing, even though
on the builds measured here they do.

**The ceiling in the other tail.** mmpdb clips a computed ``paired_t`` to the
same ceiling when it exceeds it, but only in the positive tail (line 1601): a
large negative t is stored unclipped. The recomputation mirrors that
asymmetry, because the point is to agree with the stored value.

**Deltas within rounding of identical.** ``std`` comes from mmpdb's
incremental ``online_variance``, which for deltas differing only in their last
bits can return exactly nought where a variance taken about the mean returns a
few parts in ``1e-33``. The two answers then take different branches -- the
sentinel and a NULL ``p_value`` against a t of order ``1e16`` and a ``p_value``
of order ``1e-16`` -- and neither is a property of the definition: at double
precision the data does not determine the answer. :func:`recompute` flags such
a group as :data:`ROUNDING_SPREAD` and :func:`compare` does not check its
spread statistics, which would otherwise raise a finding against every build
over data carrying repeated differences.

Direction
=========

mmp_kg reads ``rule_environment_statistics`` directly and never negates a
statistic, so the values on the graph are mmpdb's own, signed from the rule's
from-fragment to its to-fragment. mmpdb's own reverse-direction queries
(``mmpdblib/schema.py``, lines 694, 752 and 808) do not have that property; see
``docs/index.rst``, "What the rule statistics mean", for why that matters to
anyone reading a statistic through mmpdb's API rather than through this graph.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from mmp_kg.connectors.mmpdb_sql import SENTINEL_PAIRED_T as _SENTINEL_PAIRED_T

_logger = logging.getLogger(__name__)

#: The deltas each statistic was computed over, in mmpdb's own direction.
DELTA_QUERY = "get_rule_environment_deltas"

#: The stored statistics, keyed as the deltas are.
STATISTICS_QUERY = "get_rule_environment_statistics"

#: What identifies one statistic within a build.
KEY_COLUMNS = ("rule_environment_id", "property_name")

#: mmpdb's ceiling for ``paired_t``, written wherever ``std`` is nought, which
#: covers both an infinite limit and an undefined ``0 / 0`` -- a sentinel, not a
#: measurement. See the module docstring. Defined in
#: :mod:`mmp_kg.connectors.mmpdb_sql`, whose export query suppresses it, and
#: re-exported here because this module reproduces it: the comparison below is
#: against what mmpdb wrote, not against what the graph stores.
SENTINEL_PAIRED_T = _SENTINEL_PAIRED_T

#: The ten statistics this module checks. ``count`` and ``avg`` are checked by
#: :func:`mmp_kg.utils.mmpdb_utils.report_statistic_delta_agreement` instead,
#: and are recomputed here only because the others are defined in terms of them.
DISTRIBUTION_STATISTICS = (
    "std", "kurtosis", "skewness", "min", "q1", "median", "q3", "max",
    "paired_t", "p_value",
)

#: Every statistic :func:`recompute` returns beside :data:`KEY_COLUMNS`. It
#: also returns :data:`ZERO_SPREAD`, which is not a statistic.
RECOMPUTED_STATISTICS = ("count", "avg", *DISTRIBUTION_STATISTICS)

#: Whether every delta behind a statistic is identical, so the distribution has
#: no spread at all. mmpdb's ``std = 0`` branch stands for this case.
ZERO_SPREAD = "zero_spread"

#: Whether the deltas differ, but by no more than a few units in the last place
#: of their own magnitude, so which branch mmpdb took depends on its summation
#: order rather than on the data. See the module docstring.
ROUNDING_SPREAD = "rounding_spread"

#: How many units in the last place count as "within rounding" for
#: :data:`ROUNDING_SPREAD`. The observed cases span one or two ulps; a real
#: spread is many orders of magnitude wider, so the exact figure is not
#: delicate.
ROUNDING_ULPS = 8


def _empty_recomputation() -> pd.DataFrame:
    """The shape :func:`recompute` returns for a build with no deltas."""
    frame = pd.DataFrame({name: pd.Series(dtype="object") for name in KEY_COLUMNS})
    for name in RECOMPUTED_STATISTICS:
        frame[name] = pd.Series(dtype="int64" if name == "count" else "float64")
    for name in (ZERO_SPREAD, ROUNDING_SPREAD):
        frame[name] = pd.Series(dtype="bool")
    return frame


def _at(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """``values`` at ``index``, with the index clipped into range.

    Every parity of ``count`` contributes a candidate quartile and only one of
    them is selected, so the indices of the branches that do not apply are
    computed as well and may be out of range. Clipping keeps the gather legal;
    :func:`numpy.where` then discards the value.
    """
    return values[np.clip(index, 0, max(len(values) - 1, 0))]


def _median_at(values: np.ndarray, start: np.ndarray, length: np.ndarray) -> np.ndarray:
    """mmpdb's ``get_median`` over each run of sorted values.

    ``start`` is where the run begins in ``values`` and ``length`` how long it
    is, so the same helper serves the whole run and the two halves the even
    case takes its quartiles from.
    """
    half = length // 2
    upper = _at(values, start + half)
    lower = _at(values, start + half - 1)
    return np.where(length % 2 == 1, upper, (lower + upper) / 2.0)


def _quartiles(
    values: np.ndarray, start: np.ndarray, n: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mmpdb's ``compute_quartiles`` -- "Method 3" -- over each run.

    The four parities of ``n`` modulo 4 interpolate differently, which is the
    reason this is spelled out rather than taken from a percentile function:
    :func:`numpy.percentile` offers no method that matches.
    """
    median = _median_at(values, start, n)

    half = n // 2
    even_q1 = _median_at(values, start, half)
    even_q3 = _median_at(values, start + half, half)

    # n % 4 == 1: q1 interpolates either side of the lower quarter point.
    m1 = (n - 1) // 4
    odd1_q1 = 0.25 * _at(values, start + m1 - 1) + 0.75 * _at(values, start + m1)
    odd1_q3 = 0.75 * _at(values, start + 3 * m1) + 0.25 * _at(values, start + 3 * m1 + 1)

    # n % 4 == 3: the weights are the other way round.
    m3 = (n - 3) // 4
    odd3_q1 = 0.75 * _at(values, start + m3) + 0.25 * _at(values, start + m3 + 1)
    odd3_q3 = (
        0.25 * _at(values, start + 3 * m3 + 1) + 0.75 * _at(values, start + 3 * m3 + 2)
    )

    single = values[start]
    q1 = np.where(
        n == 1, single,
        np.where(n % 2 == 0, even_q1, np.where(n % 4 == 1, odd1_q1, odd3_q1)),
    )
    q3 = np.where(
        n == 1, single,
        np.where(n % 2 == 0, even_q3, np.where(n % 4 == 1, odd1_q3, odd3_q3)),
    )
    return q1, np.where(n == 1, single, median), q3


def recompute(deltas: pd.DataFrame) -> pd.DataFrame:
    """Compute mmpdb's twelve statistics from the deltas, per rule statistic.

    ``deltas`` carries :data:`KEY_COLUMNS` and a ``delta`` column, one row per
    matched pair that has a value on both sides, as
    :data:`DELTA_QUERY` returns them. The result is one row per key, carrying
    :data:`RECOMPUTED_STATISTICS`, with ``None`` exactly where mmpdb writes
    NULL.

    The definitions are mmpdb's, restated in this module's docstring. They are
    written out here rather than taken from
    ``mmpdblib.index_algorithm.compute_aggregate_values`` so that a comparison
    against the stored value is a comparison against the *definition*: calling
    mmpdb's own function would agree with a database mmpdb built whatever that
    function did, and a change to it -- population variance in place of sample
    variance, say -- would pass unnoticed.
    """
    if deltas is None or deltas.empty:
        return _empty_recomputation()

    frame = deltas.sort_values([*KEY_COLUMNS, "delta"], kind="stable")
    values = frame["delta"].to_numpy(dtype="float64")
    keys = frame[list(KEY_COLUMNS)]
    # The runs of equal keys, in the order they appear, which is the order the
    # sort above put them in.
    sizes = keys.groupby(list(KEY_COLUMNS), sort=False).size()
    n = sizes.to_numpy(dtype="int64")
    start = np.concatenate(([0], np.cumsum(n)[:-1])).astype("int64")

    total = np.add.reduceat(values, start)
    avg = total / n

    centred = values - np.repeat(avg, n)
    m2 = np.add.reduceat(centred**2, start)
    m3 = np.add.reduceat(centred**3, start)
    m4 = np.add.reduceat(centred**4, start)

    lowest = values[start]
    highest = values[start + n - 1]
    # Every delta identical. mmpdb's ``std == 0.0`` branch stands for exactly
    # this case, and reading it off the values rather than off a recomputed
    # variance keeps the branch from turning on a rounding artefact: summing
    # three copies of 0.1 and dividing by three does not return 0.1, so a
    # variance computed from the mean can be 1e-17 where mmpdb's is nought.
    flat = (n > 1) & (lowest == highest)
    spread = (n > 1) & ~flat
    # Differing only in their last bits, where mmpdb's incremental variance may
    # or may not underflow to nought and the branch it takes is not a property
    # of the data. Flagged for :func:`compare`, not treated as no spread: the
    # recomputation still reports what the definition gives.
    scale = np.maximum(np.abs(lowest), np.abs(highest))
    rounding = spread & (
        (highest - lowest) <= ROUNDING_ULPS * np.finfo("float64").eps * scale
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        std = np.where(spread, np.sqrt(m2 / np.maximum(n - 1, 1)), np.nan)
        std = np.where(flat, 0.0, std)

        kurtosis = np.where(
            (n > 2) & spread, n * m4 / np.where(m2 == 0, np.nan, m2 * m2) - 3, np.nan
        )

        skew_top = m3 / n
        skew_bottom = (m2 / np.maximum(n - 1, 1)) ** 1.5
        skewness = np.where(
            n > 2,
            np.where(skew_top == 0, 0.0, skew_top / np.where(spread, skew_bottom, np.nan)),
            np.nan,
        )

        paired_t = np.where(flat, SENTINEL_PAIRED_T, np.nan)
        paired_t = np.where(spread, (avg / std) * np.sqrt(n), paired_t)
        # Only the positive tail, as mmpdb clips it (index_algorithm.py:1601).
        paired_t = np.where(paired_t > SENTINEL_PAIRED_T, SENTINEL_PAIRED_T, paired_t)

    p_value = np.full(len(n), np.nan)
    if spread.any():
        from scipy import stats

        p_value[spread] = stats.t.sf(np.abs(paired_t[spread]), n[spread] - 1) * 2

    q1, median, q3 = _quartiles(values, start, n)

    out = sizes.index.to_frame(index=False)
    out["count"] = n
    out["avg"] = avg
    out["std"] = std
    out["kurtosis"] = kurtosis
    out["skewness"] = skewness
    out["min"] = lowest
    out["q1"] = q1
    out["median"] = median
    out["q3"] = q3
    out["max"] = highest
    out["paired_t"] = paired_t
    out["p_value"] = p_value
    out[ZERO_SPREAD] = flat
    out[ROUNDING_SPREAD] = rounding
    return out


def _mismatch(
    stored: pd.Series, expected: pd.Series, rel_tol: float
) -> tuple[pd.Series, pd.Series]:
    """Which rows disagree, and by how much.

    A null is a value: mmpdb writes NULL for a statistic it did not compute, so
    a number where a null belongs, or a null where a number belongs, is a
    disagreement rather than a row to skip. The tolerance is the one
    :func:`mmp_kg.utils.mmpdb_utils.report_statistic_delta_agreement` uses --
    relative, with an absolute floor of ``rel_tol`` -- so that a statistic
    whose true value is nought is not compared against a relative tolerance of
    nought.
    """
    stored_values = pd.to_numeric(stored, errors="coerce")
    expected_values = pd.to_numeric(expected, errors="coerce")
    both_null = stored_values.isna() & expected_values.isna()
    one_null = stored_values.isna() ^ expected_values.isna()
    difference = (stored_values - expected_values).abs()
    tolerance = expected_values.abs().clip(lower=1.0) * rel_tol
    differs = (difference > tolerance).fillna(False) | one_null
    return differs & ~both_null, difference.fillna(0.0)


def compare(
    stored: pd.DataFrame, expected: pd.DataFrame, rel_tol: float = 1e-9
) -> dict:
    """Compare stored statistics against :func:`recompute`'s output.

    Returns the counts per statistic, the number of statistics disagreeing in
    at least one of them, and the largest absolute difference seen with the
    statistic and key it came from. ``missing`` counts statistics rows with no
    deltas at all, which is a different fault from a value that differs, and
    ``unverifiable`` counts the ``skewness`` values no recomputation can
    predict -- the no-spread case the module docstring sets out. Those are
    excluded from the comparison rather than counted as agreeing: an
    unpredictable value has not been checked.

    ``duplicated`` counts statistics rows sharing a key with an earlier one.
    mmpdb's own schema has a unique index over that pair, so a non-zero count
    means the table is not the one this function assumes and the comparison
    says less than it appears to. It is counted and reported rather than
    raised, because this function is called from an export and must not stop
    one.
    """
    result = {
        "statistics": len(stored),
        "disagreeing": 0,
        "missing": 0,
        "duplicated": 0,
        "unverifiable": 0,
        "by_statistic": {name: 0 for name in DISTRIBUTION_STATISTICS},
        "max_difference": 0.0,
        "worst": None,
    }
    if stored.empty:
        return result

    # ``many_to_one`` and not ``one_to_one``: ``recompute`` groups the deltas,
    # so the right-hand side is one row per key by construction, but the
    # left-hand side comes from the database and a duplicated key there must be
    # reported rather than raised. See the docstring.
    result["duplicated"] = int(stored.duplicated(list(KEY_COLUMNS)).sum())
    merged = stored.merge(
        expected, on=list(KEY_COLUMNS), how="left", suffixes=("", "_expected"),
        validate="many_to_one",
    )
    result["missing"] = int(merged["count_expected"].isna().sum())
    present = merged[merged["count_expected"].notna()]

    # Two kinds of row whose stored value the definition does not determine at
    # double precision, both set out in the module docstring. Their statistics
    # are left unchecked and counted, rather than counted as agreeing.
    #
    #   * ``rounding``: the deltas differ only in their last bits, so whether
    #     mmpdb's incremental variance underflowed to nought decides which
    #     branch it took. Every statistic that depends on the spread is
    #     affected.
    #   * ``noise``: no spread at all, and ``skewness`` is then the ratio of
    #     two rounding errors. The other statistics are exact in this case.
    #
    # ``noise`` deliberately does not ask what the recomputation returned.
    # Whether it returns a number or a NaN for a flat group turns on whether
    # NumPy's pairwise sum of identical values divides exactly by their count,
    # and mmpdb's stored value turns on whether CPython's left-to-right sum
    # does. Those are two independent roundings: the pair happens to agree on
    # every flat group tried here, but nothing makes them agree, and a
    # comparison resting on that coincidence would one day report a rounding
    # artefact as a finding. A flat group's skewness is not determined by the
    # definition at double precision, whatever either side computed.
    rounding = present[ROUNDING_SPREAD].fillna(False)
    noise = present[ZERO_SPREAD].fillna(False) & (present["count"] > 2)
    unchecked = {
        name: rounding | noise if name == "skewness" else rounding
        for name in ("std", "kurtosis", "skewness", "paired_t", "p_value")
    }
    result["unverifiable"] = int((rounding | noise).sum())

    differs = pd.Series(False, index=present.index)
    for name in DISTRIBUTION_STATISTICS:
        column, difference = _mismatch(
            present[name], present[f"{name}_expected"], rel_tol
        )
        if name in unchecked:
            column &= ~unchecked[name]
            difference = difference.where(~unchecked[name], 0.0)
        result["by_statistic"][name] = int(column.sum())
        differs |= column
        if len(difference) and difference.max() > result["max_difference"]:
            worst = difference.idxmax()
            result["max_difference"] = float(difference.max())
            result["worst"] = {
                "statistic": name,
                **{key: present.loc[worst, key] for key in KEY_COLUMNS},
                "stored": present.loc[worst, name],
                "expected": present.loc[worst, f"{name}_expected"],
            }
    result["disagreeing"] = int(differs.sum()) + result["missing"]
    return result


def _unverifiable_note(result: dict) -> str:
    """What to add about the values that were not checked.

    Reported in the same line rather than left out, because "all of them
    match" and "all of them match except the ones nobody can check" are
    different statements -- which is also why
    :func:`report_statistic_distribution_agreement` does not open with "all N
    match" when this note has anything to say.
    """
    duplicated = ""
    if result["duplicated"]:
        duplicated = (
            f" {result['duplicated']} statistics rows share a key with an earlier "
            "one, which mmpdb's own unique index forbids, so the counts above "
            "describe a table this check does not model."
        )
    if not result["unverifiable"]:
        return duplicated
    return duplicated + (
        f" {result['unverifiable']} carry a value the definition does not determine at "
        "double precision -- deltas identical or within rounding of identical, where "
        "mmpdb's incremental variance decides the branch -- and those statistics were "
        "not checked; see mmp_kg.utils.rule_statistics."
    )


def report_statistic_distribution_agreement(mmpdb, rel_tol: float = 1e-9) -> dict:
    """Check every stored statistic against the deltas it was computed over.

    The counterpart of
    :func:`mmp_kg.utils.mmpdb_utils.report_statistic_delta_agreement`, which
    checks ``count`` and ``avg``, for the ten statistics in
    :data:`DISTRIBUTION_STATISTICS`. ``paired_t`` and ``p_value`` are the two
    an analyst filters on and nothing checked them before.

    Returns :func:`compare`'s counts, and never raises: a disagreement is
    reported, not acted on. Nothing recomputed here is written to the graph.
    """
    result = compare(pd.DataFrame(), _empty_recomputation(), rel_tol)
    for stored, deltas in mmpdb.statistic_groups(STATISTICS_QUERY, DELTA_QUERY):
        part = compare(stored, recompute(deltas), rel_tol)
        for key in ("statistics", "disagreeing", "missing", "duplicated", "unverifiable"):
            result[key] += part[key]
        for name, count in part["by_statistic"].items():
            result["by_statistic"][name] += count
        if part["max_difference"] > result["max_difference"]:
            result["max_difference"] = part["max_difference"]
            result["worst"] = part["worst"]
    if not result["statistics"]:
        _logger.info("Rule statistics: no statistics to check against the deltas")
        return result

    if result["disagreeing"] or result["duplicated"]:
        detail = ", ".join(
            f"{name} {count}"
            for name, count in result["by_statistic"].items()
            if count
        )
        _logger.warning(
            "Rule statistics: %d of %d do not match the deltas they were computed "
            "over (%s%s%d have no deltas at all; largest difference %g). mmpdb "
            "computed these from the same measurements the deltas come from, so "
            "this is a finding and not a rounding artefact.%s",
            result["disagreeing"], result["statistics"],
            f"{detail}; " if detail else "",
            "" if detail else "no statistic differs in value; ",
            result["missing"], result["max_difference"],
            _unverifiable_note(result),
        )
    elif result["unverifiable"]:
        # Not "all N match": some of those N were checked only in part, and a
        # headline that counts them as matching contradicts the note that
        # follows it. Say what was checked and what was skipped, in that order.
        _logger.info(
            "Rule statistics: no disagreement among the values checked -- %d of "
            "%d rows checked in full and %d only in part -- std, kurtosis, "
            "skewness, the quartiles, paired_t and p_value recomputed from "
            "mmpdb's definitions to within %g relative (largest difference %g).%s",
            result["statistics"] - result["unverifiable"], result["statistics"],
            result["unverifiable"], rel_tol, result["max_difference"],
            _unverifiable_note(result),
        )
    else:
        _logger.info(
            "Rule statistics: all %d match the deltas they were computed over "
            "-- std, kurtosis, skewness, the quartiles, paired_t and p_value "
            "recomputed from mmpdb's definitions to within %g relative "
            "(largest difference %g).%s",
            result["statistics"], rel_tol, result["max_difference"],
            _unverifiable_note(result),
        )
    return result
