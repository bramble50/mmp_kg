"""The numerical correctness of the rule statistics mmp_kg copies from mmpdb.

``MMP_RULE_ENVIRONMENT`` carries twelve numbers out of mmpdb's
``rule_environment_statistics``, and ``paired_t`` and ``p_value`` are the two
an analyst filters and ranks on. These tests check each of them against
mmpdb's own definitions -- restated in :mod:`mmp_kg.utils.rule_statistics` and
confirmed against the installed mmpdb below -- recomputed from the deltas the
same build holds.

Three kinds of check, and they answer different questions:

* The **definitions** are pinned against the installed
  ``mmpdblib.index_algorithm``, so that a later mmpdb computing something else
  fails here rather than silently changing what the graph means. ``std`` is the
  case the brief names: a check written against the population form would look
  right on large ``count``.
* The **values** are checked on a **real build** -- a database ``mmpdb index``
  computed for itself from real structures -- rather than on rows written into
  a fixture, because a fixture proves only that the comparison runs.
* Two stored values are **not measurements** and are pinned as the documented
  behaviour they are: the ``paired_t`` sentinel where a transformation is
  perfectly reproducible, and the ``skewness`` of a group with no spread.

Nothing here changes a stored value. Where a statistic is right, that is said
once.
"""

from __future__ import annotations

import logging
import math
import os

import numpy as np
import pandas as pd
import pytest

from mmp_kg.connectors import get_dbase
from mmp_kg.connectors.mmpdb_sql import QUERIES
from mmp_kg.settings import Settings
from mmp_kg.utils import censored_edges, mmpdb_utils, neo4j_loader, rule_statistics

# --------------------------------------------------------------- the build
#
# A congeneric set over six scaffolds and eight substituents, built by
# ``mmpdb index`` itself. The substituent increments are exact multiples of
# 0.25, so an additive property gives deltas that are bitwise identical across
# scaffolds -- which is how a real build acquires the ``std = 0`` rows this
# file has to pin, rather than having them written in. The second property is
# deliberately non-additive, so the same transformations also carry a real
# spread, and is measured on four of the six scaffolds so that ``count`` takes
# both parities.

_SCAFFOLDS = {
    "A": "c1ccccc1C(=O)Nc1ccc({X})cc1",
    "B": "c1ccccc1S(=O)(=O)Nc1ccc({X})cc1",
    "C": "Clc1ccccc1C(=O)Nc1ccc({X})cc1",
    "D": "COc1ccccc1C(=O)Nc1ccc({X})cc1",
    "E": "Fc1ccccc1C(=O)Nc1ccc({X})cc1",
    "F": "c1ccncc1C(=O)Nc1ccc({X})cc1",
}
_SUBSTITUENTS = {"H": 0.0, "C": 0.5, "F": 0.25, "Cl": 0.75, "Br": 1.0,
                 "OC": -0.25, "C#N": -0.5, "CC": 1.25}
_BASE = {"A": 2.0, "B": 1.0, "C": 2.5, "D": 2.25, "E": 1.75, "F": 1.5}
_SOLUBILITY_SCAFFOLDS = ("A", "B", "C", "D")
_SOLUBILITY_FACTOR = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 0.5}


def _assay_rows(scaffolds, assay_id: int, measure: str) -> list[dict]:
    """ChEMBL-shaped rows for an additive property over ``scaffolds``."""
    return [
        {
            "molregno": f"{scaffold}{substituent}",
            "canonical_smiles": template.format(X=substituent),
            "standard_value": _BASE[scaffold] + increment,
            "standard_relation": "=",
            "standard_units": "none",
            "standard_type": measure,
            "assay_id": assay_id,
            "assay_organism": None,
            "assay_concat": f"{assay_id} {measure} none none",
        }
        for scaffold, template in scaffolds.items()
        for substituent, increment in _SUBSTITUENTS.items()
    ]


def _solubility_rows() -> list[dict]:
    """A non-additive second property, so the rules also have a real spread."""
    return [
        {
            "molregno": f"{scaffold}{substituent}",
            "canonical_smiles": _SCAFFOLDS[scaffold].format(X=substituent),
            "standard_value": 50.0 + 7.0 * _SOLUBILITY_FACTOR[scaffold] * increment,
            "standard_relation": "=",
            "standard_units": "none",
            "standard_type": "SOL",
            "assay_id": 2,
            "assay_organism": None,
            "assay_concat": "2 SOL none none",
        }
        for scaffold in _SOLUBILITY_SCAFFOLDS
        for substituent, increment in _SUBSTITUENTS.items()
        # One substituent left unmeasured, so some counts come out odd.
        if substituent != "Br"
    ]


def _build(assay_data: pd.DataFrame, directory) -> object:
    settings = Settings(temp_dir=directory, cpu_cores=1)
    fragdb = mmpdb_utils.run_smiles_fragment(assay_data, settings)
    return mmpdb_utils.run_mmpdb_index(assay_data, settings, fragdb_file=fragdb)


@pytest.fixture(scope="session")
def statistics_assay_data() -> pd.DataFrame:
    return pd.DataFrame(_assay_rows(_SCAFFOLDS, 1, "logD") + _solubility_rows())


@pytest.fixture(scope="session")
def statistics_mmpdb(tmp_path_factory, statistics_assay_data):
    """A real mmpdb, built once, whose statistics mmpdb computed for itself."""
    return _build(statistics_assay_data, tmp_path_factory.mktemp("statistics"))


@pytest.fixture(scope="session")
def stored_statistics(statistics_mmpdb) -> pd.DataFrame:
    db = get_dbase("mmpdb", db_path=statistics_mmpdb)
    return db.make_query(rule_statistics.STATISTICS_QUERY)


@pytest.fixture(scope="session")
def build_deltas(statistics_mmpdb) -> pd.DataFrame:
    db = get_dbase("mmpdb", db_path=statistics_mmpdb)
    return db.make_query(rule_statistics.DELTA_QUERY)


@pytest.fixture(scope="session")
def delta_lists(build_deltas) -> dict[tuple, list[float]]:
    """The deltas behind each statistic, keyed as the statistics are."""
    return {
        key: sorted(group["delta"].tolist())
        for key, group in build_deltas.groupby(list(rule_statistics.KEY_COLUMNS))
    }


def _rows(frame: pd.DataFrame, mask) -> pd.DataFrame:
    selected = frame[mask]
    assert not selected.empty, "the build exercises no row of this shape"
    return selected


def _has_a_real_spread(values: list[float]) -> bool:
    """Whether the deltas differ by more than the last few bits of their size.

    Some of this build's rule environments collect deltas that differ only in
    their final bit -- a z-scaled property where the same difference is
    computed from different measurements. ``std``, ``kurtosis``, ``skewness``,
    ``paired_t`` and ``p_value`` are then ratios of rounding errors: mmpdb's
    incremental helpers and a recomputation about the mean give different
    answers, and neither is wrong. Those rows carry no information about the
    formulae, so the checks below take rows with a real spread; the no-spread
    behaviour is pinned separately, where it is the subject.

    The threshold is 1e-12 relative: four orders of magnitude above the
    observed rounding cases and many below any real difference in a
    measurement.
    """
    scale = max(abs(values[0]), abs(values[-1]), 1e-12)
    return (values[-1] - values[0]) > 1e-12 * scale


@pytest.fixture(scope="session")
def spread_statistics(stored_statistics, delta_lists) -> pd.DataFrame:
    """The statistics with two flags describing the deltas behind each.

    ``real_spread`` says the deltas differ by more than their last few bits;
    ``identical_deltas`` says they do not differ at all. The rows that are
    neither are the ones mmpdb's incremental variance cannot settle, and they
    are a finding of their own.
    """
    frame = stored_statistics.copy()
    values = [
        delta_lists[(row.rule_environment_id, row.property_name)]
        for row in frame.itertuples()
    ]
    frame["real_spread"] = [_has_a_real_spread(group) for group in values]
    frame["identical_deltas"] = [len(set(group)) == 1 for group in values]
    assert frame["real_spread"].sum() > 300
    return frame


# ------------------------------------------------- the build's own coverage
def test_the_build_exercises_every_shape_the_rest_of_this_file_pins(
    stored_statistics
):
    """A guard, so none of the checks below can pass vacuously.

    Each of them selects rows of a given shape; if the build stopped producing
    one, the check would assert over an empty frame and pass. ``_rows`` refuses
    an empty selection, and this states the shapes in one place with the
    figures this build gives.
    """
    counts = stored_statistics["count"]
    assert len(stored_statistics) > 1_000
    assert (counts == 1).sum() > 100                       # the null case
    assert (counts % 2 == 0).sum() > 100                   # even quartiles
    assert ((counts % 4 == 1) & (counts > 1)).sum() > 10   # Method 3, n = 4m+1
    assert (counts % 4 == 3).sum() > 10                    # Method 3, n = 4m+3
    assert ((counts > 2) & (stored_statistics["std"] > 0)).sum() > 100
    flat = stored_statistics[(counts > 1) & (stored_statistics["std"] == 0)]
    assert len(flat) > 100                                 # perfect reproducibility
    assert (flat["avg"] < 0).sum() > 10                    # and in both directions
    # mmpdb never writes a nought count: ``compute_aggregate_values`` asserts
    # ``n > 0`` and ``MMPWriter.end`` only calls it for a non-empty value list.
    # A ``count = 0`` relationship is mmp_kg's own marker for a transformation
    # censoring left with no usable pair; see ``mmp_kg.utils.censored_edges``.
    assert (counts == 0).sum() == 0


# ------------------------------------------------------- pinned definitions
#
# Confirmed against the installed mmpdb rather than taken on trust, as the
# brief asks: the version may move, and these tests are what would say so.

def test_mmpdbs_own_definitions_are_the_ones_this_repository_assumes():
    """The five definitions the graph's numbers rest on, pinned at the source.

    ``compute_aggregate_values`` is mmpdb's own entry point, so this is a
    statement about the installed library, not about mmp_kg. A later mmpdb
    computing a population standard deviation, a one-tailed p-value or a
    non-excess kurtosis would fail here -- which is the point, because the
    graph would otherwise keep the column names and change their meaning.
    """
    from mmpdblib import index_algorithm

    values = [2.0, 1.0, 3.0, 6.0]
    got = dict(zip(index_algorithm.aggregate_value_names,
                   index_algorithm.compute_aggregate_values(list(values)),
                   strict=True))

    n, avg = 4, 3.0
    assert got["count"] == n
    assert got["avg"] == avg
    # Sample, not population: sqrt(14/3) against sqrt(14/4).
    sample = math.sqrt(sum((v - avg) ** 2 for v in values) / (n - 1))
    population = math.sqrt(sum((v - avg) ** 2 for v in values) / n)
    assert got["std"] == pytest.approx(sample)
    assert got["std"] != pytest.approx(population)
    # The one-sample t over the paired differences, and the two-tailed p-value
    # on n - 1 degrees of freedom.
    from scipy import stats

    assert got["paired_t"] == pytest.approx((avg / sample) * math.sqrt(n))
    assert got["p_value"] == pytest.approx(
        stats.t.sf(abs(got["paired_t"]), n - 1) * 2
    )
    assert got["p_value"] != pytest.approx(stats.t.sf(abs(got["paired_t"]), n) * 2)
    assert got["p_value"] != pytest.approx(stats.t.sf(abs(got["paired_t"]), n - 1))
    # Excess kurtosis: the non-excess form is 3 larger.
    assert got["kurtosis"] == pytest.approx(-1.0)
    # The sample skewness mmpdb's comment names, which is neither of scipy's.
    m2 = sum((v - avg) ** 2 for v in values)
    assert got["skewness"] == pytest.approx(
        (sum((v - avg) ** 3 for v in values) / n) / ((m2 / (n - 1)) ** 1.5)
    )
    assert got["skewness"] == pytest.approx(0.446, abs=5e-4)   # mmpdb's own figure
    assert got["skewness"] != pytest.approx(float(stats.skew(values)))
    assert got["skewness"] != pytest.approx(float(stats.skew(values, bias=False)))


def test_the_sentinel_is_mmpdbs_own_ceiling():
    """``paired_t = 100000000`` is a hard-coded ceiling, and nothing else.

    Read from ``compute_aggregate_values``: wherever ``std`` is nought mmpdb
    writes this number because "MySQL doesn't handle infinity", whether the t
    statistic's limit is infinite or ``avg`` is nought too and the quantity is
    an undefined ``0 / 0``. It is a sentinel, not a measurement, and mmp_kg
    stores it as it finds it.
    """
    from mmpdblib import index_algorithm

    got = dict(zip(index_algorithm.aggregate_value_names,
                   index_algorithm.compute_aggregate_values([-0.5, -0.5, -0.5]),
                   strict=True))
    assert got["std"] == 0.0
    assert got["paired_t"] == rule_statistics.SENTINEL_PAIRED_T == 100_000_000.0
    assert got["p_value"] is None
    # Even though the mean is negative: the ceiling carries no sign.
    assert got["avg"] < 0 < got["paired_t"]


def test_mmpdbs_quartiles_are_method_three_at_every_parity():
    """Sorted first, and interpolated differently for each parity of n mod 4.

    Pinned against mmpdb's own ``compute_quartiles`` and against the values
    Wikipedia's "Method 3" gives, because the alternative a reader would reach
    for -- a linear percentile -- disagrees, so an off-by-one or a change of
    method is invisible without this.
    """
    from mmpdblib.index_algorithm import compute_quartiles

    # mmpdb's own cases, recomputed here rather than imported.
    assert compute_quartiles([3, 4]) == (3, 3.5, 4)
    assert compute_quartiles([3, 4, 5]) == (3.25, 4, 4.75)
    assert compute_quartiles([2, 4, 6, 8, 10, 12, 14]) == (4.5, 8.0, 11.5)
    # A linear percentile is a different answer, at three of the four parities.
    for values in ([3, 4, 5], [2, 4, 6, 8, 10, 12, 14], [1, 2, 3, 4, 5]):
        q1, _, q3 = compute_quartiles(values)
        linear = np.percentile(values, [25, 75])
        assert (q1, q3) != (pytest.approx(linear[0]), pytest.approx(linear[1]))


def test_the_recomputation_agrees_with_mmpdbs_own_implementation():
    """:func:`mmp_kg.utils.rule_statistics.recompute` against mmpdb's code.

    The recomputation is written from the definitions rather than calling
    ``compute_aggregate_values``, so that a comparison against a stored value
    is a comparison against the definition. This is what keeps the two in step:
    every parity of ``count`` from 1 to 16, a flat group, a two-value group and
    a group whose t exceeds mmpdb's ceiling.
    """
    from mmpdblib.index_algorithm import aggregate_value_names, compute_aggregate_values

    rng = np.random.default_rng(20261229)
    cases = {
        f"n{n}": [round(float(v), 3) for v in rng.uniform(-5, 5, n)]
        for n in range(1, 17)
    }
    cases |= {
        "flat_exact": [-0.5] * 5,      # mean exactly representable
        "flat_pair": [1.25, 1.25],
        "two": [0.5, 2.5],
        "above_the_ceiling": [1e9, 1e9 + 1e-6],
        "ties": [1.0, 1.0, 2.0, 2.0, 2.0],
    }
    deltas = pd.DataFrame([
        {"rule_environment_id": key, "property_name": "p", "delta": value}
        for key, values in cases.items() for value in values
    ])

    got = rule_statistics.recompute(deltas).set_index("rule_environment_id")
    assert len(got) == len(cases)
    for key, values in cases.items():
        theirs = dict(zip(aggregate_value_names,
                          compute_aggregate_values(list(values)), strict=True))
        for name in aggregate_value_names:
            mine = got.loc[key, name]
            if theirs[name] is None:
                assert pd.isna(mine), (key, name, mine)
            else:
                assert mine == pytest.approx(theirs[name], rel=1e-9, abs=1e-12), (
                    key, name
                )


# ------------------------------------------------- the statistics themselves
def test_every_statistic_matches_the_deltas_on_a_real_build(
    stored_statistics, build_deltas
):
    """The whole table, against the deltas mmpdb computed it from.

    Neither side is derived from the other: mmpdb computed the statistics
    during indexing from its own in-memory value lists, and the deltas are read
    back out of ``pair`` and ``compound_property``. So agreement is evidence,
    and the single number this reports is the one the acceptance criteria ask
    for.
    """
    result = rule_statistics.compare(
        stored_statistics, rule_statistics.recompute(build_deltas)
    )
    assert result["statistics"] == len(stored_statistics) > 1_000
    assert result["missing"] == 0
    assert result["disagreeing"] == 0, result["worst"]
    assert result["by_statistic"] == {
        name: 0 for name in rule_statistics.DISTRIBUTION_STATISTICS
    }
    # And the comparison is not vacuous: the rows excluded as unpredictable --
    # deltas identical, or differing only in their last bits -- leave the great
    # majority of the table checked. This build is richer in them than a ChEMBL
    # one, its properties being exactly additive by construction.
    assert result["statistics"] - result["unverifiable"] > 2_000


def test_paired_t_is_the_one_sample_t_over_the_deltas(spread_statistics, delta_lists):
    """``(avg / std) * sqrt(n)``, recomputed delta by delta.

    Spelled out here as well as in the whole-table check above, because
    ``paired_t`` is one of the two numbers an analyst ranks on and its formula
    is the thing to pin. The plausible wrong forms -- dropping the square root,
    or dividing by the standard error of a two-sample test -- are rejected
    explicitly.
    """
    rows = _rows(spread_statistics,
                 (spread_statistics["count"] > 1) & spread_statistics["real_spread"])
    unlike_the_wrong_forms = 0
    for _, row in rows.head(400).iterrows():
        values = delta_lists[(row["rule_environment_id"], row["property_name"])]
        n = len(values)
        assert n == row["count"]
        avg = sum(values) / n
        std = math.sqrt(sum((v - avg) ** 2 for v in values) / (n - 1))
        expected = (avg / std) * math.sqrt(n)
        if abs(expected) < rule_statistics.SENTINEL_PAIRED_T:
            assert row["paired_t"] == pytest.approx(expected, rel=1e-9)
            if abs(expected - avg / std) > 1e-6 * abs(expected):
                unlike_the_wrong_forms += 1
    assert unlike_the_wrong_forms > 300


def test_p_value_is_two_tailed_on_n_minus_one_degrees_of_freedom(
    spread_statistics,
):
    """``scipy.stats.t.sf(abs(t), n - 1) * 2``, on the real build.

    The one-tailed value and the ``n``-degrees-of-freedom value are both
    rejected, because either would pass a check that only tested "small where t
    is large".
    """
    from scipy import stats

    rows = _rows(
        spread_statistics,
        (spread_statistics["count"] > 2)
        & spread_statistics["real_spread"]
        & (spread_statistics["p_value"] > 1e-6),
    )
    rejected_one_tailed = 0
    for _, row in rows.head(400).iterrows():
        n = int(row["count"])
        t = float(row["paired_t"])
        assert row["p_value"] == pytest.approx(stats.t.sf(abs(t), n - 1) * 2, rel=1e-9)
        one_tailed = stats.t.sf(abs(t), n - 1)
        wrong_degrees = stats.t.sf(abs(t), n) * 2
        if abs(row["p_value"] - one_tailed) > 1e-9:
            rejected_one_tailed += 1
        assert row["p_value"] != pytest.approx(wrong_degrees, rel=1e-9)
    assert rejected_one_tailed > 300


def test_std_is_the_sample_standard_deviation(spread_statistics, delta_lists):
    """``n - 1`` in the denominator, pinned on rows where it is visible.

    The population form differs by sqrt(n/(n-1)), which at ``count = 20`` is
    2.6% -- small enough to look like a rounding difference and large enough to
    move a t statistic across a significance threshold. The check therefore
    asserts the sample form *and* that the population form is excluded, on rows
    with a small ``count`` where the two are furthest apart.
    """
    rows = _rows(
        spread_statistics,
        spread_statistics["count"].between(2, 8) & spread_statistics["real_spread"],
    )
    rejected_population = 0
    for _, row in rows.head(400).iterrows():
        values = delta_lists[(row["rule_environment_id"], row["property_name"])]
        n = len(values)
        avg = sum(values) / n
        squares = sum((v - avg) ** 2 for v in values)
        assert row["std"] == pytest.approx(math.sqrt(squares / (n - 1)), rel=1e-9)
        if row["std"] != pytest.approx(math.sqrt(squares / n), rel=1e-6):
            rejected_population += 1
    assert rejected_population > 300


def test_the_quartiles_and_extremes_come_from_the_sorted_deltas(
    stored_statistics, delta_lists
):
    """``min``, ``q1``, ``median``, ``q3`` and ``max`` at every parity.

    mmpdb sorts before taking quartiles and interpolates by ``count`` modulo 4,
    so each parity is checked on real rows and each is required to be present.
    """
    from mmpdblib.index_algorithm import compute_quartiles

    parities = {
        "even": stored_statistics["count"] % 2 == 0,
        "4m+1": (stored_statistics["count"] % 4 == 1) & (stored_statistics["count"] > 1),
        "4m+3": stored_statistics["count"] % 4 == 3,
    }
    for label, mask in parities.items():
        for _, row in _rows(stored_statistics, mask).head(200).iterrows():
            values = delta_lists[(row["rule_environment_id"], row["property_name"])]
            q1, median, q3 = compute_quartiles(values)
            assert row["min"] == pytest.approx(values[0]), label
            assert row["max"] == pytest.approx(values[-1]), label
            assert row["q1"] == pytest.approx(q1, rel=1e-12), label
            assert row["median"] == pytest.approx(median, rel=1e-12), label
            assert row["q3"] == pytest.approx(q3, rel=1e-12), label
            assert row["min"] <= row["q1"] <= row["median"] <= row["q3"] <= row["max"]


def test_kurtosis_is_the_excess_form_and_skewness_the_sample_form(
    spread_statistics, delta_lists
):
    """The two higher moments, on rows with more than two deltas and a spread.

    Both are pinned against the alternative a reader would assume: the
    non-excess kurtosis, which is 3 larger, and scipy's two skewness
    conventions, neither of which is mmpdb's mixture of ``n`` and ``n - 1``.
    """
    from scipy import stats

    rows = _rows(
        spread_statistics,
        (spread_statistics["count"] > 2) & spread_statistics["real_spread"],
    )
    unlike_scipy = 0
    for _, row in rows.head(300).iterrows():
        values = delta_lists[(row["rule_environment_id"], row["property_name"])]
        n = len(values)
        avg = sum(values) / n
        m2 = sum((v - avg) ** 2 for v in values)
        m3 = sum((v - avg) ** 3 for v in values)
        m4 = sum((v - avg) ** 4 for v in values)
        assert row["kurtosis"] == pytest.approx(n * m4 / (m2 * m2) - 3, rel=1e-8)
        assert row["skewness"] == pytest.approx(
            (m3 / n) / ((m2 / (n - 1)) ** 1.5), rel=1e-8
        )
        if abs(row["skewness"] - float(stats.skew(values))) > 1e-6:
            unlike_scipy += 1
    assert unlike_scipy > 200


# ------------------------------------------- the values that are not numbers
def test_perfect_reproducibility_stores_a_sentinel_t_and_a_null_p_value(
    stored_statistics, delta_lists
):
    """``count > 1`` with ``std = 0``: ``paired_t = 100000000``, ``p_value`` NULL.

    This is mmpdb's documented behaviour and it is asserted as such, not as a
    measurement. Every pair moved by exactly the same amount, so ``avg / std``
    has no value -- an infinite limit where ``avg`` is non-nought, an undefined
    ``0 / 0`` where it is not -- and mmpdb substitutes a hard-coded ceiling for
    both; the p-value it will not substitute, and writes NULL.

    Two consequences for anything reading the graph, which is why the test
    states the set three ways:

    * ``WHERE p_value < 0.05`` excludes these rows, among them the ones
      carrying the most reproducible evidence a transformation can give.
    * ``paired_t`` is a sentinel on them, so any ranking or model feature built
      on it is wrong by 100000000 for exactly this set.
    """
    counts = stored_statistics["count"]
    flat = _rows(stored_statistics, (counts > 1) & (stored_statistics["std"] == 0))
    assert (flat["paired_t"] == rule_statistics.SENTINEL_PAIRED_T).all()
    assert flat["p_value"].isna().all()
    # Nothing else in the build has a null p-value at a count above one, so the
    # filter above loses this set and nothing besides.
    null_p = stored_statistics[(counts > 1) & stored_statistics["p_value"].isna()]
    assert len(null_p) == len(flat)
    # Where the deltas really are identical, kurtosis is NULL as well --
    # ``online_kurtosis`` returns None when its M2 is nought -- while ``avg``,
    # the quartiles and the extremes are exact.
    #
    # ``identical`` is selected by that condition rather than sampled off the
    # head of ``flat``: ``std = 0`` also covers deltas that merely differ in
    # their last bits, as the ``noisy`` set below shows, and the query gives no
    # ordering, so a head would sometimes draw one of those and sometimes not.
    identical = flat[
        [
            len(set(delta_lists[(row.rule_environment_id, row.property_name)])) == 1
            for row in flat.itertuples()
        ]
    ]
    assert len(identical) > 100
    # ``avg`` is the common delta itself on these, which is what makes the
    # ceiling stand in for infinity rather than for a large number.
    for row in identical.head(50).itertuples():
        values = delta_lists[(row.rule_environment_id, row.property_name)]
        assert row.avg == pytest.approx(values[0])
    assert identical[identical["count"] > 2]["kurtosis"].isna().all()
    assert (identical["min"] == identical["max"]).all()
    assert (identical["q1"] == identical["median"]).all()
    # The rest of ``std = 0`` is a narrower case and a finding in its own right:
    # deltas that differ only in their last bits, where mmpdb's incremental
    # variance underflowed to nought while the values did not agree. Those rows
    # get the sentinel and a null p-value on the strength of a rounding error,
    # and their kurtosis and skewness are noise.
    noisy = flat.drop(identical.index)
    if not noisy.empty:
        for _, row in noisy.head(20).iterrows():
            values = delta_lists[(row["rule_environment_id"], row["property_name"])]
            assert len(set(values)) > 1
            assert not _has_a_real_spread(values)


def test_the_sentinel_contradicts_the_sign_of_its_own_average(stored_statistics):
    """The ceiling is written as ``+100000000`` whatever the direction was.

    ``compute_aggregate_values`` takes the ``std == 0`` branch before computing
    ``avg / std``, so the sign is never applied: a transformation that lowered
    the property in every pair it was measured in carries the most positive
    ``paired_t`` in the database. On this build that is the majority of the
    sentinel rows.

    Pinned, not fixed. Changing or dropping the stored value would lose
    information and is the owner's decision; what a test can do is make sure
    nobody discovers this from a ranking.
    """
    sentinel = _rows(
        stored_statistics,
        stored_statistics["paired_t"] == rule_statistics.SENTINEL_PAIRED_T,
    )
    falling = sentinel[sentinel["avg"] < 0]
    assert not falling.empty
    # Every one of them: a positive ceiling against a negative mean.
    assert (falling["paired_t"] > 0).all()
    # And they sit above every genuinely measured t in the build, so a
    # "most significant increase" ranking returns decreases first.
    measured = stored_statistics[
        stored_statistics["paired_t"] < rule_statistics.SENTINEL_PAIRED_T
    ]
    assert falling["paired_t"].min() > measured["paired_t"].max()


def test_skewness_on_a_flat_group_is_rounding_noise_not_zero():
    """A group with no spread can carry ``skewness = 0.54``.

    ``std`` and ``kurtosis`` come from mmpdb's incremental helpers, whose
    running mean is exact when every value is identical, so both report the no
    spread case faithfully. ``skewness`` is computed from ``sum(values) / n``
    instead: for three deltas of ``-0.4`` that mean is ``-0.4000000000000001``,
    the central moments are a few parts in ``1e-16`` rather than nought, and
    their ratio is whatever those round to. Three deltas of ``-0.5``, exactly
    representable, give ``0.0``.

    So the number is an artefact of binary representation, and a reader
    filtering on ``abs(skewness) > 0.5`` for "asymmetric response" picks up
    rows with no asymmetry and no spread at all. Pinned here at the source
    rather than on the build, because which rows show it depends on the
    measurements' own representability.
    """
    from mmpdblib.index_algorithm import aggregate_value_names, compute_aggregate_values

    def statistics(values):
        return dict(zip(aggregate_value_names,
                        compute_aggregate_values(list(values)), strict=True))

    noisy = statistics([-0.4, -0.4, -0.4])
    assert noisy["std"] == 0.0 and noisy["kurtosis"] is None
    assert noisy["skewness"] == pytest.approx(0.5443310539518174)
    assert statistics([0.1, 0.1, 0.1])["skewness"] == pytest.approx(-0.5443310539518174)
    assert statistics([-0.5] * 3)["skewness"] == 0.0
    # The recomputation refuses to predict it rather than agreeing by accident,
    # and ``compare`` counts such a row as unverifiable rather than as checked.
    deltas = pd.DataFrame([
        {"rule_environment_id": 1, "property_name": "p", "delta": -0.4}
    ] * 3)
    recomputed = rule_statistics.recompute(deltas)
    assert recomputed[rule_statistics.ZERO_SPREAD].all()
    assert recomputed["skewness"].isna().all()
    stored = pd.DataFrame([{
        "rule_environment_id": 1, "property_name": "p",
        **{name: noisy[name] for name in rule_statistics.RECOMPUTED_STATISTICS},
    }])
    result = rule_statistics.compare(stored, recomputed)
    assert result["disagreeing"] == 0
    assert result["unverifiable"] == 1


def test_a_flat_group_is_unverifiable_even_where_both_sides_say_nought():
    """The exclusion may not rest on the two summations agreeing.

    For five deltas of ``0.5`` -- exactly representable, so no sum rounds
    anywhere -- both mmpdb's ``sum(values) / n`` and the recomputation's
    pairwise sum give the value itself, both report ``skewness = 0.0``, and the
    row would compare as checked and agreeing. Under
    ``test_skewness_on_a_flat_group_is_rounding_noise_not_zero``'s three deltas
    of ``-0.4`` the two diverge instead, and nothing about the data decides
    which of the two a group falls into: it is whether each of two independent
    summations happens to divide exactly. A comparison that excluded only the
    rows where the recomputation returned a NaN would therefore be right by
    coincidence, and would report a rounding artefact as a finding the first
    time the coincidence broke. So every flat group of more than two deltas is
    counted unverifiable, whatever either side computed.

    The ``0.5`` case is used because it is exact on any interpreter: which
    inexact values round which way is not stable across versions, as the
    ``avg`` bound in ``test_mmp_kg_never_negates_a_statistic`` found out.
    """
    from mmpdblib.index_algorithm import aggregate_value_names, compute_aggregate_values

    stored_values = dict(zip(aggregate_value_names,
                             compute_aggregate_values([0.5] * 5), strict=True))
    recomputed = rule_statistics.recompute(pd.DataFrame([
        {"rule_environment_id": 1, "property_name": "p", "delta": 0.5}
    ] * 5))
    # Both sides a number, and the same number: nothing here is a disagreement.
    assert stored_values["skewness"] == 0.0
    assert recomputed["skewness"].iloc[0] == 0.0
    assert recomputed[rule_statistics.ZERO_SPREAD].all()

    stored = pd.DataFrame([{
        "rule_environment_id": 1, "property_name": "p",
        **{name: stored_values[name] for name in rule_statistics.RECOMPUTED_STATISTICS},
    }])
    result = rule_statistics.compare(stored, recomputed)
    assert result["disagreeing"] == 0
    assert result["statistics"] == 1
    # The point of the test: counted as not checked, although it agrees.
    assert result["unverifiable"] == 1


def test_deltas_within_rounding_of_identical_pass_a_significance_filter(
    spread_statistics, delta_lists
):
    """A finding: the largest t statistics in the build are rounding errors.

    Where a rule environment's deltas differ only in their final bit -- the
    same difference computed from different measurements, which a z-scaled
    property produces readily -- mmpdb's incremental variance returns a
    standard deviation of order 1e-17 or nought. The t statistic that follows
    is of order 1e16, the p-value is nought or near it, and both describe the
    rounding of the last bit rather than the transformation.

    So the two filters an analyst reaches for are affected at both ends:
    ``p_value < 0.05`` admits these rows, and a ranking on ``abs(paired_t)``
    returns them before every genuine measurement in the build. Pinned, not
    fixed: what the pipeline should do with them is for the owner to decide,
    and the stored value is mmpdb's.
    """
    rounding = _rows(
        spread_statistics,
        ~spread_statistics["real_spread"]
        & ~spread_statistics["identical_deltas"]
        & (spread_statistics["count"] > 1),
    )
    for _, row in rounding.head(20).iterrows():
        values = delta_lists[(row["rule_environment_id"], row["property_name"])]
        assert len(set(values)) > 1          # the deltas are not identical
        assert values[-1] - values[0] < 1e-12 * max(abs(values[0]), 1e-12)

    significant = rounding[rounding["p_value"] < 0.05]
    assert not significant.empty, "no row of this shape reaches a p-value filter"
    # Above the sentinel, which is itself above every measured t: the ordering
    # of a "most significant transformation" query is noise, then sentinels,
    # then measurements.
    measured = spread_statistics[
        spread_statistics["real_spread"] & (spread_statistics["count"] > 1)
    ]
    assert rounding["paired_t"].abs().max() > rule_statistics.SENTINEL_PAIRED_T
    assert rounding["paired_t"].abs().min() >= measured["paired_t"].abs().max()
    # And the sign is kept where the ceiling is not applied, so these rows are
    # not merely large: 1e16 in whichever direction the rounding fell.
    assert (rounding["paired_t"] < 0).any() and (rounding["paired_t"] > 0).any()


def test_count_one_carries_no_spread_statistic_at_all(stored_statistics, delta_lists):
    """One pair: ``std``, ``kurtosis``, ``skewness``, ``paired_t``, ``p_value`` NULL.

    There is no spread to report and no test to run, and mmpdb writes NULL
    rather than nought -- which is the right choice and the reason a Cypher
    filter on ``r.std`` silently drops the majority of this build's statistics.
    The five positional statistics are all the single delta.
    """
    singles = _rows(stored_statistics, stored_statistics["count"] == 1)
    for name in ("std", "kurtosis", "skewness", "paired_t", "p_value"):
        assert singles[name].isna().all(), name
    for name in ("avg", "min", "q1", "median", "q3", "max"):
        assert singles[name].notna().all(), name
    assert (singles["min"] == singles["max"]).all()
    assert (singles["avg"] == singles["median"]).all()
    for _, row in singles.head(50).iterrows():
        values = delta_lists[(row["rule_environment_id"], row["property_name"])]
        assert values == [pytest.approx(row["avg"])]


def test_a_count_zero_relationship_carries_no_statistic_whatsoever(
    delta_mmpdb, tmp_path
):
    """The censored case, extended from ``p_value`` to all twelve columns.

    ``count = 0`` is mmp_kg's own marker for a transformation censoring left
    with no usable pair, and it is the one ``count`` mmpdb cannot write. The
    existing suite asserts that such a row's ``p_value`` is null; here every
    statistic is, including ``paired_t``, so the sentinel cannot appear on a
    relationship that measured nothing.
    """
    from mmp_kg.utils import censoring

    assay = pd.DataFrame([
        {"molregno": "A", "canonical_smiles": "c1ccccc1C", "standard_value": 7.0,
         "standard_relation": None, "standard_units": "mL.min-1.g-1",
         "standard_type": "CL", "assay_id": 1, "assay_organism": "Homo sapiens",
         "assay_concat": "1 CL mL.min-1.g-1 Homo sapiens"},
        {"molregno": "C", "canonical_smiles": "c1ccccc1CC", "standard_value": 3.0,
         "standard_relation": "<", "standard_units": "mL.min-1.g-1",
         "standard_type": "CL", "assay_id": 1, "assay_organism": "Homo sapiens",
         "assay_concat": "1 CL mL.min-1.g-1 Homo sapiens"},
    ])
    record = censoring.CensoredMeasurements.from_assay_data(
        assay, Settings(temp_dir=tmp_path)
    )
    database = delta_mmpdb(
        ["A", "C"], [(1, 1, 2, 1)], ["1_CL_mL.min-1.g-1_Homo_sapiens"],
        [(1, 1, 7.0)],
    )
    frames = mmpdb_utils.export_graph_elements(
        database, Settings(temp_dir=tmp_path / "out"), censored=record
    )
    censored = frames[censored_edges.CENSORED_EDGE_QUERY]
    assert len(censored) == 1
    assert censored["count"].tolist() == [0]
    for name in rule_statistics.DISTRIBUTION_STATISTICS + ("avg",):
        assert name in censored.columns, name
        assert censored[name].isna().all(), name


# ------------------------------------------------------------------ direction
def test_mmp_kg_never_negates_a_statistic(statistics_mmpdb, stored_statistics):
    """What the graph carries is the stored row, sign included.

    mmpdb's own reverse-direction queries negate ``avg``, swap and negate the
    quartiles and the extremes, and carry ``paired_t``, ``p_value`` and
    ``skewness`` through unchanged -- so a reversed row contradicts itself (see
    :func:`test_mmpdbs_reverse_direction_queries_keep_the_t_statistics_sign`).
    mmp_kg reads ``rule_environment_statistics`` directly and exports it as it
    stands, which is the assumption the rest of the graph rests on, so it is
    worth a test whichever way round the answer came out.
    """
    db = get_dbase("mmpdb", db_path=statistics_mmpdb)
    exported = db.make_query("get_fragment_fragment_edges")
    contexts = db.make_query("get_rule_environment_contexts")

    # The export is keyed on ``rule_key``; rebuild the same key for the stored
    # rows so the two can be compared row for row.
    keyed = stored_statistics.merge(contexts, on="rule_environment_id", how="left")
    keyed["rule_key"] = censored_edges.rule_key(
        keyed["start_id"], keyed["end_id"], keyed["environment_smarts"],
        keyed["radius"], keyed["property_name"],
    )
    merged = exported.merge(
        keyed, on="rule_key", suffixes=("", "_stored"), validate="one_to_one"
    )
    assert len(merged) == len(exported) == len(stored_statistics)

    # One deliberate exception, and only one: where mmpdb wrote its placeholder
    # the export stores nothing, which
    # ``test_the_export_suppresses_mmpdbs_placeholder_and_nothing_else`` pins.
    # Those rows are excluded here so that this test keeps saying what it is
    # about -- that no value is negated on the way out.
    placeheld = merged["paired_t_stored"] == rule_statistics.SENTINEL_PAIRED_T
    assert placeheld.any(), "no placeheld row: this build cannot test the exception"
    for name in rule_statistics.RECOMPUTED_STATISTICS:
        stored, carried = merged[f"{name}_stored"], merged[name]
        same = (stored == carried) | (stored.isna() & carried.isna())
        if name in ("paired_t", "p_value"):
            same |= placeheld
        assert same.all(), f"{name} is not carried through unchanged"

    # The shape a negation would leave: a mean outside the range of its own
    # extremes. Neither occurs, and the build has rows of both signs for the
    # assertion to bite on.
    #
    # The bound is relative and not exact, because mmpdb's ``avg = sum / n``
    # can land one ulp outside the range it describes: three deltas of ``-0.4``
    # sum and divide to ``-0.4000000000000001``, which is below their own
    # minimum, and three of ``0.1`` to ``0.10000000000000002``, above their own
    # maximum. Which groups show it depends on the build's fragmentation, so an
    # exact bound passes on one interpreter and fails on another -- it did,
    # between Python 3.13 and 3.11. A negated mean would sit outside the range
    # by about the magnitude of the values, not by 1e-16, so 1e-9 relative
    # still catches every negation this is looking for.
    slack = merged[["min", "max"]].abs().max(axis=1).clip(lower=1.0) * 1e-9
    assert (merged["min"] <= merged["max"]).all()
    assert (merged["avg"] >= merged["min"] - slack).all()
    assert (merged["avg"] <= merged["max"] + slack).all()
    assert (merged["avg"] < 0).any() and (merged["avg"] > 0).any()
    # And no export query asks mmpdb for a negated statistic.
    for query in QUERIES.values():
        assert "-avg" not in query.replace(" ", "")


def test_mmpdbs_reverse_direction_queries_keep_the_t_statistics_sign():
    """An upstream defect, pinned so that a fix upstream is noticed.

    ``mmpdblib/schema.py`` builds the reverse-direction result by negating
    ``avg``, swapping and negating ``min``/``max`` and ``q1``/``q3`` and
    negating ``median``, while carrying ``paired_t`` and ``skewness`` through
    unchanged. ``p_value`` is two-tailed and so genuinely direction-free, but
    ``t = (avg / std) * sqrt(n)`` negates with ``avg``, and so does a third
    central moment: in the reverse direction mmpdb returns a ``paired_t`` and a
    ``skewness`` whose signs contradict the ``avg`` beside them.

    mmp_kg does not read through those queries, so the graph is unaffected --
    that is what the test above establishes. This test exists because the
    finding belongs upstream, and if a later mmpdb drops or fixes the reversing
    queries this is what will say so.
    """
    import re
    from pathlib import Path

    import mmpdblib

    source = (Path(mmpdblib.__file__).parent / "schema.py").read_text()
    reversed_selects = re.findall(r"count, -avg,[^\n]*", source)
    if not reversed_selects:
        pytest.skip(
            "The installed mmpdb no longer builds a negated reverse-direction "
            "select; check whether the paired_t sign was fixed upstream."
        )
    for select in reversed_selects:
        assert "-max, -q3, -median, -q1, -min" in select   # these are negated
        assert "-paired_t" not in select                   # and this is not
        assert "-skewness" not in select


# ------------------------------------------- the one deliberate deviation
#
# ``get_fragment_fragment_edges`` stores nothing where mmpdb stored its
# placeholder for a ``paired_t`` it could not compute. That is the only place
# the graph does not carry mmpdb's value through, so it is tested as a
# deviation -- what is suppressed, what is not, and that the set is still
# selectable -- rather than left to the round-trip test above to tolerate.

def test_the_export_suppresses_mmpdbs_placeholder_and_nothing_else(
    statistics_mmpdb, stored_statistics
):
    """Every placeheld ``paired_t`` is gone, and no other value moved.

    The placeholder is what ``compute_aggregate_values`` writes where ``std``
    is nought and ``avg / std`` therefore has no value, and it is also the
    ceiling a computed t is clipped to in the positive tail. Neither is a
    measurement. What the test has to establish is that suppressing them took
    nothing else with it: ten of the twelve columns are untouched, and the two
    that are suppressed are suppressed on exactly the placeheld rows.
    """
    db = get_dbase("mmpdb", db_path=statistics_mmpdb)
    exported = db.make_query("get_fragment_fragment_edges")
    assert len(exported) == len(stored_statistics)

    placeheld = stored_statistics[
        stored_statistics["paired_t"] == rule_statistics.SENTINEL_PAIRED_T
    ]
    assert len(placeheld) > 100, "the build must hold the placeholder to test it"

    # Gone from the export, wherever mmpdb put it.
    assert not (exported["paired_t"] == rule_statistics.SENTINEL_PAIRED_T).any()
    assert exported["paired_t"].isna().sum() == (
        stored_statistics["paired_t"].isna().sum() + len(placeheld)
    )
    # And ``p_value`` goes with it, which only bites on the clipped rows: the
    # rest already had none. A row asserting a significance with no statistic
    # behind it would be worse than either.
    clipped = placeheld[placeheld["p_value"].notna()]
    assert exported["p_value"].isna().sum() == (
        stored_statistics["p_value"].isna().sum() + len(clipped)
    )
    # Nothing else changed. ``min`` and ``max`` are checked here as well as in
    # the direction test, because a CASE written against the wrong column is
    # exactly the mistake this guards.
    for name in ("count", "avg", "std", "kurtosis", "skewness",
                 "min", "q1", "median", "q3", "max"):
        a = exported[name].sort_values(ignore_index=True)
        b = stored_statistics[name].sort_values(ignore_index=True)
        assert ((a == b) | (a.isna() & b.isna())).all(), name


def test_the_suppressed_rows_are_still_selectable_from_count_and_std(
    statistics_mmpdb, stored_statistics
):
    """``count > 1 AND std = 0`` names the zero-spread rows, and only those.

    This is the condition mmpdb itself branched on, so a reader who wants the
    perfectly reproducible transformations -- which are some of the strongest
    evidence in the build -- can still have them, and ``avg`` still tells them
    the size and direction of the change.

    It is a **subset** of what the export suppresses, not the whole of it: the
    rows whose computed t was clipped to the same ceiling have a real spread
    and this query misses them. That is asserted below rather than glossed, and
    ``test_the_whole_suppressed_set_is_recoverable_from_count_and_a_null_t``
    gives the query that does recover all of them.
    """
    db = get_dbase("mmpdb", db_path=statistics_mmpdb)
    exported = db.make_query("get_fragment_fragment_edges")
    contexts = db.make_query("get_rule_environment_contexts")
    keyed = stored_statistics.merge(contexts, on="rule_environment_id", how="left")
    keyed["rule_key"] = censored_edges.rule_key(
        keyed["start_id"], keyed["end_id"], keyed["environment_smarts"],
        keyed["radius"], keyed["property_name"],
    )
    merged = exported.merge(
        keyed, on="rule_key", suffixes=("", "_stored"), validate="one_to_one"
    )

    # The selection a reader would write, against the exported columns.
    selected = merged[(merged["count"] > 1) & (merged["std"] == 0)]
    assert len(selected) > 100
    # It finds rows whose t statistic the graph does not carry ...
    assert selected["paired_t"].isna().all()
    # ... and only the clipped rows, which had a real spread, are missed by it.
    missing = merged[
        merged["paired_t"].isna() & merged["paired_t_stored"].notna()
    ]
    missed_by_the_selection = missing.drop(selected.index, errors="ignore")
    assert (missed_by_the_selection["std"] > 0).all()
    # ``avg`` is intact on the selection, in both directions, so the reader can
    # still tell an increase from a decrease and from no change at all.
    assert (selected["avg"] < 0).any() and (selected["avg"] > 0).any()
    assert selected["avg"].notna().all()



def test_the_whole_suppressed_set_is_recoverable_from_count_and_a_null_t(
    statistics_mmpdb, stored_statistics
):
    """``count > 1 AND paired_t IS NULL`` is the suppressed set, exactly.

    It rests on an invariant of mmpdb's own, asserted here: ``paired_t`` is
    NULL in ``rule_environment_statistics`` for the single-pair rows and for no
    others. ``compute_aggregate_values`` (``index_algorithm.py``, the
    ``# "paired_t"`` block) writes ``t = None`` only in the ``else`` of
    ``if n > 1``; every other row gets a number, the placeholder included. So
    once the export has nulled the placeholder, a null ``paired_t`` on a
    relationship with more than one pair can only be a suppression.

    Worth pinning because the obvious query, ``std = 0``, finds only the rows
    whose spread was nought, and a reader auditing the suppressions with it
    would come up short by however many had their t clipped instead.
    """
    db = get_dbase("mmpdb", db_path=statistics_mmpdb)
    exported = db.make_query("get_fragment_fragment_edges")

    # mmpdb's invariant, which the recovery depends on.
    assert (
        stored_statistics["paired_t"].isna() == (stored_statistics["count"] == 1)
    ).all()

    suppressed = exported[
        (exported["count"] > 1) & (exported["paired_t"].isna())
    ]
    placeheld = stored_statistics[
        stored_statistics["paired_t"] == rule_statistics.SENTINEL_PAIRED_T
    ]
    assert len(suppressed) == len(placeheld)

    # And it is strictly more than the zero-spread query finds, on a build that
    # has rows of both kinds -- otherwise this test and the one above would be
    # making the same assertion.
    zero_spread = exported[(exported["count"] > 1) & (exported["std"] == 0)]
    assert len(zero_spread) < len(suppressed)
    assert (suppressed["std"] >= 0).all()
    assert (suppressed["std"] > 0).any(), "no clipped row: the two queries agree here"

    # The audit route the documentation gives, run as a reader would run it:
    # against the mmpdb file itself, through neither the export nor this
    # module's own query, so the count it returns is independent evidence that
    # the Cypher recovery above finds the whole set.
    import sqlite3

    with sqlite3.connect(f"file:{statistics_mmpdb}?mode=ro", uri=True) as audit:
        counted, = audit.execute(
            "SELECT COUNT(*) FROM rule_environment_statistics "
            "WHERE paired_t = 100000000"
        ).fetchone()
    assert counted == len(suppressed)


def test_the_agreement_check_still_reads_mmpdbs_own_placeholder(statistics_mmpdb):
    """Suppressing it in the export must not weaken the check.

    ``report_statistic_distribution_agreement`` reads
    ``get_rule_environment_statistics``, not the export, so it still compares
    what mmpdb wrote against the deltas -- placeholder included. If the
    suppression had been applied there instead, every placeheld row would have
    started disagreeing with its own recomputation, and the check would have
    been measuring the export rather than mmpdb.
    """
    db = get_dbase("mmpdb", db_path=statistics_mmpdb)
    stored = db.make_query(rule_statistics.STATISTICS_QUERY)
    assert (stored["paired_t"] == rule_statistics.SENTINEL_PAIRED_T).any()
    result = rule_statistics.report_statistic_distribution_agreement(db)
    assert result["disagreeing"] == 0
    assert result["statistics"] == len(stored)


# --------------------------------------------------------- cross-build checks
def test_a_joint_build_changes_no_statistic_but_num_pairs(tmp_path_factory):
    """Document provenance must not leak into a measurement.

    Three real builds: one over an assay measured on three scaffolds, one over
    a different assay on three others, and one over both together. Every
    statistic on a shared ``rule_key`` has to be identical, because a statistic
    is computed over the pairs that have a value for *that property* and the
    second dataset measures a different property -- so the extra compounds
    contribute no delta to it.

    ``num_pairs`` is the exception, and legitimately: it is
    ``rule_environment.num_pairs``, the pairs the rule environment has whatever
    was measured on them, so the joint build counts the second dataset's pairs
    too. The test requires it to differ somewhere, or the exception would be
    untested.
    """
    first = {name: _SCAFFOLDS[name] for name in ("A", "B", "C")}
    second = {name: _SCAFFOLDS[name] for name in ("D", "E", "F")}
    alone = pd.DataFrame(_assay_rows(first, 1, "logD"))
    other = pd.DataFrame(_assay_rows(second, 3, "logP"))
    joint = pd.concat([alone, other], ignore_index=True)

    alone_db = get_dbase("mmpdb", db_path=_build(
        alone, tmp_path_factory.mktemp("alone")))
    joint_db = get_dbase("mmpdb", db_path=_build(
        joint, tmp_path_factory.mktemp("joint")))
    left = alone_db.make_query("get_fragment_fragment_edges")
    right = joint_db.make_query("get_fragment_fragment_edges")

    shared = left.merge(right, on="rule_key", suffixes=("_alone", "_joint"))
    assert len(shared) == len(left) > 100          # every statistic is shared
    assert len(right) > len(left)                  # and the joint build adds more

    for name in rule_statistics.RECOMPUTED_STATISTICS:
        a, b = shared[f"{name}_alone"], shared[f"{name}_joint"]
        identical = (a == b) | (a.isna() & b.isna())
        assert identical.all(), (
            f"{name} moved between builds on "
            f"{shared.loc[~identical, 'rule_key'].iloc[0]}"
        )

    differing = shared[shared["num_pairs_alone"] != shared["num_pairs_joint"]]
    assert not differing.empty, "num_pairs did not change, so its exception is untested"
    assert (differing["num_pairs_joint"] > differing["num_pairs_alone"]).all()


# ------------------------------------------------------------- the reporting
#
# The pattern PR #15 established for ``count`` and ``avg``: a statistic that
# disagrees with the deltas is reported, nothing is recomputed into the graph,
# and the check never raises.

def _statistic_row(**overrides) -> dict:
    """A full statistics row for the two deltas +1.0 and +3.0."""
    row = {"rule_environment_id": 1, "property_name_id": 1, "count": 2, "avg": 2.0,
           "std": math.sqrt(2.0), "kurtosis": None, "skewness": None, "min": 1.0,
           "q1": 1.0, "median": 2.0, "q3": 3.0, "max": 3.0,
           "paired_t": (2.0 / math.sqrt(2.0)) * math.sqrt(2.0), "p_value": None}
    from scipy import stats

    row["p_value"] = float(stats.t.sf(abs(row["paired_t"]), 1) * 2)
    row.update(overrides)
    return row


@pytest.fixture
def two_delta_mmpdb(delta_mmpdb):
    """A database whose one rule environment has the deltas +1.0 and +3.0."""
    def build(**overrides):
        return delta_mmpdb(
            ["A", "B", "C"],
            [(1, 1, 2, 1), (1, 1, 3, 1)],
            ["1_logD_none_none"],
            [(1, 1, 2.0), (2, 1, 3.0), (3, 1, 5.0)],
            statistics=[_statistic_row(**overrides)],
        )
    return build


def test_a_correct_statistic_is_reported_as_agreeing(two_delta_mmpdb, caplog):
    db = get_dbase("mmpdb", db_path=two_delta_mmpdb())
    with caplog.at_level(logging.INFO, logger="mmp_kg.utils.rule_statistics"):
        result = rule_statistics.report_statistic_distribution_agreement(db)
    assert result["disagreeing"] == 0
    assert result["statistics"] == 1
    assert "all 1 match the deltas" in caplog.text
    assert result["unverifiable"] == 0


def test_a_row_checked_only_in_part_is_not_reported_as_matching(
    delta_mmpdb, caplog
):
    """"All 1 match" would contradict the note that follows it.

    Three deltas of ``-0.4`` give a flat group, whose ``skewness`` no
    recomputation can predict (see
    ``test_skewness_on_a_flat_group_is_rounding_noise_not_zero``), so the one
    statistics row here is checked in nine columns and not in the tenth.
    Reporting that as "all 1 match the deltas they were computed over" claims
    more than was done, and then the appended note says a statistic was
    skipped -- two statements that cannot both be true. The line now says what
    was checked before what was not.
    """
    from mmpdblib.index_algorithm import aggregate_value_names, compute_aggregate_values

    flat = dict(zip(aggregate_value_names,
                    compute_aggregate_values([-0.4] * 3), strict=True))
    database = delta_mmpdb(
        ["A", "B", "C", "D"],
        [(1, 1, 2, 1), (1, 1, 3, 1), (1, 1, 4, 1)],
        ["1_logD_none_none"],
        [(1, 1, 2.0), (2, 1, 1.6), (3, 1, 1.6), (4, 1, 1.6)],
        statistics=[{
            "rule_environment_id": 1, "property_name_id": 1,
            **{name: flat[name] for name in rule_statistics.RECOMPUTED_STATISTICS},
        }],
    )
    db = get_dbase("mmpdb", db_path=database)
    with caplog.at_level(logging.INFO, logger="mmp_kg.utils.rule_statistics"):
        result = rule_statistics.report_statistic_distribution_agreement(db)
    assert result["disagreeing"] == 0
    assert result["statistics"] == 1
    assert result["unverifiable"] == 1
    assert "no disagreement among the values checked" in caplog.text
    assert "0 of 1 rows checked in full and 1 only in part" in caplog.text
    assert "all 1 match" not in caplog.text


def test_the_sentinel_stands_for_an_undefined_ratio_as_well_as_an_infinite_one():
    """``avg = 0`` with ``std = 0`` is ``0 / 0``, not an infinite limit.

    Both end up at the ceiling because mmpdb branches on ``std == 0.0`` before
    dividing (``compute_aggregate_values``), so the one number reports "every
    pair moved by the same non-nought amount", which is the most reproducible
    evidence a transformation can give, and "every pair moved by exactly
    nothing", which is evidence of no change at all. A reader cannot tell the
    two apart from ``paired_t``, only from ``avg``.

    Pinned at the source rather than on a build: the synthetic build's
    increments are all distinct, so no transformation in it has an ``avg`` of
    exactly nought, while the CHEMBL3301361 build has 111 such relationships at
    the ceiling. Which rows a build happens to contain is not the point.
    """
    from mmpdblib.index_algorithm import aggregate_value_names, compute_aggregate_values

    def statistics(values):
        return dict(zip(aggregate_value_names,
                        compute_aggregate_values(list(values)), strict=True))

    unchanged = statistics([0.0] * 3)      # every pair moved by nothing
    moved = statistics([0.5] * 3)          # every pair moved by the same amount
    assert unchanged["avg"] == 0.0 and moved["avg"] == 0.5
    # The same stored number for both, and no other column separates them:
    # p_value is NULL on both and std is nought on both.
    assert unchanged["paired_t"] == moved["paired_t"] == rule_statistics.SENTINEL_PAIRED_T
    assert unchanged["p_value"] is None and moved["p_value"] is None
    assert unchanged["std"] == moved["std"] == 0.0


@pytest.mark.parametrize(
    ("statistic", "value"),
    [
        ("std", 1.0),                     # the population form of sqrt(2)
        ("paired_t", 1.0),                # the t without its square root
        ("p_value", 0.01),                # a significant-looking p-value
        ("median", 1.5),                  # a quartile off by one position
        ("q3", 2.5),
        ("max", 9.0),
        ("kurtosis", 0.0),                # a number where NULL belongs
    ],
)
def test_a_disagreeing_statistic_is_reported(
    two_delta_mmpdb, caplog, statistic, value
):
    """Each statistic on its own, so none of them is unchecked by the report.

    Nothing is recomputed or corrected: the disagreement is the finding, as it
    is for ``avg`` and ``count``.
    """
    db = get_dbase("mmpdb", db_path=two_delta_mmpdb(**{statistic: value}))
    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.rule_statistics"):
        result = rule_statistics.report_statistic_distribution_agreement(db)
    assert result["disagreeing"] == 1
    assert result["by_statistic"][statistic] == 1
    assert sum(result["by_statistic"].values()) == 1
    assert "do not match the deltas" in caplog.text
    assert statistic in caplog.text


def test_a_statistic_with_no_deltas_at_all_is_counted_separately(
    delta_mmpdb, caplog
):
    """A statistics row whose property no pair shares is a different fault."""
    database = delta_mmpdb(
        ["A", "B"], [(1, 1, 2, 1)], ["1_logD_none_none", "2_SOL_none_none"],
        [(1, 1, 2.0), (2, 1, 3.0), (1, 2, 40.0)],
        statistics=[_statistic_row(property_name_id=2, count=1, avg=0.5)],
    )
    db = get_dbase("mmpdb", db_path=database)
    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.rule_statistics"):
        result = rule_statistics.report_statistic_distribution_agreement(db)
    assert result["missing"] == 1
    assert result["disagreeing"] == 1
    assert sum(result["by_statistic"].values()) == 0
    assert "have no deltas at all" in caplog.text


def test_the_export_checks_the_statistics_against_the_deltas(
    two_delta_mmpdb, caplog, tmp_path
):
    """The check runs where PR #15's does: wherever the deltas are exported."""
    database = two_delta_mmpdb(std=1.0)
    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.rule_statistics"):
        mmpdb_utils.export_graph_elements(
            database, Settings(temp_dir=tmp_path), spec=mmpdb_utils.NODE_EDGE_SPEC
        )
    assert "do not match the deltas" in caplog.text


def test_the_report_never_raises_on_an_empty_database(delta_mmpdb, caplog):
    """A build with no statistics at all is reported, not an error."""
    database = delta_mmpdb(["A", "B"], [(1, 1, 2, 1)], ["1_logD_none_none"],
                           [(1, 1, 2.0), (2, 1, 3.0)])
    db = get_dbase("mmpdb", db_path=database)
    with caplog.at_level(logging.INFO, logger="mmp_kg.utils.rule_statistics"):
        result = rule_statistics.report_statistic_distribution_agreement(db)
    assert result == {
        "statistics": 0, "disagreeing": 0, "missing": 0, "duplicated": 0,
        "unverifiable": 0,
        "by_statistic": {name: 0 for name in rule_statistics.DISTRIBUTION_STATISTICS},
        "max_difference": 0.0, "worst": None,
    }
    assert "no statistics to check" in caplog.text


def test_two_statistics_under_one_key_are_reported_not_raised(
    delta_mmpdb, caplog
):
    """A duplicated key is a finding, not an exception.

    mmpdb's own schema has a unique index over (rule_environment_id,
    property_name_id), so this cannot arise from ``mmpdb index``; it can arise
    from a hand-edited or merged database. The check is called from an export,
    so it must say so and carry on rather than stop the build -- which a
    ``one_to_one`` merge validation would have done.
    """
    database = delta_mmpdb(
        ["A", "B", "C"],
        [(1, 1, 2, 1), (1, 1, 3, 1)],
        ["1_logD_none_none"],
        [(1, 1, 2.0), (2, 1, 3.0), (3, 1, 5.0)],
        statistics=[_statistic_row(), _statistic_row(std=1.0)],
    )
    db = get_dbase("mmpdb", db_path=database)
    with caplog.at_level(logging.WARNING, logger="mmp_kg.utils.rule_statistics"):
        result = rule_statistics.report_statistic_distribution_agreement(db)
    assert result["statistics"] == 2
    assert result["duplicated"] == 1
    assert "share a key with an earlier one" in caplog.text


# -------------------------------------------------------- the graph itself
#
# The statistics reach Neo4j as relationship properties, so the last question
# is whether what the graph serves is still mmpdb's number. Prefix-scoped, as
# ``tests/test_neo4j_loader.py`` establishes, because these tests open the
# configured database, which may hold a real build.

PREFIX = "mmpkg-test-stats-"


@pytest.fixture
def statistics_driver():
    settings = Settings()
    try:
        driver = neo4j_loader.connect(settings)
    except Exception as exc:  # noqa: BLE001 - any connectivity failure means skip
        message = f"No Neo4j available ({type(exc).__name__}: {exc})."
        if os.environ.get("MMPKG_REQUIRE_NEO4J"):
            pytest.fail(f"{message} MMPKG_REQUIRE_NEO4J is set, so this is a failure.")
        pytest.skip(f"{message} Set MMPKG_NEO4J_* to run it.")
    yield driver, settings
    # In a finalizer, not at the end of the test body: a failing assertion must
    # not leave these nodes behind. Scoped to this file's own prefix, so a
    # populated graph in the configured database is untouched.
    with driver.session(database=settings.neo4j_database) as session:
        session.run(
            "MATCH (n) WHERE n.smiles STARTS WITH $p OR n.smarts STARTS WITH $p "
            "OR n.name STARTS WITH $p DETACH DELETE n",
            p=PREFIX,
        ).consume()
    driver.close()


def test_the_graph_serves_mmpdbs_own_numbers(statistics_driver):
    """A round trip: every statistic reaches Neo4j unchanged, signs included.

    The negative mean and the sentinel are both in the loaded rows, because
    those are the two a reader is most likely to meet in a filter -- and a
    reversal or a coercion anywhere in the loader would show up as a sign
    change here.
    """
    driver, settings = statistics_driver
    from scipy import stats

    row = {
        "start_id": f"{PREFIX}[*:1]C", "end_id": f"{PREFIX}[*:1]OC",
        "rule_key": f"{PREFIX}rule|0|{PREFIX}p", "property_name": f"{PREFIX}p",
        "environment_smarts": f"{PREFIX}env", "environment_pseudosmiles": "[*:1]",
        "radius": 0, "num_pairs": 4, "count": 3, "avg": -0.75,
        "std": 0.25, "kurtosis": -1.5, "skewness": 0.3, "min": -1.0, "q1": -0.9,
        "median": -0.75, "q3": -0.6, "max": -0.5,
        "paired_t": (-0.75 / 0.25) * math.sqrt(3),
        "p_value": float(stats.t.sf(abs((-0.75 / 0.25) * math.sqrt(3)), 2) * 2),
    }
    sentinel = {
        **row,
        "rule_key": f"{PREFIX}rule-flat|0|{PREFIX}p",
        "std": 0.0, "kurtosis": None, "skewness": 0.0,
        "min": -0.4, "q1": -0.4, "median": -0.4, "q3": -0.4, "max": -0.4,
        "avg": -0.4, "paired_t": rule_statistics.SENTINEL_PAIRED_T, "p_value": None,
    }
    frames = {
        "get_fragment_nodes": pd.DataFrame([
            {"smiles": row["start_id"], "num_heavies": 1},
            {"smiles": row["end_id"], "num_heavies": 2},
        ]),
        "get_environment_nodes": pd.DataFrame([
            {"smarts": row["environment_smarts"], "pseudosmiles": "[*:1]",
             "parent_smarts": ""},
        ]),
        "get_fragment_fragment_edges": pd.DataFrame([row, sentinel]),
    }
    neo4j_loader.load_frames(frames, settings, driver=driver)

    with driver.session(database=settings.neo4j_database) as session:
        served = {
            record["rule_key"]: dict(record)
            for record in session.run(
                "MATCH (:Fragment)-[r:MMP_RULE_ENVIRONMENT]->(:Fragment) "
                "WHERE r.rule_key STARTS WITH $p "
                "RETURN r.rule_key AS rule_key, r.count AS count, r.avg AS avg, "
                "r.std AS std, r.kurtosis AS kurtosis, r.skewness AS skewness, "
                "r.min AS min, r.q1 AS q1, r.median AS median, r.q3 AS q3, "
                "r.max AS max, r.paired_t AS paired_t, r.p_value AS p_value",
                p=PREFIX,
            )
        }
    assert set(served) == {row["rule_key"], sentinel["rule_key"]}
    for written in (row, sentinel):
        read_back = served[written["rule_key"]]
        for name in rule_statistics.RECOMPUTED_STATISTICS:
            if written[name] is None:
                assert read_back[name] is None, name
            else:
                assert read_back[name] == pytest.approx(written[name]), name
    # The sentinel survives as the number it is, on a relationship whose mean
    # is negative. The loader is deliberately not where it is suppressed: it
    # must carry whatever frame it is handed, so that a frame built by hand or
    # by another export is not silently rewritten. The suppression belongs to
    # the export query, where
    # ``test_the_export_suppresses_mmpdbs_placeholder_and_nothing_else``
    # pins it, and ``test_the_graph_holds_no_property_where_the_export_has_none``
    # below shows what the loader then writes.
    assert served[sentinel["rule_key"]]["paired_t"] == rule_statistics.SENTINEL_PAIRED_T
    assert served[sentinel["rule_key"]]["avg"] < 0
    assert served[sentinel["rule_key"]]["p_value"] is None


def test_the_graph_holds_no_property_where_the_export_has_none(statistics_driver):
    """A suppressed statistic leaves no property, not a property set to null.

    The distinction matters for anything reading ``keys(r)`` or a schema
    listing, and it is the behaviour ``edge_query`` already relies on: a null
    cell becomes ``SET r.paired_t = null``, which Cypher applies as a removal.
    The test also pins the ordering the documentation warns about, because that
    is the reason a reader meets these rows at all.
    """
    driver, settings = statistics_driver

    measured = {
        "start_id": f"{PREFIX}[*:1]C", "end_id": f"{PREFIX}[*:1]OC",
        "rule_key": f"{PREFIX}measured|0|{PREFIX}p", "property_name": f"{PREFIX}p",
        "environment_smarts": f"{PREFIX}env", "environment_pseudosmiles": "[*:1]",
        "radius": 0, "num_pairs": 4, "count": 3, "avg": -0.75, "std": 0.25,
        "kurtosis": -1.5, "skewness": 0.3, "min": -1.0, "q1": -0.9,
        "median": -0.75, "q3": -0.6, "max": -0.5, "paired_t": -5.196, "p_value": 0.035,
    }
    # What the export now emits for a row mmpdb placeheld: the two columns
    # absent, the rest as mmpdb computed them.
    suppressed = {
        **measured,
        "rule_key": f"{PREFIX}suppressed|0|{PREFIX}p",
        "std": 0.0, "kurtosis": None, "skewness": 0.0, "avg": -0.4,
        "min": -0.4, "q1": -0.4, "median": -0.4, "q3": -0.4, "max": -0.4,
        "paired_t": None, "p_value": None,
    }
    frames = {
        "get_fragment_nodes": pd.DataFrame([
            {"smiles": measured["start_id"], "num_heavies": 1},
            {"smiles": measured["end_id"], "num_heavies": 2},
        ]),
        "get_environment_nodes": pd.DataFrame([
            {"smarts": measured["environment_smarts"], "pseudosmiles": "[*:1]",
             "parent_smarts": ""},
        ]),
        "get_fragment_fragment_edges": pd.DataFrame([measured, suppressed]),
    }
    neo4j_loader.load_frames(frames, settings, driver=driver)

    with driver.session(database=settings.neo4j_database) as session:
        keys = {
            record["rule_key"]: set(record["keys"])
            for record in session.run(
                "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() "
                "WHERE r.rule_key STARTS WITH $p "
                "RETURN r.rule_key AS rule_key, keys(r) AS keys",
                p=PREFIX,
            )
        }
        # The ordering the docs warn about: NULL first on DESC, last on ASC.
        descending = [
            record["rule_key"]
            for record in session.run(
                "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() "
                "WHERE r.rule_key STARTS WITH $p "
                "RETURN r.rule_key AS rule_key ORDER BY r.paired_t DESC",
                p=PREFIX,
            )
        ]
        counted = session.run(
            "MATCH ()-[r:MMP_RULE_ENVIRONMENT]->() "
            "WHERE r.rule_key STARTS WITH $p "
            "RETURN count(r) AS rows, count(r.paired_t) AS values",
            p=PREFIX,
        ).single()

    assert set(keys) == {measured["rule_key"], suppressed["rule_key"]}
    # Absent, not present and null.
    assert "paired_t" not in keys[suppressed["rule_key"]]
    assert "p_value" not in keys[suppressed["rule_key"]]
    # And the columns that were not suppressed are still there, nought included.
    assert {"avg", "std", "min", "max", "count"} <= keys[suppressed["rule_key"]]
    assert "paired_t" in keys[measured["rule_key"]]

    # The row with no statistic sorts ahead of the one that has it, which is
    # why ``WHERE r.paired_t IS NOT NULL`` belongs in every ranking query.
    assert descending[0] == suppressed["rule_key"]
    # And why ``count(r)`` is not the number of values an aggregate used.
    assert counted["rows"] == 2
    assert counted["values"] == 1


def test_later_batches_report_disagreement(delta_mmpdb, monkeypatch, caplog):
    from mmp_kg.connectors import mmpdb_sql

    monkeypatch.setattr(mmpdb_sql, "QUERY_ROWS", 1)
    monkeypatch.setattr(mmpdb_sql, "ENVIRONMENTS_PER_CHECK", 1)
    database = delta_mmpdb(
        ["A", "B", "C"],
        [(env, 1, other, 1) for env in (1, 5) for other in (2, 3)],
        ["1_logD_none_none"], [(1, 1, 2.0), (2, 1, 3.0), (3, 1, 5.0)],
        statistics=[_statistic_row(), _statistic_row(rule_environment_id=5, avg=9.0, q3=8.0)],
    )
    db = get_dbase("mmpdb", db_path=database)
    means = mmpdb_utils.report_statistic_delta_agreement(db)
    spread = rule_statistics.report_statistic_distribution_agreement(db)
    assert means["statistics"] == spread["statistics"] == 2
    assert means["disagreeing"] == spread["disagreeing"] == 1
    assert means["mean_mismatches"] == spread["by_statistic"]["q3"] == 1
    assert means["max_difference"] == pytest.approx(7.0, rel=1e-9)
    assert spread["worst"]["rule_environment_id"] == 5
    assert "1 of 2 rule statistics do not agree" in caplog.text
    assert "1 of 2 do not match" in caplog.text
