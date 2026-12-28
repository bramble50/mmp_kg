"""Per-property scales: transform choice, standardisation, and the graph."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mmp_kg.settings import Settings
from mmp_kg.utils import mmpdb_utils, property_scaling


# ------------------------------------------------------------ transform choice
@pytest.mark.parametrize("standard_type", ["LogD7.4", "logP", "pKa_B1", "pIC50"])
def test_already_logarithmic_quantities_are_left_alone(standard_type):
    """Taking the logarithm of a logarithm would be wrong."""
    values = pd.Series([1.0, 2.0, 3.0])
    assert property_scaling.choose_transform(standard_type, None, values) == (
        property_scaling.IDENTITY
    )


def test_percentages_get_a_logit():
    """%-bound is bounded at 0 and 100, so a logarithm is the wrong shape."""
    values = pd.Series([5.0, 50.0, 99.0])
    assert property_scaling.choose_transform("PPB", "%", values) == property_scaling.LOGIT
    # Named as a percentage but holding values outside 0-100: not a percentage.
    assert property_scaling.choose_transform(
        "PPB", "%", pd.Series([5.0, 500.0])
    ) == property_scaling.LOG10


def test_positive_concentrations_and_rates_get_a_log10():
    assert property_scaling.choose_transform(
        "Solubility", "nM", pd.Series([10.0, 1_000_000.0])
    ) == property_scaling.LOG10
    assert property_scaling.choose_transform(
        "CL", "mL.min-1.g-1", pd.Series([3.0, 150.0])
    ) == property_scaling.LOG10


def test_values_spanning_zero_are_left_alone():
    """A quantity that goes negative has no logarithm; do not invent one."""
    assert property_scaling.choose_transform(
        "Something", "unknown", pd.Series([-1.0, 0.0, 1.0])
    ) == property_scaling.IDENTITY


@pytest.mark.parametrize("standard_type,standard_units", [
    ("Solubility", "nM"),
    ("CL", "mL.min-1.g-1"),
    ("CL (hepatocytes)", "uL.min-1.(10^6cells)-1"),
    ("IC50", "nM"),
    ("T1/2", "hr"),
])
def test_one_zero_does_not_change_the_scale_for_every_compound(
    standard_type, standard_units
):
    """A reported 0 is below the limit of detection, not a change of quantity.

    The type and the units say the quantity is a concentration or a rate, so
    it is log-normal whatever one row holds; judging by the values alone would
    suppress the log column and standardise the raw numbers instead.
    """
    values = pd.Series([0.0, 10.0, 100.0])
    assert property_scaling.choose_transform(standard_type, standard_units, values) == (
        property_scaling.LOG10
    )


def test_a_recognised_quantity_with_nothing_positive_is_left_alone():
    """log10 of a column with no positive value would be all-NaN."""
    assert property_scaling.choose_transform(
        "Solubility", "nM", pd.Series([0.0, 0.0])
    ) == property_scaling.IDENTITY


@pytest.mark.parametrize("standard_type", ["CLogP", "ALogP"])
def test_calculated_log_properties_are_left_alone(standard_type):
    """'CLogP' does not start with 'log', but it is still a logarithm."""
    assert property_scaling.choose_transform(
        standard_type, None, pd.Series([1.0, 2.0, 3.0])
    ) == property_scaling.IDENTITY


def test_a_word_that_merely_contains_a_known_term_is_not_one():
    """'kinase' is not 'Ki': the type's words are matched, not its substrings."""
    assert property_scaling.choose_transform(
        "Kinase inhibition", "unknown", pd.Series([-1.0, 1.0])
    ) == property_scaling.IDENTITY


def test_unknown_transform_name_is_rejected():
    frame = pd.DataFrame({"assay_concat": ["a"], "standard_value": [1.0]})
    with pytest.raises(ValueError, match="Unknown property transform"):
        property_scaling.resolve_transforms(frame, {"a": "sqrt"})


def test_override_wins_over_the_guess():
    frame = pd.DataFrame({
        "assay_concat": ["1 CL nM none"] * 2,
        "standard_type": ["CL"] * 2,
        "standard_units": ["nM"] * 2,
        "standard_value": [1.0, 10.0],
    })
    assert property_scaling.resolve_transforms(frame)["1 CL nM none"] == (
        property_scaling.LOG10
    )
    assert property_scaling.resolve_transforms(
        frame, {"1 CL nM none": property_scaling.IDENTITY}
    )["1 CL nM none"] == property_scaling.IDENTITY


def test_an_override_matches_whichever_way_the_label_is_spelled():
    """The writer sanitises the labels before this is called; the key must too."""
    frame = pd.DataFrame({
        "assay_concat": ["1_CL_nM_none"] * 2,
        "standard_type": ["CL"] * 2,
        "standard_units": ["nM"] * 2,
        "standard_value": [1.0, 10.0],
    })
    for key in ("1 CL nM none", "1_CL_nM_none"):
        assert property_scaling.resolve_transforms(
            frame, {key: property_scaling.IDENTITY}
        ) == {"1_CL_nM_none": property_scaling.IDENTITY}


def test_an_override_naming_no_property_is_reported(caplog):
    """A silently ignored override looks just like a transform chosen here."""
    frame = pd.DataFrame({
        "assay_concat": ["1 CL nM none"],
        "standard_type": ["CL"], "standard_units": ["nM"], "standard_value": [1.0],
    })
    with caplog.at_level("WARNING"):
        property_scaling.resolve_transforms(frame, {"2 Solubility nM none": "identity"})
    assert "match no property in this build" in caplog.text
    assert "2_Solubility_nM_none" in caplog.text


def test_two_spellings_of_one_override_may_not_disagree():
    with pytest.raises(ValueError, match="both name"):
        property_scaling.resolve_transforms(
            pd.DataFrame({"assay_concat": ["1_CL_nM_none"], "standard_value": [1.0]}),
            {"1 CL nM none": "identity", "1_CL_nM_none": "log10"},
        )


# ------------------------------------------------------------------ transforms
def test_log10_and_logit_values():
    log10 = property_scaling.apply_transform(pd.Series([1.0, 100.0]), property_scaling.LOG10)
    assert list(log10) == pytest.approx([0.0, 2.0])

    logit = property_scaling.apply_transform(
        pd.Series([50.0, 90.0]), property_scaling.LOGIT
    )
    assert logit.iloc[0] == pytest.approx(0.0)              # 50% -> 0
    assert logit.iloc[1] == pytest.approx(np.log10(9.0))    # 90% -> log10(9)


def test_non_positive_values_become_missing_rather_than_substituted():
    out = property_scaling.apply_transform(
        pd.Series([1.0, 0.0, -5.0]), property_scaling.LOG10
    )
    assert out.notna().sum() == 1
    assert out.iloc[0] == pytest.approx(0.0)


def test_logit_is_finite_at_the_bounds():
    """A reported 0% or 100% must not become an infinity."""
    out = property_scaling.apply_transform(
        pd.Series([0.0, 100.0]), property_scaling.LOGIT
    )
    assert np.isfinite(out).all()


# -------------------------------------------------------------- standardisation
def test_standardise_centres_and_scales():
    values, centre, spread = property_scaling.standardise(pd.Series([1.0, 2.0, 3.0]))
    assert centre == pytest.approx(2.0)
    assert spread == pytest.approx(1.0)
    assert values.mean() == pytest.approx(0.0)
    assert values.std(ddof=1) == pytest.approx(1.0)


@pytest.mark.parametrize("constant", [
    [7.0, 7.0, 7.0],            # exactly equal
    [0.0, 0.0, 0.0],            # exactly equal, and centred on zero
    [0.1, 0.1, 0.1],            # sample sd of 1.7e-17, not 0
    [1e8, 1e8, 1e8],            # sample sd of 1.5e-8, not 0
    [0.1, 0.1 + 5e-17, 0.1],    # differing only in the last bits
])
def test_a_property_with_no_spread_is_not_standardised(constant):
    """Zero variance would otherwise write zeros that look like measurements.

    Including variance that is only rounding error: dividing by the 1.7e-17
    that three measurements of 0.1 have for a sample standard deviation turned
    the error into three identical z scores of -0.82.
    """
    values, _, spread = property_scaling.standardise(pd.Series(constant))
    assert spread is None
    assert values.isna().all()


@pytest.mark.parametrize("varying,expected", [
    ([1e-20, 2e-20, 3e-20], [-1.0, 0.0, 1.0]),      # tiny, but a factor of 3
    ([1.0, 1.0000001, 1.0000002], [-1.0, 0.0, 1.0]),
])
def test_a_genuinely_small_spread_is_still_standardised(varying, expected):
    """The negligible-spread test is relative: magnitude is not variation."""
    values, _, spread = property_scaling.standardise(pd.Series(varying))
    assert spread is not None
    assert list(values) == pytest.approx(expected)


# ---------------------------------------------------------------- the columns
def _pivot() -> pd.DataFrame:
    return pd.DataFrame(
        {"1 Sol nM none": [10.0, 100.0, 1000.0], "2 LogD none none": [1.0, 2.0, 3.0]},
        index=pd.Index(["M1", "M2", "M3"], name="molregno"),
    )


def test_identity_properties_get_no_duplicate_log_column():
    transforms = {"1 Sol nM none": property_scaling.LOG10,
                  "2 LogD none none": property_scaling.IDENTITY}
    out, report = property_scaling.scaled_columns(_pivot(), transforms)
    assert "1 Sol nM none__log" in out.columns
    assert "2 LogD none none__log" not in out.columns     # would equal the raw column
    assert {"1 Sol nM none__z", "2 LogD none none__z"} <= set(out.columns)
    assert report["1 Sol nM none__z"]["transform"] == property_scaling.LOG10


def test_raw_values_are_preserved_unchanged():
    """The human-readable value survives alongside the scaled ones."""
    transforms = {"1 Sol nM none": property_scaling.LOG10,
                  "2 LogD none none": property_scaling.IDENTITY}
    out, _ = property_scaling.scaled_columns(_pivot(), transforms)
    assert list(out["1 Sol nM none"]) == [10.0, 100.0, 1000.0]


def test_z_is_standardised_on_the_transformed_scale():
    """log first, then standardise: the sd of raw nM is not a useful unit."""
    transforms = {"1 Sol nM none": property_scaling.LOG10,
                  "2 LogD none none": property_scaling.IDENTITY}
    out, report = property_scaling.scaled_columns(_pivot(), transforms)
    # log10 of 10/100/1000 is 1/2/3, so the centre is 2 and the spread is 1.
    assert report["1 Sol nM none__z"]["centre"] == pytest.approx(2.0)
    assert report["1 Sol nM none__z"]["spread"] == pytest.approx(1.0)
    assert list(out["1 Sol nM none__z"]) == pytest.approx([-1.0, 0.0, 1.0])


def test_unknown_scale_is_rejected():
    with pytest.raises(ValueError, match="Unknown property scale"):
        property_scaling.scaled_columns(_pivot(), {}, scales=("raw", "rank"))
    with pytest.raises(ValueError, match="Unknown property scale"):
        Settings(property_scales=("raw", "rank"))


# --------------------------------------------------------------- name round trip
@pytest.mark.parametrize("base,scale", [
    ("1_Sol_nM_none", "raw"), ("1_Sol_nM_none", "log"), ("1_Sol_nM_none", "z"),
])
def test_scale_round_trips_through_the_property_name(base, scale):
    written = f"{base}{property_scaling.SCALE_SUFFIX[scale]}"
    assert property_scaling.split_scale(written) == (base, scale)


def test_annotation_adds_base_property_and_scale():
    frame = pd.DataFrame({"property_name": ["a", "a__log", "a__z"], "avg": [1.0, 2.0, 3.0]})
    out = property_scaling.annotate_property_scale(frame)
    assert list(out["base_property"]) == ["a", "a", "a"]
    assert list(out["scale"]) == ["raw", "log", "z"]


# ------------------------------------------------------------ the properties file
def _assay_frame() -> pd.DataFrame:
    """Two assays: one log-normal concentration, one already-log quantity."""
    rows = []
    for i, molregno in enumerate(["M1", "M2", "M3", "M4"]):
        rows.append({"molregno": molregno, "canonical_smiles": "C" * (i + 2),
                     "standard_value": 10.0 ** (i + 1), "standard_relation": "=",
                     "standard_type": "Solubility", "standard_units": "nM",
                     "assay_concat": "1 Solubility nM none"})
        rows.append({"molregno": molregno, "canonical_smiles": "C" * (i + 2),
                     "standard_value": 1.0 + i, "standard_relation": "=",
                     "standard_type": "LogD7.4", "standard_units": None,
                     "assay_concat": "2 LogD7.4 none none"})
    return pd.DataFrame(rows)


def test_properties_file_carries_every_scale(tmp_path):
    settings = Settings(temp_dir=tmp_path)
    path = mmpdb_utils.write_properties_file(_assay_frame(), settings)
    header = path.read_text().splitlines()[0].split("\t")
    assert header[0] == "ID"
    assert "1_Solubility_nM_none" in header            # raw, human-readable
    assert "1_Solubility_nM_none__log" in header       # log10 of a concentration
    assert "1_Solubility_nM_none__z" in header         # standardised
    assert "2_LogD7.4_none_none" in header
    assert "2_LogD7.4_none_none__log" not in header    # already logarithmic
    assert "2_LogD7.4_none_none__z" in header


def test_properties_file_can_be_limited_to_one_scale(tmp_path):
    settings = Settings(temp_dir=tmp_path, property_scales=("raw",))
    path = mmpdb_utils.write_properties_file(_assay_frame(), settings)
    header = path.read_text().splitlines()[0].split("\t")
    assert not [name for name in header if name.endswith(("__log", "__z"))]


def test_an_override_reaches_the_writer_in_its_documented_form(tmp_path):
    """The whole path: an override as .env.example spells it, through the file.

    The frame's labels are sanitised inside the writer, so an override keyed
    on the label as ChEMBL reads it has to be sanitised too; it previously
    missed, and the chosen transform was applied regardless.
    """
    settings = Settings(
        temp_dir=tmp_path,
        property_transforms={"1 Solubility nM none": property_scaling.IDENTITY},
    )
    path = mmpdb_utils.write_properties_file(_assay_frame(), settings)
    header = path.read_text().splitlines()[0].split("\t")

    # identity: no log column, because it would duplicate the raw one ...
    assert "1_Solubility_nM_none__log" not in header
    # ... and the z column is then the raw values standardised, not the logs.
    report = json.loads(
        (settings.ensure_temp_dir() / mmpdb_utils.SCALING_FILENAME).read_text()
    )
    entry = report["columns"]["1_Solubility_nM_none__z"]
    assert entry["transform"] == property_scaling.IDENTITY
    assert entry["centre"] == pytest.approx(2777.5)   # mean of 10 .. 10000


def test_a_single_zero_keeps_the_log_scale_for_the_other_compounds(tmp_path):
    """Transform choice and scaling together, on a column holding a zero."""
    frame = _assay_frame()
    sol = frame["assay_concat"] == "1 Solubility nM none"
    frame.loc[frame.index[sol][0], "standard_value"] = 0.0     # below detection

    settings = Settings(temp_dir=tmp_path)
    path = mmpdb_utils.write_properties_file(frame, settings)
    rows = [line.split("\t") for line in path.read_text().splitlines()]
    log_column = rows[0].index("1_Solubility_nM_none__log")
    values = [row[log_column] for row in rows[1:]]

    # The zero has no logarithm and is written as mmpdb's 'no value'; the
    # measurements that do have one keep it, rather than the whole column
    # falling back to the raw nM values.
    assert values.count("*") == 1
    assert sorted(float(v) for v in values if v != "*") == pytest.approx([2.0, 3.0, 4.0])
    report = json.loads(
        (settings.ensure_temp_dir() / mmpdb_utils.SCALING_FILENAME).read_text()
    )
    assert report["columns"]["1_Solubility_nM_none__z"]["transform"] == (
        property_scaling.LOG10
    )


@pytest.mark.parametrize("constant", [2.0, 0.1])
def test_a_build_with_no_property_columns_says_what_to_do(tmp_path, constant):
    """mmpdb index exits 1 on a file of IDs; say so before it gets that far.

    ``0.1`` is the case where the column is constant only to within
    floating-point error: its sample standard deviation is not zero, so the
    ``z`` column was written as identical scores rather than left out.
    """
    logd_only = _assay_frame()
    logd_only = logd_only[logd_only["standard_type"] == "LogD7.4"]

    # Nothing to put on a log scale: every property is already logarithmic.
    with pytest.raises(ValueError, match=r"--property-scale raw"):
        mmpdb_utils.write_properties_file(
            logd_only, Settings(temp_dir=tmp_path, property_scales=("log",))
        )

    # Nothing to standardise: the one property takes a single value.
    flat = logd_only.copy()
    flat["standard_value"] = constant
    with pytest.raises(ValueError, match=r"--property-scale raw"):
        mmpdb_utils.write_properties_file(
            flat, Settings(temp_dir=tmp_path, property_scales=("z",))
        )


def test_scaling_report_records_the_parameters(tmp_path):
    """Written out so a model can refit the standardisation on its train split."""
    settings = Settings(temp_dir=tmp_path)
    mmpdb_utils.write_properties_file(_assay_frame(), settings)
    report = json.loads(
        (settings.ensure_temp_dir() / mmpdb_utils.SCALING_FILENAME).read_text()
    )
    entry = report["columns"]["1_Solubility_nM_none__z"]
    assert entry["transform"] == property_scaling.LOG10
    assert entry["centre"] == pytest.approx(2.5)     # log10 of 10,100,1000,10000
    assert entry["spread"] == pytest.approx(1.2909944487358056)
    assert "training split" in report["note"]


# -------------------------------------------------------------------- provenance
def test_digest_covers_the_scales(tmp_path, chembl_db):
    """A database built with fewer scales is not a substitute for one with more."""
    all_scales = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    raw_only = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path,
                        property_scales=("raw",))
    assert mmpdb_utils.provenance_digest(
        mmpdb_utils.provenance_record(["CHEMBL1"], all_scales)
    ) != mmpdb_utils.provenance_digest(
        mmpdb_utils.provenance_record(["CHEMBL1"], raw_only)
    )


def test_digest_covers_a_transform_override(tmp_path, chembl_db):
    plain = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path)
    overridden = Settings(chembl_sqlite_db=chembl_db, temp_dir=tmp_path,
                          property_transforms={"1 CL nM none": "identity"})
    assert mmpdb_utils.provenance_digest(
        mmpdb_utils.provenance_record(["CHEMBL1"], plain)
    ) != mmpdb_utils.provenance_digest(
        mmpdb_utils.provenance_record(["CHEMBL1"], overridden)
    )


# ------------------------------------------------------- end to end, numerically
def test_statistics_on_the_z_scale_are_the_raw_statistics_in_standard_deviations(
    tmp_path_factory, sample_smiles
):
    """The whole chain: for an identity transform, avg(z) * spread == avg(raw).

    This is the invariant that makes the z scale an effect size. It also
    checks that the scaled columns reach mmpdb as real properties rather than
    being dropped or mangled on the way.
    """
    temp_dir = tmp_path_factory.mktemp("scaled")
    settings = Settings(temp_dir=temp_dir, cpu_cores=1)
    rows = []
    for i, (smiles, name) in enumerate(sample_smiles, start=1):
        rows.append({"molregno": name, "canonical_smiles": smiles,
                     "standard_value": 2.0 + i * 0.3, "standard_relation": "=",
                     "standard_type": "LogD7.4", "standard_units": None,
                     "assay_concat": "1 LogD7.4 none none"})
    frame = pd.DataFrame(rows)

    fragdb = mmpdb_utils.run_smiles_fragment(frame, settings)
    database = mmpdb_utils.run_mmpdb_index(frame, settings, fragdb_file=fragdb)
    edges = mmpdb_utils.export_graph_elements(database, settings)[
        "get_fragment_fragment_edges"
    ]

    report = json.loads((temp_dir / mmpdb_utils.SCALING_FILENAME).read_text())
    spread = report["columns"]["1_LogD7.4_none_none__z"]["spread"]

    raw = edges[edges["scale"] == "raw"].set_index("rule_key")["avg"]
    standardised = edges[edges["scale"] == "z"].set_index("rule_key")["avg"]
    assert not raw.empty and not standardised.empty

    compared = 0
    for key, value in standardised.items():
        raw_key = key.replace("|1_LogD7.4_none_none__z", "|1_LogD7.4_none_none")
        if raw_key in raw.index:
            assert value * spread == pytest.approx(raw[raw_key], rel=1e-6)
            compared += 1
    assert compared, "no rule statistic could be compared across scales"


def test_faithfulness_at_the_lower_clipping_endpoint_is_one_sided():
    """0.1% collapses what is below it and nothing above it.

    ``0.1 / 100`` is exactly ``0.001``, so this endpoint is reachable from a
    percentage; the upper one is not, which the next test pins down.
    """
    lower = pd.Series([0.1])
    assert bool(property_scaling.is_order_faithful(
        lower, "logit", property_scaling.ABOVE).iloc[0])
    assert not bool(property_scaling.is_order_faithful(
        lower, "logit", property_scaling.BELOW).iloc[0])


def test_faithfulness_at_the_upper_clipping_endpoint_is_the_mirror():
    """99.9% collapses what is above it and nothing below it.

    An earlier version of this asserted that 99.9% was faithful in neither
    direction, because ``99.9 / 100`` is ``0.9990000000000001`` and so sits a
    representable step above the clip point. That is true of the division and
    false of the data: no percentage lies between the two, so every smaller
    percentage still maps strictly lower. The comparison is therefore made in
    percentage units, where ``100 - 100 * eps`` is exactly 99.9.
    """
    upper = pd.Series([99.9])
    assert bool(property_scaling.is_order_faithful(
        upper, "logit", property_scaling.BELOW).iloc[0])
    assert not bool(property_scaling.is_order_faithful(
        upper, "logit", property_scaling.ABOVE).iloc[0])
    assert 100.0 - 100.0 * property_scaling._LOGIT_EPS == 99.9


def test_faithfulness_agrees_with_what_the_transform_actually_does():
    """The predicate, checked against ``apply_transform`` rather than argued for.

    Both endpoint mistakes on this change came from reasoning about the
    arithmetic instead of running it, in opposite directions. ``delta`` is far
    above a representable step -- at which the logit's *output* can round to the
    same double in the interior, which is resolution and not collapse -- and far
    below any real measurement's precision.
    """
    delta = 1e-6
    for value in (0.0, 0.05, 0.0999, 0.1, 0.1001, 0.2, 1.0, 50.0, 99.0,
                  99.8999, 99.9, 99.9001, 99.95, 100.0):
        transformed = property_scaling.apply_transform(
            pd.Series([value - delta, value, value + delta]), "logit"
        )
        for direction, actual in (
            (property_scaling.ABOVE, transformed.iloc[2] > transformed.iloc[1]),
            (property_scaling.BELOW, transformed.iloc[0] < transformed.iloc[1]),
        ):
            assert bool(property_scaling.is_order_faithful(
                pd.Series([value]), "logit", direction).iloc[0]
            ) == bool(actual), (value, direction)


def test_beyond_a_clipping_endpoint_neither_direction_is_faithful():
    """Past the endpoint the values collapse whichever way the bound points."""
    for value in (0.05, 99.95, 105.0, -1.0):
        for direction in (property_scaling.ABOVE, property_scaling.BELOW):
            assert not bool(property_scaling.is_order_faithful(
                pd.Series([value]), "logit", direction).iloc[0]), (value, direction)


def test_a_direction_is_required_rather_than_defaulted():
    """Defaulting it would silently answer the conservative question."""
    with pytest.raises(ValueError, match="direction must be"):
        property_scaling.is_order_faithful(pd.Series([50.0]), "logit", "either")
