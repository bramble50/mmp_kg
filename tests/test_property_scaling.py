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


def test_a_property_with_no_spread_is_not_standardised():
    """Zero variance would otherwise write zeros that look like measurements."""
    values, _, spread = property_scaling.standardise(pd.Series([7.0, 7.0, 7.0]))
    assert spread is None
    assert values.isna().all()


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
