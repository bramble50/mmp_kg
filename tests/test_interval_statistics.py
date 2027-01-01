"""Checks for rule-level Gaussian interval regression."""

import numpy as np
import pytest
from scipy.stats import norm

from mmp_kg.utils.interval_statistics import _loss, compare, fit, normality, oriented


def test_rule_reversal_flips_both_sign_and_side():
    assert oriented("9", "10", "lower", 4) == ("upper", -4)
    assert oriented("9", "10", "upper", -2) == ("lower", 2)
    assert oriented("9", "10", "point", 1) == ("point", -1)
    assert oriented("10", "9", "upper", 4) == ("upper", 4)


def test_tail_likelihood_and_gradient():
    args = np.array([1.0, 3.0]), np.array([-80.0, 40.0]), np.array([1.0, -1.0])
    params = np.array([0.2, 0.8])
    loss, gradient = _loss(params, *args)
    expected = 0.5 * (0.6**2 + 2.2**2) - 2 * np.log(0.8) - norm.logcdf(-64.2) - norm.logsf(31.8)
    assert np.isfinite(loss) and loss == pytest.approx(expected, rel=1e-9)
    for i, step in enumerate(np.eye(2) * 1e-5):
        difference = _loss(params + step, *args)[0] - _loss(params - step, *args)[0]
        assert gradient[i] == pytest.approx(difference / 2e-5, rel=1e-7)


def test_chlorine_example_and_likelihood_control():
    x = [-17.5, -11.61, -5.67]
    out = compare(x, [-4, -3, -2], [], np.mean(x), 0.0769, -3.395)
    assert out["estimate"] == pytest.approx(-11.88915438, rel=1e-6)
    assert out["change"] == pytest.approx(-0.295821, abs=1e-5)
    assert out["magnitude_change"] == pytest.approx(-out["change"])
    assert out["exact_lr_p"] == pytest.approx(0.0166387, rel=1e-5)
    assert out["interval_lr_p"] == pytest.approx(0.000971813, rel=1e-5)
    reflected = fit([-v for v in x], [], [4, 3, 2])
    assert reflected.estimate == pytest.approx(-out["estimate"], rel=1e-9)


def test_nonidentifiable_groups_stay_missing():
    assert fit([], [], []).estimate is None
    assert fit([], [3], [1]).estimate is None
    assert fit([], [1], [3]).estimate is None
    assert fit([2, 2], [3], []).estimate is None
    assert fit([2], [1], []).estimate < 2
    assert fit([1, 3], [], []).estimate == pytest.approx(2)


def test_null_statistics_are_excluded_separately():
    for p, t in [(None, -2), (0.1, None)]:
        result = compare([1, 2], [0], [], 1.5, p, t)
        assert result["interval_lr_p"] is None and result["exact_lr_p"] is None
    with pytest.raises(ValueError, match="direction"):
        compare([1, 2], [0], [], -1.5, None, None)


def test_normality_screen_flags_asymmetry():
    assert normality([1, 2]) == (None, None)
    assert normality([1, 1, 1]) == (None, None)
    w, p = normality([0, 0, 0, 0, 0, 0, 100])
    assert w < 0.7 and p < 0.01


def test_export_join_and_multiple_testing(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    import pandas as pd

    def write(name, header, rows):
        (tmp_path / f"get_{name}.csv").write_text(header + "\n" + rows)

    header = "start_id,end_id,scale,document_key,property_name,"
    write("compound_property_delta_edges", header + "delta", "a,b,raw,doc,p,1\na,c,raw,doc,p,3\n")
    write("compound_property_delta_bounds", header + "direction,bound", "a,d,raw,doc,p,lower,5\n")
    write(
        "compound_measured_pair_edges",
        "start_id,end_id,rule_environment_key",
        "b,a,r\nc,a,r\nd,a,r\nb,a,s\nc,a,s\nd,a,s\n",
    )
    stats = (
        "rule_key,property_name,scale,radius,document_key,count,censored_pairs,avg,paired_t,p_value"
    )
    write(
        "fragment_fragment_edges",
        stats,
        "r|p,p,raw,0,doc,2,1,-2,-2,.1\ns|p,p,raw,1,doc,2,1,-2,-2,.4\n",
    )
    write("censored_rule_environment_edges", stats, "")
    output = tmp_path / "analysis"
    script = Path(__file__).resolve().parents[1] / "tools" / "interval_statistics.py"
    subprocess.run([sys.executable, script, tmp_path, output], check=True)
    rows = pd.read_csv(output / "tests.csv")
    assert rows.upper.tolist() == [1, 1]
    assert (rows.estimate < -2).all()
    assert rows.p_value_bh.tolist() == pytest.approx([0.2, 0.4])
    assert pd.read_csv(output / "movement.csv").larger.tolist() == [2]


def test_conflicting_bounds_at_zero_precision():
    boundary = fit([], [0, 2], [1])
    assert boundary.status == "unbounded spread"
    assert boundary.estimate is None and boundary.sigma is None
    interior = fit([], [0, 4], [1])
    assert interior.status == "fitted"
    assert interior.estimate == pytest.approx(-0.236985, abs=1e-4)
    assert interior.sigma == pytest.approx(3.862436, rel=1e-4)


def test_changing_units_preserves_the_likelihood_test():
    reference = fit([1, 1.5], [3], [], test=True)
    factor = 1e-13
    scaled = fit([factor, 1.5 * factor], [3 * factor], [], test=True)
    assert scaled.status == reference.status == "fitted"
    assert scaled.estimate / factor == pytest.approx(reference.estimate, rel=1e-9)
    assert scaled.sigma / factor == pytest.approx(reference.sigma, rel=1e-9)
    assert scaled.lr_p == pytest.approx(reference.lr_p, rel=1e-9)


def test_equal_mean_limits_are_independent_of_row_order():
    from itertools import permutations

    limits = [0.1, 1.0, 1.3]
    for upper in permutations(limits):
        for lower in permutations(limits):
            result = fit([], upper, lower)
            assert result.status == "unbounded spread"
            assert result.estimate is None and result.sigma is None
