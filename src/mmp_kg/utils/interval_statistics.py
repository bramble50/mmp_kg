"""Gaussian likelihood for rule differences with one-sided observations.

This is a descriptive analysis of a complete build. Its outputs depend on
the labels, including any held-out pairs, and must stay out of ML exports.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

import numpy as np


@dataclass(frozen=True)
class Fit:
    """A finite maximum, or the reason no estimate can be given."""

    status: str
    estimate: float | None = None
    sigma: float | None = None
    lr_p: float | None = None


def _loss(params, points, limits, signs):
    """Negative log likelihood and gradient in (mean / sigma, 1 / sigma).

    This parametrisation gives a convex objective. Omit only the constant
    normal density factor, common to both fits. Positive signs are upper
    limits, negative signs use the reflected CDF for survival probabilities.
    """
    from scipy.special import log_ndtr

    eta, precision = params
    residual = points * precision - eta
    z = signs * (limits * precision - eta)
    log_cdf = log_ndtr(z)
    mills = signs * np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_cdf)
    loss = 0.5 * (residual @ residual) - len(points) * np.log(precision) - log_cdf.sum()
    gradient = np.array(
        [
            -residual.sum() + mills.sum(),
            residual @ points - len(points) / precision - mills @ limits,
        ]
    )
    return loss, gradient


def fit(points, upper, lower, *, test=False) -> Fit:
    """Fit the location and spread, optionally profiling the zero-mean null.

    Without a point or conflicting bounds there is no unique location.
    With identical points satisfying every limit the likelihood diverges
    as the spread tends to zero. Neither case justifies a numerical fit.
    """
    from scipy.optimize import minimize
    from scipy.stats import chi2

    x = np.asarray(points, dtype=float)
    limits = np.asarray([*upper, *lower], dtype=float)
    signs = np.repeat([1.0, -1.0], [len(upper), len(lower)])
    floor, ceiling = max(lower, default=-np.inf), min(upper, default=np.inf)
    if not len(x) and not len(limits):
        return Fit("no information")
    if not len(x) and floor <= ceiling:
        return Fit("bounds only, no unique maximum")
    # With conflicting limits alone, the profiled loss at zero precision
    # has slope proportional to mean(lower) - mean(upper). By convexity a
    # non-negative slope puts the optimum at infinite spread, even if the
    # optimiser stops just inside the boundary.
    # statistics.mean accumulates float ratios exactly before rounding, so
    # permuting CSV rows cannot change which side of the boundary we use.
    if not len(x) and mean(upper) <= mean(lower):
        return Fit("unbounded spread")
    if not len(limits):
        return Fit("exact only", float(x.mean()), float(x.std()) or None)
    # Only identical points permit collapse. An absolute tolerance would
    # turn a change of units into a change in which rules are estimable.
    if len(x) and np.all(x == x[0]) and floor <= x[0] <= ceiling:
        return Fit("no finite spread")
    # Centre and scale for conditioning. This is undone before reporting.
    centre = x.mean() if len(x) else (floor + ceiling) / 2
    unit = max(x.std() if len(x) else 0, floor - centre, centre - ceiling)
    args = ((x - centre) / unit, (limits - centre) / unit, signs)
    result = minimize(
        _loss,
        [0.0, 1.0],
        args=args,
        jac=True,
        bounds=[(None, None), (1e-12, None)],
        options={"ftol": 1e-13},
    )
    if not len(x) and result.x[1] <= 1e-12:
        return Fit("unbounded spread")
    if not result.success or result.x[1] <= 1e-12 or not np.isfinite(result.fun):
        raise ArithmeticError((result, x, limits, signs))
    eta, precision = result.x
    p = None
    if test:
        null = minimize(
            _loss,
            [0.0, precision],
            args=(x / unit, limits / unit, signs),
            jac=True,
            bounds=[(0.0, 0.0), (1e-12, None)],
            options={"ftol": 1e-13},
        )
        if not null.success or not np.isfinite(null.fun) or null.fun < result.fun - 1e-8:
            raise ArithmeticError((null, x, limits, signs))
        p = float(chi2.sf(max(0.0, 2 * (null.fun - result.fun)), 1))
    return Fit("fitted", float(centre + unit * eta / precision), float(unit / precision), p)


def oriented(a, b, kind, value):
    """Return the point or inequality in the direction of the stored rule."""
    if a <= b:
        return kind, value
    return {"upper": "lower", "lower": "upper", "point": "point"}[kind], -value


def compare(points, upper, lower, avg, p_value, paired_t):
    """Separate changes of test from changes due to additional evidence."""
    if points and not np.isclose(np.mean(points), avg, rtol=1e-9, atol=1e-9):
        raise ValueError("Point mean disagrees with the stored rule direction")
    test = (
        p_value is not None
        and paired_t is not None
        and np.isfinite([p_value, paired_t]).all()
        and len(points) > 1
        and np.std(points) > 0
        and bool(upper or lower)
    )
    result = fit(points, upper, lower, test=test)
    exact_p = None
    change = magnitude = None
    if result.estimate is not None and avg is not None:
        change = result.estimate - avg
        magnitude = abs(result.estimate) - abs(avg)
    if result.lr_p is not None:
        from scipy.stats import chi2

        ratio = np.mean(points) / np.std(points)
        exact_p = float(chi2.sf(len(points) * np.log1p(ratio**2), 1))
    return {
        "status": result.status,
        "estimate": result.estimate,
        "sigma": result.sigma,
        "change": change,
        "magnitude_change": magnitude,
        "exact_lr_p": exact_p,
        "interval_lr_p": result.lr_p,
    }


def normality(points):
    """Shapiro–Wilk screen for a non-constant exact sample of eligible size."""
    if 3 <= len(points) <= 5000 and np.ptp(points) > 0:
        from scipy.stats import shapiro

        w, p = shapiro(points)
        return float(w), float(p)
    return None, None
