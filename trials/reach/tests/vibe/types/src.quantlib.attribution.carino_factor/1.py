import math

import numpy as np
import pytest

from src.quantlib.attribution import carino_factor


@pytest.mark.parametrize(
    "rp, rb, expected",
    [
        # (ln 1.10 - ln 1.05) / 0.05 = (0.0953101798043249 - 0.0487901641694320) / 0.05
        (0.10, 0.05, 0.930400312697858),
        # (ln 0.95 - ln 1.02) / -0.07 = (-0.0512932943875505 - 0.0198026272961797) / -0.07
        (-0.05, 0.02, 1.015656024053289),
        # (ln 2 - ln 1) / 1 = 0.693147180559945
        (1.0, 0.0, 0.693147180559945),
        # (ln 0.5 - ln 1.5) / -1 = ln 3 = 1.098612288668110
        (-0.5, 0.5, 1.098612288668110),
        # (ln 0.01 - ln 1) / -0.99 = 4.605170185988092 / 0.99
        (-0.99, 0.0, 4.605170185988092 / 0.99),
    ],
)
def test_distinct_returns_use_log_difference_quotient(rp, rb, expected):
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "r, expected",
    [
        (0.0, 1.0),  # 1 / (1 + 0)
        (0.25, 0.8),  # 1 / 1.25
        (-0.20, 1.25),  # 1 / 0.8
        (1.0, 0.5),  # 1 / 2
        (-0.99, 100.0),  # 1 / 0.01
    ],
)
def test_equal_returns_give_analytic_limit(r, expected):
    assert carino_factor(r, r) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("gap", [1e-6, 1e-8, 1e-10, 1e-12, 1e-15])
@pytest.mark.parametrize("base", [-0.5, 0.0, 0.07, 2.0])
def test_near_coincident_returns_stay_accurate(base, gap):
    rp = base + gap
    rb = base
    # 2 / ((1 + Rp) + (1 + Rb)); its error is of order gap**2, at most about 1e-12 here
    expected = 2.0 / ((1.0 + rp) + (1.0 + rb))
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize(
    "rp, rb",
    [(0.10, 0.05), (-0.05, 0.02), (-0.5, 0.5), (0.03, -0.04)],
)
def test_swapping_returns_leaves_factor_unchanged(rp, rb):
    # both numerator and denominator change sign, so the quotient is the same
    assert carino_factor(rp, rb) == pytest.approx(carino_factor(rb, rp), rel=1e-12)


def test_factor_times_excess_return_equals_log_excess():
    rng = np.random.default_rng(12345)
    for rp, rb in rng.uniform(-0.6, 0.6, size=(200, 2)):
        # k * (Rp - Rb) = ln(1 + Rp) - ln(1 + Rb)
        expected = math.log1p(rp) - math.log1p(rb)
        actual = carino_factor(float(rp), float(rb)) * (rp - rb)
        assert actual == pytest.approx(expected, rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("bad", [-1.0, -1.5, -100.0])
def test_return_at_or_below_minus_one_raises(bad):
    with pytest.raises(ValueError):
        carino_factor(bad, 0.05)
    with pytest.raises(ValueError):
        carino_factor(0.05, bad)
    with pytest.raises(ValueError):
        carino_factor(bad, bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_return_raises(bad):
    with pytest.raises(ValueError):
        carino_factor(bad, 0.05)
    with pytest.raises(ValueError):
        carino_factor(0.05, bad)
    with pytest.raises(ValueError):
        carino_factor(bad, bad)


# LOOKS WRONG: `2 / ((1 + Rp) + (1 + Rb))` is called an "equivalent symmetric form", but I would expect it to be described as a near-coincidence approximation, because it equals the log quotient or its limit only when Rp = Rb (at Rp = 1, Rb = 0 it gives 0.6667 against ln 2 = 0.6931).
