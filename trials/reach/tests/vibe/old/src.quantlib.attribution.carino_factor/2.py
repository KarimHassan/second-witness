import math

import numpy as np
import pytest

from src.quantlib.attribution import carino_factor


@pytest.mark.parametrize(
    "rp, rb, expected",
    [
        # (ln 1.10 - ln 1.05) / (0.10 - 0.05) = ln(1.10/1.05) / 0.05
        (0.10, 0.05, math.log(1.10 / 1.05) / 0.05),
        # (ln 1.05 - ln 1.10) / (0.05 - 0.10) = same ratio as above
        (0.05, 0.10, math.log(1.10 / 1.05) / 0.05),
        # (ln 0.90 - ln 0.80) / (-0.10 - -0.20) = ln(1.125) / 0.10
        (-0.10, -0.20, math.log(1.125) / 0.10),
        # (ln 1.20 - ln 0.85) / (0.20 - -0.15) = ln(1.20/0.85) / 0.35
        (0.20, -0.15, math.log(1.20 / 0.85) / 0.35),
        # (ln 2 - ln 1) / (1 - 0) = ln 2
        (1.0, 0.0, math.log(2.0)),
        # (ln 4 - ln 0.5) / (3 - -0.5) = ln 8 / 3.5
        (3.0, -0.5, math.log(8.0) / 3.5),
        # (ln 0.01 - ln 1) / (-0.99 - 0) = ln 100 / 0.99
        (-0.99, 0.0, math.log(100.0) / 0.99),
    ],
)
def test_distinct_returns_match_log_ratio(rp, rb, expected):
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "r, expected",
    [
        (0.0, 1.0),       # 1 / (1 + 0) = 1
        (0.25, 0.8),      # 1 / 1.25 = 0.8
        (-0.5, 2.0),      # 1 / 0.5 = 2
        (1.0, 0.5),       # 1 / 2 = 0.5
        (-0.99, 100.0),   # 1 / 0.01 = 100
        (0.07, 1 / 1.07), # 1 / 1.07
    ],
)
def test_equal_returns_use_analytic_limit(r, expected):
    assert carino_factor(r, r) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("base", [-0.5, 0.0, 0.05, 1.0])
@pytest.mark.parametrize("gap", [1e-15, 1e-12, 1e-10, -1e-12])
def test_near_coincidence_is_accurate(base, gap):
    rp = base + gap
    # symmetric form: 2 / ((1 + rp) + (1 + base)); its error is O(gap^2)
    expected = 2.0 / ((1.0 + rp) + (1.0 + base))
    assert carino_factor(rp, base) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("gap", [1e-7, 1e-6, 1e-5])
def test_small_gap_is_accurate(gap):
    rp, rb = 0.05 + gap, 0.05
    # 2 / (2 + rp + rb); differs from the log ratio by about gap^2 / 12
    expected = 2.0 / (2.0 + rp + rb)
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("rp, rb", [(0.12, -0.03), (-0.4, 0.3), (0.010001, 0.01)])
def test_factor_is_symmetric_in_its_arguments(rp, rb):
    # swapping flips the sign of both numerator and denominator
    assert carino_factor(rp, rb) == pytest.approx(carino_factor(rb, rp), rel=1e-10)


def test_numpy_scalar_inputs():
    # ln(1.02 / 1.01) / (0.02 - 0.01)
    expected = math.log(1.02 / 1.01) / 0.01
    result = carino_factor(np.float64(0.02), np.float64(0.01))
    assert result == pytest.approx(expected, rel=1e-11)


@pytest.mark.parametrize("bad", [-1.0, -1.5, np.nan, np.inf, -np.inf])
def test_invalid_portfolio_return_raises(bad):
    with pytest.raises(ValueError):
        carino_factor(bad, 0.05)


@pytest.mark.parametrize("bad", [-1.0, -1.5, np.nan, np.inf, -np.inf])
def test_invalid_benchmark_return_raises(bad):
    with pytest.raises(ValueError):
        carino_factor(0.05, bad)


@pytest.mark.parametrize("bad", [-1.0, -2.0, np.nan, np.inf])
def test_equal_invalid_returns_raise(bad):
    with pytest.raises(ValueError):
        carino_factor(bad, bad)
