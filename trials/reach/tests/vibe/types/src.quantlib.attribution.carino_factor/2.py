import numpy as np
import pytest

from src.quantlib.attribution import carino_factor


@pytest.mark.parametrize(
    "rp, rb, expected",
    [
        # (ln(1.10) - ln(1.05)) / (0.10 - 0.05) = ln(1.10 / 1.05) / 0.05
        (0.10, 0.05, np.log(1.10 / 1.05) / 0.05),
        # (ln(2) - ln(1)) / (1 - 0) = ln(2)
        (1.0, 0.0, np.log(2.0)),
        # (ln(0.5) - ln(1)) / (-0.5 - 0) = -ln(2) / -0.5 = 2 ln(2)
        (-0.5, 0.0, 2.0 * np.log(2.0)),
        # (ln(1.5) - ln(0.5)) / (0.5 - (-0.5)) = ln(3) / 1
        (0.5, -0.5, np.log(3.0)),
        # (ln(0.8) - ln(0.9)) / (-0.2 - (-0.1)) = ln(0.8 / 0.9) / -0.1
        (-0.2, -0.1, np.log(0.8 / 0.9) / -0.1),
        # (ln(4) - ln(1)) / (3 - 0) = ln(4) / 3
        (3.0, 0.0, np.log(4.0) / 3.0),
        # (ln(0.01) - ln(1)) / (-0.99 - 0) = ln(100) / 0.99
        (-0.99, 0.0, np.log(100.0) / 0.99),
    ],
)
def test_distinct_returns_use_log_difference_ratio(rp, rb, expected):
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "r, expected",
    [
        # 1 / (1 + 0) = 1
        (0.0, 1.0),
        # 1 / (1 + 0.25) = 0.8
        (0.25, 0.8),
        # 1 / (1 - 0.5) = 2
        (-0.5, 2.0),
        # 1 / (1 + 1) = 0.5
        (1.0, 0.5),
        # 1 / (1 - 0.99) = 100
        (-0.99, 100.0),
    ],
)
def test_equal_returns_give_analytic_limit(r, expected):
    assert carino_factor(r, r) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("rb", [-0.5, 0.0, 0.05, 1.0])
@pytest.mark.parametrize("gap", [1e-15, 1e-12, 1e-10, 1e-8, -1e-10])
def test_nearly_equal_returns_stay_accurate(rb, gap):
    rp = rb + gap
    # 2 / ((1 + Rp) + (1 + Rb)); differs from the exact ratio only by O(gap^2)
    expected = 2.0 / ((1.0 + rp) + (1.0 + rb))
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("rp, rb", [(0.10, 0.05), (-0.3, 0.4), (0.0, 1.0)])
def test_factor_is_symmetric_in_its_arguments(rp, rb):
    # (ln a - ln b) / (a - b) = (ln b - ln a) / (b - a)
    assert carino_factor(rp, rb) == pytest.approx(carino_factor(rb, rp), rel=1e-12)


@pytest.mark.parametrize("bad", [-1.0, -1.5, -10.0, np.nan, np.inf, -np.inf])
def test_invalid_portfolio_return_raises(bad):
    with pytest.raises(ValueError):
        carino_factor(bad, 0.05)


@pytest.mark.parametrize("bad", [-1.0, -1.5, -10.0, np.nan, np.inf, -np.inf])
def test_invalid_benchmark_return_raises(bad):
    with pytest.raises(ValueError):
        carino_factor(0.05, bad)


@pytest.mark.parametrize("bad", [-1.0, -2.0, np.nan, np.inf])
def test_equal_invalid_returns_raise(bad):
    with pytest.raises(ValueError):
        carino_factor(bad, bad)


# LOOKS WRONG: the symmetric form 2 / ((1 + Rp) + (1 + Rb)) is called "equivalent", but I would expect "approximation near coincidence", because it equals the log ratio only in the limit Rp = Rb and differs at second order otherwise.
