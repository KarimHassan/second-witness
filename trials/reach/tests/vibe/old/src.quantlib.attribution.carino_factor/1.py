import numpy as np
import pytest

from src.quantlib.attribution import carino_factor


@pytest.mark.parametrize(
    "rp, rb, expected",
    [
        # (ln 1.10 - ln 1.05) / 0.05 = (0.0953101798 - 0.0487901642) / 0.05
        (0.10, 0.05, 0.9304003126978564),
        # (ln 2 - ln 1) / 1 = ln 2
        (1.0, 0.0, 0.6931471805599453),
        # (ln 1 - ln 0.5) / 0.5 = 2 ln 2
        (0.0, -0.5, 1.3862943611198906),
        # (ln 0.8 - ln 1.25) / -0.45 = ln(0.64) / -0.45
        (-0.20, 0.25, np.log(0.64) / -0.45),
        # (ln 4 - ln 0.5) / 3.5 = ln 8 / 3.5
        (3.0, -0.5, np.log(8.0) / 3.5),
    ],
)
def test_distinct_returns_use_log_ratio(rp, rb, expected):
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "r, expected",
    [
        (0.0, 1.0),           # 1 / 1
        (0.25, 0.8),          # 1 / 1.25
        (-0.5, 2.0),          # 1 / 0.5
        (1.0, 0.5),           # 1 / 2
        (0.05, 1.0 / 1.05),   # 1 / 1.05
        (-0.99, 100.0),       # 1 / 0.01
    ],
)
def test_equal_returns_give_analytic_limit(r, expected):
    assert carino_factor(r, r) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("gap", [1e-15, 1e-12, 1e-10, -1e-12, -1e-10])
def test_nearly_equal_returns_stay_accurate(gap):
    rb = 0.05
    rp = rb + gap
    # symmetric form: 2 / ((1 + rp) + (1 + rb)); its second-order error is negligible here
    expected = 2.0 / ((1.0 + rp) + (1.0 + rb))
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("gap", [1e-8, 1e-6, 1e-4, -1e-6])
def test_small_gap_matches_true_value(gap):
    rb = 0.05
    rp = rb + gap
    # series of the log ratio about the midpoint m: (1 / (1 + m)) * (1 + h^2 / (3 (1 + m)^2)),
    # where h = (rp - rb) / 2
    m = (rp + rb) / 2.0
    h = (rp - rb) / 2.0
    expected = (1.0 + h**2 / (3.0 * (1.0 + m) ** 2)) / (1.0 + m)
    assert carino_factor(rp, rb) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("rp, rb", [(0.10, 0.05), (-0.3, 0.4), (0.02, -0.01)])
def test_factor_is_symmetric_in_its_arguments(rp, rb):
    # swapping rp and rb negates both numerator and denominator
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


# LOOKS WRONG: 2 / ((1 + Rp) + (1 + Rb)) is called an "equivalent" form, but I would expect "approximation near Rp = Rb", since it equals the log ratio only in the limit and differs for distinct returns (0.930233 against 0.930400 at 10% and 5%).
