import numpy as np
import pytest

from src.quantlib.fixedincome import dv01

# The default compounding is not documented, so value tests use ytm=0.
# There, price = sum of cash flows, and the first-order price change for 1bp is
# sum(t_i * CF_i) * 0.0001 under periodic, continuous or simple discounting.
# rel=1e-3 absorbs the second-order differences between those conventions.
REL = 1e-3


def test_one_year_zero_default_par():
    # 1,000,000 par * (100 * 1y / 100) * 0.0001 = 100
    result = dv01(100.0, 0.0, 0.0, 1)
    assert result == pytest.approx(100.0, rel=REL)


def test_ten_year_zero():
    # 1,000,000 * 10y * 0.0001 = 1000
    result = dv01(100.0, 0.0, 0.0, 10)
    assert result == pytest.approx(1000.0, rel=REL)


def test_two_year_annual_coupon_bond():
    # sum(t*CF) = 1*5 + 2*105 = 215; 1,000,000 * 215/100 * 0.0001 = 215
    result = dv01(100.0, 0.05, 0.0, 2)
    assert result == pytest.approx(215.0, rel=REL)


def test_two_year_semiannual_coupon_bond():
    # sum(t*CF) = 0.5*3 + 1*3 + 1.5*3 + 2*103 = 215
    # 1,000,000 * 215/100 * 0.0001 = 215
    result = dv01(100.0, 0.06, 0.0, 4, freq=2)
    assert result == pytest.approx(215.0, rel=REL)


def test_quarterly_zero_uses_years_not_periods():
    # 8 quarters = 2y; 1,000,000 * 2 * 0.0001 = 200
    result = dv01(100.0, 0.0, 0.0, 8, freq=4)
    assert result == pytest.approx(200.0, rel=REL)


def test_stated_par_amount():
    # 25,000,000 * 5y * 0.0001 = 12,500
    result = dv01(100.0, 0.0, 0.0, 5, par_amount=25_000_000.0)
    assert result == pytest.approx(12_500.0, rel=REL)


@pytest.mark.parametrize("ytm", [-0.01, 0.03, 0.12])
def test_positive_for_long_position(ytm):
    assert dv01(100.0, 0.05, ytm, 20, freq=2) > 0.0


def test_linear_in_par_amount():
    one = dv01(100.0, 0.05, 0.04, 20, freq=2, par_amount=1_000_000.0)
    seven = dv01(100.0, 0.05, 0.04, 20, freq=2, par_amount=7_000_000.0)
    # 7,000,000 / 1,000,000 = 7
    assert seven == pytest.approx(7.0 * one, rel=1e-9)


def test_independent_of_quoting_face():
    # price scales with face, so par_amount * price / face is unchanged
    per_100 = dv01(100.0, 0.05, 0.04, 20, freq=2)
    per_1000 = dv01(1000.0, 0.05, 0.04, 20, freq=2)
    assert per_1000 == pytest.approx(per_100, rel=1e-8)


def test_falls_as_yield_rises():
    # a positive-convexity bond loses less per bp at a higher yield
    values = [dv01(100.0, 0.05, y, 20, freq=2) for y in (0.01, 0.05, 0.10)]
    assert np.all(np.diff(values) < 0.0)


def test_zero_face_raises():
    with pytest.raises(ValueError):
        dv01(0.0, 0.05, 0.04, 10)


@pytest.mark.parametrize("par_amount", [np.nan, np.inf, -np.inf])
def test_non_finite_par_amount_raises(par_amount):
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.04, 10, par_amount=par_amount)


def test_unknown_compounding_raises():
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.04, 10, compounding="not-a-convention")


def test_zero_frequency_raises():
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.04, 10, freq=0)


def test_negative_period_count_raises():
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.04, -1)

# NOT SETTLED: the value of DEFAULT_COMPOUNDING and the discounting formula for each convention are not given; which formulas apply, and which is the default?
# NOT SETTLED: a short position (negative par_amount) could give a negative DV01 or a positive magnitude; does "reported as a positive number" apply to it?
