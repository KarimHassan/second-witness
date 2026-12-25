import numpy as np
import pytest

from src.quantlib.fixedincome import dv01

# At ytm=0 the first derivative of price with respect to yield is
# -sum(t_i * CF_i) under periodic, continuous and simple discounting, so the
# expected values below do not depend on the unstated default compounding.
# REL allows either a derivative-based or a repriced 1bp change
# (they differ by about 0.06% at the 10-year maturity used here).
REL = 2e-3


def test_one_year_annual_zero_coupon():
    # t=1, price/face=1; 1,000,000 * 1 * 0.0001 = 100
    result = dv01(100.0, 0.0, 0.0, 1)
    assert result == pytest.approx(100.0, rel=REL)


def test_ten_year_annual_zero_coupon():
    # t=10; 1,000,000 * 10 * 0.0001 = 1000
    result = dv01(100.0, 0.0, 0.0, 10)
    assert result == pytest.approx(1000.0, rel=REL)


def test_two_year_annual_coupon_bond():
    # CF: 5 at t=1, 105 at t=2; sum(t*CF)=5+210=215
    # 1,000,000 * (215/100) * 0.0001 = 215
    result = dv01(100.0, 0.05, 0.0, 2)
    assert result == pytest.approx(215.0, rel=REL)


def test_semiannual_coupon_bond():
    # CF: 2 at t=0.5, 102 at t=1; sum(t*CF)=1+102=103
    # 1,000,000 * (103/100) * 0.0001 = 103
    result = dv01(100.0, 0.04, 0.0, 2, freq=2)
    assert result == pytest.approx(103.0, rel=REL)


def test_quarterly_zero_coupon_uses_years_not_periods():
    # t=8/4=2; 1,000,000 * 2 * 0.0001 = 200
    result = dv01(100.0, 0.0, 0.0, 8, freq=4)
    assert result == pytest.approx(200.0, rel=REL)


def test_stated_par_amount():
    # t=5; 2,500,000 * 5 * 0.0001 = 1250
    result = dv01(100.0, 0.0, 0.0, 5, par_amount=2_500_000.0)
    assert result == pytest.approx(1250.0, rel=REL)


@pytest.mark.parametrize("face", [1.0, 100.0, 1000.0])
def test_result_is_per_par_held_not_per_face(face):
    # Price scales with face, and the position is par_amount/face units.
    # 1,000,000 * (215/100) * 0.0001 = 215 for every face
    result = dv01(face, 0.05, 0.0, 2)
    assert result == pytest.approx(215.0, rel=REL)


def test_linear_in_par_amount():
    one = dv01(100.0, 0.06, 0.04, 20, freq=2, par_amount=1_000_000.0)
    three = dv01(100.0, 0.06, 0.04, 20, freq=2, par_amount=3_000_000.0)
    # position is 3 times larger, so 3 * one
    assert three == pytest.approx(3.0 * one, rel=1e-9)


def test_positive_for_long_position():
    result = dv01(100.0, 0.05, 0.05, 10, freq=2)
    assert np.isfinite(result)
    assert result > 0.0


def test_higher_yield_gives_smaller_dv01():
    # Price is convex in yield, so the 1bp change shrinks as yield rises.
    low = dv01(100.0, 0.05, 0.02, 20, freq=2)
    high = dv01(100.0, 0.05, 0.08, 20, freq=2)
    assert high < low


def test_zero_face_raises():
    with pytest.raises(ValueError):
        dv01(0.0, 0.05, 0.05, 10)


@pytest.mark.parametrize("par_amount", [np.nan, np.inf, -np.inf])
def test_non_finite_par_amount_raises(par_amount):
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.05, 10, par_amount=par_amount)


def test_invalid_compounding_raises():
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.05, 10, compounding="not-a-convention")


@pytest.mark.parametrize("n_periods, freq", [(-1, 1), (10, 0), (10, -2)])
def test_invalid_schedule_raises(n_periods, freq):
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.05, n_periods, freq=freq)


# NOT SETTLED: the value of DEFAULT_COMPOUNDING and the discounting formula of each convention are not given; which formula applies by default at a non-zero yield?
# NOT SETTLED: "price change for a 1bp rise" could be a full reprice at ytm+0.0001, a central difference or the analytic derivative times 0.0001; which is intended?
