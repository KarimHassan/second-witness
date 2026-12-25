import numpy as np
import pytest

from src.quantlib.fixedincome import COMPOUNDING_CONVENTIONS, dv01

# Value tests use ytm = 0. There, periodic, continuous and simple discounting
# all give price = sum(CF) and -dP/dy = sum(t * CF), with t in years.
# So DV01 = sum(t * CF) * 1e-4 * par_amount / face.
# rel=1e-3 covers both a full 1bp reprice and the derivative times 1bp.
REL = 1e-3


def test_annual_coupon_bond_at_zero_yield():
    # sum(t*CF) = 5*(1+...+10) + 100*10 = 275 + 1000 = 1275
    # 1275 * 1e-4 * 1_000_000 / 100 = 1275
    result = dv01(100.0, 0.05, 0.0, 10, freq=1, par_amount=1_000_000.0)
    assert result == pytest.approx(1275.0, rel=REL)


def test_zero_coupon_bond_at_zero_yield():
    # sum(t*CF) = 10*100 = 1000; 1000 * 1e-4 * 1_000_000 / 100 = 1000
    result = dv01(100.0, 0.0, 0.0, 10)
    assert result == pytest.approx(1000.0, rel=REL)


def test_semiannual_periods_are_converted_to_years():
    # coupon = 100*0.04/2 = 2; sum(t*CF) = 2*55/2 + 100*5 = 555
    # 555 * 1e-4 * 1_000_000 / 100 = 555
    result = dv01(100.0, 0.04, 0.0, 10, freq=2)
    assert result == pytest.approx(555.0, rel=REL)


def test_quarterly_coupon_bond_at_zero_yield():
    # coupon = 100*0.08/4 = 2; sum(t*CF) = 2*(1+2+3+4)/4 + 100*1 = 105
    # 105 * 1e-4 * 1_000_000 / 100 = 105
    result = dv01(100.0, 0.08, 0.0, 4, freq=4)
    assert result == pytest.approx(105.0, rel=REL)


def test_default_par_amount_is_one_million():
    # sum(t*CF) = 1*100; 100 * 1e-4 * 1_000_000 / 100 = 100
    result = dv01(100.0, 0.0, 0.0, 1)
    assert result == pytest.approx(100.0, rel=REL)


@pytest.mark.parametrize("compounding", list(COMPOUNDING_CONVENTIONS))
def test_every_convention_agrees_at_zero_yield(compounding):
    # sum(t*CF) = 5*(1+2) + 100*2 = 215; 215 * 1e-4 * 1_000_000 / 100 = 215
    result = dv01(100.0, 0.05, 0.0, 2, compounding=compounding)
    assert result == pytest.approx(215.0, rel=REL)


@pytest.mark.parametrize("compounding", list(COMPOUNDING_CONVENTIONS))
def test_result_is_positive_for_long_position(compounding):
    result = dv01(100.0, 0.05, 0.04, 2, freq=2, compounding=compounding)
    assert np.isfinite(result)
    assert result > 0.0


def test_scales_linearly_with_par_amount():
    one = dv01(100.0, 0.05, 0.06, 10, par_amount=1_000_000.0)
    five = dv01(100.0, 0.05, 0.06, 10, par_amount=5_000_000.0)
    # 5_000_000 / 1_000_000 = 5
    assert five == pytest.approx(5.0 * one, rel=1e-9)


def test_independent_of_quote_face():
    # price is proportional to face, so par_amount * price / face is unchanged
    per_100 = dv01(100.0, 0.05, 0.06, 10, freq=2)
    per_1000 = dv01(1000.0, 0.05, 0.06, 10, freq=2)
    assert per_1000 == pytest.approx(per_100, rel=1e-6)


def test_higher_yield_gives_smaller_dv01():
    low = dv01(100.0, 0.05, 0.02, 10)
    high = dv01(100.0, 0.05, 0.08, 10)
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


# NOT SETTLED: "price change for a 1bp rise" can mean a full one-sided reprice, a central difference or the analytic derivative times 1bp; which is intended?
# NOT SETTLED: for a short position (negative par_amount), should the result stay positive as "reported as a positive number" suggests, or turn negative with the position?
