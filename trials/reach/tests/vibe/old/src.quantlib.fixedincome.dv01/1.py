import numpy as np
import pytest

from src.quantlib.fixedincome import dv01

# Value tests are evaluated at ytm=0. There, the first-order sensitivity is
# sum(t_i * CF_i) * 1bp under periodic, continuous or simple discounting, so the
# expected values do not rely on knowing the default compounding.
# rel=1e-3 allows for the second-order (convexity) part of a 1bp move.
REL = 1e-3


def test_one_year_zero_coupon_at_zero_yield():
    # price move per 100 = 1y * 100 * 0.0001 = 0.01; 0.01 * 1_000_000 / 100 = 100
    result = dv01(100.0, 0.0, 0.0, 1)
    assert result == pytest.approx(100.0, rel=REL)


def test_ten_year_annual_coupon_bond_at_zero_yield():
    # sum(t*CF) = 5*(1+...+10) + 10*100 = 275 + 1000 = 1275
    # 1275 * 0.0001 * 1_000_000 / 100 = 1275
    result = dv01(100.0, 0.05, 0.0, 10)
    assert result == pytest.approx(1275.0, rel=REL)


def test_semiannual_coupon_bond_at_zero_yield():
    # coupon = 100*0.06/2 = 3 at t = 0.5, 1, 1.5, 2
    # sum(t*CF) = 3*(0.5+1+1.5+2) + 2*100 = 15 + 200 = 215
    # 215 * 0.0001 * 1_000_000 / 100 = 215
    result = dv01(100.0, 0.06, 0.0, 4, freq=2)
    assert result == pytest.approx(215.0, rel=REL)


def test_periods_are_converted_to_years_using_freq():
    # 10 semiannual periods = 5 years; 5 * 100 * 0.0001 * 10_000 = 500
    result = dv01(100.0, 0.0, 0.0, 10, freq=2)
    assert result == pytest.approx(500.0, rel=REL)


def test_stated_par_amount_scales_the_result():
    # 1275 per 1_000_000 par; 1275 * 2_500_000 / 1_000_000 = 3187.5
    result = dv01(100.0, 0.05, 0.0, 10, par_amount=2_500_000.0)
    assert result == pytest.approx(3187.5, rel=REL)


def test_par_amount_equal_to_face_gives_per_bond_value():
    # 1275 * 0.0001 * 100 / 100 = 0.1275
    result = dv01(100.0, 0.05, 0.0, 10, par_amount=100.0)
    assert result == pytest.approx(0.1275, rel=REL)


@pytest.mark.parametrize("face", [1.0, 100.0, 1000.0])
def test_result_does_not_depend_on_quoting_face(face):
    # price is proportional to face, so par_amount * price / face is unchanged
    result = dv01(face, 0.05, 0.04, 10, freq=2)
    reference = dv01(100.0, 0.05, 0.04, 10, freq=2)
    assert result == pytest.approx(reference, rel=1e-8)


def test_linear_in_par_amount():
    one = dv01(100.0, 0.05, 0.04, 10, par_amount=1_000_000.0)
    three = dv01(100.0, 0.05, 0.04, 10, par_amount=3_000_000.0)
    # 3_000_000 / 1_000_000 = 3
    assert three == pytest.approx(3.0 * one, rel=1e-10)


def test_affine_in_coupon_rate():
    # price is a sum of cash flows, so equal coupon steps give equal DV01 steps
    values = [dv01(100.0, c, 0.04, 20, freq=2) for c in (0.0, 0.04, 0.08)]
    assert values[2] - values[1] == pytest.approx(values[1] - values[0], rel=1e-7)


@pytest.mark.parametrize("ytm", [-0.01, 0.0, 0.05, 0.15])
def test_reported_as_positive_number(ytm):
    result = dv01(100.0, 0.05, ytm, 10, freq=2)
    assert np.isfinite(result)
    assert result > 0.0


def test_zero_coupon_dv01_falls_as_yield_rises():
    assert dv01(100.0, 0.0, 0.08, 10) < dv01(100.0, 0.0, 0.02, 10)


def test_zero_face_raises():
    with pytest.raises(ValueError):
        dv01(0.0, 0.05, 0.04, 10)


@pytest.mark.parametrize("par_amount", [np.inf, -np.inf, np.nan])
def test_non_finite_par_amount_raises(par_amount):
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.04, 10, par_amount=par_amount)


@pytest.mark.parametrize("n_periods, freq", [(-1, 1), (10, 0)])
def test_invalid_schedule_raises(n_periods, freq):
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.04, n_periods, freq=freq)


def test_invalid_compounding_raises():
    with pytest.raises(ValueError):
        dv01(100.0, 0.05, 0.04, 10, compounding="not-a-convention")

# NOT SETTLED: the value of DEFAULT_COMPOUNDING and its discount formula are not given; how is a nonzero ytm discounted by default?
# NOT SETTLED: a negative par_amount could mean a short position; should its DV01 be negative, or is the result always positive?
