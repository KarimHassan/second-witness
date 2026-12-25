import numpy as np
import pytest

from backend.services.equity_previews import vest_gross_gain


def test_gain_with_price_paid():
    # 100 * (25.0 - 5.0) = 100 * 20.0 = 2000.0
    assert vest_gross_gain(100.0, 25.0, 5.0) == pytest.approx(2000.0)


def test_gain_with_zero_price_paid():
    # 40 * (12.5 - 0.0) = 40 * 12.5 = 500.0
    assert vest_gross_gain(40.0, 12.5, 0.0) == pytest.approx(500.0)


def test_gain_with_fractional_units():
    # 2.5 * (10.0 - 4.0) = 2.5 * 6.0 = 15.0
    assert vest_gross_gain(2.5, 10.0, 4.0) == pytest.approx(15.0)


def test_gain_is_zero_when_price_paid_equals_fmv():
    # 100 * (8.0 - 8.0) = 100 * 0.0 = 0.0
    assert vest_gross_gain(100.0, 8.0, 8.0) == pytest.approx(0.0)


def test_gain_is_negative_when_price_paid_exceeds_fmv():
    # 10 * (3.0 - 5.0) = 10 * -2.0 = -20.0
    assert vest_gross_gain(10.0, 3.0, 5.0) == pytest.approx(-20.0)


def test_gain_with_non_integer_prices():
    # 200 * (17.75 - 2.25) = 200 * 15.5 = 3100.0
    assert vest_gross_gain(200.0, 17.75, 2.25) == pytest.approx(3100.0)


def test_gain_with_large_grant():
    # 1000000 * (150.0 - 50.0) = 1000000 * 100.0 = 100000000.0
    assert vest_gross_gain(1_000_000.0, 150.0, 50.0) == pytest.approx(100_000_000.0)


@pytest.mark.parametrize("factor", [2.0, 10.0])
def test_gain_scales_linearly_with_units(factor):
    # base: 50 * (20.0 - 8.0) = 600.0; scaled: 600.0 * factor
    result = vest_gross_gain(50.0 * factor, 20.0, 8.0)
    assert np.isclose(result, 600.0 * factor)
