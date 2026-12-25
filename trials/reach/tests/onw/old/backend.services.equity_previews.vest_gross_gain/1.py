import numpy as np
import pytest

from backend.services.equity_previews import vest_gross_gain


def test_gain_with_price_paid_below_fmv():
    # 100 * (50.0 - 10.0) = 100 * 40.0 = 4000.0
    assert vest_gross_gain(100.0, 50.0, 10.0) == pytest.approx(4000.0)


def test_gain_with_nothing_paid_per_unit():
    # 250 * (12.0 - 0.0) = 250 * 12.0 = 3000.0
    assert vest_gross_gain(250.0, 12.0, 0.0) == pytest.approx(3000.0)


def test_gain_with_fractional_units():
    # 12.5 * (80.0 - 20.0) = 12.5 * 60.0 = 750.0
    assert vest_gross_gain(12.5, 80.0, 20.0) == pytest.approx(750.0)


def test_gain_with_fractional_prices():
    # 40 * (33.75 - 8.25) = 40 * 25.5 = 1020.0
    assert vest_gross_gain(40.0, 33.75, 8.25) == pytest.approx(1020.0)


def test_gain_is_zero_when_price_paid_equals_fmv():
    # 500 * (17.0 - 17.0) = 500 * 0.0 = 0.0
    assert vest_gross_gain(500.0, 17.0, 17.0) == pytest.approx(0.0)


def test_gain_for_single_unit_is_price_difference():
    # 1 * (101.5 - 1.5) = 100.0
    assert vest_gross_gain(1.0, 101.5, 1.5) == pytest.approx(100.0)


def test_gain_for_large_grant():
    # 1_000_000 * (25.0 - 5.0) = 1_000_000 * 20.0 = 20_000_000.0
    assert vest_gross_gain(1_000_000.0, 25.0, 5.0) == pytest.approx(20_000_000.0)


def test_gain_scales_linearly_with_units():
    units = np.array([10.0, 20.0, 30.0])
    # 10 * (15 - 5) = 100; 20 * 10 = 200; 30 * 10 = 300
    expected = np.array([100.0, 200.0, 300.0])
    actual = np.array([vest_gross_gain(float(u), 15.0, 5.0) for u in units])
    np.testing.assert_allclose(actual, expected)


# NOT SETTLED: the documentation gives units × (FMV − price paid) but does not address a price paid above FMV; should the gross gain then be negative or floored at zero?
