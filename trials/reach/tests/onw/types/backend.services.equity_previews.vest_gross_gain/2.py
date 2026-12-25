import numpy as np
import pytest

from backend.services.equity_previews import vest_gross_gain


def test_basic_gain():
    # 100 * (50.0 - 10.0) = 100 * 40 = 4000
    assert vest_gross_gain(100.0, 50.0, 10.0) == pytest.approx(4000.0)


def test_zero_price_paid():
    # 250 * (12.0 - 0.0) = 3000
    assert vest_gross_gain(250.0, 12.0, 0.0) == pytest.approx(3000.0)


def test_fractional_units_and_prices():
    # 12.5 * (33.40 - 7.15) = 12.5 * 26.25 = 328.125
    assert vest_gross_gain(12.5, 33.40, 7.15) == pytest.approx(328.125)


def test_price_paid_equals_fmv():
    # 80 * (25.0 - 25.0) = 0
    assert vest_gross_gain(80.0, 25.0, 25.0) == pytest.approx(0.0)


def test_single_unit():
    # 1 * (101.25 - 1.25) = 100
    assert vest_gross_gain(1.0, 101.25, 1.25) == pytest.approx(100.0)


def test_argument_order_by_keyword():
    # 10 * (20.0 - 5.0) = 150
    result = vest_gross_gain(price_paid_per_unit=5.0, fmv_per_unit=20.0, units=10.0)
    assert result == pytest.approx(150.0)


def test_large_values():
    # 1_000_000 * (1234.5 - 234.5) = 1_000_000 * 1000 = 1e9
    assert vest_gross_gain(1_000_000.0, 1234.5, 234.5) == pytest.approx(1e9)


def test_linear_in_units():
    # 30 * (18.0 - 3.0) = 450; 60 * 15 = 900
    assert vest_gross_gain(30.0, 18.0, 3.0) == pytest.approx(450.0)
    assert vest_gross_gain(60.0, 18.0, 3.0) == pytest.approx(900.0)


def test_random_inputs_with_price_below_fmv():
    rng = np.random.default_rng(0)
    for _ in range(50):
        units = float(rng.uniform(1, 10_000))
        price = float(rng.uniform(0, 100))
        fmv = price + float(rng.uniform(0.01, 100))
        # expected = units * (fmv - price), straight from the documented formula
        expected = units * (fmv - price)
        assert vest_gross_gain(units, fmv, price) == pytest.approx(expected)


# NOT SETTLED: price paid above FMV at vest, where the formula gives a negative value, so should the gross gain be returned as negative or floored at zero?
