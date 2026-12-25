import numpy as np
import pytest

from backend.services.equity_previews import vest_gross_gain


def test_basic_gain():
    # 100 * (50 - 10) = 100 * 40 = 4000
    assert vest_gross_gain(100.0, 50.0, 10.0) == pytest.approx(4000.0)


def test_zero_price_paid_gives_full_fmv_value():
    # 250 * (12 - 0) = 3000
    assert vest_gross_gain(250.0, 12.0, 0.0) == pytest.approx(3000.0)


def test_fractional_units_and_prices():
    # 12.5 * (33.40 - 8.15) = 12.5 * 25.25 = 315.625
    assert vest_gross_gain(12.5, 33.40, 8.15) == pytest.approx(315.625)


def test_fmv_equal_to_price_paid_gives_zero():
    # 500 * (7.25 - 7.25) = 500 * 0 = 0
    assert vest_gross_gain(500.0, 7.25, 7.25) == pytest.approx(0.0)


def test_fmv_below_price_paid_gives_negative_gain():
    # 100 * (8 - 15) = 100 * -7 = -700
    assert vest_gross_gain(100.0, 8.0, 15.0) == pytest.approx(-700.0)


def test_zero_units_gives_zero():
    # 0 * (40 - 5) = 0
    assert vest_gross_gain(0.0, 40.0, 5.0) == pytest.approx(0.0)


def test_large_values():
    # 1_000_000 * (1234.56 - 234.56) = 1_000_000 * 1000 = 1_000_000_000
    assert vest_gross_gain(1_000_000.0, 1234.56, 234.56) == pytest.approx(1_000_000_000.0)


@pytest.mark.parametrize(
    "units, fmv, paid, expected",
    [
        (1.0, 100.0, 40.0, 60.0),        # 1 * (100 - 40) = 60
        (3.0, 0.50, 0.01, 1.47),         # 3 * (0.50 - 0.01) = 3 * 0.49 = 1.47
        (1000.0, 2.75, 1.25, 1500.0),    # 1000 * (2.75 - 1.25) = 1000 * 1.5 = 1500
        (40.0, 0.0, 2.0, -80.0),         # 40 * (0 - 2) = -80
    ],
)
def test_formula_cases(units, fmv, paid, expected):
    assert vest_gross_gain(units, fmv, paid) == pytest.approx(expected)


def test_gain_scales_linearly_with_units():
    # 10 * (25 - 5) = 200; 30 * (25 - 5) = 600 = 3 * 200
    single = vest_gross_gain(10.0, 25.0, 5.0)
    triple = vest_gross_gain(30.0, 25.0, 5.0)
    assert np.allclose([single, triple], [200.0, 600.0])
