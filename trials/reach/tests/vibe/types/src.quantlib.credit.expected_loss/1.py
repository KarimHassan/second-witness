import math

import numpy as np
import pytest

from src.quantlib.credit import expected_loss


def test_typical_values():
    # 1_000_000 * 0.02 * 0.45 = 20_000 * 0.45 = 9_000
    assert expected_loss(1_000_000.0, 0.02, 0.45) == pytest.approx(9_000.0)


def test_second_typical_values():
    # 250 * 0.1 * 0.6 = 25 * 0.6 = 15
    assert expected_loss(250.0, 0.1, 0.6) == pytest.approx(15.0)


def test_exactly_representable_values():
    # 800 * 0.5 * 0.25 = 400 * 0.25 = 100
    assert expected_loss(800.0, 0.5, 0.25) == pytest.approx(100.0)


def test_returns_float():
    # 100 * 0.5 * 0.5 = 25
    result = expected_loss(100.0, 0.5, 0.5)
    assert isinstance(result, float)
    assert result == pytest.approx(25.0)


def test_zero_ead():
    # 0 * 0.3 * 0.4 = 0
    assert expected_loss(0.0, 0.3, 0.4) == pytest.approx(0.0)


def test_zero_pd():
    # 5000 * 0 * 0.4 = 0
    assert expected_loss(5000.0, 0.0, 0.4) == pytest.approx(0.0)


def test_zero_lgd():
    # 5000 * 0.3 * 0 = 0
    assert expected_loss(5000.0, 0.3, 0.0) == pytest.approx(0.0)


def test_pd_one():
    # 5000 * 1 * 0.4 = 2000
    assert expected_loss(5000.0, 1.0, 0.4) == pytest.approx(2000.0)


def test_lgd_one():
    # 5000 * 0.3 * 1 = 1500
    assert expected_loss(5000.0, 0.3, 1.0) == pytest.approx(1500.0)


def test_pd_and_lgd_one():
    # 12345.67 * 1 * 1 = 12345.67
    assert expected_loss(12345.67, 1.0, 1.0) == pytest.approx(12345.67)


def test_small_probability():
    # 10_000_000 * 0.0001 * 0.75 = 1000 * 0.75 = 750
    assert expected_loss(10_000_000.0, 0.0001, 0.75) == pytest.approx(750.0)


def test_large_exposure():
    # 1e12 * 0.01 * 0.5 = 1e10 * 0.5 = 5e9
    assert expected_loss(1e12, 0.01, 0.5) == pytest.approx(5e9)


@pytest.mark.parametrize("ead", [1.0, 10.0, 1234.5])
def test_matches_product_formula(ead):
    # ead * 0.2 * 0.3 = ead * 0.06
    assert expected_loss(ead, 0.2, 0.3) == pytest.approx(ead * 0.06)


def test_linear_in_ead():
    # 2000 * 0.05 * 0.4 = 40, which is 2 * (1000 * 0.05 * 0.4 = 20)
    assert expected_loss(2000.0, 0.05, 0.4) == pytest.approx(2 * expected_loss(1000.0, 0.05, 0.4))
    assert expected_loss(2000.0, 0.05, 0.4) == pytest.approx(40.0)


def test_numpy_float_inputs():
    # 400 * 0.25 * 0.5 = 100 * 0.5 = 50
    result = expected_loss(np.float64(400.0), np.float64(0.25), np.float64(0.5))
    assert math.isclose(result, 50.0)


@pytest.mark.parametrize(
    "ead, pd, lgd",
    [
        (-1.0, 0.1, 0.5),
        (-1e-9, 0.1, 0.5),
        (100.0, -0.01, 0.5),
        (100.0, 1.01, 0.5),
        (100.0, 0.1, -0.01),
        (100.0, 0.1, 1.01),
    ],
)
def test_invalid_inputs_raise(ead, pd, lgd):
    with pytest.raises(ValueError):
        expected_loss(ead, pd, lgd)
