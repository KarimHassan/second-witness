import numpy as np
import pytest

from src.quantlib.credit import expected_loss


def test_typical_values():
    # 1,000,000 * 0.02 * 0.45 = 9,000
    assert expected_loss(1_000_000.0, 0.02, 0.45) == pytest.approx(9000.0)


def test_small_fractional_values():
    # 250.50 * 0.1 * 0.6 = 25.05 * 0.6 = 15.03
    assert expected_loss(250.50, 0.1, 0.6) == pytest.approx(15.03)


def test_large_exposure():
    # 5e9 * 0.0003 * 0.25 = 1,500,000 * 0.25 = 375,000
    assert expected_loss(5e9, 0.0003, 0.25) == pytest.approx(375000.0)


def test_pd_and_lgd_not_interchanged_with_complements():
    # 800 * 0.9 * 0.2 = 720 * 0.2 = 144
    assert expected_loss(800.0, 0.9, 0.2) == pytest.approx(144.0)


def test_zero_ead():
    # 0 * 0.5 * 0.5 = 0
    assert expected_loss(0.0, 0.5, 0.5) == pytest.approx(0.0)


def test_zero_pd():
    # 1000 * 0 * 0.45 = 0
    assert expected_loss(1000.0, 0.0, 0.45) == pytest.approx(0.0)


def test_zero_lgd():
    # 1000 * 0.05 * 0 = 0
    assert expected_loss(1000.0, 0.05, 0.0) == pytest.approx(0.0)


def test_pd_and_lgd_at_one():
    # 1234.5 * 1 * 1 = 1234.5
    assert expected_loss(1234.5, 1.0, 1.0) == pytest.approx(1234.5)


def test_pd_one():
    # 2000 * 1 * 0.4 = 800
    assert expected_loss(2000.0, 1.0, 0.4) == pytest.approx(800.0)


def test_lgd_one():
    # 2000 * 0.03 * 1 = 60
    assert expected_loss(2000.0, 0.03, 1.0) == pytest.approx(60.0)


def test_linear_in_ead():
    # base: 100 * 0.2 * 0.5 = 10; tripled EAD: 300 * 0.2 * 0.5 = 30
    assert expected_loss(100.0, 0.2, 0.5) == pytest.approx(10.0)
    assert expected_loss(300.0, 0.2, 0.5) == pytest.approx(30.0)


def test_numpy_float_inputs():
    # 10,000 * 0.05 * 0.4 = 200
    result = expected_loss(np.float64(10000.0), np.float64(0.05), np.float64(0.4))
    assert result == pytest.approx(200.0)


@pytest.mark.parametrize(
    "ead, pd, lgd",
    [
        (-1.0, 0.5, 0.5),
        (100.0, -0.01, 0.5),
        (100.0, 1.01, 0.5),
        (100.0, 0.5, -0.01),
        (100.0, 0.5, 1.01),
    ],
)
def test_invalid_inputs_raise(ead, pd, lgd):
    with pytest.raises(ValueError):
        expected_loss(ead, pd, lgd)
