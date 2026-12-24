# generated: astra / informed / transformer-noload
import numpy as np
import pytest

from pvlib.transformer import simple_efficiency


@pytest.mark.parametrize(
    "input_power, no_load_loss, load_loss, transformer_rating, expected",
    [
        # With no losses, output equals input.
        (7500, 0, 0, 10000, 7500),  # 7500 - 0 - 0 = 7500 W
        (0, 0, 0, 10000, 0),  # 0 - 0 - 0 = 0 W
        (-7500, 0, 0, 10000, -7500),  # -7500 - 0 - 0 = -7500 W
        # With zero load loss, P_out = P_in - L_no_load * P_nom.
        (7500, 0.01, 0, 10000, 7400),  # 7500 - 0.01 * 10000 = 7400 W
        (0, 0.01, 0, 10000, -100),  # 0 - 0.01 * 10000 = -100 W
        (-7500, 0.01, 0, 10000, -7600),  # -7500 - 0.01 * 10000 = -7600 W
        (250, 0.025, 0, 10000, 0),  # 250 - 0.025 * 10000 = 0 W
    ],
)
def test_simple_efficiency_zero_load_loss(
    input_power, no_load_loss, load_loss, transformer_rating, expected
):
    actual = simple_efficiency(
        input_power, no_load_loss, load_loss, transformer_rating
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)


@pytest.mark.parametrize(
    "input_power, no_load_loss, load_loss, transformer_rating, expected",
    [
        # Construct inputs from the documented energy balance:
        # P_in = P_out + L_no_load * P_nom + L_load * P_out**2 / P_nom.
        (5100, 0, 0.04, 10000, 5000),  # 5000 + 0.04 * 5000**2 / 10000 = 5100 W
        (-4900, 0, 0.04, 10000, -5000),  # -5000 + 0.04 * (-5000)**2 / 10000 = -4900 W
        (0, 0, 0.04, 10000, 0),  # 0 + 0.04 * 0**2 / 10000 = 0 W
        (100, 0.01, 0.02, 10000, 0),  # 0 + 100 + 0 = 100 W
        (5150, 0.01, 0.02, 10000, 5000),  # 5000 + 100 + 0.02 * 5000**2 / 10000 = 5150 W
        (-4850, 0.01, 0.02, 10000, -5000),  # -5000 + 100 + 0.02 * (-5000)**2 / 10000 = -4850 W
        (10300, 0.01, 0.02, 10000, 10000),  # 10000 + 100 + 200 = 10300 W
        (-9700, 0.01, 0.02, 10000, -10000),  # -10000 + 100 + 200 = -9700 W
        (15300, 0.005, 0.04, 20000, 15000),  # 15000 + 100 + 0.04 * 15000**2 / 20000 = 15550 W
    ],
)
def test_simple_efficiency_energy_balance(
    input_power, no_load_loss, load_loss, transformer_rating, expected
):
    actual = simple_efficiency(
        input_power, no_load_loss, load_loss, transformer_rating
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)


def test_simple_efficiency_zero_input_with_both_losses():
    # -100 + 0.009998 * 10000 + 0.02 * (-100)**2 / 10000
    # = -100 + 99.98 + 0.02 = 0 W input.
    expected = -100.0
    actual = simple_efficiency(0, 0.009998, 0.02, 10000)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)


def test_simple_efficiency_positive_quadratic_root():
    # P_out = 10000 * (-1 + sqrt(1 + 4 * 0.02 * (0.8 - 0.01))) / (2 * 0.02).
    expected = 10000 * (np.sqrt(1.0632) - 1) / 0.04
    actual = simple_efficiency(8000, 0.01, 0.02, 10000)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)


def test_simple_efficiency_reverse_power_quadratic_root():
    # P_out = 10000 * (-1 + sqrt(1 + 4 * 0.02 * (-0.8 - 0.01))) / (2 * 0.02).
    expected = 10000 * (np.sqrt(0.9352) - 1) / 0.04
    actual = simple_efficiency(-8000, 0.01, 0.02, 10000)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)


def test_simple_efficiency_zero_discriminant():
    # Discriminant = 1 - 4 * 0.5 * (0 - (-500 / 1000)) = 0.
    expected = -1000.0  # 1000 * (-1 + sqrt(0)) / (2 * 0.5) = -1000 W
    actual = simple_efficiency(-500, 0, 0.5, 1000)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)


def test_simple_efficiency_array_input():
    input_power = np.array([-9700, -4850, 100, 5150, 10300], dtype=float)
    expected = np.array([
        -10000.0,  # -10000 + 100 + 200 = -9700 W input
        -5000.0,  # -5000 + 100 + 50 = -4850 W input
        0.0,  # 0 + 100 + 0 = 100 W input
        5000.0,  # 5000 + 100 + 50 = 5150 W input
        10000.0,  # 10000 + 100 + 200 = 10300 W input
    ])
    actual = simple_efficiency(input_power, 0.01, 0.02, 10000)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)
