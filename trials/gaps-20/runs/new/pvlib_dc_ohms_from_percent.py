import numpy as np
import pytest

from pvlib.pvsystem import dc_ohms_from_percent


def test_single_module_default_layout():
    # V = 40 * 1 = 40 V, I = 8 * 1 = 8 A
    # Rw = (1.5 / 100) * (40 / 8) = 0.015 * 5 = 0.075 ohm
    result = dc_ohms_from_percent(40.0, 8.0, 1.5)
    assert result == pytest.approx(0.075)


def test_modules_per_string_scales_array_voltage():
    # V = 40 * 10 = 400 V, I = 8 A
    # Rw = 0.015 * (400 / 8) = 0.015 * 50 = 0.75 ohm
    result = dc_ohms_from_percent(40.0, 8.0, 1.5, modules_per_string=10)
    assert result == pytest.approx(0.75)


def test_strings_scales_array_current():
    # V = 40 V, I = 8 * 2 = 16 A
    # Rw = 0.015 * (40 / 16) = 0.015 * 2.5 = 0.0375 ohm
    result = dc_ohms_from_percent(40.0, 8.0, 1.5, strings=2)
    assert result == pytest.approx(0.0375)


def test_series_and_parallel_together():
    # V = 40 * 10 = 400 V, I = 8 * 2 = 16 A
    # Rw = 0.015 * (400 / 16) = 0.015 * 25 = 0.375 ohm
    result = dc_ohms_from_percent(40.0, 8.0, 1.5,
                                  modules_per_string=10, strings=2)
    assert result == pytest.approx(0.375)


def test_positional_argument_order():
    # V = 30 * 12 = 360 V, I = 9 * 3 = 27 A
    # Rw = 0.03 * (360 / 27) = 10.8 / 27 = 0.4 ohm
    result = dc_ohms_from_percent(30.0, 9.0, 3.0, 12, 3)
    assert result == pytest.approx(0.4)


def test_percent_is_divided_by_one_hundred():
    # Rw = (100 / 100) * (50 / 5) = 10 ohm
    result = dc_ohms_from_percent(50.0, 5.0, 100.0)
    assert result == pytest.approx(10.0)


def test_resistance_reproduces_requested_power_loss():
    # V = 35 * 20 = 700 V, I = 9.5 * 4 = 38 A, P = 26600 W
    # loss = 2.5 % of 26600 = 665 W = I**2 * Rw
    result = dc_ohms_from_percent(35.0, 9.5, 2.5,
                                  modules_per_string=20, strings=4)
    assert 38.0**2 * result == pytest.approx(665.0)


def test_array_inputs_are_elementwise():
    # Rw[0] = 0.02 * (30 / 10) = 0.06 ohm
    # Rw[1] = 0.02 * (40 / 8) = 0.10 ohm
    result = dc_ohms_from_percent(np.array([30.0, 40.0]),
                                  np.array([10.0, 8.0]), 2.0)
    np.testing.assert_allclose(result, np.array([0.06, 0.10]))


def test_array_of_loss_percentages():
    # V / I = 40 / 8 = 5 ohm
    # Rw = [0.01 * 5, 0.02 * 5] = [0.05, 0.10] ohm
    result = dc_ohms_from_percent(40.0, 8.0, np.array([1.0, 2.0]))
    np.testing.assert_allclose(result, np.array([0.05, 0.10]))


# LOOKS WRONG: `dc_ohmic_percent` is described as "a percent of DC power loss at reference conditions", I would expect "a percent of array DC power at reference conditions", because the equation Rw = (L/100) * V/I gives I**2 * Rw = (L/100) * V * I, a fraction of array power rather than of a power loss.
