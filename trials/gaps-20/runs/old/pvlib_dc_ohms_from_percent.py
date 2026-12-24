import numpy as np
import pytest

from pvlib.pvsystem import dc_ohms_from_percent


def test_single_module_defaults():
    result = dc_ohms_from_percent(30.0, 8.0, 1.5)
    # (1.5 / 100) * (30 * 1) / (8 * 1) = 0.015 * 3.75 = 0.05625 ohm
    assert result == pytest.approx(0.05625)


def test_series_modules_scale_voltage():
    result = dc_ohms_from_percent(30.0, 8.0, 1.5, modules_per_string=10)
    # 0.015 * (30 * 10) / 8 = 0.015 * 37.5 = 0.5625 ohm
    assert result == pytest.approx(0.5625)


def test_parallel_strings_scale_current():
    result = dc_ohms_from_percent(30.0, 8.0, 1.5, strings=4)
    # 0.015 * 30 / (8 * 4) = 0.015 * 0.9375 = 0.0140625 ohm
    assert result == pytest.approx(0.0140625)


def test_series_and_parallel():
    result = dc_ohms_from_percent(30.0, 8.0, 1.5,
                                  modules_per_string=10, strings=4)
    # 0.015 * (30 * 10) / (8 * 4) = 0.015 * 9.375 = 0.140625 ohm
    assert result == pytest.approx(0.140625)


def test_positional_argument_order():
    result = dc_ohms_from_percent(40.0, 5.0, 2.0, 12, 3)
    # (2 / 100) * (40 * 12) / (5 * 3) = 0.02 * 32 = 0.64 ohm
    assert result == pytest.approx(0.64)


def test_keyword_arguments():
    result = dc_ohms_from_percent(vmp_ref=40.0, imp_ref=5.0,
                                  dc_ohmic_percent=2.0,
                                  modules_per_string=12, strings=3)
    # 0.02 * 480 / 15 = 0.64 ohm
    assert result == pytest.approx(0.64)


def test_zero_loss_gives_zero_resistance():
    result = dc_ohms_from_percent(30.0, 8.0, 0.0, 10, 4)
    # (0 / 100) * 300 / 32 = 0 ohm
    assert result == pytest.approx(0.0, abs=1e-15)


def test_hundred_percent_loss():
    result = dc_ohms_from_percent(30.0, 8.0, 100.0)
    # (100 / 100) * 30 / 8 = 3.75 ohm
    assert result == pytest.approx(3.75)


def test_integer_inputs():
    result = dc_ohms_from_percent(30, 8, 2, 1, 1)
    # (2 / 100) * 30 / 8 = 0.075 ohm
    assert result == pytest.approx(0.075)


def test_array_inputs():
    vmp = np.array([30.0, 40.0])
    imp = np.array([8.0, 5.0])
    percent = np.array([1.5, 2.0])
    result = dc_ohms_from_percent(vmp, imp, percent, 10, 2)
    # 0.015 * (30 * 10) / (8 * 2) = 0.015 * 18.75 = 0.28125 ohm
    # 0.02 * (40 * 10) / (5 * 2) = 0.02 * 40 = 0.8 ohm
    np.testing.assert_allclose(result, np.array([0.28125, 0.8]))


def test_resistance_reproduces_requested_power_loss():
    rw = dc_ohms_from_percent(36.0, 9.0, 3.0,
                              modules_per_string=20, strings=5)
    v_array = 36.0 * 20  # 720 V
    i_array = 9.0 * 5  # 45 A
    # loss = I^2 * R = 3 % of (720 * 45 = 32400 W) = 972 W
    assert i_array**2 * rw == pytest.approx(972.0)
    # R = 0.03 * 720 / 45 = 0.48 ohm
    assert rw == pytest.approx(0.03 * v_array / i_array)
