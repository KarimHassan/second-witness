import numpy as np
import pytest

from pvlib.temperature import sapm_cell


def test_docstring_example_glass_glass_open_rack():
    # 1000*exp(-3.47) + 10 + (1000/1000)*3
    # = 31.11703 + 10 + 3 = 44.11703
    result = sapm_cell(1000, 10, 0, a=-3.47, b=-0.0594, deltaT=3)
    assert result == pytest.approx(44.11703066, abs=1e-7)


def test_glass_glass_close_mount_with_wind():
    # a + b*WS = -2.98 - 0.0471*5 = -3.2155
    # 800*exp(-3.2155) + 20 + 0.8*1 = 32.108 + 20 + 0.8 = 52.908
    expected = 800 * np.exp(-3.2155) + 20 + 0.8
    result = sapm_cell(800, 20, 5, a=-2.98, b=-0.0471, deltaT=1)
    assert result == pytest.approx(expected, rel=1e-10)


def test_glass_polymer_open_rack():
    # a + b*WS = -3.56 - 0.075*2 = -3.71
    # 600*exp(-3.71) + 25 + 0.6*3 = 14.687 + 25 + 1.8 = 41.487
    expected = 600 * np.exp(-3.71) + 25 + 1.8
    result = sapm_cell(600, 25, 2, a=-3.56, b=-0.075, deltaT=3)
    assert result == pytest.approx(expected, rel=1e-10)


def test_insulated_back_zero_delta_t():
    # a + b*WS = -2.81 - 0.0455*1 = -2.8555
    # 1000*exp(-2.8555) + 30 + 1*0 = 57.527 + 30 = 87.527
    expected = 1000 * np.exp(-2.8555) + 30
    result = sapm_cell(1000, 30, 1, a=-2.81, b=-0.0455, deltaT=0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_negative_air_temperature_and_strong_wind():
    # a + b*WS = -3.47 - 0.0594*10 = -4.064
    # 200*exp(-4.064) - 15 + 0.2*3 = 3.436 - 15 + 0.6 = -10.964
    expected = 200 * np.exp(-4.064) - 15 + 0.6
    result = sapm_cell(200, -15, 10, a=-3.47, b=-0.0594, deltaT=3)
    assert result == pytest.approx(expected, rel=1e-10)


def test_custom_reference_irradiance():
    # 1000*exp(-3.47) + 10 + (1000/500)*3
    # = 31.117 + 10 + 6 = 47.117
    expected = 1000 * np.exp(-3.47) + 10 + 6
    result = sapm_cell(1000, 10, 0, a=-3.47, b=-0.0594, deltaT=3,
                       irrad_ref=500)
    assert result == pytest.approx(expected, rel=1e-10)


def test_zero_irradiance_gives_air_temperature():
    # 0*exp(...) + 12.5 + (0/1000)*3 = 12.5
    result = sapm_cell(0, 12.5, 4, a=-3.47, b=-0.0594, deltaT=3)
    assert result == pytest.approx(12.5)


def test_array_inputs_are_elementwise():
    poa = np.array([0.0, 500.0, 1000.0])
    temp_air = np.array([5.0, 15.0, 25.0])
    wind = np.array([0.0, 2.0, 4.0])
    # 0 + 5 + 0 = 5
    # 500*exp(-3.56 - 0.075*2 = -3.71) + 15 + 0.5*3
    # 1000*exp(-3.56 - 0.075*4 = -3.86) + 25 + 1*3
    expected = np.array([
        5.0,
        500 * np.exp(-3.71) + 15 + 1.5,
        1000 * np.exp(-3.86) + 25 + 3,
    ])
    result = sapm_cell(poa, temp_air, wind, a=-3.56, b=-0.075, deltaT=3)
    np.testing.assert_allclose(result, expected, rtol=1e-10)
