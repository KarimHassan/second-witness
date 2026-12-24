import numpy as np
import pytest

from windpowerlib.density import ideal_gas


R_S = 287.058  # J/(kg*K), specific gas constant of dry air from the docstring


def check(result, expected):
    result = np.asarray(result, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=0)


def test_no_height_difference():
    result = ideal_gas(np.array([101325.0]), 0.0, 0.0, np.array([288.15]))
    # p_hub = (101325/100 - 0/8)*100 = 101325 Pa
    # rho = 101325 / (287.058 * 288.15)
    check(result, [101325.0 / (R_S * 288.15)])


def test_standard_sea_level_density_magnitude():
    result = ideal_gas(np.array([101325.0]), 0.0, 0.0, np.array([288.15]))
    # 287.058 * 288.15 = 82715.76; 101325 / 82715.76 = 1.22498 kg/m^3
    assert np.asarray(result)[0] == pytest.approx(1.22498, abs=1e-5)


def test_hub_above_pressure_height():
    result = ideal_gas(np.array([101325.0]), 0.0, 100.0, np.array([287.5]))
    # p_hub = (1013.25 - 100/8)*100 = (1013.25 - 12.5)*100 = 100075 Pa
    # rho = 100075 / (287.058 * 287.5)
    check(result, [100075.0 / (R_S * 287.5)])


def test_nonzero_pressure_height():
    result = ideal_gas(np.array([100000.0]), 10.0, 135.0, np.array([280.0]))
    # p_hub = (1000 - (135 - 10)/8)*100 = (1000 - 15.625)*100 = 98437.5 Pa
    # rho = 98437.5 / (287.058 * 280)
    check(result, [98437.5 / (R_S * 280.0)])


def test_hub_below_pressure_height():
    result = ideal_gas(np.array([98000.0]), 200.0, 80.0, np.array([275.0]))
    # p_hub = (980 - (80 - 200)/8)*100 = (980 + 15)*100 = 99500 Pa
    # rho = 99500 / (287.058 * 275)
    check(result, [99500.0 / (R_S * 275.0)])


def test_only_height_difference_matters():
    result = ideal_gas(np.array([95000.0]), 500.0, 580.0, np.array([270.0]))
    # p_hub = (950 - (580 - 500)/8)*100 = (950 - 10)*100 = 94000 Pa
    # rho = 94000 / (287.058 * 270)
    check(result, [94000.0 / (R_S * 270.0)])


def test_array_is_evaluated_elementwise():
    pressure = np.array([101000.0, 99000.0, 97000.0])
    temperature = np.array([260.0, 285.0, 310.0])
    result = ideal_gas(pressure, 2.0, 82.0, temperature)
    # height term: (82 - 2)/8 = 10 hPa = 1000 Pa
    # p_hub = 101000-1000, 99000-1000, 97000-1000
    expected = [
        100000.0 / (R_S * 260.0),
        98000.0 / (R_S * 285.0),
        96000.0 / (R_S * 310.0),
    ]
    check(result, expected)
