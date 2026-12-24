import numpy as np
import pytest

from windpowerlib.density import ideal_gas

R_S = 287.058  # J/(kg*K), specific gas constant of dry air


def test_density_without_height_difference():
    result = ideal_gas(np.array([101325.0]), 10, 10, np.array([288.15]))
    # p_hub = (101325/100 - 0/8)*100 = 101325 Pa
    # rho = 101325 / (287.058 * 288.15), about 1.225 kg/m^3
    expected = 101325.0 / (R_S * 288.15)
    np.testing.assert_allclose(result, [expected], rtol=1e-10)
    np.testing.assert_allclose(result, [1.225], rtol=1e-3)


def test_pressure_decreases_when_hub_is_above_pressure_height():
    result = ideal_gas(np.array([101000.0]), 0, 80, np.array([280.0]))
    # p_hub = (101000/100 - (80 - 0)/8)*100 = (1010 - 10)*100 = 100000 Pa
    # rho = 100000 / (287.058 * 280)
    expected = 100000.0 / (R_S * 280.0)
    np.testing.assert_allclose(result, [expected], rtol=1e-10)


def test_pressure_increases_when_hub_is_below_pressure_height():
    result = ideal_gas(np.array([99000.0]), 100, 20, np.array([290.0]))
    # p_hub = (99000/100 - (20 - 100)/8)*100 = (990 + 10)*100 = 100000 Pa
    # rho = 100000 / (287.058 * 290)
    expected = 100000.0 / (R_S * 290.0)
    np.testing.assert_allclose(result, [expected], rtol=1e-10)


def test_fractional_pressure_correction_is_not_truncated():
    result = ideal_gas(np.array([101250.0]), 0, 100, np.array([285.0]))
    # p_hub = (101250/100 - 100/8)*100 = (1012.5 - 12.5)*100 = 100000 Pa
    # rho = 100000 / (287.058 * 285)
    expected = 100000.0 / (R_S * 285.0)
    np.testing.assert_allclose(result, [expected], rtol=1e-10)


def test_array_inputs_are_evaluated_elementwise():
    pressure = np.array([101000.0, 99000.0, 95000.0])
    temperature = np.array([270.0, 285.0, 300.0])
    result = ideal_gas(pressure, 10, 90, temperature)
    # correction = (90 - 10)/8 = 10 hPa = 1000 Pa
    expected = np.array([
        100000.0 / (R_S * 270.0),  # 101000 - 1000 = 100000 Pa
        98000.0 / (R_S * 285.0),   # 99000 - 1000 = 98000 Pa
        94000.0 / (R_S * 300.0),   # 95000 - 1000 = 94000 Pa
    ])
    assert result.shape == (3,)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


@pytest.mark.parametrize("pressure_height, hub_height",
                         [(0, 80), (10, 90), (500, 580)])
def test_only_height_difference_matters(pressure_height, hub_height):
    result = ideal_gas(np.array([101000.0]), pressure_height, hub_height,
                       np.array([280.0]))
    # height difference is 80 m in all cases: p_hub = 101000 - 80/8*100
    # = 100000 Pa, so rho = 100000 / (287.058 * 280)
    expected = 100000.0 / (R_S * 280.0)
    np.testing.assert_allclose(result, [expected], rtol=1e-10)


def test_density_is_inversely_proportional_to_temperature():
    result = ideal_gas(np.array([100000.0, 100000.0]), 50, 50,
                       np.array([250.0, 300.0]))
    # rho(250 K) / rho(300 K) = 300 / 250 = 1.2
    np.testing.assert_allclose(result[0] / result[1], 1.2, rtol=1e-10)
