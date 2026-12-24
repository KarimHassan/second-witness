import numpy as np
import pytest

from windpowerlib.density import ideal_gas


def test_hub_at_pressure_height_is_plain_ideal_gas_law():
    result = ideal_gas(np.array([101325.0]), 10.0, 10.0, np.array([288.15]))
    # p_hub = (101325/100 - 0/8)*100 = 101325 Pa
    # rho = 101325 / (287.058 * 288.15), about 1.2250 kg/m^3
    expected = np.array([101325.0 / (287.058 * 288.15)])
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_hub_above_pressure_height_reduces_pressure():
    result = ideal_gas(np.array([101325.0]), 0.0, 100.0, np.array([280.0]))
    # p_hub = (1013.25 - 100/8)*100 = (1013.25 - 12.5)*100 = 100075 Pa
    # rho = 100075 / (287.058 * 280), about 1.2451 kg/m^3
    expected = np.array([100075.0 / (287.058 * 280.0)])
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_hub_below_pressure_height_increases_pressure():
    result = ideal_gas(np.array([100000.0]), 100.0, 20.0, np.array([275.0]))
    # p_hub = (1000 - (20 - 100)/8)*100 = (1000 + 10)*100 = 101000 Pa
    # rho = 101000 / (287.058 * 275)
    expected = np.array([101000.0 / (287.058 * 275.0)])
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_eight_metres_of_height_equals_one_hectopascal():
    result = ideal_gas(np.array([90000.0]), 2.0, 10.0, np.array([270.0]))
    # p_hub = (900 - 8/8)*100 = 89900 Pa
    # rho = 89900 / (287.058 * 270)
    expected = np.array([89900.0 / (287.058 * 270.0)])
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_fractional_height_difference_is_not_truncated():
    result = ideal_gas(np.array([98000.0]), 10, 135, np.array([283.0]))
    # p_hub = (980 - 125/8)*100 = (980 - 15.625)*100 = 96437.5 Pa
    # rho = 96437.5 / (287.058 * 283)
    expected = np.array([96437.5 / (287.058 * 283.0)])
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_arrays_are_evaluated_elementwise():
    pressure = np.array([101000.0, 99000.0, 97000.0])
    temperature = np.array([260.0, 285.0, 310.0])
    result = ideal_gas(pressure, 0.0, 80.0, temperature)
    # height correction: 80/8 = 10 hPa = 1000 Pa
    # p_hub = [100000, 98000, 96000] Pa
    # rho_i = p_hub_i / (287.058 * T_i)
    expected = np.array(
        [
            100000.0 / (287.058 * 260.0),
            98000.0 / (287.058 * 285.0),
            96000.0 / (287.058 * 310.0),
        ]
    )
    assert result.shape == (3,)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_scalar_inputs():
    result = ideal_gas(100000.0, 0.0, 120.0, 290.0)
    # p_hub = (1000 - 120/8)*100 = (1000 - 15)*100 = 98500 Pa
    # rho = 98500 / (287.058 * 290)
    assert result == pytest.approx(98500.0 / (287.058 * 290.0), rel=1e-10)
