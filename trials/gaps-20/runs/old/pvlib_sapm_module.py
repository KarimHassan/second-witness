import numpy as np
import pytest

from pvlib.temperature import sapm_module


@pytest.mark.parametrize(
    "a, b",
    [
        (-3.47, -0.0594),  # glass/glass, open rack
        (-2.98, -0.0471),  # glass/glass, close mount
        (-3.56, -0.075),   # glass/polymer, open rack
        (-2.81, -0.0455),  # glass/polymer, insulated back
    ],
)
def test_documented_parameter_sets(a, b):
    # T_m = E * exp(a + b*WS) + T_a, with E=900, WS=5, T_a=20
    expected = 900.0 * np.exp(a + b * 5.0) + 20.0
    assert sapm_module(900.0, 20.0, 5.0, a, b) == pytest.approx(expected, rel=1e-12)


def test_unit_exponential():
    # a + b*WS = 0 + 0*3 = 0, exp(0) = 1, so T_m = 500*1 + 10 = 510
    assert sapm_module(500.0, 10.0, 3.0, 0.0, 0.0) == pytest.approx(510.0)


def test_exponent_combines_a_b_and_wind_speed():
    # a + b*WS = ln(0.5) + (ln(0.5)/2)*2 = ln(0.25)
    # T_m = 800*0.25 + 15 = 215
    result = sapm_module(800.0, 15.0, 2.0, np.log(0.5), np.log(0.5) / 2.0)
    assert result == pytest.approx(215.0)


def test_zero_irradiance_returns_air_temperature():
    # T_m = 0 * exp(-3.47 - 0.0594*4) - 7.5 = -7.5
    result = sapm_module(0.0, -7.5, 4.0, -3.47, -0.0594)
    assert result == pytest.approx(-7.5)


def test_zero_wind_speed():
    # T_m = 1000 * exp(-3.56 + (-0.075)*0) + 25 = 1000*exp(-3.56) + 25
    expected = 1000.0 * np.exp(-3.56) + 25.0
    assert sapm_module(1000.0, 25.0, 0.0, -3.56, -0.075) == pytest.approx(expected)


def test_array_inputs_are_elementwise():
    poa = np.array([0.0, 400.0, 1000.0])
    air = np.array([-10.0, 20.0, 35.0])
    wind = np.array([0.0, 2.5, 10.0])
    expected = np.array([
        -10.0,                                          # 0*exp(...) - 10
        400.0 * np.exp(-2.98 - 0.0471 * 2.5) + 20.0,    # E=400, WS=2.5, T_a=20
        1000.0 * np.exp(-2.98 - 0.0471 * 10.0) + 35.0,  # E=1000, WS=10, T_a=35
    ])
    result = sapm_module(poa, air, wind, -2.98, -0.0471)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_scalar_weather_broadcasts_over_irradiance_array():
    # a = ln(0.1), b = 0: T_m = 0.1*E + 5 -> [15, 55, 105]
    result = sapm_module(np.array([100.0, 500.0, 1000.0]), 5.0, 3.0,
                         np.log(0.1), 0.0)
    np.testing.assert_allclose(result, [15.0, 55.0, 105.0], rtol=1e-12)
