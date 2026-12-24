import numpy as np
import pytest

from pvlib.temperature import sapm_module


# Expected values follow Eq. 11: T_m = E * exp(a + b * WS) + T_a
@pytest.mark.parametrize(
    "poa_global, temp_air, wind_speed, a, b, expected",
    [
        # glass/glass open rack, calm:
        # 1000 * exp(-3.47 - 0.0594*0) + 20 = 1000 * exp(-3.47) + 20 ~= 51.12
        (1000.0, 20.0, 0.0, -3.47, -0.0594, 1000.0 * np.exp(-3.47) + 20.0),
        # glass/glass open rack, windy:
        # 1000 * exp(-3.47 - 0.0594*5) + 20 = 1000 * exp(-3.767) + 20 ~= 43.12
        (1000.0, 20.0, 5.0, -3.47, -0.0594, 1000.0 * np.exp(-3.767) + 20.0),
        # glass/glass close mount:
        # 800 * exp(-2.98 - 0.0471*2) + 25 = 800 * exp(-3.0742) + 25 ~= 61.98
        (800.0, 25.0, 2.0, -2.98, -0.0471, 800.0 * np.exp(-3.0742) + 25.0),
        # glass/polymer open rack, below freezing:
        # 600 * exp(-3.56 - 0.075*4) - 10 = 600 * exp(-3.86) - 10 ~= 2.64
        (600.0, -10.0, 4.0, -3.56, -0.075, 600.0 * np.exp(-3.86) - 10.0),
        # glass/polymer insulated back:
        # 900 * exp(-2.81 - 0.0455*1) + 35 = 900 * exp(-2.8555) + 35 ~= 86.77
        (900.0, 35.0, 1.0, -2.81, -0.0455, 900.0 * np.exp(-2.8555) + 35.0),
    ],
)
def test_documented_parameter_sets(poa_global, temp_air, wind_speed, a, b,
                                   expected):
    result = sapm_module(poa_global, temp_air, wind_speed, a, b)
    assert result == pytest.approx(expected, rel=1e-10)


def test_exponent_combines_a_and_wind_term():
    # exp(ln(0.04) + ln(0.5)*2) = 0.04 * 0.25 = 0.01
    # 1000 * 0.01 + 5 = 15
    result = sapm_module(1000.0, 5.0, 2.0, np.log(0.04), np.log(0.5))
    assert result == pytest.approx(15.0)


def test_zero_irradiance_returns_air_temperature():
    # 0 * exp(-3.47 - 0.0594*3) + 12.5 = 12.5
    result = sapm_module(0.0, 12.5, 3.0, -3.47, -0.0594)
    assert result == pytest.approx(12.5)


def test_temperature_rise_is_proportional_to_irradiance():
    # exp(ln(0.03)) = 0.03
    # 500 * 0.03 + 10 = 25; 1000 * 0.03 + 10 = 40
    a = np.log(0.03)
    assert sapm_module(500.0, 10.0, 0.0, a, 0.0) == pytest.approx(25.0)
    assert sapm_module(1000.0, 10.0, 0.0, a, 0.0) == pytest.approx(40.0)


def test_array_inputs_are_evaluated_elementwise():
    poa = np.array([0.0, 500.0, 1000.0])
    temp = np.array([10.0, 20.0, 30.0])
    wind = np.array([0.0, 1.0, 2.0])
    # exp(ln(0.04) + ln(0.5)*WS) = 0.04, 0.02, 0.01
    # 0*0.04 + 10 = 10; 500*0.02 + 20 = 30; 1000*0.01 + 30 = 40
    result = sapm_module(poa, temp, wind, np.log(0.04), np.log(0.5))
    np.testing.assert_allclose(result, np.array([10.0, 30.0, 40.0]))


def test_scalar_weather_broadcasts_with_array_wind_speed():
    wind = np.array([0.0, 1.0, 2.0])
    # 1000 * 0.04 * 0.5**WS + 20 = 60, 40, 30
    result = sapm_module(1000.0, 20.0, wind, np.log(0.04), np.log(0.5))
    np.testing.assert_allclose(result, np.array([60.0, 40.0, 30.0]))
