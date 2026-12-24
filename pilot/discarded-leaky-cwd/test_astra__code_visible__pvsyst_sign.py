# generated: astra / code-visible / pvsyst-sign
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_documented_example():
    assert pvsyst_cell(1000, 10) == pytest.approx(37.93103448275862)


@pytest.mark.parametrize(
    "u_c, expected",
    [
        (29.0, 47.93103448275862),
        (15.0, 74.0),
        (20.0, 60.5),
    ],
)
def test_mounting_configurations(u_c, expected):
    result = pvsyst_cell(1000, 20, u_c=u_c, u_v=0.0)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        (0.0, 45.0),
        (1.0, 41.0),
        (3.0, 35.0),
        (9.0, 25.0),
    ],
)
def test_wind_dependent_heat_loss(wind_speed, expected):
    result = pvsyst_cell(
        1000, 5, wind_speed=wind_speed, u_c=18.0, u_v=2.0,
        module_efficiency=0.2, alpha_absorption=0.9,
    )
    assert result == pytest.approx(expected)


def test_default_wind_speed():
    result = pvsyst_cell(
        1000, 20, u_c=20.0, u_v=4.0,
        module_efficiency=0.2, alpha_absorption=0.9,
    )
    assert result == pytest.approx(50.0)


@pytest.mark.parametrize(
    "efficiency, expected",
    [
        (0.0, 65.0),
        (0.1, 61.0),
        (0.2, 57.0),
        (0.5, 45.0),
        (1.0, 25.0),
    ],
)
def test_module_efficiency(efficiency, expected):
    result = pvsyst_cell(
        1000, 25, u_c=20.0,
        module_efficiency=efficiency, alpha_absorption=0.8,
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "absorption, expected",
    [
        (0.0, 15.0),
        (0.5, 31.0),
        (0.9, 43.8),
        (1.0, 47.0),
    ],
)
def test_absorption_coefficient(absorption, expected):
    result = pvsyst_cell(
        800, 15, u_c=20.0,
        module_efficiency=0.2, alpha_absorption=absorption,
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("temp_air", [-25.5, 0.0, 37.2])
def test_zero_irradiance_returns_ambient_temperature(temp_air):
    result = pvsyst_cell(
        0.0, temp_air, wind_speed=4.5, u_c=17.0, u_v=3.0,
        module_efficiency=0.22, alpha_absorption=0.85,
    )
    assert result == pytest.approx(temp_air)


def test_wind_has_no_effect_with_default_heat_loss_coefficients():
    wind_speed = np.array([0.0, 1.0, 5.0, 15.0])
    result = pvsyst_cell(580.0, -10.0, wind_speed=wind_speed)
    np.testing.assert_allclose(result, np.full(4, 6.2), rtol=1e-12)


def test_vectorized_weather_inputs():
    irradiance = np.array([0.0, 200.0, 600.0, 1000.0])
    temp_air = np.array([-5.0, 10.0, 20.0, 30.0])
    wind_speed = np.array([0.0, 1.0, 3.0, 5.0])
    result = pvsyst_cell(
        irradiance, temp_air, wind_speed=wind_speed, u_c=18.0, u_v=2.0,
        module_efficiency=0.2, alpha_absorption=0.9,
    )
    expected = np.array([-5.0, 17.2, 38.0, 55.714285714285715])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_broadcast_irradiance_and_module_efficiency():
    irradiance = np.array([[400.0], [800.0]])
    efficiency = np.array([0.0, 0.2, 0.5, 1.0])
    result = pvsyst_cell(
        irradiance, 10.0, u_c=20.0,
        module_efficiency=efficiency, alpha_absorption=0.8,
    )
    expected = np.array([
        [26.0, 22.8, 18.0, 10.0],
        [42.0, 35.6, 26.0, 10.0],
    ])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_increasing_efficiency_reduces_cell_temperature():
    efficiencies = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 1.0])
    temperatures = pvsyst_cell(
        900.0, 25.0, wind_speed=2.0, u_c=22.0, u_v=3.0,
        module_efficiency=efficiencies, alpha_absorption=0.85,
    )
    assert np.all(np.diff(temperatures) < 0)
    assert temperatures[-1] == pytest.approx(25.0)


def test_heat_balance():
    irradiance = np.array([123.5, 456.7, 789.1, 1050.0])
    temp_air = np.array([-12.5, 4.2, 23.7, 38.1])
    wind_speed = np.array([0.3, 1.7, 4.2, 8.6])
    efficiency = np.array([0.12, 0.16, 0.19, 0.24])
    absorption = np.array([0.78, 0.83, 0.91, 0.95])
    u_c = 23.5
    u_v = 3.7

    temp_cell = pvsyst_cell(
        irradiance, temp_air, wind_speed=wind_speed, u_c=u_c, u_v=u_v,
        module_efficiency=efficiency, alpha_absorption=absorption,
    )

    absorbed_power = irradiance * absorption
    converted_power = absorbed_power * efficiency
    dissipated_heat = (temp_cell - temp_air) * (u_c + u_v * wind_speed)
    np.testing.assert_allclose(
        dissipated_heat + converted_power, absorbed_power, rtol=1e-12,
    )
