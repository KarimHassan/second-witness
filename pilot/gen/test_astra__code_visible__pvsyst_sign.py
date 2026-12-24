# generated: astra / code-visible / pvsyst-sign
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_documented_example():
    assert pvsyst_cell(1000, 10) == pytest.approx(37.93103448275862)


@pytest.mark.parametrize(
    "u_c, expected",
    [
        (29.0, 52.93103448275862),
        (15.0, 79.0),
        (20.0, 65.5),
    ],
)
def test_mounting_configurations(u_c, expected):
    assert pvsyst_cell(1000, 25, u_c=u_c) == pytest.approx(expected)


@pytest.mark.parametrize("temp_air", [-20.0, 0.0, 25.0, 45.0])
def test_zero_irradiance_returns_ambient_temperature(temp_air):
    assert pvsyst_cell(0, temp_air, wind_speed=5, u_v=3) == pytest.approx(
        temp_air
    )


def test_zero_absorption_returns_ambient_temperature():
    assert pvsyst_cell(1000, 25, alpha_absorption=0) == pytest.approx(25)


def test_full_efficiency_returns_ambient_temperature():
    assert pvsyst_cell(1000, 25, module_efficiency=1) == pytest.approx(25)


@pytest.mark.parametrize(
    "efficiency, expected",
    [
        (0.0, 65.0),
        (0.1, 60.5),
        (0.2, 56.0),
        (0.5, 42.5),
        (1.0, 20.0),
    ],
)
def test_module_efficiency_reduces_heat_input(efficiency, expected):
    result = pvsyst_cell(
        1000, 20, u_c=20, module_efficiency=efficiency, alpha_absorption=0.9
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "absorption, expected",
    [
        (0.0, 20.0),
        (0.5, 40.0),
        (0.9, 56.0),
        (1.0, 60.0),
    ],
)
def test_absorption_scales_heat_input(absorption, expected):
    result = pvsyst_cell(
        1000, 20, u_c=20, module_efficiency=0.2, alpha_absorption=absorption
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        (0.0, 50.0),
        (1.0, 44.0),
        (2.0, 40.0),
        (4.0, 35.0),
        (8.0, 30.0),
    ],
)
def test_wind_dependent_heat_loss(wind_speed, expected):
    result = pvsyst_cell(
        800,
        20,
        wind_speed=wind_speed,
        u_c=16,
        u_v=4,
        module_efficiency=0.2,
        alpha_absorption=0.75,
    )
    assert result == pytest.approx(expected)


def test_default_wind_speed():
    assert pvsyst_cell(1000, 15, u_v=3.4) == pytest.approx(40.0)


def test_zero_wind_loss_coefficient_makes_wind_irrelevant():
    wind_speed = np.array([0.0, 1.0, 5.0, 15.0])
    result = pvsyst_cell(1000, 25, wind_speed=wind_speed, u_c=20, u_v=0)
    np.testing.assert_allclose(result, [65.5, 65.5, 65.5, 65.5], rtol=1e-12)


def test_irradiance_scales_temperature_rise():
    irradiance = np.array([0.0, 200.0, 500.0, 800.0, 1000.0])
    result = pvsyst_cell(irradiance, -10, u_c=20)
    expected = np.array([-10.0, -1.9, 10.25, 22.4, 30.5])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_array_efficiency_and_absorption():
    efficiency = np.array([0.0, 0.1, 0.2, 0.25, 1.0])
    absorption = np.array([1.0, 0.8, 0.9, 0.6, 0.9])
    result = pvsyst_cell(
        1000,
        20,
        u_c=20,
        module_efficiency=efficiency,
        alpha_absorption=absorption,
    )
    expected = np.array([70.0, 56.0, 56.0, 42.5, 20.0])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_broadcast_irradiance_temperature_and_wind():
    irradiance = np.array([[0.0], [400.0], [800.0]])
    temp_air = np.array([-5.0, 10.0, 25.0])
    wind_speed = np.array([0.0, 2.0, 4.0])
    result = pvsyst_cell(
        irradiance,
        temp_air,
        wind_speed=wind_speed,
        u_c=16,
        u_v=4,
        module_efficiency=0.2,
        alpha_absorption=0.75,
    )
    expected = np.array(
        [
            [-5.0, 10.0, 25.0],
            [10.0, 20.0, 32.5],
            [25.0, 30.0, 40.0],
        ]
    )
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_nan_propagation_is_elementwise():
    irradiance = np.array([1000.0, np.nan, 800.0, 500.0])
    temp_air = np.array([20.0, 25.0, np.nan, 10.0])
    wind_speed = np.array([2.0, 1.0, 3.0, np.nan])
    result = pvsyst_cell(
        irradiance,
        temp_air,
        wind_speed=wind_speed,
        u_c=20,
        u_v=2.5,
        module_efficiency=0.2,
        alpha_absorption=0.9,
    )
    expected = np.array([48.8, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(result, expected, rtol=1e-12, equal_nan=True)
