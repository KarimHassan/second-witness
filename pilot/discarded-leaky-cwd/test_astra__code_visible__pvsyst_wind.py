# generated: astra / code-visible / pvsyst-wind
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


@pytest.mark.parametrize(
    "poa_global, temp_air, expected",
    [
        (1000.0, 10.0, 37.93103448275862),
        (580.0, 25.0, 41.2),
        (290.0, -15.0, -6.9),
        (0.0, 32.0, 32.0),
    ],
)
def test_default_parameters(poa_global, temp_air, expected):
    assert pvsyst_cell(poa_global, temp_air) == pytest.approx(expected)


@pytest.mark.parametrize(
    "u_c, expected",
    [
        (29.0, 47.93103448275862),
        (15.0, 74.0),
        (20.0, 60.5),
    ],
)
def test_mounting_configurations(u_c, expected):
    assert pvsyst_cell(1000.0, 20.0, u_c=u_c, u_v=0.0) == pytest.approx(expected)


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        (0.0, 65.0),
        (0.5, 61.53846153846154),
        (1.0, 58.57142857142857),
        (2.0, 53.75),
        (4.0, 47.0),
        (6.0, 42.5),
        (12.0, 35.0),
    ],
)
def test_wind_dependent_heat_loss(wind_speed, expected):
    result = pvsyst_cell(
        1000.0,
        20.0,
        wind_speed=wind_speed,
        u_c=18.0,
        u_v=3.0,
    )
    assert result == pytest.approx(expected)


def test_default_wind_speed_with_nonzero_wind_coefficient():
    result = pvsyst_cell(1000.0, 20.0, u_c=18.0, u_v=3.0)
    assert result == pytest.approx(58.57142857142857)


@pytest.mark.parametrize("wind_speed", [0.0, 0.25, 1.0, 5.0, 20.0])
def test_zero_wind_coefficient_makes_temperature_independent_of_wind(wind_speed):
    result = pvsyst_cell(800.0, 15.0, wind_speed=wind_speed, u_c=20.0, u_v=0.0)
    assert result == pytest.approx(47.4)


@pytest.mark.parametrize(
    "module_efficiency, alpha_absorption, expected",
    [
        (0.0, 1.0, 65.0),
        (0.2, 1.0, 57.0),
        (0.2, 0.8, 50.6),
        (0.25, 0.6, 43.0),
        (1.0, 0.9, 25.0),
        (0.15, 0.0, 25.0),
    ],
)
def test_efficiency_and_absorption(module_efficiency, alpha_absorption, expected):
    result = pvsyst_cell(
        1000.0,
        25.0,
        wind_speed=2.5,
        u_c=20.0,
        u_v=2.0,
        module_efficiency=module_efficiency,
        alpha_absorption=alpha_absorption,
    )
    assert result == pytest.approx(expected)


def test_zero_irradiance_returns_ambient_temperature():
    temp_air = np.array([-20.0, 0.0, 15.5, 40.0])
    result = pvsyst_cell(
        0.0,
        temp_air,
        wind_speed=np.array([0.5, 1.0, 3.0, 8.0]),
        u_c=20.0,
        u_v=4.0,
    )
    np.testing.assert_array_equal(result, temp_air)


def test_vectorized_inputs():
    result = pvsyst_cell(
        poa_global=np.array([0.0, 500.0, 800.0, 1000.0]),
        temp_air=np.array([-5.0, 10.0, 20.0, 30.0]),
        wind_speed=np.array([0.5, 1.0, 2.0, 5.0]),
        u_c=20.0,
        u_v=4.0,
        module_efficiency=np.array([0.1, 0.2, 0.125, 0.25]),
        alpha_absorption=np.array([0.9, 0.9, 0.8, 0.8]),
    )
    np.testing.assert_allclose(result, [-5.0, 25.0, 40.0, 45.0], rtol=1e-12)


def test_broadcast_irradiance_and_wind_speed():
    result = pvsyst_cell(
        poa_global=np.array([[400.0], [800.0]]),
        temp_air=10.0,
        wind_speed=np.array([0.5, 2.0, 5.0]),
        u_c=10.0,
        u_v=4.0,
        module_efficiency=0.25,
        alpha_absorption=0.9,
    )
    expected = np.array([[32.5, 25.0, 19.0], [55.0, 40.0, 28.0]])
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_increasing_wind_speed_cools_module():
    wind_speed = np.array([0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
    result = pvsyst_cell(900.0, 25.0, wind_speed=wind_speed, u_c=22.0, u_v=3.5)
    assert np.all(np.diff(result) < 0.0)
    assert np.all(result > 25.0)


def test_heat_balance():
    poa_global = np.array([125.0, 437.0, 783.0, 1050.0])
    temp_air = np.array([-12.0, 3.5, 21.0, 37.0])
    wind_speed = np.array([0.3, 1.7, 4.2, 9.8])
    u_c = 23.7
    u_v = 3.6
    module_efficiency = 0.187
    alpha_absorption = 0.86

    result = pvsyst_cell(
        poa_global,
        temp_air,
        wind_speed=wind_speed,
        u_c=u_c,
        u_v=u_v,
        module_efficiency=module_efficiency,
        alpha_absorption=alpha_absorption,
    )

    heat_dissipated = (result - temp_air) * (u_c + u_v * wind_speed)
    heat_absorbed = alpha_absorption * poa_global * (1.0 - module_efficiency)
    np.testing.assert_allclose(heat_dissipated, heat_absorbed, rtol=1e-12)
