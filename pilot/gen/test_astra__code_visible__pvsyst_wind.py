# generated: astra / code-visible / pvsyst-wind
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
    assert pvsyst_cell(1000, 20, u_c=u_c) == pytest.approx(expected)


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        (0.0, 50.0),
        (0.5, 47.27272727272727),
        (1.0, 45.0),
        (2.5, 40.0),
        (5.0, 35.0),
        (10.0, 30.0),
    ],
)
def test_wind_dependent_heat_loss(wind_speed, expected):
    result = pvsyst_cell(
        1000,
        20,
        wind_speed=wind_speed,
        u_c=20.0,
        u_v=4.0,
        module_efficiency=0.25,
        alpha_absorption=0.8,
    )
    assert result == pytest.approx(expected)


def test_default_wind_speed_with_nonzero_wind_coefficient():
    result = pvsyst_cell(1000, 15, u_c=23.0, u_v=4.0)
    assert result == pytest.approx(45.0)


@pytest.mark.parametrize("wind_speed", [0.0, 0.25, 1.0, 3.0, 12.0])
def test_zero_wind_coefficient_is_independent_of_wind_speed(wind_speed):
    result = pvsyst_cell(1000, 10, wind_speed=wind_speed)
    assert result == pytest.approx(37.93103448275862)


@pytest.mark.parametrize(
    "poa_global, temp_air, module_efficiency, alpha_absorption, expected",
    [
        (0.0, -12.5, 0.2, 0.8, -12.5),
        (1000.0, 25.0, 1.0, 0.9, 25.0),
        (1000.0, 25.0, 0.2, 0.0, 25.0),
        (1000.0, 25.0, 0.0, 1.0, 75.0),
        (800.0, -10.0, 0.2, 0.75, 14.0),
        (500.0, 0.0, 0.15, 0.8, 17.0),
    ],
)
def test_heat_input(
    poa_global, temp_air, module_efficiency, alpha_absorption, expected
):
    result = pvsyst_cell(
        poa_global,
        temp_air,
        u_c=20.0,
        module_efficiency=module_efficiency,
        alpha_absorption=alpha_absorption,
    )
    assert result == pytest.approx(expected)


def test_increasing_wind_speed_reduces_cell_temperature():
    wind_speed = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    result = pvsyst_cell(900, 20, wind_speed=wind_speed, u_c=25.0, u_v=3.0)
    assert np.all(result > 20.0)
    assert np.all(np.diff(result) < 0.0)


def test_array_inputs():
    result = pvsyst_cell(
        poa_global=np.array([0.0, 400.0, 800.0, 1000.0]),
        temp_air=np.array([-5.0, 10.0, 20.0, 30.0]),
        wind_speed=np.array([1.0, 0.5, 2.0, 5.0]),
        u_c=20.0,
        u_v=4.0,
        module_efficiency=np.array([0.1, 0.2, 0.125, 0.25]),
        alpha_absorption=np.array([0.9, 0.825, 0.8, 0.8]),
    )
    expected = np.array([-5.0, 22.0, 40.0, 45.0])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_broadcast_irradiance_and_wind_speed():
    result = pvsyst_cell(
        poa_global=np.array([[400.0], [800.0]]),
        temp_air=10.0,
        wind_speed=np.array([1.0, 2.5, 5.0]),
        u_c=20.0,
        u_v=4.0,
        module_efficiency=0.25,
        alpha_absorption=0.8,
    )
    expected = np.array([[20.0, 18.0, 16.0], [30.0, 26.0, 22.0]])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
