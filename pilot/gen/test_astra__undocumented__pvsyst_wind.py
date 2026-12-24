# generated: astra / undocumented / pvsyst-wind
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_default_parameters():
    result = pvsyst_cell(poa_global=1000.0, temp_air=25.0)
    assert result == pytest.approx(52.93103448275862)


@pytest.mark.parametrize("temp_air", [-20.0, 0.0, 25.0, 45.0])
def test_zero_irradiance(temp_air):
    result = pvsyst_cell(poa_global=0.0, temp_air=temp_air)
    assert result == pytest.approx(temp_air)


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        (0.0, 55.0),
        (0.5, 52.27272727272727),
        (1.0, 50.0),
        (2.5, 45.0),
        (5.0, 40.0),
        (10.0, 35.0),
    ],
)
def test_wind_dependent_heat_loss(wind_speed, expected):
    # PVsyst heat loss coefficient U = U_c + U_v * wind_speed.
    # Absorbed heat is 1000 * 0.8 * (1 - 0.25) = 600 W/m².
    result = pvsyst_cell(
        poa_global=1000.0,
        temp_air=25.0,
        wind_speed=wind_speed,
        u_c=20.0,
        u_v=4.0,
        module_efficiency=0.25,
        alpha_absorption=0.8,
    )
    assert result == pytest.approx(expected)


def test_zero_wind_with_default_loss_coefficients():
    result = pvsyst_cell(
        poa_global=1000.0,
        temp_air=25.0,
        wind_speed=0.0,
    )
    assert result == pytest.approx(52.93103448275862)


def test_wind_independence_when_u_v_is_zero():
    wind_speed = np.array([0.0, 0.5, 1.0, 5.0, 10.0])
    result = pvsyst_cell(
        poa_global=800.0,
        temp_air=20.0,
        wind_speed=wind_speed,
        u_c=27.0,
        u_v=0.0,
    )
    np.testing.assert_allclose(result, np.full(5, 44.0), rtol=1e-12)


def test_increasing_wind_cools_module():
    wind_speed = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    result = pvsyst_cell(
        poa_global=1000.0,
        temp_air=25.0,
        wind_speed=wind_speed,
        u_c=20.0,
        u_v=5.0,
    )
    assert np.all(np.diff(result) < 0.0)
    assert np.all(result > 25.0)


@pytest.mark.parametrize(
    "module_efficiency, alpha_absorption, expected",
    [
        (0.0, 1.0, 60.0),
        (0.2, 1.0, 52.0),
        (0.2, 0.75, 44.0),
        (0.5, 0.5, 30.0),
        (1.0, 0.9, 20.0),
        (0.1, 0.0, 20.0),
    ],
)
def test_efficiency_and_absorption(
    module_efficiency, alpha_absorption, expected
):
    result = pvsyst_cell(
        poa_global=1000.0,
        temp_air=20.0,
        u_c=25.0,
        u_v=0.0,
        module_efficiency=module_efficiency,
        alpha_absorption=alpha_absorption,
    )
    assert result == pytest.approx(expected)


def test_irradiance_array():
    poa_global = np.array([0.0, 200.0, 400.0, 800.0, 1000.0])
    result = pvsyst_cell(
        poa_global=poa_global,
        temp_air=-5.0,
        u_c=27.0,
        u_v=0.0,
    )
    expected = np.array([-5.0, 1.0, 7.0, 19.0, 25.0])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_vectorized_weather_inputs():
    result = pvsyst_cell(
        poa_global=np.array([500.0, 800.0, 1000.0, 600.0]),
        temp_air=np.array([-10.0, 15.0, 25.0, 30.0]),
        wind_speed=np.array([0.0, 1.0, 2.5, 5.0]),
        u_c=20.0,
        u_v=4.0,
        module_efficiency=0.25,
        alpha_absorption=0.8,
    )
    expected = np.array([5.0, 35.0, 45.0, 39.0])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_broadcasting_irradiance_and_wind_speed():
    result = pvsyst_cell(
        poa_global=np.array([[500.0], [1000.0]]),
        temp_air=20.0,
        wind_speed=np.array([1.0, 2.5, 5.0]),
        u_c=20.0,
        u_v=4.0,
        module_efficiency=0.25,
        alpha_absorption=0.8,
    )
    expected = np.array([
        [32.5, 30.0, 27.5],
        [45.0, 40.0, 35.0],
    ])
    np.testing.assert_allclose(result, expected, rtol=1e-12)
