# generated: astra / undocumented / pvsyst-sign
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


@pytest.mark.parametrize(
    "poa_global, temp_air, expected",
    [
        (0.0, 25.0, 25.0),
        (1000.0, 25.0, 52.93103448275862),
        (800.0, 20.0, 42.34482758620690),
        (500.0, -10.0, 3.96551724137931),
    ],
)
def test_default_parameters(poa_global, temp_air, expected):
    result = pvsyst_cell(poa_global, temp_air)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        (0.0, 56.0),
        (1.0, 50.0),
        (4.0, 40.0),
        (8.0, 20.0 + 720.0 / 52.0),
    ],
)
def test_wind_dependent_heat_loss(wind_speed, expected):
    result = pvsyst_cell(
        poa_global=1000.0,
        temp_air=20.0,
        wind_speed=wind_speed,
        u_c=20.0,
        u_v=4.0,
        module_efficiency=0.2,
        alpha_absorption=0.9,
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "module_efficiency, expected",
    [
        (0.0, 55.0),
        (0.1, 52.0),
        (0.2, 49.0),
        (0.5, 40.0),
        (1.0, 25.0),
    ],
)
def test_module_efficiency_reduces_heating(module_efficiency, expected):
    result = pvsyst_cell(
        poa_global=1000.0,
        temp_air=25.0,
        u_c=30.0,
        module_efficiency=module_efficiency,
        alpha_absorption=0.9,
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "alpha_absorption, expected",
    [
        (0.0, 20.0),
        (0.5, 36.0),
        (0.9, 48.8),
        (1.0, 52.0),
    ],
)
def test_absorption(alpha_absorption, expected):
    result = pvsyst_cell(
        poa_global=1000.0,
        temp_air=20.0,
        u_c=25.0,
        module_efficiency=0.2,
        alpha_absorption=alpha_absorption,
    )
    assert result == pytest.approx(expected)


def test_zero_irradiance_returns_ambient_temperature():
    temp_air = np.array([-20.0, 0.0, 15.0, 40.0])
    wind_speed = np.array([0.0, 1.0, 5.0, 10.0])
    result = pvsyst_cell(
        poa_global=0.0,
        temp_air=temp_air,
        wind_speed=wind_speed,
        u_c=25.0,
        u_v=6.0,
    )
    np.testing.assert_array_equal(result, temp_air)


def test_default_heat_loss_is_independent_of_wind():
    wind_speed = np.array([0.0, 1.0, 5.0, 15.0])
    result = pvsyst_cell(1000.0, 25.0, wind_speed=wind_speed)
    expected = np.full(4, 52.93103448275862)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_vectorized_inputs():
    result = pvsyst_cell(
        poa_global=np.array([0.0, 250.0, 500.0, 1000.0]),
        temp_air=np.array([-5.0, 10.0, 20.0, 30.0]),
        wind_speed=np.array([0.0, 1.0, 2.0, 4.0]),
        u_c=20.0,
        u_v=5.0,
        module_efficiency=0.2,
        alpha_absorption=0.9,
    )
    expected = np.array([-5.0, 17.2, 32.0, 48.0])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_broadcasting_irradiance_and_wind_speed():
    result = pvsyst_cell(
        poa_global=np.array([[0.0], [500.0], [1000.0]]),
        temp_air=20.0,
        wind_speed=np.array([0.0, 2.0, 4.0]),
        u_c=20.0,
        u_v=5.0,
        module_efficiency=0.2,
        alpha_absorption=0.9,
    )
    expected = np.array([
        [20.0, 20.0, 20.0],
        [38.0, 32.0, 29.0],
        [56.0, 44.0, 38.0],
    ])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_steady_state_energy_balance():
    poa_global = np.array([100.0, 450.0, 800.0, 1200.0])
    temp_air = np.array([-10.0, 5.0, 25.0, 40.0])
    wind_speed = np.array([0.0, 0.5, 3.0, 8.0])
    module_efficiency = np.array([0.05, 0.12, 0.18, 0.25])
    alpha_absorption = 0.92
    u_c = 24.0
    u_v = 3.5

    temp_cell = pvsyst_cell(
        poa_global=poa_global,
        temp_air=temp_air,
        wind_speed=wind_speed,
        u_c=u_c,
        u_v=u_v,
        module_efficiency=module_efficiency,
        alpha_absorption=alpha_absorption,
    )

    absorbed_power = poa_global * alpha_absorption
    electrical_power = absorbed_power * module_efficiency
    thermal_loss = (u_c + u_v * wind_speed) * (temp_cell - temp_air)

    np.testing.assert_allclose(
        thermal_loss + electrical_power,
        absorbed_power,
        rtol=1e-12,
        atol=1e-12,
    )
