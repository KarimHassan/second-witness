# generated: astra / undocumented / atm-exponent
import numpy as np
import pytest
import psychrolib
from psychrolib import GetStandardAtmPressure

psychrolib.SetUnitSystem(psychrolib.SI)


def test_sea_level_pressure():
    assert GetStandardAtmPressure(0.0) == pytest.approx(101325.0, abs=1e-8)


@pytest.mark.parametrize(
    "altitude_m, expected_pressure_pa",
    [
        (-500.0, 107477.5),
        (500.0, 95460.8),
        (1000.0, 89874.6),
        (2000.0, 79495.2),
        (3000.0, 70108.5),
        (5000.0, 54019.9),
        (8000.0, 35599.8),
        (10000.0, 26436.3),
        (11000.0, 22632.1),
    ],
)
def test_standard_atmosphere_reference_pressures(altitude_m, expected_pressure_pa):
    # International Standard Atmosphere tropospheric reference values.
    assert GetStandardAtmPressure(altitude_m) == pytest.approx(
        expected_pressure_pa, rel=5e-5
    )


def test_pressure_matches_hydrostatic_barometric_equation():
    sea_level_pressure = 101325.0  # Pa
    sea_level_temperature = 288.15  # K
    temperature_lapse_rate = 0.0065  # K/m
    gravitational_acceleration = 9.80665  # m/s²
    specific_gas_constant = 287.05287  # J/(kg·K)

    altitudes = np.linspace(-500.0, 11000.0, 101)
    temperatures = sea_level_temperature - temperature_lapse_rate * altitudes
    exponent = gravitational_acceleration / (
        specific_gas_constant * temperature_lapse_rate
    )
    expected = sea_level_pressure * np.power(
        temperatures / sea_level_temperature, exponent
    )
    actual = np.array([GetStandardAtmPressure(float(h)) for h in altitudes])

    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=0.0)


def test_pressure_is_positive_finite_and_strictly_decreasing():
    altitudes = np.linspace(-500.0, 11000.0, 101)
    pressures = np.array([GetStandardAtmPressure(float(h)) for h in altitudes])

    assert np.all(np.isfinite(pressures))
    assert np.all(pressures > 0.0)
    assert np.all(np.diff(pressures) < 0.0)


def test_sea_level_pressure_gradient():
    # Hydrostatic equilibrium gives dP/dh = -rho*g.
    sea_level_density = 1.225  # kg/m³
    gravitational_acceleration = 9.80665  # m/s²
    expected_gradient = -sea_level_density * gravitational_acceleration
    step_m = 1.0

    actual_gradient = (
        GetStandardAtmPressure(step_m) - GetStandardAtmPressure(-step_m)
    ) / (2.0 * step_m)

    assert actual_gradient == pytest.approx(expected_gradient, rel=5e-5)
