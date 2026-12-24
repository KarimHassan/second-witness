# generated: astra / code-visible / atm-exponent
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
        (4000.0, 61640.2),
        (5000.0, 54019.9),
        (6000.0, 47181.0),
        (7000.0, 41060.7),
        (8000.0, 35599.8),
        (9000.0, 30742.4),
        (10000.0, 26436.2),
        (11000.0, 22632.1),
    ],
)
def test_standard_atmosphere_reference_pressures(altitude_m, expected_pressure_pa):
    # Standard atmosphere reference values rounded to 0.1 Pa.
    # Allow for rounding of the coefficients in the ASHRAE equation.
    assert GetStandardAtmPressure(altitude_m) == pytest.approx(
        expected_pressure_pa, rel=1e-4
    )


@pytest.mark.parametrize(
    "altitude_m",
    [-430.0, -100.0, 1.0, 123.45, 1500.0, 3456.78, 8848.86, 10500.0],
)
def test_pressure_matches_hydrostatic_equation(altitude_m):
    # Integrate hydrostatic equilibrium for a constant temperature lapse rate.
    sea_level_pressure = 101325.0
    sea_level_temperature = 288.15
    lapse_rate = 0.0065
    gravity = 9.80665
    specific_gas_constant = 287.05287

    exponent = gravity / (specific_gas_constant * lapse_rate)
    expected_pressure = sea_level_pressure * np.exp(
        exponent * np.log1p(-lapse_rate * altitude_m / sea_level_temperature)
    )

    assert GetStandardAtmPressure(altitude_m) == pytest.approx(
        expected_pressure, rel=1e-4
    )


def test_pressure_is_positive_and_strictly_decreasing():
    altitudes = np.linspace(-500.0, 11000.0, 116)
    pressures = np.array([GetStandardAtmPressure(float(h)) for h in altitudes])

    assert np.all(np.isfinite(pressures))
    assert np.all(pressures > 0.0)
    assert np.all(np.diff(pressures) < 0.0)


def test_sea_level_pressure_gradient():
    # Hydrostatic equilibrium gives dP/dh = -rho*g at sea level.
    sea_level_density = 1.225
    gravity = 9.80665
    step_m = 1.0

    gradient = (
        GetStandardAtmPressure(step_m) - GetStandardAtmPressure(-step_m)
    ) / (2.0 * step_m)

    assert gradient == pytest.approx(-sea_level_density * gravity, rel=1e-4)
