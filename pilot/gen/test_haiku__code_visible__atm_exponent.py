# generated: haiku / code-visible / atm-exponent
# Tests for psychrolib.GetStandardAtmPressure (SI)
# NOTE: The SI branch currently uses exponent 5.5259. ASHRAE Fundamentals eqn 3 uses 5.2559 for SI
# as well (only the coefficient changes), so the reference-value tests below are expected to fail
# against the current implementation.
import psychrolib
import pytest
import numpy as np
from psychrolib import GetStandardAtmPressure

psychrolib.SetUnitSystem(psychrolib.SI)

SEA_LEVEL_PA = 101325.0
SI_COEFF = 2.25577e-05
ASHRAE_EXPONENT = 5.2559


def _ashrae_reference_pa(altitude_m):
    return SEA_LEVEL_PA * (1.0 - SI_COEFF * altitude_m) ** ASHRAE_EXPONENT


def test_sea_level_returns_standard_pressure():
    assert GetStandardAtmPressure(0.0) == pytest.approx(SEA_LEVEL_PA, rel=1e-12)


def test_known_value_at_1000_m():
    # ASHRAE standard atmosphere table: 1000 m -> 89875 Pa
    assert GetStandardAtmPressure(1000.0) == pytest.approx(89875.0, rel=2e-5)


def test_known_value_at_2000_m():
    # ASHRAE standard atmosphere table: 2000 m -> 79495 Pa
    assert GetStandardAtmPressure(2000.0) == pytest.approx(79495.0, rel=2e-5)


@pytest.mark.parametrize(
    "altitude_m",
    [-500.0, 0.0, 250.0, 1500.0, 3000.0, 5000.0, 8000.0, 11000.0],
)
def test_matches_ashrae_equation(altitude_m):
    assert GetStandardAtmPressure(altitude_m) == pytest.approx(
        _ashrae_reference_pa(altitude_m), rel=1e-9
    )


def test_pressure_decreases_monotonically_with_altitude():
    altitudes = np.linspace(0.0, 11000.0, 200)
    values = np.array([GetStandardAtmPressure(float(z)) for z in altitudes])
    assert np.all(np.diff(values) < 0.0)


def test_pressure_is_positive_throughout_troposphere():
    for z in np.linspace(0.0, 11000.0, 50):
        assert GetStandardAtmPressure(float(z)) > 0.0


def test_returns_python_float():
    assert isinstance(GetStandardAtmPressure(1000.0), float)
