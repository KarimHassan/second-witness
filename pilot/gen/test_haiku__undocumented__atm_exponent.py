# generated: haiku / undocumented / atm-exponent
import math

import numpy as np
import pytest

import psychrolib
from psychrolib import GetStandardAtmPressure

psychrolib.SetUnitSystem(psychrolib.SI)

# Reference values from the ASHRAE standard atmosphere model:
#   P(h) = 101325 * (1 - 2.25577e-5 * h) ** 5.25588   (h in metres, P in Pa)
# The implementation under test uses exponent 5.5259, which differs from the
# standard exponent 5.2559. The altitude-dependent tests below are expected to
# fail until that exponent is corrected. The sea-level test does not depend on
# the exponent and should pass either way.


def _reference_pressure_pa(altitude_m: float) -> float:
    return 101325.0 * math.pow(1.0 - 2.25577e-5 * altitude_m, 5.25588)


def test_sea_level_pressure_is_standard_atmosphere():
    assert GetStandardAtmPressure(0.0) == pytest.approx(101325.0, rel=1e-9)


def test_returns_float():
    assert isinstance(GetStandardAtmPressure(0.0), float)
    assert isinstance(GetStandardAtmPressure(1000.0), float)


def test_pressure_at_1000_m():
    assert GetStandardAtmPressure(1000.0) == pytest.approx(89875.0, rel=1e-4)


def test_pressure_at_2000_m():
    assert GetStandardAtmPressure(2000.0) == pytest.approx(79495.0, rel=1e-4)


def test_pressure_at_5000_m():
    assert GetStandardAtmPressure(5000.0) == pytest.approx(54019.0, rel=1e-4)


def test_pressure_at_tropopause_11000_m():
    assert GetStandardAtmPressure(11000.0) == pytest.approx(22632.0, rel=1e-3)


def test_matches_reference_formula_across_range():
    for h in np.linspace(0.0, 11000.0, 25):
        expected = _reference_pressure_pa(float(h))
        assert GetStandardAtmPressure(float(h)) == pytest.approx(expected, rel=1e-6)


def test_pressure_decreases_monotonically_with_altitude():
    altitudes = np.linspace(0.0, 11000.0, 50)
    pressures = np.array([GetStandardAtmPressure(float(h)) for h in altitudes])
    assert np.all(np.diff(pressures) < 0.0)


def test_pressure_is_positive_across_troposphere():
    for h in (0.0, 1000.0, 5000.0, 11000.0):
        assert GetStandardAtmPressure(h) > 0.0
