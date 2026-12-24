# generated: haiku / informed / atm-exponent
import math

import numpy as np
import pytest

import psychrolib
from psychrolib import GetStandardAtmPressure

psychrolib.SetUnitSystem(psychrolib.SI)

# Documented equation (ASHRAE Handbook - Fundamentals 2017, ch. 1, eqn 3), SI form:
#   P [Pa] = 101325 * (1 - 2.25577e-5 * z) ** 5.2559,  z in m
# ASHRAE uses the exponent 5.2559 in both unit systems. The implementation's SI
# branch uses 5.5259, so the tests below are expected to fail on that branch.


def _documented_pressure(z):
    return 101325 * math.pow(1 - 2.25577e-05 * z, 5.2559)


def test_sea_level_is_standard_atmosphere():
    # z = 0: (1 - 0)^5.2559 = 1, so P = 101325 * 1 = 101325 Pa exactly
    assert GetStandardAtmPressure(0.0) == pytest.approx(101325.0, rel=1e-12)


def test_1000m_matches_hand_computed_value():
    # factor = 1 - 2.25577e-5 * 1000 = 1 - 0.0225577 = 0.9774423
    # ln(0.9774423) = -0.0228160
    # exponent = -0.0228160 * 5.2559 = -0.1199187
    # exp(-0.1199187) = 0.8869925
    # P = 101325 * 0.8869925 = 89874.5 Pa
    assert GetStandardAtmPressure(1000.0) == pytest.approx(89874.5, rel=1e-4)


def test_5000m_matches_hand_computed_value():
    # factor = 1 - 2.25577e-5 * 5000 = 1 - 0.1127885 = 0.8872115
    # ln(0.8872115) = -0.1196718
    # exponent = -0.1196718 * 5.2559 = -0.6289830
    # exp(-0.6289830) = 0.5331337
    # P = 101325 * 0.5331337 = 54019.7 Pa
    assert GetStandardAtmPressure(5000.0) == pytest.approx(54019.7, rel=1e-4)


@pytest.mark.parametrize("z", [0.0, 250.0, 1000.0, 2500.0, 5000.0, 8848.0, 11000.0])
def test_matches_documented_equation_exactly(z):
    # Compares the implementation directly against the documented equation
    # evaluated at the same altitude.
    assert GetStandardAtmPressure(z) == pytest.approx(_documented_pressure(z), rel=1e-12)


def test_pressure_is_strictly_decreasing_with_altitude():
    altitudes = np.linspace(0.0, 10000.0, 101)
    pressures = np.array([GetStandardAtmPressure(float(z)) for z in altitudes])
    assert np.all(np.diff(pressures) < 0.0)


def test_pressure_is_positive_over_troposphere_range():
    altitudes = np.linspace(0.0, 11000.0, 111)
    pressures = np.array([GetStandardAtmPressure(float(z)) for z in altitudes])
    assert np.all(pressures > 0.0)
