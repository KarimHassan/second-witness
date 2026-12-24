# generated: haiku / doc-only / psychrolib.GetStandardAtmPressure
import math

import numpy as np
import pytest

import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

SEA_LEVEL_PA = 101325.0
LAPSE_COEF = 2.25577e-5
EXPONENT = 5.2559


def _reference_pressure_pa(z_m):
    # ASHRAE Handbook - Fundamentals (2017) ch. 1 eqn 3:
    # P = 101325 * (1 - 2.25577e-5 * z)^5.2559, z in metres, P in Pa
    return SEA_LEVEL_PA * (1.0 - LAPSE_COEF * z_m) ** EXPONENT


def test_sea_level_returns_standard_pressure():
    # z = 0: (1 - 0)^5.2559 = 1, so P = 101325 * 1 = 101325 Pa
    result = psychrolib.GetStandardAtmPressure(0.0)
    assert result == pytest.approx(101325.0, rel=1e-12)


def test_1000_m_matches_equation():
    # z = 1000: 1 - 2.25577e-5*1000 = 0.9774423
    # ln(0.9774423) = -0.0228160; * 5.2559 = -0.1199180
    # exp(-0.1199180) = 0.886993; * 101325 = 89874.6 Pa
    result = psychrolib.GetStandardAtmPressure(1000.0)
    assert result == pytest.approx(89874.6, rel=1e-4)


def test_2000_m_matches_equation():
    # z = 2000: 1 - 2.25577e-5*2000 = 0.954885
    # ln(0.954885) = -0.0461643; * 5.2559 = -0.2426341
    # exp(-0.2426341) = 0.784556; * 101325 = 79495.2 Pa
    result = psychrolib.GetStandardAtmPressure(2000.0)
    assert result == pytest.approx(79495.2, rel=1e-4)


def test_11000_m_tropopause_matches_equation():
    # z = 11000: 1 - 2.25577e-5*11000 = 0.7518653
    # ln(0.7518653) = -0.2851981; * 5.2559 = -1.4989727
    # exp(-1.4989727) = 0.2233595; * 101325 = 22633.0 Pa
    # (standard atmosphere tabulates 22632 Pa at 11 km)
    result = psychrolib.GetStandardAtmPressure(11000.0)
    assert result == pytest.approx(22633.0, rel=1e-3)


def test_matches_reference_equation_across_range():
    altitudes = [0.0, 250.0, 500.0, 1000.0, 1500.0, 3000.0, 5000.0, 8000.0, 11000.0]
    for z in altitudes:
        result = psychrolib.GetStandardAtmPressure(z)
        assert result == pytest.approx(_reference_pressure_pa(z), rel=1e-10), z


def test_below_sea_level_exceeds_standard_pressure():
    # z = -100: 1 + 2.25577e-3 = 1.00225577, raised to 5.2559 > 1,
    # so P > 101325 Pa; reference gives about 102532 Pa
    result = psychrolib.GetStandardAtmPressure(-100.0)
    assert result > SEA_LEVEL_PA
    assert result == pytest.approx(_reference_pressure_pa(-100.0), rel=1e-10)


def test_pressure_decreases_monotonically_with_altitude():
    zs = np.linspace(0.0, 11000.0, 111)
    pressures = np.array([psychrolib.GetStandardAtmPressure(float(z)) for z in zs])
    assert np.all(np.diff(pressures) < 0.0)


def test_pressure_positive_within_troposphere():
    # Equation is valid up to 11 km; pressure stays in (0, 101325] there.
    for z in [0.0, 1000.0, 5000.0, 11000.0]:
        result = psychrolib.GetStandardAtmPressure(z)
        assert 0.0 < result <= SEA_LEVEL_PA


def test_returns_float_type():
    result = psychrolib.GetStandardAtmPressure(1500.0)
    assert isinstance(result, float)
    assert math.isfinite(result)
