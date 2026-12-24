# generated: haiku / doc-only / psychrolib.GetMoistAirEnthalpy
import numpy as np
import pytest
import psychrolib
from psychrolib import GetMoistAirEnthalpy

psychrolib.SetUnitSystem(psychrolib.SI)

# Documented equation (ASHRAE Fundamentals 2017, ch. 1, eqn 30), SI:
#   h [kJ/kg_dry_air] = 1.006 * t + W * (2501 + 1.86 * t),  t in degC, W in kg/kg
# Output is in J/kg, so multiply the kJ/kg result by 1000.

ABS_TOL = 1e-6   # J/kg
REL_TOL = 1e-9


def test_zero_temperature_zero_humidity_gives_zero_enthalpy():
    # h = 1.006*0 + 0*(2501 + 1.86*0) = 0 kJ/kg -> 0 J/kg
    assert GetMoistAirEnthalpy(0.0, 0.0) == pytest.approx(0.0, rel=REL_TOL, abs=ABS_TOL)


def test_dry_air_sensible_enthalpy_at_20C():
    # W = 0: h = 1.006*20 = 20.12 kJ/kg -> 20120 J/kg
    expected = 20120.0
    assert GetMoistAirEnthalpy(20.0, 0.0) == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL)


def test_latent_term_at_zero_dry_bulb():
    # T = 0: h = 0 + 0.01*(2501 + 0) = 25.01 kJ/kg -> 25010 J/kg
    expected = 25010.0
    assert GetMoistAirEnthalpy(0.0, 0.01) == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL)


def test_moist_air_at_20C_humidity_ratio_0p01():
    # 1.006*20 = 20.12
    # 1.86*20 = 37.2; 2501 + 37.2 = 2538.2; 0.01*2538.2 = 25.382
    # total = 20.12 + 25.382 = 45.502 kJ/kg -> 45502 J/kg
    expected = 45502.0
    assert GetMoistAirEnthalpy(20.0, 0.01) == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL)


def test_moist_air_at_30C_humidity_ratio_0p02():
    # 1.006*30 = 30.18
    # 1.86*30 = 55.8; 2501 + 55.8 = 2556.8; 0.02*2556.8 = 51.136
    # total = 30.18 + 51.136 = 81.316 kJ/kg -> 81316 J/kg
    expected = 81316.0
    assert GetMoistAirEnthalpy(30.0, 0.02) == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL)


def test_subzero_temperature_moist_air():
    # 1.006*(-10) = -10.06
    # 1.86*(-10) = -18.6; 2501 - 18.6 = 2482.4; 0.001*2482.4 = 2.4824
    # total = -10.06 + 2.4824 = -7.5776 kJ/kg -> -7577.6 J/kg
    expected = -7577.6
    assert GetMoistAirEnthalpy(-10.0, 0.001) == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL)


def test_enthalpy_is_linear_in_humidity_ratio_at_fixed_temperature():
    # At T = 20 C, h = 20120 + W * (2501 + 1.86*20) * 1000
    #              = 20120 + W * 2538200 J/kg
    # W = 0.005 -> 20120 + 12691 = 32811
    # W = 0.010 -> 20120 + 25382 = 45502
    # W = 0.020 -> 20120 + 50764 = 70884
    ws = np.array([0.0, 0.005, 0.01, 0.02])
    expected = 20120.0 + 2538200.0 * ws
    actual = np.array([GetMoistAirEnthalpy(20.0, float(w)) for w in ws])
    np.testing.assert_allclose(actual, expected, rtol=REL_TOL, atol=ABS_TOL)


def test_enthalpy_difference_in_temperature_at_fixed_humidity_ratio():
    # dh/dT at fixed W = (1.006 + 1.86*W) * 1000 J/kg per degC
    # W = 0.015: slope = 1.006 + 0.0279 = 1.0339 kJ/kg per degC
    # h(10, 0.015) = 10.06 + 0.015*(2501 + 18.6) = 10.06 + 37.794 = 47.854 kJ/kg
    # h(25, 0.015) = 25.15 + 0.015*(2501 + 46.5) = 25.15 + 38.2125 = 63.3625 kJ/kg
    # difference = 15.5085 kJ/kg -> 15508.5 J/kg
    h_low = GetMoistAirEnthalpy(10.0, 0.015)
    h_high = GetMoistAirEnthalpy(25.0, 0.015)
    expected_diff = 15508.5
    assert (h_high - h_low) == pytest.approx(expected_diff, rel=REL_TOL, abs=ABS_TOL)


def test_numpy_float64_inputs_match_python_float_result():
    # Same state as the 20 C, W = 0.01 case: 45502 J/kg
    expected = 45502.0
    result = GetMoistAirEnthalpy(np.float64(20.0), np.float64(0.01))
    assert float(result) == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL)
