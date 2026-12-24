# generated: haiku / informed / volume-ratio
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)
from psychrolib import GetMoistAirVolume

# ASHRAE Handbook - Fundamentals (2017) ch. 1: gas constant of dry air, SI
R_DA_SI = 287.042  # J kg^-1 K^-1
# Eqn 26: v = R_da * T * (1 + 1.607858 * W) / p, with 1.607858 = 1/0.621945 (epsilon^-1)
EPS_INV = 1.607858
ZERO_C_IN_K = 273.15


def test_dry_air_20C_1atm_matches_ideal_gas():
    # W = 0, so v = R_da * T / p
    # T = 20 + 273.15 = 293.15 K; p = 101325 Pa
    # 287.042 * 293.15 = 84146.3623; 84146.3623 / 101325 = 0.830460
    expected = 0.830460
    assert GetMoistAirVolume(20.0, 0.0, 101325.0) == pytest.approx(expected, rel=1e-4)


def test_dry_air_0C_100kPa_matches_ideal_gas():
    # W = 0; T = 273.15 K; p = 100000 Pa
    # 287.042 * 273.15 = 78405.522; 78405.522 / 100000 = 0.784055
    expected = 0.784055
    assert GetMoistAirVolume(0.0, 0.0, 100000.0) == pytest.approx(expected, rel=1e-4)


def test_moist_air_20C_W0p01_1atm_matches_eqn26():
    # Dry-air volume at 20 C, 101325 Pa: 0.830460 (from test above)
    # factor = 1 + 1.607858 * 0.01 = 1.01607858
    # v = 0.830460 * 1.01607858 = 0.830460 + 0.013353 = 0.843813
    expected = 0.843813
    # Expected to fail with the current code: the SI branch uses 0.621945 where
    # eqn 26 requires 1.607858 (epsilon^-1). With 0.621945 the result is
    # 0.830460 * 1.00621945 = 0.835625.
    assert GetMoistAirVolume(20.0, 0.01, 101325.0) == pytest.approx(expected, rel=1e-4)


def test_moist_air_0C_W0p02_100kPa_matches_eqn26():
    # Dry-air volume at 0 C, 100000 Pa: 0.784055
    # factor = 1 + 1.607858 * 0.02 = 1.03215716
    # v = 0.784055 * 1.03215716 = 0.784055 + 0.025213 = 0.809268
    expected = 0.809268
    assert GetMoistAirVolume(0.0, 0.02, 100000.0) == pytest.approx(expected, rel=1e-4)


def test_volume_is_inversely_proportional_to_pressure():
    # v is proportional to 1/p at fixed T and W: v(p) * p is constant
    v1 = GetMoistAirVolume(25.0, 0.012, 90000.0)
    v2 = GetMoistAirVolume(25.0, 0.012, 180000.0)
    assert v1 == pytest.approx(2.0 * v2, rel=1e-9)


def test_volume_is_proportional_to_absolute_temperature_at_zero_humidity():
    # W = 0: v proportional to T in kelvin
    # ratio = (20 + 273.15) / (0 + 273.15) = 293.15 / 273.15 = 1.073220
    v20 = GetMoistAirVolume(20.0, 0.0, 101325.0)
    v0 = GetMoistAirVolume(0.0, 0.0, 101325.0)
    assert v20 / v0 == pytest.approx(293.15 / 273.15, rel=1e-9)


def test_volume_increases_linearly_with_humidity_ratio():
    # At fixed T and p, v = A * (1 + 1.607858 * W), so the increment per unit W is
    # constant: [v(W2) - v(W1)] / (W2 - W1) = A * 1.607858.
    # Here A = v(W=0) = 0.830460 at 20 C, 101325 Pa.
    # Increment slope = 0.830460 * 1.607858 = 1.335261
    v0 = GetMoistAirVolume(20.0, 0.0, 101325.0)
    v1 = GetMoistAirVolume(20.0, 0.01, 101325.0)
    v2 = GetMoistAirVolume(20.0, 0.02, 101325.0)
    slope1 = (v1 - v0) / 0.01
    slope2 = (v2 - v1) / 0.01
    assert np.isclose(slope1, slope2, rtol=1e-9)
    assert slope1 == pytest.approx(1.335261, rel=1e-4)
    assert slope1 == pytest.approx(v0 * EPS_INV, rel=1e-9)
