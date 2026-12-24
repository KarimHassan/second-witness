# generated: haiku / undocumented / volume-ratio
import math

import numpy as np
import pytest
import psychrolib
from psychrolib import GetMoistAirVolume

psychrolib.SetUnitSystem(psychrolib.SI)

# Reference values (ASHRAE Fundamentals, SI).
R_DA = 287.042                  # J/(kg*K), dry-air gas constant
K_OFFSET = 273.15               # K at 0 degC
MOIST_VOLUME_COEF = 1.607858    # specific volume factor: v = R_da*T*(1 + 1.6078*W)/P

# NOTE: The implementation under test uses 0.621945 in its SI branch instead of
# 1.607858. The humidity-dependent tests below encode the physically correct
# result, so they are expected to fail against that implementation.


def expected_volume(t_c, w, p):
    return R_DA * (t_c + K_OFFSET) * (1.0 + MOIST_VOLUME_COEF * w) / p


def test_dry_air_volume_at_20C_sea_level():
    v = GetMoistAirVolume(20.0, 0.0, 101325.0)
    assert v == pytest.approx(R_DA * (20.0 + K_OFFSET) / 101325.0, rel=1e-6)


def test_dry_air_volume_known_value_at_20C():
    # Dry air at 20 degC and 101.325 kPa has specific volume ~0.8305 m^3/kg.
    v = GetMoistAirVolume(20.0, 0.0, 101325.0)
    assert v == pytest.approx(0.8305, abs=1e-4)


def test_moist_air_volume_matches_formula_at_20C_w_0_01():
    v = GetMoistAirVolume(20.0, 0.01, 101325.0)
    assert v == pytest.approx(expected_volume(20.0, 0.01, 101325.0), rel=1e-6)


def test_moist_air_volume_known_value_at_20C_w_0_01():
    # Expected ~0.8438 m^3/kg for 20 degC, W = 0.01, 101.325 kPa.
    v = GetMoistAirVolume(20.0, 0.01, 101325.0)
    assert v == pytest.approx(0.8438, abs=1e-4)


def test_humidity_slope_matches_ideal_gas_coefficient():
    t_c, p = 25.0, 101325.0
    v0 = GetMoistAirVolume(t_c, 0.0, p)
    v1 = GetMoistAirVolume(t_c, 0.02, p)
    slope = (v1 - v0) / 0.02
    expected_slope = R_DA * (t_c + K_OFFSET) * MOIST_VOLUME_COEF / p
    assert slope == pytest.approx(expected_slope, rel=1e-4)


def test_volume_scales_with_absolute_temperature():
    temps = np.array([-20.0, 0.0, 20.0, 40.0])
    w = 0.005
    vols = np.array([GetMoistAirVolume(t, w, 101325.0) for t in temps])
    ratios = vols / (temps + K_OFFSET)
    assert np.allclose(ratios, ratios[0], rtol=1e-6)


def test_volume_inversely_proportional_to_pressure():
    v_low = GetMoistAirVolume(20.0, 0.01, 101325.0)
    v_high = GetMoistAirVolume(20.0, 0.01, 2 * 101325.0)
    assert v_low / v_high == pytest.approx(2.0, rel=1e-6)


def test_volume_increases_with_humidity_ratio():
    ws = np.linspace(0.0, 0.02, 5)
    vols = np.array([GetMoistAirVolume(20.0, w, 101325.0) for w in ws])
    assert np.all(np.diff(vols) > 0)


def test_negative_humidity_ratio_raises_value_error():
    with pytest.raises(ValueError):
        GetMoistAirVolume(20.0, -0.001, 101325.0)


def test_zero_humidity_ratio_matches_dry_air():
    v = GetMoistAirVolume(20.0, 0.0, 101325.0)
    assert v == pytest.approx(expected_volume(20.0, 0.0, 101325.0), rel=1e-6)


def test_returns_positive_finite_float():
    v = GetMoistAirVolume(30.0, 0.015, 101325.0)
    assert isinstance(v, float)
    assert math.isfinite(v)
    assert v > 0.0
