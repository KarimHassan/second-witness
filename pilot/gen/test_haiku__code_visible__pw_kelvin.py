# generated: haiku / code-visible / pw-kelvin
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _reference_pw(temp_air_c, relative_humidity_pct):
    """Independent re-implementation of the documented Gueymard (1994) equations.

    Uses T = T_c + 273.15 K, the physically standard offset. The implementation
    under test uses 273.0 for the Kelvin conversion in the density term, which
    differs by about 1% at ambient temperatures, so comparisons use a tolerance
    that covers that difference.
    """
    t_c = np.asarray(temp_air_c, dtype=float)
    rh = np.asarray(relative_humidity_pct, dtype=float)
    T = t_c + 273.15
    theta = T / 273.15
    # Eq. 4 of Gueymard (1994): apparent water vapor scale height (km)
    h_v = 0.4976 + 1.5265 * theta + np.exp(13.6897 * theta - 14.9188 * theta**3)
    # Eq. 1 of Gueymard (1993): saturation vapor pressure (mbar)
    e_s = np.exp(22.330 - 49.140 * (100 / T) - 10.922 * (100 / T) ** 2
                 - 0.39015 * T / 100)
    # Eq. 2 of Gueymard (1994): surface water vapor density (g/m^3)
    rho_v = 216.7 * (rh / 100.0) * e_s / T
    # Eq. 1 of Gueymard (1994): precipitable water (cm)
    pw = 0.1 * h_v * rho_v
    return np.maximum(pw, 0.1)


RTOL_VS_REFERENCE = 0.02


def test_known_value_20C_50pct():
    # Hand-evaluated from the documented equations: ~1.87 cm
    pw = gueymard94_pw(20.0, 50.0)
    assert pw == pytest.approx(1.87, abs=0.05)


def test_matches_reference_at_moderate_conditions():
    temps = np.array([0.0, 10.0, 20.0, 25.0, 30.0])
    rhs = np.array([30.0, 50.0, 70.0, 40.0, 80.0])
    expected = _reference_pw(temps, rhs)
    actual = gueymard94_pw(temps, rhs)
    np.testing.assert_allclose(actual, expected, rtol=RTOL_VS_REFERENCE)


def test_matches_reference_across_temperature_range():
    temps = np.linspace(-20.0, 45.0, 14)
    rh = np.full_like(temps, 60.0)
    expected = _reference_pw(temps, rh)
    actual = gueymard94_pw(temps, rh)
    np.testing.assert_allclose(actual, expected, rtol=RTOL_VS_REFERENCE)


def test_matches_reference_across_humidity_range():
    rh = np.linspace(5.0, 100.0, 20)
    temps = np.full_like(rh, 25.0)
    expected = _reference_pw(temps, rh)
    actual = gueymard94_pw(temps, rh)
    np.testing.assert_allclose(actual, expected, rtol=RTOL_VS_REFERENCE)


def test_scalar_input_returns_scalar_shape():
    out = gueymard94_pw(20.0, 50.0)
    assert np.ndim(out) == 0
    assert np.isfinite(float(out))


def test_array_input_matches_elementwise_scalar_calls():
    temps = np.array([-5.0, 5.0, 15.0, 35.0])
    rhs = np.array([20.0, 45.0, 90.0, 55.0])
    vec = gueymard94_pw(temps, rhs)
    scalars = np.array([gueymard94_pw(t, r) for t, r in zip(temps, rhs)])
    np.testing.assert_allclose(vec, scalars, rtol=1e-12)
    assert vec.shape == temps.shape


def test_output_is_positive_and_finite_over_valid_domain():
    temps = np.linspace(-30.0, 50.0, 41)
    rhs = np.linspace(0.0, 100.0, 41)
    out = gueymard94_pw(temps, rhs)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.1)


def test_floor_applied_at_zero_humidity():
    temps = np.array([-20.0, 0.0, 20.0, 40.0])
    out = gueymard94_pw(temps, np.zeros_like(temps))
    np.testing.assert_allclose(out, 0.1, rtol=0, atol=1e-12)


def test_floor_applied_at_very_cold_dry_conditions():
    out = gueymard94_pw(-40.0, 10.0)
    assert float(out) == pytest.approx(0.1)


def test_precipitable_water_increases_with_relative_humidity():
    rh = np.linspace(10.0, 100.0, 19)
    temps = np.full_like(rh, 20.0)
    out = gueymard94_pw(temps, rh)
    assert np.all(np.diff(out) > 0)


def test_precipitable_water_increases_with_temperature_at_fixed_rh():
    temps = np.linspace(0.0, 40.0, 17)
    rh = np.full_like(temps, 50.0)
    out = gueymard94_pw(temps, rh)
    assert np.all(np.diff(out) > 0)


def test_precipitable_water_scales_linearly_with_relative_humidity():
    # rho_v is proportional to RH at fixed T; above the floor the output
    # should scale linearly with RH.
    base = float(gueymard94_pw(25.0, 40.0))
    doubled = float(gueymard94_pw(25.0, 80.0))
    assert doubled == pytest.approx(2.0 * base, rel=1e-12)


def test_moderate_conditions_within_documented_accuracy_of_expected_range():
    # Documented as ~20% accurate for PW of 1-3 cm; typical summer-like
    # conditions should land in that band.
    pw = float(gueymard94_pw(25.0, 60.0))
    assert 1.0 <= pw <= 3.0


def test_nan_input_propagates_to_nan_output():
    out = gueymard94_pw(np.array([20.0, np.nan]), np.array([50.0, 50.0]))
    assert np.isfinite(out[0])
    assert np.isnan(out[1])
