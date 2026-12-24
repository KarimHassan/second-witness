# generated: haiku / code-visible / pw-floor
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _reference_pw(temp_air_c, relative_humidity_pct):
    """Direct transcription of the equations in the gueymard94_pw docstring.

    Unlike the function under test, this applies no output clamping.
    """
    T = np.asarray(temp_air_c, dtype=float) + 273.15
    RH = np.asarray(relative_humidity_pct, dtype=float)
    theta = T / 273.15

    # Eq. 4 of Gueymard (1994): apparent water vapor scale height (km)
    Hv = 0.4976 + 1.5265 * theta + np.exp(13.6897 * theta - 14.9188 * theta**3)

    # Eq. 1 of Gueymard (1993): saturation vapor pressure (mbar)
    es = np.exp(22.330 - 49.140 * (100 / T) - 10.922 * (100 / T)**2
                - 0.39015 * T / 100)

    # Eq. 2 of Gueymard (1994): surface water vapor density (g/m^3), RH in %
    rho_v = 216.7 * (RH / 100.0) * es / T

    # Eq. 1 of Gueymard (1994): precipitable water (cm)
    return 0.1 * Hv * rho_v


# NOTE: The implementation under test currently applies np.minimum(pw, 0.1),
# which caps every result at 0.1 cm. That is inconsistent with the physics
# (humid air holds several cm of precipitable water) and with the tests below.
# The clamp is expected to be a lower bound (np.maximum), so the tests that
# exercise humid conditions are written against that expectation and will
# fail until the clamp is corrected.


def test_matches_documented_equations_on_grid():
    temps = np.linspace(0.0, 40.0, 9)
    rhs = np.linspace(20.0, 100.0, 9)
    T_grid, RH_grid = np.meshgrid(temps, rhs)

    expected = _reference_pw(T_grid, RH_grid)
    actual = gueymard94_pw(T_grid, RH_grid)

    np.testing.assert_allclose(actual, expected, rtol=1e-9)


def test_typical_condition_20C_50pct_is_physically_plausible():
    # 20 C, 50 % RH is near-typical surface air; the reference equations
    # give roughly 1.87 cm. Accept a generous band around that value.
    pw = float(gueymard94_pw(20.0, 50.0))

    assert 1.5 <= pw <= 2.3


def test_humid_condition_not_capped_at_0p1_cm():
    # Warm, saturated air holds far more than 0.1 cm of precipitable water.
    pw = float(gueymard94_pw(30.0, 100.0))

    assert pw > 0.1
    np.testing.assert_allclose(pw, _reference_pw(30.0, 100.0), rtol=1e-9)


def test_linear_in_relative_humidity():
    # Water vapor density is proportional to RH, and nothing else depends
    # on RH, so pw / RH must be constant at fixed temperature.
    rhs = np.array([20.0, 40.0, 60.0, 80.0, 100.0])
    pw = gueymard94_pw(np.full_like(rhs, 20.0), rhs)

    ratio = pw / rhs
    np.testing.assert_allclose(ratio, np.full_like(ratio, ratio[0]), rtol=1e-9)


def test_increases_with_temperature_at_fixed_rh():
    temps = np.linspace(0.0, 40.0, 41)
    pw = gueymard94_pw(temps, np.full_like(temps, 50.0))

    assert np.all(np.diff(pw) > 0)


def test_increases_with_relative_humidity_at_fixed_temperature():
    rhs = np.linspace(20.0, 100.0, 17)
    pw = gueymard94_pw(np.full_like(rhs, 25.0), rhs)

    assert np.all(np.diff(pw) > 0)


def test_array_input_matches_scalar_evaluation():
    temps = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    rhs = np.array([30.0, 50.0, 70.0, 90.0, 100.0])

    vector = gueymard94_pw(temps, rhs)
    scalar = np.array([float(gueymard94_pw(t, r)) for t, r in zip(temps, rhs)])

    assert vector.shape == temps.shape
    np.testing.assert_allclose(vector, scalar, rtol=1e-12)


def test_scalar_input_returns_scalar():
    result = gueymard94_pw(15.0, 60.0)

    assert np.ndim(result) == 0


def test_output_is_finite_over_typical_range():
    temps = np.linspace(0.0, 40.0, 21)
    rhs = np.linspace(20.0, 100.0, 21)
    T_grid, RH_grid = np.meshgrid(temps, rhs)

    pw = gueymard94_pw(T_grid, RH_grid)

    assert np.all(np.isfinite(pw))


def test_result_is_at_least_floor_for_very_dry_air():
    # Intended behavior: the result is floored at 0.1 cm. Very dry, cold
    # air would otherwise give a raw value well below that floor.
    pw = float(gueymard94_pw(-30.0, 1.0))

    assert pw >= 0.1
