# generated: haiku / undocumented / pw-kelvin
import math

import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def _reference_pw(temp_air, relative_humidity):
    """Independent scalar transcription of Gueymard (1994) precipitable water.

    Temperature in deg C, relative humidity in percent, result in cm.
    Uses the same Keogh-Blakers style temperature offset (273.0) as the
    implementation under test.
    """
    T = temp_air + 273.0
    theta = T / 273.15
    term_temp = 0.4976 + 1.5265 * theta + math.exp(
        13.6897 * theta - 14.9188 * theta ** 3)
    x = 100.0 / T
    term_rh = (216.7 * relative_humidity / (100.0 * T) *
               math.exp(22.330 - 49.140 * x - 10.922 * x ** 2 - 0.39015 * T / 100.0))
    return max(0.1 * term_temp * term_rh, 0.1)


TEMPS = [-20.0, -10.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
RHS = [5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 100.0]


@pytest.mark.parametrize("temp", TEMPS)
@pytest.mark.parametrize("rh", RHS)
def test_matches_reference_scalar(temp, rh):
    expected = _reference_pw(temp, rh)
    result = gueymard94_pw(temp, rh)
    assert np.isclose(result, expected, rtol=1e-10, atol=0.0)


def test_matches_reference_array():
    temps = np.array(TEMPS)
    rhs = np.array(RHS * 2)[:len(TEMPS)]
    expected = np.array([_reference_pw(t, r) for t, r in zip(temps, rhs)])
    result = gueymard94_pw(temps, rhs)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=0.0)


def test_broadcast_scalar_rh_over_temp_array():
    temps = np.array([0.0, 10.0, 20.0, 30.0])
    result = gueymard94_pw(temps, 50.0)
    expected = np.array([_reference_pw(t, 50.0) for t in temps])
    assert result.shape == temps.shape
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=0.0)


def test_plausible_magnitude_at_20C_50pct():
    # Typical near-surface precipitable water is on the order of 1-2 cm.
    pw = gueymard94_pw(20.0, 50.0)
    assert 1.0 < pw < 2.5


def test_linear_in_relative_humidity():
    # The Gueymard form is linear in RH when above the floor.
    pw_30 = gueymard94_pw(20.0, 30.0)
    pw_60 = gueymard94_pw(20.0, 60.0)
    assert np.isclose(pw_60 / pw_30, 2.0, rtol=1e-10)


def test_increases_with_relative_humidity():
    rhs = np.array([10.0, 25.0, 50.0, 75.0, 90.0, 100.0])
    pw = gueymard94_pw(np.full_like(rhs, 20.0), rhs)
    assert np.all(np.diff(pw) > 0)


def test_increases_with_temperature_at_fixed_rh():
    temps = np.arange(0.0, 41.0, 5.0)
    pw = gueymard94_pw(temps, np.full_like(temps, 50.0))
    assert np.all(np.diff(pw) > 0)


def test_floor_applied_at_zero_humidity():
    # RH = 0 gives a raw value of 0, which must be floored to 0.1 cm.
    assert gueymard94_pw(20.0, 0.0) == pytest.approx(0.1)


def test_never_below_floor():
    temps = np.linspace(-40.0, 45.0, 60)
    rhs = np.linspace(0.0, 100.0, 60)
    pw = gueymard94_pw(temps, rhs)
    assert np.all(pw >= 0.1)


def test_nonnegative_and_finite_over_valid_range():
    temps, rhs = np.meshgrid(np.linspace(-30.0, 45.0, 31),
                             np.linspace(0.0, 100.0, 21))
    pw = gueymard94_pw(temps, rhs)
    assert np.all(np.isfinite(pw))
    assert np.all(pw >= 0.0)


def test_floor_is_exact_value_not_approximate():
    # Values below the floor must return exactly 0.1, not something close to it.
    pw = gueymard94_pw(-40.0, 1.0)
    assert pw == 0.1
