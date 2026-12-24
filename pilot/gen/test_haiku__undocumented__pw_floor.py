# generated: haiku / undocumented / pw-floor
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def test_reference_value_20C_50pct_rh():
    # Hand-evaluated from the Gueymard (1994) equations at T = 20 C, RH = 50 %.
    # Expected ~1.867 cm. The current implementation clamps with np.minimum(pw, 0.1),
    # which caps every value at 0.1 cm, so this test is expected to fail until the
    # floor is applied with np.maximum.
    pw = gueymard94_pw(20.0, 50.0)
    assert pw == pytest.approx(1.867, rel=1e-3)


def test_pw_increases_with_relative_humidity():
    rh = np.array([10.0, 30.0, 50.0, 70.0, 90.0])
    pw = gueymard94_pw(20.0, rh)
    assert np.all(np.diff(pw) > 0)


def test_pw_increases_with_temperature():
    temps = np.array([0.0, 10.0, 20.0, 30.0])
    pw = gueymard94_pw(temps, 50.0)
    assert np.all(np.diff(pw) > 0)


def test_pw_linear_in_relative_humidity():
    # The vapor density term is proportional to RH, so doubling RH doubles pw
    # (as long as neither value is affected by the 0.1 cm floor).
    pw_40 = gueymard94_pw(20.0, 40.0)
    pw_80 = gueymard94_pw(20.0, 80.0)
    assert pw_80 == pytest.approx(2.0 * pw_40, rel=1e-9)


def test_pw_floor_applies_for_dry_air():
    # Documented behavior: precipitable water is floored at 0.1 cm.
    # The current code uses np.minimum, which returns 0.0 here instead.
    pw = gueymard94_pw(20.0, 0.0)
    assert pw == pytest.approx(0.1)


def test_pw_is_at_least_floor_everywhere():
    temps = np.linspace(-40.0, 50.0, 50)
    rh = np.linspace(0.0, 100.0, 50)
    pw = gueymard94_pw(temps, rh)
    assert np.all(pw >= 0.1 - 1e-12)


def test_pw_vectorized_matches_scalar():
    temps = np.array([0.0, 15.0, 25.0])
    rh = np.array([20.0, 60.0, 90.0])
    vec = gueymard94_pw(temps, rh)
    scalars = np.array([gueymard94_pw(t, h) for t, h in zip(temps, rh)])
    assert vec.shape == temps.shape
    assert np.allclose(vec, scalars)


def test_pw_returns_finite_values_in_normal_range():
    temps = np.linspace(-20.0, 40.0, 25)
    rh = np.full_like(temps, 50.0)
    pw = gueymard94_pw(temps, rh)
    assert np.all(np.isfinite(pw))
