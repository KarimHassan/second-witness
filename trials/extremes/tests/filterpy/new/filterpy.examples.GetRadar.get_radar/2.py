import importlib

import numpy as np
import pytest

from filterpy.examples.GetRadar import get_radar

SPEED = 100.0       # m/s, from the documentation
ALTITUDE = 1000.0   # "1K altitude"


def fresh_radar():
    """Reload the module so that each test starts a new simulation."""
    np.random.seed(1234)
    module = importlib.import_module("filterpy.examples.GetRadar")
    return importlib.reload(module).get_radar


def test_returns_finite_positive_scalar():
    result = get_radar(0.05)
    assert np.ndim(result) == 0
    assert np.isfinite(result)
    assert result > 0


def test_range_is_not_below_altitude_beyond_noise():
    radar = fresh_radar()
    results = np.array([radar(0.05) for _ in range(200)])
    # slant = sqrt(horizontal^2 + 1000^2) >= 1000
    # 30% margin is six times the stated 5% noise: 1000 * 0.7 = 700
    assert np.all(results > 0.7 * ALTITUDE)


def test_long_run_range_follows_speed():
    radar = fresh_radar()
    dt = 1000.0
    results = np.array([radar(dt) for _ in range(2000)])
    k = np.arange(1, 2001)
    # horizontal after k calls = 100 m/s * 1000 s * k = 1e5 * k m
    # the 1000 m altitude changes this by less than 0.01%
    expected = SPEED * dt * k
    ratio = results[99:] / expected[99:]
    np.testing.assert_allclose(np.mean(ratio), 1.0, rtol=0.02)


def test_measurements_are_noisy_at_about_five_percent():
    radar = fresh_radar()
    dt = 1000.0
    results = np.array([radar(dt) for _ in range(2000)])
    k = np.arange(1, 2001)
    # true range is about 100 * 1000 * k = 1e5 * k m
    ratio = results[99:] / (SPEED * dt * k[99:])
    # "about 5%": require noticeable noise, well under twice the stated figure
    assert 0.01 < np.std(ratio) < 0.1


def test_very_large_dt_gives_very_large_range():
    radar = fresh_radar()
    result = radar(1e11)
    # 100 m/s * 1e11 s = 1e13 m; altitude is negligible
    # rtol is six times the 5% noise
    np.testing.assert_allclose(result, 1e13, rtol=0.3)


def test_second_call_advances_by_its_own_dt():
    radar = fresh_radar()
    first = radar(1e8)
    second = radar(3e8)
    # first:  100 * 1e8 = 1e10 m
    np.testing.assert_allclose(first, 1e10, rtol=0.3)
    # second: 100 * (1e8 + 3e8) = 4e10 m
    np.testing.assert_allclose(second, 4e10, rtol=0.3)


def test_smaller_second_dt_still_accumulates_position():
    radar = fresh_radar()
    radar(1e9)
    second = radar(1.0)
    # 100 * (1e9 + 1) = 1.00000001e11 m
    np.testing.assert_allclose(second, 1.00000001e11, rtol=0.3)


# NOT SETTLED: the starting horizontal position is not stated, so short-range values cannot be computed; where is the object at the first call?
# NOT SETTLED: "about 5% measurement noise" has no definition; is it one standard deviation or a bound, and is it 5% of slant range, horizontal distance or another quantity?
