import importlib
import random

import numpy as np
import pytest

import filterpy.examples.GetRadar as radar_module
from filterpy.examples.GetRadar import get_radar


@pytest.fixture
def radar():
    """Return get_radar with any hidden state reset and the noise seeded."""
    np.random.seed(1234)
    random.seed(1234)
    importlib.reload(radar_module)
    return radar_module.get_radar


def test_imported_function_is_callable():
    assert callable(get_radar)


def test_returns_finite_real_scalar(radar):
    got = radar(0.05)
    assert np.ndim(got) == 0
    assert np.isrealobj(got)
    assert np.isfinite(got)


def test_slant_range_is_not_below_altitude(radar):
    ranges = np.array([radar(0.05) for _ in range(200)])
    # slant = sqrt(x**2 + 1000**2) >= 1000
    # allow 5 sigma of 5% noise: 1000 * (1 - 5*0.05) = 750
    assert np.all(ranges >= 750.0)


def test_long_interval_range_matches_speed(radar):
    got = radar(1.0e4)
    # x = 100 m/s * 1e4 s = 1e6 m; sqrt(1e6**2 + 1e3**2) = 1000000.5 m
    # rtol = 5 sigma of 5% noise
    np.testing.assert_allclose(got, 1000000.5, rtol=0.25)


def test_very_large_interval(radar):
    got = radar(1.0e12)
    # x = 100 * 1e12 = 1e14 m; the 1e3 m altitude is negligible, slant = 1e14 m
    np.testing.assert_allclose(got, 1.0e14, rtol=0.25)


def test_second_call_uses_new_dt_and_accumulates_time(radar):
    first = radar(1.0e4)
    second = radar(3.0e4)
    # first:  100 * 1e4         = 1e6 m
    # second: 100 * (1e4 + 3e4) = 4e6 m
    np.testing.assert_allclose(first, 1.0e6, rtol=0.25)
    np.testing.assert_allclose(second, 4.0e6, rtol=0.25)


def test_average_speed_over_many_calls(radar):
    ranges = np.array([radar(1.0e4) for _ in range(400)])
    # after call k: x = 100 * 1e4 * k = 1e6 * k m
    expected = 1.0e6 * np.arange(1, 401)
    # the median ratio averages out the noise
    np.testing.assert_allclose(np.median(ranges / expected), 1.0, rtol=0.03)


def test_measurements_contain_noise(radar):
    ranges = np.array([radar(1.0e4) for _ in range(50)])
    # noiseless increments would all be 100 * 1e4 = 1e6 m
    increments = np.diff(ranges)
    assert np.std(increments) > 1e-3


# NOT SETTLED: the starting horizontal position and direction of travel are not given; where is the object at the first call, and is it approaching or receding?
# NOT SETTLED: "about 5% measurement noise" and "1K altitude" lack a definition and unit; is the noise 5% of range, velocity or altitude (and with what distribution), and is the altitude 1000 m?
