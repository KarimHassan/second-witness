import importlib

import numpy as np
import pytest

import filterpy.examples.GetRadar as radar_module
from filterpy.examples.GetRadar import get_radar

ALTITUDE = 1000.0   # "1K altitude" = 1000 m
SPEED = 100.0       # "moving at 100m/s"
TINY_DT = 1e-9      # object moves 100 * 1e-9 = 1e-7 m, effectively stationary


def fresh_radar():
    """Reload the module so that each test starts from the initial state."""
    np.random.seed(1234)
    return importlib.reload(radar_module).get_radar


def mean_range(radar, n):
    """Average n measurements of an effectively stationary object."""
    return np.mean([radar(TINY_DT) for _ in range(n)])


def advance(radar, dt, steps):
    for _ in range(steps):
        radar(dt)


def test_returns_finite_positive_scalar():
    r = get_radar(0.1)
    assert np.ndim(r) == 0
    assert np.isfinite(r)
    assert r > 0


def test_measurements_are_noisy():
    radar = fresh_radar()
    samples = [radar(TINY_DT) for _ in range(100)]
    assert np.std(samples) > 1.0   # noise on a range of at least 1000 m


def test_range_is_not_much_less_than_altitude():
    radar = fresh_radar()
    samples = [radar(0.01) for _ in range(5000)]
    # slant range >= altitude = 1000 m; allow 5 * 5% noise: 1000 * 0.75 = 750
    assert min(samples) > 750.0


def test_altitude_is_1000_m():
    radar = fresh_radar()
    d = SPEED * 20.0   # 100 m/s * 20 s = 2000 m between measurement points

    r0 = mean_range(radar, 20000)
    advance(radar, 0.01, 2000)     # 2000 * 0.01 s = 20 s
    r1 = mean_range(radar, 20000)

    # r0^2 = x0^2 + h^2 and r1^2 = (x0 + d)^2 + h^2
    # so x0 = (r1^2 - r0^2 - d^2) / (2 d) and h = sqrt(r0^2 - x0^2)
    x0 = (r1**2 - r0**2 - d**2) / (2 * d)
    h = np.sqrt(r0**2 - x0**2)

    assert h == pytest.approx(ALTITUDE, rel=0.05)


def test_object_moves_at_100_m_per_s():
    radar = fresh_radar()

    advance(radar, 10.0, 200)      # far from the radar, about 200 km
    r1 = mean_range(radar, 2000)
    advance(radar, 10.0, 200)      # another 200 * 10 s = 2000 s
    r2 = mean_range(radar, 2000)

    x1 = np.sqrt(r1**2 - ALTITUDE**2)
    x2 = np.sqrt(r2**2 - ALTITUDE**2)

    # 100 m/s * 2000 s = 200000 m
    assert x2 - x1 == pytest.approx(200000.0, rel=0.03)


def test_distance_depends_on_elapsed_time_not_call_count():
    radar = fresh_radar()

    advance(radar, 10.0, 200)
    r1 = mean_range(radar, 2000)
    advance(radar, 1.0, 2000)      # 2000 * 1 s = 2000 s
    r2 = mean_range(radar, 2000)

    # horizontal distance is about equal to slant range this far out;
    # sqrt(r^2 - 1000^2) removes the altitude
    x1 = np.sqrt(r1**2 - ALTITUDE**2)
    x2 = np.sqrt(r2**2 - ALTITUDE**2)

    # 100 m/s * 2000 s = 200000 m
    assert x2 - x1 == pytest.approx(200000.0, rel=0.03)


def test_noise_is_about_5_percent():
    radar = fresh_radar()
    advance(radar, 10.0, 200)      # far out, so range and distance nearly coincide
    samples = np.array([radar(TINY_DT) for _ in range(5000)])

    ratio = np.std(samples) / np.mean(samples)

    # "about 5%": 0.05 if it is a standard deviation,
    # 0.05 / sqrt(3) = 0.029 if it is a uniform +/-5% bound
    assert 0.02 < ratio < 0.08


# NOT SETTLED: the starting horizontal position is not given; where is the object at the first call, and is it approaching or receding?
# NOT SETTLED: "about 5% measurement noise" has no definition; is it a standard deviation or a bound, and 5% of slant range, horizontal distance or something else?
