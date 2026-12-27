import importlib
import random
import sys

import numpy as np
import pytest

from filterpy.examples.GetRadar import get_radar

# Small enough that the object effectively stays put (100 m/s * 1e-9 s = 1e-7 m),
# so repeated calls sample the noise around one true range.
HOLD = 1e-9


@pytest.fixture
def radar():
    """Return get_radar with its module reloaded, so motion starts afresh."""
    np.random.seed(1234)
    random.seed(1234)
    module = importlib.reload(sys.modules[get_radar.__module__])
    return module.get_radar


def sample(radar, n):
    return np.array([radar(HOLD) for _ in range(n)], dtype=float)


def test_returns_single_finite_positive_number(radar):
    r = radar(1.0)
    assert np.size(r) == 1
    assert np.isfinite(r).all()
    assert np.all(np.asarray(r) > 0)


def test_slant_range_is_not_well_below_altitude(radar):
    # slant = sqrt(x^2 + 1000^2) >= 1000; 1000 * (1 - 4 * 0.05) = 800
    values = sample(radar, 200)
    assert values.min() > 800.0


def test_altitude_is_1000(radar):
    # Uses two ranges a known distance apart, so no starting position is assumed.
    # d = 100 m/s * 10 s = 1000 m
    # r0^2 = x0^2 + h^2
    # r1^2 = (x0 + d)^2 + h^2
    # x0 = (r1^2 - r0^2 - d^2) / (2 d)
    # h = sqrt(r0^2 - x0^2) = 1000
    d = 1000.0
    radar(HOLD)
    r0 = sample(radar, 20000).mean()
    radar(10.0)
    r1 = sample(radar, 20000).mean()
    x0 = (r1**2 - r0**2 - d**2) / (2 * d)
    h = np.sqrt(r0**2 - x0**2)
    assert h == pytest.approx(1000.0, rel=0.03)


def test_object_moves_at_100_m_per_s(radar):
    # Far away, slant range changes at essentially the object's speed.
    # 100 m/s * 10000 s = 1,000,000 m between the two sampled positions
    radar(10000.0)
    first = sample(radar, 2000).mean()
    radar(10000.0)
    second = sample(radar, 2000).mean()
    assert second - first == pytest.approx(1_000_000.0, rel=0.03)


def test_motion_accumulates_over_successive_calls(radar):
    radar(10000.0)
    first = sample(radar, 2000).mean()
    # 1000 calls * 10 s * 100 m/s = 1,000,000 m
    for _ in range(1000):
        radar(10.0)
    second = sample(radar, 2000).mean()
    assert second - first == pytest.approx(1_000_000.0, rel=0.03)


def test_distance_travelled_scales_with_dt(radar):
    radar(10000.0)
    a = sample(radar, 2000).mean()
    radar(10000.0)  # 100 * 10000 = 1,000,000 m
    b = sample(radar, 2000).mean()
    radar(30000.0)  # 100 * 30000 = 3,000,000 m
    c = sample(radar, 2000).mean()
    # 3,000,000 / 1,000,000 = 3
    assert (c - b) / (b - a) == pytest.approx(3.0, rel=0.06)


def test_noise_is_about_five_percent_at_long_range(radar):
    # At about 1,000,000 m, slant and horizontal distance are practically equal.
    # Nominal relative spread is 0.05; the wide band allows for "about" and for
    # 5% being read as a standard deviation or as a bound.
    radar(10000.0)
    values = sample(radar, 5000)
    relative_spread = values.std() / values.mean()
    assert 0.02 < relative_spread < 0.07


def test_each_measurement_has_fresh_noise(radar):
    radar(100.0)
    values = sample(radar, 20)
    assert np.unique(values).size > 1


# NOT SETTLED: the starting horizontal position and direction of travel are not stated; where is the object on the first call, and is it moving away from the radar or toward it?
# NOT SETTLED: "about 5% measurement noise" has no definition; is 5% a standard deviation or a bound, and is it a fraction of slant range, horizontal distance or another quantity?
