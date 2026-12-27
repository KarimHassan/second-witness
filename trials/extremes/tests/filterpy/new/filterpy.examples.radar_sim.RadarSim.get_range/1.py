import numpy as np
import pytest

from filterpy.examples.radar_sim import RadarSim


def assert_close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def assert_matches_either_start(got, at_start, after_one_step):
    """The documentation does not say whether the first call has already moved by dt."""
    matches = [
        np.allclose(got, expected, rtol=1e-6, atol=0)
        for expected in (at_start, after_one_step)
    ]
    assert any(matches), (got, at_start, after_one_step)


@pytest.mark.parametrize(
    "pos, alt, expected",
    [
        (3000.0, 4000.0, 5000.0),    # sqrt(3000^2 + 4000^2) = sqrt(25e6) = 5000
        (5000.0, 12000.0, 13000.0),  # sqrt(25e6 + 144e6) = sqrt(169e6) = 13000
        (0.0, 1000.0, 1000.0),       # sqrt(0 + 1000^2) = 1000
        (-3000.0, 4000.0, 5000.0),   # sqrt((-3000)^2 + 4000^2) = 5000
    ],
)
def test_slant_range_of_stationary_object(pos, alt, expected):
    radar = RadarSim(dt=1.0, pos=pos, vel=0.0, alt=alt)
    assert_close(radar.get_range(process_err_pct=0.0), expected)


def test_stationary_object_without_noise_keeps_same_range():
    radar = RadarSim(dt=1.0, pos=3000.0, vel=0.0, alt=4000.0)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(5)]
    assert_close(got, [5000.0] * 5)  # sqrt(3000^2 + 4000^2) = 5000 every call


def test_default_position_velocity_and_altitude():
    radar = RadarSim(dt=1.0)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(3)]
    assert_matches_either_start(
        got,
        # pos 0, 100, 200: sqrt(1000000), sqrt(1010000), sqrt(1040000)
        [1000.0, 1004.987562112089, 1019.803902718557],
        # pos 100, 200, 300: sqrt(1010000), sqrt(1040000), sqrt(1090000)
        [1004.987562112089, 1019.803902718557, 1044.030650891055],
    )


def test_each_call_advances_position_by_velocity_times_dt():
    radar = RadarSim(dt=0.5, pos=3000.0, vel=200.0, alt=4000.0)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(3)]
    # step = 200 * 0.5 = 100
    assert_matches_either_start(
        got,
        # sqrt(3000^2+4000^2), sqrt(3100^2+4000^2), sqrt(3200^2+4000^2)
        [5000.0, np.sqrt(25610000.0), np.sqrt(26240000.0)],
        # sqrt(3100^2+4000^2), sqrt(3200^2+4000^2), sqrt(3300^2+4000^2)
        [np.sqrt(25610000.0), np.sqrt(26240000.0), np.sqrt(26890000.0)],
    )


def test_negative_velocity_moves_object_back():
    radar = RadarSim(dt=2.0, pos=10000.0, vel=-500.0, alt=1000.0)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(3)]
    # step = -500 * 2 = -1000; alt^2 = 1e6
    assert_matches_either_start(
        got,
        # pos 10000, 9000, 8000: sqrt(101e6), sqrt(82e6), sqrt(65e6)
        [np.sqrt(101e6), np.sqrt(82e6), np.sqrt(65e6)],
        # pos 9000, 8000, 7000: sqrt(82e6), sqrt(65e6), sqrt(50e6)
        [np.sqrt(82e6), np.sqrt(65e6), np.sqrt(50e6)],
    )


def test_very_small_distances():
    radar = RadarSim(dt=1.0, pos=3e-9, vel=0.0, alt=4e-9)
    # sqrt((3e-9)^2 + (4e-9)^2) = 5e-9
    assert_close(radar.get_range(process_err_pct=0.0), 5e-9)


def test_very_large_distances():
    radar = RadarSim(dt=1.0, pos=3e15, vel=0.0, alt=4e15)
    # sqrt((3e15)^2 + (4e15)^2) = 5e15
    assert_close(radar.get_range(process_err_pct=0.0), 5e15)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_moving_object_at_extreme_scales(scale):
    radar = RadarSim(dt=1.0, pos=0.0, vel=4.0 * scale, alt=3.0 * scale)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(3)]
    assert_matches_either_start(
        got,
        # pos 0, 4, 8 (times scale): sqrt(9), sqrt(25), sqrt(73)
        [3.0 * scale, 5.0 * scale, np.sqrt(73.0) * scale],
        # pos 4, 8, 12 (times scale): sqrt(25), sqrt(73), sqrt(153)
        [5.0 * scale, np.sqrt(73.0) * scale, np.sqrt(153.0) * scale],
    )


def test_default_process_noise_varies_between_calls():
    np.random.seed(1)
    radar = RadarSim(dt=1.0, pos=3000.0, vel=0.0, alt=4000.0)
    got = np.array([radar.get_range() for _ in range(20)])
    assert np.all(np.isfinite(got))
    assert np.unique(got).size > 1


def test_changing_process_error_on_second_call_adds_noise():
    np.random.seed(2)
    radar = RadarSim(dt=1.0, pos=3000.0, vel=0.0, alt=4000.0)
    assert_close(radar.get_range(process_err_pct=0.0), 5000.0)  # 3-4-5 triangle
    noisy = np.array([radar.get_range(process_err_pct=0.05) for _ in range(20)])
    assert not np.allclose(noisy, 5000.0, rtol=1e-12, atol=0)


# NOT SETTLED: whether the first call reports the initial position or the position after one dt (the tests accept both); should the object move before the first measurement?
# NOT SETTLED: whether process_err_pct=0.05 means 5% or 0.05%, and what it scales and how noise is distributed or accumulated; what is the formula for the process noise?
