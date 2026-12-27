import numpy as np
import pytest

from filterpy.examples.radar_sim import RadarSim


def assert_close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def check_track(got, dt, pos, vel, alt):
    """Compare successive noise-free ranges with sqrt((pos + k*vel*dt)^2 + alt^2).

    The documentation does not say whether the first call measures at k=0 or
    k=1, so either start is accepted. Later calls must advance one dt each.
    """
    got = np.asarray(got, dtype=float).ravel()
    k = np.arange(len(got))
    from_start = np.hypot(pos + k * vel * dt, alt)
    after_step = np.hypot(pos + (k + 1) * vel * dt, alt)
    assert (np.allclose(got, from_start, rtol=1e-6, atol=0) or
            np.allclose(got, after_step, rtol=1e-6, atol=0)), (
        got, from_start, after_step)


def test_stationary_object_gives_slant_range():
    radar = RadarSim(dt=1.0, pos=300.0, vel=0.0, alt=400.0)
    # sqrt(300^2 + 400^2) = sqrt(90000 + 160000) = sqrt(250000) = 500
    assert_close(radar.get_range(process_err_pct=0.0), 500.0)


def test_object_overhead_range_equals_altitude():
    radar = RadarSim(dt=1.0, pos=0.0, vel=0.0, alt=1000.0)
    # sqrt(0^2 + 1000^2) = 1000
    assert_close(radar.get_range(process_err_pct=0.0), 1000.0)


def test_negative_position_gives_positive_range():
    radar = RadarSim(dt=1.0, pos=-300.0, vel=0.0, alt=400.0)
    # sqrt((-300)^2 + 400^2) = 500
    assert_close(radar.get_range(process_err_pct=0.0), 500.0)


def test_very_small_distances():
    radar = RadarSim(dt=1.0, pos=3e-10, vel=0.0, alt=4e-10)
    # sqrt((3e-10)^2 + (4e-10)^2) = sqrt(25e-20) = 5e-10
    assert_close(radar.get_range(process_err_pct=0.0), 5e-10)


def test_very_large_distances():
    radar = RadarSim(dt=1.0, pos=3e14, vel=0.0, alt=4e14)
    # sqrt((3e14)^2 + (4e14)^2) = sqrt(25e28) = 5e14
    assert_close(radar.get_range(process_err_pct=0.0), 5e14)


def test_moving_object_first_measurement():
    # pos = -vel*dt/2, so the position is -50 at k=0 and +50 at k=1
    radar = RadarSim(dt=1.0, pos=-50.0, vel=100.0, alt=1000.0)
    # sqrt(50^2 + 1000^2) = sqrt(1002500) for either timing convention
    assert_close(radar.get_range(process_err_pct=0.0), np.sqrt(1002500.0))


def test_successive_calls_advance_by_vel_times_dt():
    radar = RadarSim(dt=2.0, pos=100.0, vel=150.0, alt=400.0)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(4)]
    # step = 150*2 = 300; positions are 100, 400, 700, 1000 (from k=0)
    # or 400, 700, 1000, 1300 (from k=1); range = sqrt(position^2 + 400^2)
    check_track(got, dt=2.0, pos=100.0, vel=150.0, alt=400.0)


def test_negative_velocity_moves_position_backwards():
    radar = RadarSim(dt=0.5, pos=1000.0, vel=-200.0, alt=500.0)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(3)]
    # step = -200*0.5 = -100; positions 1000, 900, 800 or 900, 800, 700
    check_track(got, dt=0.5, pos=1000.0, vel=-200.0, alt=500.0)


def test_moving_object_very_small_units():
    radar = RadarSim(dt=1.0, pos=3e-10, vel=1e-10, alt=4e-10)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(2)]
    # step = 1e-10*1 = 1e-10; positions 3e-10, 4e-10 or 4e-10, 5e-10
    check_track(got, dt=1.0, pos=3e-10, vel=1e-10, alt=4e-10)


def test_moving_object_very_large_units():
    radar = RadarSim(dt=1.0, pos=3e14, vel=1e14, alt=4e14)
    got = [radar.get_range(process_err_pct=0.0) for _ in range(2)]
    # step = 1e14*1 = 1e14; positions 3e14, 4e14 or 4e14, 5e14
    check_track(got, dt=1.0, pos=3e14, vel=1e14, alt=4e14)


def test_second_call_on_stationary_object_is_unchanged():
    radar = RadarSim(dt=1.0, pos=300.0, vel=0.0, alt=400.0)
    first = radar.get_range(process_err_pct=0.0)
    second = radar.get_range(process_err_pct=0.0)
    # sqrt(300^2 + 400^2) = 500 both times
    assert_close(first, 500.0)
    assert_close(second, 500.0)


def test_default_process_noise_varies_between_calls():
    np.random.seed(1)
    radar = RadarSim(dt=1.0, pos=0.0, vel=0.0, alt=1000.0)
    got = np.array([radar.get_range() for _ in range(10)], dtype=float)
    # the documentation says altitude varies for each call, so the ten
    # ranges cannot all be identical
    assert np.all(np.isfinite(got))
    assert len(np.unique(got)) > 1


# NOT SETTLED: whether the first call measures at the initial pos or after one dt step is unstated; should get_range advance the object before measuring?
# NOT SETTLED: process_err_pct=0.05 could mean 5% or 0.05%, and the noise distribution is unstated; what scale and distribution should the altitude and velocity noise have?
