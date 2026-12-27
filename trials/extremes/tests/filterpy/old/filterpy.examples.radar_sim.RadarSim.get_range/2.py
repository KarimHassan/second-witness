import numpy as np
import pytest

from filterpy.examples.radar_sim import RadarSim


def _collect(sim, n, **kwargs):
    return [float(sim.get_range(**kwargs)) for _ in range(n)]


def _assert_matches_either_start(actual, track):
    # The documentation does not say whether the first call measures at the
    # initial position or one dt later, so both alignments are accepted.
    n = len(actual)
    at_start = track[:n]
    one_step_on = track[1:n + 1]
    assert (actual == pytest.approx(at_start, rel=1e-9)
            or actual == pytest.approx(one_step_on, rel=1e-9)), (
        f"got {actual}, expected {at_start} or {one_step_on}")


def test_stationary_object_slant_range_is_hypotenuse():
    sim = RadarSim(dt=1.0, pos=300.0, vel=0.0, alt=400.0)
    # sqrt(300^2 + 400^2) = sqrt(250000) = 500
    assert _collect(sim, 3, process_err_pct=0.0) == pytest.approx([500.0] * 3)


def test_object_directly_overhead_range_equals_altitude():
    sim = RadarSim(dt=1.0, pos=0.0, vel=0.0, alt=1000.0)
    # sqrt(0^2 + 1000^2) = 1000
    assert sim.get_range(process_err_pct=0.0) == pytest.approx(1000.0)


def test_negative_position_gives_positive_range():
    sim = RadarSim(dt=1.0, pos=-300.0, vel=0.0, alt=400.0)
    # sqrt((-300)^2 + 400^2) = 500
    assert sim.get_range(process_err_pct=0.0) == pytest.approx(500.0)


def test_receding_object_advances_by_vel_times_dt():
    sim = RadarSim(dt=1.0, pos=0.0, vel=300.0, alt=400.0)
    track = [
        400.0,               # pos 0:    sqrt(0 + 160000) = 400
        500.0,               # pos 300:  sqrt(90000 + 160000) = 500
        721.1102550927979,   # pos 600:  sqrt(360000 + 160000) = sqrt(520000)
        984.8857801796105,   # pos 900:  sqrt(810000 + 160000) = sqrt(970000)
        1264.9110640673518,  # pos 1200: sqrt(1440000 + 160000) = sqrt(1600000)
    ]
    _assert_matches_either_start(_collect(sim, 4, process_err_pct=0.0), track)


def test_step_length_scales_with_dt():
    sim = RadarSim(dt=0.5, pos=0.0, vel=600.0, alt=400.0)
    # step = 600 * 0.5 = 300
    track = [
        400.0,               # sqrt(0^2 + 400^2)
        500.0,               # sqrt(300^2 + 400^2)
        721.1102550927979,   # sqrt(600^2 + 400^2)
        984.8857801796105,   # sqrt(900^2 + 400^2)
        1264.9110640673518,  # sqrt(1200^2 + 400^2)
    ]
    _assert_matches_either_start(_collect(sim, 4, process_err_pct=0.0), track)


def test_approaching_object_range_falls_then_rises():
    sim = RadarSim(dt=1.0, pos=900.0, vel=-300.0, alt=400.0)
    track = [
        984.8857801796105,   # pos 900:  sqrt(900^2 + 400^2)
        721.1102550927979,   # pos 600:  sqrt(600^2 + 400^2)
        500.0,               # pos 300:  sqrt(300^2 + 400^2)
        400.0,               # pos 0:    sqrt(0^2 + 400^2)
        500.0,               # pos -300: sqrt((-300)^2 + 400^2)
        721.1102550927979,   # pos -600: sqrt((-600)^2 + 400^2)
    ]
    _assert_matches_either_start(_collect(sim, 5, process_err_pct=0.0), track)


def test_default_process_noise_makes_measurements_vary():
    np.random.seed(0)
    sim = RadarSim(dt=1.0, pos=3000.0, vel=0.0, alt=4000.0)
    ranges = _collect(sim, 20)
    assert len(set(ranges)) > 1


def test_default_process_noise_is_small():
    np.random.seed(1)
    sim = RadarSim(dt=1.0, pos=3000.0, vel=0.0, alt=4000.0)
    ranges = np.array(_collect(sim, 20))
    # nominal = sqrt(3000^2 + 4000^2) = 5000; "a bit" is checked very loosely
    assert np.all(np.isfinite(ranges))
    assert np.all(np.abs(ranges - 5000.0) < 0.25 * 5000.0)


# NOT SETTLED: timing of the first measurement, does the first call return the range at the initial pos or after advancing by dt?
# NOT SETTLED: meaning of process_err_pct, is 0.05 a fraction (5%) or a percentage (0.05%), and which quantities does it scale and with what noise distribution?
