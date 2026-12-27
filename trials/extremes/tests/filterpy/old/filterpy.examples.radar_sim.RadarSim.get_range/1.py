import numpy as np
import pytest

from filterpy.examples.radar_sim import RadarSim

# Slant range is the straight-line distance from the radar to the object:
# sqrt(horizontal_position**2 + altitude**2).
# process_err_pct=0 is read as "no process noise", which leaves constant
# velocity and altitude, so position after k steps is pos + vel * dt * k.
# The documentation does not say whether the first call reports k=0 or k=1,
# so the motion tests accept either, applied to the whole sequence.


def assert_follows_track(sim, track):
    """track holds the expected ranges for k = 0, 1, 2, ..."""
    n = len(track) - 1
    actual = [sim.get_range(process_err_pct=0.0) for _ in range(n)]
    from_k0 = actual == pytest.approx(track[:n], rel=1e-9)
    from_k1 = actual == pytest.approx(track[1:], rel=1e-9)
    assert from_k0 or from_k1, f"got {actual}, expected a window of {track}"


def test_stationary_object_gives_hypotenuse():
    sim = RadarSim(dt=1.0, pos=300.0, vel=0.0, alt=400.0)
    # sqrt(300**2 + 400**2) = sqrt(250000) = 500
    assert sim.get_range(process_err_pct=0.0) == pytest.approx(500.0)


def test_stationary_object_range_stays_constant_without_noise():
    sim = RadarSim(dt=1.0, pos=300.0, vel=0.0, alt=400.0)
    actual = [sim.get_range(process_err_pct=0.0) for _ in range(20)]
    # sqrt(300**2 + 400**2) = 500 on every call
    assert actual == pytest.approx([500.0] * 20)


def test_object_directly_overhead_range_equals_altitude():
    sim = RadarSim(dt=1.0, pos=0.0, vel=0.0, alt=1000.0)
    # sqrt(0**2 + 1000**2) = 1000
    assert sim.get_range(process_err_pct=0.0) == pytest.approx(1000.0)


def test_default_position_velocity_altitude_track():
    sim = RadarSim(dt=1.0)
    track = [
        1000.0,              # sqrt(0**2   + 1000**2) = sqrt(1000000)
        1004.9875621120890,  # sqrt(100**2 + 1000**2) = sqrt(1010000)
        1019.8039027185569,  # sqrt(200**2 + 1000**2) = sqrt(1040000)
        1044.0306508910550,  # sqrt(300**2 + 1000**2) = sqrt(1090000)
        1077.0329614269007,  # sqrt(400**2 + 1000**2) = sqrt(1160000)
    ]
    assert_follows_track(sim, track)


def test_time_step_scales_distance_travelled():
    sim = RadarSim(dt=0.5, pos=0.0, vel=600.0, alt=400.0)
    # each step moves 600 * 0.5 = 300
    track = [
        400.0,              # sqrt(0**2   + 400**2)
        500.0,              # sqrt(300**2 + 400**2) = sqrt(250000)
        721.1102550927979,  # sqrt(600**2 + 400**2) = sqrt(520000)
        984.8857801796105,  # sqrt(900**2 + 400**2) = sqrt(970000)
    ]
    assert_follows_track(sim, track)


def test_approaching_object_range_decreases():
    sim = RadarSim(dt=1.0, pos=900.0, vel=-300.0, alt=400.0)
    track = [
        984.8857801796105,  # sqrt(900**2 + 400**2) = sqrt(970000)
        721.1102550927979,  # sqrt(600**2 + 400**2) = sqrt(520000)
        500.0,              # sqrt(300**2 + 400**2) = sqrt(250000)
        400.0,              # sqrt(0**2   + 400**2)
    ]
    assert_follows_track(sim, track)


def test_default_call_returns_finite_positive_scalar():
    np.random.seed(0)
    sim = RadarSim(dt=1.0, pos=0.0, vel=100.0, alt=1000.0)
    result = sim.get_range()
    assert np.ndim(result) == 0
    assert np.isfinite(result)
    assert result > 0


def test_default_noise_varies_between_calls():
    np.random.seed(0)
    # zero nominal velocity: any change in range comes from process noise
    sim = RadarSim(dt=1.0, pos=0.0, vel=0.0, alt=1000.0)
    actual = [sim.get_range() for _ in range(20)]
    assert len(set(float(r) for r in actual)) > 1


# NOT SETTLED: process_err_pct is undocumented, so is 0.05 a fraction (5%) or a percentage (0.05%), and which quantities does it scale?
# NOT SETTLED: does the first call report the range at the initial position (t=0) or after one step (t=dt)?
