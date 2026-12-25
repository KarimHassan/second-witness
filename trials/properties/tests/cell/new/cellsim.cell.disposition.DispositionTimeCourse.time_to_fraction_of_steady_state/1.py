import numpy as np
import pytest

from cellsim.cell.disposition import DispositionTimeCourse


def make(t, free, ss):
    return DispositionTimeCourse(
        t_s=list(t),
        free_M=list(free),
        total_M=[2.0 * f for f in free],
        occupancy=None,
        C_out_M=1e-5,
        tau_perm_s=10.0,
        steady_state_free_M=ss,
        converged_free_M=ss,
        inputs_calibrated=False,
        limiting_trust="test",
    )


T = [0.0, 10.0, 20.0, 30.0, 40.0]
FREE = [0.0, 2e-6, 4e-6, 6e-6, 7.5e-6]
SS = 8e-6


def test_default_fraction_is_half():
    # target = 0.5 * 8e-6 = 4e-6, sampled exactly at t = 20
    assert make(T, FREE, SS).time_to_fraction_of_steady_state() == pytest.approx(20.0)


@pytest.mark.parametrize(
    "frac, expected",
    [
        (0.25, 10.0),  # 0.25 * 8e-6 = 2e-6, sampled at t = 10
        (0.5, 20.0),   # 0.50 * 8e-6 = 4e-6, sampled at t = 20
        (0.75, 30.0),  # 0.75 * 8e-6 = 6e-6, sampled at t = 30
    ],
)
def test_fraction_landing_on_a_sample(frac, expected):
    result = make(T, FREE, SS).time_to_fraction_of_steady_state(frac)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "frac, lower, upper",
    [
        (0.125, 0.0, 10.0),  # 0.125 * 8e-6 = 1e-6, between 0 and 2e-6
        (0.6, 20.0, 30.0),   # 0.6 * 8e-6 = 4.8e-6, between 4e-6 and 6e-6
        (0.9, 30.0, 40.0),   # 0.9 * 8e-6 = 7.2e-6, between 6e-6 and 7.5e-6
    ],
)
def test_fraction_between_samples_is_bracketed(frac, lower, upper):
    # Interpolation and first-sample-at-or-above both fall in (lower, upper]
    result = make(T, FREE, SS).time_to_fraction_of_steady_state(frac)
    assert np.isfinite(result)
    assert lower < result <= upper


def test_never_reached_returns_none():
    # 0.99 * 8e-6 = 7.92e-6 > max(free) = 7.5e-6
    assert make(T, FREE, SS).time_to_fraction_of_steady_state(0.99) is None


def test_flat_zero_trajectory_returns_none():
    # target = 0.5 * 8e-6 = 4e-6, free stays at 0
    course = make(T, [0.0] * 5, SS)
    assert course.time_to_fraction_of_steady_state(0.5) is None


def test_first_crossing_is_returned_when_free_later_drops():
    # target = 0.5 * 8e-6 = 4e-6, first reached at t = 10, again at t = 30
    course = make(T, [0.0, 4e-6, 1e-6, 4e-6, 8e-6], SS)
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(10.0)


def test_target_scales_with_steady_state_not_trajectory_maximum():
    # target = 0.5 * 16e-6 = 8e-6 > max(free) = 7.5e-6
    course = make(T, FREE, 16e-6)
    assert course.time_to_fraction_of_steady_state(0.5) is None


def test_smaller_steady_state_is_reached_sooner():
    # targets: 0.5 * 4e-6 = 2e-6 (t = 10); 0.5 * 12e-6 = 6e-6 (t = 30)
    assert make(T, FREE, 4e-6).time_to_fraction_of_steady_state() == pytest.approx(10.0)
    assert make(T, FREE, 12e-6).time_to_fraction_of_steady_state() == pytest.approx(30.0)


def test_uses_time_values_not_sample_indices():
    # target = 0.5 * 8e-6 = 4e-6, third sample, whose time is 7.5 s
    course = make([0.0, 0.5, 7.5, 100.0, 1000.0], FREE, SS)
    assert course.time_to_fraction_of_steady_state() == pytest.approx(7.5)


def test_time_is_nondecreasing_in_fraction():
    # A rising trajectory cannot reach a higher level before a lower one
    course = make(T, FREE, SS)
    times = [course.time_to_fraction_of_steady_state(f) for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert np.all(np.diff(times) >= 0)

# NOT SETTLED: the time when the target falls between two samples; should it be interpolated, or be the first sampled time at or above the target?
# NOT SETTLED: the meaning of "reaches" for a trajectory that starts above the target and declines toward steady state; is it satisfied at the first sample, or only when free falls to the target?
