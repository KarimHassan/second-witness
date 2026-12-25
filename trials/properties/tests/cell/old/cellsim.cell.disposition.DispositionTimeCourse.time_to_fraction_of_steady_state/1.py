import numpy as np
import pytest

from cellsim.cell.disposition import DispositionTimeCourse


def make_course(t_s, free_M, steady=8.0, converged=None, total_M=None):
    return DispositionTimeCourse(
        t_s=list(t_s),
        free_M=list(free_M),
        total_M=list(total_M) if total_M is not None else [2.0 * f for f in free_M],
        occupancy=None,
        C_out_M=10.0,
        tau_perm_s=5.0,
        steady_state_free_M=steady,
        converged_free_M=steady if converged is None else converged,
        inputs_calibrated=False,
        limiting_trust="test",
    )


T = [0.0, 1.0, 3.0, 7.0, 15.0]
RISING = [0.0, 2.0, 4.0, 6.0, 7.0]


def test_default_fraction_is_one_half():
    course = make_course(T, RISING)
    # target = 0.5 * 8 = 4, first reached at the sample t = 3
    assert course.time_to_fraction_of_steady_state() == pytest.approx(3.0)


@pytest.mark.parametrize(
    "frac, expected",
    [
        (0.25, 1.0),   # target = 0.25 * 8 = 2, sample at t = 1
        (0.5, 3.0),    # target = 0.5 * 8 = 4, sample at t = 3
        (0.75, 7.0),   # target = 0.75 * 8 = 6, sample at t = 7
        (0.875, 15.0), # target = 0.875 * 8 = 7, last sample at t = 15
    ],
)
def test_time_at_exactly_sampled_targets(frac, expected):
    course = make_course(T, RISING)
    assert course.time_to_fraction_of_steady_state(frac) == pytest.approx(expected)


@pytest.mark.parametrize("frac", [0.9, 1.0, 1.5])
def test_returns_none_when_target_never_reached(frac):
    course = make_course(T, RISING)
    # targets = 7.2, 8, 12; the maximum free value is 7
    assert course.time_to_fraction_of_steady_state(frac) is None


def test_full_steady_state_when_reached():
    course = make_course([0.0, 2.0, 4.0, 6.0], [0.0, 4.0, 8.0, 8.0])
    # target = 1.0 * 8 = 8, first reached at t = 4, not at the later t = 6
    assert course.time_to_fraction_of_steady_state(1.0) == pytest.approx(4.0)


def test_first_time_is_returned_for_non_monotonic_course():
    course = make_course([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 4.0, 1.0, 4.0, 6.0])
    # target = 0.5 * 8 = 4, reached at t = 1 and again at t = 3
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(1.0)


def test_target_reached_at_initial_time_gives_zero_not_none():
    course = make_course([0.0, 1.0, 2.0], [4.0, 5.0, 6.0])
    # target = 0.5 * 8 = 4, already reached at t = 0
    result = course.time_to_fraction_of_steady_state(0.5)
    assert result is not None
    assert result == pytest.approx(0.0)


def test_crossing_between_samples_lies_in_bracketing_interval():
    course = make_course([0.0, 10.0, 20.0, 30.0], [0.0, 2.0, 6.0, 7.0])
    # target = 0.5 * 8 = 4, crossed after t = 10 and no later than t = 20
    result = course.time_to_fraction_of_steady_state(0.5)
    assert 10.0 < result <= 20.0


def test_uses_free_not_total_concentration():
    course = make_course(
        [0.0, 1.0, 2.0, 3.0],
        [0.0, 1.0, 2.0, 4.0],
        total_M=[0.0, 40.0, 80.0, 160.0],
    )
    # target = 0.5 * 8 = 4; free reaches it at t = 3, total exceeds it at t = 1
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(3.0)


def test_target_is_relative_to_steady_state_not_final_sample():
    course = make_course([0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 5.0], steady=8.0)
    # target = 0.5 * 8 = 4 at t = 2 (half of the final sample, 2.5, would differ)
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(2.0)


def test_target_uses_steady_state_field_not_converged_field():
    course = make_course(
        [0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 6.0], steady=8.0, converged=4.0
    )
    # target = 0.5 * steady_state 8 = 4 at t = 2 (0.5 * converged 4 = 2 would give t = 1)
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(2.0)


def test_realistic_molar_scale():
    unit = 2.0 ** -20  # about 9.54e-7 M, exactly representable
    course = make_course(
        np.array([0.0, 0.5, 1.5, 4.0]).tolist(),
        [0.0, 1.0 * unit, 4.0 * unit, 7.0 * unit],
        steady=8.0 * unit,
    )
    # target = 0.5 * 8 units = 4 units, sample at t = 1.5
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(1.5)

# NOT SETTLED: when the target is crossed between two samples, should the result be the first sampled time at or above it, or an interpolated crossing time?
# NOT SETTLED: when free starts above the target and falls towards steady state, does "reaches" mean the first sample at or above the target (the initial time) or arrival at the target from above?
