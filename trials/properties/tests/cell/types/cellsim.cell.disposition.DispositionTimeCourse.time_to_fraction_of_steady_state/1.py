import numpy as np
import pytest

from cellsim.cell.disposition import DispositionTimeCourse

# Concentration unit (about 0.95 uM). It is a power of two, so products such as
# 0.5 * 8U are exact and samples can sit exactly on a target.
U = 2.0 ** -20


def make_course(t_s, free_units, ss_units=8.0, converged_units=None):
    free = [v * U for v in free_units]
    if converged_units is None:
        converged_units = ss_units
    return DispositionTimeCourse(
        t_s=[float(t) for t in t_s],
        free_M=free,
        total_M=[2.0 * v for v in free],
        occupancy=None,
        C_out_M=10.0 * U,
        tau_perm_s=10.0,
        steady_state_free_M=ss_units * U,
        converged_free_M=converged_units * U,
        inputs_calibrated=False,
        limiting_trust="test",
    )


def test_default_fraction_is_one_half():
    course = make_course([0, 1, 2, 3, 4], [0, 2, 4, 6, 7])
    # target = 0.5 * 8U = 4U, first reached at t = 2
    assert course.time_to_fraction_of_steady_state() == pytest.approx(2.0)


@pytest.mark.parametrize(
    "frac, expected",
    [
        (0.25, 1.0),   # 0.25 * 8U = 2U, sample at t = 1
        (0.5, 2.0),    # 0.5 * 8U = 4U, sample at t = 2
        (0.75, 3.0),   # 0.75 * 8U = 6U, sample at t = 3
        (0.875, 4.0),  # 0.875 * 8U = 7U, sample at t = 4
    ],
)
def test_requested_fraction_of_steady_state(frac, expected):
    course = make_course([0, 1, 2, 3, 4], [0, 2, 4, 6, 7])
    assert course.time_to_fraction_of_steady_state(frac) == pytest.approx(expected)


def test_returns_time_value_not_sample_index():
    course = make_course([0.0, 0.5, 7.5, 120.0], [0, 2, 4, 6])
    # target = 0.5 * 8U = 4U, at index 2, whose time is 7.5 s
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(7.5)


def test_target_is_relative_to_steady_state_not_last_or_max_sample():
    course = make_course([0, 1, 2, 3], [0, 2, 4, 6], ss_units=8.0)
    # target = 0.5 * 8U = 4U -> t = 2
    # (half of the last sample, 3U, would be reached between t = 1 and 2)
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(2.0)


def test_uses_steady_state_field_not_converged_field():
    course = make_course(
        [0, 1, 2, 3, 4], [0, 2, 4, 6, 8], ss_units=8.0, converged_units=4.0
    )
    # steady-state target = 0.5 * 8U = 4U -> t = 2
    # (0.5 * converged 4U = 2U would give t = 1)
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(2.0)


def test_first_time_is_returned_when_target_is_crossed_repeatedly():
    course = make_course([0, 1, 2, 3, 4], [0, 4, 2, 4, 6])
    # target = 0.5 * 8U = 4U, reached at t = 1 and again at t = 3
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(1.0)


def test_crossing_between_samples_is_within_bracketing_interval():
    course = make_course([0, 10, 20, 30], [0, 3, 5, 7])
    # target = 0.5 * 8U = 4U, crossed after t = 10 (3U) and by t = 20 (5U)
    result = course.time_to_fraction_of_steady_state(0.5)
    assert result is not None
    assert 10.0 < result <= 20.0


def test_none_when_target_is_never_reached():
    course = make_course([0, 1, 2, 3], [0, 1, 2, 3])
    # target = 0.5 * 8U = 4U, maximum free is 3U
    assert course.time_to_fraction_of_steady_state(0.5) is None


def test_none_for_high_fraction_even_if_lower_fraction_is_reached():
    course = make_course([0, 1, 2], [0, 4, 6])
    # 0.5 * 8U = 4U -> t = 1; 0.875 * 8U = 7U exceeds the maximum of 6U
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(1.0)
    assert course.time_to_fraction_of_steady_state(0.875) is None


def test_full_steady_state_fraction():
    course = make_course([0, 1, 2, 3], [0, 4, 8, 8])
    # target = 1.0 * 8U = 8U, first reached at t = 2
    assert course.time_to_fraction_of_steady_state(1.0) == pytest.approx(2.0)


def test_numpy_generated_saturating_curve():
    t = np.arange(0.0, 101.0, 1.0)
    free_units = 8.0 * (1.0 - np.exp(-t / 10.0))
    course = make_course(t, free_units.tolist())
    # 1 - exp(-t/10) = 0.5 at t = 10 * ln 2 = 6.93 s, between samples 6 and 7
    result = course.time_to_fraction_of_steady_state(0.5)
    assert result is not None
    assert 6.0 < result <= 7.0

# NOT SETTLED: a crossing between two samples could be reported as the first sample at or above the target or as an interpolated time; which should be returned?
# NOT SETTLED: if free starts above frac times steady state (e.g. washout or overshoot from a high initial value), does "reaches" mean the initial time (already at or above) or the first time it falls to the target?
