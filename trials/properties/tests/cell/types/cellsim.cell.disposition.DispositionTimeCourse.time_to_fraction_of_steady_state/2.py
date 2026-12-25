import numpy as np
import pytest

from cellsim.cell.disposition import DispositionTimeCourse

# Powers of two keep every fraction * steady state exact in floating point.
SS = 2.0 ** -20


def make_course(t_s, fractions, ss=SS):
    """Build a time course whose free_M is given as multiples of ss."""
    free = [f * ss for f in fractions]
    return DispositionTimeCourse(
        t_s=list(t_s),
        free_M=free,
        total_M=[2.0 * v for v in free],
        occupancy=None,
        C_out_M=2.0 * ss,
        tau_perm_s=10.0,
        steady_state_free_M=ss,
        converged_free_M=ss,
        inputs_calibrated=False,
        limiting_trust="test",
    )


RISING_T = [0.0, 1.0, 3.0, 7.0, 15.0]
RISING_F = [0.0, 0.25, 0.5, 0.75, 1.0]


def test_default_fraction_is_one_half():
    course = make_course(RISING_T, RISING_F)
    # target = 0.5 * SS, first reached exactly at the sample t = 3.0 s
    assert course.time_to_fraction_of_steady_state() == pytest.approx(3.0)


@pytest.mark.parametrize(
    "frac, expected_t",
    [
        (0.25, 1.0),   # 0.25 * SS is the sample at t = 1 s
        (0.5, 3.0),    # 0.50 * SS is the sample at t = 3 s
        (0.75, 7.0),   # 0.75 * SS is the sample at t = 7 s
        (1.0, 15.0),   # 1.00 * SS is the sample at t = 15 s
    ],
)
def test_fraction_hit_exactly_on_a_sample(frac, expected_t):
    course = make_course(RISING_T, RISING_F)
    assert course.time_to_fraction_of_steady_state(frac) == pytest.approx(expected_t)


def test_frac_can_be_passed_by_keyword():
    course = make_course(RISING_T, RISING_F)
    # target = 0.75 * SS, sample at t = 7 s
    assert course.time_to_fraction_of_steady_state(frac=0.75) == pytest.approx(7.0)


def test_crossing_between_samples_lies_in_bracketing_interval():
    course = make_course(RISING_T, RISING_F)
    # target = 0.625 * SS, between 0.5 * SS (t = 3 s) and 0.75 * SS (t = 7 s)
    result = course.time_to_fraction_of_steady_state(0.625)
    assert result is not None
    assert 3.0 < result <= 7.0


def test_returns_none_when_target_never_reached():
    # trajectory tops out at 0.375 * SS, below the 0.5 * SS target
    course = make_course([0.0, 1.0, 2.0, 3.0], [0.0, 0.125, 0.25, 0.375])
    assert course.time_to_fraction_of_steady_state(0.5) is None


def test_target_is_relative_to_steady_state_not_trajectory_maximum():
    # maximum is 0.5 * SS; 0.75 * SS is never reached, although
    # 0.75 * maximum = 0.375 * SS would be
    course = make_course([0.0, 2.0, 4.0], [0.0, 0.25, 0.5])
    assert course.time_to_fraction_of_steady_state(0.75) is None
    # 0.5 * SS is reached at the last sample, t = 4 s
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(4.0)


def test_overshoot_does_not_move_the_target():
    # peak is 2 * SS, but the target stays 0.5 * SS, sample at t = 1 s
    # (half of the peak would be 1 * SS, at t = 2 s)
    course = make_course([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.5, 1.0, 2.0, 1.0])
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(1.0)


def test_first_crossing_is_returned_for_non_monotonic_trajectory():
    # 0.5 * SS is reached at t = 2 s, lost at t = 3 s, reached again at t = 4 s
    course = make_course([0.0, 2.0, 3.0, 4.0], [0.0, 0.5, 0.25, 0.5])
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(2.0)


@pytest.mark.parametrize("ss", [2.0 ** -30, 2.0 ** -10, 1.0])
def test_result_does_not_depend_on_concentration_scale(ss):
    course = make_course(RISING_T, RISING_F, ss=ss)
    # target = 0.5 * ss at t = 3 s for every scale
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(3.0)


def test_result_is_a_time_in_seconds_not_a_sample_index():
    t = [0.0, 120.0, 600.0, 3600.0]
    course = make_course(t, [0.0, 0.25, 0.5, 1.0])
    # 0.5 * SS is sample index 2, whose time is 600 s
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(600.0)


def test_dense_exponential_uptake_matches_analytic_half_time():
    tau = 10.0
    t = np.linspace(0.0, 100.0, 100001)  # spacing = 100 / 100000 = 0.001 s
    fractions = 1.0 - np.exp(-t / tau)
    course = make_course(t.tolist(), fractions.tolist())
    # 1 - exp(-t/tau) = 0.5  ->  t = tau * ln 2 = 10 * 0.693147 = 6.93147 s
    # tolerance is one sample spacing
    result = course.time_to_fraction_of_steady_state(0.5)
    assert result == pytest.approx(tau * np.log(2.0), abs=0.001)


def test_call_does_not_modify_the_trajectory():
    course = make_course(RISING_T, RISING_F)
    t_before = list(course.t_s)
    free_before = list(course.free_M)
    course.time_to_fraction_of_steady_state(0.5)
    assert course.t_s == t_before
    assert course.free_M == free_before


# NOT SETTLED: when the target falls between two samples, should the result be the first sample at or above it, or an interpolated time?
# NOT SETTLED: for a trajectory that starts above the target and declines (washout, preloaded cell), does "reaches" mean being at or above it (first time) or first falling to it?
