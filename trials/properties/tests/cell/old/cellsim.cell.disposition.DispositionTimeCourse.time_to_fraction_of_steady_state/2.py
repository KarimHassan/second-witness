import numpy as np
import pytest

from cellsim.cell.disposition import DispositionTimeCourse


def make_course(t_s, free_M, steady_state=8.0, total_M=None):
    free = [float(x) for x in free_M]
    return DispositionTimeCourse(
        t_s=[float(x) for x in t_s],
        free_M=free,
        total_M=list(free) if total_M is None else [float(x) for x in total_M],
        occupancy=None,
        C_out_M=10.0,
        tau_perm_s=5.0,
        steady_state_free_M=float(steady_state),
        converged_free_M=float(steady_state),
        inputs_calibrated=False,
        limiting_trust="test",
    )


def test_default_fraction_is_half_of_steady_state():
    course = make_course([0, 1, 3, 7, 15], [0, 2, 4, 6, 7])
    # target = 0.5 * 8 = 4, first reached exactly at t = 3
    assert course.time_to_fraction_of_steady_state() == pytest.approx(3.0)


@pytest.mark.parametrize(
    "frac, expected",
    [
        (0.25, 1.0),   # target = 0.25 * 8 = 2, sample at t = 1
        (0.5, 3.0),    # target = 0.5 * 8 = 4, sample at t = 3
        (0.75, 7.0),   # target = 0.75 * 8 = 6, sample at t = 7
        (1.0, 15.0),   # target = 1.0 * 8 = 8, sample at t = 15
    ],
)
def test_exact_sample_hits_for_several_fractions(frac, expected):
    course = make_course([0, 1, 3, 7, 15], [0, 2, 4, 6, 8])
    assert course.time_to_fraction_of_steady_state(frac) == pytest.approx(expected)


def test_crossing_between_samples_lies_in_bracketing_interval():
    course = make_course([0, 10, 20, 30], [0, 2, 6, 7])
    # target = 0.5 * 8 = 4; free is 2 at t = 10 and 6 at t = 20,
    # so the first time it reaches 4 is after 10 and no later than 20
    result = course.time_to_fraction_of_steady_state(0.5)
    assert 10.0 < result <= 20.0


def test_returns_first_time_when_free_crosses_more_than_once():
    course = make_course([0, 1, 2, 3, 4], [0, 4, 1, 4, 8])
    # target = 0.5 * 8 = 4, reached at t = 1, again at t = 3; first is 1
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(1.0)


def test_never_reached_returns_none():
    course = make_course([0, 1, 2, 3], [0, 1, 2, 3])
    # target = 0.5 * 8 = 4, max free = 3
    assert course.time_to_fraction_of_steady_state(0.5) is None


def test_full_steady_state_approached_but_not_reached_returns_none():
    course = make_course([0, 1, 2, 3], [0, 4, 6, 7])
    # target = 1.0 * 8 = 8, max free = 7
    assert course.time_to_fraction_of_steady_state(1.0) is None


def test_target_uses_steady_state_not_trajectory_maximum():
    course = make_course([0, 1, 2, 3], [0, 2, 3, 4], steady_state=8.0)
    # target = 0.5 * 8 = 4 (t = 3); half of the maximum, 2, would give t = 1
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(3.0)


def test_target_uses_steady_state_not_outside_concentration():
    course = make_course([0, 1, 2, 3], [0, 1, 2, 5], steady_state=2.0)
    # target = 0.5 * 2 = 1 (t = 1); 0.5 * C_out = 5 would give t = 3
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(1.0)


def test_uses_free_not_total_concentration():
    course = make_course(
        [0, 1, 2, 3], [0, 1, 2, 4], total_M=[0, 40, 80, 160]
    )
    # target = 0.5 * 8 = 4; free reaches it at t = 3, total would at t = 1
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(3.0)


def test_already_at_target_at_first_sample():
    course = make_course([0, 1, 2], [4, 6, 7])
    # target = 0.5 * 8 = 4, free is already 4 at t = 0
    assert course.time_to_fraction_of_steady_state(0.5) == pytest.approx(0.0)


def test_micromolar_scale_concentrations():
    course = make_course(
        [0.0, 0.5, 2.5, 10.0], [0.0, 2e-6, 4e-6, 7e-6], steady_state=8e-6
    )
    # target = 0.25 * 8e-6 = 2e-6, sample at t = 0.5
    assert course.time_to_fraction_of_steady_state(0.25) == pytest.approx(0.5)


def test_exponential_approach_half_time():
    tau = 5.0
    t = np.linspace(0.0, 50.0, 50001)  # step = 50 / 50000 = 0.001 s
    free = 8.0 * (1.0 - np.exp(-t / tau))
    course = make_course(t, free)
    # 8 * (1 - exp(-t/5)) = 4  ->  t = 5 * ln 2 = 3.4657 s,
    # resolved to within one 0.001 s grid step
    result = course.time_to_fraction_of_steady_state(0.5)
    assert result == pytest.approx(5.0 * np.log(2.0), abs=1e-3)


# NOT SETTLED: a target crossed between two samples may give the first sample at or above it or an interpolated time; which should be returned?
