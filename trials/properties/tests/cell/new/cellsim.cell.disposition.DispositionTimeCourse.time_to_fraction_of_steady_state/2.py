import numpy as np
import pytest

from cellsim.cell.disposition import DispositionTimeCourse


def make(t, free, ss, total=None, converged=None):
    return DispositionTimeCourse(
        t_s=list(t),
        free_M=list(free),
        total_M=list(free) if total is None else list(total),
        occupancy=None,
        C_out_M=1.0,
        tau_perm_s=10.0,
        steady_state_free_M=ss,
        converged_free_M=ss if converged is None else converged,
        inputs_calibrated=False,
        limiting_trust="test",
    )


T = [0.0, 10.0, 20.0, 30.0, 40.0]
FREE = [0.0, 0.25, 0.5, 0.75, 0.875]


def test_default_fraction_is_half():
    # target = 0.5 * 1.0 = 0.5, reached exactly at t = 20
    assert make(T, FREE, 1.0).time_to_fraction_of_steady_state() == pytest.approx(20.0)


@pytest.mark.parametrize(
    "frac, expected",
    [
        (0.25, 10.0),   # 0.25 * 1.0 = 0.25  -> t = 10
        (0.5, 20.0),    # 0.5 * 1.0 = 0.5    -> t = 20
        (0.75, 30.0),   # 0.75 * 1.0 = 0.75  -> t = 30
        (0.875, 40.0),  # 0.875 * 1.0 = 0.875 -> t = 40
    ],
)
def test_exact_sample_hits(frac, expected):
    result = make(T, FREE, 1.0).time_to_fraction_of_steady_state(frac)
    assert result == pytest.approx(expected)


def test_target_scales_with_steady_state():
    # target = 0.5 * 0.5 = 0.25, reached at t = 10
    result = make(T, FREE, 0.5).time_to_fraction_of_steady_state(0.5)
    assert result == pytest.approx(10.0)


def test_micromolar_scale_values():
    free = [0.0, 1e-6, 3e-6, 3.5e-6]
    # target = 0.5 * 4e-6 = 2e-6, crossed between t = 1 (1e-6) and t = 2 (3e-6)
    result = make([0.0, 1.0, 2.0, 3.0], free, 4e-6).time_to_fraction_of_steady_state(0.5)
    assert 1.0 < result <= 2.0


def test_crossing_between_samples_is_bracketed():
    # target = 0.6 * 1.0 = 0.6, between 0.5 (t = 20) and 0.75 (t = 30)
    result = make(T, FREE, 1.0).time_to_fraction_of_steady_state(0.6)
    assert 20.0 < result <= 30.0


def test_never_reached_returns_none():
    # target = 0.9 * 1.0 = 0.9 > max free 0.875
    assert make(T, FREE, 1.0).time_to_fraction_of_steady_state(0.9) is None


def test_never_reached_with_default_fraction():
    # target = 0.5 * 4.0 = 2.0 > max free 0.875
    assert make(T, FREE, 4.0).time_to_fraction_of_steady_state() is None


def test_first_crossing_of_non_monotonic_trajectory():
    free = [0.0, 0.5, 0.25, 0.5, 1.0]
    # target = 0.5 * 1.0 = 0.5, first reached at t = 10 (again at t = 30)
    result = make(T, free, 1.0).time_to_fraction_of_steady_state(0.5)
    assert result == pytest.approx(10.0)


def test_uses_free_not_total():
    total = [0.0, 5.0, 10.0, 15.0, 20.0]
    # target = 0.5 * 1.0 = 0.5; free reaches it at t = 20, total would at t = 10
    result = make(T, FREE, 1.0, total=total).time_to_fraction_of_steady_state(0.5)
    assert result == pytest.approx(20.0)


def test_uses_steady_state_field_not_converged_value():
    # target = 0.5 * steady_state 1.0 = 0.5 -> t = 20
    # (0.5 * converged 0.5 = 0.25 would give t = 10)
    result = make(T, FREE, 1.0, converged=0.5).time_to_fraction_of_steady_state(0.5)
    assert result == pytest.approx(20.0)


def test_nonuniform_time_grid_returns_time_not_index():
    t = [0.0, 0.1, 1.5, 100.0]
    free = [0.0, 0.125, 0.5, 0.75]
    # target = 0.5 * 1.0 = 0.5, reached at t = 1.5
    result = make(t, free, 1.0).time_to_fraction_of_steady_state(0.5)
    assert result == pytest.approx(1.5)


def test_numpy_generated_exponential_approach():
    t = np.linspace(0.0, 100.0, 1001)  # step 0.1 s
    free = 1.0 - np.exp(-t / 10.0)
    result = make(t.tolist(), free.tolist(), 1.0).time_to_fraction_of_steady_state(0.5)
    # 1 - exp(-t/10) = 0.5 -> t = 10*ln(2) = 6.931 s; within one grid step
    assert result == pytest.approx(10.0 * np.log(2.0), abs=0.1)


def test_larger_fraction_is_not_reached_earlier():
    course = make(T, FREE, 1.0)
    times = [course.time_to_fraction_of_steady_state(f) for f in (0.1, 0.3, 0.6, 0.8)]
    # a rising trajectory passes lower levels first
    assert all(a < b for a, b in zip(times, times[1:]))

# NOT SETTLED: a crossing that falls between two samples, should the method return the first sample time at or above the target, or an interpolated time?
# NOT SETTLED: a trajectory that starts above the target and falls toward steady state (washout or overshoot), does "reaches" mean being at or above the target (the first time point) or first arriving at it from above?
