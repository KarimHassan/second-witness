import numpy as np
import pytest

from cellsim.cell.synchrony import PhaseTrajectory


PHASES = ["G1", "S", "G2", "M"]


def make_trajectory(totals):
    """Build a trajectory with no quiescent cells and equal phase compartments."""
    n = len(totals)
    return PhaseTrajectory(
        t_h=[24.0 * i for i in range(n)],
        counts={p: [x / len(PHASES) for x in totals] for p in PHASES},
        total=[float(x) for x in totals],
        synchrony=[0.0] * n,
        quiescent_fraction=0.0,
        phases=list(PHASES),
    )


def test_log10_kill_is_a_finite_real_number():
    value = make_trajectory([1000.0, 500.0, 100.0]).log10_kill
    assert np.isscalar(value)
    assert np.isfinite(value)


def test_unchanged_population_has_zero_net_kill():
    value = make_trajectory([1000.0, 1000.0, 1000.0]).log10_kill
    # start 1000, end 1000: no net change, so net log-kill = 0
    assert value == pytest.approx(0.0, abs=1e-9)


def test_full_regrowth_gives_zero_net_kill():
    value = make_trajectory([1000.0, 10.0, 1000.0]).log10_kill
    # start 1000, end 1000: the dip to 10 is fully regrown, so net = 0
    assert value == pytest.approx(0.0, abs=1e-9)


def test_value_is_taken_at_the_end_not_at_the_nadir():
    with_dip = make_trajectory([1000.0, 1.0, 100.0]).log10_kill
    without_dip = make_trajectory([1000.0, 500.0, 100.0]).log10_kill
    # both start at 1000 and end at 100, so the net end result is the same
    assert with_dip == pytest.approx(without_dip)


def test_tenfold_reduction_is_not_reported_as_zero():
    value = make_trajectory([1000.0, 100.0]).log10_kill
    # start 1000, end 100: the population changed, so net log-kill != 0
    assert abs(value) > 1e-9


# NOT SETTLED: "Net log-kill" has no formula or sign convention; is it log10(initial/final), so that a reduction is positive, or something else, such as a value relative to the peak or an untreated control?
# NOT SETTLED: the population counted is not stated; does log10_kill use `total` alone or include quiescent cells, as `total_with_quiescent` does?
