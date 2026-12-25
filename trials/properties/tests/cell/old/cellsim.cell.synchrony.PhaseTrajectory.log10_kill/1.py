import numpy as np
import pytest

from cellsim.cell.synchrony import PhaseTrajectory

PHASES = ["G1", "S", "G2", "M"]


def make_trajectory(totals):
    """Build a consistent trajectory with no quiescent cells."""
    totals = [float(x) for x in totals]
    n = len(totals)
    return PhaseTrajectory(
        t_h=[float(12 * i) for i in range(n)],
        counts={p: [x / len(PHASES) for x in totals] for p in PHASES},
        total=totals,
        synchrony=[0.0] * n,
        quiescent_fraction=0.0,
        phases=list(PHASES),
    )


def test_log10_kill_is_a_finite_real_number():
    value = make_trajectory([1000.0, 500.0, 100.0]).log10_kill
    assert isinstance(value, (float, np.floating))
    assert np.isfinite(value)


def test_log10_kill_is_zero_when_there_is_no_net_change():
    value = make_trajectory([1000.0, 1000.0, 1000.0]).log10_kill
    # start 1000, end 1000: nothing was killed on net, so 0
    assert value == pytest.approx(0.0, abs=1e-9)


def test_log10_kill_is_zero_when_population_fully_regrows():
    value = make_trajectory([1000.0, 10.0, 1000.0]).log10_kill
    # start 1000, end 1000: the temporary loss cancels, so net 0
    assert value == pytest.approx(0.0, abs=1e-9)


def test_log10_kill_is_positive_after_net_cell_loss():
    # end 100 < start 1000: cells were killed on net, so > 0
    assert make_trajectory([1000.0, 400.0, 100.0]).log10_kill > 0.0


def test_log10_kill_is_negative_after_net_growth():
    # end 4000 > start 1000: net kill is below zero
    assert make_trajectory([1000.0, 2000.0, 4000.0]).log10_kill < 0.0


def test_log10_kill_is_larger_for_a_lower_final_population():
    weak = make_trajectory([1000.0, 600.0, 300.0]).log10_kill
    strong = make_trajectory([1000.0, 600.0, 30.0]).log10_kill
    # same start, final 30 < final 300: the second schedule killed more
    assert strong > weak


def test_log10_kill_reflects_the_end_and_not_the_path_taken():
    early = make_trajectory([1000.0, 150.0, 120.0, 100.0]).log10_kill
    late = make_trajectory([1000.0, 990.0, 900.0, 100.0]).log10_kill
    # both start at 1000 and end at 100, so the net result is the same
    assert early == pytest.approx(late)


# NOT SETTLED: no formula or reference point is given for "net log-kill"; is it log10(total[0] / total[-1]), or measured against another baseline such as an untreated population?
# NOT SETTLED: it is not stated which population is counted when quiescent_fraction > 0; does log10_kill use total alone or total_with_quiescent?
