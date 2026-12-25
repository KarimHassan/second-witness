import numpy as np
import pytest

from cellsim.cell.synchrony import PhaseTrajectory


def make_trajectory(total):
    # No quiescent cells, so the answer does not depend on whether they are counted.
    n = len(total)
    phases = ["G1", "S", "G2", "M"]
    return PhaseTrajectory(
        t_h=[float(i) for i in range(n)],
        counts={p: [x / 4.0 for x in total] for p in phases},
        total=[float(x) for x in total],
        synchrony=[0.0] * n,
        quiescent_fraction=0.0,
        phases=phases,
    )


def test_unchanged_population_has_zero_log_kill():
    # No cells are lost between start and end, so the net kill is 0.
    assert make_trajectory([1000, 1000, 1000]).log10_kill == pytest.approx(0.0, abs=1e-9)


def test_full_regrowth_gives_zero_net_log_kill():
    # Falls from 1000 to 10, then regrows to 1000, so the net change at the end is 0.
    assert make_trajectory([1000, 10, 1000]).log10_kill == pytest.approx(0.0, abs=1e-9)


def test_population_decrease_is_positive_kill():
    # 1000 cells at the start and 10 at the end is a net loss, so the kill is > 0.
    assert make_trajectory([1000, 100, 10]).log10_kill > 0.0


def test_population_growth_is_negative_net_kill():
    # 1000 cells at the start and 4000 at the end is a net gain, so the net kill is < 0.
    assert make_trajectory([1000, 2000, 4000]).log10_kill < 0.0


def test_tenfold_fewer_survivors_adds_one_log():
    fewer = make_trajectory([10000, 500, 10]).log10_kill
    more = make_trajectory([10000, 500, 100]).log10_kill
    # log10 scale with the same start: log10(100 / 10) = 1
    assert fewer - more == pytest.approx(1.0)


def test_intermediate_values_do_not_change_end_result():
    a = make_trajectory([1000, 900, 800, 50]).log10_kill
    b = make_trajectory([1000, 5, 2000, 50]).log10_kill
    # Same start (1000) and end (50), so the end-of-schedule result is the same.
    assert a == pytest.approx(b)


def test_result_is_taken_at_final_time_point_not_nadir():
    ends_at_nadir = make_trajectory([1000, 500, 10]).log10_kill
    regrown = make_trajectory([1000, 10, 500]).log10_kill
    # Final totals are 10 and 500, so the run ending at 10 has the larger net kill.
    assert ends_at_nadir > regrown


def test_scaling_all_counts_leaves_log_kill_unchanged():
    small = make_trajectory([100, 40, 5]).log10_kill
    # Every count is multiplied by 1000, so the fraction killed is identical.
    large = make_trajectory([100000, 40000, 5000]).log10_kill
    assert np.isclose(small, large)


# NOT SETTLED: "Net log-kill" has no formula or reference count. Is it log10(total at first time point / total at last time point), or measured against something else, such as an untreated control?
# NOT SETTLED: The class has both `total` and `total_with_quiescent`. Does log10_kill include quiescent cells when quiescent_fraction is above 0?
