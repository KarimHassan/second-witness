import numpy as np
import pytest

from cellsim.cell.synchrony import PhaseTrajectory

PHASES = ["G1", "S", "G2", "M"]


def make_trajectory(totals):
    # No quiescent cells, so the choice of counting them cannot affect the result.
    # The cells are split equally over the four phases, so counts sum to total.
    return PhaseTrajectory(
        t_h=[float(24 * i) for i in range(len(totals))],
        counts={p: [n / 4 for n in totals] for p in PHASES},
        total=[float(n) for n in totals],
        synchrony=[0.0] * len(totals),
        quiescent_fraction=0.0,
        phases=list(PHASES),
    )


def test_unchanged_population_has_zero_log_kill():
    traj = make_trajectory([1000.0, 1000.0, 1000.0])
    # log10(1000 / 1000) = 0
    assert traj.log10_kill == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    "end, expected",
    [
        (100.0, 1.0),    # 90% killed: log10(1000 / 100) = log10(10) = 1
        (10.0, 2.0),     # 99% killed: log10(1000 / 10) = log10(100) = 2
        (1.0, 3.0),      # 99.9% killed: log10(1000 / 1) = log10(1000) = 3
        (500.0, np.log10(2.0)),  # half killed: log10(1000 / 500) = log10(2)
    ],
)
def test_reduction_gives_base_ten_log_kill(end, expected):
    traj = make_trajectory([1000.0, end])
    assert traj.log10_kill == pytest.approx(expected, abs=1e-9)


def test_net_growth_gives_negative_log_kill():
    traj = make_trajectory([1000.0, 10000.0])
    # tenfold growth: log10(1000 / 10000) = -1
    assert traj.log10_kill == pytest.approx(-1.0, abs=1e-9)


def test_full_regrowth_cancels_earlier_kill():
    traj = make_trajectory([1000.0, 10.0, 1000.0])
    # net value at the end: log10(1000 / 1000) = 0, despite the 2-log dip
    assert traj.log10_kill == pytest.approx(0.0, abs=1e-9)


def test_value_is_taken_at_end_not_at_nadir():
    traj = make_trajectory([1000.0, 1.0, 100.0])
    # end: log10(1000 / 100) = 1 (the nadir would give 3)
    assert traj.log10_kill == pytest.approx(1.0, abs=1e-9)


def test_intermediate_course_does_not_change_net_value():
    falling = make_trajectory([1000.0, 500.0, 100.0])
    rebounding = make_trajectory([1000.0, 5000.0, 100.0])
    # both: log10(1000 / 100) = 1
    assert falling.log10_kill == pytest.approx(1.0, abs=1e-9)
    assert rebounding.log10_kill == pytest.approx(1.0, abs=1e-9)


# NOT SETTLED: whether quiescent cells count toward the net log-kill, when quiescent_fraction is above zero. Should it be computed from `total` alone or from `total_with_quiescent`?
