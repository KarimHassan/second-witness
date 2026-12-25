import numpy as np
import pytest

from cellsim.cell.synchrony import PhaseTrajectory

PHASES = ["G1", "S", "G2", "M"]
SHARES = [0.5, 0.3, 0.15, 0.05]  # sums to 1, so the phase counts add up to the total


def make_trajectory(total):
    # quiescent_fraction is 0, so counting or ignoring quiescent cells gives the same population.
    n = len(total)
    return PhaseTrajectory(
        t_h=[24.0 * i for i in range(n)],
        counts={p: [s * x for x in total] for p, s in zip(PHASES, SHARES)},
        total=list(total),
        synchrony=[0.2] * n,
        quiescent_fraction=0.0,
        phases=list(PHASES),
    )


def kill(total):
    return make_trajectory(total).log10_kill


def test_result_is_finite():
    # A log of a ratio of two positive populations is finite.
    assert np.isfinite(kill([1.0e9, 3.0e8, 2.0e7]))


def test_clearly_different_outcomes_give_different_values():
    # A 2-fold and a 1000-fold reduction are different amounts of kill.
    assert kill([1.0e9, 8.0e8, 5.0e8]) != pytest.approx(kill([1.0e9, 1.0e7, 1.0e6]))


def test_net_reduction_is_positive():
    # "Kill" counts cells removed, so ending below the start is a positive kill.
    assert kill([1.0e9, 1.0e8, 1.0e7]) > 0.0


def test_net_growth_is_negative():
    # "Net" kill includes regrowth: ending above the start is the opposite of a kill.
    assert kill([1.0e7, 1.0e8, 1.0e9]) < 0.0


def test_unchanged_population_has_zero_net_kill():
    # No net change in cell number means no net kill, and log10(1) = 0.
    assert kill([1.0e9, 1.0e9, 1.0e9]) == pytest.approx(0.0, abs=1e-12)


def test_kill_increases_as_final_population_shrinks():
    # With the same start, fewer survivors means more cells were killed.
    values = [kill([1.0e9, 6.0e8, end]) for end in (5.0e8, 5.0e7, 5.0e6, 5.0e5)]
    assert all(a < b for a, b in zip(values, values[1:]))


def test_tenfold_fewer_survivors_adds_one_log():
    # The unit is a base-10 log: dividing survivors by 10 adds log10(10) = 1.
    difference = kill([1.0e9, 1.0e8, 1.0e6]) - kill([1.0e9, 1.0e8, 1.0e7])
    assert difference == pytest.approx(1.0)


def test_kill_does_not_depend_on_population_scale():
    # Log-kill measures a fractional reduction, so multiplying every count by 1000 leaves it unchanged.
    small = kill([1.0e6, 4.0e5, 2.0e4])
    large = kill([1.0e9, 4.0e8, 2.0e7])
    assert large == pytest.approx(small)


# NOT SETTLED: whether quiescent cells are part of the population: should log-kill use `total` or `total_with_quiescent` when quiescent_fraction is above zero?
# NOT SETTLED: the reference population: is net kill measured from the first recorded total, or from another baseline such as an untreated population at the same end time?
