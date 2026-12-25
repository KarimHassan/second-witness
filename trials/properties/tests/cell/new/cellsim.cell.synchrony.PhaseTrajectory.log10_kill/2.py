import numpy as np
import pytest

from cellsim.cell.synchrony import PhaseTrajectory

PHASES = ["G1", "S", "G2", "M"]


def make(totals):
    """Trajectory with no quiescent cells and four equal phase compartments."""
    totals = [float(v) for v in totals]
    return PhaseTrajectory(
        t_h=[24.0 * i for i in range(len(totals))],
        counts={p: [v / 4.0 for v in totals] for p in PHASES},
        total=totals,
        synchrony=[0.0] * len(totals),
        quiescent_fraction=0.0,
        phases=list(PHASES),
    )


def test_result_is_finite():
    # A log ratio of positive, finite cell numbers is finite.
    assert np.isfinite(make([1e9, 1e8, 1e7]).log10_kill)


def test_unchanged_population_has_zero_net_kill():
    # No net loss of cells means no net kill, and log10(1) = 0.
    assert make([1e9, 1e9, 1e9]).log10_kill == pytest.approx(0.0, abs=1e-9)


def test_net_loss_is_positive_kill():
    # Fewer cells at the end than at any earlier time is a positive kill.
    assert make([1e9, 5e8, 1e8]).log10_kill > 0.0


def test_net_growth_is_negative_kill():
    # "Net" kill of a population that only grew must be below zero.
    assert make([1e8, 5e8, 1e9]).log10_kill < 0.0


def test_fewer_final_cells_means_more_kill():
    # With the same history, fewer survivors means more cells killed.
    weak = make([1e9, 5e8, 1e8]).log10_kill
    strong = make([1e9, 5e8, 1e6]).log10_kill
    assert strong > weak


def test_tenfold_fewer_final_cells_adds_one_log():
    # By the meaning of a base-10 log: log10(10) = 1 extra unit of kill.
    a = make([1e9, 5e8, 1e7]).log10_kill
    b = make([1e9, 5e8, 1e6]).log10_kill
    assert b - a == pytest.approx(1.0, abs=1e-9)


def test_independent_of_population_scale():
    # Log-kill is relative, so scaling every count by 1000 changes nothing.
    small = make([1e6, 5e5, 1e4]).log10_kill
    large = make([1e9, 5e8, 1e7]).log10_kill
    assert large == pytest.approx(small, abs=1e-9)


def test_regrowth_to_starting_size_gives_zero_net_kill():
    # The end equals the start (also the maximum), so the net effect is nil.
    assert make([1e9, 1e6, 1e9]).log10_kill == pytest.approx(0.0, abs=1e-9)


def test_regrowth_reduces_net_kill():
    # Same start and nadir; more cells at the end means less net kill.
    no_regrowth = make([1e9, 1e6, 1e6]).log10_kill
    regrowth = make([1e9, 1e6, 1e8]).log10_kill
    assert regrowth < no_regrowth


# NOT SETTLED: no formula is given for net log-kill; is it log10(total[0] / total[-1]), or measured against another reference such as an untreated control or the peak count?
# NOT SETTLED: when quiescent_fraction > 0, does the log-kill use `total` alone or the count including quiescent cells (total_with_quiescent)?
