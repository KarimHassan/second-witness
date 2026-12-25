import math

import numpy as np
import pytest

from cellsim.cell.cycle import CycleOutcome


UNTREATED_RATE = 0.03  # per hour


def make_outcome(rate, q):
    return CycleOutcome(
        growth_rate_per_h=rate,
        untreated_growth_rate_per_h=UNTREATED_RATE,
        doubling_time_h=math.log(2) / rate if rate > 0 else None,
        phase_fractions={"G1": 0.5, "S": 0.3, "G2": 0.15, "M": 0.05},
        targeted_phases=["S"],
        targeted_fraction=0.3,
        max_kill_rate_per_h=max(UNTREATED_RATE - rate, 0.0),
        quiescent_fraction=q,
    )


@pytest.mark.parametrize("rate", [0.03, 0.0, -0.05])
@pytest.mark.parametrize("q", [0.0, 0.2, 0.75])
def test_initial_total_is_whole_population(rate, q):
    # quiescent share q + cycling share (1 - q) = 1 at t = 0
    assert make_outcome(rate, q).total_population_at(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("rate", [0.03, -0.05])
@pytest.mark.parametrize("t", [1.0, 24.0, 72.0])
def test_without_quiescent_cells_total_equals_cycling(rate, t):
    outcome = make_outcome(rate, 0.0)
    # q = 0: total = 0 + cycling(t)
    expected = outcome.cycling_population_at(t)
    assert outcome.total_population_at(t) == pytest.approx(expected)


@pytest.mark.parametrize("rate", [0.03, -0.05])
@pytest.mark.parametrize("q", [0.2, 0.75])
@pytest.mark.parametrize("t", [1.0, 24.0, 72.0])
def test_only_cycling_share_changes_with_time(rate, q, t):
    outcome = make_outcome(rate, q)
    # relative change of cycling cells = cycling(t) / cycling(0)
    change = outcome.cycling_population_at(t) / outcome.cycling_population_at(0.0)
    # total = persisting q + initial cycling share (1 - q) * relative change
    expected = q + (1.0 - q) * change
    assert outcome.total_population_at(t) == pytest.approx(expected)


@pytest.mark.parametrize("q", [0.0, 0.2, 0.75])
def test_quiescent_fraction_remains_after_cycling_cells_die(q):
    # at -0.1 per h for 1000 h the cycling cells are gone, leaving 0 + q = q
    total = make_outcome(-0.1, q).total_population_at(1000.0)
    assert total == pytest.approx(q, abs=1e-9)


@pytest.mark.parametrize("t", [0.0, 24.0, 500.0])
def test_zero_net_growth_keeps_total_constant(t):
    # no change in cycling cells: q + (1 - q) = 1
    assert make_outcome(0.0, 0.4).total_population_at(t) == pytest.approx(1.0)


@pytest.mark.parametrize("t", [0.0, 24.0, 500.0])
def test_fully_quiescent_population_persists(t):
    # q = 1: total = 1 + 0 cycling = 1
    assert make_outcome(-0.05, 1.0).total_population_at(t) == pytest.approx(1.0)


def test_growing_population_increases():
    outcome = make_outcome(0.03, 0.3)
    totals = np.array([outcome.total_population_at(t) for t in (0.0, 12.0, 24.0, 48.0)])
    assert np.all(np.diff(totals) > 0)


def test_killed_population_decreases_but_not_below_quiescent_fraction():
    outcome = make_outcome(-0.05, 0.3)
    totals = np.array([outcome.total_population_at(t) for t in (0.0, 12.0, 24.0, 48.0)])
    assert np.all(np.diff(totals) < 0)
    # lower limit is the persisting fraction, q = 0.3
    assert np.all(totals > 0.3)


# NOT SETTLED: no formula or normalisation is given for the cycling population, so its value over time is untested; is it exp(growth_rate_per_h * t_h), and does it start at 1 or at 1 - quiescent_fraction?
