import numpy as np
import pytest

from cellsim.cell.cycle import CycleOutcome


def make(rate, q, untreated=0.03):
    return CycleOutcome(
        growth_rate_per_h=rate,
        untreated_growth_rate_per_h=untreated,
        doubling_time_h=float(np.log(2) / rate) if rate > 0 else None,
        phase_fractions={"G1": 0.5, "S": 0.3, "G2": 0.15, "M": 0.05},
        targeted_phases=["S"],
        targeted_fraction=0.3,
        max_kill_rate_per_h=max(untreated - rate, 0.0),
        quiescent_fraction=q,
    )


@pytest.mark.parametrize("rate", [-0.05, 0.0, 0.03])
@pytest.mark.parametrize("q", [0.0, 0.2, 0.7])
def test_initial_total_is_whole_population(rate, q):
    # At t=0: quiescent q + cycling (1 - q) = 1
    assert make(rate, q).total_population_at(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("t", [0.0, 1.0, 24.0, 500.0])
def test_zero_net_growth_keeps_total_constant(t):
    # No growth or decay: 0.25 quiescent + 0.75 cycling = 1
    assert make(0.0, 0.25).total_population_at(t) == pytest.approx(1.0)


@pytest.mark.parametrize("rate", [-0.05, 0.03])
@pytest.mark.parametrize("t", [1.0, 24.0, 72.0])
def test_fully_quiescent_population_persists(rate, t):
    # q = 1: quiescent 1 + cycling 0 = 1
    assert make(rate, 1.0).total_population_at(t) == pytest.approx(1.0)


@pytest.mark.parametrize("q", [0.0, 0.1, 0.6])
def test_decay_leaves_only_quiescent_fraction(q):
    # Cycling cells have decayed away after a very long time: total = q + 0 = q
    assert make(-0.1, q).total_population_at(10000.0) == pytest.approx(q, abs=1e-9)


def test_decaying_population_falls_but_stays_above_quiescent_floor():
    outcome = make(-0.05, 0.3)
    values = np.array([outcome.total_population_at(t) for t in [0.0, 6.0, 12.0, 24.0, 48.0]])
    # Cycling part shrinks over time, so total strictly falls
    assert np.all(np.diff(values) < 0)
    # Quiescent 0.3 persists beneath the remaining cycling cells
    assert np.all(values > 0.3)


def test_growing_population_rises():
    outcome = make(0.03, 0.3)
    values = np.array([outcome.total_population_at(t) for t in [0.0, 6.0, 12.0, 24.0, 48.0]])
    # Cycling part grows while quiescent part is constant, so total strictly rises
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("rate", [-0.05, 0.03])
@pytest.mark.parametrize("q", [0.2, 0.75])
@pytest.mark.parametrize("t", [5.0, 24.0, 60.0])
def test_quiescent_cells_do_not_take_part_in_growth_or_decay(rate, q, t):
    all_cycling = make(rate, 0.0).total_population_at(t)
    # Persisting share q plus share (1 - q) behaving like an all-cycling population
    expected = q + (1.0 - q) * all_cycling
    assert make(rate, q).total_population_at(t) == pytest.approx(expected)


@pytest.mark.parametrize("rate", [-0.05, 0.03])
@pytest.mark.parametrize("t", [5.0, 24.0])
def test_non_quiescent_part_follows_cycling_population(rate, t):
    q = 0.4
    outcome = make(rate, q)
    # (total(t) - q) / (1 - q) is the relative change of the cycling cells,
    # independent of how cycling_population_at is normalised
    observed = (outcome.total_population_at(t) - q) / (1.0 - q)
    expected = outcome.cycling_population_at(t) / outcome.cycling_population_at(0.0)
    assert observed == pytest.approx(expected)

# NOT SETTLED: the growth/decay law and normalisation of cycling cells are not given, so no absolute values at intermediate times are tested; is it exp(growth_rate_per_h * t_h), and is cycling_population_at relative to the initial cycling or total population?
