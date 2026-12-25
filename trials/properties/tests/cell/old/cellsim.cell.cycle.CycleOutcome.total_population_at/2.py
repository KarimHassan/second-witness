import numpy as np
import pytest

from cellsim.cell.cycle import CycleOutcome


def make_outcome(rate, q):
    return CycleOutcome(
        growth_rate_per_h=rate,
        untreated_growth_rate_per_h=0.03,
        doubling_time_h=float(np.log(2) / rate) if rate > 0 else None,
        phase_fractions={"G1": 0.5, "S": 0.3, "G2": 0.15, "M": 0.05},
        targeted_phases=["S"],
        targeted_fraction=0.3,
        max_kill_rate_per_h=max(0.03 - rate, 0.0),
        quiescent_fraction=q,
    )


@pytest.mark.parametrize("rate", [-0.05, 0.0, 0.03])
@pytest.mark.parametrize("q", [0.0, 0.2, 0.7])
def test_initial_total_is_whole_population(rate, q):
    # At t=0 nothing has grown or decayed: quiescent q + cycling (1 - q) = 1
    assert make_outcome(rate, q).total_population_at(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("q", [0.0, 0.25, 0.9])
@pytest.mark.parametrize("t", [1.0, 24.0, 240.0])
def test_zero_net_rate_leaves_population_unchanged(q, t):
    # No growth or decay: q + (1 - q) = 1
    assert make_outcome(0.0, q).total_population_at(t) == pytest.approx(1.0)


@pytest.mark.parametrize("q", [0.1, 0.4, 0.8])
def test_long_decay_leaves_only_quiescent_fraction(q):
    # Cycling cells die out and q persists: q + 0 = q
    value = make_outcome(-0.1, q).total_population_at(2000.0)
    assert value == pytest.approx(q, abs=1e-9)


@pytest.mark.parametrize("rate", [-0.05, 0.03])
@pytest.mark.parametrize("t", [0.0, 12.0, 72.0])
def test_without_quiescent_cells_total_equals_cycling_population(rate, t):
    # q = 0: total = cycling + 0
    outcome = make_outcome(rate, 0.0)
    assert outcome.total_population_at(t) == pytest.approx(
        outcome.cycling_population_at(t)
    )


@pytest.mark.parametrize("rate", [-0.05, 0.0, 0.03])
@pytest.mark.parametrize("t", [0.0, 24.0, 500.0])
def test_fully_quiescent_population_persists(rate, t):
    # q = 1: all cells persist and none cycle, so total = 1
    assert make_outcome(rate, 1.0).total_population_at(t) == pytest.approx(1.0)


def test_decaying_population_falls_but_stays_above_quiescent_fraction():
    outcome = make_outcome(-0.05, 0.3)
    values = np.array([outcome.total_population_at(t) for t in (0.0, 6.0, 24.0, 72.0)])
    # Cycling part shrinks, so totals strictly decrease
    assert np.all(np.diff(values) < 0)
    # The quiescent 0.3 persists as a floor
    assert np.all(values > 0.3)


def test_growing_population_increases():
    outcome = make_outcome(0.03, 0.3)
    values = np.array([outcome.total_population_at(t) for t in (0.0, 6.0, 24.0, 72.0)])
    # Cycling part grows from an initial total of 1
    assert values[0] == pytest.approx(1.0)
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("rate", [-0.05, 0.03])
@pytest.mark.parametrize("t", [6.0, 24.0, 72.0])
def test_only_non_quiescent_part_follows_cycling_kinetics(rate, t):
    q = 0.3
    outcome = make_outcome(rate, q)
    # total(t) - q must be proportional to cycling(t):
    # (total(t) - q) * cycling(0) = (total(0) - q) * cycling(t)
    lhs = (outcome.total_population_at(t) - q) * outcome.cycling_population_at(0.0)
    rhs = (outcome.total_population_at(0.0) - q) * outcome.cycling_population_at(t)
    assert lhs == pytest.approx(rhs)


# NOT SETTLED: The growth/decay law is not stated, so no intermediate values are tested numerically; is the cycling population N0*exp(growth_rate_per_h * t_h), or something else such as a phase-dependent or saturating law?
# NOT SETTLED: The normalization of cycling_population_at is not stated; does it start at 1 (so total = q + (1 - q) * cycling) or at 1 - q (so total = q + cycling)?
