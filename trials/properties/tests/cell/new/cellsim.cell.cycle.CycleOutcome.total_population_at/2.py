import math

import numpy as np
import pytest

from cellsim.cell.cycle import CycleOutcome


def make_outcome(rate, quiescent, untreated=0.03):
    return CycleOutcome(
        growth_rate_per_h=rate,
        untreated_growth_rate_per_h=untreated,
        doubling_time_h=math.log(2) / rate if rate > 0 else None,
        phase_fractions={"G1": 0.5, "S": 0.3, "G2": 0.15, "M": 0.05},
        targeted_phases=["S"],
        targeted_fraction=0.3,
        max_kill_rate_per_h=0.1,
        quiescent_fraction=quiescent,
    )


@pytest.mark.parametrize("rate", [0.03, 0.0, -0.05])
@pytest.mark.parametrize("quiescent", [0.0, 0.2, 0.9])
def test_starts_at_whole_population(rate, quiescent):
    # t = 0: q + (1 - q) * exp(0) = 1
    assert make_outcome(rate, quiescent).total_population_at(0.0) == pytest.approx(1.0)


def test_growth_with_one_doubling():
    # r = ln2/24, t = 24: 0.25 + 0.75 * 2 = 1.75
    outcome = make_outcome(math.log(2) / 24.0, 0.25)
    assert outcome.total_population_at(24.0) == pytest.approx(1.75)


def test_growth_with_two_doublings():
    # r = ln2/24, t = 48: 0.25 + 0.75 * 4 = 3.25
    outcome = make_outcome(math.log(2) / 24.0, 0.25)
    assert outcome.total_population_at(48.0) == pytest.approx(3.25)


def test_decay_with_three_halvings():
    # r = -ln2/12, t = 36: 0.1 + 0.9 * 1/8 = 0.2125
    outcome = make_outcome(-math.log(2) / 12.0, 0.1)
    assert outcome.total_population_at(36.0) == pytest.approx(0.2125)


def test_growth_general_value():
    # 0.2 + 0.8 * exp(0.03 * 24 = 0.72) = 0.2 + 0.8 * 2.054433 = 1.843547
    outcome = make_outcome(0.03, 0.2)
    assert outcome.total_population_at(24.0) == pytest.approx(0.2 + 0.8 * np.exp(0.72))


def test_decay_general_value():
    # 0.3 + 0.7 * exp(-0.05 * 48 = -2.4) = 0.3 + 0.7 * 0.090718 = 0.363503
    outcome = make_outcome(-0.05, 0.3)
    assert outcome.total_population_at(48.0) == pytest.approx(0.3 + 0.7 * np.exp(-2.4))


def test_no_quiescent_cells_is_pure_exponential():
    # q = 0: exp(-0.02 * 10 = -0.2) = 0.818731
    outcome = make_outcome(-0.02, 0.0)
    assert outcome.total_population_at(10.0) == pytest.approx(np.exp(-0.2))


@pytest.mark.parametrize("rate", [0.04, -0.04])
def test_all_quiescent_population_persists(rate):
    # q = 1: 1 + 0 * exp(r t) = 1
    outcome = make_outcome(rate, 1.0)
    assert outcome.total_population_at(72.0) == pytest.approx(1.0)


def test_zero_net_growth_is_constant():
    # r = 0: q + (1 - q) * 1 = 1
    outcome = make_outcome(0.0, 0.4)
    assert outcome.total_population_at(100.0) == pytest.approx(1.0)


def test_long_killing_leaves_quiescent_fraction():
    # 0.15 + 0.85 * exp(-0.1 * 1000 = -100) = 0.15 (remainder about 3e-44)
    outcome = make_outcome(-0.1, 0.15)
    assert outcome.total_population_at(1000.0) == pytest.approx(0.15)


def test_uses_treated_rate_not_untreated_rate():
    # 0.2 + 0.8 * exp(-0.01 * 50 = -0.5) = 0.2 + 0.8 * 0.606531 = 0.685225
    for untreated in (0.02, 0.08):
        outcome = make_outcome(-0.01, 0.2, untreated=untreated)
        assert outcome.total_population_at(50.0) == pytest.approx(
            0.2 + 0.8 * np.exp(-0.5)
        )


def test_growing_population_increases_with_time():
    # Cycling cells grow while quiescent cells persist, so the total must rise.
    outcome = make_outcome(0.03, 0.2)
    values = [outcome.total_population_at(t) for t in (0.0, 12.0, 24.0, 48.0)]
    assert np.all(np.diff(values) > 0)


def test_killed_population_decreases_but_stays_above_quiescent_fraction():
    # Cycling cells decay and never go negative; quiescent cells are not lost.
    outcome = make_outcome(-0.05, 0.2)
    values = [outcome.total_population_at(t) for t in (0.0, 12.0, 24.0, 48.0)]
    assert np.all(np.diff(values) < 0)
    assert all(v > 0.2 for v in values)
