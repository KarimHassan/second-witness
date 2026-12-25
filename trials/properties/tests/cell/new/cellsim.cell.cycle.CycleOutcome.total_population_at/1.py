import math

import numpy as np
import pytest

from cellsim.cell.cycle import CycleOutcome


def _make(rate, q, untreated=0.03):
    # growth_rate_per_h is taken as the net exponential rate of the cycling cells.
    return CycleOutcome(
        growth_rate_per_h=rate,
        untreated_growth_rate_per_h=untreated,
        doubling_time_h=math.log(2) / rate if rate > 0 else None,
        phase_fractions={"G1": 0.5, "S": 0.3, "G2": 0.15, "M": 0.05},
        targeted_phases=["S"],
        targeted_fraction=0.3,
        max_kill_rate_per_h=max(0.0, -rate),
        quiescent_fraction=q,
    )


def test_initial_total_is_whole_population():
    # q + (1 - q) * exp(0) = 0.2 + 0.8 * 1 = 1.0
    assert _make(0.03, 0.2).total_population_at(0.0) == pytest.approx(1.0)


def test_growth_with_quiescent_fraction():
    # r*t = ln2/24 * 24 = ln2, so cycling cells double: 0.25 + 0.75 * 2 = 1.75
    outcome = _make(math.log(2) / 24.0, 0.25)
    assert outcome.total_population_at(24.0) == pytest.approx(1.75)


def test_decay_with_quiescent_fraction():
    # r*t = -ln2/12 * 24 = -2 ln2, so cycling cells quarter: 0.4 + 0.6 * 0.25 = 0.55
    outcome = _make(-math.log(2) / 12.0, 0.4)
    assert outcome.total_population_at(24.0) == pytest.approx(0.55)


def test_general_growth_value():
    # 0.1 + 0.9 * exp(0.02 * 50) = 0.1 + 0.9 * e
    outcome = _make(0.02, 0.1)
    assert outcome.total_population_at(50.0) == pytest.approx(0.1 + 0.9 * math.e)


def test_no_quiescent_cells_is_pure_exponential():
    # 0 + 1 * exp(-0.05 * 20) = exp(-1)
    outcome = _make(-0.05, 0.0)
    assert outcome.total_population_at(20.0) == pytest.approx(math.exp(-1.0))


def test_all_quiescent_population_is_constant():
    # 1 + 0 * exp(r*t) = 1
    outcome = _make(-0.05, 1.0)
    assert outcome.total_population_at(48.0) == pytest.approx(1.0)


def test_zero_net_growth_is_constant():
    # 0.3 + 0.7 * exp(0 * 100) = 1.0
    outcome = _make(0.0, 0.3)
    assert outcome.total_population_at(100.0) == pytest.approx(1.0)


def test_long_killing_leaves_quiescent_fraction():
    # 0.15 + 0.85 * exp(-0.1 * 1000) = 0.15 + about 3e-44 = 0.15
    outcome = _make(-0.1, 0.15)
    assert outcome.total_population_at(1000.0) == pytest.approx(0.15)


def test_trajectory_matches_formula():
    outcome = _make(-0.03, 0.35)
    times = [1.0, 6.0, 12.0, 36.0, 72.0]
    actual = [outcome.total_population_at(t) for t in times]
    # 0.35 + (1 - 0.35) * exp(-0.03 * t) = 0.35 + 0.65 * exp(-0.03 * t)
    expected = 0.35 + 0.65 * np.exp(-0.03 * np.array(times))
    np.testing.assert_allclose(actual, expected, rtol=1e-9)
