import numpy as np
import pytest

from cellsim.cell.cycle import CycleOutcome

# Basis for expected values:
#   * The class holds no initial cell count and describes the quiescent part as a
#     fraction, so the population is relative to 1 at t = 0.
#   * A per-hour growth rate with a doubling time means N(t) = exp(rate * t).
#   * Cycling cells (1 - q) grow or decay; quiescent cells (q) stay constant.
#   So total(t) = q + (1 - q) * exp(rate * t).


def make_outcome(rate, q, untreated=np.log(2) / 24.0):
    return CycleOutcome(
        growth_rate_per_h=rate,
        untreated_growth_rate_per_h=untreated,
        doubling_time_h=float(np.log(2) / rate) if rate > 0 else None,
        phase_fractions={"G1": 0.5, "S": 0.3, "G2": 0.15, "M": 0.05},
        targeted_phases=["S"],
        targeted_fraction=0.3,
        max_kill_rate_per_h=max(0.0, untreated - rate),
        quiescent_fraction=q,
    )


@pytest.mark.parametrize("rate", [np.log(2) / 24.0, 0.0, -0.05])
@pytest.mark.parametrize("q", [0.0, 0.25, 1.0])
def test_initial_population_is_one(rate, q):
    # q + (1 - q) * exp(0) = 1
    assert make_outcome(rate, q).total_population_at(0.0) == pytest.approx(1.0)


def test_one_doubling_without_quiescent_cells():
    # 0 + 1 * exp((ln2 / 24) * 24) = 2
    out = make_outcome(np.log(2) / 24.0, 0.0)
    assert out.total_population_at(24.0) == pytest.approx(2.0)


def test_only_cycling_cells_double():
    # 0.25 + 0.75 * 2 = 1.75
    out = make_outcome(np.log(2) / 24.0, 0.25)
    assert out.total_population_at(24.0) == pytest.approx(1.75)


def test_two_doublings_with_quiescent_cells():
    # 0.4 + 0.6 * 2**2 = 2.8
    out = make_outcome(np.log(2) / 24.0, 0.4)
    assert out.total_population_at(48.0) == pytest.approx(2.8)


def test_one_halving_with_quiescent_cells():
    # 0.2 + 0.8 * 0.5 = 0.6
    out = make_outcome(-np.log(2) / 12.0, 0.2)
    assert out.total_population_at(12.0) == pytest.approx(0.6)


def test_decay_without_quiescent_cells():
    # exp(-0.1 * 10) = exp(-1)
    out = make_outcome(-0.1, 0.0)
    assert out.total_population_at(10.0) == pytest.approx(np.exp(-1.0))


@pytest.mark.parametrize("q", [0.05, 0.3, 0.9])
def test_quiescent_fraction_persists_under_killing(q):
    # q + (1 - q) * exp(-0.1 * 1000), where exp(-100) is negligible, = q
    out = make_outcome(-0.1, q)
    assert out.total_population_at(1000.0) == pytest.approx(q)


def test_fully_quiescent_population_is_constant():
    # 1 + 0 * exp(rate * t) = 1
    for rate in (0.03, -0.03):
        out = make_outcome(rate, 1.0)
        for t in (1.0, 24.0, 200.0):
            assert out.total_population_at(t) == pytest.approx(1.0)


def test_zero_net_growth_is_constant():
    # 0.3 + 0.7 * exp(0) = 1
    out = make_outcome(0.0, 0.3)
    assert out.total_population_at(72.0) == pytest.approx(1.0)


def test_uses_treated_rate_not_untreated_rate():
    # 0.5 + 0.5 * exp(-0.02 * 50) = 0.5 + 0.5 * exp(-1)
    out = make_outcome(-0.02, 0.5, untreated=0.04)
    assert out.total_population_at(50.0) == pytest.approx(0.5 + 0.5 * np.exp(-1.0))
