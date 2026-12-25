# The documentation does not describe the table file. These tests load the table
# assumed to ship with the package at akkudoktoreos/data/, so that no assumption
# is needed about what its cells store.
from pathlib import Path

import numpy as np
import pytest

import akkudoktoreos
from akkudoktoreos.prediction.interpolator import SelfConsumptionProbabilityInterpolator

TABLE = Path(akkudoktoreos.__file__).parent / "data" / "regular_grid_interpolator.pkl"
MEAN_LOADS = [200.0, 500.0, 1000.0]


@pytest.fixture(scope="module")
def interpolator():
    return SelfConsumptionProbabilityInterpolator(TABLE)


@pytest.mark.parametrize("mean_load", MEAN_LOADS)
@pytest.mark.parametrize("pv", [100.0, 500.0, 1000.0, 3000.0])
def test_result_is_a_probability(interpolator, mean_load, pv):
    result = interpolator.calculate_self_consumption(mean_load, pv)
    assert isinstance(result, float)
    # a probability lies in [0, 1]; 1e-6 allows for rounding
    assert -1e-6 <= result <= 1.0 + 1e-6


@pytest.mark.parametrize("mean_load", MEAN_LOADS)
def test_cumulative_probability_never_decreases_with_pv(interpolator, mean_load):
    results = [
        interpolator.calculate_self_consumption(mean_load, float(pv))
        for pv in np.arange(100.0, 3001.0, 100.0)
    ]
    # P(load <= p2) >= P(load <= p1) whenever p2 > p1
    assert np.all(np.diff(results) >= -1e-9)


@pytest.mark.parametrize("mean_load, pv", [(200.0, 2000.0), (300.0, 3000.0), (500.0, 4000.0)])
def test_high_pv_satisfies_markov_bound(interpolator, mean_load, pv):
    result = interpolator.calculate_self_consumption(mean_load, pv)
    # load >= 0, so P(load > pv) <= mean / pv, hence P(load <= pv) >= 1 - mean / pv
    # = 0.9, 0.9, 0.875; 0.02 allows for tabulation error
    assert result >= 1.0 - mean_load / pv - 0.02


@pytest.mark.parametrize("mean_load", MEAN_LOADS)
@pytest.mark.parametrize("pv", [300.0, 800.0, 1500.0])
def test_consistent_with_expected_direct_consumption(interpolator, mean_load, pv):
    lower = interpolator.calculate_expected_direct_consumption(mean_load, pv - 200.0)
    upper = interpolator.calculate_expected_direct_consumption(mean_load, pv + 200.0)
    # E[min(load, p)] has slope P(load > p) = 1 - F(p), which never increases
    slope = (upper - lower) / 400.0  # (E(pv + 200) - E(pv - 200)) / 400 W
    f_low = interpolator.calculate_self_consumption(mean_load, pv - 200.0)
    f_high = interpolator.calculate_self_consumption(mean_load, pv + 200.0)
    # 1 - F(pv + 200) <= slope <= 1 - F(pv - 200); 0.05 allows for discretisation
    assert 1.0 - f_high - 0.05 <= slope <= 1.0 - f_low + 0.05


def test_higher_pv_is_not_an_energy_ratio(interpolator):
    small = interpolator.calculate_self_consumption(300.0, 200.0)
    large = interpolator.calculate_self_consumption(300.0, 3000.0)
    # a self-consumption energy ratio would fall as PV grows; F(p) must not
    assert large >= small


def test_repeated_call_returns_same_result(interpolator):
    first = interpolator.calculate_self_consumption(500.0, 700.0)
    second = interpolator.calculate_self_consumption(500.0, 700.0)
    # same inputs within one run give the same (cached) value
    assert second == first


# LOOKS WRONG: "Returns: Self-consumption rate" is stated, I would expect "probability that minute load <= pv_power_w", because the description says it is not a self-consumption ratio.

# NOT SETTLED: How is F(pv_power_w) defined between tabulated load steps: interpolated, or counting the whole neighbouring bin?
