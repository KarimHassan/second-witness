import math
from pathlib import Path

import numpy as np
import pytest

import akkudoktoreos
from akkudoktoreos.prediction.interpolator import SelfConsumptionProbabilityInterpolator

# The outline does not describe the constructor's file format. These tests
# assume the distribution data shipped inside the installed package, and check
# only properties that follow from "probability that minute load <= pv_power_w".
DATA_FILE = Path(akkudoktoreos.__file__).parent / "data" / "regular_grid_interpolator.pkl"

# Allows for floating-point summation error only.
EPS = 1e-6


@pytest.fixture(scope="module")
def interpolator():
    return SelfConsumptionProbabilityInterpolator(DATA_FILE)


@pytest.mark.parametrize("mean_load", [200.0, 500.0, 1000.0])
@pytest.mark.parametrize("pv", [100.0, 500.0, 1500.0, 3000.0])
def test_result_is_a_probability(interpolator, mean_load, pv):
    result = float(interpolator.calculate_self_consumption(mean_load, pv))
    # Any probability is finite and lies in [0, 1].
    assert math.isfinite(result)
    assert -EPS <= result <= 1.0 + EPS


@pytest.mark.parametrize("mean_load", [200.0, 500.0, 1000.0])
def test_probability_does_not_decrease_with_pv_power(interpolator, mean_load):
    results = [
        float(interpolator.calculate_self_consumption(mean_load, float(pv)))
        for pv in np.arange(100.0, 3001.0, 100.0)
    ]
    # P(load <= x) is a cumulative distribution, so it cannot fall as x grows.
    assert np.all(np.diff(results) >= -EPS)


@pytest.mark.parametrize("mean_load", [200.0, 500.0, 1000.0])
def test_probability_differs_between_small_and_large_pv(interpolator, mean_load):
    low = float(interpolator.calculate_self_consumption(mean_load, 100.0))
    high = float(interpolator.calculate_self_consumption(mean_load, 3000.0))
    # Household minute loads with these means are not all below 100 W
    # or all above 3000 W, so the cumulative probability must rise.
    assert high > low


def test_high_pv_covers_nearly_all_of_a_small_load(interpolator):
    result = float(interpolator.calculate_self_consumption(200.0, 3000.0))
    # Markov, for non-negative load: P(load > 3000) <= 200 / 3000 = 0.0667,
    # so P(load <= 3000) >= 0.9333; 0.90 leaves room for discretised data.
    assert result >= 0.90


def test_result_is_not_an_energy_ratio(interpolator):
    result = float(interpolator.calculate_self_consumption(1000.0, 3000.0))
    # An energy ratio load/pv would be at most 1000 / 3000 = 0.333.
    # Markov: P(load <= 3000) >= 1 - 1000 / 3000 = 0.667; 0.60 leaves margin.
    assert result >= 0.60


def test_repeated_call_returns_same_value(interpolator):
    first = interpolator.calculate_self_consumption(500.0, 800.0)
    second = interpolator.calculate_self_consumption(500.0, 800.0)
    # Same inputs within one run give the same (cached) result.
    assert second == pytest.approx(first)


def test_cache_distinguishes_different_inputs(interpolator):
    low = interpolator.calculate_self_consumption(500.0, 100.0)
    high = interpolator.calculate_self_consumption(500.0, 3000.0)
    low_again = interpolator.calculate_self_consumption(500.0, 100.0)
    # A cached value must belong to its own arguments.
    assert low_again == pytest.approx(low)
    assert high != pytest.approx(low)


# LOOKS WRONG: "Returns: Self-consumption rate as a float", I would expect "Cumulative probability (0 to 1)", because the same docstring says the result is not a self-consumption ratio.

# NOT SETTLED: The constructor's file format and contents are not given; what file must `filepath` point to, and does it store per-bin or cumulative probabilities?
