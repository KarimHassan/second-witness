from pathlib import Path

import numpy as np
import pytest

import akkudoktoreos
from akkudoktoreos.prediction.interpolator import SelfConsumptionProbabilityInterpolator

# The format of the constructor's file is not documented, so these tests use the
# probability table shipped with the package (assumed to be at this path).
# Exact probabilities depend on that data, so the tests check only what must hold
# for any "P(minute load <= pv_power_w)".
DATA_FILE = Path(akkudoktoreos.__file__).parent / "data" / "regular_grid_interpolator.pkl"

MEAN_LOADS = [300.0, 500.0, 1000.0, 2000.0]
PV_POWERS = [100.0, 300.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]


@pytest.fixture(scope="module")
def interpolator():
    return SelfConsumptionProbabilityInterpolator(DATA_FILE)


@pytest.mark.parametrize("mean_load", MEAN_LOADS)
@pytest.mark.parametrize("pv_power", PV_POWERS)
def test_result_is_a_probability(interpolator, mean_load, pv_power):
    result = interpolator.calculate_self_consumption(mean_load, pv_power)

    assert isinstance(result, float)
    # A probability lies in [0, 1]; 1e-9 allows floating-point rounding.
    assert -1e-9 <= result <= 1.0 + 1e-9


@pytest.mark.parametrize("mean_load", MEAN_LOADS)
def test_cumulative_probability_never_decreases_with_pv_power(interpolator, mean_load):
    results = [interpolator.calculate_self_consumption(mean_load, pv) for pv in PV_POWERS]

    # p1 < p2 implies P(L <= p1) <= P(L <= p2).
    assert np.all(np.diff(results) >= -1e-9)


@pytest.mark.parametrize("mean_load", [300.0, 500.0, 1000.0])
def test_pv_far_above_load_gives_probability_one(interpolator, mean_load):
    result = interpolator.calculate_self_consumption(mean_load, 20000.0)

    # 20 kW is at least 20 times the mean load, so P(L <= 20000) is about 1.
    assert result == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(
    "mean_load, pv_power, lower_bound",
    [
        (300.0, 3000.0, 0.90),  # Markov: 1 - 300 / 3000 = 0.90
        (500.0, 2000.0, 0.75),  # Markov: 1 - 500 / 2000 = 0.75
        (1000.0, 5000.0, 0.80),  # Markov: 1 - 1000 / 5000 = 0.80
    ],
)
def test_probability_respects_markov_bound(interpolator, mean_load, pv_power, lower_bound):
    # A non-negative load with this mean satisfies P(L <= p) >= 1 - mean / p.
    result = interpolator.calculate_self_consumption(mean_load, pv_power)

    assert result >= lower_bound - 0.01


@pytest.mark.parametrize("mean_load", [500.0, 1000.0])
@pytest.mark.parametrize("low, high", [(200.0, 700.0), (1000.0, 2000.0)])
def test_probability_is_consistent_with_expected_direct_consumption(
    interpolator, mean_load, low, high
):
    f_low = interpolator.calculate_self_consumption(mean_load, low)
    f_high = interpolator.calculate_self_consumption(mean_load, high)
    gain = interpolator.calculate_expected_direct_consumption(
        mean_load, high
    ) - interpolator.calculate_expected_direct_consumption(mean_load, low)

    # E[min(L, high)] - E[min(L, low)] = integral from low to high of (1 - F(x)) dx,
    # so it lies between (high - low) * (1 - F(high)) and (high - low) * (1 - F(low)).
    # The extra 5 % of the interval allows for discretisation of the table.
    width = high - low
    assert width * (1.0 - f_high) - 0.05 * width <= gain
    assert gain <= width * (1.0 - f_low) + 0.05 * width


def test_repeated_call_returns_same_value(interpolator):
    first = interpolator.calculate_self_consumption(500.0, 1000.0)
    interpolator.calculate_self_consumption(1000.0, 500.0)
    second = interpolator.calculate_self_consumption(500.0, 1000.0)

    # Same inputs within one run: the same (cached) probability.
    assert second == pytest.approx(first)


# LOOKS WRONG: "Returns: Self-consumption rate as a float", I would expect "probability that the minute load is no greater than pv_power_w", because the description says the result is not a self-consumption ratio.
