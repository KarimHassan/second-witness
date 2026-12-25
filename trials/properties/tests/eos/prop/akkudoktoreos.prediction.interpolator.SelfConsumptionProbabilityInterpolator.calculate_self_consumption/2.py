# Assumption: the outline does not say what `filepath` must contain. These tests use
# the data file that I recall being shipped with the package, at
# akkudoktoreos/data/regular_grid_interpolator.pkl. An error during setup means this
# assumption is wrong, not that the method is.
#
# The documentation does not give the load distribution, so no exact probabilities
# are asserted. The tests check properties that follow from "P(minute load <= pv)".

from pathlib import Path

import numpy as np
import pytest

from akkudoktoreos.prediction import interpolator as interpolator_module
from akkudoktoreos.prediction.interpolator import SelfConsumptionProbabilityInterpolator

DATA_FILE = (
    Path(interpolator_module.__file__).resolve().parent.parent
    / "data"
    / "regular_grid_interpolator.pkl"
)


@pytest.fixture(scope="module")
def model():
    return SelfConsumptionProbabilityInterpolator(DATA_FILE)


@pytest.mark.parametrize("mean_load", [200.0, 500.0, 1500.0])
@pytest.mark.parametrize("pv", [100.0, 500.0, 1000.0, 3000.0])
def test_result_is_a_finite_probability(model, mean_load, pv):
    result = model.calculate_self_consumption(mean_load, pv)

    assert isinstance(result, float)
    assert np.isfinite(result)
    # A probability lies in [0, 1]; allow only floating-point round-off.
    assert -1e-9 <= result <= 1.0 + 1e-9


@pytest.mark.parametrize("mean_load", [200.0, 500.0, 1500.0])
def test_probability_does_not_decrease_with_pv_power(model, mean_load):
    pv_values = [50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 3000.0]
    results = [model.calculate_self_consumption(mean_load, pv) for pv in pv_values]

    # A cumulative probability P(L <= pv) cannot decrease as pv grows.
    assert np.all(np.diff(results) >= -1e-9)


def test_probability_differs_for_clearly_different_pv_power(model):
    low = model.calculate_self_consumption(500.0, 50.0)
    high = model.calculate_self_consumption(500.0, 3000.0)

    # With a 500 W mean, far more minutes are below 3000 W than below 50 W.
    assert high > low


def test_higher_mean_load_lowers_probability(model):
    small_load = model.calculate_self_consumption(200.0, 500.0)
    large_load = model.calculate_self_consumption(2000.0, 500.0)

    # A household with ten times the mean load is less often at or below 500 W.
    assert small_load > large_load


def test_pv_far_above_mean_load_respects_markov_bound(model):
    result = model.calculate_self_consumption(200.0, 3000.0)

    # Markov, for a non-negative load: P(L > 3000) <= 200 / 3000
    # so P(L <= 3000) >= 1 - 200 / 3000 = 0.93333...
    assert result >= 1.0 - 200.0 / 3000.0


@pytest.mark.parametrize("mean_load,pv", [(200.0, 500.0), (500.0, 500.0), (1500.0, 1000.0)])
def test_probability_is_consistent_with_expected_direct_consumption(model, mean_load, pv):
    probability = model.calculate_self_consumption(mean_load, pv)
    direct = model.calculate_expected_direct_consumption(mean_load, pv)

    # min(L, pv) >= pv * [L > pv], so E[min(L, pv)] >= pv * (1 - P(L <= pv)).
    # The 1 % of pv tolerance allows for interpolation and discretisation.
    assert direct >= pv * (1.0 - probability) - 0.01 * pv


def test_repeated_call_returns_same_value(model):
    first = model.calculate_self_consumption(500.0, 800.0)
    model.calculate_self_consumption(1500.0, 200.0)
    second = model.calculate_self_consumption(500.0, 800.0)

    # Caching, or recomputing, must not change the answer for the same inputs.
    assert second == pytest.approx(first)


# LOOKS WRONG: "Returns: Self-consumption rate as a float", I would expect "Probability that the minute load is <= pv_power_w, in [0, 1]", because the same docstring says the result is not a self-consumption ratio.
