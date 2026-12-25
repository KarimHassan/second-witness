import pickle

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from akkudoktoreos.prediction.interpolator import SelfConsumptionProbabilityInterpolator

# ASSUMPTION (not in the documentation given): the file is a pickled scipy
# RegularGridInterpolator with axes (mean load W, minute load W), holding the
# probability mass of each 50 W minute-load step. Mass is placed well away from
# the queried PV powers, so bin-edge conventions do not affect expected values.

MEAN_LOADS = np.array([0.0, 500.0, 1000.0])
MINUTE_LOADS = np.arange(0.0, 3001.0, 50.0)


@pytest.fixture
def interpolator(tmp_path):
    mass = np.zeros((MEAN_LOADS.size, MINUTE_LOADS.size))

    def put(mean_load, minute_load, probability):
        row = np.where(MEAN_LOADS == mean_load)[0][0]
        column = np.where(MINUTE_LOADS == minute_load)[0][0]
        mass[row, column] = probability

    put(0.0, 0.0, 1.0)
    put(500.0, 200.0, 0.25)
    put(500.0, 600.0, 0.50)
    put(500.0, 1800.0, 0.25)
    put(1000.0, 400.0, 0.10)
    put(1000.0, 1200.0, 0.90)

    grid = RegularGridInterpolator(
        (MEAN_LOADS, MINUTE_LOADS), mass, bounds_error=False, fill_value=0.0
    )
    path = tmp_path / "distribution.pkl"
    with open(path, "wb") as file:
        pickle.dump(grid, file)
    return SelfConsumptionProbabilityInterpolator(path)


@pytest.mark.parametrize(
    "pv_power_w, expected",
    [
        (100.0, 0.0),  # no mass at or below 100 W
        (400.0, 0.25),  # 0.25 at 200 W
        (425.0, 0.25),  # 0.25 at 200 W; PV between grid steps
        (1000.0, 0.75),  # 0.25 + 0.50
        (2500.0, 1.0),  # 0.25 + 0.50 + 0.25
    ],
)
def test_returns_cumulative_probability(interpolator, pv_power_w, expected):
    result = interpolator.calculate_self_consumption(500.0, pv_power_w)
    assert result == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "mean_load_power_w, expected",
    [
        (500.0, 0.75),  # 0.25 (200 W) + 0.50 (600 W)
        (1000.0, 0.10),  # 0.10 (400 W); 1200 W exceeds PV
    ],
)
def test_uses_distribution_of_given_mean_load(interpolator, mean_load_power_w, expected):
    result = interpolator.calculate_self_consumption(mean_load_power_w, 1000.0)
    assert result == pytest.approx(expected, abs=1e-9)


def test_result_is_non_decreasing_in_pv_power(interpolator):
    results = [
        interpolator.calculate_self_consumption(500.0, float(pv))
        for pv in range(100, 2601, 100)
    ]
    assert np.all(np.diff(results) >= -1e-9)


@pytest.mark.parametrize("pv_power_w", [100.0, 700.0, 1500.0, 2900.0])
def test_result_is_a_probability(interpolator, pv_power_w):
    result = interpolator.calculate_self_consumption(750.0, pv_power_w)
    assert -1e-9 <= result <= 1.0 + 1e-9


def test_repeated_call_returns_same_value(interpolator):
    first = interpolator.calculate_self_consumption(500.0, 1000.0)
    second = interpolator.calculate_self_consumption(500.0, 1000.0)
    # both: 0.25 + 0.50 = 0.75
    assert first == pytest.approx(0.75, abs=1e-9)
    assert second == pytest.approx(0.75, abs=1e-9)


# LOOKS WRONG: "Returns: Self-consumption rate" is stated, I would expect "probability that the minute load is no greater than pv_power_w", because the description says the result is not a self-consumption ratio.

# NOT SETTLED: the format of the file at filepath is not stated (these tests assume it); what object, axis order, bin width and probability mass or density should it hold?
