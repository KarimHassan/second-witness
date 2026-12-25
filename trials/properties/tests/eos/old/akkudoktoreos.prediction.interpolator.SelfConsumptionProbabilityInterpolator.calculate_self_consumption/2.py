import pickle

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from akkudoktoreos.prediction.interpolator import SelfConsumptionProbabilityInterpolator

# ASSUMPTION (not given in the outline): `filepath` is a pickled SciPy
# RegularGridInterpolator over (mean load W, minute load W), whose values are the
# probability mass of the minute load on a 50 W grid. If the real file format
# differs, these tests say nothing about the method's correctness.

MEAN_LOADS = np.array([500.0, 1000.0])
MINUTE_LOADS = np.arange(0.0, 5001.0, 50.0)

# {mean load W: {minute load W: probability}}; each row sums to 1
MASSES = {
    500.0: {100.0: 0.2, 200.0: 0.3, 500.0: 0.4, 1500.0: 0.1},
    1000.0: {200.0: 0.1, 1000.0: 0.6, 3000.0: 0.3},
}


@pytest.fixture
def interpolator(tmp_path):
    table = np.zeros((len(MEAN_LOADS), len(MINUTE_LOADS)))
    for row, mean_load in enumerate(MEAN_LOADS):
        for minute_load, probability in MASSES[mean_load].items():
            table[row, int(minute_load // 50)] = probability
    path = tmp_path / "distribution.pkl"
    with path.open("wb") as file:
        pickle.dump(RegularGridInterpolator((MEAN_LOADS, MINUTE_LOADS), table), file)
    return SelfConsumptionProbabilityInterpolator(path)


@pytest.mark.parametrize(
    "mean_load, pv_power, expected",
    [
        (500.0, 50.0, 0.0),  # no mass at or below 50 W
        (500.0, 100.0, 0.2),  # 0.2, including the mass exactly at 100 W
        (500.0, 150.0, 0.2),  # 0.2; next mass is at 200 W
        (500.0, 200.0, 0.5),  # 0.2 + 0.3
        (500.0, 500.0, 0.9),  # 0.2 + 0.3 + 0.4
        (500.0, 1450.0, 0.9),  # 0.2 + 0.3 + 0.4; next mass is at 1500 W
        (500.0, 1500.0, 1.0),  # 0.2 + 0.3 + 0.4 + 0.1
        (1000.0, 200.0, 0.1),  # 0.1
        (1000.0, 1000.0, 0.7),  # 0.1 + 0.6
        (1000.0, 3000.0, 1.0),  # 0.1 + 0.6 + 0.3
    ],
)
def test_returns_cumulative_probability(interpolator, mean_load, pv_power, expected):
    result = interpolator.calculate_self_consumption(mean_load, pv_power)

    assert result == pytest.approx(expected, abs=1e-9)


def test_pv_above_all_load_mass_gives_probability_one(interpolator):
    result = interpolator.calculate_self_consumption(500.0, 4000.0)

    # all mass is at or below 4000 W: 0.2 + 0.3 + 0.4 + 0.1 = 1.0
    assert result == pytest.approx(1.0, abs=1e-9)


def test_result_is_float(interpolator):
    assert isinstance(interpolator.calculate_self_consumption(500.0, 200.0), float)


def test_probability_is_bounded_and_non_decreasing_in_pv(interpolator):
    results = [
        interpolator.calculate_self_consumption(1000.0, float(pv))
        for pv in range(0, 4001, 50)
    ]

    assert all(-1e-9 <= value <= 1.0 + 1e-9 for value in results)
    assert np.all(np.diff(results) >= -1e-9)


def test_repeated_and_interleaved_calls_keep_their_own_results(interpolator):
    first = interpolator.calculate_self_consumption(500.0, 200.0)
    other_load = interpolator.calculate_self_consumption(1000.0, 200.0)
    other_pv = interpolator.calculate_self_consumption(500.0, 500.0)
    again = interpolator.calculate_self_consumption(500.0, 200.0)

    assert first == pytest.approx(0.5)  # 0.2 + 0.3
    assert other_load == pytest.approx(0.1)  # 0.1
    assert other_pv == pytest.approx(0.9)  # 0.2 + 0.3 + 0.4
    assert again == pytest.approx(0.5)  # same inputs as first


# LOOKS WRONG: the method name and "Returns: Self-consumption rate" describe an energy ratio, I would expect "cumulative probability of minute load <= pv_power_w", because the same docstring says it is not a self-consumption ratio.

# NOT SETTLED: the outline does not define the file behind `filepath`; what format, axes, grid spacing and value type (mass per bin or density) must it have?
# NOT SETTLED: for a PV power between tabulated load points, should the probability stop at the lower point, include the next one, or interpolate between them?
