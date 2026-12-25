import numpy as np
import pytest

from akkudoktoreos.optimization.objective import N_VALUE_COLUMNS, stored_energy_value

ENERGIES_WH = [0.0, 1.0, 500.0, 10_000.0, 100_000.0]


@pytest.mark.parametrize("energy_wh", ENERGIES_WH)
def test_no_rows_means_no_value(energy_wh):
    segments = np.zeros((0, N_VALUE_COLUMNS))
    # no rows -> no value -> 0 EUR
    assert stored_energy_value(segments, energy_wh) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("rows", [1, 2, 5])
@pytest.mark.parametrize("energy_wh", ENERGIES_WH)
def test_rows_of_zeros_mean_no_value(rows, energy_wh):
    segments = np.zeros((rows, N_VALUE_COLUMNS))
    # every row is zero -> no value -> 0 EUR, however much energy is stored
    assert stored_energy_value(segments, energy_wh) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("rows", [0, 3])
def test_returns_float(rows):
    segments = np.zeros((rows, N_VALUE_COLUMNS))
    result = stored_energy_value(segments, 1_000.0)
    # annotated return type is float; value is 0 EUR because there is no value
    assert isinstance(result, float)
    assert result == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("rows", [0, 3])
def test_does_not_modify_segments(rows):
    segments = np.zeros((rows, N_VALUE_COLUMNS))
    original = segments.copy()
    # a function that returns a value should leave its input as it was
    stored_energy_value(segments, 1_000.0)
    np.testing.assert_array_equal(segments, original)


# NOT SETTLED: the columns of `segments` are not defined (order, meaning, units), so no non-zero value could be tested; what does each column hold, and is the value a price per Wh or kWh, or a total in EUR for the range?
# NOT SETTLED: the way value accumulates is not stated; are lower ranges added in full and the current one pro rata, and what counts for energy below the first range, between ranges or above the last one?
