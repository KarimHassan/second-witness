import numpy as np
import pytest

from akkudoktoreos.optimization.objective import N_VALUE_COLUMNS, stored_energy_value


@pytest.mark.parametrize("energy_wh", [0.0, 1.0, 5_000.0, 60_000.0])
def test_no_rows_means_no_value(energy_wh):
    segments = np.zeros((0, N_VALUE_COLUMNS))
    # No rows means no value: 0 EUR
    assert stored_energy_value(segments, energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("n_rows", [1, 2, 5])
@pytest.mark.parametrize("energy_wh", [0.0, 1.0, 5_000.0, 60_000.0])
def test_rows_of_zeros_mean_no_value(n_rows, energy_wh):
    segments = np.zeros((n_rows, N_VALUE_COLUMNS))
    # Rows of zeros mean no value: 0 EUR
    assert stored_energy_value(segments, energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("n_rows", [0, 3])
def test_returns_float(n_rows):
    segments = np.zeros((n_rows, N_VALUE_COLUMNS))
    # The signature states a float result; its value is 0 EUR
    result = stored_energy_value(segments, 1_000.0)
    assert isinstance(result, float)
    assert result == pytest.approx(0.0)


# NOT SETTLED: The columns of `segments` are not defined (order, bounds or widths, EUR per Wh, EUR per kWh or total EUR per range), so no nonzero value can be computed; what does each column hold, in which unit?
# NOT SETTLED: It is not stated how a partly filled range counts; is its value credited pro rata to the energy inside it, or only once the range is completely filled?
