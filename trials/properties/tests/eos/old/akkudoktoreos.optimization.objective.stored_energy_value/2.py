import numpy as np
import pytest

from akkudoktoreos.optimization import objective
from akkudoktoreos.optimization.objective import stored_energy_value


def _n_columns():
    # The signature documents the width as N_VALUE_COLUMNS but not where it is defined.
    n_columns = getattr(objective, "N_VALUE_COLUMNS", None)
    if n_columns is None:
        pytest.skip("N_VALUE_COLUMNS is not exposed by the objective module")
    return n_columns


@pytest.mark.parametrize("energy_wh", [0.0, 1.0, 5_000.0, 80_000.0])
def test_no_rows_means_no_value(energy_wh):
    segments = np.zeros((0, _n_columns()), dtype=float)
    # No rows means no value: 0 EUR
    assert stored_energy_value(segments, energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("n_rows", [1, 2, 5])
@pytest.mark.parametrize("energy_wh", [0.0, 1.0, 5_000.0, 80_000.0])
def test_rows_of_zeros_mean_no_value(n_rows, energy_wh):
    segments = np.zeros((n_rows, _n_columns()), dtype=float)
    # Rows of zeros mean no value: n_rows * 0 EUR = 0 EUR
    assert stored_energy_value(segments, energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("n_rows", [0, 3])
def test_result_is_a_float(n_rows):
    segments = np.zeros((n_rows, _n_columns()), dtype=float)
    result = stored_energy_value(segments, 10_000.0)
    # The signature declares a float; no value means 0 EUR
    assert isinstance(result, float)
    assert result == pytest.approx(0.0)


# NOT SETTLED: the columns of `segments` are not defined (order, range bounds or widths, value as EUR per range or per Wh/kWh), so no non-zero value can be derived; what does each column hold, in which unit?
# NOT SETTLED: the valuation rule is not stated for partly filled ranges, gaps, or energy beyond the last range; is value pro-rated linearly and accumulated across ranges, and what is uncovered energy worth?
