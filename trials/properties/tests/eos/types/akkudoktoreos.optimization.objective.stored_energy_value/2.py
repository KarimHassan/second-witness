import numpy as np
import pytest

from akkudoktoreos.optimization import objective
from akkudoktoreos.optimization.objective import stored_energy_value

ENERGIES_WH = [0.0, 1.0, 500.0, 10_000.0, 1_000_000.0]


def _segments(rows):
    """Build an all-zero segments array with the documented number of columns."""
    n_columns = getattr(objective, "N_VALUE_COLUMNS", None)
    if n_columns is None:
        pytest.skip("N_VALUE_COLUMNS is not available from the objective module")
    return np.zeros((rows, n_columns), dtype=float)


@pytest.mark.parametrize("energy_wh", ENERGIES_WH)
def test_no_rows_has_no_value(energy_wh):
    result = stored_energy_value(_segments(0), energy_wh)

    # No rows means no value: 0 EUR
    assert result == pytest.approx(0.0)


@pytest.mark.parametrize("rows", [1, 2, 5])
@pytest.mark.parametrize("energy_wh", ENERGIES_WH)
def test_rows_of_zeros_have_no_value(rows, energy_wh):
    result = stored_energy_value(_segments(rows), energy_wh)

    # Rows of zeros mean no value: 0 EUR, however many rows there are
    assert result == pytest.approx(0.0)


@pytest.mark.parametrize("rows", [0, 3])
def test_returns_a_float(rows):
    result = stored_energy_value(_segments(rows), 500.0)

    # Documented return type is float; no value is 0.0 EUR
    assert isinstance(result, float)
    assert result == pytest.approx(0.0)


def test_does_not_modify_segments():
    segments = _segments(3)
    original = segments.copy()

    stored_energy_value(segments, 500.0)

    # Computing a value should leave the caller's array as all zeros
    np.testing.assert_array_equal(segments, original)


# NOT SETTLED: the columns of `segments` are not defined; what are their number, order and units (range bounds or widths, value in EUR/Wh or total EUR per range)?
# NOT SETTLED: the valuation rule is not defined; is a partly filled range valued pro rata, and what is energy below the first range, between ranges or above the last one worth?
