import numpy as np
import pytest

from akkudoktoreos.optimization import objective
from akkudoktoreos.optimization.objective import stored_energy_value

ENERGIES_WH = [1.0, 500.0, 12_345.6, 60_000.0]


def _zero_segments(rows: int) -> np.ndarray:
    return np.zeros((rows, objective.N_VALUE_COLUMNS), dtype=float)


@pytest.mark.parametrize("energy_wh", ENERGIES_WH)
def test_no_rows_means_no_value(energy_wh):
    # Documented: no rows means no value, so 0 EUR for any stored energy.
    result = stored_energy_value(_zero_segments(0), energy_wh)
    assert result == pytest.approx(0.0)


@pytest.mark.parametrize("rows", [1, 2, 5])
@pytest.mark.parametrize("energy_wh", ENERGIES_WH)
def test_rows_of_zeros_mean_no_value(rows, energy_wh):
    # Documented: rows of zeros mean no value, so rows * 0 EUR = 0 EUR.
    result = stored_energy_value(_zero_segments(rows), energy_wh)
    assert result == pytest.approx(0.0)


@pytest.mark.parametrize("rows", [0, 3])
def test_result_is_a_finite_float(rows):
    # The signature promises a float; with no value it is a finite 0 EUR.
    result = stored_energy_value(_zero_segments(rows), 10_000.0)
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_segments_are_not_modified():
    # Returning a value is a query, so the caller's array stays all zeros.
    segments = _zero_segments(3)
    before = segments.copy()
    stored_energy_value(segments, 10_000.0)
    np.testing.assert_array_equal(segments, before)


# NOT SETTLED: the columns of `segments` are not defined, so no nonzero value can be tested; what are the N_VALUE_COLUMNS columns, in which order and units (range bounds or widths in Wh, value in EUR/Wh, EUR/kWh or EUR per range)?
# NOT SETTLED: the valuation rule is not stated for energy partly inside a range or outside all ranges; is the value accumulated pro rata over the ranges, and what counts below the first range, in gaps and above the last one?
