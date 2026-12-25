import numpy as np
import pytest

from akkudoktoreos.optimization import objective
from akkudoktoreos.optimization.objective import stored_energy_value

# The documentation names N_VALUE_COLUMNS but not what each column holds, so only
# inputs whose meaning does not depend on the column layout are used here.
N_VALUE_COLUMNS = getattr(objective, "N_VALUE_COLUMNS", None)

pytestmark = pytest.mark.skipif(
    N_VALUE_COLUMNS is None,
    reason="N_VALUE_COLUMNS is not available from akkudoktoreos.optimization.objective",
)

ENERGIES_WH = [0.0, 1.0, 500.0, 12_345.6, 60_000.0]


@pytest.mark.parametrize("energy_wh", ENERGIES_WH)
def test_no_rows_means_no_value(energy_wh):
    segments = np.zeros((0, N_VALUE_COLUMNS))
    # "no rows ... for no value": expected 0 EUR at every stored energy
    assert stored_energy_value(segments, energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("n_rows", [1, 2, 5])
@pytest.mark.parametrize("energy_wh", ENERGIES_WH)
def test_rows_of_zeros_mean_no_value(n_rows, energy_wh):
    segments = np.zeros((n_rows, N_VALUE_COLUMNS))
    # "rows of zeros for no value": n_rows * 0 EUR = 0 EUR
    assert stored_energy_value(segments, energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("n_rows", [0, 3])
def test_no_value_result_is_a_finite_scalar(n_rows):
    segments = np.zeros((n_rows, N_VALUE_COLUMNS))
    result = stored_energy_value(segments, 10_000.0)
    # the signature promises a float; 0 EUR is finite
    assert isinstance(result, float)
    assert np.isfinite(result)


# NOT SETTLED: the columns of `segments` are not defined, so no non-zero value can be computed or tested; what does each column hold, in which order and unit (range bounds or widths in Wh, value in EUR/Wh or total EUR per range)?
# NOT SETTLED: the rule for combining ranges with the stored energy is not stated; is the value summed over all filled ranges, with a partly filled range counted pro rata, or taken only from the range containing `energy_wh`?
